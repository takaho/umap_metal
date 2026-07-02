"""
UMAP implementation with MLX-accelerated kNN (MPS backend).
Interface is intentionally compatible with umap-learn's UMAP class.
"""

from __future__ import annotations

import time
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils import check_random_state

from .knn import knn_mlx, EXACT_KNN_THRESHOLD
from .graph import compute_membership_strengths
from .spectral import spectral_layout
from .layout import optimize_layout
from .layout_mlx import optimize_layout_mlx


def _find_ab_params(spread: float, min_dist: float) -> tuple[float, float]:
    """Fit a and b for the low-dimensional similarity curve (same as umap-learn)."""
    from scipy.optimize import curve_fit

    def curve(x, a, b):
        return 1.0 / (1.0 + a * x ** (2 * b))

    xv = np.linspace(0, spread * 3, 300)
    yv = np.where(xv < min_dist, 1.0, np.exp(-(xv - min_dist) / spread))
    params, _ = curve_fit(curve, xv, yv, p0=(1.0, 1.0), maxfev=3000)
    return float(params[0]), float(params[1])


class UMAP(BaseEstimator, TransformerMixin):
    """
    Uniform Manifold Approximation and Projection.

    kNN step is accelerated via MLX on Apple MPS.
    Interface is compatible with umap-learn.UMAP.

    Parameters
    ----------
    n_neighbors : int
        Size of local neighborhood.
    n_components : int
        Dimensionality of the embedding.
    metric : str
        'euclidean' or 'cosine'.
    n_epochs : int or None
        Number of SGD epochs. None → auto (200 for large, 500 for small).
    learning_rate : float
        Initial learning rate.
    init : str
        'spectral' or 'random'.
    min_dist : float
        Minimum distance between points in low-dimensional space.
    spread : float
        Scale of the embedding.
    n_negative_samples : int
        Negative samples per positive edge per epoch.
    random_state : int, RandomState, or None
    verbose : bool
    chunk_size : int
        Chunk size for MLX pairwise distance computation.
    force_exact_knn : bool
        Force exact O(n^2) MLX kNN even for large n (slow but precise).
    use_mlx_layout : bool
        Use MLX GPU-accelerated layout optimization (default True).
    nndescent_iters : int
        NN-Descent refinement iterations for large-n kNN (default 5).
    nndescent_trees : int
        Number of random projection trees for NN-Descent init (default 5).
    """

    def __init__(
        self,
        n_neighbors: int = 15,
        n_components: int = 2,
        metric: str = "euclidean",
        n_epochs: int | None = None,
        learning_rate: float = 1.0,
        init: str = "spectral",
        min_dist: float = 0.1,
        spread: float = 1.0,
        n_negative_samples: int = 5,
        random_state=None,
        verbose: bool = False,
        chunk_size: int = 4096,
        force_exact_knn: bool = False,
        use_mlx_layout: bool = True,
        nndescent_iters: int = 5,
        nndescent_trees: int = 5,
    ):
        self.n_neighbors = n_neighbors
        self.n_components = n_components
        self.metric = metric
        self.n_epochs = n_epochs
        self.learning_rate = learning_rate
        self.init = init
        self.min_dist = min_dist
        self.spread = spread
        self.n_negative_samples = n_negative_samples
        self.random_state = random_state
        self.verbose = verbose
        self.chunk_size = chunk_size
        self.force_exact_knn = force_exact_knn
        self.use_mlx_layout = use_mlx_layout
        self.nndescent_iters = nndescent_iters
        self.nndescent_trees = nndescent_trees

    def fit(self, X: np.ndarray, y=None) -> "UMAP":
        rng = check_random_state(self.random_state)
        X = np.asarray(X, dtype=np.float32)
        n = X.shape[0]

        n_epochs = self.n_epochs
        if n_epochs is None:
            n_epochs = 200 if n > 10_000 else 500

        use_exact = self.force_exact_knn or n <= EXACT_KNN_THRESHOLD
        if use_exact:
            knn_method = "MLX exact"
        elif getattr(self, "_use_pynndescent_override", False):
            knn_method = "pynndescent"
        else:
            knn_method = "MLX NN-Descent"
        if self.verbose:
            print(f"[umap-metal] n={n}  k={self.n_neighbors}  epochs={n_epochs}  kNN={knn_method}")

        # --- Phase 1: kNN ---
        t0 = time.perf_counter()
        knn_idx, knn_dist = knn_mlx(
            X, k=self.n_neighbors, chunk_size=self.chunk_size,
            metric=self.metric, force_exact=self.force_exact_knn,
            nndescent_iters=self.nndescent_iters,
            nndescent_trees=self.nndescent_trees,
        )
        t_knn = time.perf_counter() - t0
        if self.verbose:
            print(f"  kNN ({knn_method}): {t_knn:.2f}s")

        # --- Graph construction ---
        t0 = time.perf_counter()
        graph = compute_membership_strengths(knn_idx, knn_dist, self.n_neighbors)
        if self.verbose:
            print(f"  Graph construction: {time.perf_counter() - t0:.2f}s")

        # --- Initialization ---
        if self.init == "spectral":
            t0 = time.perf_counter()
            embedding = spectral_layout(graph, self.n_components, rng)
            if self.verbose:
                print(f"  Spectral init: {time.perf_counter() - t0:.2f}s")
        else:
            embedding = rng.uniform(-10, 10, size=(n, self.n_components)).astype(np.float32)

        # --- Layout optimization ---
        a, b = _find_ab_params(self.spread, self.min_dist)
        if self.verbose:
            layout_backend = "MLX" if self.use_mlx_layout else "Numba CPU"
            print(f"  a={a:.4f}  b={b:.4f}  layout={layout_backend}")

        t0 = time.perf_counter()
        if self.use_mlx_layout:
            self.embedding_ = optimize_layout_mlx(
                embedding, graph,
                knn_indices=knn_idx,
                knn_dists=knn_dist,
                n_epochs=n_epochs,
                a=a, b=b,
                initial_lr=self.learning_rate,
                n_neg_samples=self.n_negative_samples,
                verbose=self.verbose,
            )
        else:
            self.embedding_ = optimize_layout(
                embedding, graph,
                n_epochs=n_epochs,
                n_neg_samples=self.n_negative_samples,
                a=a, b=b,
                initial_lr=self.learning_rate,
                verbose=self.verbose,
            )
        if self.verbose:
            print(f"  Layout optimization: {time.perf_counter() - t0:.2f}s")

        self._knn_indices = knn_idx
        self._knn_dists = knn_dist
        self._graph = graph
        self._a = a
        self._b = b
        self._rng = rng

        return self

    def fit_transform(self, X: np.ndarray, y=None) -> np.ndarray:
        return self.fit(X, y).embedding_

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Out-of-sample embedding (approximate, Phase 3 target for MLX)."""
        raise NotImplementedError(
            "transform() (out-of-sample) is not yet implemented. "
            "Use fit_transform() for now."
        )
