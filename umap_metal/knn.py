"""
MLX-based k-nearest neighbor search.

Small n (≤ EXACT_KNN_THRESHOLD):
    Exact O(n²·d) chunked GEMM — always accurate.

Large n (> EXACT_KNN_THRESHOLD):
    MLX NN-Descent (knn_nndescent.py) — approximate, O(n·k²·d·iters),
    zero Numba cold-start, fully GPU-accelerated.

Legacy fallback via force_exact=False + use_pynndescent=True kept for comparison.
"""

import math
import mlx.core as mx
import numpy as np

EXACT_KNN_THRESHOLD = 15_000   # above this, use MLX NN-Descent (O(n·k²) < O(n²))


def _sq_norm(x: mx.array) -> mx.array:
    return (x * x).sum(axis=-1)


def knn_pynndescent(
    data: np.ndarray,
    k: int,
    metric: str = "euclidean",
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Approximate kNN via pynndescent (CPU, O(n log n))."""
    from pynndescent import NNDescent
    index = NNDescent(data, n_neighbors=k + 1, metric=metric, random_state=random_state)
    indices, distances = index.neighbor_graph
    # column 0 is self; drop it
    return indices[:, 1:k+1].astype(np.int32), distances[:, 1:k+1].astype(np.float32)


def knn_mlx(
    data: np.ndarray,
    k: int,
    chunk_size: int = 4096,
    metric: str = "euclidean",
    force_exact: bool = False,
    use_pynndescent: bool = False,
    nndescent_iters: int = 5,
    nndescent_trees: int = 5,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute k nearest neighbors for each point.

    n ≤ EXACT_KNN_THRESHOLD : exact MLX GEMM
    n >  EXACT_KNN_THRESHOLD : MLX NN-Descent (default) or pynndescent fallback

    Returns
    -------
    indices   : (n, k)  int32
    distances : (n, k)  float32
    """
    n, d = data.shape

    if not force_exact and n > EXACT_KNN_THRESHOLD:
        if use_pynndescent:
            return knn_pynndescent(data, k, metric=metric)
        from .knn_nndescent import knn_mlx_nndescent
        return knn_mlx_nndescent(
            data, k,
            n_iter=nndescent_iters,
            n_trees=nndescent_trees,
            metric=metric,
        )

    x = mx.array(data.astype(np.float32))

    if metric == "cosine":
        norms = mx.sqrt(_sq_norm(x) + 1e-10)
        x = x / norms[:, None]

    sq_x = _sq_norm(x)  # (n,)

    all_indices = np.empty((n, k), dtype=np.int32)
    all_distances = np.empty((n, k), dtype=np.float32)

    num_chunks = math.ceil(n / chunk_size)

    for ci in range(num_chunks):
        start = ci * chunk_size
        end = min(start + chunk_size, n)
        xq = x[start:end]           # (chunk, d)
        sq_xq = sq_x[start:end]     # (chunk,)

        # ||xq_i - x_j||^2 = sq_xq_i + sq_x_j - 2 * xq_i @ x_j^T
        # shape: (chunk, n)
        dist2 = sq_xq[:, None] + sq_x[None, :] - 2.0 * (xq @ x.T)

        # exclude self
        diag_idx = mx.arange(start, end, dtype=mx.int32)
        dist2_np = np.array(dist2)
        dist2_np[np.arange(end - start), diag_idx.tolist()] = np.inf

        # top-k (argpartition is faster than full sort)
        topk_idx = np.argpartition(dist2_np, k, axis=1)[:, :k]
        topk_dist = dist2_np[np.arange(end - start)[:, None], topk_idx]

        # sort within the k candidates
        order = np.argsort(topk_dist, axis=1)
        topk_idx = topk_idx[np.arange(end - start)[:, None], order]
        topk_dist = topk_dist[np.arange(end - start)[:, None], order]

        if metric == "euclidean":
            topk_dist = np.sqrt(np.maximum(topk_dist, 0.0))

        all_indices[start:end] = topk_idx.astype(np.int32)
        all_distances[start:end] = topk_dist.astype(np.float32)

        mx.eval(dist2)  # flush Metal command buffer

    return all_indices, all_distances
