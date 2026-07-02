"""
Force-directed layout optimization (CPU / Numba).
Phase 1: CPU implementation matching umap-learn quality.
Phase 3 target: port SGD to MLX.
"""

import numpy as np
from numba import njit, prange
from scipy.sparse import coo_matrix


@njit(fastmath=True)
def _clip(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else (hi if x > hi else x)


@njit(fastmath=True, parallel=True)
def _optimize_layout_epoch(
    embedding: np.ndarray,
    positive_rows: np.ndarray,
    positive_cols: np.ndarray,
    positive_vals: np.ndarray,
    n_neg_samples: int,
    a: float,
    b: float,
    lr: float,
    rng_state: np.ndarray,  # per-thread seed array
    n_threads: int,
) -> None:
    """Single SGD epoch over all positive edges + negative sampling."""
    dim = embedding.shape[1]
    n = embedding.shape[0]
    n_edges = positive_rows.shape[0]

    for idx in prange(n_edges):
        i = positive_rows[idx]
        j = positive_cols[idx]
        w = positive_vals[idx]

        # --- attractive force ---
        grad = np.empty(dim, dtype=np.float32)
        dist_sq = 0.0
        for d in range(dim):
            diff = embedding[i, d] - embedding[j, d]
            grad[d] = diff
            dist_sq += diff * diff

        if dist_sq == 0.0:
            # random nudge
            for d in range(dim):
                embedding[i, d] += 1e-4 * (2.0 * np.random.random() - 1.0)
            continue

        denom = 1.0 + a * dist_sq ** b
        attractive_coeff = -2.0 * a * b * dist_sq ** (b - 1.0) / denom * w
        for d in range(dim):
            g = _clip(attractive_coeff * grad[d], -4.0, 4.0)
            embedding[i, d] += lr * g
            embedding[j, d] -= lr * g

        # --- repulsive force (negative samples) ---
        for _ in range(n_neg_samples):
            k = np.random.randint(0, n)
            if k == i:
                continue
            dist_sq_neg = 0.0
            for d in range(dim):
                diff = embedding[i, d] - embedding[k, d]
                grad[d] = diff
                dist_sq_neg += diff * diff

            if dist_sq_neg == 0.0:
                continue

            denom_neg = a * dist_sq_neg ** b + 1.0
            rep_coeff = 2.0 * b / (dist_sq_neg * denom_neg)
            for d in range(dim):
                g = _clip(rep_coeff * grad[d], -4.0, 4.0)
                embedding[i, d] += lr * g


def optimize_layout(
    embedding: np.ndarray,
    graph: coo_matrix,
    n_epochs: int,
    n_neg_samples: int = 5,
    a: float = 1.0,
    b: float = 1.0,
    initial_lr: float = 1.0,
    verbose: bool = False,
) -> np.ndarray:
    rows = graph.row.astype(np.int32)
    cols = graph.col.astype(np.int32)
    vals = graph.data.astype(np.float32)

    # scale vals to [0,1] per epoch (higher weight = more frequent sampling)
    max_val = vals.max() if vals.size > 0 else 1.0
    vals = vals / max_val

    rng_state = np.zeros(1, dtype=np.int64)

    for epoch in range(n_epochs):
        lr = initial_lr * (1.0 - epoch / n_epochs)
        _optimize_layout_epoch(
            embedding, rows, cols, vals,
            n_neg_samples, a, b, lr, rng_state, 1,
        )
        if verbose and (epoch % max(1, n_epochs // 10) == 0):
            print(f"  epoch {epoch}/{n_epochs}  lr={lr:.4f}")

    return embedding
