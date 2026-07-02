"""
MLX-accelerated layout optimization using a node-centric approach.

Key insight: instead of iterating over edges and scattering gradients,
we reformulate as a node-centric gather-reduce:

  For each node i:
    attractive_force[i] = sum over k neighbors of attract(i, neighbor_j)
    repulsive_force[i]  = sum over n_neg random nodes of repel(i, neg_k)
    emb[i] += lr * (attractive_force[i] + repulsive_force[i])

This is purely gather + reduce, which maps perfectly to GPU parallelism
with no scatter/atomic operations required.

The trade-off vs edge-centric SGD: synchronous updates (like batch SGD)
instead of sequential. Convergence behavior is slightly different but
empirically produces equivalent quality embeddings.
"""

from __future__ import annotations

import math
import numpy as np
import mlx.core as mx
from scipy.sparse import coo_matrix


def _build_dense_neighbor_arrays(
    graph: coo_matrix,
    knn_indices: np.ndarray,
    knn_dists: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Convert COO sparse graph back to dense (N, k) neighbor arrays
    aligned with the kNN structure for GPU-friendly access.

    Uses the symmetrized graph weights where available, falling back
    to kNN distances otherwise.
    """
    n, k = knn_indices.shape
    csr = graph.tocsr()

    weights = np.zeros((n, k), dtype=np.float32)
    for i in range(n):
        row = csr.getrow(i)
        for j_pos, j in enumerate(knn_indices[i]):
            idx = row.indices == j
            if idx.any():
                weights[i, j_pos] = float(row.data[idx][0])
            else:
                # neighbor not in symmetrized graph → use distance-based fallback
                d = knn_dists[i, j_pos]
                weights[i, j_pos] = math.exp(-d) if d > 0 else 1.0

    return knn_indices.astype(np.int32), weights


def _epoch_mlx(
    emb: mx.array,
    nbr_idx: mx.array,    # (N, k) int32
    nbr_w: mx.array,      # (N, k) float32
    a: float,
    b: float,
    lr: float,
    n_neg: int,
) -> mx.array:
    n, dim = emb.shape
    k = nbr_idx.shape[1]

    # ---------- attractive forces ----------
    # Gather neighbor embeddings: (N, k, dim)
    neighbors = emb[nbr_idx.reshape(-1)].reshape(n, k, dim)
    ei = mx.broadcast_to(emb[:, None, :], (n, k, dim))

    diff_pos = ei - neighbors                             # (N, k, dim)
    dist_sq = (diff_pos * diff_pos).sum(axis=-1)         # (N, k)
    dist_sq_safe = mx.maximum(dist_sq, 1e-8)

    denom = 1.0 + a * mx.power(dist_sq_safe, b)
    attr_c = (
        -2.0 * a * b * mx.power(dist_sq_safe, b - 1.0) / denom * nbr_w
    )                                                     # (N, k)
    attr_force = (attr_c[:, :, None] * diff_pos).sum(axis=1)  # (N, dim)
    attr_force = mx.clip(attr_force, -4.0, 4.0)

    # ---------- repulsive forces ----------
    neg_idx = mx.array(np.random.randint(0, n, size=(n * n_neg,), dtype=np.int32))
    neg_emb = emb[neg_idx].reshape(n, n_neg, dim)        # (N, n_neg, dim)
    ei_rep = mx.broadcast_to(emb[:, None, :], (n, n_neg, dim))

    diff_rep = ei_rep - neg_emb                           # (N, n_neg, dim)
    dist_sq_rep = (diff_rep * diff_rep).sum(axis=-1)     # (N, n_neg)
    dist_sq_rep_safe = mx.maximum(dist_sq_rep, 1e-8)

    denom_rep = a * mx.power(dist_sq_rep_safe, b) + 1.0
    rep_c = 2.0 * b / (dist_sq_rep_safe * denom_rep)    # (N, n_neg)
    rep_force = (rep_c[:, :, None] * diff_rep).sum(axis=1)   # (N, dim)
    rep_force = mx.clip(rep_force, -4.0, 4.0)

    # ---------- update ----------
    emb = emb + lr * (attr_force + rep_force)
    mx.eval(emb)
    return emb


def optimize_layout_mlx(
    embedding: np.ndarray,
    graph: coo_matrix,
    knn_indices: np.ndarray,
    knn_dists: np.ndarray,
    n_epochs: int,
    a: float,
    b: float,
    initial_lr: float = 1.0,
    n_neg_samples: int = 5,
    verbose: bool = False,
) -> np.ndarray:
    """
    GPU-accelerated layout optimization via MLX (node-centric SGD).
    """
    nbr_idx_np, nbr_w_np = _build_dense_neighbor_arrays(graph, knn_indices, knn_dists)

    # Normalize weights to [0, 1]
    nbr_w_np = nbr_w_np / (nbr_w_np.max() + 1e-10)

    emb = mx.array(embedding.copy())
    nbr_idx = mx.array(nbr_idx_np)
    nbr_w = mx.array(nbr_w_np)

    for epoch in range(n_epochs):
        lr = initial_lr * (1.0 - epoch / n_epochs)
        emb = _epoch_mlx(emb, nbr_idx, nbr_w, a, b, lr, n_neg_samples)

        if verbose and epoch % max(1, n_epochs // 10) == 0:
            print(f"  epoch {epoch}/{n_epochs}  lr={lr:.4f}")

    return np.array(emb)
