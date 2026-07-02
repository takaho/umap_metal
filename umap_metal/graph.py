"""
Fuzzy simplicial set construction from kNN graph.
Based on the UMAP paper: smooth kNN distances -> membership strengths.
"""

import numpy as np
from scipy.sparse import coo_matrix
from numba import njit


SMOOTH_K_TOLERANCE = 1e-5
MIN_K_DIST_SCALE = 1e-3
NPY_INFINITY = np.inf


@njit(fastmath=True)
def _smooth_knn_dist(distances: np.ndarray, k: int, n_iter: int = 64) -> tuple:
    """Binary search for rho and sigma per point."""
    n = distances.shape[0]
    rho = np.zeros(n, dtype=np.float32)
    sigma = np.zeros(n, dtype=np.float32)
    target = np.log2(k)

    for i in range(n):
        row = distances[i]
        # rho = distance to nearest true neighbor
        non_zero = row[row > 0.0]
        rho[i] = non_zero[0] if len(non_zero) > 0 else 0.0

        lo, hi, mid = 0.0, NPY_INFINITY, 1.0

        for _ in range(n_iter):
            psum = 0.0
            for j in range(1, len(row)):
                d = row[j] - rho[i]
                psum += np.exp(-max(0.0, d) / mid) if mid > 0 else (1.0 if d <= 0 else 0.0)

            if abs(psum - target) < SMOOTH_K_TOLERANCE:
                break
            if psum > target:
                hi = mid
                mid = (lo + hi) / 2.0
            else:
                lo = mid
                mid = hi * 2.0 if hi == NPY_INFINITY else (lo + hi) / 2.0

        sigma[i] = mid

    return rho, sigma


def compute_membership_strengths(
    knn_indices: np.ndarray,
    knn_dists: np.ndarray,
    n_neighbors: int,
) -> coo_matrix:
    """
    Convert kNN graph to fuzzy simplicial set (COO sparse matrix).
    """
    n = knn_indices.shape[0]
    rho, sigma = _smooth_knn_dist(knn_dists, n_neighbors)

    rows, cols, vals = [], [], []

    for i in range(n):
        for j_idx in range(n_neighbors):
            j = knn_indices[i, j_idx]
            d = knn_dists[i, j_idx]
            d_shifted = d - rho[i]
            s = sigma[i]
            v = np.exp(-max(0.0, d_shifted) / s) if s > 0 else (1.0 if d_shifted <= 0 else 0.0)
            rows.append(i)
            cols.append(j)
            vals.append(v)

    rows = np.array(rows, dtype=np.int32)
    cols = np.array(cols, dtype=np.int32)
    vals = np.array(vals, dtype=np.float32)

    result = coo_matrix((vals, (rows, cols)), shape=(n, n))

    # symmetrize: max(A, A^T)
    result_T = result.T.tocsr()
    result_csr = result.tocsr()
    sym = result_csr.maximum(result_T).tocoo()

    return sym
