"""
Spectral embedding initialization using scipy eigensolver.
"""

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import eigsh


def spectral_layout(graph: coo_matrix, n_components: int, random_state: np.random.RandomState) -> np.ndarray:
    n = graph.shape[0]

    csr = graph.tocsr()
    # normalized Laplacian
    deg = np.asarray(csr.sum(axis=1)).flatten()
    deg_inv_sqrt = np.where(deg > 0, 1.0 / np.sqrt(deg), 0.0)

    # D^{-1/2} A D^{-1/2}
    from scipy.sparse import diags
    D_inv_sqrt = diags(deg_inv_sqrt)
    L_sym = D_inv_sqrt @ csr @ D_inv_sqrt

    k = n_components + 1
    try:
        eigenvalues, eigenvectors = eigsh(
            L_sym, k=k, which="LM",
            v0=random_state.uniform(size=n).astype(np.float32),
            maxiter=n * 5,
        )
    except Exception:
        return random_state.uniform(-1, 1, size=(n, n_components)).astype(np.float32)

    # skip the largest eigenvalue (constant vector)
    order = np.argsort(eigenvalues)[::-1]
    eigenvectors = eigenvectors[:, order]
    embedding = eigenvectors[:, 1 : n_components + 1].astype(np.float32)

    # scale to ~[-10, 10]
    expansion = 10.0 / (np.abs(embedding).max() + 1e-8)
    return embedding * expansion
