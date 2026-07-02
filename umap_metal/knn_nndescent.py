"""
MLX-accelerated approximate kNN via RP-Tree init + NN-Descent.

Zero Numba JIT — eliminates the 4-6s cold-start penalty of pynndescent.

Pipeline
--------
1. RP-Tree initialization (batched per-leaf MLX distances)
   - Build n_trees binary RP-trees (vectorized numpy, each point gets a bucket code).
   - For each tree, process leaves in batches: gather leaf members, compute
     the L×L pairwise distance matrix on MLX, directly update the kNN heap.
   - No intermediate pair arrays → avoids the 23M-entry sort bottleneck.

2. NN-Descent refinement (n_iter rounds)
   - Forward candidates:  indices[indices]  → (n, k²) numpy fancy index
   - Reverse candidates:  for edge (i→j), j adds i as a candidate  → (n, k)
   - Batch MLX distances for all (node, candidate) pairs per node_batch chunk.
   - Vectorized lex-sort dedup + top-k graph merge (numpy).
"""

from __future__ import annotations

import numpy as np
import mlx.core as mx


_LARGE = np.float32(1e6)   # sentinel for invalid/inf distances


# ──────────────────────────────────────────────────────────────────────────────
# RP-Tree: vectorized binary-tree construction
# ──────────────────────────────────────────────────────────────────────────────

def _build_rp_tree(X: np.ndarray, depth: int) -> np.ndarray:
    """
    Build one RP-tree of given depth.
    Each level splits existing buckets by a per-bucket random hyperplane,
    using the per-bucket mean as threshold (vectorized with np.bincount).

    Returns bucket_ids : (n,) int32 — leaf index ∈ [0, 2^depth)
    """
    n, d = X.shape
    bucket_ids = np.zeros(n, dtype=np.int32)

    for level in range(depth):
        n_buckets = 1 << level
        v = np.random.randn(n_buckets, d).astype(np.float32)

        # Per-point projection using its bucket's hyperplane
        proj = np.einsum("id,id->i", X, v[bucket_ids])    # (n,)

        # Per-bucket mean (vectorized)
        bucket_sum   = np.bincount(bucket_ids, weights=proj.astype(np.float64), minlength=n_buckets)
        bucket_count = np.bincount(bucket_ids, minlength=n_buckets)
        bucket_mean  = (bucket_sum / np.maximum(bucket_count, 1)).astype(np.float32)

        above = (proj > bucket_mean[bucket_ids]).astype(np.int32)
        bucket_ids = bucket_ids * 2 + above

    return bucket_ids


# ──────────────────────────────────────────────────────────────────────────────
# RP-Forest init: per-leaf batched MLX distances → direct kNN update
# ──────────────────────────────────────────────────────────────────────────────

def _rp_forest_init(
    X_mx:       mx.array,
    X:          np.ndarray,
    k:          int,
    n_trees:    int,
    leaf_size:  int,
    leaf_batch: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Initialize kNN graph via RP-Forest.
    Fully vectorized: no Python loop over individual leaf members.
    For each batch of leaves, gathers all members, computes (B, L, L) pairwise
    distances on MLX, then updates the global kNN with _update_graph on the
    (total_members, k+L) merged candidate array — zero per-member Python loops.
    """
    n, d = X.shape
    depth = max(1, int(np.ceil(np.log2(n / leaf_size))))

    indices   = np.full((n, k), -1, dtype=np.int32)
    distances = np.full((n, k), _LARGE, dtype=np.float32)

    for _ in range(n_trees):
        bucket_ids  = _build_rp_tree(X, depth)
        sort_order  = np.argsort(bucket_ids, kind="stable")
        sorted_ids  = bucket_ids[sort_order]
        leaf_bounds = np.concatenate([[0], np.where(np.diff(sorted_ids) != 0)[0] + 1, [n]])
        n_leaves    = len(leaf_bounds) - 1

        for batch_start in range(0, n_leaves, leaf_batch):
            batch_end = min(batch_start + leaf_batch, n_leaves)

            # ── Collect leaves in this batch ──────────────────────────────────
            leaves_in_batch = []
            for li in range(batch_start, batch_end):
                s, e = leaf_bounds[li], leaf_bounds[li + 1]
                if e - s < 2:
                    continue
                leaf = sort_order[s:e]
                if len(leaf) > leaf_size * 2:
                    leaf = leaf[:leaf_size * 2]
                leaves_in_batch.append(leaf)

            if not leaves_in_batch:
                continue

            # ── Batched MLX pairwise distance computation ─────────────────────
            max_L = max(len(lf) for lf in leaves_in_batch)
            B     = len(leaves_in_batch)

            padded_idx = np.zeros((B, max_L), dtype=np.int32)
            valid_mask = np.zeros((B, max_L), dtype=bool)
            for bi, leaf in enumerate(leaves_in_batch):
                L = len(leaf)
                padded_idx[bi, :L] = leaf
                valid_mask[bi, :L] = True

            X_leaves = X_mx[mx.array(padded_idx.ravel())].reshape(B, max_L, d)
            Xi   = X_leaves[:, :, None, :]
            Xj   = X_leaves[:, None, :, :]
            diff_BLL = Xi - Xj
            dists = mx.sqrt(mx.maximum((diff_BLL * diff_BLL).sum(axis=-1), 0.0))
            mx.eval(dists)
            dists_np = np.array(dists, dtype=np.float32)    # (B, max_L, max_L)

            # ── Vectorized kNN update (no per-member Python loop) ─────────────
            for bi, leaf in enumerate(leaves_in_batch):
                L = len(leaf)
                # Distance matrix for this leaf: (L, L), diagonal = _LARGE
                dm = dists_np[bi, :L, :L].copy()
                np.fill_diagonal(dm, _LARGE)

                # Build candidate arrays aligned with _update_graph signature:
                #   candidates: (L, L)  — each row i has all L leaf members as candidates
                #   cand_dists: (L, L)  — distances from leaf[i] to all leaf members
                leaf_cand_idx  = np.tile(leaf, (L, 1)).astype(np.int32)  # (L, L)

                # Current kNN for leaf members: (L, k)
                cur_idx  = indices[leaf]    # (L, k)
                cur_dist = distances[leaf]  # (L, k)

                # Merge via _update_graph (vectorized for all L rows at once)
                new_idx, new_dist = _update_graph(cur_idx, cur_dist, leaf_cand_idx, dm, k)
                indices[leaf]   = new_idx
                distances[leaf] = new_dist

    return indices, distances


# ──────────────────────────────────────────────────────────────────────────────
# NN-Descent helpers (unchanged from Phase 2)
# ──────────────────────────────────────────────────────────────────────────────

def _candidate_distances_mlx(
    X_mx:       mx.array,
    candidates: np.ndarray,   # (n, C) int32, -1 = invalid
    node_batch: int,
    metric:     str,
) -> np.ndarray:
    """Compute distances from each node to its candidates via MLX batch gather-reduce."""
    n, C = candidates.shape
    out = np.full((n, C), _LARGE, dtype=np.float32)

    for bs in range(0, n, node_batch):
        be    = min(bs + node_batch, n)
        b     = be - bs
        chunk = candidates[bs:be]                # (b, C)

        valid      = chunk >= 0
        chunk_safe = np.where(valid, chunk, 0).astype(np.int32)

        X_q  = X_mx[bs:be]                      # (b, d)
        X_c  = X_mx[mx.array(chunk_safe.ravel())].reshape(b, C, -1)  # (b, C, d)

        diff  = X_q[:, None, :] - X_c           # (b, C, d)
        d2    = (diff * diff).sum(axis=-1)       # (b, C)
        dists = mx.sqrt(mx.maximum(d2, 0.0)) if metric == "euclidean" else d2
        mx.eval(dists)

        row = np.array(dists, dtype=np.float32)
        row[~valid]                                                         = _LARGE
        row[chunk_safe == np.arange(bs, be, dtype=np.int32)[:, None]]      = _LARGE
        out[bs:be] = row

    return out


def _update_graph(
    indices:    np.ndarray,
    distances:  np.ndarray,
    candidates: np.ndarray,
    cand_dists: np.ndarray,
    k: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Merge current kNN with new candidates (vectorized lex-sort dedup + top-k)."""
    n   = indices.shape[0]
    C   = candidates.shape[1]
    tot = k + C

    comb_idx  = np.concatenate([indices, candidates], axis=1)
    comb_dist = np.concatenate([distances, cand_dists], axis=1)

    # Replace inf/nan with sentinel
    comb_dist = np.where(np.isfinite(comb_dist), comb_dist, _LARGE)

    # Mask self and invalid
    comb_dist[comb_idx == np.arange(n)[:, None]] = _LARGE
    comb_dist[comb_idx < 0]                       = _LARGE

    # Lex-sort by (idx asc, dist asc): duplicates cluster, min-dist first
    dist_int = (comb_dist * 1000).clip(0, (1 << 31) - 1).astype(np.int64)
    lex_key  = comb_idx.astype(np.int64) * (1 << 31) + dist_int

    lex_order = np.argsort(lex_key, axis=1, kind="stable")
    ci = comb_idx[np.arange(n)[:, None], lex_order]
    cd = comb_dist[np.arange(n)[:, None], lex_order]

    # Mark duplicates (same index as previous in sorted order)
    is_dup        = np.zeros((n, tot), dtype=bool)
    is_dup[:, 1:] = ci[:, 1:] == ci[:, :-1]
    is_dup       |= (ci < 0) | (cd >= _LARGE * 0.9)
    cd[is_dup]    = _LARGE

    dist_order = np.argsort(cd, axis=1, kind="stable")
    out_idx  = ci[np.arange(n)[:, None], dist_order[:, :k]]
    out_dist = cd[np.arange(n)[:, None], dist_order[:, :k]]

    return out_idx.astype(np.int32), out_dist.astype(np.float32)


# ──────────────────────────────────────────────────────────────────────────────
# Public entry point
# ──────────────────────────────────────────────────────────────────────────────

def knn_mlx_nndescent(
    data: np.ndarray,
    k: int,
    n_iter: int = 5,
    n_trees: int = 10,
    leaf_size: int | None = None,
    node_batch: int = 2048,
    leaf_batch: int = 128,
    metric: str = "euclidean",
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Approximate kNN: RP-Forest init + NN-Descent with MLX distances.

    No Numba JIT → zero cold-start penalty.

    Parameters
    ----------
    n_iter      : NN-Descent refinement rounds (default 5).
    n_trees     : RP-trees for initialization (default 10).
    leaf_size   : RP-tree target leaf size (default max(15, 2*k)).
    node_batch  : nodes per MLX batch in NN-Descent (GPU memory control).
    leaf_batch  : leaves per MLX call in RP-Forest init.

    Returns
    -------
    indices   : (n, k) int32
    distances : (n, k) float32
    """
    np.random.seed(random_state)
    X = data.astype(np.float32)
    n, d = X.shape
    if leaf_size is None:
        leaf_size = max(15, 2 * k)

    if metric == "cosine":
        norms = np.linalg.norm(X, axis=1, keepdims=True)
        X = X / (norms + 1e-10)

    X_mx = mx.array(X)

    # ── 1. RP-Forest initialization ──────────────────────────────────────────
    indices, distances = _rp_forest_init(
        X_mx, X, k, n_trees, leaf_size, leaf_batch
    )

    # ── 2. NN-Descent refinement (forward + reverse neighbors) ───────────────
    for _ in range(n_iter):
        valid_idx = np.maximum(indices, 0)

        # Forward: neighbors of neighbors (n, k²)
        fwd = valid_idx[valid_idx].reshape(n, k * k).astype(np.int32)

        # Reverse: for edge (i→j), j collects i as a candidate (n, k)
        i_src = np.repeat(np.arange(n, dtype=np.int32), k)
        j_dst = indices.ravel()
        vmask = j_dst >= 0
        i_src_v, j_dst_v = i_src[vmask], j_dst[vmask]

        ord_j     = np.argsort(j_dst_v, kind="stable")
        sj        = j_dst_v[ord_j];  si = i_src_v[ord_j]
        grp_chg   = np.concatenate([[0], np.where(sj[:-1] != sj[1:])[0] + 1])
        grp_sz    = np.diff(np.concatenate([grp_chg, [len(sj)]]))
        rank_in_j = np.arange(len(sj)) - np.repeat(grp_chg, grp_sz)
        mask_k    = rank_in_j < k
        rev       = np.full((n, k), -1, dtype=np.int32)
        rev[sj[mask_k], rank_in_j[mask_k]] = si[mask_k]

        candidates  = np.concatenate([fwd, rev], axis=1)   # (n, k²+k)
        cand_dists  = _candidate_distances_mlx(X_mx, candidates, node_batch, metric)
        indices, distances = _update_graph(indices, distances, candidates, cand_dists, k)

    return indices, distances
