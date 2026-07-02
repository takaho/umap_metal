import sys
sys.path.insert(0, "/Users/takaho/Projects/mpsUMAP")

import numpy as np
import pytest
from umap_metal import UMAP


@pytest.fixture
def small_data():
    rng = np.random.default_rng(0)
    return rng.standard_normal((200, 20)).astype(np.float32)


def test_fit_transform_shape(small_data):
    emb = UMAP(n_neighbors=10, n_epochs=10, random_state=0).fit_transform(small_data)
    assert emb.shape == (200, 2)


def test_fit_then_embedding_(small_data):
    model = UMAP(n_neighbors=10, n_epochs=10, random_state=0).fit(small_data)
    assert hasattr(model, "embedding_")
    assert model.embedding_.shape == (200, 2)


def test_n_components(small_data):
    emb = UMAP(n_neighbors=10, n_components=3, n_epochs=10, random_state=0).fit_transform(small_data)
    assert emb.shape == (200, 3)


def test_cosine_metric(small_data):
    emb = UMAP(n_neighbors=10, n_epochs=10, metric="cosine", random_state=0).fit_transform(small_data)
    assert emb.shape == (200, 2)
    assert np.isfinite(emb).all()


def test_random_init(small_data):
    emb = UMAP(n_neighbors=10, n_epochs=10, init="random", random_state=0).fit_transform(small_data)
    assert emb.shape == (200, 2)


def test_embedding_finite(small_data):
    emb = UMAP(n_neighbors=10, n_epochs=50, random_state=42).fit_transform(small_data)
    assert np.isfinite(emb).all(), "embedding contains NaN/Inf"


def test_transform_not_implemented(small_data):
    model = UMAP(n_neighbors=10, n_epochs=10, random_state=0).fit(small_data)
    with pytest.raises(NotImplementedError):
        model.transform(small_data[:5])


def test_sklearn_get_params():
    m = UMAP(n_neighbors=20, n_components=3, metric="cosine")
    params = m.get_params()
    assert params["n_neighbors"] == 20
    assert params["n_components"] == 3
    assert params["metric"] == "cosine"


def test_force_exact_knn():
    rng = np.random.default_rng(1)
    X = rng.standard_normal((300, 10)).astype(np.float32)
    emb = UMAP(n_neighbors=10, n_epochs=10, force_exact_knn=True, random_state=0).fit_transform(X)
    assert emb.shape == (300, 2)
    assert np.isfinite(emb).all()


def test_mlx_layout(small_data):
    emb = UMAP(n_neighbors=10, n_epochs=20, use_mlx_layout=True, random_state=0).fit_transform(small_data)
    assert emb.shape == (200, 2)
    assert np.isfinite(emb).all()


def test_cpu_layout_fallback(small_data):
    emb = UMAP(n_neighbors=10, n_epochs=20, use_mlx_layout=False, random_state=0).fit_transform(small_data)
    assert emb.shape == (200, 2)
    assert np.isfinite(emb).all()


def test_mlx_layout_3d():
    rng = np.random.default_rng(2)
    X = rng.standard_normal((200, 20)).astype(np.float32)
    emb = UMAP(n_neighbors=10, n_components=3, n_epochs=20, use_mlx_layout=True, random_state=0).fit_transform(X)
    assert emb.shape == (200, 3)
    assert np.isfinite(emb).all()


def test_mlx_nndescent_large():
    """MLX NN-Descent path (n > EXACT_KNN_THRESHOLD)."""
    from umap_metal.knn_nndescent import knn_mlx_nndescent
    rng = np.random.default_rng(7)
    X = rng.standard_normal((25_000, 20)).astype(np.float32)
    idx, dist = knn_mlx_nndescent(X, k=10, n_iter=3, n_trees=5)
    assert idx.shape == (25_000, 10)
    assert dist.shape == (25_000, 10)
    assert (idx >= 0).all()
    assert np.isfinite(dist).all()


def test_nndescent_recall():
    """MLX NN-Descent should achieve ≥70% recall vs exact kNN."""
    from umap_metal.knn import knn_mlx
    from umap_metal.knn_nndescent import knn_mlx_nndescent
    rng = np.random.default_rng(99)
    X = rng.standard_normal((3_000, 30)).astype(np.float32)
    idx_exact, _ = knn_mlx(X, k=15, force_exact=True)
    idx_approx, _ = knn_mlx_nndescent(X, k=15, n_iter=5, n_trees=10)
    recall = sum(
        len(set(idx_exact[i]) & set(idx_approx[i].tolist()))
        for i in range(3000)
    ) / (3000 * 15)
    assert recall >= 0.70, f"recall too low: {recall:.3f}"
