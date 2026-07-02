"""
Benchmark: umap-metal vs umap-learn on synthetic data.
Usage: python benchmark.py [--n 20000] [--k 15] [--dim 50]
"""

import argparse
import time
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("--n", type=int, default=10_000)
parser.add_argument("--k", type=int, default=15)
parser.add_argument("--dim", type=int, default=50)
parser.add_argument("--epochs", type=int, default=200)
parser.add_argument("--skip-reference", action="store_true")
args = parser.parse_args()

rng = np.random.default_rng(42)
X = rng.standard_normal((args.n, args.dim)).astype(np.float32)

print(f"\n=== Benchmark: n={args.n}, d={args.dim}, k={args.k}, epochs={args.epochs} ===\n")

# --- umap-metal ---
import sys
sys.path.insert(0, "/Users/takaho/Projects/mpsUMAP")
from umap_metal import UMAP as MetalUMAP

t0 = time.perf_counter()
metal = MetalUMAP(
    n_neighbors=args.k, n_components=2, n_epochs=args.epochs,
    random_state=42, verbose=True,
)
emb_metal = metal.fit_transform(X)
t_metal = time.perf_counter() - t0
print(f"\n[umap-metal] total: {t_metal:.2f}s")
print(f"  embedding shape: {emb_metal.shape}  range: [{emb_metal.min():.2f}, {emb_metal.max():.2f}]")

if not args.skip_reference:
    try:
        from umap import UMAP as RefUMAP
        print("\n--- umap-learn (reference) ---")
        t0 = time.perf_counter()
        ref = RefUMAP(n_neighbors=args.k, n_components=2, n_epochs=args.epochs, random_state=42, verbose=False)
        emb_ref = ref.fit_transform(X)
        t_ref = time.perf_counter() - t0
        print(f"[umap-learn]  total: {t_ref:.2f}s")
        print(f"  embedding shape: {emb_ref.shape}  range: [{emb_ref.min():.2f}, {emb_ref.max():.2f}]")
        print(f"\nSpeedup (umap-learn / umap-metal): {t_ref / t_metal:.2f}x")
    except ImportError:
        print("\n[skip] umap-learn not installed. Run: pip install umap-learn")
