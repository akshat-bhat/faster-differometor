#!/usr/bin/env python3
"""Block 1 probe: measure before optimizing. Answers the T5 (sparse) go/no-go and sizes T2/T4.

    python scripts/probe.py --core 3            # pinned like the benchmark
    python scripts/probe.py --core 3 --skip-dense

Reports:
  1. Shapes of every prepared simulate() argument (a map of the data).
  2. Structural sparsity of the carrier and signal matrices: base nonzeros plus every position
     update() writes. This is an exact upper bound on the nonzero pattern, with no simulation.
  3. Fill-in of a sparse LU (SciPy SuperLU, COLAMD ordering) on that pattern, and its time,
     versus a dense JAX LU of the same size. This is the T5 decision.
  4. Which component functions update() actually uses vs len(FUNCTIONS). This sizes T4.
"""
from __future__ import annotations

import argparse
import os
import statistics
import sys
import time

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--core", type=int, help="Pin to this logical CPU before JAX starts (Linux)")
parser.add_argument("--skip-dense", action="store_true", help="Skip the dense JAX LU timing")
args = parser.parse_args()
if args.core is not None:
    os.sched_setaffinity(0, {args.core})
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"

import numpy as np  # noqa: E402
import scipy.sparse as sp  # noqa: E402
import scipy.sparse.linalg as spla  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from workload import build_workload, jax, jnp  # noqa: E402
from differometor.components import FUNCTIONS  # noqa: E402


def timed(fn, repeats=5):
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        jax.block_until_ready(fn())
        samples.append(time.perf_counter() - start)
    return statistics.median(samples)


def pattern(matrix, *index_pairs) -> np.ndarray:
    """Boolean nonzero pattern of the square part of an augmented (N, N+1) matrix."""
    base = np.asarray(matrix)
    n = base.shape[0]
    mask = base[:, :n] != 0
    for pair in index_pairs:
        rows, cols = (np.asarray(x).ravel() for x in pair)
        keep = (rows >= 0) & (rows < n) & (cols >= 0) & (cols < n)  # -1 / n is the right-hand side column
        mask[rows[keep], cols[keep]] = True
    return mask


def describe_pattern(name: str, mask: np.ndarray) -> None:
    n = mask.shape[0]
    per_row = mask.sum(axis=1)
    nnz = int(mask.sum())
    rows, cols = np.nonzero(mask)
    bandwidth = int(np.abs(rows - cols).max()) if nnz else 0
    print(f"\n[{name}] n={n}  nnz={nnz}  density={nnz / n**2:.4%}  "
          f"nnz/row mean={per_row.mean():.2f} max={per_row.max()}  bandwidth={bandwidth}  "
          f"diag-only rows={(per_row == 1).sum()}")


def sparse_lu_cost(name: str, mask: np.ndarray) -> float:
    """Factor a random complex matrix with this pattern; return median seconds per factorization."""
    rng = np.random.default_rng(0)
    rows, cols = np.nonzero(mask)
    values = rng.standard_normal(rows.size) + 1j * rng.standard_normal(rows.size)
    n = mask.shape[0]
    matrix = sp.csc_matrix((values, (rows, cols)), shape=(n, n)) + sp.identity(n, format="csc") * 4.0
    samples, lu = [], None
    for _ in range(20):
        start = time.perf_counter()
        lu = spla.splu(matrix, permc_spec="COLAMD")
        samples.append(time.perf_counter() - start)
    fill = lu.L.nnz + lu.U.nnz
    seconds = statistics.median(samples)
    print(f"[{name}] sparse LU: nnz(L+U)={fill} ({fill / n**2:.2%} of dense, fill-in x{fill / mask.sum():.1f}), "
          f"{seconds * 1e3:.3f} ms per factorization")
    return seconds


def main() -> None:
    print(f"JAX {jax.__version__}, devices {jax.devices()}, affinity {sorted(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else '?'}")
    start = time.perf_counter()
    w = build_workload()
    arrays = w["arrays"]
    print(f"Build: {time.perf_counter() - start:.2f} s, {len(w['parameters'])} parameters, {len(w['frequencies'])} frequencies")

    print("\n== 1. simulate() arguments ==")
    for key, value in arrays.items():
        shapes = [tuple(np.shape(v)) for v in value] if isinstance(value, (tuple, list)) else tuple(np.shape(value))
        dtype = getattr(value, "dtype", type(value).__name__)
        print(f"  {key:<38} {str(shapes):<28} {dtype}")

    print("\n== 2./3. Sparsity and LU cost ==")
    carrier = pattern(arrays["carrier_matrix"], arrays["carrier_matrix_indices"])
    signal = pattern(arrays["signal_matrix"], arrays["signal_matrix_indices"], arrays["signal_carrier_placing_indices"])
    describe_pattern("carrier", carrier)
    sparse_lu_cost("carrier", carrier)
    describe_pattern("signal", signal)
    sparse_seconds = sparse_lu_cost("signal", signal)
    n_freq = len(w["frequencies"])

    if not args.skip_dense:
        n = signal.shape[0]
        key = jax.random.PRNGKey(0)
        dense = (jax.random.normal(key, (n_freq, n, n)) + 1j * jax.random.normal(key, (n_freq, n, n))).astype(jnp.complex128)
        lu_batch = jax.jit(jax.vmap(lambda a: jax.lax.linalg.lu(a)[0]))
        jax.block_until_ready(lu_batch(dense))  # compile
        dense_seconds = timed(lambda: lu_batch(dense), repeats=3)
        print(f"\n[signal] dense JAX LU: {dense_seconds:.3f} s for {n_freq} frequencies "
              f"({dense_seconds / n_freq * 1e3:.1f} ms each)")
        print(f"  baseline does 3 LUs per frequency -> ~{3 * dense_seconds:.2f} s of the forward run (baseline forward ~13.3 s)")
        print(f"  T2 (1 LU/frequency)             -> ~{dense_seconds:.2f} s")
        print(f"  T5 sparse LU (SciPy, per freq)   -> ~{sparse_seconds * n_freq:.3f} s, "
              f"{dense_seconds / max(sparse_seconds * n_freq, 1e-12):.0f}x less than one dense pass")

    print("\n== 4. Component functions used by update() ==")
    names = [getattr(f, "__name__", str(f)) for f in FUNCTIONS]
    for stage in ("carrier", "signal", "noise"):
        used = np.asarray(arrays[f"{stage}_function_indices"]).ravel()
        unique, counts = np.unique(used, return_counts=True)
        listing = ", ".join(f"{names[i]}x{c}" for i, c in zip(unique, counts))
        print(f"  {stage:<8} K={used.size:<5} distinct={unique.size}/{len(FUNCTIONS)}: {listing}")
    print("\n  vmap(lax.switch) evaluates all branches for every entry. If 'distinct' is much smaller than")
    print("  len(FUNCTIONS), grouping by function (T4) removes most of the compiled graph.")

    density = signal.sum() / signal.size
    print("\n== Decision ==")
    verdict = "GO for T5 (sparse)" if density < 0.05 else "NO-GO for T5; put Block 3 effort into T3 + T4"
    print(f"  signal density {density:.2%} -> {verdict}")


if __name__ == "__main__":
    main()
