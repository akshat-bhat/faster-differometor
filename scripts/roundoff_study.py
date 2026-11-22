#!/usr/bin/env python3
"""Accuracy against an extended-precision reference, for the original and the new solvers.

    python scripts/roundoff_study.py            # all non-trivial setups (a few minutes)

The signal systems are extremely badly scaled, so "agrees with the original code"
is not the same as "accurate". For each setup this computes a reference answer by
solving every signal system with mixed-precision iterative refinement (residuals in
80-bit extended precision, corrections with dense LAPACK LU, 8 fixed steps). This is a
high-precision reference, not a proven exact answer: with condition numbers up to ~1e30,
convergence is not guaranteed and the script does not test it. It then reports the max |log sensitivity| distance from
that answer for:

    original    : original dense JAX implementation (simulate_reference)
    dense       : host pipeline with dense LAPACK LU (same assembly as the new engine)
    sparse      : host pipeline with SuperLU, no refinement
    sparse+ref  : host pipeline with SuperLU and one refinement step (the submitted engine)
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
import numpy as np
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import differometor as df  # noqa: E402
from differometor import host  # noqa: E402
from differometor.setups import constrain_inter_grid_cell_spaces  # noqa: E402
from differometor.simulate import run_build_step_reference, simulate_reference  # noqa: E402
from check_setups import cases, initial_values  # noqa: E402


class DenseLU:
    def __init__(self, matrix):
        import scipy.linalg
        self._solve = scipy.linalg.lu_solve
        self.factors = scipy.linalg.lu_factor(matrix)

    def solve(self, rhs, trans="N"):
        return self._solve(self.factors, rhs, trans={"N": 0, "T": 1, "H": 2}[trans])


class ExtendedLU(DenseLU):
    """Mixed-precision refinement: residuals in extended precision -> high-precision reference."""

    def __init__(self, matrix):
        super().__init__(matrix)
        self.extended = matrix.astype(np.clongdouble)

    def solve(self, rhs, trans="N"):
        a = {"N": self.extended, "T": self.extended.T, "H": np.conj(self.extended).T}[trans]
        b = np.asarray(rhs).astype(np.clongdouble)
        x = super().solve(np.asarray(rhs), trans).astype(np.clongdouble)
        for _ in range(8):
            x = x + super().solve((b - a @ x).astype(np.complex128), trans).astype(np.clongdouble)
        return x.astype(np.complex128)


def dense_factorize_with(cls):
    def factorize(plan, values):
        out = []
        for row in values:
            matrix = np.zeros((plan.signal_size, plan.signal_size), dtype=np.complex128)
            matrix[plan.a_rows, plan.a_columns] = row
            out.append(cls(matrix))
        return out
    return factorize


def log_sensitivity(builder, simulate, setup, pairs, freqs):
    arrays, ports, *_ = builder(setup, [("f", "frequency")], freqs, pairs)
    ports = jnp.asarray(ports)
    carrier, signal, noise = jax.jit(lambda p: simulate(**dict(arrays, optimized_parameters=p)))(
        initial_values(setup, pairs))
    signals = df.signal_detector(carrier, signal)[ports]
    detected = signals.squeeze() if ports.shape[0] == 1 else signals[0] - signals[1]
    return np.log(np.asarray((noise / jnp.abs(detected)).squeeze()))


def main():
    freqs = jnp.asarray(np.logspace(1, np.log10(5000), 60))
    fixture = json.loads((ROOT / "examples/data/uifo_800_3000.json").read_text())
    benchmark_setup = df.Setup.from_data(fixture)
    selected = [c for c in cases() if c[0].startswith("voyager") or c[0].endswith(".json")]
    selected.append(("benchmark uifo_800_3000", benchmark_setup, constrain_inter_grid_cell_spaces(
        benchmark_setup.parameters, ["reflectivity", "tuning", "db", "angle", "power", "mass", "length"])))

    factorize, refined_solve = host._factorize, host.SparseSystem.solve
    for name, setup, pairs in selected:
        host._factorize = dense_factorize_with(ExtendedLU)
        truth = log_sensitivity(df.run_build_step, df.simulate, setup, pairs, freqs)
        results = {"original": log_sensitivity(run_build_step_reference, simulate_reference, setup, pairs, freqs)}
        host._factorize = dense_factorize_with(DenseLU)
        results["dense"] = log_sensitivity(df.run_build_step, df.simulate, setup, pairs, freqs)
        host._factorize = factorize
        host.SparseSystem.solve = lambda self, rhs, trans="N": self._solve_once(np.asarray(rhs, np.complex128), trans)
        results["sparse"] = log_sensitivity(df.run_build_step, df.simulate, setup, pairs, freqs)
        host.SparseSystem.solve = refined_solve
        results["sparse+ref"] = log_sensitivity(df.run_build_step, df.simulate, setup, pairs, freqs)
        print(f"{name:34s} " + "  ".join(f"{k} {np.max(np.abs(v - truth)):.1e}" for k, v in results.items()),
              flush=True)


if __name__ == "__main__":
    main()
