#!/usr/bin/env python3
"""Correctness check of a candidate's saved arrays against our baseline, plus the shared ledger.

The official benchmark only spot-checks one of the 193 gradient entries. This checks every
entry of every saved array. Usable on its own or imported by bench.py.

    python scripts/compare.py runs/T2/arrays.npz                      # vs results/baseline.npz
    python scripts/compare.py cand.npz --baseline other.npz
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
from pathlib import Path

import numpy as np

# Tolerances. Each entry must satisfy |a - b| <= rtol * |b| + atol_frac * max|b|,
# and the whole array must satisfy ||a - b|| / ||b|| <= norm_rtol.
#
# Calibration (2026-11-21, AMD EPYC instance): the signal system has condition number ~1e30,
# so any change in the order of floating-point operations moves the physical outputs by
# ~1e-7 relative, with no change in accuracy:
#   - T2 (same dense LAPACK LU, factors reused for the A^H solve): noise/sensitivity differ
#     from baseline by up to 6.4e-8 relative (worst_ratio 6.4 at the old 1e-8 tolerance);
#   - an independent NumPy/LAPACK dense solve of the same matrices: signal 3.1e-7,
#     noise 1.7e-7, sensitivity 1.8e-7 relative to the JAX baseline;
#   - the official reference itself differs from the baseline by up to 5.4e-6 in log sensitivity.
# The former 1e-8 physics tolerance was below this round-off floor and rejected numerically
# equivalent solvers, so physics arrays use 1e-6 (5-10x above the floor, still 5x tighter
# than the official 1e-5 log-sensitivity check). Gradient tolerances are unchanged.
TOLERANCES = {
    "carrier":     {"rtol": 1e-6, "atol_frac": 1e-9, "norm_rtol": 1e-6},
    "signal":      {"rtol": 1e-6, "atol_frac": 1e-9, "norm_rtol": 1e-6},
    "noise":       {"rtol": 1e-6, "atol_frac": 1e-9, "norm_rtol": 1e-6},
    "sensitivity": {"rtol": 1e-6, "atol_frac": 1e-9, "norm_rtol": 1e-6},
    "powers":      {"rtol": 1e-6, "atol_frac": 1e-9, "norm_rtol": 1e-6},
    "gradient":    {"rtol": 1e-6, "atol_frac": 1e-9, "norm_rtol": 1e-6},
}
EXACT = ("parameters", "frequencies")  # inputs: must be bit-identical

# Phase keys emitted by benchmark.py, in timeline order.
PHASE_KEYS = [
    "imports", "initialize", "load", "build",
    "forward_lower", "forward_compile", "forward",
    "sensitivity_lower", "sensitivity_compile", "sensitivity",
    "gradient_lower", "gradient_compile", "gradient", "host_transfer",
]

LEDGER_COLUMNS = [
    "utc", "host", "tag", "commit", "modified", "core", "runs",
    "official_pass", "arrays_pass", "speedup_vs_baseline",
    "median_total", "min_total", "max_total", "median_compile", "warm_median",
    *[f"p_{key}" for key in PHASE_KEYS],
    "max_log_error", "grad_norm_rel", "grad_worst_ratio", "phys_worst_ratio",
    "peak_mem_gb", "notes",
]

TOTAL_RE = re.compile(r"Complete first-run total \(excluding validation\): ([0-9.]+) s")


def compare_arrays(candidate: Path, baseline: Path) -> dict:
    """Return per-array error metrics and an overall pass flag.

    worst_ratio = max over entries of |a-b| / (rtol*|b| + atol_frac*max|b|); <= 1 passes.
    """
    cand, base = np.load(candidate), np.load(baseline)
    result = {"arrays_pass": True, "failures": [], "arrays": {}}

    for key in EXACT:
        if key in base.files and not np.array_equal(cand[key], base[key]):
            result["arrays_pass"] = False
            result["failures"].append(f"{key}: inputs differ from baseline")

    for key, tol in TOLERANCES.items():
        if key not in base.files:
            continue
        if key not in cand.files:
            result["arrays_pass"] = False
            result["failures"].append(f"{key}: missing from candidate")
            continue
        a, b = np.asarray(cand[key]), np.asarray(base[key])
        if a.shape != b.shape:
            result["arrays_pass"] = False
            result["failures"].append(f"{key}: shape {a.shape} != baseline {b.shape}")
            continue
        if a.dtype.itemsize < b.dtype.itemsize:
            result["arrays_pass"] = False
            result["failures"].append(f"{key}: dtype {a.dtype} narrower than baseline {b.dtype}")
        if not np.isfinite(a).all():
            result["arrays_pass"] = False
            result["failures"].append(f"{key}: non-finite values")
            continue

        diff = np.abs(a - b)
        scale = np.abs(b)
        bound = tol["rtol"] * scale + tol["atol_frac"] * (scale.max() if scale.size else 0.0)
        bound = np.where(bound > 0, bound, np.finfo(np.float64).tiny)
        worst_ratio = float((diff / bound).max()) if diff.size else 0.0
        norm_b = float(np.linalg.norm(b))
        norm_rel = float(np.linalg.norm(a - b) / norm_b) if norm_b > 0 else float(np.linalg.norm(a - b))
        ok = worst_ratio <= 1.0 and norm_rel <= tol["norm_rtol"]
        result["arrays"][key] = {
            "worst_ratio": worst_ratio,
            "norm_rel": norm_rel,
            "max_abs": float(diff.max()) if diff.size else 0.0,
            "worst_index": [int(i) for i in np.unravel_index(int(np.argmax(diff / bound)), diff.shape)] if diff.size else [],
            "pass": ok,
        }
        if not ok:
            result["arrays_pass"] = False
            result["failures"].append(f"{key}: worst_ratio={worst_ratio:.3g} norm_rel={norm_rel:.3g}")

    phys = [v["worst_ratio"] for k, v in result["arrays"].items() if k != "gradient"]
    result["phys_worst_ratio"] = max(phys) if phys else None
    grad = result["arrays"].get("gradient", {})
    result["grad_norm_rel"] = grad.get("norm_rel")
    result["grad_worst_ratio"] = grad.get("worst_ratio")
    return result


def summarize_runs(json_paths: list[Path]) -> dict:
    """Median first-run total and per-phase medians across fresh-process runs."""
    reports = [json.loads(Path(p).read_text()) for p in json_paths]
    totals = [r["timing_seconds"]["end_to_end"] for r in reports]
    compiles = [r["timing_seconds"]["trace_lower_and_compile"] for r in reports]
    warms = [r["timing_seconds"]["runtime_median"] for r in reports]
    phases = {}
    for key in PHASE_KEYS:
        values = [p["seconds"] for r in reports for p in r["phases"] if p["key"] == key]
        phases[key] = statistics.median(values) if values else None
    return {
        "median_total": statistics.median(totals),
        "min_total": min(totals),
        "max_total": max(totals),
        "median_compile": statistics.median(compiles),
        "warm_median": statistics.median(warms),
        "phases": phases,
        "max_log_error": max(r["validation"]["max_absolute_log_sensitivity_error"] for r in reports),
        "commit": reports[0]["source"].get("commit"),
        "modified": reports[0]["source"].get("modified"),
    }


def total_from_log(log_path: Path) -> float | None:
    """Recover the first-run total from a log when validation failed before the JSON was written."""
    match = TOTAL_RE.search(Path(log_path).read_text(errors="replace")) if Path(log_path).exists() else None
    return float(match.group(1)) if match else None


def baseline_median(ledger: Path, host: str, baseline_tag: str = "baseline") -> float | None:
    """Latest passing baseline median on this host, for speedup figures."""
    if not ledger.exists():
        return None
    with ledger.open(newline="") as handle:
        rows = [r for r in csv.DictReader(handle)
                if r["tag"] == baseline_tag and r["host"] == host and r["official_pass"] == "True" and r["median_total"]]
    return float(rows[-1]["median_total"]) if rows else None


def append_row(ledger: Path, row: dict) -> None:
    """Append one row; file lock makes parallel bench.py processes safe."""
    ledger.parent.mkdir(parents=True, exist_ok=True)
    with ledger.open("a", newline="") as handle:
        try:
            import fcntl
            fcntl.flock(handle, fcntl.LOCK_EX)
        except ImportError:  # Windows: no lock, run sequentially there
            pass
        writer = csv.DictWriter(handle, fieldnames=LEDGER_COLUMNS, extrasaction="ignore")
        if handle.tell() == 0:
            writer.writeheader()
        writer.writerow({k: ("" if v is None else v) for k, v in row.items()})


def format_report(result: dict) -> str:
    lines = [f"{'array':<12} {'worst_ratio':>12} {'norm_rel':>11} {'max_abs':>11}  pass"]
    for key, m in result["arrays"].items():
        lines.append(f"{key:<12} {m['worst_ratio']:>12.3g} {m['norm_rel']:>11.3g} {m['max_abs']:>11.3g}  {m['pass']}")
    lines.append("ARRAYS PASS" if result["arrays_pass"] else "ARRAYS FAIL: " + "; ".join(result["failures"]))
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--baseline", type=Path, default=Path(__file__).resolve().parents[1] / "results" / "baseline.npz")
    args = parser.parse_args()
    result = compare_arrays(args.candidate, args.baseline)
    print(format_report(result))
    return 0 if result["arrays_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
