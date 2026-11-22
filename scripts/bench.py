#!/usr/bin/env python3
"""Measure one checkout: N fresh benchmark processes pinned to one core, full array check, one ledger row.

Run with the venv active, on Linux (the AMD instance):

    python scripts/bench.py --tag baseline --core 2 --baseline      # once, on unmodified main
    python scripts/bench.py --tag T2-lu-reuse --core 5              # any candidate checkout
    python scripts/bench.py --tag T2 --core 5 --runs 1              # quick pass/fail while iterating

Each run is a fresh Python process (first-run time is what is scored). The child is pinned to
--core before it starts, so benchmark.py's own `--cpus 1` keeps it there; parallel runs therefore
land on different cores. Outputs go to <main repo>/runs/<tag>/ and one row to results/results.csv.
Exit code is 0 only if the official benchmark PASSes on every run and all arrays match baseline.
"""
from __future__ import annotations

import argparse
import os
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compare  # noqa: E402


def git(repo: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()


def main_repo_root(repo: Path) -> Path:
    """The primary checkout, even when `repo` is a git worktree; shared results live there."""
    common = Path(git(repo, "rev-parse", "--git-common-dir"))
    if not common.is_absolute():
        common = (repo / common).resolve()
    return common.parent


def run_once(repo: Path, core: int, repeats: int, json_path: Path, log_path: Path, npz_path: Path | None) -> tuple[int, float]:
    """Run benchmark.py in a fresh process; return (exit code, peak RSS in GB)."""
    cmd = [sys.executable, str(repo / "benchmark.py"), "--cpus", "1", "--repeats", str(repeats),
           "--output", str(json_path), "--plot", str(json_path.with_suffix(".png"))]
    if npz_path is not None:
        cmd += ["--save-arrays", str(npz_path)]
    env = dict(os.environ, PYTHONPATH=str(repo))  # import this checkout's differometor, even from a worktree
    with log_path.open("w") as log:
        child = subprocess.Popen(cmd, cwd=repo, env=env, stdout=log, stderr=subprocess.STDOUT,
                                 preexec_fn=lambda: os.sched_setaffinity(0, {core}))
        _, status, usage = os.wait4(child.pid, 0)
        child.returncode = os.waitstatus_to_exitcode(status)
    return child.returncode, usage.ru_maxrss / 1024 ** 2  # ru_maxrss is KiB on Linux


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tag", required=True, help="Experiment name, e.g. T2-lu-reuse")
    parser.add_argument("--core", type=int, required=True, help="Logical CPU to pin every run to")
    parser.add_argument("--runs", type=int, default=3, help="Fresh-process runs (median is reported)")
    parser.add_argument("--repeats", type=int, default=3, help="benchmark.py --repeats (min 3)")
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1], help="Checkout to measure")
    parser.add_argument("--baseline", action="store_true", help="Store this run's arrays as results/baseline.npz")
    parser.add_argument("--force", action="store_true", help="Allow overwriting baseline.npz / an existing runs/<tag>")
    parser.add_argument("--allow-dirty", action="store_true", help="Measure uncommitted changes (row is marked modified)")
    parser.add_argument("--notes", default="", help="Free text stored in the ledger")
    args = parser.parse_args()

    if not hasattr(os, "sched_setaffinity"):
        parser.error("Linux only (needs CPU affinity). Run on the AMD instance or in WSL.")
    if args.core not in os.sched_getaffinity(0):
        parser.error(f"Core {args.core} is not available to this process.")

    repo = args.repo.resolve()
    root = main_repo_root(repo)
    out = root / "runs" / args.tag
    baseline_npz = root / "results" / "baseline.npz"
    ledger = root / "results" / "results.csv"

    if git(repo, "status", "--porcelain", "--untracked-files=no") and not args.allow_dirty:
        parser.error(f"{repo} has uncommitted changes. Commit first (every ledger row must map to a commit).")
    if out.exists() and not args.force:
        parser.error(f"{out} exists. Pick a new --tag or pass --force.")
    if args.baseline and baseline_npz.exists() and not args.force:
        parser.error(f"{baseline_npz} exists. Pass --force to replace the reference arrays.")
    if not args.baseline and not baseline_npz.exists():
        parser.error("No results/baseline.npz yet. Run the unmodified code first with --baseline.")

    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    commit = git(repo, "rev-parse", "--short", "HEAD")
    print(f"[{args.tag}] {repo} @ {commit} on core {args.core}: {args.runs} fresh run(s)", flush=True)

    json_paths, peaks, official_pass, failed_total = [], [], True, None
    for index in range(args.runs):
        json_path, log_path = out / f"run{index}.json", out / f"run{index}.log"
        npz_path = out / "arrays.npz" if index == 0 else None
        code, peak = run_once(repo, args.core, args.repeats, json_path, log_path, npz_path)
        peaks.append(peak)
        if code != 0 or not json_path.exists():
            official_pass = False
            failed_total = compare.total_from_log(log_path)
            print(f"[{args.tag}] run {index}: FAIL (exit {code}); see {log_path}", flush=True)
            break
        json_paths.append(json_path)
        print(f"[{args.tag}] run {index}: {compare.summarize_runs([json_path])['median_total']:.3f} s, "
              f"peak {peak:.1f} GB", flush=True)

    row = {
        "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "host": platform.node(), "tag": args.tag, "commit": commit, "core": args.core,
        "runs": len(json_paths), "official_pass": official_pass,
        "peak_mem_gb": round(max(peaks), 2) if peaks else None, "notes": args.notes,
    }

    arrays_result = None
    if official_pass:
        summary = compare.summarize_runs(json_paths)
        row.update({k: summary[k] for k in ("median_total", "min_total", "max_total", "median_compile",
                                             "warm_median", "max_log_error", "modified")})
        row.update({f"p_{k}": v for k, v in summary["phases"].items()})
        if args.baseline:
            baseline_npz.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(out / "arrays.npz", baseline_npz)
            print(f"[{args.tag}] stored reference arrays at {baseline_npz}")
        arrays_result = compare.compare_arrays(out / "arrays.npz", baseline_npz)
        row.update(arrays_pass=arrays_result["arrays_pass"], grad_norm_rel=arrays_result["grad_norm_rel"],
                   grad_worst_ratio=arrays_result["grad_worst_ratio"], phys_worst_ratio=arrays_result["phys_worst_ratio"])
        reference = summary["median_total"] if args.baseline else compare.baseline_median(ledger, platform.node())
        if reference:
            row["speedup_vs_baseline"] = round(reference / summary["median_total"], 3)
    else:
        row.update(arrays_pass=False, median_total=failed_total)

    compare.append_row(ledger, row)

    print()
    if arrays_result:
        print(compare.format_report(arrays_result))
    ok = official_pass and bool(arrays_result and arrays_result["arrays_pass"])
    total = row.get("median_total")
    speed = f", {row['speedup_vs_baseline']}x vs baseline" if row.get("speedup_vs_baseline") else ""
    print(f"[{args.tag}] {'OK' if ok else 'REJECT'}: median total "
          f"{total if total is None else f'{total:.3f} s'}{speed}. Ledger: {ledger}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
