#!/usr/bin/env python3
"""Benchmark several branches at once: one git worktree and one pinned core per branch.

    python scripts/batch.py --cores 4-9 exp/T1-lazy-plot exp/T2-lu-reuse exp/T7-xla-flags
    python scripts/batch.py --cores 4-9 --runs 1 exp/T2-lu-reuse exp/T4-grouped   # quick pass/fail

Parallel runs share caches and memory bandwidth, so use these numbers to rank and reject.
Final numbers come from bench.py runs one at a time on an idle machine (PLAN.md Block 5).
Worktrees live in <repo>/.worktrees/<tag> and are reused (re-checked-out) on later batches.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PEAK_GB_PER_RUN = 15  # baseline peaks ~14.4 GB; lower this once T2 lands


def parse_cores(text: str) -> list[int]:
    cores = []
    for part in text.split(","):
        start, _, end = part.partition("-")
        cores.extend(range(int(start), int(end or start) + 1))
    return cores


def available_gb() -> float:
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) / 1024 ** 2
    return float("inf")


def prepare_worktree(ref: str, tag: str) -> Path:
    path = ROOT / ".worktrees" / tag
    if path.exists():
        subprocess.run(["git", "-C", str(path), "checkout", "--detach", "--quiet", ref], check=True)
    else:
        subprocess.run(["git", "-C", str(ROOT), "worktree", "add", "--detach", "--quiet", str(path), ref], check=True)
    return path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("refs", nargs="+", help="Branches or commits to measure")
    parser.add_argument("--cores", required=True, help="Cores to use, e.g. 4-9 or 4,6,8")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--peak-gb", type=float, default=PEAK_GB_PER_RUN, help="Memory budget per concurrent run")
    parser.add_argument("--suffix", default="", help="Appended to every tag, e.g. -r2")
    args = parser.parse_args()

    cores = parse_cores(args.cores)
    max_parallel = max(1, min(len(cores), int(available_gb() // args.peak_gb)))
    print(f"{len(args.refs)} refs, {len(cores)} cores, up to {max_parallel} at once", flush=True)

    queue = [(ref, ref.split("/")[-1] + args.suffix) for ref in args.refs]
    running: dict[int, tuple[subprocess.Popen, str]] = {}
    results: dict[str, int] = {}
    free = list(cores)

    while queue or running:
        while queue and free and len(running) < max_parallel:
            ref, tag = queue.pop(0)
            core = free.pop(0)
            path = prepare_worktree(ref, tag)
            cmd = [sys.executable, str(HERE / "bench.py"), "--tag", tag, "--core", str(core),
                   "--runs", str(args.runs), "--repo", str(path), "--force", "--notes", f"batch ref={ref}"]
            running[core] = (subprocess.Popen(cmd), tag)
        time.sleep(2)
        for core, (proc, tag) in list(running.items()):
            if proc.poll() is not None:
                results[tag] = proc.returncode
                free.append(core)
                del running[core]

    print("\nBatch summary (details in results/results.csv):")
    for tag, code in results.items():
        print(f"  {tag:<30} {'OK' if code == 0 else 'REJECT'}")
    return 0 if all(code == 0 for code in results.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
