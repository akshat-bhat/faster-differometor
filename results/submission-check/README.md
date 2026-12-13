# Fresh-clone check of the submitted code

We cloned the commit we submit into an empty folder and installed it exactly as Feyer's README says, into a new virtual environment. Then we ran both benchmarks and all our checks. Nothing from our development environment was reused.

- **Commit:** `552050e`. The simulator code (`differometor/`) is identical to the final submission; later commits change only documentation and results. The public repository is a squashed snapshot of this commit, so the hashes here come from our development history and Feyer's repository and don't resolve in it.
- **Machine:** AMD EPYC 9334, pinned to one logical CPU (`taskset` plus `--cpus 1`), one run at a time.
- **Software:** Python 3.12, packages from `requirements.txt` (jax 0.9.0, jaxlib 0.9.0, numpy 2.5.5, scipy 1.18.1).
- **Date:** 22 November 2026.

| Step | Result |
|---|---|
| `python -m pip install -r requirements.txt && python -m pip install -e .` | OK; working tree still clean afterwards |
| `python start_here.py` | OK |
| `python benchmark.py --cpus 1 --repeats 3`, 5 fresh processes | **PASS** ×5. Complete first-run total 0.681 / 0.655 / 0.649 / 0.660 / 0.653 s, **median 0.655 s** |
| `python benchmark_aligo.py --cpus 1 --repeats 3`, 3 fresh processes | **PASS** ×3. 0.523 / 0.519 / 0.522 s, **median 0.522 s** |
| Original simulator (Feyer commit `83f8d2f`), aLIGO, same environment | PASS, 20.83 s (one process), so **40×** on aLIGO |
| `scripts/compare.py`: example arrays vs the original (`results/baseline.npz`) | ARRAYS PASS (gradient relative difference 8.7e-8) |
| `scripts/compare.py`: aLIGO arrays vs the original run above | ARRAYS PASS (gradient relative difference 7.0e-12) |
| `scripts/compare.py`: arrays vs the previous version without the XLA setting | **identical**: every difference is 0 |
| `scripts/check_equivalence.py` | UNIT, DETECTOR, KERNELS, WORKLOAD: all PASS |
| `scripts/check_setups.py` | SETUPS PASS |

**A/B test of the XLA setting.** The previous version (`c38eecd`, without the setting) and the final version ran alternately in the same environment, so drift on the shared host affects both equally:

| | Previous version | Final version |
|---|---:|---:|
| `benchmark.py`, median of 5 | 0.726 s | **0.655 s** |
| XLA trace/lower + compile, median | 0.225 s | 0.154 s |
| Warm evaluation, median | 0.120 s | 0.120 s |
| `benchmark_aligo.py`, median of 3 | 0.595 s | **0.522 s** |
| `xla_flags` in the report | none | `--xla_backend_optimization_level=0` |

With `DIFFEROMETOR_XLA_DEFAULTS=1` the setting is skipped (the report shows no `xla_flags`).

The headline numbers in `SUBMISSION.md` come from the ledger (`scripts/bench.py`, 3 fresh processes: median 0.656 s), which agrees with these runs.

**Files**
- `benchmark-run{1..5}.json`, `.png`, `.txt`: report, phase plot and console output of each `benchmark.py` run (final version).
- `aligo-run{1,2,3}.*`: the same for `benchmark_aligo.py`.
- `aligo-original.*`: the original simulator on aLIGO.
- `previous-version-run{1..5}.json`: the A/B runs of the version without the XLA setting.
- `compare-*.txt`, `check-*.txt`, `start_here.txt`: outputs of the checks.

The array files (`.npz`) are not included. Pass `--save-arrays` to regenerate them.
