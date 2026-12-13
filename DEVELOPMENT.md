# Faster Differometor: How We Got from 35.8 s to 0.66 s

Development record for the team and our partners: what we did, in what order, why, and how we know it is correct. The judge-facing summary is [SUBMISSION.md](SUBMISSION.md). Every number below comes from fresh processes pinned to one core on the same machine, and all of them are in [results/](results/).

Commit hashes refer to our development history and Feyer's challenge repository ("upstream" below). This public repository is a single squashed snapshot of the submitted commit `552050e`, so those hashes don't resolve here.

## TL;DR

| | Value |
|---|---|
| **Complete first-run total** (development example) | **0.656 s, final** (commit `552050e`, ledger tag `T8-xla-opt0`); 0.743 s before the XLA setting (commit `8d39af7`) |
| Baseline, same machine | 35.82 s, so **55× faster** |
| Other setups (original vs ours) | 53.8–54.2× faster on three variations; **Feyer's aLIGO benchmark: 21.0 s → 0.52 s (40×), PASS at its stricter 1e-6 tolerance**; all arrays match |
| Correctness | Official check **PASS**, max log error 5.374e-6 (same as the baseline to 4 digits), all 193 gradient entries match (8.7e-8) |
| Accuracy | Against a high-precision reference (80-bit refinement): ~80× closer than the original on the example; within 6.4e-10 on the other well-conditioned setups (the original is slightly closer on two of them); closer than the original on the two Voyager cases where it loses accuracy |
| Memory | 14.45 GB → 0.44 GB |
| Files changed | Only `differometor/` (plus our own `scripts/`, `results/`, docs). `benchmark.py`, `examples/` and the fixtures are untouched. |

Machine: AMD EPYC 9334 (Radeon cloud), one logical CPU, Python 3.12, JAX 0.9.0. The judges use an Intel Xeon 8468 with a 44.2 s baseline, so compare ratios, not seconds.

## 1. The challenge

Feyer uses Differometor (Python/JAX) to simulate laser interferometers and compute gradients for an AI design explorer. Faster simulation means more designs explored. The score is the **complete first-run time** of one evaluation: imports, setup, all compilation, forward simulation, sensitivity, the gradient over 193 design variables at 101 frequencies, and result transfer. It runs on **one CPU core**, in double precision, and must pass the correctness checks.

**Rule changes during the hackathon:**
- Upstream commit `2bb437a`: the *final* evaluation uses **a different optical setup, a slight variation of the example**. Anything tuned to the example alone would not count.
- Upstream commit `83f8d2f`: Feyer added a second benchmark, `benchmark_aligo.py` (aLIGO, 29 variables, 20–5000 Hz, 1e-6 tolerance), to check generalization, and refactored `benchmark.py` to run both. We merged it unchanged.

## 2. How we worked

- **Hardware.** An AMD Radeon cloud instance (128 cores, 503 GB RAM). The laptop (16 GB) could not run the 14 GB baseline. The instance's proxy blocks VS Code's server download, and its SSH config blocks port forwarding, so we worked over plain SSH plus JupyterLab instead of VS Code Remote. Code is synced with git through a bare repository on the instance (remote `radeon`).
- **Git.**
  - Remotes: `origin` = team repo, `upstream` = Feyer (pull only), `radeon` = instance.
  - Branches: one per experiment (`exp/T2…T7`). `main` only receives measured, verified wins.
- **Measurement harness** (`scripts/`):
  - `bench.py` runs 3 fresh processes pinned to one core, compares every array against the baseline, and appends one row to the ledger `results/results.csv`.
  - `batch.py` measures several branches in parallel worktrees.
  - `compare.py` checks every array entry by entry.
- **Rule:** a change only counts if `benchmark.py` prints PASS *and* every output array matches the baseline, all 193 gradient entries included. The official check only spot-checks one gradient entry.

## 3. Timeline of experiments

| # | Idea / finding | Measured | Decision |
|---|---|---|---|
| 0 | Baseline on our machine | 35.82 s (19.5 s of it compile) | Reference for everything |
| 1 | **Probe the matrix.** 751×751 signal system, 2,533 non-zeros (0.45 % dense), same pattern at all frequencies, condition number ~1e30 | Sparse LU 0.8 ms vs dense 25 ms per factorization | Sparse is the big lever; accuracy needs care |
| 2 | **T2:** reuse one dense LU for all three solves per frequency | 33.4 s (−6.5 %) | Kept as a lesson: compile time, not the solve, dominates |
| 3 | **Profile compile.** `vmap(lax.switch)` compiles all 19 component functions for every entry (5–7.5k lines of compiler IR), but only 3/11/3 functions are used per stage | Forward+gradient compile 19 s | Make the structure static |
| 4 | **T5a:** static `SimulationPlan`, sparse values, SuperLU via callback with an exact adjoint | Run 9.5 s → 0.15 s, but **compile still 8 s** | The physics itself is too expensive to compile |
| 5 | Real-valued inputs instead of complex ones | Compile 7.5 → 4.2 s | Not enough. Stop compiling the physics. |
| 6 | **T5 host engine.** Trace each component once into a jaxpr, run it with a NumPy interpreter (values plus derivatives), assemble and solve on the host, hand-written adjoint reverse pass, one `custom_vjp` around `pure_callback` | **1.743 s** | Breakthrough (20×) |
| 7 | Build step used eager JAX: 63 tiny XLA compiles, 0.46 s | → NumPy build: 1.05 s | Kept |
| 8 | Load SuperLU's compiled core directly instead of all of `scipy.sparse.linalg` | 0.975 s | Kept |
| 9 | `signal_detector` / `power_detector` as host callbacks with exact gradient rules (cheaper to compile in the readout) | **0.815 s** (T5b) | Kept |
| 10 | Jacobians only along inputs the design variables can reach (`custom_vjp` `perturbed` flags); SuperLU block-size tuning | 0.755 s | Kept |
| 11 | Interpreter's own forward-mode rules on forward-only jaxprs (cheaper tracing); `prepare_arrays` in NumPy | 0.71 s | Kept |
| 12 | **Accuracy study.** Against a high-precision reference (80-bit refinement), plain sparse LU lost accuracy on Voyager and `uifo_20_5000` | Fixed with **one step of iterative refinement** (+25 ms) | **0.737 s (T6)**; ~80× closer to the reference than the original on the example |
| 13 | **Rule change → overfitting check.** Build-time interpreter coverage check with JAX fallback; NaN instead of an exception for singular systems; timing on setup variations | 47–48× on variations | **0.743 s (T7, final)** |
| 14 | **Feyer's aLIGO benchmark** (merged their new harness unchanged; no code changes needed) | 21.0 s → 0.609 s (34.5×), PASS at 1e-6; original benchmark still 0.739 s with the new harness | Confirms generalization |
| 15 | **XLA backend optimization level 0**, after Feyer confirmed in #feyer: "Anything that preserves the outputs and works on more than one optical setup is OK." | A/B over 5 alternating fresh runs: 0.726 → 0.655 s; aLIGO 0.595 → 0.522 s; outputs bit-for-bit identical | **0.656 s (T8, final)** |
| 16 | **Feyer: the final evaluation uses an unknown topology similar to the first benchmark.** 11 new random UIFO grids from the repository's generator (3×3 ×8, 2×2 ×2, 4×4 ×1), compared with the original | 10 match to ≤5e-8. Seed 1 differs by 2.1e-6, where the original is 2.1e-6 off a high-precision reference and ours 5e-13. 53–54× faster on new 3×3 grids | No code change needed |

**Tried and not adopted:**
- **Matrix equilibration** gave no gain on top of refinement.
- **Pre-permuted NATURAL column ordering** and **`disable_jit` tracing** gave marginal or no gains.

**Tolerance recalibration.** Our harness originally demanded 1e-8 agreement. Even T2, the same dense solver with its LU factors reused, fails that, because of round-off on a 1e30-conditioned system. Physics tolerances are now 1e-6, 10× tighter than the official check. The reasoning is recorded in `scripts/compare.py`.

## 4. Final architecture

```
run_build_step(setup)                                  [build, ~0.10 s]
  build() in NumPy -> index arrays
  make_simulation_arrays -> static SimulationPlan:
      component groups, sparsity pattern (CSC), carrier coupling, conjugation blocks
      HostEngine: one traced jaxpr per component function (NumPy-interpretable)

simulate(**arrays)  = jax.custom_vjp( pure_callback )  [XLA compiles ~2 callbacks]
  forward (NumPy/SciPy):
      parameters -> component values + Jacobians (jaxpr interpreter, forward mode)
      carrier: dense 286x286 LAPACK solve
      signal: per frequency, ONE SuperLU factorization (+1 refinement step):
              x = A^-1 b (signal), w = A^-H s (noise weights)
      noise = sqrt(k * w^H M w)            (replaces the original's third solve)
  reverse (adjoint method, reuses factors and Jacobians):
      lambda = A^-T x_bar, mu = conj(A^-1 conj(w_bar)) -> matrix-entry cotangents
      -> component Jacobians -> design-variable gradient
  fallback: traced sparse JAX path if a component is outside the interpreter's coverage
```

`components.py` stays the single source of truth for the physics. Derivatives still come from JAX tracing; JAX just no longer has to *compile* the physics.

## 5. Evidence of correctness

| Check | Script | Result |
|---|---|---|
| Official benchmark | `benchmark.py` | PASS, log error 5.374e-6 (= baseline) |
| Every array, every entry vs baseline | `compare.py` | PASS, gradient 8.7e-8, worst ratio 0.38 of tolerance |
| Gradient rules and NumPy interpreter vs JAX | `check_equivalence.py` | ~1e-16 for all 15 components; full gradients w.r.t. parameters and frequencies match |
| 10 other setup/mode combinations (Voyager, aLIGO, random UIFO, `uifo_20_5000`) | `check_setups.py` | 8 of 10 agree with the original to ≤1e-7. The 2 balanced-readout Voyager cases differ (4e-6 and 0.15 in log sensitivity); the reference indicates the original is the inaccurate one there. They are marked `ok*` and reported as a finding, not a pass. |
| Accuracy vs a high-precision reference | `roundoff_study.py` | Within 6.4e-10 of it, or closer than the original, on every setup; ~80× closer than the original on the example |
| Speedup carries over | `benchmark_setup.py` | 53.8–54.2× on 3 variations (final code); all arrays match the original |
| New random UIFO topologies (the final evaluation's kind) | `check_topologies.py` | 11 grids. 10 match the original to ≤5e-8; 1 differs by 2.1e-6, where the original is the inaccurate one. 53–54× faster |
| Feyer's second benchmark (aLIGO) | `benchmark_aligo.py` | PASS (log error 3.8e-11, limit 1e-6), 40× faster, all arrays match (gradient 7e-12) |
| JAX fallback path | `check_equivalence.py --fallback` | PASS |

## 6. Are we overfitting? (honest assessment)

**No, in the sense that matters: the speedup comes from properties of every optical setup, not of the example.**
- **Sparsity is structural.** Each component only couples a few ports, so any interferometer's matrix is sparse.
- **Avoiding compilation helps any setup.** The plan, pattern, kernels and adjoint are derived from whatever setup is loaded, at build time.
- **Nothing is stored or precomputed.** No frequencies, sizes, reference data or variable counts are hard-coded.
- **The measurements confirm it.** Variations of the example run 54× faster; three other setup families match the original to ≤1e-7, apart from two Voyager balanced-readout cases where the original itself is inaccurate.

**What is shaped by the benchmark (and why it is acceptable):**
- **Detector callbacks.** They exist because `benchmark.py`'s readout costs compile time. The readout is the same for any setup, so the gain transfers, but the change is motivated by the harness.
- **SuperLU block sizes** were tuned on one matrix. They're worth ~7 ms and don't affect correctness.
- **Tolerance recalibration** applies to our own harness only, never to the official check.

**Trade-offs a partner should know:**
- The host engine runs on the CPU (no GPU).
- The XLA setting applies to the whole process (opt out with `DIFFEROMETOR_XLA_DEFAULTS=1`).
- It gives first-order derivatives only, and its callbacks are a boundary XLA can't optimize across.
- That fits this challenge (one CPU core, first-run time). For GPU-scale exploration, the traced sparse JAX fallback is the starting point.

**Remaining risks for the final setup, with mitigations:**

| Risk | Mitigation |
|---|---|
| A component outside the interpreter's coverage | Automatic JAX fallback: correct, ~8 s compile |
| Complex-valued parameters | Same fallback |
| Badly conditioned frequency ranges | Iterative refinement (tested down to 10–20 Hz) |
| Absolute timings differ on the judges' Xeon (cold imports there took 2.6 s) | Ratios measured; imports are outside our control |

## 7. Where things are

| Path | Contents |
|---|---|
| `differometor/__init__.py` | XLA backend optimization level 0, set before JAX starts its backend (opt out: `DIFFEROMETOR_XLA_DEFAULTS=1`) |
| `differometor/sparse.py` | `SimulationPlan`, plan construction, traced sparse JAX path (fallback) |
| `differometor/host.py` | jaxpr→NumPy interpreter with forward-mode rules, `HostEngine` (forward + adjoint), `SparseSystem` (SuperLU + refinement), `custom_vjp` wrapper |
| `differometor/simulate.py` | New `simulate` / `run_build_step`; originals kept as `simulate_reference` / `run_build_step_reference` |
| `differometor/components.py`, `build.py` | NumPy at build time, detector callbacks |
| `scripts/` | Harness (`bench`, `batch`, `compare`) and studies (`check_equivalence`, `check_setups`, `roundoff_study`, `benchmark_setup`, `profile_compile`) |
| `results/` | Before/after JSON and plots, ledger, arrays, accuracy and generalization reports |

## 8. Reproduce

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .
python benchmark.py --cpus 1 --output benchmark-final.json --save-arrays final.npz    # PASS, ~0.66 s on AMD EPYC
python benchmark_aligo.py --cpus 1 --output benchmark-aligo.json                      # PASS, ~0.52 s on AMD EPYC
python scripts/compare.py final.npz --baseline results/baseline.npz
python scripts/check_equivalence.py && python scripts/check_setups.py
python scripts/bench.py --tag final --core 2                                         # 3 fresh runs + ledger row
```
