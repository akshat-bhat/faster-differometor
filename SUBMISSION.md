# Faster Differometor: Submission

> **In one line:** the same sensitivities and gradients, **55× faster** on one CPU core including compilation (35.8 s → 0.66 s). The speedup carries over to other optical setups (54× on variations of the example, 40× on Feyer's aLIGO benchmark), with 33× less memory and, on the example, results ~80× closer to a high-precision reference solution.

## What's in this submission

| The challenge asks for | Where it is |
|---|---|
| Code | `differometor/`, the only folder we changed. To see every change against Feyer's latest commit (`83f8d2f` in Feyer's repository), see [Reproduce](#reproduce). |
| Before/after timing reports and plots | `results/benchmark-baseline.json` and `.png` (before), `results/benchmark-final.json` and `.png` (after). aLIGO: `results/benchmark-aligo-baseline.*` and `results/benchmark-aligo-final.*`. Re-run of the submitted commit from a fresh clone: `results/submission-check/`. |
| Reproduction commands | [Reproduce](#reproduce) |
| Short note on approach and correctness checks | [Short note](#short-note) below; details in the sections after it |

## Short note

**Approach.** Profiling showed that 55 % of the time was XLA compiling, and most of the rest was dense LU on a matrix that is 99.5 % zeros. We made four changes:
1. Each frequency's signal system is factorized once with sparse LU (SuperLU), and that factorization serves both the signal solve and the noise solve.
2. The setup's fixed structure becomes a static plan, so each component formula runs only on its own matrix entries.
3. We stopped compiling the physics. JAX traces Feyer's component functions once; a small NumPy interpreter executes that trace with forward-mode derivatives; an adjoint pass that reuses the LU factors gives the gradient.
4. What XLA still compiles is small (mostly the benchmark's readout), so we switch off its LLVM backend optimizations. Feyer's team confirmed this is allowed, and every output is bit-for-bit identical.

Everything is wrapped in `jax.custom_vjp`, so `simulate` still works under `jit`, `vjp` and `grad`, and both benchmarks run unchanged.

**Correctness checks.**
- The official check passes on both benchmarks.
- Every output array, including all 193 gradient entries, matches the original (gradient relative difference 8.7e-8).
- The interpreter and the gradient rules match JAX to ~1e-16.
- 10 other setup/mode combinations were compared with the original.
- Accuracy was measured against a high-precision reference.
- Speed and correctness were confirmed on variations of the example, on aLIGO, and on 11 new random UIFO topologies of the first benchmark's kind, which is what the final evaluation uses.

## Result

| Measurement (1 logical CPU) | Baseline | Final | Speedup |
|---|---:|---:|---:|
| **Complete first-run total** (scored) | **35.82 s** | **0.656 s** | **54.6×** |
| Trace/lower + compile | 19.52 s | 0.155 s | 126× |
| Median warm evaluation | 15.46 s | 0.12 s | 128× |
| Peak memory | 14.45 GB | 0.44 GB | 33× |

Hardware: AMD EPYC 9334, pinned to one logical CPU, Python 3.12.15, JAX 0.9.0, pinned `requirements.txt`. Each figure is the median of 3 fresh-process runs of the unmodified `benchmark.py` (min/max: baseline 35.74/37.56 s, final 0.652/0.667 s). The judges' machine is an Intel Xeon Platinum 8468, so absolute seconds will differ there; the ratio is the comparable figure. Baseline = commit `807323f` (unmodified upstream simulator). Final = commit `552050e` (ledger tag `T8-xla-opt0`). Only files in `differometor/` were changed; `benchmark.py`, `examples/` and the fixtures are untouched.

**Re-checked on the submitted commit from a fresh clone.** We cloned the submitted commit (`552050e`) and installed it exactly as the README says, into a new virtual environment. Then we ran everything again:
- `benchmark.py`: median **0.655 s** over 5 fresh processes, all PASS.
- `benchmark_aligo.py`: median **0.522 s** over 3, all PASS. The original took 20.83 s in the same environment.
- Every array comparison and equivalence check passed, and every output is bit-for-bit identical to the version without the XLA setting.

Details are in [results/submission-check/README.md](results/submission-check/README.md).

| Phase (median run) | Baseline (s) | Final (s) |
|---|---:|---:|
| Python / library imports | 0.302 | 0.261 |
| Build optical setup and prepare inputs | 0.728 | 0.096 |
| Forward: trace + compile | 14.041 | 0.009 |
| Forward simulation + AD residuals | 12.264 | 0.094 |
| Sensitivity: trace + compile + run | 0.546 | 0.100 |
| Gradient: trace + compile | 4.931 | 0.050 |
| Reverse-mode gradient | 2.998 | 0.040 |
| **Total** | **35.816** | **0.656** |

**The speedup carries over to other setups.** The final evaluation uses a variation of the supplied example, so we timed the original code and ours on variations. We used `scripts/benchmark_setup.py`, which applies `benchmark.py`'s timing scope to any setup (fresh process, one core). Full output is in `results/generalization.txt`.

| Setup (101 frequencies) | Original | Ours | Speedup | All arrays vs original |
|---|---:|---:|---:|---|
| Supplied example, design values perturbed (seed 1) | 35.80 s | 0.665 s | 53.8× | PASS (gradient 6e-12) |
| Supplied example, perturbed (seed 2), 500–4000 Hz | 35.87 s | 0.662 s | 54.2× | PASS (gradient 8e-13) |
| `uifo_20_5000.json`, 20–5000 Hz, 192 variables | 36.68 s | 0.678 s | 54.1× | PASS (gradient 4e-9) |

Times are for the final code. The array checks were run on the version before the XLA setting, whose outputs are bit-for-bit identical.

Nothing is specific to the example. The static plan, sparsity pattern, component kernels and adjoint are all derived from whatever setup is loaded, at build time, with no stored answers.

**New topologies of the final evaluation's kind.** Feyer evaluates on "an unknown optical topology similar to the one from the first benchmark", a 3×3 UIFO grid. We generated 11 new grids with the repository's own generator (`uifo(random=True)`: eight 3×3, two 2×2, one 4×4). Each was saved and reloaded as a fixture exactly the way `benchmark.py` loads its setup. All 11 ran on the fast engine. Full output is in `results/topologies.txt`.

| New random 3×3 grid (101 frequencies, 193 variables) | Original | Ours | Speedup |
|---|---:|---:|---:|
| seed 1 | 35.49 s | 0.661 s | 53.7× |
| seed 2 | 34.92 s | 0.662 s | 52.7× |
| seed 3 | 35.23 s | 0.655 s | 53.8× |

**Feyer's second benchmark (`benchmark_aligo.py`): aLIGO with mirror mechanics and squeezed light, 20–5000 Hz, 29 design variables, stricter 1e-6 tolerance.** We changed nothing for it; same engine, unmodified harness. Full output is in `results/aligo.txt`.

| aLIGO (median of 3 fresh runs, 1 core) | Original | Ours | Speedup |
|---|---:|---:|---:|
| Complete first-run total | 21.01 s | **0.522 s** | **40.3×** |
| Max \|log sensitivity − reference\| (limit 1e-6) | 1.2e-10 | 3.8e-11 | |
| All arrays vs original (`compare.py`) | | PASS, gradient 7e-12 | |

What remains is mostly fixed cost outside `differometor/`. `import jax` (0.27 s) and XLA compiling the benchmark's own readout and gradient code (~0.16 s) are two thirds of the example's 0.66 s, and 0.42 s of aLIGO's 0.52 s.

Baseline | Final
:---:|:---:
![Baseline](results/benchmark-baseline.png) | ![Final](results/benchmark-final.png)

## What we changed and why it helps

We found two problems: the simulation did far too much linear-algebra work, and XLA took longer to compile the program than to run it.

1. **The signal system is 99.55 % zeros. We solve it as a sparse system.** The 751×751 system has about 3 non-zeros per row (2,533 in total), with the same pattern at all 101 frequencies. The original solved it densely three times per frequency, with three full LU factorizations. We now factorize each frequency's matrix once with SuperLU and use that factorization for both the signal solve `A x = b` and the noise-weight solve `Aᴴ w = s`. The third solve (the noise covariance) is no longer needed, because `sᴴ A⁻¹ M A⁻ᴴ s = wᴴ M w`. A full forward pass now takes about 0.1 s instead of 12.3 s.

2. **The fixed structure is now static.** Which component function fills which matrix entry, and where the non-zeros are, never changes during a run. `run_build_step` now packs that structure into a `SimulationPlan`, a static pytree node, and passes the numbers as ordinary arrays. Each component function runs only on its own entries. The original instead used `vmap(lax.switch(...))`, which made XLA generate code for all 19 functions for every entry: about 5,000 lines of compiler IR for the forward pass, and 7,500 with the gradient.

3. **Compile time was the real bottleneck, so XLA now compiles almost nothing.** Even with the sparse system and the static plan, XLA still needed 8 s to compile the component physics: hundreds of transcendental operations, each turned into machine code by LLVM. The `differometor.host` engine runs that same physics with NumPy:
   - Each component function in `components.py` is traced once into a jaxpr, JAX's intermediate representation, which is cheap and needs no compilation.
   - A small NumPy interpreter (about 25 primitives) evaluates the jaxpr for all entries and frequencies at once, with forward-mode derivatives. The Jacobian of every matrix entry therefore comes straight from the physics definitions, and `components.py` stays the only place the physics is written.
   - The reverse pass is the adjoint method, written by hand. It reuses the forward pass's SuperLU factors and entry Jacobians.
   - Forward and reverse pass are wrapped in one `jax.custom_vjp` around `jax.pure_callback`. `simulate` still works under `jax.jit`, `jax.vjp` and `jax.grad`, and the forward compile dropped from 12.9 s to 0.005 s.

4. **The setup is built with NumPy, not eager JAX.** `build()` evaluated component helpers on Python floats with `jax.numpy`, which made XLA compile 63 tiny programs. The helpers now use NumPy for plain host values and `jax.numpy` for traced values, with the same formulas.

5. **Smaller changes:**
   - `signal_detector` and `power_detector` run as host callbacks with exact gradient rules when traced. This cuts the compile time of the benchmark's readout by about 40 %.
   - SuperLU's compiled core is loaded directly, which avoids importing all of `scipy.sparse.linalg` (0.12 s).
   - When only the design variables are being differentiated, the engine computes Jacobians only for the component inputs they can reach. JAX reports this through `custom_vjp(symbolic_zeros=True)`.
   - SuperLU block sizes are tuned for these very sparse matrices.

6. **XLA's backend optimizations are switched off.** `differometor/__init__.py` sets `--xla_backend_optimization_level=0` before JAX starts its backend. What XLA still compiles is small: the benchmark's readout and our two callbacks. For programs that small, LLVM's optimizations cost more compile time than they save. Compile time drops from 0.23 s to 0.15 s, warm runtime is unchanged, and every output is bit-for-bit identical. We asked first, and Feyer's team answered: "Anything that preserves the outputs and works on more than one optical setup is OK." The benchmark report records the setting under `xla_flags`. It is skipped if `XLA_FLAGS` already sets a level, and `DIFFEROMETOR_XLA_DEFAULTS=1` turns it off.

**Cumulative effect** (each row's measured median total, from `results/results.csv`):

| Step | Median total | Saved |
|---|---:|---:|
| Baseline | 35.82 s | |
| Sparse solve, static plan, NumPy host engine with adjoint gradient (1–3) | 1.743 s | 34.07 s |
| NumPy build, direct SuperLU loading, callback detectors (4, 5) | 0.815 s | 0.93 s |
| Fewer Jacobian directions, interpreter's own forward-mode rules, SuperLU tuning, plus iterative refinement (5) | 0.737 s | 0.08 s |
| Safety net: build-time interpreter coverage check with JAX fallback, NaN (not an exception) for singular systems | 0.743 s | (noise) |
| XLA backend optimization level 0 (6) | 0.656 s | 0.09 s |

## Correctness

- **Official check:** `benchmark.py` prints **PASS**. All 101 frequencies and all 193 design variables are evaluated on every run, in double precision throughout (complex128/float64). Max |log(sensitivity) − log(reference)| is **5.374e-6, unchanged from the baseline's 5.374e-6**.
- **Every array, every entry, against the baseline** (`scripts/compare.py`; worst ratio ≤ 1 passes):

  | Array | Worst ratio | Relative norm difference |
  |---|---:|---:|
  | carrier | 7e-6 | 4e-12 |
  | signal | 0.15 | 7e-8 |
  | noise | 0.075 | 2e-8 |
  | sensitivity | 0.067 | 3e-9 |
  | powers | 7e-6 | 6e-12 |
  | **gradient (all 193 entries)** | **0.38** | **8.7e-8** |

  **Why the tolerances are 1e-6 and not tighter:** the systems have condition number around 1e30, so reordering floating-point operations shifts outputs by about 1e-7 relative even when nothing is wrong. An independent LAPACK solve of the same matrices differs from the JAX baseline by 3e-7. Reusing the LU factors with JAX's own dense solver changes noise by 6e-8. So we set the physics tolerances at 1e-6, still 10× tighter than the official log-sensitivity check. The reasoning is recorded in `scripts/compare.py`.

- **Accuracy, not just agreement.** Matching the old code isn't enough on badly scaled systems, so we also compared against a high-precision reference: every system re-solved with mixed-precision iterative refinement (residuals in 80-bit extended precision, 8 steps; `scripts/roundoff_study.py`, output in `results/accuracy-vs-reference.txt`). With condition numbers up to ~1e30 this is a strong reference, not a proven exact answer. We found that a plain sparse LU loses accuracy on some setups. **One step of iterative refinement**, reusing the factors and costing about 25 ms, fixes that. With it, the submitted engine is ~80× closer to the reference than the original on the supplied example, and much closer on the two Voyager cases where the original loses accuracy. On `uifo_20_5000` and Voyager space modulation the original is slightly closer; both are far inside every tolerance:

  | Max \|log sensitivity − reference\| | Original dense code | **New engine** |
  |---|---:|---:|
  | Benchmark setup (`uifo_800_3000`) | 3.2e-8 | **3.9e-10** |
  | `uifo_20_5000` | 4.4e-11 | 6.4e-10 |
  | Voyager (space modulation) | 3.8e-13 | 5.8e-13 |
  | Voyager (amplitude modulation) | 4.2e-6 | **2.9e-7** |
  | Voyager (frequency modulation) | 1.5e-1 | **9.2e-3** |

  The Voyager frequency-modulation result is limited by the balanced homodyne readout itself: the detected signal `s₀ − s₁` almost cancels, so float64 can't compute it accurately whichever solver is used.

- **Other public setups** (`scripts/check_setups.py`, output in `results/check-setups.txt`). We compared outputs and full gradients with the original code on Voyager, aLIGO and random UIFO grids in all three modulation modes, plus `uifo_20_5000.json`. Together they cover two-detector homodyne readout, squeezing, linked parameters and the laser-modulation components. All of them agree to 1e-7 or better (sensitivity and gradient), except the two balanced-readout cases above (differences of 4e-6 and 0.15 in log sensitivity). There the reference indicates the original code is the less accurate one, so `check_setups.py` checks them only loosely (marked `ok*`). We report them as a finding, not as a pass.
- **New topologies of the final evaluation's kind** (`scripts/check_topologies.py`, output in `results/topologies.txt`). We compared every output and the full gradient with the original code on 11 new random UIFO grids.
  - 10 agree to ≤5e-8 in log sensitivity, with gradients to ≤6e-10.
  - The 11th (a two-detector balanced readout) differs by 2.1e-6, inside the official 1e-5. Against the high-precision reference, the original is 2.1e-6 off there and ours 5e-13: a standard dense solve agrees with ours, so this is the original's round-off.
  - If your reference for the final setup comes from the original code, differences of this size on balanced-readout topologies come from the original.
- **Component physics and gradient rules** (`scripts/check_equivalence.py`):
  - the interpreter's value and Jacobian match `jax.jacfwd` to about 1e-16 for all 15 component functions in use;
  - the hand-written gradient rules match JAX's automatic differentiation of dense solves to about 1e-16;
  - gradients with respect to the base parameter vector and the frequencies also match (`full-mode` check).

## API and compatibility

- `run_build_step(...)` and `simulate(**arrays)` are used exactly as before; `start_here.py` and the examples run unchanged, and `examples/aligo.py` passes its own reference assertion. `simulate`'s keyword arguments are now a `plan` plus a few arrays. The original implementation is kept as `simulate_reference` / `run_build_step_reference` for validation.
- Limitations of the host engine:
  - It provides first-order, reverse-mode derivatives only: `jax.grad`, `jax.vjp` and `jax.jacrev` work; forward mode (`jax.jvp`, `jax.jacfwd`) and Hessians do not.
  - `jax.vmap` over many designs evaluates them one after another (correct, but no batching speedup).
  - It runs on the CPU host.
  - The XLA setting applies to the whole process: other JAX programs compiled in the same process also skip LLVM's backend optimizations. Set `DIFFEROMETOR_XLA_DEFAULTS=1` to opt out.
- Safety net: the host engine is used when the parameters are real-valued, as physical setups are, and every component's primitives are covered by the interpreter (checked at build time). Otherwise `simulate` falls back to a traced sparse JAX path with the same refined solver, which is still about 4× faster than the original (`python scripts/check_equivalence.py --fallback`). A singular or non-finite system gives NaN results, like a dense LAPACK solve, rather than an exception.

## Reproduce

```bash
python3.12 -m venv .venv && source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt && python -m pip install -e .
python start_here.py                                                                  # short walkthrough
python benchmark.py --cpus 1 --repeats 3 --output benchmark-check.json --save-arrays final.npz   # prints PASS
python benchmark_aligo.py --cpus 1 --repeats 3 --output benchmark-aligo.json                    # second setup, prints PASS
python scripts/compare.py final.npz --baseline results/baseline.npz                  # every array, every entry
python scripts/check_equivalence.py     # gradient rules, interpreter vs jax.jacfwd, full workload vs original
python scripts/check_setups.py          # Voyager / aLIGO / random UIFO / uifo_20_5000 vs original
python scripts/check_topologies.py     # 11 new random UIFO grids (the final evaluation's kind) vs original
python scripts/roundoff_study.py        # accuracy vs a high-precision reference (a few minutes)
python scripts/benchmark_setup.py --cpus 1 --variation 1 --save-arrays ours.npz   # benchmark scope on a setup variation
#   (run the same command with the original simulator on PYTHONPATH, then: python scripts/compare.py ours.npz --baseline original.npz)
# Our harness: 3 fresh processes pinned to one core + full array check + ledger row
python scripts/bench.py --tag final --core 2
# Every change to the simulator, against Feyer's latest commit:
git clone https://github.com/feyerlabs/start-hack-munich-2026.git feyer && git -C feyer checkout 83f8d2f
git diff --no-index feyer/differometor differometor
```

**Commit hashes.** This public repository is a single squashed snapshot of the submitted commit `552050e`. The hashes in this document and in `results/` come from our development history, or from Feyer's repository where marked as Feyer's, so `git` here doesn't know them. Baseline `807323f` is the unmodified upstream simulator, and the code under `differometor/` is that of `552050e`.

## What we learned

- **Profile before optimizing.** The obvious target, three dense LU factorizations, was real. But after fixing it, XLA compilation became more than 90 % of the score.
- **A JIT compiler isn't always the right tool.** For a function that runs once, Python executing small vectorized NumPy operations beats code generation by orders of magnitude. JAX was still essential: its tracing and derivative rules define the derivatives, and JAX itself no longer has to execute the physics.
- **On a system with condition number 1e30, "matches the old code" isn't the same as "correct".** Measuring against a high-precision reference showed that the sparse solve needed one step of iterative refinement. It also showed the original dense code losing up to 15 % on one Voyager configuration.
- **Building the measurement harness first paid off.** Every change was measured in fresh processes pinned to one core, and accepted only if every array matched, not just the official spot check.
- **AI coding tools, with the same checks as everything else.** We used AI coding assistants for implementation and testing. Every change was accepted only after fresh, pinned benchmark runs and an entry-by-entry comparison with the original code.

## What we would do next

- Reuse the static plan and NumPy kernels across many designs evaluated in parallel by an optimizer. Most of the remaining per-design cost (build, kernel tracing) then becomes a one-time cost.
