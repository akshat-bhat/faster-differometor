# Faster Differometor

**The same sensitivities and gradients, 55× faster.** This is our submission to Feyer's *Faster Physics* challenge at START Hack Munich 2026. Running on one CPU core, the complete first-run evaluation of [Differometor](https://github.com/artificial-scientist-lab/Differometor), a differentiable interferometer simulator, goes from **35.8 s to 0.66 s**, including compilation.

| Measurement (1 logical CPU, AMD EPYC 9334) | Original | This repo | Speedup |
|---|---:|---:|---:|
| **Complete first-run total** (scored) | **35.82 s** | **0.656 s** | **54.6×** |
| Trace/lower + compile | 19.52 s | 0.155 s | 126× |
| Median warm evaluation | 15.46 s | 0.12 s | 128× |
| Peak memory | 14.45 GB | 0.44 GB | 33× |
| Feyer's aLIGO benchmark, first-run total | 21.01 s | 0.522 s | 40× |

Both official benchmarks print **PASS**, and every output array matches the original, including all 193 gradient entries (relative difference 8.7e-8). The speedup carries over to setups we didn't tune on: about 54× on variations of the example and 53–54× on new random 3×3 grids.

Original | This repo
:---:|:---:
![Baseline timing per phase](results/benchmark-baseline.png) | ![Final timing per phase](results/benchmark-final.png)

## How it works

Profiling showed that 55 % of the time went to XLA compiling the program, and most of the rest went to dense LU on a matrix that is 99.5 % zeros.

1. **Sparse solve.** Each frequency's 751×751 signal system is factorized once with SuperLU. That single factorization serves the signal solve, the noise solve and the gradient, replacing three dense LU factorizations.
2. **Static plan.** The fixed structure of the setup (which component fills which matrix entry, where the non-zeros are) is packed into a static `SimulationPlan` at build time.
3. **No compiling the physics.** JAX traces each component function once. A small NumPy interpreter then executes those traces with forward-mode derivatives, and a hand-written adjoint pass reuses the LU factors for the gradient.
4. **Less XLA work.** The setup is built with NumPy instead of eager JAX, and the little that XLA still compiles runs with backend optimizations off. Outputs are bit-for-bit identical.

Everything is wrapped in `jax.custom_vjp`, so `simulate` still works under `jax.jit`, `jax.vjp` and `jax.grad`, and the existing benchmarks and examples run unchanged. Only `differometor/` was changed. `components.py` is still the only place the physics is written.

## Quick start

Use Python 3.12 on Linux or WSL2. Unlike the original, this version needs well under 1 GB of RAM.

```bash
git clone https://github.com/akshat-bhat/faster-differometor.git
cd faster-differometor
python3.12 -m venv .venv && source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt && python -m pip install -e .
python start_here.py                                                        # short walkthrough
python benchmark.py --cpus 1 --repeats 3 --output benchmark-check.json      # prints PASS
python benchmark_aligo.py --cpus 1 --repeats 3 --output benchmark-aligo.json  # second setup, prints PASS
```

`--cpus 1` pins the process to one logical CPU, as in the official scoring. The full list of correctness checks and how to compare against the original code is in [SUBMISSION.md § Reproduce](SUBMISSION.md#reproduce).

## Limitations

- Reverse-mode, first-order derivatives only: `jax.grad`, `jax.vjp` and `jax.jacrev` work; `jax.jvp`, `jax.jacfwd` and Hessians do not.
- Runs on the CPU host. `jax.vmap` over many designs is correct but evaluates them one after another.
- The XLA setting applies to the whole process. Set `DIFFEROMETOR_XLA_DEFAULTS=1` to opt out.
- If a setup uses a component the interpreter doesn't cover, or complex-valued parameters, `simulate` falls back automatically to a traced sparse JAX path. It is still correct, and about 4× faster than the original.

## Documentation

| File | What's in it |
|---|---|
| [SUBMISSION.md](SUBMISSION.md) | The judge-facing write-up: results, approach, correctness checks, reproduction commands |
| [DEVELOPMENT.md](DEVELOPMENT.md) | How we got there: experiment timeline, architecture, risks |
| [CHALLENGE.md](CHALLENGE.md) | Feyer's original challenge brief, judging rules and baseline numbers |
| [README.upstream.md](README.upstream.md) | The upstream Differometor README: what the simulator does and how to use it |
| [results/](results/) | Before/after JSON reports and plots, ledger, accuracy and generalization reports |
| [scripts/](scripts/) | Our measurement harness and correctness checks |

**About commit hashes in the docs.** This public repository is a single squashed snapshot of our submitted commit `552050e`. Other hashes in the docs come from our private development history, or from Feyer's challenge repository ([feyerlabs/start-hack-munich-2026](https://github.com/feyerlabs/start-hack-munich-2026)) where marked as Feyer's, so they don't resolve here.

## Credits and license

Differometor is by the [Artificial Scientist Lab](https://github.com/artificial-scientist-lab/Differometor); the challenge, benchmarks and example data are by Feyer. This fork changes only the simulator code in `differometor/` and adds our scripts, results and documentation. It keeps the upstream [MIT license](LICENSE).
