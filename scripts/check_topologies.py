#!/usr/bin/env python3
"""New optical topologies of the kind the final evaluation uses: random UIFO grids.

Feyer: the final evaluation uses "an unknown optical topology similar to the one from the
first benchmark", so the simulator must "handle a setup definition, take the input
parameters and produce the same outputs".

The first benchmark's setup (examples/data/uifo_800_3000.json) is a 3x3 UIFO grid. This
script generates new grids with the repository's own generator
(differometor.setups.uifo(random=True)). Each one is saved and reloaded as a fixture, exactly
the way benchmark.py loads its setup, with the optimizable values perturbed inside their
bounds. Then it compares the new engine with the original code (simulate_reference) at the
benchmark's 101 frequencies (800-3000 Hz):
- sensitivity, carrier, signal and noise;
- the full gradient of the mean log sensitivity;
- whether the fast host engine (not the slower JAX fallback) was used.

    python scripts/check_topologies.py                         # 3x3 seeds 1-8, 2x2 seeds 1-2, 4x4 seed 1
    python scripts/check_topologies.py --write-fixtures DIR    # also save each fixture as JSON
                                                               # (for timing with scripts/benchmark_setup.py --setup)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_setups import evaluate  # noqa: E402  (also enables float64)

import jax.numpy as jnp  # noqa: E402

import differometor as df  # noqa: E402
from differometor.setups import constrain_inter_grid_cell_spaces, uifo  # noqa: E402
from differometor.simulate import run_build_step_reference, simulate_reference  # noqa: E402

PROPERTIES = ["reflectivity", "tuning", "db", "angle", "power", "mass", "length"]  # as in benchmark.py
BOUNDS = {"reflectivity": (0.0, 1.0), "tuning": (0.0, 90.0), "db": (0.01, 20.0), "angle": (-180.0, 180.0),
          "power": (0.01, 200.0), "mass": (0.01, 200.0), "length": (1.0, 4000.0)}
CASES = [(3, seed) for seed in range(1, 9)] + [(2, 1), (2, 2), (4, 1)]


def vary(data: dict, seed: int, scale: float = 0.02) -> dict:
    """Perturb optimizable values strictly inside their bounds (values on a bound are kept)."""
    rng = np.random.default_rng(seed)
    data = json.loads(json.dumps(data))
    for group in ("nodes", "edges"):
        for item in data[group].values():
            for prop, value in item.get("properties", {}).items():
                if prop in BOUNDS and isinstance(value, (int, float)) and not isinstance(value, bool):
                    low, high = BOUNDS[prop]
                    if not low < value < high:
                        continue
                    span = (high - low) if prop in ("tuning", "angle") else abs(value)
                    margin = 1e-3 * (high - low)
                    item["properties"][prop] = float(np.clip(value + scale * span * rng.normal(),
                                                             low + margin, high - margin))
    return data


def topology(size: int, seed: int) -> tuple[dict, df.Setup, list]:
    setup, _ = uifo(size=size, random=True, random_seed=seed, mode="space_modulation")
    data = vary(setup.to_data(), seed)
    setup = df.Setup.from_data(json.loads(json.dumps(data)))  # the benchmark's loading path
    return data, setup, constrain_inter_grid_cell_spaces(setup.parameters, PROPERTIES)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--write-fixtures", type=Path)
    args = parser.parse_args()
    freqs = jnp.asarray(np.linspace(800.0, 3000.0, 101))
    ok_all, counts = True, {"match": 0, "degenerate": 0, "fail": 0}
    for size, seed in CASES:
        name = f"uifo-{size}x{size}-seed{seed}"
        data, setup, pairs = topology(size, seed)
        if args.write_fixtures:
            args.write_fixtures.mkdir(parents=True, exist_ok=True)
            (args.write_fixtures / f"{name}.json").write_text(json.dumps(data))
        arrays, *_ = df.run_build_step(setup, [("f", "frequency")], freqs, pairs)
        fast = arrays["plan"].host_simulate is not None
        try:
            ref, gref, tref = evaluate(run_build_step_reference, simulate_reference, setup, pairs, freqs)
            new, gnew, tnew = evaluate(df.run_build_step, df.simulate, setup, pairs, freqs)
        except Exception as error:  # report and continue
            print(f"{name:20s} ERROR {type(error).__name__}: {error}")
            ok_all = False
            counts["fail"] += 1
            continue
        n = arrays["plan"].signal_size
        ref_finite = all(np.isfinite(x).all() for x in ref) and np.isfinite(gref).all()
        new_finite = all(np.isfinite(x).all() for x in new) and np.isfinite(gnew).all()
        if not ref_finite:
            # Degenerate topology (e.g. no light reaches the detector): the original is not finite
            # either. Require the same pattern of finite sensitivities.
            same = np.array_equal(np.isfinite(ref[3]), np.isfinite(new[3]))
            status = "same non-finite pattern as original" if same else "DIFFERENT non-finite pattern"
            ok = same
            counts["degenerate" if ok else "fail"] += 1
            print(f"{name:20s} {'ok  ' if ok else 'FAIL'} n={n:4d} vars={len(pairs):3d} fast={fast}  "
                  f"original not finite -> {status}")
        else:
            log_sens = np.max(np.abs(np.log(new[3]) - np.log(ref[3])))
            rel = {k: np.max(np.abs(a - b)) / max(np.max(np.abs(b)), 1e-300)
                   for k, a, b in zip(("carrier", "signal", "noise"), new[:3], ref[:3])}
            grad_rel = np.linalg.norm(gnew - gref) / max(np.linalg.norm(gref), 1e-300)
            ok = new_finite and fast and log_sens < 1e-6 and grad_rel < 1e-5 and max(rel.values()) < 1e-5
            counts["match" if ok else "fail"] += 1
            print(f"{name:20s} {'ok  ' if ok else 'FAIL'} n={n:4d} vars={len(pairs):3d} fast={fast}  "
                  f"|dlog sens| {log_sens:.1e}  carrier {rel['carrier']:.1e} signal {rel['signal']:.1e} "
                  f"noise {rel['noise']:.1e}  grad {grad_rel:.1e}  time {tref:.1f}s -> {tnew:.2f}s")
        ok_all &= ok
    print(f"{counts['match']} match the original, {counts['degenerate']} degenerate (original not finite, same "
          f"pattern), {counts['fail']} failed")
    print("TOPOLOGIES", "PASS" if ok_all else "FAIL")
    return 0 if ok_all else 1


if __name__ == "__main__":
    raise SystemExit(main())
