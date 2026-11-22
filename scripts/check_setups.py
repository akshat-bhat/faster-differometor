#!/usr/bin/env python3
"""Compare the sparse/host engine with the original dense implementation on other public setups.

    python scripts/check_setups.py

Covers features the benchmark setup does not use: balanced homodyne readout with two
detectors and homodyne phases (Voyager), squeezing (aLIGO), linked parameters and the
amplitude/frequency modulation components, randomly generated UIFO grids, and the
second saved UIFO setup. For each case: carrier/signal/noise, sensitivity and the
gradient of mean log10 sensitivity with respect to all optimizable properties.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
import numpy as np
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import differometor as df  # noqa: E402
from differometor.setups import aligo, voyager, uifo, constrain_inter_grid_cell_spaces  # noqa: E402
from differometor.simulate import run_build_step_reference, simulate_reference  # noqa: E402

PROPERTIES = ["reflectivity", "tuning", "db", "angle", "power", "mass", "length", "phase"]

# Balanced-homodyne setups whose detected signal (s0 - s1) almost cancels: here the
# *original* dense code is itself far from the extended-precision reference (scripts/roundoff_study.py:
# original 4.2e-6 / 1.5e-1 vs new engine 3.0e-7 / 9.0e-3 in max |log sensitivity|), so
# agreement with it is only checked loosely.
REFERENCE_LIMITED = {"voyager/amplitude_modulation": 1e-4, "voyager/frequency_modulation": 0.5}


def optimizable(pairs):
    return [p for p in pairs if not isinstance(p[0], list) and p[1] in PROPERTIES]


def cases():
    modes = ["space_modulation", "amplitude_modulation", "frequency_modulation"]
    for mode in modes:
        setup, params = voyager(mode)
        yield f"voyager/{mode}", setup, optimizable(params)
        setup, params = aligo(mode)
        yield f"aligo/{mode}", setup, optimizable(params)
        result = uifo(size=2, random=True, random_seed=7, mode=mode)
        yield f"uifo-2x2-random/{mode}", result[0], constrain_inter_grid_cell_spaces(result[1], PROPERTIES)
    data = json.loads((ROOT / "examples/data/uifo_20_5000.json").read_text())
    setup = df.Setup.from_data(data)
    yield "uifo_20_5000.json", setup, constrain_inter_grid_cell_spaces(setup.parameters, PROPERTIES)


def initial_values(setup, pairs):
    values = []
    for pair in pairs:
        name, prop = pair[0] if isinstance(pair[0], list) else pair
        try:
            values.append(float(setup.nodes[name]["properties"][prop]))
        except (KeyError, TypeError):
            values.append(float(setup.edges[name]["properties"][prop]))
    return jnp.asarray(values, dtype=jnp.float64)


def evaluate(builder, simulate, setup, pairs, freqs):
    arrays, ports, *_ = builder(setup, [("f", "frequency")], freqs, pairs)
    ports = jnp.asarray(ports)
    params = initial_values(setup, pairs)

    def loss(p):
        carrier, signal, noise = simulate(**dict(arrays, optimized_parameters=p))
        signals = df.signal_detector(carrier, signal)[ports]
        detected = signals.squeeze() if ports.shape[0] == 1 else signals[0] - signals[1]
        sens = (noise / jnp.abs(detected)).squeeze()
        return jnp.mean(jnp.log10(sens)), (carrier, signal, noise, sens)

    t = time.perf_counter()
    (value, aux), grad = jax.jit(jax.value_and_grad(loss, has_aux=True))(params)
    jax.block_until_ready(grad)
    return [np.asarray(x) for x in aux], np.asarray(grad), time.perf_counter() - t


def main() -> int:
    freqs = jnp.asarray(np.logspace(1, np.log10(5000), 60))
    ok_all = True
    for name, setup, pairs in cases():
        try:
            ref, gref, tref = evaluate(run_build_step_reference, simulate_reference, setup, pairs, freqs)
            new, gnew, tnew = evaluate(df.run_build_step, df.simulate, setup, pairs, freqs)
        except Exception as error:  # report and continue
            print(f"{name:34s} ERROR {type(error).__name__}: {error}")
            ok_all = False
            continue
        log_sens = np.max(np.abs(np.log(new[3]) - np.log(ref[3])))
        rel = {k: np.max(np.abs(a - b)) / max(np.max(np.abs(b)), 1e-300)
               for k, a, b in zip(("carrier", "signal", "noise"), new[:3], ref[:3])}
        grad_rel = np.linalg.norm(gnew - gref) / max(np.linalg.norm(gref), 1e-300)
        finite = all(np.isfinite(x).all() for x in new) and np.isfinite(gnew).all()
        if name in REFERENCE_LIMITED:
            ok = finite and log_sens < REFERENCE_LIMITED[name] and max(rel.values()) < 1e-5
            status = "ok* " if ok else "FAIL"
        else:
            ok = finite and log_sens < 1e-6 and grad_rel < 1e-5 and max(rel.values()) < 1e-5
            status = "ok  " if ok else "FAIL"
        ok_all &= ok
        print(f"{name:34s} {status} |dlog sens| {log_sens:.1e}  carrier {rel['carrier']:.1e} "
              f"signal {rel['signal']:.1e} noise {rel['noise']:.1e}  grad({len(gref)}) {grad_rel:.1e}  "
              f"time {tref:.1f}s -> {tnew:.2f}s")
    print("(* reference-limited: the original code is less accurate than the new engine here;"
          " see scripts/roundoff_study.py)")
    print("SETUPS", "PASS" if ok_all else "FAIL")
    return 0 if ok_all else 1


if __name__ == "__main__":
    raise SystemExit(main())
