#!/usr/bin/env python3
"""Stage-by-stage trace/compile/run timings, mirroring benchmark.py's staging, plus HLO op counts.

    python scripts/profile_compile.py                 # timings + top HLO ops
    XLA_FLAGS=... python scripts/profile_compile.py   # try compiler flags
"""
from __future__ import annotations

import collections
import json
import os
import re
import sys
import time
from pathlib import Path

T0 = time.perf_counter()
os.environ.setdefault("JAX_PLATFORMS", "cpu")
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)
jax.config.update("jax_enable_compilation_cache", False)
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import differometor as df  # noqa: E402
from differometor.setups import constrain_inter_grid_cell_spaces  # noqa: E402

T_IMPORT = time.perf_counter() - T0
PROPERTIES = ["reflectivity", "tuning", "db", "angle", "power", "mass", "length"]


def op_histogram(text: str) -> collections.Counter:
    return collections.Counter(re.findall(r"stablehlo\.([a-z_]+)", text))


def main():
    fixture = json.loads((ROOT / "examples/data/uifo_800_3000.json").read_text())
    reference = json.loads((ROOT / "examples/data/uifo_800_3000_test_data.json").read_text())
    t = time.perf_counter()
    setup = df.Setup.from_data(fixture)
    pairs = constrain_inter_grid_cell_spaces(setup.parameters, PROPERTIES)
    initial = []
    for pair in pairs:
        members = pair if isinstance(pair[0], list) else [pair]
        name, prop = members[0]
        initial.append(fixture["nodes" if name in fixture["nodes"] else "edges"][name]["properties"][prop])
    params = jnp.asarray(initial, dtype=jnp.float64)
    freqs = jnp.asarray(reference["frequencies"], dtype=jnp.float64)
    target = jnp.asarray(reference["sensitivities"], dtype=jnp.float64)
    arrays, ports, *_ = df.run_build_step(setup, [("f", "frequency")], freqs, pairs)
    ports = jnp.asarray(ports)
    arrays["optimized_parameters"] = params
    print(f"imports {T_IMPORT:.3f}s  build {time.perf_counter() - t:.3f}s")

    def forward(p, a):
        return jax.vjp(lambda q: df.simulate(**dict(a, optimized_parameters=q)), p)

    def readout(outputs, detector_ports, ref):
        carrier, signal, noise = outputs
        signals = df.signal_detector(carrier, signal)[detector_ports]
        detected = signals.squeeze() if detector_ports.shape[0] == 1 else signals[0] - signals[1]
        sensitivity = (noise / jnp.abs(detected)).squeeze()
        return jnp.mean(jnp.log10(sensitivity / ref)), (sensitivity, df.power_detector(carrier))

    def sens(outputs, detector_ports, ref):
        return jax.vjp(lambda v: readout(v, detector_ports, ref), outputs, has_aux=True)

    def backward(sp, rp, ct):
        return sp(rp(ct)[0])[0]

    def stage(name, fn, *args):
        t = time.perf_counter(); lowered = jax.jit(fn).lower(*args); tl = time.perf_counter() - t
        t = time.perf_counter(); compiled = lowered.compile(); tc = time.perf_counter() - t
        t = time.perf_counter(); out = jax.block_until_ready(compiled(*args)); tr = time.perf_counter() - t
        ops = op_histogram(lowered.as_text())
        print(f"{name:12s} lower {tl:.3f}s compile {tc:.3f}s run {tr:.3f}s  ops {sum(ops.values())}: "
              + ", ".join(f"{k} {v}" for k, v in ops.most_common(8)))
        return out

    outputs, sim_pb = stage("forward", forward, params, arrays)
    loss, read_pb, aux = stage("sensitivity", sens, outputs, ports, target)
    stage("gradient", backward, sim_pb, read_pb, jnp.asarray(1.0))
    print(f"wall total {time.perf_counter() - T0:.2f}s  XLA_FLAGS={os.environ.get('XLA_FLAGS')}")


if __name__ == "__main__":
    main()
