#!/usr/bin/env python3
"""benchmark.py's exact timing scope, for *other* optical setups (does the speedup carry over?).

The final evaluation uses "a slight variation of the supplied example". This script times
the same staged phases as benchmark.py (imports ... host transfer, fresh process, one core)
on a chosen setup, so the original code and ours can be compared on setups other than the
development example. It works with both the original and the new differometor API
(`run_build_step` + `simulate(**arrays)`).

    python scripts/benchmark_setup.py --cpus 1 --variation 1          # supplied example, perturbed (seed 1)
    python scripts/benchmark_setup.py --cpus 1 --setup examples/data/uifo_20_5000.json --fmin 20 --fmax 5000
    python scripts/benchmark_setup.py ... --save-arrays out.npz        # then: python scripts/compare.py out.npz --baseline other.npz

Validation (outside the timer): finite outputs, positive sensitivity, non-zero gradient and
benchmark.py's two-step central-difference check. There is no public reference sensitivity
for these setups, so the loss is relative to 1 (same gradient up to a constant).
"""
from time import perf_counter

IMPORT_START = perf_counter()
import argparse
import json
import os
from pathlib import Path

os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["JAX_ENABLE_X64"] = "true"
cpu_parser = argparse.ArgumentParser(add_help=False)
cpu_parser.add_argument("--cpus", type=int)
cpu_options, _ = cpu_parser.parse_known_args()
if cpu_options.cpus is not None:
    allowed = sorted(os.sched_getaffinity(0))
    os.sched_setaffinity(0, allowed[:cpu_options.cpus])
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = str(cpu_options.cpus)

import jax
import jax.numpy as jnp
import numpy as np
import differometor as df
from differometor.setups import constrain_inter_grid_cell_spaces

IMPORT_SECONDS = perf_counter() - IMPORT_START
PROPERTIES = ["reflectivity", "tuning", "db", "angle", "power", "mass", "length"]
BOUNDS = {"reflectivity": (0.0, 1.0), "tuning": (0.0, 90.0), "db": (0.01, 20.0), "angle": (-180.0, 180.0),
          "power": (0.01, 200.0), "mass": (0.01, 200.0), "length": (1.0, 4000.0)}


def forward_with_pullback(parameters, arrays):
    return jax.vjp(lambda p: df.simulate(**dict(arrays, optimized_parameters=p)), parameters)


def readout(outputs, detector_ports, reference):
    carrier, signal, noise = outputs
    signals = df.signal_detector(carrier, signal)[detector_ports]
    detected = signals.squeeze() if detector_ports.shape[0] == 1 else signals[0] - signals[1]
    sensitivity = (noise / jnp.abs(detected)).squeeze()
    loss = jnp.mean(jnp.log10(sensitivity / reference))
    return loss, (sensitivity, df.power_detector(carrier))


def sensitivity_with_pullback(outputs, detector_ports, reference):
    return jax.vjp(lambda values: readout(values, detector_ports, reference), outputs, has_aux=True)


def backward(simulation_pullback, readout_pullback, cotangent):
    return simulation_pullback(readout_pullback(cotangent)[0])[0]


def vary(fixture: dict, seed: int, scale: float) -> dict:
    """
    A slight variation of a saved setup: optimizable properties perturbed inside their bounds.

    Values sitting exactly on a bound (e.g. a perfectly reflecting mirror, R = 1) are kept:
    moving them would change the optical topology, and pushing an interior value onto a bound
    makes sqrt(1 - R) non-differentiable, so perturbed values stay strictly inside.
    """
    rng = np.random.default_rng(seed)
    fixture = json.loads(json.dumps(fixture))
    for group in ("nodes", "edges"):
        for item in fixture[group].values():
            for prop, value in item.get("properties", {}).items():
                if prop in BOUNDS and isinstance(value, (int, float)) and not isinstance(value, bool):
                    low, high = BOUNDS[prop]
                    if not low < value < high:
                        continue
                    span = (high - low) if prop in ("tuning", "angle") else abs(value)
                    margin = 1e-3 * (high - low)
                    item["properties"][prop] = float(np.clip(value + scale * span * rng.normal(),
                                                             low + margin, high - margin))
    return fixture


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    root = Path(__file__).resolve().parents[1]
    parser.add_argument("--cpus", type=int)
    parser.add_argument("--setup", type=Path, default=root / "examples/data/uifo_800_3000.json")
    parser.add_argument("--variation", type=int, help="Perturb every optimizable property (random seed)")
    parser.add_argument("--scale", type=float, default=0.02, help="Relative size of the perturbation")
    parser.add_argument("--fmin", type=float, default=800.0)
    parser.add_argument("--fmax", type=float, default=3000.0)
    parser.add_argument("--count", type=int, default=101)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--save-arrays", type=Path)
    args = parser.parse_args()

    phases = [{"key": "imports", "seconds": IMPORT_SECONDS}]

    def timed(key, function):
        start = perf_counter()
        result = function()
        jax.block_until_ready(result)
        phases.append({"key": key, "seconds": perf_counter() - start})
        return result

    def compile_phase(key, function, *values):
        lowered = timed(key + "_lower", lambda: jax.jit(function).lower(*values))
        return timed(key + "_compile", lowered.compile)

    def initialize():
        jax.config.update("jax_enable_x64", True)
        jax.config.update("jax_enable_compilation_cache", False)
        return jax.devices("cpu")

    timed("initialize", initialize)
    fixture = timed("load", lambda: json.loads(args.setup.read_bytes()))
    if args.variation is not None:
        fixture = vary(fixture, args.variation, args.scale)  # input generation, outside the timer

    def build_inputs():
        setup = df.Setup.from_data(fixture)
        pairs = constrain_inter_grid_cell_spaces(setup.parameters, PROPERTIES)
        initial = []
        for pair in pairs:
            members = pair if isinstance(pair[0], list) else [pair]
            name, prop = members[0]
            initial.append(fixture["nodes" if name in fixture["nodes"] else "edges"][name]["properties"][prop])
        parameters = jnp.asarray(initial, dtype=jnp.float64)
        frequencies = jnp.asarray(np.linspace(args.fmin, args.fmax, args.count), dtype=jnp.float64)
        reference = jnp.ones(args.count, dtype=jnp.float64)
        arrays, ports, *_ = df.run_build_step(setup, [("f", "frequency")], frequencies, pairs)
        arrays["optimized_parameters"] = parameters
        return arrays, jnp.asarray(ports), parameters, frequencies, reference, pairs, jnp.asarray(1.0)

    arrays, ports, parameters, frequencies, reference, pairs, one = timed("build", build_inputs)
    forward = compile_phase("forward", forward_with_pullback, parameters, arrays)
    outputs, simulation_pullback = timed("forward", lambda: forward(parameters, arrays))
    sensitivity_fn = compile_phase("sensitivity", sensitivity_with_pullback, outputs, ports, reference)
    loss, readout_pullback, (sensitivity, powers) = timed("sensitivity", lambda: sensitivity_fn(outputs, ports, reference))
    gradient_fn = compile_phase("gradient", backward, simulation_pullback, readout_pullback, one)
    gradient = timed("gradient", lambda: gradient_fn(simulation_pullback, readout_pullback, one))
    host = timed("host_transfer", lambda: jax.device_get((outputs, sensitivity, powers, loss, gradient)))
    total = sum(p["seconds"] for p in phases)
    print(f"{args.setup.name} variation={args.variation} frequencies={args.count} variables={len(parameters)}: "
          f"first-run total {total:.3f} s", flush=True)

    # Validation (not timed).
    del simulation_pullback, readout_pullback
    host_outputs, host_sensitivity, host_powers, host_loss, host_gradient = host
    finite = all(np.isfinite(v).all() for v in jax.tree_util.tree_leaves(host))
    positive = bool(np.all(host_sensitivity > 0))
    nonzero = bool(np.any(host_gradient != 0))
    # Central differences on the largest finite gradient entry of a parameter away from its bounds.
    names = [pair[0][1] if isinstance(pair[0], list) else pair[1] for pair in pairs]
    inside = np.array([BOUNDS[n][0] + 0.01 < float(v) < BOUNDS[n][1] - 0.01 if n in BOUNDS else True
                       for n, v in zip(names, np.asarray(parameters))])
    candidates = np.where(np.isfinite(host_gradient) & inside, np.abs(host_gradient), -1.0)
    index = int(np.argmax(candidates))
    evaluate = jax.jit(lambda p: readout(df.simulate(**dict(arrays, optimized_parameters=p)), ports, reference)[0])
    estimates = []
    for step in (1e-3, 5e-4):
        scaled = step * max(abs(float(parameters[index])), 1.0)
        estimates.append((float(evaluate(parameters.at[index].add(scaled))) -
                          float(evaluate(parameters.at[index].add(-scaled)))) / (2 * scaled))
    fd_ok = all(abs(e - float(host_gradient[index])) <= 0.01 * abs(e) + 1e-6 for e in estimates)
    status = "PASS" if finite and positive and nonzero and fd_ok else "FAIL"
    print(f"    [{status}: finite={finite} positive={positive} nonzero={nonzero} fd={fd_ok}]  "
          + ", ".join(f"{p['key']} {p['seconds']:.3f}" for p in phases))
    if args.output:
        args.output.write_text(json.dumps({"total": total, "phases": phases, "status": status}, indent=2))
    if args.save_arrays:
        np.savez_compressed(args.save_arrays, carrier=host_outputs[0], signal=host_outputs[1], noise=host_outputs[2],
                            sensitivity=host_sensitivity, powers=host_powers, gradient=host_gradient,
                            parameters=np.asarray(parameters), frequencies=np.asarray(frequencies))


if __name__ == "__main__":
    main()
