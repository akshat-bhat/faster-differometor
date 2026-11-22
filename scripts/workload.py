"""Build the exact benchmark workload outside the timer, for probes and debugging.

Mirrors build_inputs() and readout() in benchmark.py, so anything measured here matches what
the scored run sees. Import this from scripts in this folder:

    from workload import build_workload, loss_fn, jax
    w = build_workload()
    value, grad = jax.jit(jax.value_and_grad(loss_fn))(w["parameters"], w["arrays"], w["ports"], w["expected"])
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ["JAX_ENABLE_X64"] = "true"

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import jax  # noqa: E402

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

import differometor as df  # noqa: E402
from differometor.setups import constrain_inter_grid_cell_spaces  # noqa: E402

DATA = REPO / "examples" / "data"
PROPERTIES = ["reflectivity", "tuning", "db", "angle", "power", "mass", "length"]


def build_workload(fixture: str = "uifo_800_3000.json", reference: str = "uifo_800_3000_test_data.json") -> dict:
    """Setup + prepared simulate() arguments, identical to benchmark.py's build phase."""
    fixture_data = json.loads((DATA / fixture).read_text())
    reference_data = json.loads((DATA / reference).read_text())
    setup = df.Setup.from_data(fixture_data)
    pairs = constrain_inter_grid_cell_spaces(setup.parameters, PROPERTIES)
    initial = []
    for pair in pairs:
        members = pair if isinstance(pair[0], list) else [pair]
        name, prop = members[0]
        initial.append(fixture_data["nodes" if name in fixture_data["nodes"] else "edges"][name]["properties"][prop])
    parameters = jnp.asarray(initial, dtype=jnp.float64)
    frequencies = jnp.asarray(reference_data["frequencies"], dtype=jnp.float64)
    expected = jnp.asarray(reference_data["sensitivities"], dtype=jnp.float64)
    arrays, ports, *_ = df.run_build_step(setup, [("f", "frequency")], frequencies, pairs)
    arrays["optimized_parameters"] = parameters
    return {"setup": setup, "arrays": arrays, "ports": jnp.asarray(ports), "parameters": parameters,
            "frequencies": frequencies, "expected": expected, "pairs": pairs}


def readout(outputs, detector_ports, reference):
    """Same as benchmark.readout: (loss, (sensitivity, powers))."""
    carrier, signal, noise = outputs
    signals = df.signal_detector(carrier, signal)[detector_ports]
    detected = signals.squeeze() if detector_ports.shape[0] == 1 else signals[0] - signals[1]
    sensitivity = (noise / jnp.abs(detected)).squeeze()
    loss = jnp.mean(jnp.log10(sensitivity / reference))
    return loss, (sensitivity, df.power_detector(carrier))


def loss_fn(parameters, arrays, detector_ports, reference):
    """Scalar objective the benchmark differentiates."""
    return readout(df.simulate(**dict(arrays, optimized_parameters=parameters)), detector_ports, reference)[0]
