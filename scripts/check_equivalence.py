#!/usr/bin/env python3
"""Check the sparse engine against the original dense implementation.

    python scripts/check_equivalence.py            # both checks
    python scripts/check_equivalence.py --unit     # only the custom VJP unit test

1. Unit test: the sparse linear block's hand-written VJP against JAX autodiff of
   dense solves, on random complex systems.
2. Full workload: simulate (sparse) vs simulate_reference (dense) on the public
   setup: outputs, sensitivity, loss and all 193 gradient entries, plus timings.
"""
from __future__ import annotations

import argparse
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
from differometor.setups import constrain_inter_grid_cell_spaces  # noqa: E402
from differometor.simulate import run_build_step_reference, simulate_reference  # noqa: E402
from differometor.sparse import SimulationPlan, make_linear_block  # noqa: E402

PROPERTIES = ["reflectivity", "tuning", "db", "angle", "power", "mass", "length"]


def unit_test(seed: int = 0, n: int = 40, frequencies: int = 3, detectors: int = 2) -> bool:
    rng = np.random.default_rng(seed)
    dense_pattern = (rng.random((n, n)) < 0.12) | np.eye(n, dtype=bool)
    rows, cols = np.nonzero(dense_pattern)
    order = np.lexsort((rows, cols))
    rows, cols = rows[order], cols[order]
    indptr = np.concatenate([[0], np.cumsum(np.bincount(cols, minlength=n))])
    plan = SimulationPlan(signal_size=n, a_rows=rows, a_columns=cols, a_indptr=indptr)
    block = make_linear_block(plan)

    def cplx(*shape):
        return jnp.asarray(rng.normal(size=shape) + 1j * rng.normal(size=shape))

    values = cplx(frequencies, len(rows)) + jnp.where(jnp.asarray(rows == cols), 5.0, 0.0)
    b, s = cplx(frequencies, n), cplx(detectors, frequencies, n)
    cx, cw = cplx(frequencies, n), cplx(detectors, frequencies, n)

    def dense(values, b, s):
        a = jnp.zeros((frequencies, n, n), complex).at[:, rows, cols].set(values)
        x = jnp.linalg.solve(a, b[..., None])[..., 0]
        ah = jnp.conj(jnp.transpose(a, (0, 2, 1)))
        w = jax.vmap(lambda v: jnp.linalg.solve(ah, v[..., None])[..., 0])(s)
        return x, w

    def objective(fn):
        def f(values, b, s):
            x, w = fn(values, b, s)
            # Non-holomorphic, real-valued: exercises the full complex cotangent convention.
            return jnp.sum(jnp.real(cx * x)) + jnp.sum(jnp.abs(w * cw) ** 2) + jnp.sum(jnp.imag(x) ** 3)
        return f

    ok = True
    xs, ws = block(values, b, s)
    xd, wd = dense(values, b, s)
    for name, a, ref in [("x", xs, xd), ("w", ws, wd)]:
        err = float(jnp.max(jnp.abs(a - ref)) / jnp.max(jnp.abs(ref)))
        ok &= err < 1e-10
        print(f"  forward {name}: rel err {err:.2e}")
    gs = jax.grad(objective(block), argnums=(0, 1, 2))(values, b, s)
    gd = jax.grad(objective(dense), argnums=(0, 1, 2))(values, b, s)
    for name, a, ref in zip(("values", "b", "s"), gs, gd):
        err = float(jnp.max(jnp.abs(a - ref)) / jnp.max(jnp.abs(ref)))
        ok &= err < 1e-9
        print(f"  grad wrt {name}: rel err {err:.2e}")
    # Under jit + split vjp, as benchmark.py uses it.
    out, pullback = jax.jit(lambda v, bb, ss: jax.vjp(block, v, bb, ss))(values, b, s)
    g_split = jax.jit(lambda pb, ct: pb(ct))(pullback, (cx, cw))
    out_d, pullback_d = jax.vjp(dense, values, b, s)
    g_dense = pullback_d((cx, cw))
    for name, a, ref in zip(("values", "b", "s"), g_split, g_dense):
        err = float(jnp.max(jnp.abs(a - ref)) / jnp.max(jnp.abs(ref)))
        ok &= err < 1e-9
        print(f"  jit split-vjp wrt {name}: rel err {err:.2e}")
    print("UNIT", "PASS" if ok else "FAIL")
    return ok


def detector_check() -> bool:
    """Callback signal_detector (traced path) vs the jax.numpy formula: values and VJPs."""
    from differometor.components import _signal_detector_traced

    def plain(c, s):
        n = c.shape[0]
        return jnp.conj(c) * s[:n] + c * s[n:2 * n]

    rng = np.random.default_rng(2)
    ok = True
    for c_shape, s_shape in [((286, 1), (751, 101)), ((5,), (12,)), ((4, 3), (9, 3))]:
        c = jnp.asarray(rng.normal(size=c_shape) + 1j * rng.normal(size=c_shape))
        s = jnp.asarray(rng.normal(size=s_shape) + 1j * rng.normal(size=s_shape))
        y, pb = jax.vjp(jax.jit(_signal_detector_traced), c, s)
        yr, pbr = jax.vjp(plain, c, s)
        ct = jnp.asarray(rng.normal(size=yr.shape) + 1j * rng.normal(size=yr.shape))
        errs = [float(jnp.max(jnp.abs(y - yr)))] + [float(jnp.max(jnp.abs(a - b))) for a, b in zip(pb(ct), pbr(ct))]
        good = max(errs) < 1e-12
        ok &= good
        print(f"  signal_detector {c_shape}x{s_shape}: max err value/c_bar/s_bar {errs[0]:.1e}/{errs[1]:.1e}/{errs[2]:.1e}")
    from differometor.components import _power_detector_traced, EPSILON_0C
    for dtype in (complex, float):
        c = rng.normal(size=(286, 3)) + (1j * rng.normal(size=(286, 3)) if dtype is complex else 0)
        c = jnp.asarray(c)
        p, pb = jax.vjp(jax.jit(_power_detector_traced), c)
        pr, pbr = jax.vjp(lambda z: 0.5 * EPSILON_0C * jnp.abs(z) ** 2, c)
        ct = jnp.asarray(rng.normal(size=pr.shape))
        errs = [float(jnp.max(jnp.abs(p - pr))), float(jnp.max(jnp.abs(pb(ct)[0] - pbr(ct)[0])))]
        good = max(errs) < 1e-12 and p.dtype == pr.dtype
        ok &= good
        print(f"  power_detector {dtype.__name__}: max err value/grad {errs[0]:.1e}/{errs[1]:.1e}")
    print("DETECTOR", "PASS" if ok else "FAIL")
    return ok


def kernel_check(arrays) -> bool:
    """NumPy-interpreted value + Jacobian of every component function vs JAX (jacfwd)."""
    from differometor.components import FUNCTIONS
    from differometor.host import kernel

    plan = arrays["plan"]
    rng = np.random.default_rng(1)
    params = np.real(np.asarray(arrays["parameters"]))[0]
    ok = True
    seen = set()
    for stage in ("carrier_groups", "signal_groups", "noise_groups"):
        for function_index, input_indices in getattr(plan, stage):
            if function_index in seen:
                continue
            seen.add(function_index)
            fn = FUNCTIONS[function_index]
            # Small perturbations of the setup's own values (stays inside physical ranges).
            x = params[input_indices] * (1 + 1e-6 * rng.normal(size=input_indices.shape))
            with np.errstate(all="ignore"):
                value, jac = kernel(fn, (input_indices.shape[1],))(x[None])
            ref_value = np.asarray(jax.vmap(fn)(jnp.asarray(x)))
            ref_jac = np.asarray(jax.vmap(jax.jacfwd(fn))(jnp.asarray(x)))  # (K, 4, I)
            jac = np.moveaxis(jac[:, 0], 0, -1)
            same_nan = np.array_equal(np.isnan(value[0]), np.isnan(ref_value)) and \
                np.array_equal(np.isnan(jac), np.isnan(ref_jac))
            ev = np.nanmax(np.abs(value[0] - ref_value)) / max(np.nanmax(np.abs(ref_value)), 1e-300)
            ej = np.nanmax(np.abs(jac - ref_jac)) / max(np.nanmax(np.abs(ref_jac)), 1e-300)
            good = same_nan and ev < 1e-12 and ej < 1e-10
            ok &= good
            print(f"  {fn.__name__:38s} value {ev:.1e}  jacobian {ej:.1e}  {'ok' if good else 'MISMATCH'}")
    print("KERNELS", "PASS" if ok else "FAIL")
    return ok


def workload_check() -> bool:
    fixture = json.loads((ROOT / "examples/data/uifo_800_3000.json").read_text())
    reference = json.loads((ROOT / "examples/data/uifo_800_3000_test_data.json").read_text())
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

    def loss_fn(simulate, arrays, ports):
        def f(p):
            carrier, signal, noise = simulate(**dict(arrays, optimized_parameters=p))
            signals = df.signal_detector(carrier, signal)[ports]
            detected = signals.squeeze() if ports.shape[0] == 1 else signals[0] - signals[1]
            sens = (noise / jnp.abs(detected)).squeeze()
            return jnp.mean(jnp.log10(sens / target)), (carrier, signal, noise, sens)
        return f

    results = {}
    for name, builder, simulate in [("reference", run_build_step_reference, simulate_reference),
                                    ("sparse", df.run_build_step, df.simulate)]:
        t = time.perf_counter()
        arrays, ports, *_ = builder(setup, [("f", "frequency")], freqs, pairs)
        ports = jnp.asarray(ports)
        t_build = time.perf_counter() - t
        if name == "sparse":
            kernels_ok = kernel_check(arrays)
        fn = jax.jit(jax.value_and_grad(loss_fn(simulate, arrays, ports), has_aux=True))
        t = time.perf_counter()
        compiled = fn.lower(params).compile()
        t_compile = time.perf_counter() - t
        t = time.perf_counter()
        (loss, aux), grad = jax.block_until_ready(compiled(params))
        t_run = time.perf_counter() - t
        results[name] = dict(loss=loss, grad=np.asarray(grad), carrier=np.asarray(aux[0]),
                             signal=np.asarray(aux[1]), noise=np.asarray(aux[2]), sens=np.asarray(aux[3]))
        print(f"  {name:9s} build {t_build:.2f}s  compile {t_compile:.2f}s  run {t_run:.3f}s  "
              f"max|log err| {float(jnp.max(jnp.abs(jnp.log(aux[3]) - jnp.log(target)))):.3e}")

    ref, new = results["reference"], results["sparse"]
    ok = True
    for key in ("carrier", "signal", "noise", "sens"):
        a, b = new[key], ref[key]
        rel = np.max(np.abs(a - b)) / np.max(np.abs(b))
        print(f"  {key:8s} max rel diff (vs max) {rel:.2e}")
        ok &= rel < 1e-5
    g, gr = new["grad"], ref["grad"]
    grad_rel = np.abs(g - gr) / (np.abs(gr) + 1e-12 * np.max(np.abs(gr)))
    print(f"  loss diff {abs(float(new['loss'] - ref['loss'])):.2e}; gradient: norm rel diff "
          f"{np.linalg.norm(g - gr) / np.linalg.norm(gr):.2e}, worst entry rel diff {grad_rel.max():.2e} "
          f"(index {int(grad_rel.argmax())}), entries > 1e-4 rel: {int((grad_rel > 1e-4).sum())}")
    ok &= np.linalg.norm(g - gr) / np.linalg.norm(gr) < 1e-5
    ok &= kernels_ok

    # Full-Jacobian path: gradients w.r.t. the base parameter vector and the frequencies too.
    full = {}
    for name, builder, simulate in [("reference", run_build_step_reference, simulate_reference),
                                    ("sparse", df.run_build_step, df.simulate)]:
        arrays, ports, *_ = builder(setup, [("f", "frequency")], freqs, pairs)
        ports = jnp.asarray(ports)

        def loss(p, base, sweep, simulate=simulate, arrays=arrays, ports=ports):
            a = dict(arrays, optimized_parameters=p, parameters=base, signal_changing_values=sweep)
            carrier, signal, noise = simulate(**a)
            detected = df.signal_detector(carrier, signal)[ports].squeeze()
            return jnp.mean(jnp.log10((noise / jnp.abs(detected)) / target))

        grads = jax.jit(jax.grad(loss, argnums=(0, 1, 2)))(
            params, arrays["parameters"], arrays["signal_changing_values"])
        full[name] = [np.asarray(x) for x in grads]
    for label, a, b in zip(("optimized", "parameters (real)", "frequencies"), full["sparse"], full["reference"]):
        a, b = np.real(a), np.real(b)
        rel = np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-300)
        print(f"  full-mode grad wrt {label:18s} norm rel diff {rel:.2e}")
        ok &= rel < 1e-5
    print("WORKLOAD", "PASS" if ok else "FAIL")
    return ok


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--unit", action="store_true")
    parser.add_argument("--fallback", action="store_true",
                        help="Force the traced JAX sparse path (used when the host engine is unavailable)")
    args = parser.parse_args()
    if args.fallback:
        import differometor.sparse
        differometor.sparse.HOST_ENGINE = False
    passed = unit_test()
    passed &= detector_check()
    if not args.unit:
        passed &= workload_check()
    raise SystemExit(0 if passed else 1)
