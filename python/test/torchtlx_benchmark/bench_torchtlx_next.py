"""Benchmark TorchTLX Next against stock Inductor on B200.

Each workload is one ATen definition: the semantic source of truth for every arm.

* oracle: eager ATen (correctness only, not a performance baseline)
* PT2 arms: ``torch.compile`` of the same function, with
  - ``pt2``: default Inductor, torchTLX off;
  - ``pt2-max-autotune``: ``max_autotune``, torchTLX off;
  - ``pt2-torchtlx``: ``max_autotune`` with torchTLX ``tlx_mode="allow"``.
* test arm: ``torchtlx_next.compile_graph`` on the traced ATen graph, no per-workload intervention.

All arms see the same inputs and return the same outputs, intermediates included.
Execution is measured with CUDA graphs, paired over several rounds; compilation and
autotuning time are reported separately. Unsupported or failing arms are reported, not dropped.

Usage::

    python python/test/torchtlx_benchmark/bench_torchtlx_next.py [--workload NAME] [--per-unit N] [--dump DIR]
"""

from __future__ import annotations

import argparse
import dataclasses
import inspect
import logging
import os
import statistics
import time
from collections.abc import Callable

import torch
from triton.testing import do_bench_cudagraph

aten = torch.ops.aten
BF16, F32 = torch.bfloat16, torch.float32


def _linear(x, w, b):
    # bf16 GEMM accumulated in fp32, bias added before one rounding (ATen addmm).
    return aten.addmm.default(b, x, aten.t.default(w))


def two_linear_addcmul(x, w1, b1, w2, b2, residual):
    projected = _linear(_linear(x, w1, b1), w2, b2)
    out = aten.add.Tensor(
        aten._to_copy.default(x, dtype=F32),
        aten.mul.Tensor(aten._to_copy.default(residual, dtype=F32), aten._to_copy.default(projected, dtype=F32)))
    return aten._to_copy.default(out, dtype=BF16)


def linear_linear(x, w1, b1, w2, b2):
    h = _linear(x, w1, b1)
    return h, _linear(h, w2, b2)


def transpose_bmm_bmm(g, e):
    z = aten.bmm.default(aten.transpose.int(e, 1, 2), g)
    return z, aten.bmm.default(e, z)


def linear_rmsnorm_linear(x, w1, gamma, w2):
    h = aten.mm.default(x, aten.t.default(w1))
    hf = aten._to_copy.default(h, dtype=F32)
    rstd = aten.rsqrt.default(aten.add.Tensor(aten.mean.dim(aten.mul.Tensor(hf, hf), [-1], True), 1e-6))
    n = aten._to_copy.default(aten.mul.Tensor(aten.mul.Tensor(hf, rstd), aten._to_copy.default(gamma, dtype=F32)),
                              dtype=BF16)
    return aten.mm.default(n, aten.t.default(w2))


def _layer_norm(x, weight, bias, eps=1e-5):
    xf = aten._to_copy.default(x, dtype=F32)
    mean = aten.mean.dim(xf, [-1], True)
    centered = aten.sub.Tensor(xf, mean)
    rstd = aten.rsqrt.default(aten.add.Scalar(aten.mean.dim(aten.mul.Tensor(centered, centered), [-1], True), eps))
    y = aten.add.Tensor(aten.mul.Tensor(aten.mul.Tensor(centered, rstd), aten._to_copy.default(weight, dtype=F32)),
                        aten._to_copy.default(bias, dtype=F32))
    return aten._to_copy.default(y, dtype=BF16), mean, rstd


def linear_layernorm_linear_layernorm(x, w1, b1, g1, be1, w2, b2, g2, be2):
    # Every intermediate and both LayerNorms' statistics are outputs.
    h = _linear(x, w1, b1)
    hn, hmean, hrstd = _layer_norm(h, g1, be1)
    y = _linear(hn, w2, b2)
    yn, ymean, yrstd = _layer_norm(y, g2, be2)
    return h, hn, hmean, hrstd, y, yn, ymean, yrstd


def linear_layernorm(x, w, b, g, be):
    # LayerNorm over the linear's output row: one GEMM tile can cover the whole reduced axis.
    return _layer_norm(_linear(x, w, b), g, be)


def swiglu_down(x, w_gate, w_up, w_down):
    # Two producer contractions sharing x feed one consumer contraction.
    gate = aten.mm.default(x, aten.t.default(w_gate))
    up = aten.mm.default(x, aten.t.default(w_up))
    return aten.mm.default(aten.mul.Tensor(aten.silu.default(gate), up), aten.t.default(w_down))


def gemm_silu_gemm(x, w1, w2):
    return aten.mm.default(aten.silu.default(aten.mm.default(x, aten.t.default(w1))), aten.t.default(w2))


def _randn(*shape, scale=1.0):
    return (torch.randn(*shape, device="cuda") * scale).to(BF16)


@dataclasses.dataclass(frozen=True)
class Workload:
    fn: Callable
    shape: tuple[int, ...]
    inputs: Callable[[tuple[int, ...]], list[torch.Tensor]]
    # Error accepted against the eager oracle, per output, relative to its (and each row's) magnitude.
    tolerance: float = 2e-2


def _addcmul_inputs(s):
    m, k, h = s
    return [
        _randn(m, k),
        _randn(h, k, scale=k**-0.5),
        _randn(h, scale=0.1),
        _randn(k, h, scale=h**-0.5),
        _randn(k, scale=0.1),
        _randn(m, k)
    ]


def _chain_inputs(s):
    m, k, h, n = s
    return [
        _randn(m, k),
        _randn(h, k, scale=k**-0.5),
        _randn(h, scale=0.1),
        _randn(n, h, scale=h**-0.5),
        _randn(n, scale=0.1)
    ]


WORKLOADS: dict[str, Workload] = {
    "two_linear_addcmul":
    Workload(two_linear_addcmul, (1024, 8192, 1024), _addcmul_inputs),
    "linear_linear":
    Workload(linear_linear, (2048, 8192, 1024, 8192), _chain_inputs),
    "transpose_bmm_bmm":
    Workload(transpose_bmm_bmm, (512, 768, 256, 96),
             lambda s: [_randn(s[0], s[1], s[3], scale=0.1),
                        _randn(s[0], s[1], s[2], scale=0.1)]),
    "linear_rmsnorm_linear":
    Workload(
        linear_rmsnorm_linear, (8192, 1024, 2048, 256), lambda s: [
            _randn(s[0], s[1]),
            _randn(s[2], s[1], scale=s[1]**-0.5), (1 + 0.1 * torch.randn(s[2], device="cuda")).to(BF16),
            _randn(s[3], s[2], scale=s[2]**-0.5)
        ]),
    "linear_layernorm_linear_layernorm":
    Workload(
        linear_layernorm_linear_layernorm, (2048, 8192, 1024, 8192), lambda s: [
            _randn(s[0], s[1]),
            _randn(s[2], s[1], scale=s[1]**-0.5),
            _randn(s[2], scale=0.5),
            (1 + 0.1 * torch.randn(s[2], device="cuda")).to(BF16),
            _randn(s[2], scale=0.1),
            _randn(s[3], s[2], scale=s[2]**-0.5),
            _randn(s[3], scale=0.5),
            (1 + 0.1 * torch.randn(s[3], device="cuda")).to(BF16),
            _randn(s[3], scale=0.1),
        ]),
    "linear_layernorm":
    Workload(
        linear_layernorm, (32768, 1024, 256), lambda s: [
            _randn(s[0], s[1]),
            _randn(s[2], s[1], scale=s[1]**-0.5),
            _randn(s[2], scale=0.5),
            (1 + 0.1 * torch.randn(s[2], device="cuda")).to(BF16),
            _randn(s[2], scale=0.1),
        ]),
    "swiglu_down":
    Workload(
        swiglu_down, (8192, 2048, 5632, 2048), lambda s: [
            _randn(s[0], s[1]),
            _randn(s[2], s[1], scale=s[1]**-0.5),
            _randn(s[2], s[1], scale=s[1]**-0.5),
            _randn(s[3], s[2], scale=s[2]**-0.5),
        ]),
    "gemm_silu_gemm":
    Workload(gemm_silu_gemm, (8192, 1024, 4096, 256),
             lambda s: [_randn(s[0], s[1]),
                        _randn(s[2], s[1], scale=s[1]**-0.5),
                        _randn(s[3], s[2], scale=s[2]**-0.5)]),
}

_PT2_MODES = {
    "pt2": {"triton.tlx_mode": None},
    "pt2-max-autotune": {"triton.tlx_mode": None, "max_autotune": True},
    "pt2-torchtlx": {"triton.tlx_mode": "allow", "max_autotune": True},
}


def _check(arm: "Arm", outs, refs, tol: float) -> None:
    """Every output against the eager oracle with ``tol``: count, shape, dtype, non-finite placement, global and
    per-row error (``api.check_outputs``)."""
    from triton.language.extra.tlx.inductor.torchtlx_next import api

    n = len(refs) if isinstance(refs, (tuple, list)) else 1
    ratio, why = api.check_outputs(outs, refs, [tol] * n)
    arm.error = ratio * tol
    if ratio > 1:
        arm.status = f"wrong: {why}"


@dataclasses.dataclass
class Arm:
    name: str
    run: Callable[[], object] | None = None
    compile_s: float = float("nan")
    error: float = float("nan")
    status: str = "ok"
    ms: float = float("nan")


def _pt2_arm(name: str, fn, xs, ref, tol) -> Arm:
    from torch._inductor import config

    arm = Arm(name)
    modes = dict(_PT2_MODES[name])
    if not hasattr(config.triton, "tlx_mode"):
        # This PyTorch has no torchTLX: stock arms are already torchTLX-off.
        if modes.pop("triton.tlx_mode"):
            arm.status = "unavailable: this PyTorch has no torchTLX (inductor config triton.tlx_mode)"
            return arm
    torch._dynamo.reset()
    try:
        with config.patch(modes):
            compiled = torch.compile(fn, fullgraph=True)
            t0 = time.perf_counter()
            out = compiled(*xs)
            torch.cuda.synchronize()
            arm.compile_s = time.perf_counter() - t0
        arm.run = lambda: compiled(*xs)
        _check(arm, out, ref, tol)
    except Exception as e:  # noqa: BLE001  a failing arm is reported, not dropped
        arm.status = f"failed: {type(e).__name__}: {str(e).splitlines()[0][:120]}"
    return arm


def _configs(variant: str):
    """Configs-only variants: the compiler is unchanged, only the knowledge it is given differs."""
    from triton.language.extra.tlx.inductor.torchtlx_next import default_configs as dc

    d = dc.DEFAULT
    return {
        "default":
        d,
        # Row units may also be realized by Inductor; the search measures both.
        "rows-inductor":
        dataclasses.replace(d, name="rows-inductor",
                            scheduling=dataclasses.replace(d.scheduling, row_realizations=("generated", "inductor"))),
        # STREAM keeps a program's hidden row block resident instead of streaming it
        # (it replaces the streamed recipe: with equal estimates, the streamed options would sort first).
        "resident-hidden":
        dataclasses.replace(
            d, name="resident-hidden",
            recipes=tuple(dc.STREAM_RESIDENT_HIDDEN if r is dc.STREAM_CONTRACTION_CHAIN else r for r in d.recipes)),
        # SLAB's GEMM2 may also run tlx.ops' MMA role on the resident Z.
        "slab-tlx-ops":
        dataclasses.replace(d, name="slab-tlx-ops", recipes=d.recipes + (dc.SLAB_RESIDENT_TLX_OPS, )),
    }[variant]


def _next_arm(fn, xs, ref, tol, per_unit: int, allow_sampled: bool = False,
              variant: str = "default") -> tuple[Arm, object]:
    from torch.fx.experimental.proxy_tensor import make_fx
    from triton.language.extra.tlx.inductor.torchtlx_next import api

    arm = Arm("torchtlx-next" + (" +sampled" if allow_sampled else "") +
              ("" if variant == "default" else f" [{variant}]"))
    plan = gm = None
    names = list(inspect.signature(fn).parameters)[:len(xs)]
    try:
        metas = [torch.empty_strided(t.shape, t.stride(), dtype=t.dtype, device="meta") for t in xs]
        gm = make_fx(fn)(*metas)
        t0 = time.perf_counter()
        plan = api.compile_graph(gm, xs, input_names=names, per_unit=per_unit, allow_sampled_rewrites=allow_sampled,
                                 configs=_configs(variant))
        arm.compile_s = time.perf_counter() - t0
        out = plan(*xs)
        arm.run = lambda: plan(*xs)
        _check(arm, out, ref, tol)
    except Exception as e:  # noqa: BLE001  unsupported programs are reported, not dropped
        arm.status = f"unsupported: {type(e).__name__}: {str(e).splitlines()[0][:120]}"
        if gm is not None and logging.getLogger(api.__name__).isEnabledFor(logging.DEBUG):
            print(api.legality(gm, names))
    return arm, plan


def _paired(arms: list[Arm], rounds: int) -> None:
    live = [a for a in arms if a.run is not None and a.status == "ok"]
    samples: dict[str, list[float]] = {a.name: [] for a in live}
    for i in range(rounds):
        for a in live:
            samples[a.name].append(do_bench_cudagraph(a.run, rep=100))
        print(f"  paired round {i + 1}/{rounds}", flush=True)
    for a in live:
        a.ms = statistics.median(samples[a.name])


def _breakdown(arm: Arm, iters: int = 20) -> None:
    """Per-kernel GPU time of one arm from the profiler (warm L2, eager launches)."""
    from torch.profiler import ProfilerActivity, profile

    arm.run()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(iters):
            arm.run()
        torch.cuda.synchronize()
    print(f"  {arm.name}:")
    for evt in sorted(prof.key_averages(), key=lambda e: -e.device_time_total):
        if evt.device_time_total > 0:
            print(f"    {evt.device_time_total / iters / 1e3:8.4f} ms  x{evt.count // iters}  {evt.key[:80]}")


def _inductor_rows_arm(plan, xs, ref, tol) -> Arm | None:
    """The chosen plan with every row unit realized by Inductor instead: same boundaries, same partials."""
    from triton.language.extra.tlx.inductor.torchtlx_next import api
    from triton.language.extra.tlx.inductor.torchtlx_next.lower import RowConfig

    if not any("ROWS" in launch.kernel.constexprs for launch in plan.lowered.launches):
        return None
    arm = Arm("torchtlx-next rows=inductor")
    keys = ["", *(c.out for c in plan.program.contracts())]
    try:
        # Configs that offer the Inductor realization (an explicit strategy must stay within its Configs).
        cfgs = dataclasses.replace(
            plan.configs, scheduling=dataclasses.replace(plan.configs.scheduling, row_realizations=("inductor", )))
        other = api.build(plan.program, dataclasses.replace(plan.strategy,
                                                            rows={k: RowConfig("inductor")
                                                                  for k in keys}), configs=cfgs)
        t0 = time.perf_counter()
        out = other(*xs)
        torch.cuda.synchronize()
        arm.compile_s = time.perf_counter() - t0
        arm.run = lambda: other(*xs)
        _check(arm, out, ref, tol)
    except Exception as e:  # noqa: BLE001  reported, not dropped
        arm.status = f"failed: {type(e).__name__}: {str(e).splitlines()[0][:120]}"
    return arm


def run(name: str, per_unit: int, rounds: int, show_plan: bool, breakdown: bool = False, dump: str = "",
        allow_sampled: bool = False, variant: str = "default", pt2: bool = True) -> None:
    w = WORKLOADS[name]
    torch.manual_seed(0)
    xs = w.inputs(w.shape)
    ref = w.fn(*xs)
    arms = [_pt2_arm(m, w.fn, xs, ref, w.tolerance) for m in (_PT2_MODES if pt2 else ["pt2"])]
    nxt, plan = _next_arm(w.fn, xs, ref, w.tolerance, per_unit, allow_sampled, variant)
    arms.append(nxt)
    if plan is not None and nxt.status == "ok":
        rows = _inductor_rows_arm(plan, xs, ref, w.tolerance)
        if rows is not None:
            arms.append(rows)
    if plan is not None and nxt.status == "ok":
        # The chosen plan with PDL off: kernel boundaries fully serialized.
        from triton.language.extra.tlx.inductor.torchtlx_next import api

        serial = api.build(plan.program, dataclasses.replace(plan.strategy, pdl=not plan.strategy.pdl), plan.numerics,
                           plan.variant, plan.configs)
        other = Arm(f"torchtlx-next pdl {'on' if serial.strategy.pdl else 'off'}", run=lambda: serial(*xs))
        _check(other, serial(*xs), ref, w.tolerance)
        arms.append(other)
    _paired(arms, rounds)
    base = arms[0].ms
    print(f"\n{name} {w.shape}  (CUDA graph, paired median of {rounds} rounds; compile time excluded)")
    print(f"{'arm':<34} {'ms':>9} {'vs pt2':>7} {'compile s':>10} {'rel err':>9}  status")
    for a in arms:
        print(f"{a.name:<34} {a.ms:9.4f} {base / a.ms:7.3f} {a.compile_s:10.1f} {a.error:9.2e}  {a.status}")
    if plan is not None:
        print(f"torchtlx-next: validated by {plan.oracle}; pdl {'on' if plan.strategy.pdl else 'off'}; variant "
              f"{plan.variant}" + ("; sampled-only rewrites allowed (opt-in)" if allow_sampled else ""))
    if show_plan and plan is not None:
        print(plan.describe())
        print(plan.stats.text())
    if dump and plan is not None:
        from triton.language.extra.tlx.inductor.torchtlx_next import api

        print("\n".join(api.dump(plan, os.path.join(dump, name))))
    if breakdown:
        for a in arms:
            if a.run is not None and a.status == "ok":
                _breakdown(a)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workload", choices=sorted(WORKLOADS), action="append")
    parser.add_argument("--per-unit", type=int, default=24, help="options measured per kernel unit")
    parser.add_argument("--rounds", type=int, default=7)
    parser.add_argument("--show-plan", action="store_true")
    parser.add_argument("--breakdown", action="store_true", help="per-kernel GPU time of every arm")
    parser.add_argument("--verbose", action="store_true",
                        help="log every rejected TorchTLX Next candidate and, if none lowers, why")
    parser.add_argument("--dump", default="",
                        help="directory for the ATen graph, Program, plan, TLX source, search log")
    parser.add_argument("--configs", default="default",
                        choices=["default", "rows-inductor", "resident-hidden",
                                 "slab-tlx-ops"], help="a Configs-only variant (the compiler is unchanged)")
    parser.add_argument("--pt2", action=argparse.BooleanOptionalAction, default=True, help="run the PT2 arms")
    parser.add_argument("--allow-sampled-rewrites", action="store_true",
                        help="let TorchTLX Next use rewrites whose accuracy holds only on the sampled inputs")
    args = parser.parse_args()
    if args.verbose:
        logging.basicConfig()
        logging.getLogger("triton.language.extra.tlx.inductor.torchtlx_next").setLevel(logging.DEBUG)
    for name in args.workload or sorted(WORKLOADS):
        run(name, args.per_unit, args.rounds, args.show_plan, args.breakdown, args.dump, args.allow_sampled_rewrites,
            args.configs, args.pt2)


if __name__ == "__main__":
    main()
