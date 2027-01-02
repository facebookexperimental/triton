"""Entry points: an ATen FX graph (or a callable traced to one) -> an ExecutionPlan of TLX kernels.

``compile_graph`` is the integration boundary: it takes an ATen-level ``fx.GraphModule``
(for PT2, a post-grad subgraph handed over by Inductor) and returns a plan of one or more
kernels plus a launcher. ``compose`` only adds standalone tracing for tests and benchmarks.
"""

from __future__ import annotations

import dataclasses
import inspect
import logging
import math
import os
import statistics
import time
from collections.abc import Callable, Sequence
from typing import Any, NamedTuple

import torch
import torch.fx
from torch.fx.experimental.proxy_tensor import make_fx
from triton.testing import do_bench_cudagraph

from . import gfx950, row_block
from .configs import Configs
from .default_configs import DEFAULT, default_configs
from .emit import load_plan, render, poisoned
from .lower import Lowered, RowConfig, Strategy, device_limits, lower
from .rewrite import Numerics, canonicalize
from .schedule import ExternalKernel
from .semantic import Program, evaluate, from_graph, resize, sizes_at, trace
from .storage import Space
from .strategy import assemble, candidates, check_configs, coordinate_search, prepare, shapes, units, variants
from .tiling import ChainMode, axis_roles, chain_edges

logger: logging.Logger = logging.getLogger(__name__)

# Accepted max |out - ref| / max |ref| per output dtype for candidates whose rewrite needs an accuracy check, and
# for every candidate against the reference interpreter (lowering itself may reorder accumulation).
_TOLERANCE = {torch.bfloat16: 2e-2, torch.float16: 5e-3, torch.float32: 1e-4}
_MAX_WIDEN = 4
_DRAWS = 8


@dataclasses.dataclass
class CompileStats:
    """Where compile_graph's time went, and how much of the measured work repeated earlier work."""

    # Seconds per phase. "legality" is search time outside measurement (enumerating and lowering options to
    # test them); "first_run" includes Triton compilation (cache hits on repeated kernels are cheap).
    phases: dict[str, float] = dataclasses.field(default_factory=dict)
    # Seconds per rewrite variant, search included.
    variants: dict[str, float] = dataclasses.field(default_factory=dict)
    measured: int = 0
    rejected: int = 0
    # Strategies measured more than once (coordinate-search sweeps revisit picks).
    repeated_strategies: int = 0
    kernels_built: int = 0
    distinct_kernels: int = 0
    kernel_sources: set[str] = dataclasses.field(default_factory=set)

    def add(self, phase: str, seconds: float) -> None:
        self.phases[phase] = self.phases.get(phase, 0.0) + seconds

    def text(self) -> str:
        total = sum(self.phases.values())
        lines = [f"compile time {total:.1f} s"]
        lines += [f"  {k:<12} {v:8.1f} s  {v / total:6.1%}" for k, v in self.phases.items()] if total else []
        lines += [f"  variant {k}: {v:.1f} s" for k, v in self.variants.items()]
        lines.append(f"  candidates measured {self.measured}, rejected {self.rejected}, "
                     f"repeated strategies {self.repeated_strategies}")
        lines.append(f"  kernels built {self.kernels_built}, distinct {self.distinct_kernels}")
        return "\n".join(lines)


@dataclasses.dataclass
class ExecutionPlan:
    program: Program
    strategy: Strategy
    lowered: Lowered
    source: str
    run: Callable[..., Any]
    numerics: Numerics = Numerics.EXACT
    variant: str = "as-traced"
    # (description, ms) for every measured candidate, fastest first.
    timings: list[tuple[str, float]] = dataclasses.field(default_factory=list)
    # (description, reason) for every candidate that failed to compile, run or match.
    rejections: list[tuple[str, str]] = dataclasses.field(default_factory=list)
    # The ATen graph as handed to compile_graph.
    graph: str = ""
    # What validated the plan's numerics: "aten-graph" (independent), "interpreter" (opt-in; shares the
    # Program's translation with the kernels), or "none: ..." (no runtime check on this path).
    oracle: str = "none: built from an explicit strategy"
    stats: CompileStats = dataclasses.field(default_factory=CompileStats)
    # The Configs whose policies and recipes produced this plan.
    configs: Configs = DEFAULT

    def __call__(self, *args: torch.Tensor) -> Any:
        return self.run(*args)

    def describe(self) -> str:
        """The execution decisions: kernels, roles, channels, residency, aliases, chain modes, reuse."""
        lines = [
            self.configs.summary(),
            f"variant: {self.variant} (numerics: {self.numerics.value}); validated by: {self.oracle}",
            f"pdl: {'on' if self.strategy.pdl else 'off'} at every kernel boundary "
            f"({'chosen by timing both' if self.oracle in ('aten-graph', 'interpreter') else 'as given'})"
        ]
        if not isinstance(self.strategy, Strategy):
            lines += self.strategy.describe()
        for e in chain_edges(self.program) if isinstance(self.strategy, Strategy) else ():
            mode = self.strategy.modes.get((e.producer, e.consumer))
            why = "" if mode is not None else f" (forced: row reductions {list(e.reductions)} on the edge)" \
                if e.reductions else " (default)"
            recipe = self.strategy.recipes.get((e.producer, e.consumer))
            pair = mode is ChainMode.SLAB and self.strategy.configs[e.producer].num_ctas == 2
            impl = {
                ChainMode.STREAM: self.strategy.stream_impl, ChainMode.SLAB:
                self.strategy.pair_slab_impl if pair else self.strategy.slab_impl
            }.get(mode)
            if impl == "derived" and not recipe:
                ctas = self.strategy.configs[e.producer].num_ctas if mode is ChainMode.SLAB else 1
                recipe = next((x.id for x in self.configs.recipes_for(mode) if x.ctas == ctas), "")
            if recipe:
                r = self.configs.recipe(recipe)
                why += f", recipe {recipe} ({r.residency.value} intermediate, {r.ctas} CTA)"
            if impl is not None:
                why += f", {impl} implementation"
            lines.append(f"edge {e.producer} -> {e.consumer}: {(mode or ChainMode.MATERIALIZE).value}{why}")
        for launch in self.lowered.launches:
            k = launch.kernel
            lines.append(f"kernel {k.name}: grid {launch.grid}, cluster {k.num_ctas}, pdl {k.pdl}")
            if launch.partition is not None:
                lines.append(f"  {launch.partition.text()}")
            if not k.tasks:
                lines.append(f"  plain kernel: {k.num_warps} warps, {k.constexprs}")
            for t in k.tasks:
                body = t.body.text()
                reuse = sorted({
                    f
                    for f in ("_run_static_mma_task", "_run_static_producer_task", "_process_tile_mma_inner",
                              "_process_tile_producer_inner", "_compute_pid")
                    if f in body
                })
                lines.append(f"  role {t.name}: {t.num_warps} warps x{t.replicate}" +
                             (f", reuses tlx.ops {', '.join(reuse)}" if reuse else ""))
            for c in k.channels:
                lines.append(f"  channel {c.name}: {c.producer} -> {c.consumer}, depth {c.depth}, "
                             f"buffers {[b.name for b in c.buffers]}, scope {c.scope}" +
                             (f", {c.pieces} pieces per slot" if c.pieces > 1 else ""))
            for link in getattr(k, "links", []):
                lines.append(f"  {link}")
            for b in k.buffers:
                where = f"alias of {b.alias}" if b.alias else f"{b.space.value} x{b.depth}"
                lines.append(f"  buffer {b.name}: {b.shape} {b.dtype}, {where}" +
                             (", accumulator" if b.space in (Space.TMEM, Space.REG) else ""))
            lines.append(f"  usage: {k.usage()}")
        for v in self.lowered.scratch:
            lines.append(f"hbm intermediate: {v}")
        return "\n".join(lines)


def program_text(prog: Program) -> str:
    """The logical dataflow view: axes, values and ops, one per line."""
    lines = [f"axes: {prog.axes}", f"inputs: {prog.inputs}", f"outputs: {prog.outputs}"]
    lines += [f"view {v}[{', '.join(prog.values[v].axes)}] of {src}" for v, src in prog.views.items()]
    for op in prog.ops:
        v = prog.values[op.out]
        lines.append(f"{op.out}[{', '.join(v.axes)}] {str(v.dtype).removeprefix('torch.')} = {op}")
    return "\n".join(lines)


def _extents(prog: Program, names: Sequence[str]) -> dict[str, dict[str, int]]:
    out = {}
    for c in prog.contracts():
        if c.out in names:
            try:
                r = axis_roles(prog, c)
            except NotImplementedError as e:
                out[c.out] = {"unsupported": str(e)}
                continue
            out[c.out] = {
                "batch": math.prod(prog.axes[a] for a in r.batch), "m": prog.axes[r.m], "n": prog.axes[r.n], "k":
                prog.axes[r.k]
            }
    return out


def legality(graph: Program | torch.fx.GraphModule, input_names: Sequence[str] | None = None,
             configs: Configs = DEFAULT) -> str:
    """Why each part of the strategy space can or cannot lower, without measuring anything.

    Per rewrite variant and chain-mode assignment: each unit (a kernel's contractions, or a row kernel) with
    the number of its options that lower and the reasons the others do not.
    """
    check_configs(configs)
    prog = graph if isinstance(graph, Program) else canonicalize(from_graph(graph, input_names))
    lines = [f"program: {len(prog.contracts())} contractions, axes {prog.axes}"]
    for e in chain_edges(prog):
        lines.append(f"edge {e.producer} -> {e.consumer}: bound {e.bound}, reductions {list(e.reductions)}")
    for label, p, numerics in variants(prog, allow_sampled=True, configs=configs):
        p = prepare(p, device_limits())
        lines.append(f"variant {label} ({numerics.value})")
        for mode_map, groups in shapes(p, device_limits(), configs):
            modes = {f"{a}->{b}": m.value for (a, b), m in mode_map.items()} or "all materialize"
            for u in units(p, mode_map, device_limits(), configs, groups):
                reasons: dict[str, int] = {}
                ok = 0
                for o in u.options:
                    if not o.configs:
                        ok += 1  # a row kernel option lowers with its contraction's kernel
                        continue
                    try:
                        lower(p, assemble(mode_map, [o], configs, groups), device_limits(), only=set(o.configs),
                              configs=configs)
                        ok += 1
                    except NotImplementedError as e:
                        key = str(e).splitlines()[0][:160]
                        reasons[key] = reasons.get(key, 0) + 1
                if not u.options:
                    reasons["no configuration in the space (tile sizes must divide the extents "
                            f"{_extents(p, u.names)})"] = 1
                lines.append(f"  {modes} unit {u.names}: {ok}/{len(u.options)} lower" +
                             "".join(f"\n    {n} x {why}" for why, n in reasons.items()))
    return "\n".join(lines)


def dump(plan: ExecutionPlan, directory: str) -> list[str]:
    """Write every artifact of a plan for review: ATen graph, Program, Strategy, decisions, generated TLX source
    (``kernels.py``), external units another compiler realizes (``external_units.txt``), search log."""
    os.makedirs(directory, exist_ok=True)
    search = [f"{ms:10.4f} ms  {label}" for label, ms in plan.timings]
    search += [f"rejected  {label}: {why}" for label, why in plan.rejections]
    parts = [plan.program] if isinstance(plan.strategy, Strategy) else [i.program for i in plan.strategy.islands]
    files = {
        "aten_graph.py": plan.graph,
        "program.txt": program_text(plan.program),
        "strategy.txt": repr(plan.strategy),
        "plan.txt": plan.describe(),
        "kernels.py": plan.source,
        "search.txt": "\n".join(search),
        "legality.txt": "\n\n".join(legality(p, configs=plan.configs) for p in parts),
        "configs.txt": f"{plan.configs.summary()}\n{plan.configs!r}",
        "compile_time.txt": plan.stats.text(),
    }
    external = [
        launch.kernel.describe() for launch in plan.lowered.launches if isinstance(launch.kernel, ExternalKernel)
    ]
    if external:
        files["external_units.txt"] = "\n\n".join(external)
    for name, text in files.items():
        with open(os.path.join(directory, name), "w") as f:
            f.write(text + "\n")
    return sorted(os.path.join(directory, n) for n in files)


def build(prog: Program, strategy: Strategy, numerics: Numerics = Numerics.EXACT, variant: str = "as-traced",
          configs: Configs = DEFAULT) -> ExecutionPlan:
    lowered = lower(prog, strategy, device_limits(), configs=configs)
    source = render(lowered)
    return ExecutionPlan(lowered.program, strategy, lowered, source, load_plan(lowered, source), numerics, variant,
                         configs=configs)


def _flat(x: Any) -> list[Any]:
    return list(x) if isinstance(x, (tuple, list)) else [x]


def output_tolerances(prog: Program) -> list[float]:
    """Per output: the tolerance of the least precise value it is computed from (a value inherits the
    rounding of its 16-bit intermediates), so an fp32 statistic of bf16 data is not held to fp32 accuracy
    and a bf16 output does not loosen another output's check."""
    out = []
    for o in prog.outputs:
        cone, todo = set(), [o]
        while todo:
            v = todo.pop()
            if v in cone:
                continue
            cone.add(v)
            op = prog.producer(v)
            if op is not None:
                todo.extend(op.inputs)
        out.append(max(_TOLERANCE.get(prog.values[v].dtype, 1e-4) for v in cone))
    return out


class Tolerance(NamedTuple):
    whole: torch.Tensor | float
    rows: torch.Tensor


def measured_tolerances(prog: Program, reference: Callable[..., Any], inputs: Sequence[torch.Tensor],
                        refs: Sequence[torch.Tensor]) -> list[Tolerance]:
    """``output_tolerances``, widened where the reference itself moves more: it is rerun with every BF16 value it reads
    or, as a graph, computes moved by one rounding. An output or a row may be twice as far off as the largest move in
    ``_DRAWS`` runs (sums that cancel amplify rounding), and any row twice as far as 95% of the rows move, up to
    ``_MAX_WIDEN`` times the base. Collective if the reference is: the same noise on every rank keeps replicas equal."""
    gen = torch.Generator(inputs[0].device).manual_seed(0) if len(inputs) else None

    def nudge(x: Any) -> Any:
        if not isinstance(x, torch.Tensor) or x.dtype != torch.bfloat16:
            return x
        sign = torch.randint(0, 2, x.shape, generator=gen, device=x.device, dtype=torch.int8)
        return (x.float() * (1 + (2 * sign - 1) * 2.0**-8)).to(x.dtype)

    class Noisy(torch.fx.Interpreter):

        def run_node(self, n: torch.fx.Node) -> Any:
            out = super().run_node(n)
            if n.op != "call_function" or not isinstance(out, torch.Tensor):
                return out
            if getattr(n.target, "namespace", "") == "_c10d_functional":
                # Only a wait makes the data complete, and it takes the very tensor the collective returned.
                return nudge(out) if n.target is torch.ops._c10d_functional.wait_tensor.default else out
            shared = any(
                isinstance(self.env.get(a), torch.Tensor) and torch._C._overlaps(out, self.env[a])
                for a in n.all_input_nodes)
            return out if shared else nudge(out)

    if isinstance(reference, torch.fx.GraphModule):
        reference = Noisy(reference, garbage_collect_values=False).run
    refs, bases = _flat(refs), output_tolerances(prog)
    worst: list[tuple[torch.Tensor, torch.Tensor]] = []
    for _ in range(_DRAWS):
        moved = _flat(reference(*map(nudge, inputs)))
        errors = [_errors((m.float() - r.float()).nan_to_num(0, 0, 0).abs(), r.float()) for m, r in zip(moved, refs)]
        worst = [tuple(map(torch.maximum, w, e)) for w, e in zip(worst, errors)] if worst else errors
    out = []
    for (whole, rows), base in zip(worst, bases):
        limits = 2 * whole, 2 * rows.clamp_min(rows.sort().values[(rows.numel() - 1) * 95 // 100])
        out.append(Tolerance(*(x.clamp(base, _MAX_WIDEN * base) for x in limits)))
    return out


def _errors(d: torch.Tensor, ref: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The largest of ``d`` relative to the largest magnitude of ``ref``: over the output, and per row with the row's
    scale floored at 5% of the output's. A row statistic ([m, 1]) has no meaningful row scale of its own."""
    mag = torch.where(ref.isfinite(), ref.abs(), 0.0)
    scale = mag.max()
    scale = torch.where(scale > 0, scale, 1.0)
    whole = d.max() / scale
    if ref.dim() < 2 or ref.shape[0] <= 1 or ref[0].numel() <= 1:
        return whole, whole[None]
    return whole, d.flatten(1).amax(1) / mag.flatten(1).amax(1).clamp_min(0.05 * scale)


def check_outputs(outs: Any, refs: Sequence[torch.Tensor],
                  tolerances: Sequence[float | Tolerance]) -> tuple[float, str]:
    """Worst error-to-tolerance ratio over the outputs (> 1 fails) and what produced it.

    Structure is checked first: output count, shapes and dtypes must match, and non-finite values must
    match the reference position by position (NaN where it has NaN, the same signed inf where it has inf);
    any difference is ``inf``. Values are checked per output
    against its own tolerance, twice: the largest error relative to the output's largest magnitude, and,
    for outputs with more than one element per row, the same per row (leading dim) with the row's scale
    floored at 5% of the output's, so an error confined to small-magnitude rows is not hidden by large rows.
    """
    outs, refs = _flat(outs), _flat(refs)
    if len(outs) != len(refs) or len(refs) != len(tolerances):
        return float("inf"), f"{len(outs)} outputs, reference has {len(refs)}"
    worst, why = 0.0, "ok"
    for i, (o, r, tol) in enumerate(zip(outs, refs, tolerances)):
        if not isinstance(o, torch.Tensor) or o.shape != r.shape or o.dtype != r.dtype:
            got = (tuple(o.shape), o.dtype) if isinstance(o, torch.Tensor) else type(o).__name__
            return float("inf"), f"output {i}: {got}, reference {(tuple(r.shape), r.dtype)}"
        of, rf = o.float(), r.float()
        # Non-finite policy: a NaN must be a NaN where the reference has one, an inf the same inf.
        nan, inf = rf.isnan(), rf.isinf()
        if not (torch.equal(nan, of.isnan()) and torch.equal(inf, of.isinf()) and torch.equal(of[inf], rf[inf])):
            return float("inf"), f"output {i}: non-finite values differ from the reference"
        fin = ~(nan | inf)
        if not fin.any():
            continue
        whole, rows = _errors(torch.where(fin, (of - rf).abs(), 0.0), rf)
        limit = tol if isinstance(tol, Tolerance) else Tolerance(tol, torch.tensor(tol, device=rf.device))
        by_row = rows / limit.rows
        ratio, kind, error, allowed = (whole / limit.whole).item(), "global", whole, limit.whole
        if by_row.max().item() > ratio:
            row = by_row.argmax()
            ratio, kind, error = by_row[row].item(), f"row {row.item()}", rows[row]
            allowed = limit.rows.expand_as(rows)[row]
        if ratio > worst:
            worst, why = ratio, f"output {i}: {kind} error {float(error):.3g} vs tolerance {float(allowed):.3g}"
    return worst, why


def max_relative_error(outs: Any, refs: Sequence[torch.Tensor]) -> float:
    """Largest ``max|out - ref| / max|ref|`` over the outputs; ``inf`` on a structural or non-finite mismatch."""
    ratio, _ = check_outputs(outs, refs, [1.0] * len(_flat(refs)))
    return ratio


def _oracle(gm: torch.fx.GraphModule, prog: Program, example_inputs: Sequence[torch.Tensor], allow_interpreter: bool,
            agree: Callable[[float], float] = lambda x: x) -> tuple[list[torch.Tensor], list[Tolerance], str]:
    """(references, their tolerances, oracle kind). The original ATen graph run eagerly is the independent oracle, and
    the Program's interpreter must agree with it. Interpreter-only validation shares the Program's translation
    with the kernels, so it can miss translation errors; it is used only when ``allow_interpreter``."""
    try:
        refs = _flat(gm(*example_inputs))
    except Exception as e:  # noqa: BLE001  any failure to rerun the graph is reported below
        if not allow_interpreter:
            raise NotImplementedError(f"the ATen graph does not rerun as an oracle ({type(e).__name__}: {e}); "
                                      "pass allow_interpreter_oracle=True to validate against the interpreter") from e
        logger.warning("ATen graph did not rerun as an oracle (%s); validating against the Program interpreter", e)
        refs = evaluate(prog, example_inputs)
        return refs, measured_tolerances(prog, lambda *xs: evaluate(prog, xs), example_inputs, refs), "interpreter"
    tols = measured_tolerances(prog, gm, example_inputs, refs)
    ratio, why = check_outputs(evaluate(prog, example_inputs), refs, tols)
    if agree(ratio) > 1:
        raise NotImplementedError(f"the Program does not reproduce the ATen graph: {why}")
    return refs, tols, "aten-graph"


def run_poisoned(plan: ExecutionPlan, inputs: Sequence[torch.Tensor]) -> Any:
    with poisoned():
        return plan.run(*inputs)


def resized(plan: ExecutionPlan, extents: Sequence[Sequence[int]]) -> ExecutionPlan:
    """``plan``'s rewrites and strategy for inputs of other ``extents``: lowered again, not searched again. Raises
    ``NotImplementedError`` where the strategy does not fit the new sizes, with smaller row tiles if need be."""
    error = NotImplementedError("no row tile divides the rows")
    for shrink in (1, 2, 4, 8, 16):
        try:
            return _resized(plan, extents, shrink)
        except NotImplementedError as e:
            error = e
    raise error


def _resized(plan: ExecutionPlan, extents: Sequence[Sequence[int]], shrink: int) -> ExecutionPlan:
    from . import comm

    sizes = sizes_at(plan.program, extents)
    prog, strategy = resize(plan.program, sizes), plan.strategy

    def fit(s: Strategy) -> Strategy:
        rows = {
            u: dataclasses.replace(r, block_m=max(r.block_m // shrink, min(r.block_m, 1)))
            for u, r in s.rows.items()
        }
        return dataclasses.replace(s, rows=rows)

    if not isinstance(strategy, comm.CommStrategy):
        strategy = fit(strategy)
        lowered = lower(prog, strategy, device_limits(), configs=plan.configs)
    else:
        changed = {plan.program.axes[a] for a, n in sizes.items() if plan.program.axes[a] != n}
        for i in strategy.islands:
            if any(a not in plan.program.axes and n in changed for a, n in i.program.axes.items()):
                raise NotImplementedError("a rewrite's own axis may depend on the changed sizes")
        islands = tuple(
            dataclasses.replace(i, program=resize(i.program, sizes), strategy=fit(i.strategy))
            for i in strategy.islands)
        strategy = dataclasses.replace(strategy, islands=islands)
        lowered = comm.lower_comm(prog, strategy, None, plan.configs)
    source = render(lowered)
    return dataclasses.replace(plan, program=lowered.program, strategy=strategy, lowered=lowered, source=source,
                               run=load_plan(lowered, source, keep=False), timings=[], rejections=[])


def _label(s: Strategy) -> str:
    """A measured strategy: modes, GEMM configs and, for streamed edges, depths and recipe."""
    streamed = [e for e, m in s.modes.items() if m is ChainMode.STREAM]
    extra = (f" acc1/hidden depth {s.acc1_depth}/{s.hidden_depth}" +
             "".join(f" recipe {s.recipes[e]}" for e in streamed if e in s.recipes)) if streamed else ""
    rows = "".join(f" rows after {k or 'inputs'}: {v}" for k, v in s.rows.items() if v != RowConfig())
    return f"{s.note} {s.configs}{extra}{rows}"


def bench(fn: Callable[[], object], configs: Configs) -> float:
    return (gfx950.bench_ms if gfx950.is_target() else do_bench_cudagraph)(fn, rep=configs.search.bench_rep_ms)


def search(options: Sequence[tuple[str, Program, Numerics]], example_inputs: Sequence[torch.Tensor],
           refs: Sequence[torch.Tensor], tols: Sequence[float | Tolerance], configs: Configs, stats: CompileStats,
           timings: list[tuple[str, float]], rejections: list[tuple[str, str]], per_unit: int | None = None,
           agree: Callable[[float], float] = lambda x: x) -> tuple[float, ExecutionPlan] | None:
    """(ms, plan) of the fastest strategy of any variant that compiled, ran and matched ``refs``; None without one.
    ``agree`` maps a local number to the one all ranks use (the largest)."""
    best: tuple[float, ExecutionPlan] | None = None
    seen_strategies: set[str] = set()
    for label, p, n in options:
        in_measure = [0.0]

        def measure(s: Strategy, p: Program = p, n: Numerics = n, label: str = label) -> float:
            start = time.perf_counter()
            key = f"{configs.identity()}|{label}|{s!r}"
            stats.repeated_strategies += key in seen_strategies
            seen_strategies.add(key)
            phase = "lower"
            try:
                t = time.perf_counter()
                lowered = lower(p, s, device_limits(), configs=configs)
                source = render(lowered)
                stats.add("lower", time.perf_counter() - t)
                stats.kernels_built += len(lowered.launches)
                stats.kernel_sources.update(launch.kernel.render() for launch in lowered.launches)
                phase, t = "load", time.perf_counter()
                plan = ExecutionPlan(lowered.program, s, lowered, source, load_plan(lowered, source), n, label,
                                     configs=configs)
                stats.add("load", time.perf_counter() - t)
                phase, t = "first_run", time.perf_counter()
                out = run_poisoned(plan, example_inputs)
                torch.cuda.synchronize()
                stats.add("first_run", time.perf_counter() - t)
                phase, t = "check", time.perf_counter()
                ratio, why = check_outputs(out, refs, tols)
                stats.add("check", time.perf_counter() - t)
                why = why if ratio > 1 else ""
            except Exception as e:  # noqa: BLE001  a candidate that fails to compile or run is rejected
                stats.add(phase, time.perf_counter() - t)
                why = f"{type(e).__name__}: {(str(e).splitlines() or [''])[0][:200]}"
            try:
                if agree(float(bool(why))):
                    rejections.append((f"[{label}] {_label(s)}", why or "rejected on another rank"))
                    logger.debug("rejected %s: %s", s.configs, why)
                    return float("inf")
                t, ms = time.perf_counter(), float("inf")
                try:
                    ms = bench(lambda: plan.run(*example_inputs), configs)
                except Exception as e:  # noqa: BLE001  e.g. no memory to time it
                    why = f"{type(e).__name__}: {(str(e).splitlines() or [''])[0][:200]}"
                stats.add("bench", time.perf_counter() - t)
                ms = agree(ms)
                if ms == float("inf"):
                    rejections.append((f"[{label}] {_label(s)}", why or "not timed on another rank"))
                    return ms
            finally:
                in_measure[0] += time.perf_counter() - start
            timings.append((f"[{label}] {_label(s)}", ms))
            logger.debug("measured [%s] %s: %.4f ms", label, _label(s), ms)
            return ms

        t_variant = time.perf_counter()
        try:
            s, ms = coordinate_search(p, measure, per_unit, device_limits(), configs=configs)
        except NotImplementedError:
            continue
        finally:
            spent = time.perf_counter() - t_variant
            stats.variants[label] = spent
            stats.add("legality", spent - in_measure[0])
        if ms < float("inf") and (best is None or ms < best[0]):
            t = time.perf_counter()
            best = (ms, build(p, s, n, label, configs))
            stats.add("final_build", time.perf_counter() - t)
    return best


def compile_graph(gm: torch.fx.GraphModule, example_inputs: Sequence[torch.Tensor], *,
                  input_names: Sequence[str] | None = None, strategy: Strategy | None = None, autotune: bool = True,
                  per_unit: int | None = None, allow_interpreter_oracle: bool = False,
                  allow_sampled_rewrites: bool = False, configs: Configs | None = None) -> ExecutionPlan:
    """Compile an ATen-level FX graph with fake-tensor metadata into an ExecutionPlan.

    The oracle is ``gm`` itself run on ``example_inputs`` (the Program interpreter must agree with it).
    Every measured candidate is checked against it with ``check_outputs``; rewrite variants whose numerics
    need an accuracy check compete only if they pass. A candidate that fails to compile, run or match is
    rejected, never chosen. Passing on example inputs is evidence, not a proof of correctness.

    Paths without a runtime check: an explicit ``strategy`` and ``autotune=False`` build a plan that is never
    run here (``ExecutionPlan.oracle`` says so). If ``gm`` cannot rerun, compilation fails unless
    ``allow_interpreter_oracle`` accepts the weaker interpreter-only check.

    Rewrites whose accuracy is established only on sampled inputs (``Guarantee.SAMPLED``) are not offered
    unless ``allow_sampled_rewrites``; the plan's variant label then says ``[sampled]``.

    ``configs`` (default ``default_configs.default_configs()``) supplies every policy and recipe the search, the cost
    estimate and the lowering consult; ``per_unit`` overrides its measured-options budget.
    """
    configs = configs or default_configs()
    check_configs(configs)
    stats = CompileStats()
    t0 = time.perf_counter()
    prog = canonicalize(from_graph(gm, input_names))
    stats.add("frontend", time.perf_counter() - t0)
    if strategy is not None:
        # No runtime numerical check on this path: the caller owns the strategy's validity.
        plan = build(prepare(prog, device_limits()), strategy, configs=configs)
        plan.graph = gm.code
        return plan
    if prog.exchanges() or gfx950.is_target() and autotune and (len(prog.contracts()) > 1 or row_block.legal(prog)):
        from . import comm

        group = comm.process_group(prog)
        refs, tols, oracle = _oracle(gm, prog, example_inputs, allow_interpreter_oracle,
                                     lambda x: comm._agree(x, group))
        plan = comm.compile_program(prog, gm, refs, tols, example_inputs, configs, stats=stats, per_unit=per_unit)
        plan.graph, plan.oracle = gm.code, oracle
        return plan
    options = [(label, prepare(p, device_limits()), n)
               for label, p, n in variants(prog, allow_sampled_rewrites, configs)]
    if not autotune:
        for label, p, n in options:
            if n.needs_accuracy_check:
                continue
            found = candidates(p, device_limits(), configs=configs)
            if found:
                plan = build(p, found[0].strategy, n, label, configs)
                plan.graph, plan.oracle = gm.code, "none: autotune off (best estimate, not run)"
                return plan
        raise NotImplementedError("no legal strategy for this program without an accuracy-checked rewrite")
    t0 = time.perf_counter()
    refs, tols, oracle = _oracle(gm, prog, example_inputs, allow_interpreter_oracle)
    stats.add("oracle", time.perf_counter() - t0)
    timings: list[tuple[str, float]] = []
    rejections: list[tuple[str, str]] = []
    best = search(options, example_inputs, refs, tols, configs, stats, timings, rejections, per_unit)
    if best is None:
        raise NotImplementedError("no candidate compiled, ran and matched the reference")
    plan = best[1]
    # PDL is a per-plan decision: overlap helps between dependent kernels and costs on a lone one.
    t = time.perf_counter()

    sp = configs.search

    def median_ms(q: ExecutionPlan) -> float:
        return statistics.median(
            do_bench_cudagraph(lambda: q.run(*example_inputs), rep=sp.bench_rep_ms) for _ in range(sp.pdl_rounds))

    if configs.scheduling.compare_pdl and not gfx950.is_target():
        plan = choose_pdl(
            plan, lambda: build(plan.program, dataclasses.replace(plan.strategy, pdl=not plan.strategy.pdl), plan.
                                numerics, plan.variant, configs),
            lambda q: check_outputs(run_poisoned(q, example_inputs), refs, tols), median_ms, timings, rejections)
    stats.add("pdl_choice", time.perf_counter() - t)
    plan.timings = sorted(timings, key=lambda t: t[1])
    plan.rejections = rejections
    plan.graph = gm.code
    plan.oracle = oracle
    stats.measured = len(timings)
    stats.rejected = len(rejections)
    stats.distinct_kernels = len(stats.kernel_sources)
    plan.stats = stats
    return plan


def _pdl_label(plan: ExecutionPlan, pdl: bool) -> str:
    return f"[{plan.variant}] pdl {'on' if pdl else 'off'} {plan.strategy.configs}"


def choose_pdl(plan: ExecutionPlan, build_flipped: Callable[[], ExecutionPlan],
               check: Callable[[ExecutionPlan], tuple[float, str]], bench: Callable[[ExecutionPlan], float],
               timings: list[tuple[str, float]], rejections: list[tuple[str, str]]) -> ExecutionPlan:
    """Time a validated plan against itself with PDL flipped; keep the faster one.

    The flipped plan is optional: if it fails to build, run, match or time, it is recorded as a rejection and
    the validated plan is kept. Both compared timings are recorded.
    """
    flipped = _pdl_label(plan, not plan.strategy.pdl)
    try:
        other = build_flipped()
        ratio, why = check(other)
        if ratio > 1:
            rejections.append((flipped, why))
            return plan
        ms_other = bench(other)
    except Exception as e:  # noqa: BLE001  the flipped candidate is optional; keep the validated plan
        rejections.append((flipped, f"{type(e).__name__}: {str(e).splitlines()[0][:200] if str(e) else ''}"))
        return plan
    ms_plan = bench(plan)
    timings.append((_pdl_label(plan, plan.strategy.pdl), ms_plan))
    timings.append((flipped, ms_other))
    return other if ms_other < ms_plan else plan


def compose(fn: Callable[..., Any], example_inputs: Sequence[torch.Tensor], **kwargs: Any) -> ExecutionPlan:
    """Standalone convenience for tests and benchmarks: trace ``fn`` to ATen, then ``compile_graph``."""
    metas = [torch.empty_strided(t.shape, t.stride(), dtype=t.dtype, device="meta") for t in example_inputs]
    gm = make_fx(fn)(*metas)
    names = list(inspect.signature(fn).parameters)[:len(example_inputs)]
    return compile_graph(gm, example_inputs, input_names=names, **kwargs)


# Backward-compatible name for the plan returned by earlier prototypes.
Composed = ExecutionPlan
__all__ = [
    "ExecutionPlan", "build", "check_outputs", "choose_pdl", "compile_graph", "compose", "dump", "legality",
    "max_relative_error", "output_tolerances", "program_text", "trace"
]
