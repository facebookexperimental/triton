"""Give TorchTLX Next every region of a post-grad graph that it can model, and keep a plan only where it wins.

``next_regions`` runs regions somebody tuned offline; this pass finds them. It cuts the graph into convex regions of ops
the front end models (``semantic``), collectives included, and swaps each region with a contraction or a collective for
one ``tlx::next_graph`` call. The call carries the region's ATen source, so the generated code needs no state of the
process that compiled it.

The pass searches a plan (``api.compile_graph``) on random inputs of the traced sizes and races it against Inductor's
own code for the same region, as Inductor's autotuning does for one kernel. A region that loses stays in the graph
uncut, because a cut also costs Inductor's fusions across it. A region with collectives needs every rank in the race at
once, which a compiler cache on one rank would break: it is raced at its first call, and keeps the faster code. With symbolic shapes the search runs once, on the first call's sizes; the plan is
lowered again, not searched again, for each new size (``api.resized``). A region that Next cannot run keeps Inductor's code. With collectives, all ranks
take the same decision; they must run the same graphs in the same order, as the collectives themselves require.
"""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import gc
import hashlib
import json
import logging
import operator
import statistics
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import torch
from torch._inductor import config
from torch._inductor.ir import (ExternKernel, ExternKernelAlloc, FixedLayout, FlexibleLayout, MultiOutput,
                                MultiOutputLayout, TensorBox)
from torch._inductor.lowering import register_lowering
from torch._inductor.utils import convert_shape_to_inductor
from torch.utils._pytree import tree_leaves

from .. import tlx_config
from .layernorm_bwd import _call, _hint, _static, _val

aten = torch.ops.aten
logger: logging.Logger = logging.getLogger(__name__)

_COLLECTIVES = ("all_reduce", "reduce_scatter_tensor", "all_gather_into_tensor", "wait_tensor")
_VIEWS = (aten.view.default, aten._unsafe_view.default, aten.reshape.default, aten.expand.default)
_CONTRACTIONS = (aten.mm.default, aten.addmm.default)
_LAYOUT = (*_VIEWS, aten.t.default, aten.transpose.int, aten.permute.default, aten.squeeze.dim, aten.unsqueeze.default)

# ---------------------------------------------------------------------------
# Regions.


def _is_collective(node: torch.fx.Node) -> bool:
    return getattr(node.target, "namespace", "") == "_c10d_functional"


def _supported(node: torch.fx.Node) -> bool:
    """Ops ``semantic.from_graph`` models; what it still rejects is found when the region is built. Shapes may be
    symbolic, but not an op's own arguments, whose values would be fixed at the first call."""
    from ..torchtlx_next import semantic

    if node.op != "call_function" or any(isinstance(a, torch.SymInt) for a in tree_leaves((node.args, node.kwargs))):
        return False
    if any(isinstance(_val(a), (torch.SymInt, torch.SymFloat)) for a in node.all_input_nodes):
        return False
    if node.target is operator.getitem:
        return node.args[0].target is aten.var_mean.correction and _supported(node.args[0])
    v = _val(node)
    if node.target is aten.var_mean.correction:
        x = _val(node.args[0])
        return x.dim() == 2 and x.dtype == torch.float32
    if not isinstance(v, torch.Tensor):
        return False
    if v.device.type != "cuda" or v.dim() > 2:
        return False
    if _is_collective(node):
        known = str(node.target).split(".")[1] in _COLLECTIVES
        return known and v.dtype == torch.bfloat16 and all(_static(s) for s in v.shape)
    if node.target in _VIEWS:
        x = _val(node.args[0])
        # Compared as expressions: a comparison of symbolic sizes would add a guard.
        return isinstance(x, torch.Tensor) and [str(s) for s in x.shape if str(s) != "1"
                                                ] == [str(s) for s in v.shape if str(s) != "1"]
    known = (*semantic._POINTWISE, *semantic._IDENTITY, *_CONTRACTIONS, *_LAYOUT, aten._to_copy.default,
             torch.ops.prims.convert_element_type.default, aten.mean.dim, aten.sum.dim_IntList, aten.pow.Tensor_Scalar)
    return node.target in known


def _partitions(graph: torch.fx.Graph) -> list[list[torch.fx.Node]]:
    """Convex sets of supported nodes that hold a contraction or a collective and something to fuse with it."""
    from torch.fx.passes.infra.partitioner import CapabilityBasedPartitioner
    from torch.fx.passes.operator_support import OperatorSupportBase

    class Support(OperatorSupportBase):

        def is_node_supported(self, submodules: Any, node: torch.fx.Node) -> bool:
            return _supported(node)

    order = {n: i for i, n in enumerate(graph.nodes)}
    found = CapabilityBasedPartitioner(graph.owning_module, Support(), allows_single_node_partition=True,
                                       skip_horizontal_fusion=True).propose_partitions()
    out = []
    for nodes in _join_gathers([set(p.nodes) for p in found]):
        nodes = _trim(sorted(nodes, key=order.__getitem__))
        heavy = [n for n in nodes if n.target in _CONTRACTIONS or _is_collective(n)]
        others = [n for n in nodes if n not in heavy and n.target not in _LAYOUT]
        if any(n.target in _CONTRACTIONS for n in heavy) and (others or any(_is_collective(n) for n in heavy)):
            out.append(nodes)
    return sorted(out, key=lambda nodes: order[nodes[0]])


def _weight(n: torch.fx.Node) -> set[torch.fx.Node] | None:
    """The layout ops between an input of the graph and ``n``; None if ``n`` is computed."""
    chain = set()
    while n.op == "call_function":
        if n.target not in _LAYOUT:
            return None
        chain.add(n)
        n = n.args[0]
    return chain


def _join_gathers(parts: list[set[torch.fx.Node]]) -> list[set[torch.fx.Node]]:
    """Every product of a gather's rows and a weight in the gather's part, also one whose result is only used much later,
    as an attention gate is: otherwise the gathered rows leave the part, and the gather cannot overlap its readers."""
    for part in parts:
        for wait in [n for n in part if "all_gather_into_tensor" in str(getattr(n.args[0], "target", ""))]:
            for user in [u for u in wait.users if u not in part and u.target in _CONTRACTIONS]:
                weights = [_weight(a) for a in user.all_input_nodes if a is not wait]
                if None in weights:
                    continue
                moved = {user}.union(*weights)
                for other in parts:
                    if other is not part:
                        other -= moved
                part |= moved
    return [p for p in parts if p]


def _trim(nodes: list[torch.fx.Node]) -> list[torch.fx.Node]:
    """Without the layout ops at the region's edges that something outside reads: they stay in the caller's graph."""
    inside = set(nodes)
    for n in nodes:
        if n.target in _LAYOUT and not any(a in inside for a in n.all_input_nodes) and any(u not in inside
                                                                                           for u in n.users):
            inside.discard(n)
    for n in reversed(nodes):
        if n in inside and n.target in _LAYOUT and not any(u in inside for u in n.users):
            inside.discard(n)
    return [n for n in nodes if n in inside]


@dataclasses.dataclass(frozen=True)
class _Cut:
    source: str
    inputs: list[torch.fx.Node]
    outputs: list[torch.fx.Node]


def _columns(n: torch.fx.Node) -> tuple[torch.fx.Node, int, int] | None:
    """(x, first, end) if ``n`` is that range of the columns of a matrix ``x``. The region then reads it in place;
    Inductor would copy a slice into a buffer of its own first."""
    if n.target is not aten.slice.Tensor or len(n.args) not in (4, 5) or n.args[1] not in (1, -1) or n.kwargs:
        return None
    x, v = _val(n.args[0]), _val(n)
    if v.dim() != 2 or n.args[4:] not in ((), (1, )) or not all(_static(s) for s in (*x.shape, *v.shape)):
        return None
    first = n.args[2] or 0
    return (n.args[0], first, first + int(v.shape[1])) if isinstance(first, int) and first >= 0 else None


@functools.cache
def _views(source: str) -> list | None:
    return json.loads(source).get("views")


def _leaves(source: str, inputs: list[torch.Tensor]) -> list[torch.Tensor]:
    """The region's operands: the call's inputs, or ranges of their columns."""
    views = _views(source)
    return [inputs[i] if end is None else inputs[i][:, first:end] for i, first, end, _ in views] if views else inputs


def _extract(nodes: list[torch.fx.Node]) -> _Cut:
    """The region as the source of an ATen function plus its input shapes (as traced) and dtypes."""
    inside = set(nodes)
    inputs = list(dict.fromkeys(a for n in nodes for a in n.all_input_nodes if a not in inside))
    outputs = [n for n in nodes if any(u not in inside for u in n.users)]
    graph = torch.fx.Graph()
    env = {}
    for i, a in enumerate(inputs):
        env[a] = graph.placeholder(f"x{i}")
    for i, n in enumerate(nodes):
        env[n] = graph.create_node("call_function", n.target, torch.fx.map_arg(n.args, env.__getitem__),
                                   torch.fx.map_arg(n.kwargs, env.__getitem__), name=f"t{i}")
    graph.output(tuple(env[n] for n in outputs))
    code = torch.fx.GraphModule({}, graph).code
    values = [_val(a) for a in inputs if isinstance(_val(a), torch.Tensor)]
    metas = [[[int(_hint(s)) for s in v.shape], str(v.dtype).removeprefix("torch.")] for v in values]
    # A symbol that the graph has bound to a number is no longer symbolic.
    dynamic = [[i for i, s in enumerate(v.shape) if not str(s).isdigit()] for v in values]
    dynamic = dynamic if any(dynamic) else []
    spec = {"code": code.strip(), "inputs": metas, "dynamic": dynamic}
    ranges = [None if dynamic else _columns(a) for a in inputs]
    if any(ranges):
        whole = list(dict.fromkeys(c[0] if c else a for a, c in zip(inputs, ranges)))
        spec["views"] = [
            [whole.index(c[0]), c[1], c[2], int(_val(c[0]).shape[1])] if c else [whole.index(a), 0, None, 0]
            for a, c in zip(inputs, ranges)
        ]
        inputs = whole
    return _Cut(json.dumps(spec), inputs, outputs)


def _at_shapes(source: str, inputs: list[torch.Tensor]) -> str:
    spec = json.loads(source)
    spec["inputs"] = [[list(x.shape), dtype] for x, (_, dtype) in zip(inputs, spec["inputs"])]
    return json.dumps(spec)


@functools.cache
def _function(source: str) -> tuple[Callable, torch.fx.GraphModule]:
    """The region as a Python function and as an ATen graph."""
    from torch.fx.experimental.proxy_tensor import make_fx

    spec = json.loads(source)
    scope: dict[str, Any] = {"torch": torch, "device": torch.device, "inf": float("inf"), "nan": float("nan")}
    # ``region`` is executed too: Dynamo keeps its caches by code object, and each region needs its own.
    exec(spec["code"] + "\n\ndef region(*xs):\n    return tuple(forward(None, *xs))\n", scope)
    fn = scope["region"]
    metas = [torch.empty(shape, dtype=getattr(torch, dtype), device="meta") for shape, dtype in spec["inputs"]]
    return fn, make_fx(fn)(*metas)


def _modeled(source: str) -> bool:
    from ..torchtlx_next import api

    try:
        api.canonicalize(api.from_graph(_function(source)[1]))
    except (NotImplementedError, ValueError) as error:
        logger.info("TorchTLX Next: region stays with Inductor: %s", error)
        return False
    return True


# ---------------------------------------------------------------------------
# Tensor parallel -> sequence parallel.

# Rows per rank from which the rows are sharded. A whole decoder with 6656 columns on 2, 4 and 8 GPUs, 16 to 256 rows:
# this picks the faster form or one within 4% of it. On 8 GPUs 48 rows lose 10%, 64 tie and 96 win 5%.
_MIN_SHARD_ROWS = 64


@torch._dynamo.disable
def own_rows(x: torch.Tensor, parts: int, group: str, site: str, same: list[torch.Tensor]) -> torch.Tensor:
    """This rank's share of the rows of a value that all ranks hold. The first call of each ``site`` (a place in one
    graph) compares ``same``, the tensors the rewrite needs to be equal on all ranks; with
    ``tlx_config.next_check_ranks`` every call does."""
    from torch.distributed.distributed_c10d import _resolve_process_group

    pg = _resolve_process_group(group)
    rank, rows = pg.rank(), x.shape[0] // parts
    if same and (tlx_config.next_check_ranks or _REPLICATED.get(site) is not pg):
        _check_replicated(same, pg)
        _REPLICATED[site] = pg
    return x[rank * rows:(rank + 1) * rows].clone()


@torch.library.custom_op("tlx::own_rows", mutates_args=())
def _own_rows(x: torch.Tensor, parts: int, group: str, site: str, same: list[torch.Tensor]) -> torch.Tensor:
    return own_rows(x, parts, group, site, same)


# By site, the process group whose ranks were compared.
_REPLICATED: dict[str, Any] = {}


@_own_rows.register_fake
def _(x, parts, group, site, same):
    return x.new_empty((x.shape[0] // parts, *x.shape[1:]))


def _fingerprint(x: torch.Tensor, chunk: int = 1 << 25) -> torch.Tensor:
    """An int64 hash of all of ``x``'s bytes. Each 32-bit word is multiplied by an odd number of its position, so a change
    of one word always changes the hash."""
    data = x.detach().contiguous().view(-1).view(torch.uint8)
    data = torch.nn.functional.pad(data, (0, -data.numel() % 4)).view(torch.int32)
    total = torch.zeros((), dtype=torch.int64, device=x.device)
    for first in range(0, data.numel(), chunk):
        word = data[first:first + chunk].long()
        at = torch.arange(first, first + word.numel(), device=x.device)
        at = (at + 1) * -7046029254386353131
        total += (word * ((at ^ (at >> 32)) | 1)).sum()
    return total


def _check_replicated(xs: list[torch.Tensor], group: Any) -> None:
    import torch.distributed as dist

    low = torch.stack([_fingerprint(x) for x in xs])
    high = low.clone()
    dist.all_reduce(low, op=dist.ReduceOp.MIN, group=group)
    dist.all_reduce(high, op=dist.ReduceOp.MAX, group=group)
    differ = (low != high).nonzero().flatten().tolist()
    if differ:
        raise RuntimeError(
            "TORCHINDUCTOR_TLX_NEXT_SHARD_ROWS: the ranks hold different values of tensors that the graph "
            "combines with an all-reduced one, so its rows have no single owner: "
            f"{[tuple(xs[i].shape) for i in differ[:4]]}")


def _unproven(graph: torch.fx.Graph, group: str) -> dict[torch.fx.Node, set[torch.fx.Node] | None]:
    """By node, the inputs of the graph that must be equal on all ranks for its value to be; None if that is not enough.
    The result of an all-reduce or all-gather over the group is equal, and so is what equal values give without random
    numbers."""
    out: dict[torch.fx.Node, set[torch.fx.Node] | None] = {}
    for n in graph.nodes:
        if n.op in ("placeholder", "get_attr"):
            out[n] = {n} if isinstance(_val(n), torch.Tensor) else set()
        elif n.op != "call_function" or torch.Tag.nondeterministic_seeded in getattr(n.target, "tags", ()):
            out[n] = None
        elif _is_collective(n) and "wait_tensor" not in str(n.target):
            name = str(n.target).split(".")[1]
            out[n] = set() if name in ("all_reduce", "all_gather_into_tensor") and n.args[-1] == group else None
        else:
            found = [out[a] for a in n.all_input_nodes]
            out[n] = None if None in found else set().union(*found)
    return out


def shard_rows(graph: torch.fx.Graph) -> int:
    """All-reduces -> reduce-scatters, the row-local ops after them on this rank's rows, and an all-gather of what is
    needed in full; the number of all-reduces rewritten (0: left alone).

    Every rank computes the same rows from the same sums, so one owner per row is enough. This turns a tensor-parallel
    residual stream into a sequence-parallel one: the same bytes move (an all-reduce is a reduce-scatter and an
    all-gather), the row ops run on ``1 / ranks`` of the rows, and each half can overlap the GEMM next to it. It
    applies only if no more gathers appear than all-reduces go, plus the outputs of the graph.

    The contract: whatever the row ops combine with the sums is equal on all ranks, in every call. That is proved from
    the graph where possible (``_unproven``); check input fingerprints once per graph text and process group."""
    c10d = torch.ops._c10d_functional
    sums = [n for n in graph.nodes if n.target is c10d.all_reduce.default and _supported(n) and n.args[1] == "sum"]
    if not sums or len({n.args[2] for n in sums}) != 1 or any(_val(n).dim() != 2 for n in sums):
        return 0
    from torch.distributed.distributed_c10d import _resolve_process_group

    group = sums[0].args[2]
    parts = _resolve_process_group(group).size()
    if any(_val(n).shape[0] % parts or _val(n).shape[0] // parts < _MIN_SHARD_ROWS for n in sums):
        return 0
    # Plan first: which nodes run on the owner's rows, and which of them something else needs in full.
    local: dict[torch.fx.Node, int] = {}
    for n in graph.nodes:
        if n in sums:
            local[n] = int(_val(n).shape[0])
        elif any(a in local for a in n.all_input_nodes) and _row_local(n, local):
            local[n] = next(local[a] for a in n.all_input_nodes if a in local)
    if any(u.target is not c10d.wait_tensor.default for n in sums for u in n.users):
        return 0
    full = [n for n in local if n not in sums and any(u not in local for u in n.users)]
    outputs = set(graph.output_node().all_input_nodes)
    if sum(n not in outputs or any(u not in local and u.op != "output" for u in n.users) for n in full) > len(sums):
        return 0
    needs = _unproven(graph, group)
    operands = [(a, local[n]) for n in local if n not in sums for a in n.all_input_nodes if a not in local]
    unproven = [needs[a] for a, _ in operands]
    sliced = any(_val(a).dim() == 2 and _val(a).shape[0] == rows for a, rows in operands)
    # ``own_rows`` carries the comparison: without one there is no place for it.
    if None in unproven or any(unproven) and not sliced:
        logger.info("TorchTLX Next: rows stay on all ranks: an operand of a row op may differ between ranks")
        return 0
    order = {n: i for i, n in enumerate(graph.nodes)}
    same = sorted(set().union(*unproven), key=order.__getitem__)
    identity = hashlib.sha256(str(graph).encode()).hexdigest()[:16]
    shard: dict[torch.fx.Node, torch.fx.Node] = {}
    slices: dict[torch.fx.Node, torch.fx.Node] = {}
    for n in [n for n in graph.nodes if n in local]:
        with graph.inserting_before(n):
            if n in sums:
                shard[n] = _call(graph, c10d.reduce_scatter_tensor.default, (n.args[0], "sum", parts, group))
                continue

            def mine(a: torch.fx.Node, rows: int = local[n]) -> torch.fx.Node:
                if a in shard:
                    return shard[a]
                v = _val(a)
                if v.dim() < 2 or v.shape[0] != rows:
                    return a
                if a not in slices:
                    compare = [] if slices else same
                    slices[a] = _call(graph, torch.ops.tlx.own_rows.default, (a, parts, group, identity, compare))
                return slices[a]

            shard[n] = _call(graph, n.target, torch.fx.map_arg(n.args, mine))
    for n in full:
        with graph.inserting_after(shard[n]):
            sent = _call(graph, c10d.all_gather_into_tensor.default, (shard[n], parts, group))
        with graph.inserting_after(sent):
            back = _call(graph, c10d.wait_tensor.default, (sent, ))
        n.replace_all_uses_with(back, delete_user_cb=lambda u: u not in local)
    for n in reversed(list(local)):
        graph.erase_node(n)
    return len(sums)


def _row_local(n: torch.fx.Node, local: dict[torch.fx.Node, int]) -> bool:
    """Whether row ``i`` of ``n`` needs only row ``i`` of the sharded operands."""
    from ..torchtlx_next import semantic

    v = _val(n)
    if n.kwargs or not isinstance(v, torch.Tensor) or v.dim() != 2 or not all(_static(s) for s in v.shape):
        return False
    rows = {local[a] for a in n.all_input_nodes if a in local}
    if len(rows) != 1 or v.shape[0] not in rows:
        return False
    if n.target is torch.ops._c10d_functional.wait_tensor.default:
        return True
    if n.target in (aten.mean.dim, aten.sum.dim_IntList):
        return list(n.args[1]) in ([-1], [1]) and len(n.args) > 2 and bool(n.args[2])
    pointwise = (*semantic._POINTWISE, *semantic._IDENTITY, torch.ops.prims.convert_element_type.default,
                 aten.pow.Tensor_Scalar)
    # Each operand has the rows itself or does not depend on them.
    return n.target in pointwise and all(
        _val(a).dim() < 2 or _val(a).shape[0] == 1 or _val(a).shape[0] in rows for a in n.all_input_nodes)


# ---------------------------------------------------------------------------
# Execution.


@dataclasses.dataclass
class Decision:
    """What the first call of a region chose, and why."""

    run: Callable[..., Any]
    winner: str
    next_ms: float | None = None
    stock_ms: float | None = None
    plan: Any = None
    note: str = ""
    # The process group of a region with collectives: a later group of the same name needs a decision of its own.
    group: Any = None
    # Dynamic regions: Inductor's code, for every shape, and what runs at each shape seen lately.
    stock: Callable[..., Any] | None = None
    at: dict[tuple, Callable[..., Any]] = dataclasses.field(default_factory=dict)


# By source and ``tlx_mode``: the race is against Inductor's code under that mode.
DECISIONS: dict[tuple[str, str], Decision] = {}


@functools.cache
def _group_name(source: str) -> str | None:
    for n in _function(source)[1].graph.nodes:
        if n.op == "call_function" and _is_collective(n) and "wait_tensor" not in str(n.target):
            return n.args[-1]
    return None


def _group(source: str) -> Any:
    from torch.distributed.distributed_c10d import _resolve_process_group

    name = _group_name(source)
    return None if name is None else _resolve_process_group(name)


def _decided(source: str, tlx_mode: str) -> Decision | None:
    decision = DECISIONS.get((source, tlx_mode))
    return decision if decision is None or decision.group is None or decision.group is _group(source) else None


@contextlib.contextmanager
def _nested_compile() -> Iterator[None]:
    """Inductor compiles inside one of its own passes: set aside the state it keeps per process, not per graph."""
    from torch._guards import tracing
    from torch._inductor.triton_bundler import TritonBundler

    fields = ("_entries", "_static_autotuners", "_winners")
    outer = {f: getattr(TritonBundler, f) for f in fields}
    for f in fields:
        setattr(TritonBundler, f, None)
    try:
        # The caller's graph is traced under fake tensors, and its context would take the inner graphs' guards.
        with torch.utils._python_dispatch._disable_current_modes(), tracing(None):
            yield
    finally:
        for f, value in outer.items():
            setattr(TritonBundler, f, value)


def _decide_now(source: str) -> Decision | None:
    """The race on random inputs, while the graph compiles; None: undecided (left to the first call)."""
    if _group(source) is not None:
        return None
    with _nested_compile():
        generator = torch.Generator("cuda").manual_seed(0)
        inputs = []
        spec = json.loads(source)
        views = spec.get("views") or [[0, 0, None, 0]] * len(spec["inputs"])
        for (shape, dtype), (_, first, end, width) in zip(spec["inputs"], views):
            shape = shape if end is None else [shape[0], width]
            dtype = getattr(torch, dtype)
            if dtype.is_floating_point:
                x = torch.randn(shape, device="cuda", generator=generator)
                # Weights of unit gain keep the values in a model's range.
                inputs.append((x / shape[-1]**0.5 if len(shape) == 2 and shape[0] <= 4096 else x).to(dtype))
            else:
                inputs.append(torch.randint(0, 2, shape, device="cuda", generator=generator).to(dtype))
            if end is not None:
                inputs[-1] = inputs[-1][:, first:end]
        try:
            return _decide(source, inputs, config.triton.tlx_mode)
        except torch.OutOfMemoryError:
            logger.info("TorchTLX Next: no memory to race a region at compile time")
            return Decision(lambda *xs: _function(source)[0](*xs), "inductor", note="out of memory")


def _host_ms(f: Callable[[], object], calls: int = 11) -> float:
    """Host milliseconds to enqueue one ``f()``."""
    times = []
    for _ in range(calls):
        torch.cuda.synchronize()
        start = time.perf_counter()
        f()
        times.append((time.perf_counter() - start) * 1e3)
    torch.cuda.synchronize()
    return statistics.median(times)


def cost_ms(f: Callable[[], object]) -> float:
    """Device plus host milliseconds of one ``f()``: the graph around it decides which of the two is the limit, and a
    small graph is limited by the host."""
    from ..torchtlx_next import gfx950
    from ..torchtlx_next.api import do_bench_cudagraph

    return sum(gfx950.times_ms(f)) if gfx950.is_target() else do_bench_cudagraph(f) + _host_ms(f)


def _decide(source: str, inputs: list[torch.Tensor], tlx_mode: str) -> Decision:
    from ..torchtlx_next import api, comm

    dynamic = json.loads(source)["dynamic"]
    gm = _function(_at_shapes(source, inputs) if dynamic else source)[1]
    group = _group(source)

    def agree(x: float) -> float:
        return x if group is None else comm._agree(x, group)

    def bench(f: Callable[[], object]) -> float:
        if group is None:
            return cost_ms(f)
        return comm.bench_ms(f, group, plan.lowered.runtime, strict=True) + agree(_host_ms(f))

    plan, why = None, ""
    with torch.no_grad():
        try:
            plan = api.compile_graph(gm, inputs)
        except NotImplementedError as error:
            why = str(error)
        except Exception as error:  # noqa: BLE001  the region still has Inductor's code
            why = f"{type(error).__name__}: {error}"
            logger.warning("TorchTLX Next failed on a region, which stays with Inductor", exc_info=True)
        # Generated code runs outside ``torch.compile``'s options, so the mode comes with the call.
        with tlx_config.patch(next_autofuse=False), config.patch({"triton.tlx_mode": tlx_mode}):
            # Inductor directly: Dynamo could recompile the region later, with this pass on.
            stock = _any_shape(source, inputs, dynamic, tlx_mode) if dynamic else torch._inductor.compile(gm, inputs)
            stock(*inputs)
        if agree(float(plan is None)):
            return Decision(stock, "inductor", note=why or "no plan on another rank", stock=stock, group=group)
        # In turns: where a run's buffers land in HBM alone moves a time by up to 30%.
        try:
            rounds = [(bench(lambda: plan(*inputs)), bench(lambda: stock(*inputs))) for _ in range(3)]
            next_ms, stock_ms = (statistics.median(times) for times in zip(*rounds))
        except (torch.OutOfMemoryError, NotImplementedError) as error:
            # Distributed timing coordinates local allocation failures via comm.together.
            if group is not None and isinstance(error, torch.OutOfMemoryError):
                raise
            next_ms = stock_ms = float("inf")
            why = f"timing failed: {error}"
    # A tie stays with Inductor, and so does a race in which no round ran undisturbed.
    if max(next_ms, stock_ms) < float("inf") and next_ms < 0.98 * stock_ms:
        return Decision(plan, "torchtlx_next", next_ms, stock_ms, plan, stock=stock, group=group)
    if group is not None:
        plan.lowered.runtime.release()
        plan = None
    return Decision(stock, "inductor", next_ms, stock_ms, plan, note=why, stock=stock, group=group)


def _any_shape(source: str, inputs: list[torch.Tensor], dynamic: list[list[int]], tlx_mode: str) -> Callable[..., Any]:
    """Inductor's code for a region with symbolic shapes. Only the sizes that are symbolic in the caller's graph are
    symbolic here: Inductor picks its kernels by the others. Dynamo compiles again where it must (sizes 0 and 1); the
    backend carries the settings, since that happens in a later call."""

    def backend(gm: torch.fx.GraphModule, inputs: list[torch.Tensor]) -> Callable[..., Any]:
        with tlx_config.patch(next_autofuse=False), config.patch({"triton.tlx_mode": tlx_mode}):
            return torch._inductor.compile(gm, inputs)

    fn = torch.compile(_function(source)[0], backend=backend)
    marked = [x.detach() for x in inputs]
    for x, dims in zip(marked, dynamic):
        if dims:
            torch._dynamo.maybe_mark_dynamic(x, dims)
    fn(*marked)
    return fn


# Shapes a dynamic region keeps plans for.
_MAX_SHAPES = 256


def _at(decision: Decision, inputs: list[torch.Tensor]) -> Callable[..., Any]:
    """What a dynamic region runs at these shapes."""
    from ..torchtlx_next import api

    if decision.winner == "inductor":
        return decision.run
    key = tuple(x.shape for x in inputs)
    run = decision.at.get(key)
    if run is None:
        try:
            run = api.resized(decision.plan, key).run
        except NotImplementedError as error:
            logger.info("TorchTLX Next: %s with Inductor: %s", [tuple(s) for s in key], error)
            run = decision.stock
        if len(decision.at) >= _MAX_SHAPES:
            decision.at.pop(next(iter(decision.at)))
        decision.at[key] = run
    return run


@torch.library.custom_op("tlx::next_graph", mutates_args=())
def _next_graph(source: str, inputs: list[torch.Tensor]) -> list[torch.Tensor]:
    """Eager reference; compiled graphs use the lowering below."""
    return list(_function(source)[0](*_leaves(source, inputs)))


@_next_graph.register_fake
def _(source, inputs):
    return list(_function(source)[0](*_leaves(source, inputs)))


@torch.library.custom_op("tlx::next_graph_decide", mutates_args=())
def _next_graph_decide(source: str, inputs: list[torch.Tensor], tlx_mode: str) -> list[torch.Tensor]:
    """The first call of a region. An operator, because Inductor cannot trace in the caller's below-autograd state."""
    inputs = list(_leaves(source, inputs))
    decision = _decide(source, [x.clone() if x.data_ptr() % 16 else x for x in inputs], tlx_mode)
    _record(source, tlx_mode, decision)
    return _outputs(decision.run, _aligned(decision, inputs))


def _record(source: str, tlx_mode: str, decision: Decision) -> None:
    DECISIONS[source, tlx_mode] = decision
    # The rejected plans' finalizers must not run later, inside a frame Dynamo traces.
    gc.collect()
    logger.info("TorchTLX Next: region %s on %s (next %s ms, stock %s ms) %s",
                hashlib.sha256(source.encode()).hexdigest()[:8], decision.winner, decision.next_ms, decision.stock_ms,
                decision.note)


def _outputs(run: Callable[..., Any], inputs: list[torch.Tensor]) -> list[torch.Tensor]:
    outs = run(*inputs)
    return [outs.contiguous()] if isinstance(outs, torch.Tensor) else [x.contiguous() for x in outs]


def _aligned(decision: Decision, inputs: list[torch.Tensor]) -> list[torch.Tensor]:
    """``inputs`` as the kernels of a plan take them: 16-byte aligned, which a view into a larger buffer may not be."""
    if decision.winner == "inductor" or not any(x.data_ptr() % 16 for x in inputs):
        return inputs
    return [x.clone(memory_format=torch.contiguous_format) if x.data_ptr() % 16 else x for x in inputs]


def _run(source: str, inputs: list[torch.Tensor], tlx_mode: str) -> list[torch.Tensor]:
    decision = _decided(source, tlx_mode)
    if decision is None:
        return torch.ops.tlx.next_graph_decide(source, inputs, tlx_mode)
    return _outputs(decision.run, _aligned(decision, _leaves(source, inputs)))


def _run_dynamic(source: str, inputs: list[torch.Tensor], tlx_mode: str) -> list[torch.Tensor]:
    decision = _decided(source, tlx_mode)
    if decision is None:
        return torch.ops.tlx.next_graph_decide(source, inputs, tlx_mode)
    return _outputs(_at(decision, inputs), _aligned(decision, inputs))


# What the generated code calls. Its caller's frame is Dynamo's, which must not trace the search or the plan.
run_region = torch._dynamo.disable(_run)
run_dynamic_region = torch._dynamo.disable(_run_dynamic)


def dense_layout(device: torch.device, dtype: torch.dtype, size: Any) -> FixedLayout:
    """The layout of a tensor the call allocates itself. Inductor may pad the rows of a ``FlexibleLayout``."""
    size = convert_shape_to_inductor(size)
    return FixedLayout(device, dtype, size, FlexibleLayout.contiguous_strides(size))


class _PythonCall(ExternKernelAlloc):
    """``function(*args)`` as a plain call from the generated code; an operator call would add tens of microseconds of
    host time and turn the function's errors into a SystemError. ``args`` takes the inputs' references."""

    def __init__(self, function: str, args: Callable[[list[str]], str], layout, inputs, module: str = __name__):
        self.function, self.args, self.module = function, args, module
        super().__init__(layout, inputs)

    def codegen(self, wrapper) -> None:
        wrapper.add_import_once(f"from {self.module} import {self.function}")
        args = self.args([i.codegen_reference() for i in self.inputs])
        wrapper.writeline(f"{self.get_name()} = {self.function}({args})")


def _lower_next_graph(source, inputs):
    from torch._inductor.virtualized import V

    inputs = [ExternKernel.require_contiguous(ExternKernel.realize_input(i)) for i in inputs]
    device = inputs[0].get_device()
    mode = config.triton.tlx_mode
    function = "run_dynamic_region" if json.loads(source)["dynamic"] else "run_region"
    kernel = _PythonCall(function, lambda refs: f"{source!r}, [{', '.join(refs)}], {mode!r}",
                         MultiOutputLayout(device=device), inputs)
    kernel.outputs = [
        MultiOutput(dense_layout(device, v.dtype, v.shape), kernel, [(list, i)])
        for i, v in enumerate(V.graph.current_node.meta["val"])
    ]
    return [TensorBox.create(o) for o in kernel.outputs]


def _lower_own_rows(x, parts, group, site, same):
    x = ExternKernel.require_contiguous(ExternKernel.realize_input(x))
    same = [ExternKernel.realize_input(s) for s in same]
    size = [x.get_size()[0] // parts, *x.get_size()[1:]]
    layout = dense_layout(x.get_device(), x.get_dtype(), size)
    return TensorBox.create(
        _PythonCall("own_rows", lambda refs: f"{refs[0]}, {parts!r}, {group!r}, {site!r}, [{', '.join(refs[1:])}]",
                    layout, [x, *same]))


# ---------------------------------------------------------------------------
# The pass.


def autofuse(graph: torch.fx.Graph) -> int:
    """Swap the regions of ``graph`` for ``tlx::next_graph`` calls; the number of regions."""
    from torch._inductor.pattern_matcher import stable_topological_sort

    count = 0
    for nodes in _partitions(graph):
        cut = _extract(nodes)
        tensors = all(isinstance(_val(n), torch.Tensor) for n in cut.inputs + cut.outputs)
        if not cut.outputs or not tensors or not _modeled(cut.source):
            continue
        mode = config.triton.tlx_mode
        decision = _decided(cut.source, mode)
        if decision is None:
            decision = _decide_now(cut.source)
            if decision is not None:
                _record(cut.source, mode, decision)
        if decision is not None and decision.winner == "inductor":
            continue
        # Convex: all inputs come before the region's last node, and no user outside comes from inside and before it.
        with graph.inserting_after(nodes[-1]):
            fused = _call(graph, torch.ops.tlx.next_graph.default, (cut.source, cut.inputs))
        with graph.inserting_after(fused):
            new = [_call(graph, operator.getitem, (fused, i)) for i in range(len(cut.outputs))]
        for old, value in zip(cut.outputs, new):
            old.replace_all_uses_with(value)
        for n in reversed(nodes):
            graph.erase_node(n)
        count += 1
    if count:
        stable_topological_sort(graph)
        logger.info("TorchTLX Next: %d regions", count)
    return count


def _pass(graph: torch.fx.Graph) -> None:
    if tlx_config.next_autofuse and config.triton.tlx_mode in ("allow", "force"):
        if tlx_config.next_shard_rows and shard_rows(graph):
            logger.info("TorchTLX Next: tensor-parallel rows run on their owners")
        autofuse(graph)


def run_before_post_grad(run: Callable[[torch.fx.Graph], None], source: str, flags: Callable[[], tuple]) -> None:
    """Call ``run`` before Inductor's first post-grad pattern pass, and make ``flags()`` and the text of the file
    ``source`` part of the key of Inductor's graph cache."""
    from torch._inductor.codecache import FxGraphHashDetails
    from torch._inductor.fx_passes.post_grad import pass_patterns

    first, original_init = pass_patterns[0], FxGraphHashDetails.__init__
    apply = first.apply
    name = f"tlx_{Path(source).stem}"
    digest = hashlib.sha256(Path(source).read_bytes()).hexdigest()

    def apply_after(graph):
        run(graph.graph if isinstance(graph, torch.fx.GraphModule) else graph)
        return apply(graph)

    def init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        setattr(self, name, (*flags(), digest))

    first.apply = apply_after
    FxGraphHashDetails.__init__ = init


@functools.cache
def register_next_autofuse() -> None:
    """Once per process; ``_pass`` gates it."""
    run_before_post_grad(_pass, __file__, lambda: (tlx_config.next_autofuse, tlx_config.next_shard_rows))
    register_lowering(torch.ops.tlx.next_graph.default, type_promotion_kind=None)(_lower_next_graph)
    register_lowering(torch.ops.tlx.own_rows.default, type_promotion_kind=None)(_lower_own_rows)
