"""Run post-grad regions on TorchTLX Next plans tuned offline.

A region is an ATen definition plus a pinned ``Strategy``: no search runs at compile time. The matcher
unifies the definition with the post-grad graph from its last op upwards, looking through row reshapes,
and swaps the match for one ``tlx::next_region`` call. The definition is also the op's eager reference
and what the plan is built from, so the graph, the oracle and the kernels cannot drift apart. The
kernels write buffers Inductor allocates, so the last output can land in place in a concatenation.

Everything that is not the tuned form (shape, dtype, device, an intermediate used elsewhere) keeps the
stock path.
"""

from __future__ import annotations

import dataclasses
import functools
import hashlib
import inspect
import operator
from collections.abc import Callable
from pathlib import Path

import torch
from torch._inductor import config
from torch._inductor.ir import ExternKernel, ExternKernelOut, FlexibleLayout, MutationOutput, NoneLayout, TensorBox
from torch._inductor.lowering import lowerings, register_lowering
from torch.fx.experimental.proxy_tensor import make_fx

from .. import tlx_config
from .layernorm_bwd import _call, _eligible_device, _is, _static, _val

aten = torch.ops.aten
prims = torch.ops.prims
_BF16, _F32 = torch.bfloat16, torch.float32
_VIEWS = (aten.reshape.default, aten.view.default, aten._unsafe_view.default)
_COMMUTATIVE = (aten.add.Tensor, aten.mul.Tensor)


def _ffn_gelu_sublayer(x, y, w1, b1, w2, b2):
    """``r = x + y; h = r @ w1.T + b1; r + gelu(h) @ w2.T + b2``; ``h`` is saved for the backward."""
    r = aten.add.Tensor(x, y)
    h = aten.addmm.default(b1, aten._to_copy.default(r, dtype=_BF16), aten.t.default(w1))
    hf = aten._to_copy.default(h, dtype=_F32)
    erf = aten.erf.default(aten.mul.Tensor(hf, 0.7071067811865476))
    g = aten.mul.Tensor(aten.mul.Tensor(hf, 0.5), aten.add.Tensor(erf, 1))
    out = aten.addmm.default(b2, aten._to_copy.default(g, dtype=_BF16), aten.t.default(w2))
    return h, aten._to_copy.default(aten.add.Tensor(r, out), dtype=_BF16)


def _ffn_gelu_strategy(gemms: list[str], rows: int):
    """Tuned on H100 at 32760, 43680, 262080 and 273000 rows of 256 x 512."""
    from ..torchtlx_next.lower import ChainMode, GemmConfig, Strategy

    # Both GEMMs map their A tile in SMEM (r, then gelu(h)), so neither is written and read back.
    base = GemmConfig(block_n=256, block_k=64, acc_buffers=1, prefetch_epilogue=False, group_m=8, epilogue_store="ptr",
                      map_a=True)
    large = rows >= 100_000
    first = dataclasses.replace(base, block_m=128 if large else 64, stages=2 if large else 3, epi_slices=2)
    second = dataclasses.replace(base, block_m=128, stages=4, epi_slices=4, group_m=8 if large else 1)
    return Strategy({gemms[0]: first, gemms[1]: second}, {(gemms[0], gemms[1]): ChainMode.MATERIALIZE}, pdl=False)


@dataclasses.dataclass(frozen=True)
class Region:
    fn: Callable
    # Per input: the shape without rows (``None`` stands for them) and the dtype.
    inputs: tuple[tuple[tuple[int | None, ...], torch.dtype], ...]
    strategy: Callable
    min_rows: int
    max_rows: int

    def metas(self, rows: int) -> list[torch.Tensor]:
        return [
            torch.empty([rows if s is None else s
                         for s in shape], dtype=dtype, device="meta")
            for shape, dtype in self.inputs
        ]


REGIONS = {
    "ffn_gelu_sublayer":
    Region(_ffn_gelu_sublayer, (((None, 256), _F32), ((None, 256), _BF16), ((512, 256), _BF16), ((512, ), _BF16),
                                ((256, 512), _BF16), ((256, ), _BF16)), _ffn_gelu_strategy, 32_000, 320_000),
}


@functools.cache
def _plan(name: str, rows: int, split: int = 0):
    """The region's plan; ``split``: the last output is a [rows / split, split, n] buffer with gaps between rows."""
    from ..torchtlx_next.api import build
    from ..torchtlx_next.lower import device_limits
    from ..torchtlx_next.rewrite import canonicalize
    from ..torchtlx_next.semantic import from_graph
    from ..torchtlx_next.strategy import prepare

    region = REGIONS[name]
    gm = make_fx(region.fn)(*region.metas(rows))
    prog = prepare(canonicalize(from_graph(gm, list(inspect.signature(region.fn).parameters))), device_limits())
    prog = dataclasses.replace(prog, out_args=tuple(prog.outputs),
                               row_splits={prog.outputs[-1]: split} if split else {})
    return build(prog, region.strategy([c.out for c in prog.contracts()], rows))


@torch.library.custom_op("tlx::next_region", mutates_args=())
def _next_region(name: str, inputs: list[torch.Tensor], out_shape: list[int]) -> list[torch.Tensor]:
    """Eager reference, the last output viewed as ``out_shape``; compiled graphs use the lowering below."""
    *saved, out = REGIONS[name].fn(*inputs)
    return [*saved, out.reshape(out_shape)]


@_next_region.register_fake
def _(name, inputs, out_shape):
    *saved, out = REGIONS[name].fn(*inputs)
    return [*saved, out.reshape(out_shape)]


@torch.library.custom_op("tlx::next_region_out", mutates_args={"outs"})
def _next_region_out(name: str, inputs: list[torch.Tensor], outs: list[torch.Tensor]) -> None:
    """Runs the plan; called by the code Inductor generates."""
    *saved, out = outs
    rows = inputs[0].shape[0]
    # TMA needs 16-byte alignment, which a view into a larger buffer may not have.
    inputs = [x.clone(memory_format=torch.contiguous_format) if x.data_ptr() % 16 else x for x in inputs]
    if out.dim() == 3 and out.stride(0) != out.shape[1] * out.stride(1):
        _plan(name, rows, out.shape[1])(*inputs, *saved, out)
    else:
        _plan(name, rows)(*inputs, *saved, out.view(rows, out.shape[-1]))


class _NextRegionKernel(ExternKernelOut):
    """The node is the region's last output; the saved ones are buffers it mutates."""

    def __init__(self, region: str, inputs, saved, layout):
        self.region, self.num_saved = region, len(saved)
        super().__init__(layout, [*inputs, *saved])
        self.mutation_outputs = [MutationOutput(NoneLayout(device=b.get_device()), b, self) for b in saved]

    def codegen(self, wrapper) -> None:
        refs = [i.codegen_reference() for i in self.inputs]
        n = len(refs) - self.num_saved
        outs = [*refs[n:], self.codegen_reference()]
        wrapper.writeline(f"torch.ops.tlx.next_region_out.default({self.region!r}, [{', '.join(refs[:n])}], "
                          f"[{', '.join(outs)}])")


def _lower_next_region(name, inputs, out_shape):
    from torch._inductor.virtualized import V

    vals = V.graph.current_node.meta["val"]
    inputs = [ExternKernel.require_contiguous(ExternKernel.realize_input(i)) for i in inputs]
    device = inputs[0].get_device()
    boxes = [lowerings[aten.empty](*v.shape, dtype=v.dtype, device=device) for v in vals[:-1]]
    saved = [ExternKernel.realize_input(b) for b in boxes]
    layout = FlexibleLayout(device=device, dtype=vals[-1].dtype, size=list(out_shape))
    return [*boxes, TensorBox.create(_NextRegionKernel(name, inputs, saved, layout))]


def _rows_view(node):
    """``node`` under any reshapes that keep its last dim, so only split or merge rows."""
    while _is(node, *_VIEWS) and _val(node.args[0]).shape[-1] == _val(node).shape[-1]:
        node = node.args[0]
    return node


class _Match:
    """One attempt to unify a definition's graph with the post-grad graph, rooted at its last output."""

    def __init__(self, ref: torch.fx.Graph):
        self.outputs = list(next(n for n in ref.nodes if n.op == "output").args[0])
        self.bound: dict[torch.fx.Node, torch.fx.Node] = {}

    def unify(self, ref, node) -> bool:
        if not isinstance(ref, torch.fx.Node):
            return not isinstance(node, torch.fx.Node) and type(ref) is type(node) and ref == node
        if not isinstance(node, torch.fx.Node):
            return False
        if ref.op != "placeholder":
            node = _rows_view(node)
        if ref in self.bound:
            return _rows_view(self.bound[ref]) is _rows_view(node)
        if ref.op == "placeholder":
            want, have = ref.meta["val"], _val(node)
            if have is None or have.dtype != want.dtype or have.shape[-1] != want.shape[-1]:
                return False
            self.bound[ref] = node
            return True
        for operands in self._operands(ref, node):
            saved = dict(self.bound)
            if all(self.unify(r, n) for r, n in operands):
                self.bound[ref] = node
                return True
            self.bound = saved
        return False

    @staticmethod
    def _operands(ref, node) -> list[list[tuple]]:
        """The operand pairings under which ``node`` computes ``ref``."""
        if ref.target is aten._to_copy.default:
            same = _is(node, prims.convert_element_type.default) and node.args[1] == ref.kwargs["dtype"]
            return [[(ref.args[0], node.args[0])]] if same else []
        if ref.target is aten.t.default:
            same = _is(node, aten.t.default) or _is(node, aten.permute.default) and list(node.args[1]) == [1, 0]
            return [[(ref.args[0], node.args[0])]] if same else []
        if not _is(node, ref.target) or node.kwargs or len(node.args) != len(ref.args):
            return []
        pairs = [list(zip(ref.args, node.args))]
        if ref.target in _COMMUTATIVE:
            pairs.append(list(zip(ref.args, reversed(node.args))))
        return pairs


def _inside(match: _Match) -> set[torch.fx.Node]:
    """The matched ops and the row reshapes between them."""
    nodes = {n for r, n in match.bound.items() if r.op != "placeholder"}
    todo = list(nodes)
    while todo:
        for user in todo.pop().users:
            if user not in nodes and _is(user, *_VIEWS) and user.users and all(u in nodes for u in user.users):
                nodes.add(user)
                todo.append(user)
    return nodes


def _depends_on(nodes, targets: set[torch.fx.Node]) -> bool:
    """Whether any of ``nodes`` is computed from ``targets``."""
    start = min(targets)
    seen, todo = set(), list(nodes)
    while todo:
        n = todo.pop()
        if n in targets:
            return True
        if n not in seen and not n < start:
            seen.add(n)
            todo.extend(n.all_input_nodes)
    return False


@functools.cache
def _reference(name: str) -> torch.fx.Graph:
    region = REGIONS[name]
    return make_fx(region.fn)(*region.metas(region.min_rows)).graph


def _find(root) -> tuple[str, int, _Match] | None:
    for name, region in REGIONS.items():
        ref = _reference(name)
        match = _Match(ref)
        if not match.unify(match.outputs[-1], root):
            continue
        params = [match.bound[n] for n in ref.nodes if n.op == "placeholder"]
        lead = _val(params[0])
        if lead is None or not all(_static(s) for p in params for s in _val(p).shape):
            continue
        rows = int(lead.numel() // lead.shape[-1])
        if not region.min_rows <= rows <= region.max_rows:
            continue
        if all(v.dtype == m.dtype and v.shape[-1] == m.shape[-1] and v.numel() == m.numel() and (
                v.dim() == m.dim() or m.dim() == 2) for v, m in zip(map(_val, params), region.metas(rows))):
            return name, rows, match
    return None


def _rewrite(m, x, dtype):
    root = m.output_node()
    if config.triton.tlx_mode not in ("allow", "force") or not tlx_config.next_regions or not _eligible_device(root):
        return
    found = _find(root)
    if found is None:
        return
    name, rows, match = found
    region, ref = REGIONS[name], _reference(name)
    outputs = [match.bound[o] for o in match.outputs]
    inside = _inside(match)
    params = [match.bound[n] for n in ref.nodes if n.op == "placeholder"]
    if _val(outputs[-1]).dim() > 3:
        return
    # A value the kernels keep on chip must not be needed elsewhere.
    if any(u not in inside for n in inside - set(outputs) for u in n.users) or _depends_on(params, inside):
        return
    try:
        _plan(name, rows)
    except NotImplementedError:
        return
    graph = m.graph
    # The first output's place: its users may come before the region's last op.
    with graph.inserting_before(min(outputs)):
        args = [
            p if list(_val(p).shape) == list(meta.shape) else _call(graph, aten.reshape.default, (p, list(meta.shape)))
            for p, meta in zip(params, region.metas(rows))
        ]
        fused = _call(graph, torch.ops.tlx.next_region.default, (name, args, list(_val(outputs[-1]).shape)))
        new = [
            _call(graph, aten.reshape.default, (_call(graph, operator.getitem, (fused, i)), list(_val(o).shape)))
            for i, o in enumerate(outputs)
        ]
    for old, value in zip(outputs, new):
        old.replace_all_uses_with(value)
    from torch._inductor.pattern_matcher import stable_topological_sort

    stable_topological_sort(graph)
    graph.eliminate_dead_code()


def _add_source_to_cache_key() -> None:
    from torch._inductor.codecache import FxGraphHashDetails

    original_init = FxGraphHashDetails.__init__
    source_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()

    def init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        self.tlx_next_regions = (tlx_config.next_regions, source_hash)

    FxGraphHashDetails.__init__ = init


@functools.cache
def register_next_regions() -> None:
    """Register the post-grad rewrite once per process; matches are gated in ``_rewrite``."""
    if torch.version.hip:
        return
    from torch._inductor.fx_passes.post_grad import pass_patterns
    from torch._inductor.pattern_matcher import CallFunction, KeywordArg, register_graph_pattern

    pattern = CallFunction(prims.convert_element_type.default, KeywordArg("x"), KeywordArg("dtype"))
    register_graph_pattern(pattern, pass_dict=pass_patterns[2])(_rewrite)
    register_lowering(torch.ops.tlx.next_region.default, type_promotion_kind=None)(_lower_next_region)
    _add_source_to_cache_key()
