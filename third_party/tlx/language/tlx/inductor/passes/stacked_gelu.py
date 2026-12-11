"""Stack GELU inputs instead of GELU outputs: ``cat([gelu(h_i)])`` -> ``gelu(cat([h_i]))``.

Inductor's batch-linear pass stacks same-shape linears into one ``bmm``; when
their input is a GELU, the stacked operand is ``cat([unsqueeze(gelu(h_i))])``.
With up to ``max_complex_pointwise_cat_inputs`` inputs Inductor lowers that cat
as one pointwise kernel that evaluates every input's GELU (fp32 ``erf``) per
output element under masks, so the erf work grows with the input count. Moving
the GELU after the cat leaves a cat of plain loads and one GELU per element.
The GELU is elementwise, so the result is bit-identical.
"""

from __future__ import annotations

import functools
import hashlib
from pathlib import Path

import torch
from torch._guards import detect_fake_mode
from torch._inductor import config

from .. import tlx_config

aten = torch.ops.aten
prims = torch.ops.prims
_HALF = (torch.float16, torch.bfloat16)
_SQRT1_2 = 0.5**0.5


def _is(node, *targets):
    """Call of one of ``targets``; graph passes may emit the overload packet instead (``aten.cat``)."""
    if not (isinstance(node, torch.fx.Node) and node.op == "call_function"):
        return False
    return node.target in targets or node.target in {t.overloadpacket for t in targets}


def _const(v, c) -> bool:
    # Exact, so the rebuilt GELU is bit-identical to the matched one.
    return isinstance(v, (int, float)) and v == c


def _call(graph, target, args):
    """``graph.call_function`` with ``meta["val"]`` set: post-grad refreshes fake tensors only after every pass."""
    node = graph.call_function(target, args)
    vals = torch.fx.node.map_arg(args, lambda n: n.meta.get("val"))
    fake_mode = detect_fake_mode(torch.utils._pytree.tree_leaves(vals))
    if fake_mode is not None:
        with fake_mode:
            node.meta["val"] = target(*vals)
    return node


def _strip_view(node):
    return node.args[0] if _is(node, aten.reshape.default, aten.view.default) else node


def _gelu_input(node):
    """``h`` if ``node`` is a single-use ``[view](convert(gelu_erf(convert([view](h), f32)), half))``, else None."""
    out = _strip_view(node)
    # A GELU with other users would stay live next to the stacked one.
    if len(node.users) != 1 or len(out.users) != 1:
        return None
    if not _is(out, prims.convert_element_type.default) or out.args[1] not in _HALF:
        return None
    mul = out.args[0]
    if not _is(mul, aten.mul.Tensor) or len(mul.args) != 2:
        return None
    half, one_plus = mul.args
    if not (_is(half, aten.mul.Tensor) and _const(half.args[1], 0.5)):
        return None
    x = half.args[0]
    if not (_is(one_plus, aten.add.Tensor) and _const(one_plus.args[1], 1) and _is(one_plus.args[0], aten.erf.default)):
        return None
    scaled = one_plus.args[0].args[0]
    if not (_is(scaled, aten.mul.Tensor) and scaled.args[0] is x and _const(scaled.args[1], _SQRT1_2)):
        return None
    if not (_is(x, prims.convert_element_type.default) and x.args[1] == torch.float32):
        return None
    h = _strip_view(x.args[0])
    h_val, out_val = h.meta.get("val"), out.meta.get("val")
    if h_val is None or out_val is None or h_val.dtype != out_val.dtype:
        return None
    return h


def _cat_part(t):
    """``(h, shape, unsqueeze_dim)`` for a cat input ``[unsqueeze](gelu(h))``, else None."""
    dim = None
    if _is(t, aten.unsqueeze.default):
        if len(t.users) != 1:
            return None
        t, dim = t.args[0], t.args[1] if len(t.args) > 1 else t.kwargs["dim"]
    h = _gelu_input(t)
    if h is None:
        return None
    val = t.meta.get("val")
    if val is None:
        return None
    return h, list(val.shape), dim


def _rewrite(match, *args, **kwargs):
    cat = match.output_node()
    if config.triton.tlx_mode not in ("allow", "force") or not tlx_config.stacked_gelu:
        return
    tensors = cat.args[0] if cat.args else cat.kwargs.get("tensors")
    dim = cat.args[1] if len(cat.args) > 1 else cat.kwargs.get("dim", 0)
    val = cat.meta.get("val")
    if not isinstance(tensors, (list, tuple)) or len(tensors) < 2 or val is None or not val.is_cuda:
        return
    # Above this, stock lowers the cat as ConcatKernel, which already runs one GELU per element.
    if len(tensors) > config.max_complex_pointwise_cat_inputs:
        return
    parts = [_cat_part(t) for t in tensors]
    if any(p is None for p in parts):
        return
    graph = match.graph
    with graph.inserting_before(cat):
        inputs = []
        for h, shape, udim in parts:
            h = _call(graph, aten.reshape.default, (h, shape))
            inputs.append(h if udim is None else _call(graph, aten.unsqueeze.default, (h, udim)))
        stacked = _call(graph, aten.cat.default, (inputs, dim))
        x = _call(graph, prims.convert_element_type.default, (stacked, torch.float32))
        erf = _call(graph, aten.erf.default, (_call(graph, aten.mul.Tensor, (x, _SQRT1_2)), ))
        half = _call(graph, aten.mul.Tensor, (x, 0.5))
        gelu = _call(graph, aten.mul.Tensor, (half, _call(graph, aten.add.Tensor, (erf, 1))))
        out = _call(graph, prims.convert_element_type.default, (gelu, val.dtype))
    cat.replace_all_uses_with(out)
    graph.erase_node(cat)
    from torch._inductor.pattern_matcher import stable_topological_sort

    # Earlier post-grad passes (batch-linear fusion) can leave the graph out of order.
    stable_topological_sort(graph)
    graph.eliminate_dead_code()


@functools.cache
def register_stacked_gelu() -> None:
    """Register the post-grad rewrite once per process; matches are gated in ``_rewrite``."""
    if not tlx_config.stacked_gelu:
        return
    from torch._inductor.fx_passes.post_grad import pass_patterns
    from torch._inductor.pattern_matcher import CallFunctionVarArgs, register_graph_pattern

    # TODO: move this rewrite into PyTorch Inductor's post-grad passes; it uses only aten ops, no TLX.
    register_graph_pattern(CallFunctionVarArgs([aten.cat, aten.cat.default]), pass_dict=pass_patterns[2])(_rewrite)
    _add_source_to_cache_key()


def _add_source_to_cache_key() -> None:
    from torch._inductor.codecache import FxGraphHashDetails

    original_init = FxGraphHashDetails.__init__
    source_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()

    def init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        self.tlx_stacked_gelu = (tlx_config.stacked_gelu, source_hash)

    FxGraphHashDetails.__init__ = init
