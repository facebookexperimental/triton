"""Lower batch-1 ``baddbmm`` to ``addmm`` in a post-grad pass.

Batched-linear modules (``torch.baddbmm(bias.unsqueeze(1), x, weight)``) with one group give
``baddbmm`` over ``[1, M, K] x [1, K, N]``. Inductor serves ``baddbmm`` with an extern bmm, so
the TLX GEMM templates and their epilogue fusion never see it (a production training region has
102 such calls per forward, each followed by an fp32 cast and a GELU). As ``addmm``, the GEMM choices compete
and a template winner takes the pointwise tail as its epilogue.
"""

from __future__ import annotations

import functools
import hashlib
from pathlib import Path

import torch
from torch._dynamo.utils import counters
from torch._inductor import config
from torch.fx.experimental.symbolic_shapes import statically_known_true

from . import tlx_config

aten = torch.ops.aten
_BADDBMM = aten.baddbmm.default


def _val(node):
    return node.meta.get("val") if isinstance(node, torch.fx.Node) else None


def _known_eq(a, b) -> bool:
    """``a == b`` provable without a guard, so a symbolic dim never specializes or aborts the graph."""
    return statically_known_true(a == b)


def _bias_kind(bias, m, n) -> str | None:
    """"row" for a bias broadcast over rows ([N], [1, N], [1, 1, N]), "full" for [.., M, N]."""
    shape = tuple(bias.shape)
    if shape and not _known_eq(shape[-1], n):
        return None
    if all(_known_eq(s, 1) for s in shape[:-1]):
        return "row"
    if len(shape) >= 2 and _known_eq(shape[-2], m) and all(_known_eq(s, 1) for s in shape[:-2]):
        return "full"
    return None


def _rewrite(match, *args, **kwargs):
    node = match.output_node()
    if config.triton.tlx_mode not in ("allow", "force") or not tlx_config.baddbmm_to_addmm:
        return
    bias, a, b = node.args[:3]
    if node.kwargs.get("beta", 1) != 1 or node.kwargs.get("alpha", 1) != 1:
        return
    vb, va, vw = _val(bias), _val(a), _val(b)
    if va is None or vw is None or vb is None or not va.is_cuda:
        return
    if va.dim() != 3 or vw.dim() != 3 or not _known_eq(va.shape[0], 1) or not _known_eq(vw.shape[0], 1):
        return
    if not (va.dtype == vw.dtype == vb.dtype):
        return
    kind = _bias_kind(vb, va.shape[1], vw.shape[2])
    if kind is None:
        return

    def replacement(bias, a, b):
        x, w = a.squeeze(0), b.squeeze(0)
        bias2d = bias.reshape(-1) if kind == "row" else bias.reshape(x.shape[0], w.shape[1])
        return torch.addmm(bias2d, x, w).unsqueeze(0)

    match.replace_by_example(replacement, [bias, a, b])
    counters["inductor"]["tlx_baddbmm_to_addmm"] += 1


@functools.cache
def register_baddbmm_to_addmm() -> None:
    """Register the post-grad rewrite once per process; matches are gated in ``_rewrite``."""
    if not tlx_config.baddbmm_to_addmm:
        return
    from torch._inductor.fx_passes.post_grad import pass_patterns
    from torch._inductor.pattern_matcher import CallFunctionVarArgs, register_graph_pattern

    register_graph_pattern(CallFunctionVarArgs(_BADDBMM), pass_dict=pass_patterns[2])(_rewrite)
    _add_source_to_cache_key()


def _add_source_to_cache_key() -> None:
    from torch._inductor.codecache import FxGraphHashDetails

    original_init = FxGraphHashDetails.__init__
    source_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()

    def init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        self.tlx_baddbmm_to_addmm = (tlx_config.baddbmm_to_addmm, source_hash)

    FxGraphHashDetails.__init__ = init
