"""Fuse decomposed LayerNorm backwards on sm90 into one TLX template kernel.

A post-grad LayerNorm backward is the core
``dx = rstd / N * (gxh * N - sum(gxh) - x_hat * sum(gxh * x_hat))`` with
``gxh = grad * gamma`` and ``x_hat = (x - mean) * rstd``, plus the optional
``dgamma = sum(grad * x_hat)`` and ``dbeta = sum(grad)`` column reductions. In
ranking-model graphs ``grad`` is an add tree of a residual, upstream dx slices
and the dgrads of the projections that read the LayerNorm output, and ``x`` is
recomputed (``x + pos_emb``). Inductor materializes every dgrad and splits the
rest into row and column reductions that re-read ``grad`` and ``x``.

The handler matches the core, walks the add tree into tensor terms and
single-use ``mm`` terms, and replaces everything with one ``tlx::layernorm_bwd``
op. Its lowering renders ``sm90_layernorm_bwd.py.jinja``: one persistent kernel
that owns whole rows, keeps every GEMM term's ``W`` in SMEM, stores ``dx`` and
accumulates ``dgamma``/``dbeta`` (mutated inputs) with fp32 atomics.
Eligibility is decided per match (``_plan``); everything else keeps the stock
lowering.
"""

from __future__ import annotations

import dataclasses
import functools
import hashlib
import math
import operator
from pathlib import Path
from typing import Optional

import torch
import triton
from torch._guards import detect_fake_mode
from torch._inductor import config
from torch._inductor.ir import ExternKernel, FixedLayout, FlexibleLayout
from torch._inductor.lowering import empty_strided, expand, full, register_lowering
from torch._inductor.select_algorithm import autotune_select_algorithm, SymbolicGridFn, TritonTemplate
from torch._inductor.utils import load_template

from .. import tlx_config

aten = torch.ops.aten
prims = torch.ops.prims
# Below this many rows the stock kernels are launch-bound and win.
MIN_ROWS = 65536
MAX_N = 256
MAX_K = 256
MAX_TERMS = 4
MAX_MMS = 4
# The kernel keeps every GEMM term's W resident in SMEM.
MAX_W_BYTES = 128 * 1024

_TEMPLATE_DIR = Path(__file__).parent.parent


@torch.library.custom_op("tlx::layernorm_bwd", mutates_args=())
def _layernorm_bwd(terms: list[torch.Tensor], mm_a: list[torch.Tensor], mm_w: list[torch.Tensor],
                   x_terms: list[torch.Tensor], mean: torch.Tensor, rstd: torch.Tensor, gamma: Optional[torch.Tensor],
                   dx_dtype: torch.dtype, need_dgamma: bool,
                   need_dbeta: bool) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Eager reference; compiled graphs use the template lowering below."""
    R0, R1 = mean.shape
    N = x_terms[0].shape[-1]
    grad = sum(t.float().expand(R0, R1, N) for t in terms)
    for a, w in zip(mm_a, mm_w):
        grad = grad + (a @ w).float()
    x = sum(t.float().expand(R0, R1, N) for t in x_terms)
    if len(x_terms) > 1 and config.emulate_precision_casts:
        x = x.to(x_terms[0].dtype).float()
    G = 1 if gamma is None or gamma.dim() == 1 else gamma.shape[0]
    rows = (R0, G, R1 // G, N)
    grad, x = grad.view(rows), x.view(rows)
    mean, rstd = mean.view(*rows[:3], 1), rstd.view(*rows[:3], 1)
    x_hat = (x - mean) * rstd
    gg = grad if gamma is None else grad * gamma.float().view(1, G, 1, N)
    c1 = (gg * x_hat).mean(-1, keepdim=True)
    c2 = gg.mean(-1, keepdim=True)
    dx = (rstd * (gg - c2 - x_hat * c1)).reshape(R0, R1, N).to(dx_dtype)
    gshape = (N, ) if gamma is None else tuple(gamma.shape)
    # custom_op rejects outputs that alias each other, so each unused output gets its own empty.
    dgamma = (grad * x_hat).sum((0, 2)).reshape(gshape) if need_dgamma else grad.new_empty((0, ))
    dbeta = grad.sum((0, 2)).reshape(gshape) if need_dbeta else grad.new_empty((0, ))
    return dx, dgamma, dbeta


@_layernorm_bwd.register_fake
def _(terms, mm_a, mm_w, x_terms, mean, rstd, gamma, dx_dtype, need_dgamma, need_dbeta):
    R0, R1 = mean.shape
    N = x_terms[0].shape[-1]
    gshape = (N, ) if gamma is None else tuple(gamma.shape)
    dgamma = mean.new_empty(gshape if need_dgamma else (0, ))
    dbeta = mean.new_empty(gshape if need_dbeta else (0, ))
    return mean.new_empty((R0, R1, N), dtype=dx_dtype), dgamma, dbeta


@SymbolicGridFn
def _grid(*args):
    return (args[-1]["NUM_PROGS"], 1, 1)


_template = TritonTemplate(
    name="tlx_sm90_layernorm_bwd",
    grid=_grid,
    source=load_template("sm90_layernorm_bwd", template_dir=_TEMPLATE_DIR),
)


def _heuristic_config(n: int, total_k: int) -> tuple[int, int, int]:
    """``(BM, num_warps, CTAs per SM)``, tuned offline on H100 over production LayerNorm-backward shapes."""
    if n > 128:
        return 32, 8, 1
    if total_k == 0:
        return 16, 2, 6
    # Every W stays in SMEM for the CTA's lifetime.
    return (32, 4, 2) if total_k <= 256 else (32, 8, 1)


def _kpad(k: int) -> int:
    return max(16, triton.next_power_of_2(k))


def _lower_layernorm_bwd(terms, mm_a, mm_w, x_terms, mean, rstd, gamma, dx_dtype, need_dgamma, need_dbeta):
    R0, R1 = mean.get_size()
    N = int(x_terms[0].get_size()[-1])
    shape = [R0, R1, N]
    device = mean.get_device()
    realize = ExternKernel.realize_input
    terms = [realize(expand(t, shape)) for t in terms]
    x_terms = [realize(expand(t, shape)) for t in x_terms]
    mm_a, mm_w = [realize(a) for a in mm_a], [realize(w) for w in mm_w]
    mean, rstd = realize(mean), realize(rstd)
    gshape = [N] if gamma is None else list(gamma.get_size())
    groups = 1 if len(gshape) == 1 else int(gshape[0])
    if gamma is not None:
        # The kernel reads gamma[g] as gamma + g * N.
        gamma = ExternKernel.require_contiguous(gamma)

    def accumulator(needed):
        if not needed:
            return empty_strided([0], None, dtype=torch.float32, device=device)
        buf = full(gshape, 0.0, dtype=torch.float32, device=device)
        buf.realize()
        return buf

    dgamma, dbeta = accumulator(need_dgamma), accumulator(need_dbeta)
    kps = [_kpad(int(a.get_size()[-1])) for a in mm_a]
    bm, num_warps, ctas_per_sm = _heuristic_config(N, sum(kps))
    kps += [16] * (4 - len(kps))
    mutated = [b for b, needed in ((dgamma, need_dgamma), (dbeta, need_dbeta)) if needed]
    inputs = [*terms, *mm_a, *mm_w, *x_terms, mean, rstd, *([gamma] if gamma is not None else []), *mutated]
    layout = FixedLayout(device, dx_dtype, shape, FlexibleLayout.contiguous_strides(shape))
    choices: list = []
    error = _template.maybe_append_choice(
        choices,
        input_nodes=inputs,
        layout=layout,
        mutated_inputs=mutated or None,
        NT=len(terms),
        NMM=len(mm_a),
        NX=len(x_terms),
        ROUND_X=config.emulate_precision_casts,
        HAS_GAMMA=gamma is not None,
        NEED_DGAMMA=need_dgamma,
        NEED_DBETA=need_dbeta,
        GROUPS=groups,
        NUM_PROGS=torch.cuda.get_device_properties(device).multi_processor_count * ctas_per_sm,
        BM=bm,
        BN=_kpad(N),
        KP0=kps[0],
        KP1=kps[1],
        KP2=kps[2],
        KP3=kps[3],
        num_stages=3,
        num_warps=num_warps,
    )
    if error is not None:
        raise error
    dx, _ = autotune_select_algorithm("tlx_layernorm_bwd", choices, inputs, layout)
    return dx, dgamma, dbeta


def _val(node):
    return node.meta.get("val") if isinstance(node, torch.fx.Node) else None


def _is(node, *targets):
    return isinstance(node, torch.fx.Node) and node.op == "call_function" and node.target in targets


def _hint(v):
    if isinstance(v, torch.SymInt):
        return v.node.hint if not v.node.is_constant() else int(v)
    return v


def _static(v):
    return isinstance(v, int) or (isinstance(v, torch.SymInt) and v.node.is_constant())


def _strip_to_f32(node):
    """Drop a single-use ``convert(t, f32)`` (possibly under a reshape) so the kernel loads ``t`` in its own dtype."""
    inner = node
    if _is(inner, aten.reshape.default, aten.view.default) and len(inner.users) == 1:
        inner = inner.args[0]
    if _is(inner, prims.convert_element_type.default) and inner.args[1] == torch.float32 and len(inner.users) == 1:
        return inner.args[0]
    return node


def _same_rows(ts, shape):
    """Whether a ``ts``-shaped tensor reshapes to ``shape`` with the same leading dim."""
    if len(ts) < 2 or ts[-1] != shape[-1] or not (ts[0] is shape[0] or ts[0] == shape[0]):
        return False
    return all(_static(d) for d in (*ts[1:], *shape[1:])) and math.prod(ts[1:]) == math.prod(shape[1:])


def _mm_of(node):
    """``(mm, a, w)`` if ``node`` is ``convert(reshape(mm(a, w)), f32)`` with single uses, else ``None``."""
    if not (_is(node, prims.convert_element_type.default) and node.args[1] == torch.float32):
        return None
    view = node.args[0]
    if not _is(view, aten.reshape.default, aten.view.default) or len(view.users) != 1:
        return None
    mm = view.args[0]
    if not _is(mm, aten.mm.default) or len(mm.users) != 1:
        return None
    a, w = mm.args
    av, wv = _val(a), _val(w)
    if _val(mm) is None or av is None or wv is None:
        return None
    k = wv.shape[0]
    if not _static(k) or int(k) > MAX_K or av.dtype not in (torch.float16, torch.bfloat16):
        return None
    return mm, a, w


def _add_leaves(root):
    """Leaves of the single-use add tree under ``root``."""
    leaves, stack = [], [root]
    while stack:
        node = stack.pop()
        # An add with ``alpha`` (a kwarg) stays a leaf.
        if _is(node, aten.add.Tensor) and not node.kwargs and (node is root or len(node.users) == 1) and all(
                isinstance(a, torch.fx.Node) for a in node.args):
            stack.extend(reversed(node.args))
        else:
            leaves.append(node)
    return leaves


@dataclasses.dataclass
class _Plan:
    shape: tuple  # the LayerNorm tensor shape
    rows: tuple  # (R0, R1)
    gamma: Optional[torch.fx.Node]
    groups: int
    terms: list
    mms: list  # (mm, a, w)
    x_terms: list
    dgamma: Optional[torch.fx.Node]
    dbeta: Optional[torch.fx.Node]
    dx_converts: list
    dx_dtype: torch.dtype


def _split_gamma(gxh, shape):
    """``(grad, gamma, group_dim)`` of ``gxh = grad * gamma``; ``group_dim`` is ``None`` for an ``[N]`` gamma."""
    if not _is(gxh, aten.mul.Tensor):
        return gxh, None, None
    for grad, gamma in (gxh.args, reversed(gxh.args)):
        gv, pv = _val(grad), _val(gamma)
        if gv is None or pv is None or tuple(gv.shape) != tuple(shape):
            continue
        ps = list(pv.shape)
        ps = [1] * (len(shape) - len(ps)) + ps
        if ps[-1] != shape[-1]:
            continue
        lead = [i for i, s in enumerate(ps[:-1]) if s != 1]
        if not lead:
            return grad, gamma, None
        if lead == [1] and ps[1] == shape[1]:
            return grad, gamma, 1
    return gxh, None, None


def _last_dim(dims, ndim) -> bool:
    if not isinstance(dims, (list, tuple)) or len(dims) != 1 or not isinstance(dims[0], int):
        return False
    return dims[0] % ndim == ndim - 1


def _plan(gxh, x_hat, rstd, anchor, sum_dims, n_consts) -> Optional[_Plan]:
    gv = _val(gxh)
    if gv is None:
        return None
    shape = tuple(gv.shape)
    if len(shape) < 2 or gv.dtype != torch.float32 or not all(_static(s) for s in shape[1:]):
        return None
    N = int(shape[-1])
    if N > MAX_N:
        return None
    # Only a last-dim LayerNorm: a multi-dim one also matches the core, with N over several dims.
    if not all(_last_dim(d, len(shape)) for d in sum_dims):
        return None
    if not all(isinstance(c, (int, float)) and c == N for c in n_consts):
        return None
    grad, gamma, gdim = _split_gamma(gxh, shape)
    R0, R1 = shape[0], math.prod(shape[1:-1])
    groups = 1 if gdim is None else int(shape[gdim])
    if (_hint(R0) or 0) * (_hint(R1) or 0) < MIN_ROWS:
        return None
    # x_hat = (xf - mean) * rstd
    if not (_is(x_hat, aten.mul.Tensor) and x_hat.args[1] is rstd and _is(x_hat.args[0], aten.sub.Tensor)):
        return None
    xf, mean = x_hat.args[0].args
    if any(_val(n) is None or _val(n).dtype != torch.float32 for n in (mean, rstd)):
        return None
    if any(tuple(_val(n).shape) != shape[:-1] + (1, ) for n in (mean, rstd)):
        return None
    xfv = _val(xf)
    if xfv is None or xfv.dtype != torch.float32 or tuple(xfv.shape) != shape:
        return None
    x = _strip_to_f32(xf)
    xv = _val(x)
    if xv is None or xv.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        return None
    x_terms = [x]
    # x + pos_emb recomputed for the backward: read both instead of materializing x.
    if x is not xf and _is(x, aten.add.Tensor) and not x.kwargs and len(x.users) == 1:
        if all(_val(a) is not None and _val(a).dtype == xv.dtype for a in x.args):
            x_terms = list(x.args)
    # dgamma = sum(grad * x_hat), dbeta = sum(grad) over every row dim except the group dim.
    row_dims = [d for d in range(len(shape) - 1) if d != gdim]
    dgamma = dbeta = None
    for user in grad.users:
        if _is(user, aten.mul.Tensor) and set(user.args) == {grad, x_hat}:
            sums = [u for u in user.users if _is(u, aten.sum.dim_IntList)]
            if len(user.users) == 1 and sums and sorted(d % len(shape) for d in sums[0].args[1]) == row_dims:
                dgamma = sums[0]
        elif _is(user, aten.sum.dim_IntList) and sorted(d % len(shape) for d in user.args[1]) == row_dims:
            dbeta = user
    for s in (dgamma, dbeta):
        if s is not None and (_val(s) is None or _val(s).dtype != torch.float32):
            return None
    terms, mms, w_bytes = [], [], 0
    bn = max(16, 1 << (N - 1).bit_length())
    for leaf in _add_leaves(grad):
        if _val(leaf) is None:
            return None
        mm = _mm_of(leaf) if len(mms) < MAX_MMS else None
        # The template reads a as [R0 * R1, K] and W as [K, N]; any other mm stays a tensor term.
        if mm is not None and tuple(_val(mm[0]).shape) == (R0 * R1, N):
            # The kernel holds W as a [KP, BN] tile.
            nbytes = _kpad(int(_val(mm[2]).shape[0])) * bn * 2
            if w_bytes + nbytes <= MAX_W_BYTES:
                mms.append(mm)
                w_bytes += nbytes
                continue
        terms.append(_strip_to_f32(leaf))
    if len(terms) > MAX_TERMS or not (terms or mms):
        return None
    for t in terms + x_terms:
        if _val(t) is None:
            return None
        ts = tuple(_val(t).shape)
        if ts == shape or _same_rows(ts, shape):
            continue
        # Broadcasts must keep the [R0 or 1, R1 or 1, N] structure.
        if len(ts) != len(shape) or ts[-1] != shape[-1] or ts[0] not in (1, shape[0]):
            return None
        if not (all(a == 1 for a in ts[1:-1]) or ts[1:-1] == shape[1:-1]):
            return None
    users = list(anchor.users)
    converts = [u for u in users if _is(u, prims.convert_element_type.default)]
    dx_dtype = torch.float32
    if converts and len(converts) == len(users) and len({u.args[1] for u in converts}) == 1:
        dx_dtype = converts[0].args[1]
    else:
        converts = []
    return _Plan(shape, (R0, R1), gamma, groups, terms, mms, x_terms, dgamma, dbeta, converts, dx_dtype)


def _eligible_device(node) -> bool:
    # TODO: gate on SMEM capacity with per-arch configs, and race the stock subgraph so a slower template falls back.
    v = _val(node)
    return (v is not None and v.device.type == "cuda" and not torch.version.hip
            and torch.cuda.get_device_capability(v.device) == (9, 0))


def _call(graph, target, args):
    """``graph.call_function`` with ``meta["val"]`` set: post-grad refreshes fake tensors only after every pass."""
    node = graph.call_function(target, args)
    vals = torch.fx.node.map_arg(args, _val)
    fake_mode = detect_fake_mode(torch.utils._pytree.tree_leaves(vals))
    if fake_mode is not None:
        with fake_mode:
            node.meta["val"] = target(*vals)
    return node


def _as_rows(graph, node, shape, rows):
    """``node`` (broadcastable to ``shape``, checked in ``_plan``) viewed as ``[R0 or 1, R1 or 1, N]``."""
    ts = tuple(_val(node).shape)
    if ts == shape or _same_rows(ts, shape):
        return _call(graph, aten.reshape.default, (node, [rows[0], rows[1], shape[-1]]))
    lead = 1 if ts[0] == 1 != shape[0] else rows[0]
    inner = 1 if ts[1:-1] != shape[1:-1] else rows[1]
    return _call(graph, aten.reshape.default, (node, [lead, inner, shape[-1]]))


def _rewrite(match, gxh, x_hat, rstd, n_div, n_mul, dims_a, dims_b):
    anchor = match.output_node()
    if config.triton.tlx_mode not in ("allow", "force") or not tlx_config.layernorm_bwd:
        return
    # The dgamma/dbeta fp32 atomics are not run-to-run deterministic.
    if torch.are_deterministic_algorithms_enabled() or config.deterministic:
        return
    if not _eligible_device(anchor):
        return
    plan = _plan(gxh, x_hat, rstd, anchor, (dims_a, dims_b), (n_div, n_mul))
    if plan is None:
        return
    graph = match.graph
    shape, rows, N = plan.shape, plan.rows, int(plan.shape[-1])
    mean = x_hat.args[0].args[1]
    with graph.inserting_before(anchor):
        terms = [_as_rows(graph, t, shape, rows) for t in plan.terms]
        mm_a = [_call(graph, aten.reshape.default, (a, [rows[0], rows[1], _val(a).shape[-1]])) for _, a, _ in plan.mms]
        mm_w = [w for _, _, w in plan.mms]
        x_terms = [_as_rows(graph, t, shape, rows) for t in plan.x_terms]
        stats = [_call(graph, aten.reshape.default, (s, [rows[0], rows[1]])) for s in (mean, rstd)]
        gamma = None
        if plan.gamma is not None:
            gamma = _call(graph, aten.reshape.default, (plan.gamma, [plan.groups, N] if plan.groups > 1 else [N]))
        fused = _call(graph, torch.ops.tlx.layernorm_bwd.default,
                      (terms, mm_a, mm_w, x_terms, stats[0], stats[1], gamma, plan.dx_dtype, plan.dgamma
                       is not None, plan.dbeta is not None))
        dx = _call(graph, aten.reshape.default, (_call(graph, operator.getitem, (fused, 0)), list(shape)))
        reds = {}
        for idx, red in ((1, plan.dgamma), (2, plan.dbeta)):
            if red is not None:
                out = _call(graph, operator.getitem, (fused, idx))
                reds[red] = _call(graph, aten.reshape.default, (out, list(_val(red).shape)))
    for old in plan.dx_converts or [anchor]:
        old.replace_all_uses_with(dx)
    for red, out in reds.items():
        red.replace_all_uses_with(out)
    from torch._inductor.pattern_matcher import stable_topological_sort

    stable_topological_sort(graph)
    graph.eliminate_dead_code()


def _add_source_to_cache_key() -> None:
    # TODO: replace the per-module hooks with one that keys every tlx_config knob and TLX .py/.jinja source.
    from torch._inductor.codecache import FxGraphHashDetails

    original_init = FxGraphHashDetails.__init__
    # The rewrite and its template change generated code but are not in the torch/triton keys.
    sources = (Path(__file__), _TEMPLATE_DIR / "sm90_layernorm_bwd.py.jinja")
    source_hash = hashlib.sha256(b"".join(p.read_bytes() for p in sources)).hexdigest()

    def init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        self.tlx_layernorm_bwd = (tlx_config.layernorm_bwd, source_hash)

    FxGraphHashDetails.__init__ = init


@functools.cache
def register_layernorm_bwd() -> None:
    """Register the post-grad rewrite once per process; matches are gated in ``_rewrite``."""
    if torch.version.hip or not tlx_config.layernorm_bwd:
        return
    from torch._inductor.fx_passes.post_grad import pass_patterns
    from torch._inductor.pattern_matcher import CallFunction, KeywordArg, register_graph_pattern

    gxh, x_hat = KeywordArg("gxh"), KeywordArg("x_hat")
    core = CallFunction(
        aten.mul.Tensor,
        CallFunction(aten.div.Tensor, KeywordArg("rstd"), KeywordArg("n_div")),
        CallFunction(
            aten.sub.Tensor,
            CallFunction(aten.sub.Tensor, CallFunction(aten.mul.Tensor, gxh, KeywordArg("n_mul")),
                         CallFunction(aten.sum.dim_IntList, gxh, KeywordArg("dims_a"), True)),
            CallFunction(
                aten.mul.Tensor, x_hat,
                CallFunction(aten.sum.dim_IntList, CallFunction(aten.mul.Tensor, gxh, x_hat), KeywordArg("dims_b"),
                             True)),
        ),
    )
    # The last of the three unnamed post-grad pattern passes, so stock patterns run first.
    register_graph_pattern(core, pass_dict=pass_patterns[2])(_rewrite)
    register_lowering(torch.ops.tlx.layernorm_bwd.default, type_promotion_kind=None)(_lower_layernorm_bwd)
    _add_source_to_cache_key()
