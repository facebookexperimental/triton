"""Lower ``scaled_dot_product_attention`` to ``tlx.ops.flash_attn_window`` where that kernel is legal and faster.

Three things a stock kernel cannot use are read off the graph: K/V heads that were only expanded to Q's head count, a
mask that is a sliding window, and an output that is wanted rows first ([B, T, H, D]), as the output projection reads it.
A mask is recognized by its values: one that depends on no graph input is computed here and compared with a window.
"""

from __future__ import annotations

import functools
import logging
import math
import operator
from collections.abc import Callable

import torch
from torch._inductor import config
from torch._inductor.ir import ExternKernel, TensorBox
from torch._inductor.lowering import register_lowering
from torch._inductor.virtualized import V
from torch._subclasses.fake_tensor import unset_fake_temporarily

from .. import tlx_config
from .layernorm_bwd import _call, _static, _val
from .next_autofuse import _PythonCall, dense_layout, run_before_post_grad

aten = torch.ops.aten
logger: logging.Logger = logging.getLogger(__name__)

_FLASH = aten._scaled_dot_product_flash_attention.default
_EFFICIENT = aten._scaled_dot_product_efficient_attention.default
_VIEWS = (aten.view.default, aten._unsafe_view.default, aten.reshape.default)


@functools.cache
def _kernel(device: torch.device) -> Callable[..., torch.Tensor]:
    """The kernel without the public op's checks, 15 us of host time per call; ``_wins`` made them."""
    from triton.tlx.ops import impl_for

    return impl_for("flash_attn_window", device=device)[0]


def run_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, window: int, scale: float | None,
                  rows_first: bool) -> torch.Tensor:
    kernel = _kernel(q.device)
    # Inductor can make a different dimension contiguous after the FX match.
    if q.stride(-1) != 1 or k.stride(-1) != 1 or v.stride(-1) != 1:
        q, k, v = (x.contiguous() if x.stride(-1) != 1 else x for x in (q, k, v))
    if not rows_first:
        return kernel(q, k, v, window, scale)
    out = torch.empty(q.shape[0], q.shape[2], q.shape[1], q.shape[3], dtype=q.dtype, device=q.device)
    kernel(q, k, v, window, scale, out.transpose(1, 2))
    return out


@torch.library.custom_op("tlx::causal_attention", mutates_args=())
def _causal_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, window: int, scale: float | None,
                      rows_first: bool) -> torch.Tensor:
    return run_attention(q, k, v, window, scale, rows_first)


@_causal_attention.register_fake
def _(q, k, v, window, scale, rows_first):
    return q.new_empty(q.shape[0], q.shape[2], q.shape[1], q.shape[3]) if rows_first else q.new_empty(q.shape)


def _lower(q, k, v, window, scale, rows_first):
    inputs = [ExternKernel.require_stride1(ExternKernel.realize_input(x)) for x in (q, k, v)]
    out = V.graph.current_node.meta["val"]
    layout = dense_layout(q.get_device(), q.get_dtype(), out.shape)
    return TensorBox.create(
        _PythonCall("run_attention", lambda refs: f"{', '.join(refs)}, {window!r}, {scale!r}, {rows_first!r}", layout,
                    inputs, module=__name__))


# ---------------------------------------------------------------------------
# What the graph says.


def _static_shape(node: torch.fx.Node) -> bool:
    return all(map(_static, _val(node).shape))


def _unexpanded(node: torch.fx.Node) -> torch.fx.Node:
    """[B, HK, T, D] behind the usual ``x[:, :, None].expand(...).reshape(B, H, T, D)``, or ``node``."""
    wide = node.args[0] if node.target in _VIEWS else node
    if wide.target is aten.clone.default:
        wide = wide.args[0]
    if wide.target is not aten.expand.default:
        return node
    one = wide.args[0]
    shape, wide = _val(one).shape, _val(wide).shape
    if len(shape) != 5 or shape[2] != 1 or (*wide[:2], *wide[3:]) != (*shape[:2], *shape[3:]):
        return node
    b, h, _, t, d = shape
    if _val(node).shape != (b, h * wide[2], t, d) or one.target not in (aten.unsqueeze.default, *_VIEWS):
        return node
    return one.args[0] if _val(one.args[0]).shape == (b, h, t, d) else node


def _constant(node: torch.fx.Node) -> torch.Tensor | None:
    """The value of a node that depends on no input of the graph."""
    # Never execute an arbitrary graph during compilation. A random mask is input-free too.
    allowed = {
        aten.arange.default, aten.arange.start, aten.arange.start_step, aten.unsqueeze.default, aten.slice.Tensor,
        aten.sub.Tensor, aten.ge.Scalar, aten.le.Scalar, aten.gt.Scalar, aten.lt.Scalar, aten.bitwise_and.Tensor,
        aten.logical_and.default, aten.logical_not.default, aten.where.self, aten.full.default, aten.full_like.default,
        aten.scalar_tensor.default, aten.expand.default, aten._to_copy.default, torch.ops.prims.iota.default,
        torch.ops.prims.convert_element_type.default, *_VIEWS
    }
    order, todo, seen = [], [(node, False)], set()
    while todo:
        n, done = todo.pop()
        if done:
            order.append(n)
        elif n not in seen:
            seen.add(n)
            if n.op != "call_function" or n.target not in allowed or not isinstance(
                    _val(n), torch.Tensor) or not _static_shape(n):
                return None
            todo.append((n, True))
            todo.extend((a, False) for a in n.all_input_nodes)
    env: dict[torch.fx.Node, torch.Tensor] = {}
    with unset_fake_temporarily(), torch.no_grad():
        for n in order:
            args, kwargs = torch.fx.map_arg((n.args, dict(n.kwargs)), env.__getitem__)
            env[n] = n.target(*args, **kwargs)
    return env[node]


def _window(mask: torch.Tensor) -> int | None:
    """w if row i of every matrix of ``mask`` admits exactly the keys i-w+1 .. i, and adds nothing to them."""
    if mask.dim() < 2 or mask.numel() == 0:
        return None
    if any(size > 1 and stride for size, stride in zip(mask.shape[:-2], mask.stride()[:-2])):
        return None
    mask = mask[(0, ) * (mask.dim() - 2)]
    if mask.shape[0] != mask.shape[1]:
        return None
    if mask.dtype != torch.bool:
        if not ((mask == 0) | (mask == float("-inf"))).all():
            return None
        mask = mask == 0
    w, i = int(mask[-1].sum()), torch.arange(mask.shape[0], device=mask.device)
    if not w:  # The kernel's zero means full causal, not an empty set of keys.
        return None
    for rows in i.split(1024):
        ago = rows[:, None] - i
        if not torch.equal(mask[rows], (ago >= 0) & (ago < w)):
            return None
    return w


def _match(node: torch.fx.Node, windows: dict[torch.fx.Node, int | None]) -> tuple | None:
    """(q, k, v, window, scale) of a call the kernel can take."""
    names = [a.name for a in node.target._schema.arguments]
    args = {**dict(zip(names, node.args)), **node.kwargs}
    if args.get("dropout_p", 0.0) != 0.0 or any(u.target is not operator.getitem or u.args[1] != 0 for u in node.users):
        return None
    q, k, v = args["query"], args["key"], args["value"]
    x = _val(q)
    if x.dim() != 4 or x.device.type != "cuda" or not all(map(_static_shape, (q, k, v))):
        return None
    mask, causal = args.get("attn_bias"), args.get("is_causal", False)
    if (mask is None) != causal:
        return None
    scale = args.get("scale")
    if scale is not None and (not isinstance(scale, (float, int)) or not 0 < scale < math.inf):
        return None
    if _val(k).shape != _val(v).shape or any(_val(t).dtype != x.dtype or _val(t).device != x.device for t in (k, v)):
        return None
    if mask is not None and _val(mask).shape[-2:] != (x.shape[2], x.shape[2]):
        return None
    if mask is not None and mask not in windows:
        try:
            value = _constant(mask)
            windows[mask] = None if value is None else _window(value)
        except torch.OutOfMemoryError:
            windows[mask] = None
    window = 0 if mask is None else windows[mask]
    if window is None or _val(k).shape[2] != x.shape[2]:
        return None
    narrow = _unexpanded(k), _unexpanded(v)
    if _val(narrow[0]).shape == _val(narrow[1]).shape:
        k, v = narrow
    return q, k, v, window if window < x.shape[2] else 0, scale


@functools.lru_cache(maxsize=None)
def _wins(target: torch._ops.OpOverload, q: tuple, k: tuple, dtype: torch.dtype, window: int) -> bool:
    try:
        return _race(target, q, k, dtype, window)
    except torch.OutOfMemoryError:
        logger.info("attention %s stays with ATen: no memory to time it", q)
        return False


def _race(target: torch._ops.OpOverload, q: tuple, k: tuple, dtype: torch.dtype, window: int) -> bool:
    """Time both on random inputs of these sizes."""
    from triton.tlx.ops import flash_attn_window, InvalidInput, UnsupportedOp

    from .next_autofuse import cost_ms
    with unset_fake_temporarily(), torch.no_grad():
        xs = [torch.randn(s, dtype=dtype, device="cuda") for s in (q, k, k)]
        try:
            flash_attn_window(*xs, window)
        except (InvalidInput, UnsupportedOp) as error:
            logger.info("attention %s stays with ATen: %s", q, error)
            return False
        wide = [xs[0], *(x.repeat_interleave(q[1] // k[1], 1) for x in xs[1:])]
        if target is _FLASH:
            stock = functools.partial(target, *wide, 0.0, True)
        else:
            i = torch.arange(q[2], device="cuda")
            ago = i[:, None] - i
            mask = torch.where((ago >= 0) & (ago < (window or q[2])), 0.0, float("-inf")).to(dtype)
            stock = functools.partial(target, *wide, mask.expand(q[0], q[1], -1, -1), False)
        rounds = [(cost_ms(lambda: run_attention(*xs, window, None, True)), cost_ms(stock)) for _ in range(3)]
    ours, theirs = (sorted(times)[1] for times in zip(*rounds))
    logger.info("attention q=%s k=%s window=%d: tlx.ops %.4f ms, ATen %.4f ms", q, k, window, ours, theirs)
    return ours < 0.98 * theirs


def _rows_first(out: torch.fx.Node) -> torch.fx.Node | None:
    """The contiguous [B, T, H, D] form of ``out`` if that is all the graph reads."""
    users = list(out.users)
    if len(users) != 1 or users[0].target not in (aten.permute.default, aten.transpose.int):
        return None
    n = users[0]
    if n.target is aten.permute.default and list(n.args[1]) != [0, 2, 1, 3]:
        return None
    if n.target is aten.transpose.int and {d % 4 for d in n.args[1:]} != {1, 2}:
        return None
    follow = list(n.users)
    if len(follow) == 1 and follow[0].target is aten.clone.default:
        return follow[0]
    return n


def lower_attention(graph: torch.fx.Graph) -> int:
    """Swap the attention calls of ``graph`` that ``tlx.ops`` runs faster; their number."""
    count, windows = 0, {}
    for node in list(graph.nodes):
        if node.target not in (_FLASH, _EFFICIENT):
            continue
        found = _match(node, windows)
        if found is None:
            continue
        q, k, v, window, scale = found
        if not _wins(node.target, tuple(_val(q).shape), tuple(_val(k).shape), _val(q).dtype, window):
            continue
        for out in list(node.users):
            rows = _rows_first(out)
            old = out if rows is None else rows
            with graph.inserting_before(node):
                new = _call(graph, torch.ops.tlx.causal_attention.default, (q, k, v, window, scale, rows is not None))
            old.replace_all_uses_with(new)
        count += 1
    if count:
        graph.eliminate_dead_code()
        logger.info("TorchTLX Next: %d attention calls run on tlx.ops", count)
    return count


def _pass(graph: torch.fx.Graph) -> None:
    if tlx_config.next_attention and config.triton.tlx_mode in ("allow", "force"):
        lower_attention(graph)


@functools.cache
def register_next_attention() -> None:
    """Once per process; ``_pass`` gates it."""
    run_before_post_grad(_pass, __file__, lambda: (tlx_config.next_attention, ))
    register_lowering(torch.ops.tlx.causal_attention.default, type_promotion_kind=None)(_lower)
