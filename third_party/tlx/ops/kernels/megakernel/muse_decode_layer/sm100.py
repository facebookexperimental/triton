"""sm100 backend for the Muse Spark Open decode layer (one TP4 rank, one persistent launch per layer): input
validation, ``prepare_weights``, ``Workspace`` and ``launch``. The kernel and its host internals are in the private
package ``_sm100``."""

from __future__ import annotations

import torch

from ...._catalog import InvalidInput
from ._sm100 import plan as _plan
from ._sm100._runner import LayerWeights, Workspace, _compiled, _kv_descriptors, _launch_compiled, num_sms
from ._sm100.layout import MIN_GRID, NUM_WARPS, WINDOW
from ._sm100.plan import DIMS

__all__ = ["Workspace", "launch", "prepare_weights"]


# Every per-rank weight of a layer: name -> (shape, dtype). Expert weights are this rank's intermediate slice of every
# expert in the TensorRT-LLM NVFP4 layout (as ``moe_nvfp4`` reads them in place): ``w13`` [E, 2I, K/2] E2M1 pairs,
# ``s13`` [E, 2I, K/16] E4M3 (128x4-swizzled), ``w2`` [E, H_pooled, I/2], ``s2`` [E, H_pooled, I/16].
def _weight_specs():
    d, f32, bf16, u8, e4m3 = DIMS, torch.float32, torch.bfloat16, torch.uint8, torch.float8_e4m3fn
    i, e = d.expert_inter, d.experts
    specs = dict(wqkv=((d.qkv_rows, d.hidden), bf16), wo=((d.hidden, d.q_width), bf16),
                 wp=((d.pool_rows, d.hidden), bf16), wr=((e, d.hidden), f32), rbias=((e, ), f32),
                 wu=((d.unpool_rows, d.pooled), bf16), w13=((e, 2 * i, d.pooled // 2), u8),
                 s13=((e, 2 * i, d.pooled // 16), e4m3), w2=((e, d.pooled, i // 2), u8),
                 s2=((e, d.pooled, i // 16), e4m3), g1a=((e, ), f32), g1c=((e, ), f32), g2a=((e, ), f32))
    for k in ("a1", "b1", "a2", "b2"):
        specs[k] = ((d.hidden, ), f32)
    for k in ("pre1", "postw2", "nextw"):
        specs[k] = ((d.hidden, ), bf16)
    for k in ("pew", "postw"):
        specs[k] = ((d.pooled, ), bf16)
    return specs


CONSTS = ("qk_eps", "qk_scale", "post_eps", "pre_eps", "fin_eps", "router_mult", "route_eps")


def _check_tensor(name, t, shape, dtype, device):
    if not isinstance(t, torch.Tensor) or tuple(t.shape) != tuple(shape) or t.dtype != dtype:
        got = (tuple(t.shape), t.dtype) if isinstance(t, torch.Tensor) else type(t).__name__
        raise InvalidInput(f"muse_decode_layer: {name} must be {dtype} of shape {tuple(shape)}; got {got}")
    if t.device != device or not t.is_contiguous() or t.data_ptr() % 16:
        raise InvalidInput(f"muse_decode_layer: {name} must be contiguous, 16-byte aligned and on {device}")
    if t.requires_grad and torch.is_grad_enabled():
        raise InvalidInput(f"muse_decode_layer: {name} requires grad; the op is forward only")


def prepare_weights(weights, consts, full, device):
    """Validate one layer's weights (``weights``: name -> tensor, see ``_weight_specs``; each contiguous, 16-byte
    aligned, on ``device``), its scalar constants (``consts``: the ``CONSTS`` names) and its kind (``full``: a
    whole-context NoPE layer, else a sliding-window RoPE layer), and build the TMA descriptors once."""
    device = torch.device(device)
    tensors = {}
    for name, (shape, dtype) in _weight_specs().items():
        if name not in weights:
            raise InvalidInput(f"muse_decode_layer: weight {name!r} is missing")
        _check_tensor(name, weights[name], shape, dtype, device)
        tensors[name] = weights[name]
    missing = [k for k in CONSTS if k not in consts]
    if missing:
        raise InvalidInput(f"muse_decode_layer: constants {missing} are missing")
    return LayerWeights(tensors, {k: float(consts[k]) for k in CONSTS}, bool(full), device)


def _check_meta(meta, T, device):
    """The attention metadata of a launch: positions (int64, RoPE row of each decode row), seq (int32 context length
    including the new token), loc (int64 cache slot of the new token), pt (int32 page table [rows, pages], unit
    stride), the FP8 K / V caches ([slots, kv_heads * head_dim], 16-byte aligned for TMA) and the RoPE table (fp32
    [positions, head_dim])."""
    for k in ("pos", "seq", "loc", "pt", "k_cache", "v_cache", "cos_sin"):
        if not isinstance(meta.get(k), torch.Tensor):
            raise InvalidInput(f"muse_decode_layer: meta[{k!r}] must be a tensor")
        if meta[k].device != device:
            raise InvalidInput(f"muse_decode_layer: meta[{k!r}] must be on {device}")
    for k, dt in (("pos", torch.int64), ("seq", torch.int32), ("loc", torch.int64)):
        v = meta[k]
        if v.dtype != dt or v.dim() != 1 or v.shape[0] < T or not v.is_contiguous():
            raise InvalidInput(f"muse_decode_layer: meta[{k!r}] must be a contiguous {dt} vector of >= {T} entries")
    pt = meta["pt"]
    if pt.dtype != torch.int32 or pt.dim() != 2 or pt.shape[0] < T or pt.stride(1) != 1:
        raise InvalidInput("muse_decode_layer: meta['pt'] must be an int32 [rows, pages] page table with unit stride")
    kvw = DIMS.kv_heads * DIMS.head_dim
    for k in ("k_cache", "v_cache"):
        c = meta[k]
        if (c.dtype != torch.float8_e4m3fn or c.dim() != 2 or c.shape[1] != kvw or not c.is_contiguous()
                or c.shape[0] < DIMS.page or c.data_ptr() % 16):
            raise InvalidInput(f"muse_decode_layer: meta[{k!r}] must be a contiguous, 16-byte aligned FP8 E4M3 "
                               f"[slots >= {DIMS.page}, {kvw}] cache")
    cs = meta["cos_sin"]
    if cs.dtype != torch.float32 or cs.dim() != 2 or cs.shape[1] != DIMS.head_dim or not cs.is_contiguous():
        raise InvalidInput(f"muse_decode_layer: meta['cos_sin'] must be a contiguous fp32 [positions, {DIMS.head_dim}]"
                           " table")


def launch(x_in, stream_in, x_out, stream_out, meta, lw, ws, layer, *, grid=None, _test=None):
    """One decode layer of this rank: ``x_out`` (BF16 [T, H], the next layer's normalized attention input) and
    ``stream_out`` (fp32 [T, H], the new residual stream) from ``x_in`` (BF16 [T, H], this layer's normalized attention
    input) and ``stream_in`` (fp32 [T, H]); writes this step's K / V rows into the caches in ``meta``.

    ``lw``: ``prepare_weights`` of this layer; ``ws``: the rank's ``Workspace``; ``layer``: the layer index (it selects
    the push plane parity; consecutive launches may share a parity). ``meta``: see ``_check_meta``. T is 1, 2, 4 or 8;
    every tensor is contiguous, 16-byte aligned and on the workspace's device; outputs do not overlap inputs. The grid
    is the device's SM count (at least ``MIN_GRID``; ``grid`` overrides it for tests), one CTA per SM, all resident:
    nothing else may hold an SM for the whole launch. Every rank makes the same sequence of launches. Raises after
    ``ws.error()`` returned non-zero, until ``ws.reset()``. ``_test``: test hooks (``dict(dly_gate=us, dly_h1=us,
    fault=1..5)``: delay the gate tiles or the H1 reset; plant one of the faults listed in the kernel)."""
    dev = ws.device
    if ws._needs_reset:
        raise InvalidInput("muse_decode_layer: the workspace reported an error; call reset() (collective) first")
    if not isinstance(lw, LayerWeights) or lw.device != dev:
        raise InvalidInput(f"muse_decode_layer: weights must come from prepare_weights on {dev}")
    if not isinstance(x_in, torch.Tensor) or x_in.dim() != 2:
        raise InvalidInput("muse_decode_layer: x_in must be a BF16 [T, H] tensor")
    T = x_in.shape[0]
    if T not in _plan.WIDTHS:
        raise InvalidInput(f"muse_decode_layer: T = {T} decode rows; supported: {_plan.WIDTHS}")
    for name, t, dt in (("x_in", x_in, torch.bfloat16), ("stream_in", stream_in, torch.float32),
                        ("x_out", x_out, torch.bfloat16), ("stream_out", stream_out, torch.float32)):
        _check_tensor(name, t, (T, DIMS.hidden), dt, dev)
    for o in (x_out, stream_out):
        for i in (x_in, stream_in):
            if torch._C._overlaps(o, i):
                raise InvalidInput("muse_decode_layer: outputs must not overlap the inputs")
    if not (isinstance(layer, int) and 0 <= layer < 2**31):
        raise InvalidInput(f"muse_decode_layer: layer {layer!r} must be a non-negative int")
    _check_meta(meta, T, dev)
    sms = num_sms(dev.index)
    G = sms if grid is None else grid
    if not MIN_GRID.value <= G <= sms:
        raise InvalidInput(f"muse_decode_layer: grid {G} must be in [{MIN_GRID.value}, {sms}] (the stage plan needs "
                           f"{MIN_GRID.value} CTAs, one per SM)")
    test = dict(_test or {})
    hooks = dict(DLY_GATE=int(test.pop("dly_gate", 0)), DLY_H1=int(test.pop("dly_h1", 0)),
                 FAULT=int(test.pop("fault", 0)))
    if test:
        raise InvalidInput(f"muse_decode_layer: unknown test hooks {sorted(test)}")
    plan = _plan.plan_for("sm100", ws.world, T)
    w, c = lw.tensors, lw.consts
    args = (x_in, stream_in, x_out, stream_out, meta["pos"], meta["seq"], meta["loc"], meta["pt"], meta["pt"].stride(0),
            meta["k_cache"], meta["v_cache"], meta["cos_sin"], *_kv_descriptors(meta["k_cache"], meta["v_cache"]),
            *lw.dense[:4], w["rbias"], lw.dense[4], w["a1"], w["b1"], w["pre1"], w["pew"], w["postw"], w["postw2"],
            w["a2"], w["b2"], w["nextw"], *lw.experts, w["g1a"], w["g1c"], w["g2a"], *ws.scratch_args(), ws.rank, layer,
            *(c[k] for k in CONSTS))
    kwargs = dict(T=T, W=ws.world, G=G, ROPE=not lw.full, WIN=0 if lw.full else WINDOW, LOOP=ws.single_gpu,
                  **plan.constexprs(), TMO=ws.timeout_ns, **hooks, num_warps=NUM_WARPS, num_stages=1,
                  enable_fp_fusion=False)
    # Triton specializes on pointer alignment and on integer divisibility: every other tensor is checked to be 16-byte
    # aligned and the descriptors' block shapes and dtypes are fixed, so only these vary between launches.
    spec = (tuple(meta[k].data_ptr() % 16 == 0 for k in ("pos", "seq", "loc", "pt", "cos_sin")),
            meta["pt"].stride(0) == 1, meta["pt"].stride(0) % 16 == 0)
    with torch.cuda.device(dev):
        k, tail = _compiled(args, kwargs, G, dev, spec)
        _launch_compiled(k, G, args + tail)
        return k
