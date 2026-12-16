from __future__ import annotations

import math
from typing import NamedTuple

from ..._shape_suites import FocusRegistry, FocusSuite
from ._sm100.plan import DIMS


class MuseDecodeLayerShape(NamedTuple):
    """``rows`` decode rows of one Muse Spark Open layer of one TP4 rank (H = 8192, 32 q / 4 KV heads of 64, NVFP4
    expert-TP slices of 256 experts) with ``ctx`` tokens of context; ``full``: a whole-context layer (else a
    2048-token sliding window)."""
    rows: int
    ctx: int
    full: bool


SYNTHETIC: tuple[MuseDecodeLayerShape, ...] = (MuseDecodeLayerShape(1, 1024,
                                                                    False), MuseDecodeLayerShape(4, 1024, True))

# The served decode widths at an 8K context, both layer kinds.
SM100_1 = FocusSuite(name="sm100_1", op="muse_decode_monokernel",
                     shapes=tuple(MuseDecodeLayerShape(t, 8192, full) for t in (1, 2, 4, 8) for full in (False, True)))
SM100_ALL = FocusSuite(name="sm100_all", op="muse_decode_monokernel", includes=("sm100_1", ))

FOCUS_SUITES = (SM100_1, SM100_ALL)
DEFAULT_SUITES = {"sm100": ("sm100_all", )}
FOCUS = FocusRegistry("muse_decode_monokernel", FOCUS_SUITES, DEFAULT_SUITES)
CORRECTNESS_SHAPES = tuple(dict.fromkeys((*SYNTHETIC, *FOCUS.all_shapes())))

CONSTS = dict(qk_eps=1e-6, qk_scale=DIMS.head_dim**-0.5 * 1.4426950408889634, post_eps=1e-6, pre_eps=1e-6, fin_eps=1e-6,
              router_mult=1.0, route_eps=1e-15)


def label(shape: MuseDecodeLayerShape) -> str:
    kind = "full" if shape.full else "sliding"
    return f"(({shape.rows}, {DIMS.hidden}), {{'ctx': {shape.ctx}, 'layer': '{kind}'}})"


def weights(seed=0, device="cuda"):
    """Random weights of one rank's layer (``tlx.ops.muse_decode_monokernel_weights`` names): dense weights scaled to unit
    output variance, norm parameters near 1, valid NVFP4 bytes with E4M3 block scales in [0.5, 2]."""
    import torch

    g = torch.Generator(device=device).manual_seed(seed)
    d = DIMS

    def rand(*shape, scale=1.0, dtype=torch.bfloat16):
        return (torch.randn(*shape, generator=g, device=device) * scale).to(dtype).contiguous()

    def scales(*shape):
        return (0.5 + 1.5 * torch.rand(*shape, generator=g, device=device)).to(torch.float8_e4m3fn).contiguous()

    H, HP, E, I = d.hidden, d.pooled, d.experts, d.expert_inter
    w = dict(wqkv=rand(d.qkv_rows, H, scale=H**-0.5), wo=rand(H, d.q_width, scale=d.q_width**-0.5),
             wp=rand(d.pool_rows, H, scale=H**-0.5), wr=rand(E, H, scale=H**-0.5, dtype=torch.float32),
             rbias=rand(E, scale=0.01, dtype=torch.float32), wu=rand(d.unpool_rows, HP, scale=HP**-0.5))
    for k in ("a1", "b1", "a2", "b2"):
        w[k] = (0.7 + rand(H, scale=0.05, dtype=torch.float32)).contiguous()
    for k, n in (("pre1", H), ("postw2", H), ("nextw", H), ("pew", HP), ("postw", HP)):
        w[k] = (1.0 + rand(n, scale=0.1, dtype=torch.float32)).to(torch.bfloat16).contiguous()
    w["w13"] = torch.randint(0, 256, (E, 2 * I, HP // 2), generator=g, device=device, dtype=torch.uint8)
    w["s13"] = scales(E, 2 * I, HP // 16)
    w["w2"] = torch.randint(0, 256, (E, HP, I // 2), generator=g, device=device, dtype=torch.uint8)
    w["s2"] = scales(E, HP, I // 16)
    for k in ("g1a", "g1c", "g2a"):
        w[k] = torch.full((E, ), 1e-2, device=device, dtype=torch.float32)
    return w


def inputs(shape: MuseDecodeLayerShape, seed=0, device="cuda"):
    """Activations and attention metadata of ``shape``: ``(x, stream, meta)`` with shuffled pages, every row at the
    full context (``meta`` keys as ``tlx.ops.muse_decode_monokernel``'s keyword arguments)."""
    import torch

    g = torch.Generator(device=device).manual_seed(seed + 1)
    T, ctx, page, kvw = shape.rows, shape.ctx, DIMS.page, DIMS.kv_heads * DIMS.head_dim
    maxp = math.ceil(ctx / page)
    n_pages = T * maxp + 1
    pt = (torch.randperm(n_pages - 1, generator=torch.Generator().manual_seed(seed + 2)) + 1)[:T * maxp].view(T, maxp)
    pt = pt.to(torch.int32).to(device).contiguous()
    seq = torch.full((T, ), ctx, dtype=torch.int32, device=device)
    pos = (seq - 1).to(torch.int64)
    loc = (pt[torch.arange(T, device=device), pos // page].to(torch.int64) * page + pos % page).contiguous()
    inv = 1.0 / (500000.0**(torch.arange(0, DIMS.head_dim // 2, dtype=torch.float64) / (DIMS.head_dim // 2)))
    ang = torch.arange(max(ctx, 4096), dtype=torch.float64)[:, None] * inv[None, :]
    cos_sin = torch.cat([ang.cos(), ang.sin()], 1).float().to(device).contiguous()

    def rand(*s, scale=1.0, dtype=torch.bfloat16):
        return (torch.randn(*s, generator=g, device=device) * scale).to(dtype).contiguous()

    meta = dict(positions=pos, seq_lens=seq, cache_loc=loc, page_table=pt,
                k_cache=rand(n_pages * page, kvw, dtype=torch.float8_e4m3fn),
                v_cache=rand(n_pages * page, kvw, scale=0.5, dtype=torch.float8_e4m3fn), cos_sin=cos_sin)
    return rand(T, DIMS.hidden), rand(T, DIMS.hidden, scale=3.0, dtype=torch.float32), meta
