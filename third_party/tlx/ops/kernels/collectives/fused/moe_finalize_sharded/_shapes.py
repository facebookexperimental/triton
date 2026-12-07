from __future__ import annotations

from typing import NamedTuple

from ...._shape_suites import FocusRegistry, FocusSuite


class MoeFinalizeShardedShape(NamedTuple):
    """``tokens`` tokens routed to ``topk`` experts; each of the ranks holds ``H / world`` columns of every slot row."""
    tokens: int
    H: int
    topk: int


SYNTHETIC: tuple[MoeFinalizeShardedShape, ...] = (
    MoeFinalizeShardedShape(1, 4096, 8),
    MoeFinalizeShardedShape(3, 8192, 4),
    MoeFinalizeShardedShape(5, 4096, 16),
)

# Decode batches of a TP8 Muse Spark Open server with tensor-parallel experts: hidden 4096 between the pooler and the
# unpooler, top 8 of 256 experts, 1 to 64 requests.
GFX950_1 = FocusSuite(name="gfx950_1", op="moe_finalize_sharded",
                      shapes=tuple(MoeFinalizeShardedShape(t, 4096, 8) for t in (1, 2, 4, 8, 16, 32, 64)))
GFX950_ALL = FocusSuite(name="gfx950_all", op="moe_finalize_sharded", includes=("gfx950_1", ))

FOCUS_SUITES = (GFX950_1, GFX950_ALL)
DEFAULT_SUITES = {"gfx950": ("gfx950_all", )}
FOCUS = FocusRegistry("moe_finalize_sharded", FOCUS_SUITES, DEFAULT_SUITES)
CORRECTNESS_SHAPES = tuple(dict.fromkeys((*SYNTHETIC, *FOCUS.all_shapes())))


def label(shape: MoeFinalizeShardedShape) -> str:
    return f"(({shape.tokens}, {shape.H}), {{'topk': '{shape.topk}'}})"


def full_inputs(shape: MoeFinalizeShardedShape, seed: int = 0, device="cuda"):
    """The full slot rows, routing weights and norm weight, identical on every rank."""
    import torch

    g = torch.Generator().manual_seed(1000 * shape.tokens + shape.topk + seed)
    slots = (torch.randn(shape.tokens * shape.topk, shape.H, generator=g) * 2.0).to(torch.bfloat16)
    weights = torch.rand(shape.tokens, shape.topk, generator=g)
    norm_weight = (torch.randn(shape.H, generator=g) * 0.1).to(torch.bfloat16)
    return slots.to(device), weights.to(device), norm_weight.to(device)


def shard(slots, rank: int, world: int):
    C = slots.shape[1] // world
    return slots[:, rank * C:(rank + 1) * C].contiguous()


def reference(slots, weights, norm_weight, eps=1e-6, gain_center=0.0, magnitude=False, accumulate="bf16"):
    """``moe_finalize`` (input scale, every slot contributing) of the full slot rows, in FP32 with the op's roundings
    (with ``accumulate="fp32"``, the weighted slot sum in FP32, rounded once). With ``magnitude`` also the sum over the
    slots of the magnitudes of the terms, the scale of a reordering error."""
    import torch

    T, K = weights.shape
    x = slots.float().view(T, K, -1)
    w = (norm_weight.float() + gain_center).to(torch.bfloat16).float()
    n = (x * w).to(torch.bfloat16).float()
    scale = torch.rsqrt(n.pow(2).mean(-1, keepdim=True) + eps)
    if accumulate == "fp32":
        contrib = n * (scale * weights[..., None])
    else:
        contrib = ((n * scale).to(torch.bfloat16).float() * weights[..., None]).to(torch.bfloat16).float()
    out = torch.zeros(T, x.shape[-1], device=slots.device)
    for k in range(K):
        out = out + contrib[:, k]
    if magnitude:
        return out.to(torch.bfloat16), contrib.abs().sum(1)
    return out.to(torch.bfloat16)
