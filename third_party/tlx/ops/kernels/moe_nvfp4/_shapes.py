from __future__ import annotations

from typing import NamedTuple

from .._shape_suites import FocusRegistry, FocusSuite


class MoeNvfp4Shape(NamedTuple):
    """One expert-parallel rank of a routed NVFP4 MoE layer: ``tokens`` routed over ``num_experts`` experts, of which
    ``local_experts`` live on this rank starting at ``expert_start``; hidden size ``K``, intermediate size ``I``."""
    tokens: int
    K: int
    I: int
    local_experts: int
    num_experts: int
    topk: int
    expert_start: int


SYNTHETIC: tuple[MoeNvfp4Shape,
                 ...] = tuple(MoeNvfp4Shape(tokens, 1024, 512, 8, 32, 8, 8) for tokens in (1, 3, 40, 200))


def _ep4(tokens: int) -> MoeNvfp4Shape:
    # A 256-expert top-8 MoE with hidden = intermediate = 4096 at EP4: 64 local experts, rank 1.
    return MoeNvfp4Shape(tokens, 4096, 4096, 64, 256, 8, 64)


# Decode batches up to the op's limit of 2048 slots (256 tokens at top-8).
SM100_1 = FocusSuite(name="sm100_1", op="moe_nvfp4", shapes=tuple(_ep4(t) for t in (1, 2, 4, 8, 16, 32, 64, 128, 256)))
SM100_ALL = FocusSuite(name="sm100_all", op="moe_nvfp4", includes=("sm100_1", ))

FOCUS_SUITES = (SM100_1, SM100_ALL)
DEFAULT_SUITES = {"sm100": ("sm100_all", )}
FOCUS = FocusRegistry("moe_nvfp4", FOCUS_SUITES, DEFAULT_SUITES)
CORRECTNESS_SHAPES = tuple(dict.fromkeys((*SYNTHETIC, *FOCUS.all_shapes())))


def label(shape: MoeNvfp4Shape) -> str:
    return (f"(({shape.tokens}, {shape.K}), {{'dtype': 'nvfp4', 'I': '{shape.I}', "
            f"'E': '{shape.local_experts}/{shape.num_experts}', 'topk': '{shape.topk}'}})")


def flops(local_rows: int, K: int, I: int) -> int:
    """Gate/up and down GEMMs over the rows routed to this rank's experts (tile padding not counted)."""
    return 2 * local_rows * (2 * I * K + K * I)


def _random_nvfp4(shape, gen, device):
    """Random E2M1 codes packed two per byte, ``shape[-1]`` packed columns, and power-of-two E4M3 block scales from
    2**-3 to 2**2, one per 16 values."""
    import torch

    q = torch.randint(0, 256, shape, dtype=torch.uint8, device=device, generator=gen)
    exp = torch.randint(4, 10, (*shape[:-1], shape[-1] // 8), dtype=torch.uint8, device=device, generator=gen)
    return q, (exp << 3).view(torch.float8_e4m3fn)


def inputs(shape: MoeNvfp4Shape, seed: int = 0, device="cuda"):
    """Keyword arguments of ``tlx.ops.moe_nvfp4`` (FlashInfer's names): random NVFP4 weights in the
    TensorRT-LLM layout (random codes, so the layout's row permutations do not matter), random per-token NVFP4
    activations, each token routed to ``topk`` distinct experts drawn uniformly from all ``num_experts`` with
    normalized BF16 weights, packed as ``(id << 16) | weight``."""
    import torch

    gen = torch.Generator(device=device).manual_seed(seed)
    T, E, K, I = shape.tokens, shape.local_experts, shape.K, shape.I
    w13, w13_scale = _random_nvfp4((E, 2 * I, K // 2), gen, device)
    w2, w2_scale = _random_nvfp4((E, K, I // 2), gen, device)
    x, x_scale = _random_nvfp4((T, K // 2), gen, device)
    ids = torch.rand(T, shape.num_experts, device=device, generator=gen).argsort(dim=1)[:, :shape.topk]
    weights = torch.rand(T, shape.topk, device=device, generator=gen)
    weights = (weights / weights.sum(dim=1, keepdim=True)).to(torch.bfloat16)
    packed = (ids.to(torch.int32) << 16) | (weights.view(torch.int16).to(torch.int32) & 0xFFFF)
    alpha = lambda: torch.rand(E, device=device, generator=gen) * 2**-12 + 2**-13  # noqa: E731
    return dict(
        topk_ids=packed,
        hidden_states=x,
        hidden_states_scale=x_scale,
        per_token_scale=torch.rand(T, device=device, generator=gen) * 2**-10,
        gemm1_weights=w13,
        gemm1_weights_scale=w13_scale,
        gemm2_weights=w2,
        gemm2_weights_scale=w2_scale,
        output1_scale_scalar=alpha(),
        output1_scale_gate_scalar=alpha(),
        output2_scale_scalar=alpha(),
        num_experts=shape.num_experts,
        top_k=shape.topk,
        intermediate_size=I,
        local_expert_offset=shape.expert_start,
        local_num_experts=E,
        routed_scaling_factor=1.0,
        routing_method_type=1,
        do_finalize=False,
    )
