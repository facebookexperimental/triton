"""Workloads for ``tlx.ops.flash_attn_varlen_backward``.

The gfx950 backward picks several of its routes from a workload's exact batch, head counts and token maxima, so a
shape names its totals and maxima and the rule that builds its per-sequence lengths, rather than a length range.
"""

from __future__ import annotations

import itertools
from typing import NamedTuple

from .._shape_suites import FocusRegistry, FocusSuite

#: #3775's prefix workloads draw each sequence's cached prefix and its extension from [1, 12331 // 2) with seed 42,
#: as ``test_tlx_amd_fa_bwd_gfx950.py::_make_seeded_extend_attention_lengths(batch, 12331, 42)`` does.
_PREFIX_CONTEXT = 12331
_PREFIX_SEED = 42


class FlashAttentionVarlenBackwardShape(NamedTuple):
    """``batch`` packed sequences with ``total_q`` query and ``total_kv`` key/value tokens.

    The longest sequence has ``max_q`` query and ``max_kv`` key/value tokens. ``lengths`` names the rule that builds
    the per-sequence lengths (see :func:`lengths`); every rule must reproduce the totals and maxima.
    """

    batch: int
    total_q: int
    total_kv: int
    max_q: int
    max_kv: int
    q_heads: int
    kv_heads: int
    head_dim: int
    causal: bool
    lengths: str
    dtype: str


SYNTHETIC: tuple[FlashAttentionVarlenBackwardShape, ...] = (
    FlashAttentionVarlenBackwardShape(3, 600, 600, 300, 300, 4, 4, 128, False, "balanced", "bf16"),
    FlashAttentionVarlenBackwardShape(3, 600, 600, 300, 300, 4, 4, 128, True, "balanced", "bf16"),
    FlashAttentionVarlenBackwardShape(3, 600, 1200, 300, 600, 12, 4, 128, False, "balanced", "bf16"),
)

# Packed backward workloads of #3775 that the TLX PyTorch provider admits on gfx950 (FP32 dQ): the two batch-19
# prefix GQA batches, with 12/4 and 64/8 heads, which regressed in raikonenfnu/tlx_triton#31 and are fixed in #6329,
# and one of the five batch-768 MHA batches with TritonBench's balanced offsets, for the provider's other route. Both
# length rules reproduce the offsets the provider fingerprints. The other four MHA batches run the same kernels and,
# like this one, vary 5-6% within a run on MI350. #3775's varied GQA batches are left out: the generator of their
# offsets is not in the tree.
GFX950_1 = FocusSuite(
    name="gfx950_1",
    op="flash_attn_varlen_backward",
    shapes=(
        FlashAttentionVarlenBackwardShape(19, 50754, 100696, 5662, 10414, 12, 4, 128, False, "prefix", "bf16"),
        FlashAttentionVarlenBackwardShape(19, 50754, 100696, 5662, 10414, 64, 8, 128, False, "prefix", "bf16"),
        FlashAttentionVarlenBackwardShape(768, 62780, 946279, 300, 3200, 4, 4, 128, False, "balanced", "bf16"),
    ),
)
FOCUS_SUITES = (GFX950_1, )
DEFAULT_SUITES = {"gfx950": ("gfx950_1", )}
FOCUS = FocusRegistry("flash_attn_varlen_backward", FOCUS_SUITES, DEFAULT_SUITES)
CORRECTNESS_SHAPES = tuple(dict.fromkeys((*SYNTHETIC, *FOCUS.all_shapes())))


def _balanced(batch, total, longest) -> list[int]:
    """One sequence of ``longest`` tokens, and the rest of ``total`` split as evenly as the batch allows."""
    if batch == 1:
        return [total]
    base, extra = divmod(total - longest, batch - 1)
    return [longest] + [base + (i < extra) for i in range(batch - 1)]


def _prefix(batch) -> tuple[list[int], list[int]]:
    """Query lengths are each sequence's extension; key/value lengths add its cached prefix."""
    import torch

    generator = torch.Generator().manual_seed(_PREFIX_SEED)
    prefix = torch.randint(1, _PREFIX_CONTEXT // 2, (batch, ), generator=generator)
    extend = torch.randint(1, _PREFIX_CONTEXT // 2, (batch, ), generator=generator)
    return extend.tolist(), (prefix + extend).tolist()


def lengths(shape) -> tuple[list[int], list[int]]:
    """The shape's query and key/value lengths.

    ``balanced`` builds each side with :func:`_balanced`, so equal totals and maxima give identical offsets (what
    causal attention requires). ``prefix`` is #3775's seeded prefix-extend draw, which fixes all five totals and
    maxima. A rule that does not reproduce them raises ``ValueError``.
    """
    if shape.lengths == "balanced":
        lens_q = _balanced(shape.batch, shape.total_q, shape.max_q)
        lens_k = _balanced(shape.batch, shape.total_kv, shape.max_kv)
    elif shape.lengths == "prefix":
        lens_q, lens_k = _prefix(shape.batch)
    else:
        raise ValueError(f"unknown length rule {shape.lengths!r}")
    found = (len(lens_q), sum(lens_q), sum(lens_k), max(lens_q), max(lens_k))
    expected = (shape.batch, shape.total_q, shape.total_kv, shape.max_q, shape.max_kv)
    if found != expected or min(lens_q) < 1 or min(lens_k) < 1:
        raise ValueError(f"{shape.lengths!r} lengths give (batch, total_q, total_kv, max_q, max_kv) = {found}, "
                         f"expected {expected}")
    return lens_q, lens_k


def inputs(lens_q, lens_k, q_heads, kv_heads, head_dim, dtype, device="cuda"):
    """Packed ``(tokens, heads, head_dim)`` Q, K, V and dO, and the int32 offsets of ``lens_q`` and ``lens_k``."""
    import torch

    q, do = (torch.randn(sum(lens_q), q_heads, head_dim, device=device, dtype=dtype) for _ in range(2))
    k, v = (torch.randn(sum(lens_k), kv_heads, head_dim, device=device, dtype=dtype) for _ in range(2))
    cu_q = torch.tensor([0, *itertools.accumulate(lens_q)], device=device, dtype=torch.int32)
    cu_k = torch.tensor([0, *itertools.accumulate(lens_k)], device=device, dtype=torch.int32)
    return q, k, v, do, cu_q, cu_k


def flops(lens_q, lens_k, q_heads, head_dim, causal) -> int:
    """2.5x the forward's two GEMMs per sequence, halved when causal: ``flash_attn``'s backward convention."""
    total = sum(2.5 * 2 * (2.0 * q_heads * n * m * head_dim) for n, m in zip(lens_q, lens_k))
    return int(total * 0.5 if causal else total)


def label(batch, total_q, total_kv, max_q, max_kv, q_heads, kv_heads, head_dim, causal, lengths, dtype) -> str:
    return (f"((), {{'dtype': '{dtype}', 'causal': '{causal}', 'B': '{batch}', 'TOTAL_Q': '{total_q}', "
            f"'TOTAL_KV': '{total_kv}', 'MAX_Q': '{max_q}', 'MAX_KV': '{max_kv}', 'HQ': '{q_heads}', "
            f"'HKV': '{kv_heads}', 'HEAD_DIM': '{head_dim}', 'LENGTHS': '{lengths}'}})")
