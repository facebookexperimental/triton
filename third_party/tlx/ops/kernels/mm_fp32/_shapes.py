from __future__ import annotations

from typing import NamedTuple


class MmFp32Shape(NamedTuple):
    """One MoE router GEMM over ``x`` [t, d] bf16, the router weight [d, e] and the logit gradient [t, e] FP32.

    ``gemm`` is ``fwd`` (x @ W), ``dgrad`` (dL @ W^T) or ``wgrad`` (x^T @ dL). ``dtype`` is the weight's dtype:
    ``fp32`` is split into three bf16 planes, ``bf16`` is one exact plane.
    """

    gemm: str
    t: int
    d: int
    e: int
    dtype: str


SMALL_SHAPES: tuple[MmFp32Shape, ...] = (
    MmFp32Shape("fwd", 130, 3072, 256, "fp32"),
    MmFp32Shape("dgrad", 1000, 1024, 128, "bf16"),
    MmFp32Shape("wgrad", 1, 3072, 256, "fp32"),
)

# Router GEMMs of 256-expert MoE models with model dims 3072 and 4096 at 16384 tokens per rank. wgrad does not read
# the weight, so it has one entry per model dim.
ROUTER_SHAPES: tuple[MmFp32Shape, ...] = tuple(
    MmFp32Shape(gemm, 16384, d, 256, dtype)
    for d in (3072, 4096)
    for gemm, dtype in (("fwd", "fp32"), ("fwd", "bf16"), ("dgrad", "fp32"), ("dgrad", "bf16"), ("wgrad", "fp32")))
CORRECTNESS_SHAPES = SMALL_SHAPES + ROUTER_SHAPES


def inputs(entry, device="cuda"):
    """``(a, b)`` of the GEMM at router-like scales: x is bf16, the weight has the entry's dtype, dL is FP32."""
    import torch

    gemm, t, d, e, dtype = entry
    g = torch.Generator(device=device).manual_seed(t * 31 + d)
    x = torch.randn(t, d, device=device, generator=g).bfloat16()
    w = torch.randn(d, e, device=device, generator=g) * 0.02
    if dtype == "bf16":
        w = w.bfloat16()
    dl = torch.randn(t, e, device=device, generator=g) * 1e-3
    if gemm == "fwd":
        return x, w
    if gemm == "dgrad":
        return dl, w.t()
    return x.t(), dl
