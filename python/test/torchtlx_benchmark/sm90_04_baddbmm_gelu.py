# (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.
"""Batched-linear GEMM with one group feeding an fp32 GELU, at production H100 training shapes.

Prod form: ``torch.baddbmm(bias.unsqueeze(1), x, weight)`` over ``[1, M, K] x [1, K, N]``,
then an fp32 cast and an erf GELU. Baseline: torchTLX off (extern bmm plus a pointwise kernel).
Candidate: torchTLX lowers it to ``addmm``, so GEMM templates compete and take the GELU.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch

NAME = "sm90_04_baddbmm_gelu"
CANDIDATE_NAME = "baddbmm_gelu"
_COMMON_CONFIG: dict[str, object] = {"force_disable_caches": True}
BASELINE_CONFIG: dict[str, object] = {**_COMMON_CONFIG, "triton.tlx_mode": None}
CANDIDATE_CONFIG: dict[str, object] = {**_COMMON_CONFIG, "triton.tlx_mode": "allow"}

SHAPES = (
    {"m": 1536, "k": 256, "n": 65536, "dtype": "bf16"},
    {"m": 1536, "k": 2048, "n": 1024, "dtype": "bf16"},
    {"m": 1536, "k": 1024, "n": 896, "dtype": "bf16"},
    {"m": 1536, "k": 256, "n": 12288, "dtype": "bf16"},
    {"m": 1536, "k": 256, "n": 4096, "dtype": "bf16"},
    {"m": 1536, "k": 256, "n": 2048, "dtype": "bf16"},
    {"m": 1536, "k": 4096, "n": 1024, "dtype": "bf16"},
    {"m": 1536, "k": 1024, "n": 3584, "dtype": "bf16"},
    {"m": 1536, "k": 896, "n": 256, "dtype": "bf16"},
    {"m": 1536, "k": 1024, "n": 1792, "dtype": "bf16"},
    {"m": 1536, "k": 2048, "n": 256, "dtype": "bf16"},
    {"m": 1536, "k": 4096, "n": 256, "dtype": "bf16"},
)
M = 1536
K = 256
N = 65536
DTYPE = "bf16"


def add_arguments(parser) -> None:
    parser.add_argument("--m", type=int)
    parser.add_argument("--k", type=int)
    parser.add_argument("--n", type=int)


def configure(args) -> None:
    global M, K, N, DTYPE
    M = args.m
    K = args.k
    N = args.n
    DTYPE = args.dtype


def problem() -> str:
    return f"M={M} K={K} N={N} dtype={DTYPE}"


def model(bias: torch.Tensor, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    import torch

    y = torch.baddbmm(bias.unsqueeze(1), x, weight).float()
    return y * 0.5 * (1.0 + torch.erf(y * 0.7071067811865476))


def make_inputs() -> tuple[torch.Tensor, ...]:
    import torch

    gen = torch.Generator(device="cuda").manual_seed(0)
    kw = {"device": "cuda", "dtype": torch.bfloat16, "generator": gen}
    x = torch.randn(1, M, K, **kw)
    weight = torch.randn(1, K, N, **kw) * K**-0.5
    bias = torch.randn(1, N, **kw)
    return bias, x, weight
