# (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.
"""FFN block, forward and backward: ``r + addmm(b2, gelu(addmm(b1, bf16(r), w1ᵀ)), w2ᵀ)`` on an fp32 residual."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch

NAME = "sm100_01_ffn_gelu_residual"
CANDIDATE_NAME = "ffn_gelu_residual"
BASELINE_CONFIG: dict[str, object] = {"triton.tlx_mode": None}
CANDIDATE_CONFIG: dict[str, object] = {"triton.tlx_mode": "allow"}
# residual, w1, b1, w2, b2
GRAD_INPUTS = (0, 1, 2, 3, 4)

# A production B200 training model, 16 blocks per step: B=1024 sequences of S=200 (x14), 400 and 600 tokens.
# Weights are fp32 masters cast to bf16 in the graph; GELU is the erf form in fp32.
SHAPES = (
    {"m": 204800, "d": 256, "h": 512, "dtype": "bf16"},
    {"m": 409600, "d": 256, "h": 512, "dtype": "bf16"},
    {"m": 614400, "d": 256, "h": 512, "dtype": "bf16"},
)
M = 204800
D = 256
H = 512
DTYPE = "bf16"


def add_arguments(parser) -> None:
    parser.add_argument("--m", type=int)
    parser.add_argument("--d", type=int)
    parser.add_argument("--h", type=int)


def configure(args) -> None:
    global M, D, H, DTYPE
    M = args.m
    D = args.d
    H = args.h
    DTYPE = args.dtype


def problem() -> str:
    return f"M={M} D={D} H={H} dtype={DTYPE}"


def model(
    residual: torch.Tensor,
    w1: torch.Tensor,
    b1: torch.Tensor,
    w2: torch.Tensor,
    b2: torch.Tensor,
) -> torch.Tensor:
    import torch

    bf16 = torch.bfloat16
    h = torch.addmm(b1.to(bf16), residual.to(bf16), w1.to(bf16).t())
    g = torch.nn.functional.gelu(h.float()).to(bf16)
    return residual + torch.addmm(b2.to(bf16), g, w2.to(bf16).t())


def make_inputs() -> tuple[torch.Tensor, ...]:
    import torch

    torch.manual_seed(0)
    f32 = {"device": "cuda", "dtype": torch.float32}
    return (
        torch.randn((M, D), **f32),
        torch.randn((H, D), **f32) / D**0.5,
        torch.randn((H, ), **f32),
        torch.randn((D, H), **f32) / H**0.5,
        torch.randn((D, ), **f32),
    )
