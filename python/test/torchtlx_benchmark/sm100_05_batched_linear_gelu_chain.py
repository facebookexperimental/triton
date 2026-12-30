# (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.
"""Grouped bottleneck MLP, forward and backward: ``baddbmm(b2, gelu(baddbmm(b1, x, w1)), w2)`` with per-group row bias."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch

NAME = "sm100_05_batched_linear_gelu_chain"
CANDIDATE_NAME = "batched_linear_gelu_chain"
BASELINE_CONFIG: dict[str, object] = {"triton.tlx_mode": None}
CANDIDATE_CONFIG: dict[str, object] = {"triton.tlx_mode": "allow"}
# x, w1, b1, w2, b2
GRAD_INPUTS = (0, 1, 2, 3, 4)

# A production B200 training model: G groups of M=1024 rows, 2048 -> 256 -> 2048, about 2 calls per group size per step.
# Weights are fp32 masters cast to bf16 in the graph; GELU is the erf form in fp32.
SHAPES = (
    {"g": 12, "m": 1024, "d": 2048, "h": 256, "dtype": "bf16"},
    {"g": 4, "m": 1024, "d": 2048, "h": 256, "dtype": "bf16"},
)
G = 12
M = 1024
D = 2048
H = 256
DTYPE = "bf16"


def add_arguments(parser) -> None:
    parser.add_argument("--g", type=int)
    parser.add_argument("--m", type=int)
    parser.add_argument("--d", type=int)
    parser.add_argument("--h", type=int)


def configure(args) -> None:
    global G, M, D, H, DTYPE
    G = args.g
    M = args.m
    D = args.d
    H = args.h
    DTYPE = args.dtype


def problem() -> str:
    return f"G={G} M={M} D={D} H={H} dtype={DTYPE}"


def model(
    x: torch.Tensor,
    w1: torch.Tensor,
    b1: torch.Tensor,
    w2: torch.Tensor,
    b2: torch.Tensor,
) -> torch.Tensor:
    import torch

    bf16 = torch.bfloat16
    h = torch.baddbmm(b1.unsqueeze(1).to(bf16), x, w1.to(bf16))
    a = torch.nn.functional.gelu(h.float()).to(bf16)
    return torch.baddbmm(b2.unsqueeze(1).to(bf16), a, w2.to(bf16))


def make_inputs() -> tuple[torch.Tensor, ...]:
    import torch

    torch.manual_seed(0)
    f32 = {"device": "cuda", "dtype": torch.float32}
    return (
        torch.randn((G, M, D), device="cuda", dtype=torch.bfloat16),
        torch.randn((G, D, H), **f32) / D**0.5,
        torch.randn((G, H), **f32),
        torch.randn((G, H, D), **f32) / H**0.5,
        torch.randn((G, D), **f32),
    )
