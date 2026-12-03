# (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.
"""Batch-linear bmm over stacked GELU outputs: forward ``stack(gelu(h_i)) @ w`` and weight grad ``stack(dy_i^T) @ stack(gelu(h_i))``."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch

NAME = "sm90_06_stacked_gelu_bmm"
CANDIDATE_NAME = "stacked_gelu"
_COMMON_CONFIG: dict[str, object] = {"force_disable_caches": True}
BASELINE_CONFIG: dict[str, object] = {**_COMMON_CONFIG, "triton.tlx_mode": None}
CANDIDATE_CONFIG: dict[str, object] = {**_COMMON_CONFIG, "triton.tlx_mode": "allow"}

# A production H100 training model: the batch-linear pass stacks the 256 -> 128
# FFN projection of 7 sequences (1536 x 200 tokens each) into one bmm, forward and weight grad.
SHAPES = (
    {"b": 7, "m": 307200, "n": 128, "k": 256, "wgrad": 0, "dtype": "bf16"},
    {"b": 7, "m": 307200, "n": 128, "k": 256, "wgrad": 1, "dtype": "bf16"},
)
B = 7
M = 307200
N = 128
K = 256
WGRAD = 0
DTYPE = "bf16"


def add_arguments(parser) -> None:
    for name in ("b", "m", "n", "k", "wgrad"):
        parser.add_argument(f"--{name}", type=int)


def configure(args) -> None:
    global B, M, N, K, WGRAD, DTYPE
    B, M, N, K, WGRAD, DTYPE = args.b, args.m, args.n, args.k, args.wgrad, args.dtype


def problem() -> str:
    return f"B={B} M={M} N={N} K={K} {'wgrad' if WGRAD else 'fwd'} dtype={DTYPE}"


def model(w: torch.Tensor, *ts: torch.Tensor) -> torch.Tensor:
    import torch
    import torch.nn.functional as F

    hs, dys = ts[:B], ts[B:]
    g = torch.stack([F.gelu(h) for h in hs])
    if WGRAD:
        return torch.bmm(torch.stack([dy.t() for dy in dys]), g)
    return torch.bmm(g, w)


def make_inputs() -> tuple[torch.Tensor, ...]:
    import torch

    torch.manual_seed(0)
    bf16 = {"device": "cuda", "dtype": torch.bfloat16}
    hs = [torch.randn((M, K), **bf16) for _ in range(B)]
    dys = [torch.randn((M, N), **bf16) for _ in range(B)] if WGRAD else []
    return (torch.randn((B, K, N), **bf16) / K**0.5, *hs, *dys)
