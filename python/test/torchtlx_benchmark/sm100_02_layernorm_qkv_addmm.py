# (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.
"""LayerNorm + QKV projections, forward and backward: ``addmm(b, bf16(ln(x + pos)), wᵀ)`` for q, k, v."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch

NAME = "sm100_02_layernorm_qkv_addmm"
CANDIDATE_NAME = "layernorm_qkv_addmm"
BASELINE_CONFIG: dict[str, object] = {"triton.tlx_mode": None}
CANDIDATE_CONFIG: dict[str, object] = {"triton.tlx_mode": "allow"}
# x, pos, ln_weight, ln_bias, (w, b) for q, k, v
GRAD_INPUTS = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9)

# A production B200 training model, 16 blocks per step: B=1024 sequences of S=200 (x14), 400 and 600 tokens.
# The backward is three dgrads summed in fp32, then LayerNorm backward with dgamma and dbeta.
EPS = 1.0e-5
SHAPES = (
    {"b": 1024, "s": 200, "d": 256, "dtype": "bf16"},
    {"b": 1024, "s": 400, "d": 256, "dtype": "bf16"},
    {"b": 1024, "s": 600, "d": 256, "dtype": "bf16"},
)
B = 1024
S = 200
D = 256
DTYPE = "bf16"


def add_arguments(parser) -> None:
    parser.add_argument("--b", type=int)
    parser.add_argument("--s", type=int)
    parser.add_argument("--d", type=int)


def configure(args) -> None:
    global B, S, D, DTYPE
    B = args.b
    S = args.s
    D = args.d
    DTYPE = args.dtype


def problem() -> str:
    return f"B={B} S={S} M={B * S} K={D} N={D} x3 dtype={DTYPE}"


def model(
    x: torch.Tensor,
    pos: torch.Tensor,
    ln_weight: torch.Tensor,
    ln_bias: torch.Tensor,
    w_q: torch.Tensor,
    b_q: torch.Tensor,
    w_k: torch.Tensor,
    b_k: torch.Tensor,
    w_v: torch.Tensor,
    b_v: torch.Tensor,
) -> tuple[torch.Tensor, ...]:
    import torch

    bf16 = torch.bfloat16
    h = (x + pos.to(bf16)).float()
    y = torch.nn.functional.layer_norm(h, (D, ), ln_weight, ln_bias, EPS).to(bf16).reshape(B * S, D)
    return tuple(torch.addmm(b.to(bf16), y, w.to(bf16).t()) for w, b in ((w_q, b_q), (w_k, b_k), (w_v, b_v)))


def make_inputs() -> tuple[torch.Tensor, ...]:
    import torch

    torch.manual_seed(0)
    f32 = {"device": "cuda", "dtype": torch.float32}
    return (
        torch.randn((B, S, D), device="cuda", dtype=torch.bfloat16),
        torch.randn((1, S, D), **f32),
        1 + torch.randn((D, ), **f32) / 8,
        torch.randn((D, ), **f32) / 8,
        *(t for _ in range(3) for t in (torch.randn((D, D), **f32) / D**0.5, torch.randn((D, ), **f32))),
    )
