# (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.
"""LayerNorm backward with its gradient add tree (residual, upstream dx slice, Q/K/V dgrads) and x recompute."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch

NAME = "sm90_05_layernorm_bwd"
CANDIDATE_NAME = "layernorm_bwd"
_COMMON_CONFIG: dict[str, object] = {"force_disable_caches": True}
BASELINE_CONFIG: dict[str, object] = {**_COMMON_CONFIG, "triton.tlx_mode": None}
CANDIDATE_CONFIG: dict[str, object] = {**_COMMON_CONFIG, "triton.tlx_mode": "allow"}

# A production H100 training model: the 12-segment grouped-affine LayerNorm over the concatenated
# sequences, per-sequence LayerNorms whose gradient carries the Q/K/V dgrads, a jagged one.
SHAPES = (
    {"r0": 1536, "r1": 2400, "n": 128, "groups": 12, "nmm": 0, "dtype": "bf16"},
    {"r0": 1536, "r1": 1000, "n": 128, "groups": 1, "nmm": 3, "dtype": "bf16"},
    {"r0": 1536, "r1": 200, "n": 128, "groups": 1, "nmm": 2, "dtype": "bf16"},
    {"r0": 709810, "r1": 1, "n": 128, "groups": 1, "nmm": 0, "dtype": "bf16"},
)
R0 = 1536
R1 = 200
N = 128
GROUPS = 1
NMM = 2
DTYPE = "bf16"


def add_arguments(parser) -> None:
    for name in ("r0", "r1", "n", "groups", "nmm"):
        parser.add_argument(f"--{name}", type=int)


def configure(args) -> None:
    global R0, R1, N, GROUPS, NMM, DTYPE
    R0, R1, N, GROUPS, NMM, DTYPE = args.r0, args.r1, args.n, args.groups, args.nmm, args.dtype


def problem() -> str:
    return f"R0={R0} R1={R1} N={N} groups={GROUPS} dgrads={NMM} dtype={DTYPE}"


def model(
    upstream: torch.Tensor,
    resid: torch.Tensor,
    pack: torch.Tensor,
    pos: torch.Tensor,
    mean: torch.Tensor,
    rstd: torch.Tensor,
    gamma: torch.Tensor,
    *mms: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    import torch

    r0, r1, n = resid.shape
    g = GROUPS
    if g > 1:
        # A grouped segment norm: the gradient is a graph input, x is saved.
        grad, x = resid, pack.float()
    else:
        grad = upstream[:, 1:r1 + 1].float() + resid
        for a, w in zip(mms[0::2], mms[1::2]):
            grad = grad + torch.mm(a, w).view(r0, r1, n).float()
        x = (pack + pos).float()
    # A grouped affine is per segment of r1 // g rows; its dgamma/dbeta reduce every other row dim.
    rows = (r0, g, r1 // g) if g > 1 else (r0, r1)
    dims = (0, 2) if g > 1 else (0, 1)
    grad, x = grad.view(*rows, n), x.view(*rows, n)
    mean, rstd = mean.view(*rows, 1), rstd.view(*rows, 1)
    x_hat = (x - mean) * rstd
    gxh = grad * gamma
    dx = (rstd / n) * (gxh * n - gxh.sum(-1, keepdim=True) - x_hat * (gxh * x_hat).sum(-1, keepdim=True))
    return dx.to(pack.dtype), (grad * x_hat).sum(dims), grad.sum(dims)


def make_inputs() -> tuple[torch.Tensor, ...]:
    import torch

    torch.manual_seed(0)
    bf16 = {"device": "cuda", "dtype": torch.bfloat16}
    f32 = {"device": "cuda", "dtype": torch.float32}
    stats = (R0, R1, 1)
    gamma = (GROUPS, 1, N) if GROUPS > 1 else (N, )
    mms = []
    for _ in range(NMM):
        mms += [torch.randn((R0 * R1, 128), **bf16), torch.randn((128, N), **bf16) / 128**0.5]
    return (
        torch.randn((R0, R1 + 2, N), **bf16),
        torch.randn((R0, R1, N), **f32),
        torch.randn((R0, R1, N), **bf16),
        torch.randn((1, R1, N), **bf16),
        torch.randn(stats, **f32) / 4,
        torch.rand(stats, **f32) + 0.5,
        torch.randn(gamma, **f32),
        *mms,
    )
