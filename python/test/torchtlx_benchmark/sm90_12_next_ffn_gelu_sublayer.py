# (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.
"""A post-norm FFN sublayer on a pinned TorchTLX Next plan (``tlx_config.next_regions``).

``r = x + y; h = r @ w1.T + b1; r + gelu(h) @ w2.T + b2``, with ``h`` saved for the backward.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch

NAME = "sm90_12_next_ffn_gelu_sublayer"
CANDIDATE_NAME = "next_region"
_COMMON_CONFIG: dict[str, object] = {"force_disable_caches": True}
BASELINE_CONFIG: dict[str, object] = {**_COMMON_CONFIG, "triton.tlx_mode": None}
CANDIDATE_CONFIG: dict[str, object] = {**_COMMON_CONFIG, "triton.tlx_mode": "allow"}

# A production H100 training model: 1365 sequences of 200, 192, 32 and 24 tokens.
SHAPES = (
    {"m": 273000, "dtype": "bf16"},
    {"m": 262080, "dtype": "bf16"},
    {"m": 43680, "dtype": "bf16"},
    {"m": 32760, "dtype": "bf16"},
)
M = 273000
D = 256
H = 512
DTYPE = "bf16"


def add_arguments(parser) -> None:
    parser.add_argument("--m", type=int)


def configure(args) -> None:
    global M, DTYPE
    from triton.language.extra.tlx.inductor import tlx_config

    # Read under tlx_mode only, so the baseline stays stock.
    tlx_config.next_regions = True
    M, DTYPE = args.m, args.dtype


def problem() -> str:
    return f"M={M} D={D} H={H} dtype={DTYPE}"


def model(x, y, w1, b1, w2, b2) -> tuple[torch.Tensor, torch.Tensor]:
    import torch

    r = x + y
    h = torch.nn.functional.linear(r.to(torch.bfloat16), w1, b1)
    g = torch.nn.functional.gelu(h.float()).to(torch.bfloat16)
    return h, (r + torch.nn.functional.linear(g, w2, b2)).to(torch.bfloat16)


def make_inputs() -> tuple[torch.Tensor, ...]:
    import torch

    torch.manual_seed(0)

    def rand(*shape, dtype=torch.bfloat16, scale=1.0):
        return (torch.randn(shape, device="cuda") * scale).to(dtype)

    return (rand(M, D, dtype=torch.float32), rand(M, D), rand(H, D, scale=D**-0.5), rand(H, scale=0.1),
            rand(D, H, scale=H**-0.5), rand(D, scale=0.1))
