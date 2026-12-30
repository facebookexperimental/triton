# (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.
"""Single-head D=256 self-attention, forward and backward: ``sdpa(q, k, v)`` on ``[B, 1, S, 256]`` bf16.

Both arms run the same SDPA model with ``tlx_config.sdpa_to_flex`` on; only the candidate
(``tlx_mode`` allow) may route it to a TLX attention template.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch

NAME = "sm100_03_attention_hd256"
CANDIDATE_NAME = "sdpa_to_flex"
INTERLEAVE_VARIANTS = True
_COMMON_CONFIG: dict[str, object] = {
    "force_disable_caches": True,
    "enable_caching_generated_triton_templates": False,
}
BASELINE_CONFIG: dict[str, object] = {**_COMMON_CONFIG, "triton.tlx_mode": None}
CANDIDATE_CONFIG: dict[str, object] = {**_COMMON_CONFIG, "triton.tlx_mode": "allow"}
ATOL = 3.0e-2
RTOL = 3.0e-2
REL_L2_TOL = 1.0e-2
# q, k, v
GRAD_INPUTS = (0, 1, 2)

# A production B200 training model, 16 calls per step: B=1024 sequences of S=200 (x14), 400 and 600 tokens.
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
    from triton.language.extra.tlx.inductor import tlx_config

    # The lazy backward compile reads the flag, so set it process-wide.
    tlx_config.sdpa_to_flex = True
    B = args.b
    S = args.s
    D = args.d
    DTYPE = args.dtype


def problem() -> str:
    return f"B={B} H=1 S={S} HEAD_DIM={D} dtype={DTYPE}"


def model(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    import torch

    return torch.nn.functional.scaled_dot_product_attention(q, k, v)


def make_inputs() -> tuple[torch.Tensor, ...]:
    import torch

    torch.manual_seed(0)
    bf16 = {"device": "cuda", "dtype": torch.bfloat16}
    return tuple(torch.randn((B, 1, S, D), **bf16) for _ in range(3))
