# (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.
"""Short-query D=128 SDPA, forward and backward: ``sdpa(bf16(q), bf16(k), bf16(k or v))`` with fp32 grads.

Both arms run the same SDPA model with ``tlx_config.sdpa_to_flex`` on; only the candidate
(``tlx_mode`` allow) routes it to flex and the sm90 TLX backward template.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch

NAME = "sm90_07_shared_kv_cross_attention"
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

# A production H100 training model, ~8 calls/step: learned queries over a shared K=V.
# A second production H100 training model: D=128 self-attention and short-query attention with separate K/V.
SHAPES = (
    {"b": 1536, "h": 12, "q_len": 8, "kv_len": 200, "head_dim": 128, "shared_kv": 1},
    {"b": 2048, "h": 1, "q_len": 24, "kv_len": 24, "head_dim": 128, "shared_kv": 0},
    {"b": 2048, "h": 1, "q_len": 16, "kv_len": 992, "head_dim": 128, "shared_kv": 0},
    {"b": 1536, "h": 9, "q_len": 40, "kv_len": 200, "head_dim": 96, "shared_kv": 0},
    {"b": 1536, "h": 3, "q_len": 16, "kv_len": 200, "head_dim": 128, "shared_kv": 0},
    {"b": 1536, "h": 1, "q_len": 64, "kv_len": 2000, "head_dim": 128, "shared_kv": 0},
    {"b": 1536, "h": 1, "q_len": 32, "kv_len": 2000, "head_dim": 128, "shared_kv": 0},
    {"b": 1536, "h": 1, "q_len": 16, "kv_len": 1000, "head_dim": 128, "shared_kv": 0},
)
B = 1536
H = 12
Q_LEN = 8
KV_LEN = 200
HEAD_DIM = 128
SHARED_KV = 1


def add_arguments(parser) -> None:
    parser.add_argument("--b", type=int)
    parser.add_argument("--h", type=int)
    parser.add_argument("--q_len", type=int)
    parser.add_argument("--kv_len", type=int)
    parser.add_argument("--head_dim", type=int)
    parser.add_argument("--shared_kv", type=int)


def configure(args) -> None:
    global B, H, Q_LEN, KV_LEN, HEAD_DIM, SHARED_KV
    from triton.language.extra.tlx.inductor import tlx_config

    # The lazy backward compile reads the flag, so set it process-wide.
    tlx_config.sdpa_to_flex = True
    B = args.b
    H = args.h
    Q_LEN = args.q_len
    KV_LEN = args.kv_len
    HEAD_DIM = args.head_dim
    SHARED_KV = args.shared_kv


def problem() -> str:
    return f"B={B} H={H} Q_LEN={Q_LEN} KV_LEN={KV_LEN} HEAD_DIM={HEAD_DIM} SHARED_KV={SHARED_KV}"


def model(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    import torch

    q = q.to(torch.bfloat16)
    k = k.to(torch.bfloat16)
    v = k if SHARED_KV else v.to(torch.bfloat16)
    return torch.nn.functional.scaled_dot_product_attention(q, k, v)


def make_inputs() -> tuple[torch.Tensor, ...]:
    import torch

    torch.manual_seed(0)
    q = torch.randn((B, H, Q_LEN, HEAD_DIM), device="cuda")
    k = torch.randn((B, H, KV_LEN, HEAD_DIM), device="cuda")
    v = k if SHARED_KV else torch.randn_like(k)
    return q, k, v
