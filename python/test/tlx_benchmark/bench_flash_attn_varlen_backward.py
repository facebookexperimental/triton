"""L2 performance coverage for ``tlx.ops.flash_attn_varlen_backward``.

Times the explicit packed backward with FP32 dQ accumulation, the mode the TLX PyTorch provider uses. The plan, O and
the softmax LSE are built once in ``prepare``; the measured call includes the op's own output and scratch allocation,
preprocessing and dQ conversion. Correctness is covered by the op's L1 tests in ``test_tlx_amd_fa_bwd_gfx950.py``;
this benchmark has no reference provider.
"""

from __future__ import annotations

import pathlib
import sys

import torch
from triton.tlx.ops.kernels.flash_attn_varlen._backward_shapes import FOCUS as SHAPE_SUITES
from triton.tlx.ops.kernels.flash_attn_varlen._backward_shapes import (SYNTHETIC, FlashAttentionVarlenBackwardShape,
                                                                       flops, inputs, label, lengths)

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from _harness import Case, Prepared, driver  # noqa: E402

OP = "flash_attn_varlen_backward"
REF_NAME = ""
DEFAULT_SPACE = "heuristic"
EXTRA_COLUMNS = (("q_tokens", "q_tokens"), ("kv_tokens", "kv_tokens"))
COLD_COMPILE = "first"

DTYPES = {"bf16": torch.bfloat16}

#: Query heads per FP32 forward chunk are capped so one chunk's scores stay within 2**28 elements (1 GiB).
_SCORE_ELEMENTS = 1 << 28


def shapes(synthetic: bool = False, suites=None) -> list:
    return list(SYNTHETIC if synthetic else SHAPE_SUITES.shapes(driver.arch(), suites))


def cases(synthetic: bool = False, suites=None) -> list[Case]:
    # An explicit backward op: every case is a backward, which also keeps it out of --fwd-only runs.
    return [
        Case(op=OP, arch=driver.arch(), dtype=str(DTYPES[entry.dtype]).removeprefix("torch."), shape=tuple(entry[:-1]),
             label=label(*entry), direction="bwd") for entry in shapes(synthetic, suites)
    ]


@torch.no_grad()
def _forward(q, k, v, lens_q, lens_k, sm_scale, causal):
    """O and the natural-log LSE ``(q_heads, q_tokens)`` that the backward consumes, from an FP32 forward."""
    q_heads, kv_heads = q.shape[1], k.shape[1]
    group = q_heads // kv_heads
    o = torch.empty_like(q)
    lse = torch.empty((q_heads, q.shape[0]), device=q.device, dtype=torch.float32)
    q0 = k0 = 0
    for lq, lk in zip(lens_q, lens_k):
        q1, k1 = q0 + lq, k0 + lk
        keep = torch.ones(lq, lk, dtype=torch.bool, device=q.device).tril(lk - lq) if causal else None
        step = max(1, _SCORE_ELEMENTS // (lq * lk))
        for h0 in range(0, q_heads, step):
            h1 = min(q_heads, h0 + step)
            kv = torch.arange(h0, h1, device=q.device) // group
            scores = torch.matmul(q[q0:q1, h0:h1].float().transpose(0, 1),
                                  k[k0:k1].float().transpose(0, 1)[kv].transpose(1, 2)).mul_(sm_scale)
            if keep is not None:
                scores.masked_fill_(~keep, float("-inf"))
            row_lse = torch.logsumexp(scores, -1)
            probs = scores.sub_(row_lse[..., None]).exp_()
            o[q0:q1, h0:h1] = torch.matmul(probs, v[k0:k1].float().transpose(0, 1)[kv]).transpose(0, 1).to(o.dtype)
            lse[h0:h1, q0:q1] = row_lse
        q0, k0 = q1, k1
    return o, lse


def prepare(case: Case, space: str) -> Prepared:
    from triton.tlx.ops import flash_attn_varlen_backward, prepare_flash_attn_varlen_backward

    del space  # Each workload has one fixed schedule.
    dtype_name = next(name for name, dtype in DTYPES.items() if str(dtype) == f"torch.{case.dtype}")
    shape = FlashAttentionVarlenBackwardShape(*case.shape, dtype_name)
    lens_q, lens_k = lengths(shape)
    q, k, v, do, cu_q, cu_k = inputs(lens_q, lens_k, shape.q_heads, shape.kv_heads, shape.head_dim, DTYPES[dtype_name])
    sm_scale = shape.head_dim**-0.5
    o, lse = _forward(q, k, v, lens_q, lens_k, sm_scale, shape.causal)
    plan = prepare_flash_attn_varlen_backward(cu_q, cu_k)

    def tlx_bwd():
        return flash_attn_varlen_backward(q, k, v, o, do, lse, plan, sm_scale, shape.causal, dq_atomic_fp32=True)

    return Prepared(
        tlx_fn=tlx_bwd,
        ref_fn=None,
        flop_count=flops(lens_q, lens_k, shape.q_heads, shape.head_dim, shape.causal),
        check=None,
        extra={"q_tokens": q.shape[0], "kv_tokens": k.shape[0]},
    )


supported, default_json, run, main = driver.bind(sys.modules[__name__])

if __name__ == "__main__":
    raise SystemExit(main())
