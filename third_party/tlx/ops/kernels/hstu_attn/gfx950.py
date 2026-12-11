# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""gfx950 HSTU ragged attention -- the ``tlx.ops.hstu_attn_dev`` backend.

Promoted from ``tutorials/hstu_self_attn`` after the forward and backward paths
were finalized. The tutorial remains a frozen standalone snapshot; this module
is the production implementation exposed through ``tlx.ops``.

The forward is a port of the hammer ragged HSTU attention kernel. Relative to
that kernel this copy:

  - drops the attention-bias backward (the relative-bias variant is
    forward-only here); the plain backward is present, in ``gfx950_bwd.py``,
    and is where the TLX scheduling work lives
  - drops the CUDA autotune configs from `_get_fw_configs`, keeping the AMD
    list only
  - drops `forward_silu_activation`, which had no callers; the live silu is
    `fast_silu`
  - drops the `_get_named_specs` TritonCC AOT table and its
    `register_tritoncc_specs` registrations. AOT pre-compilation exists to
    remove JIT warmup from inference serving (the `standalone_cint_*` /
    `amd_standalone_cint_*` packages) and only ever covered the relative-bias
    variant. It is metadata-only, so dropping it costs no performance, and
    `tritoncc_specs` asserts that spec keys exactly match the kernel signature
    -- which would break on every signature change during the TLX port.

  - drops the `_persistent` forward variant, which had no caller here or
    upstream; it existed only to be AOT-registered
  - drops the delta-q path (`IS_DELTA_Q`, `delta_x_offsets`, `DeltaSize`), an
    incremental-decoding optimization for inference. The public wrappers never
    exposed it and passed `IS_DELTA_Q=False`, so Triton was already folding it
    away; removing it is readability-only.

Everything else -- softmax/silu head split (``num_softmax_heads``), attention
bias, contextual prefix, max_attn_len, targets -- is carried over unchanged.
Porting the load path to TLX is a follow-up.
"""

from typing import List, Optional, Tuple

import torch

import triton

import triton.language as tl

import triton.language.extra.tlx as tlx

from ._gfx950_common import fast_silu, KPACK
from ._stubs import (
    autotune_max_seq_len,
    get_use_rtz,
    maybe_register_custom_op,
    pid_swizzle,
    prev_power_of_2,
    triton_autotune,
)
from ..hstu_cross_attn.gfx950 import _tlx_gfx950_cross_attn_fwd_impl
from .gfx950_bwd import tlx_gfx950_ragged_attention_bwd


def _get_fw_configs() -> List[triton.Config]:
    # gfx950 (MI350X) only: the CUDA config list from the source kernel is
    # dropped in this port.
    configs = []
    for BLOCK_M, num_warps in [(32, 2), (64, 2), (64, 4), (128, 4)]:
        for num_stages in [1, 2]:
            for matrix_instr_nonkdim in [16, 32]:
                configs.append(
                    triton.Config(
                        {
                            "BLOCK_M": BLOCK_M,
                            "BLOCK_N": 32,
                            "matrix_instr_nonkdim": matrix_instr_nonkdim,
                            "waves_per_eu": 0,
                            "kpack": KPACK,
                        },
                        num_stages=num_stages,
                        num_warps=num_warps,
                    ))
    return configs


@triton.jit
def forward_softmax_common_preprocess(off_h, num_softmax_heads, BLOCK_M):
    if off_h < num_softmax_heads:
        m_i = tl.zeros([BLOCK_M], dtype=tl.float32) - float("inf")
        l_i = tl.zeros([BLOCK_M], dtype=tl.float32) + 1.0
    else:
        m_i = tl.zeros([BLOCK_M], dtype=tl.float32)
        l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    return m_i, l_i


@triton.jit
def forward_softmax_activation(qk, alpha, valid_mask, m_i, acc, l_i):
    qk = qk * alpha * 1.44269504
    qk = tl.where(valid_mask, qk, -1e6)
    m_ij = tl.maximum(m_i, tl.max(qk, 1))
    qk -= m_ij[:, None]
    act_qk = tl.math.exp2(qk)
    corr = tl.math.exp2(m_i - m_ij)
    l_ij = tl.sum(act_qk, 1)
    acc = acc * corr[:, None]
    l_i = l_i * corr + l_ij
    m_i = m_ij
    return act_qk, acc, l_i, m_i


@triton.jit
def forward_epilogue(
    acc,
    l_i,
    m_i,
    offs_m,
    seq_len,
    num_softmax_heads: tl.constexpr,
    off_h,
    M_buffer,
    seq_start,
    BLOCK_M: tl.constexpr,
):
    if off_h + 1 < num_softmax_heads + 1:
        acc = acc / l_i[:, None]
        M_i = m_i + tl.math.log2(l_i)
        mask_m = offs_m < seq_len
        M_ptrs = M_buffer + (seq_start + offs_m) * num_softmax_heads + off_h
        tl.store(M_ptrs, M_i, mask=mask_m)
    return acc


@triton.jit
def _tlx_gfx950_ragged_hstu_attn_fwd_one_block(  # noqa: C901
    start_n,
    seq_len,
    offs_m,
    offs_n,
    mask_m,
    mask_n,
    q,
    K_base,
    V_base,
    stride_kn,
    stride_vn,
    lds_k,
    lds_v,
    n_targets,
    ts_1_ptrs,
    ts_0,
    TW,
    PW,
    alpha,
    scale,
    MAX_SEQ_LEN,
    num_buckets,
    max_pos_ind,
    time_bucket_incr,
    time_bucket_div,
    time_delta,
    bias_ptrs,
    contextual_seq_len,
    max_attn_len,
    full_attn_size,
    m_i,
    acc,
    l_i,
    IS_MASKLESS: tl.constexpr,
    IS_SOFTMAX: tl.constexpr,
    INVALID_MASK_TYPE: tl.constexpr,
    CAUSAL: tl.constexpr,
    BUCKET_FN: tl.constexpr,
    ATTN_BIAS_TYPE: tl.constexpr,
    USE_TIME_BIAS: tl.constexpr,
    USE_POS_BIAS: tl.constexpr,
    HAS_MAX_POS_IND: tl.constexpr,
    HAS_MULTIPLE_TARGETS: tl.constexpr,
    HAS_CONTEXTUAL_SEQ_LEN: tl.constexpr,
    HAS_MAX_ATTN_LEN: tl.constexpr,
    HAS_FULL_ATTN_SIZE: tl.constexpr,
    ALLOW_TF32: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D_Q: tl.constexpr,
    BLOCK_D_V: tl.constexpr,
):
    start_n = tl.multiple_of(start_n, BLOCK_N)
    offs_d_q = tl.arange(0, BLOCK_D_Q)
    offs_d_v = tl.arange(0, BLOCK_D_V)
    mask_kv = offs_n < seq_len
    k_ptrs = K_base + offs_n[:, None] * stride_kn + offs_d_q[None, :]
    v_ptrs = V_base + offs_n[:, None] * stride_vn + offs_d_v[None, :]
    k_local = tlx.local_view(lds_k, 0)
    v_local = tlx.local_view(lds_v, 0)

    # -- compute qk ----
    # K is fetched row-major and transposed as an LDS view, so the global access
    # stays contiguous (a strided/transposed global load is far slower here).
    tok_k = tlx.async_load(k_ptrs, k_local, mask=mask_kv[:, None])
    tlx.async_load_commit_group([tok_k])
    # pyrefly: ignore [bad-argument-type]
    tlx.async_load_wait_group(0)
    kt_local = tlx.local_trans(k_local)
    k = tlx.local_load(kt_local)
    qk = tl.dot(q, k, allow_tf32=ALLOW_TF32) * alpha
    if not IS_MASKLESS:
        invalid_mask = offs_m[:, None] == offs_n[None, :]
    max_ids = seq_len
    if HAS_CONTEXTUAL_SEQ_LEN:
        offs_m = offs_m - contextual_seq_len + 1
        offs_m = tl.where(
            offs_m > 0,
            offs_m,
            0,
        )
        offs_n = offs_n - contextual_seq_len + 1
        offs_n = tl.where(
            offs_n > 0,
            offs_n,
            0,
        )
        max_ids = max_ids - contextual_seq_len + 1
    if HAS_MULTIPLE_TARGETS:
        max_ids = max_ids - n_targets
        offs_m = tl.where(
            offs_m < max_ids,
            offs_m,
            max_ids,
        )
        offs_n = tl.where(
            offs_n < max_ids,
            offs_n,
            max_ids,
        )
    offs_n_minus_m = offs_n[None, :] - offs_m[:, None]
    if not IS_MASKLESS:
        global_attn_mask = tl.full((BLOCK_M, BLOCK_N), True, tl.int1)
        if HAS_MAX_ATTN_LEN:
            if HAS_FULL_ATTN_SIZE:
                if INVALID_MASK_TYPE == "lower_triangular":
                    global_attn_mask = (offs_m[:, None] >= max_ids - full_attn_size) & (offs_n_minus_m < 0)
                elif INVALID_MASK_TYPE == "upper_triangular":
                    global_attn_mask = (offs_m[:, None] < full_attn_size) & (offs_n_minus_m > 0)

                # pyrefly: ignore [unbound-name]
                invalid_mask = invalid_mask | global_attn_mask

            if INVALID_MASK_TYPE == "lower_triangular":
                # pyrefly: ignore [unbound-name]
                invalid_mask = invalid_mask | ((offs_n_minus_m < 0) & (offs_n_minus_m >= -max_attn_len))
            elif INVALID_MASK_TYPE == "none":
                # pyrefly: ignore [unbound-name]
                invalid_mask = invalid_mask | ((offs_n_minus_m <= max_attn_len)
                                               & (offs_n_minus_m >= -max_attn_len)
                                               & (offs_n[None, :] < max_ids))

            if HAS_FULL_ATTN_SIZE:
                # pyrefly: ignore [unbound-name]
                invalid_mask = invalid_mask | global_attn_mask
        else:
            if INVALID_MASK_TYPE == "lower_triangular":
                # pyrefly: ignore [unbound-name]
                invalid_mask = invalid_mask | (offs_n_minus_m < 0)
            elif INVALID_MASK_TYPE == "none":
                # pyrefly: ignore [unbound-name]
                invalid_mask = invalid_mask | (offs_n[None, :] < max_ids)
        if HAS_CONTEXTUAL_SEQ_LEN:
            # pyrefly: ignore [unbound-name]
            invalid_mask = invalid_mask | ((offs_m[:, None] == 0) & (offs_n[None, :] < max_ids))
            invalid_mask = invalid_mask | (offs_n[None, :] == 0)
    # Compute load mask for attention bias
    if IS_MASKLESS:
        bias_load_mask = mask_m[:, None]
    else:
        bias_load_mask = mask_m[:, None] & mask_n[None, :]
    if ATTN_BIAS_TYPE == "fused":
        attn_bias = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
        if USE_TIME_BIAS:
            if CAUSAL:
                if IS_MASKLESS:
                    ts_1 = tl.load(ts_1_ptrs + start_n)
                else:
                    ts_1 = tl.load(ts_1_ptrs + start_n, mask=mask_n)
            else:
                if IS_MASKLESS:
                    ts_1 = tl.load(ts_1_ptrs + start_n + 1)
                else:
                    ts_1 = tl.load(ts_1_ptrs + start_n + 1, mask=mask_n)
            ts = ts_0[:, None] - ts_1[None, :]
            ts = ts + time_delta
            ts = tl.where(ts > 1e-6, ts, 1e-6)
            ts = ts * (1.0 / time_bucket_incr)
            if BUCKET_FN == "log":
                ts = tl.log(ts)
            elif BUCKET_FN == "sqrt":
                ts = tl.sqrt(ts)
            ts = ts * (1.0 / time_bucket_div)
            ts = ts.to(tl.int32)
            ts = tl.where(ts > 0, ts, 0)
            ts = tl.where(ts < num_buckets, ts, num_buckets)
            ts_w = tl.load(
                TW + ts,
                mask=bias_load_mask,
                latency=0,
            )
            attn_bias = attn_bias + ts_w
        if USE_POS_BIAS:
            if HAS_MAX_POS_IND:
                offs_pos_w = offs_n_minus_m + max_pos_ind - 1
                offs_pos_w = tl.where(offs_pos_w > 0, offs_pos_w, 0)
                offs_pos_w = tl.where(
                    offs_pos_w < 2 * max_pos_ind - 2,
                    offs_pos_w,
                    2 * max_pos_ind - 2,
                )
            else:
                offs_pos_w = offs_n_minus_m + MAX_SEQ_LEN - 1
            pos_w = tl.load(
                PW + offs_pos_w,
                mask=bias_load_mask,
                latency=0,
            )
            attn_bias = attn_bias + pos_w
        qk = qk + attn_bias
    elif ATTN_BIAS_TYPE == "separate":
        attn_bias = tl.load(
            bias_ptrs + start_n,
            mask=bias_load_mask,
            other=0.0,
            latency=0,
        )
        qk = qk + attn_bias
    # Apply activation
    if IS_SOFTMAX:
        qk = qk * 1.44269504
        if not IS_MASKLESS:
            # pyre-fixme[61]: `invalid_mask` is defined in a matching `if not IS_MASKLESS` branch above.
            qk = tl.where(invalid_mask, qk, -1e6)
        m_ij = tl.maximum(m_i, tl.max(qk, 1))
        qk -= m_ij[:, None]
        act_qk = tl.math.exp2(qk)
        corr = tl.math.exp2(m_i - m_ij)
        l_ij = tl.sum(act_qk, 1)
        acc = acc * corr[:, None]
        l_i = l_i * corr + l_ij
        m_i = m_ij
    else:
        # pyrefly: ignore [bad-argument-type]
        scale_2d = scale[None] if len(scale.shape) == 0 else scale[:, None]
        silu = fast_silu(qk, True) * scale_2d
        if IS_MASKLESS:
            act_qk = silu
        else:
            # pyre-fixme[61]: `invalid_mask` is defined in a matching `if not IS_MASKLESS` branch above.
            act_qk = tl.where(invalid_mask, silu, 0)
    # doing LDS staging explicitly lets the backend use the ds_read_b64_tr path and keep
    # the accumulators in AGPRs instead of Loading V straight to registers
    tok_v = tlx.async_load(v_ptrs, v_local, mask=mask_kv[:, None])
    tlx.async_load_commit_group([tok_v])
    # pyrefly: ignore [bad-argument-type]
    tlx.async_load_wait_group(0)
    v = tlx.local_load(v_local)
    if get_use_rtz() is True:
        act_qk = act_qk.to(v.dtype, "rtz")
    else:
        act_qk = act_qk.to(v.dtype)
    acc += tl.dot(act_qk, v, allow_tf32=ALLOW_TF32)
    return acc, l_i, m_i


@triton.jit
def _tlx_gfx950_ragged_hstu_attn_fwd_compute(  # noqa C901
    Q,
    K,
    V,
    seq_offsets,
    TS,
    TW,
    PW,
    Bias,
    seq2_offsets,
    num_targets,
    attn_scale,
    Out,
    stride_qm,
    stride_qh,
    stride_kn,
    stride_kh,
    stride_vn,
    stride_vh,
    stride_ts,
    stride_om,
    M_buffer,
    alpha,
    Z,
    H,
    MAX_SEQ_LEN,
    DimQ,
    DimV,
    num_buckets,
    max_pos_ind,
    time_bucket_incr,
    time_bucket_div,
    time_delta,
    contextual_seq_len,
    max_attn_len,
    full_attn_size,
    off_z,
    off_h,
    pid,
    num_softmax_heads: tl.constexpr,
    INVALID_MASK_TYPE: tl.constexpr,
    CAUSAL: tl.constexpr,
    BUCKET_FN: tl.constexpr,
    ATTN_BIAS_TYPE: tl.constexpr,
    ATTN_SCALE_TYPE: tl.constexpr,
    USE_TIME_BIAS: tl.constexpr,
    USE_POS_BIAS: tl.constexpr,
    HAS_MAX_POS_IND: tl.constexpr,
    HAS_MULTIPLE_TARGETS: tl.constexpr,
    ALLOW_TF32: tl.constexpr,
    BLOCK_D_Q: tl.constexpr,
    BLOCK_D_V: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HAS_MAX_ATTN_LEN: tl.constexpr,
    HAS_CONTEXTUAL_SEQ_LEN: tl.constexpr,
    HAS_FULL_ATTN_SIZE: tl.constexpr,
):
    seq_start = tl.load(seq_offsets + off_z).to(tl.int64)
    off_h = off_h.to(tl.int64)
    off_z = off_z.to(tl.int64)
    seq_end = tl.load(seq_offsets + off_z + 1)
    seq_len = (seq_end - seq_start).to(tl.int32)
    start_m = pid * BLOCK_M
    if start_m < seq_len:
        if HAS_MULTIPLE_TARGETS:
            n_targets = tl.load(num_targets + off_z).to(tl.int32)
        else:
            n_targets = None

        # initialize offsets
        offs_m = start_m + tl.arange(0, BLOCK_M)
        offs_n = tl.arange(0, BLOCK_N)
        if ATTN_SCALE_TYPE == "none":
            scale = 1.0 / MAX_SEQ_LEN
        elif ATTN_SCALE_TYPE == "scalar":
            scale = tl.load(attn_scale).to(tl.float32)
        else:
            tl.static_assert(ATTN_SCALE_TYPE == "dynamic")
            scale = tl.load(attn_scale + seq_start + offs_m, mask=offs_m < seq_len).to(tl.float32)

        Q_block_ptr = tl.make_block_ptr(
            base=Q + off_h * stride_qh + seq_start * stride_qm,
            shape=(seq_len, BLOCK_D_Q),
            strides=(stride_qm, 1),
            offsets=(start_m, 0),
            block_shape=(BLOCK_M, BLOCK_D_Q),
            order=(1, 0),
        )
        mask_m = offs_m < seq_len
        if ATTN_BIAS_TYPE == "fused" and USE_TIME_BIAS:
            ts_0_ptrs = TS + off_z * stride_ts + offs_m
            ts_1_ptrs = TS + off_z * stride_ts + offs_n
            if CAUSAL:
                ts_0 = tl.load(ts_0_ptrs + 1, mask=mask_m)
            else:
                ts_0 = tl.load(ts_0_ptrs, mask=mask_m)
        elif ATTN_BIAS_TYPE == "separate":
            seq2_start = tl.load(seq2_offsets + off_z)
            bias_start = seq2_start * H + off_h * seq_len * seq_len
            off_bias = offs_m[:, None] * seq_len + offs_n[None, :]
            bias_ptrs = Bias + bias_start + off_bias

        q = tl.load(Q_block_ptr, boundary_check=(0, ), padding_option="zero")
        acc = tl.zeros([BLOCK_M, BLOCK_D_V], dtype=tl.float32)
        m_i, l_i = forward_softmax_common_preprocess(off_h, num_softmax_heads, BLOCK_M)

        # K/V are addressed with raw pointer arithmetic off these bases; every
        # block derives its own offsets from start_n, so there is no pointer to
        # advance between iterations.
        K_base = K + off_h * stride_kh + seq_start * stride_kn
        V_base = V + off_h * stride_vh + seq_start * stride_vn
        # Single-buffered LDS staging, allocated once and reused by every KV
        # block across all of the loops below.
        # pyrefly: ignore [bad-argument-type]
        lds_k = tlx.local_alloc((BLOCK_N, BLOCK_D_Q), tlx.dtype_of(K), 1)
        # pyrefly: ignore [bad-argument-type]
        lds_v = tlx.local_alloc((BLOCK_N, BLOCK_D_V), tlx.dtype_of(V), 1)
        if INVALID_MASK_TYPE == "lower_triangular":
            if HAS_MULTIPLE_TARGETS:
                uih_end = seq_len - n_targets
            else:
                uih_end = seq_len

            if HAS_CONTEXTUAL_SEQ_LEN > 0 and start_m < contextual_seq_len:
                # uih_end must be larger than start_m
                low = 0
                high = seq_len
            else:
                low = 0
                high = start_m + BLOCK_M
                if HAS_MAX_ATTN_LEN:
                    if (HAS_FULL_ATTN_SIZE > 0 and start_m + BLOCK_M >= uih_end - full_attn_size):
                        low = 0
                    else:
                        if start_m > uih_end:
                            low = uih_end - max_attn_len
                        else:
                            low = start_m - max_attn_len
                    if HAS_CONTEXTUAL_SEQ_LEN:
                        low = low if low > contextual_seq_len else 0
                    else:
                        low = low if low > 0 else 0
                if HAS_MULTIPLE_TARGETS:
                    uih_end = (uih_end + BLOCK_N - 1) // BLOCK_N * BLOCK_N
                    if uih_end < start_m:
                        high = seq_len - n_targets
        elif INVALID_MASK_TYPE == "none":
            if HAS_MULTIPLE_TARGETS:
                uih_end = seq_len - n_targets
            else:
                uih_end = seq_len
            low = 0
            high = uih_end
            if HAS_MAX_ATTN_LEN:
                low = start_m - max_attn_len
                low = low if low > 0 else 0
                high = start_m + BLOCK_M + max_attn_len
                high = high if high < uih_end else uih_end
        else:
            low = start_m
            high = seq_len
        if HAS_MAX_ATTN_LEN and HAS_CONTEXTUAL_SEQ_LEN:
            ctx_block_end = tl.cdiv(contextual_seq_len, BLOCK_N) * BLOCK_N
            # pyre-ignore[61]
            if low < ctx_block_end:
                low = ctx_block_end
            for start_n in range(0, contextual_seq_len, BLOCK_N):
                cur_offs_n = offs_n + start_n
                mask_n = cur_offs_n < seq_len
                if off_h + 1 < num_softmax_heads + 1:  # Softmax heads
                    acc, l_i, m_i = _tlx_gfx950_ragged_hstu_attn_fwd_one_block(
                        start_n=start_n,
                        seq_len=seq_len,
                        offs_m=offs_m,
                        offs_n=cur_offs_n,
                        mask_m=mask_m,
                        mask_n=mask_n,
                        q=q,
                        K_base=K_base,
                        V_base=V_base,
                        stride_kn=stride_kn,
                        stride_vn=stride_vn,
                        lds_k=lds_k,
                        lds_v=lds_v,
                        n_targets=n_targets if HAS_MULTIPLE_TARGETS else None,
                        ts_1_ptrs=(
                            # pyre-ignore[61]
                            ts_1_ptrs if ATTN_BIAS_TYPE == "fused" and USE_TIME_BIAS else None),
                        # pyre-ignore[61]
                        ts_0=ts_0 if ATTN_BIAS_TYPE == "fused" and USE_TIME_BIAS else None,
                        TW=TW,
                        PW=PW,
                        alpha=alpha,
                        scale=scale,
                        MAX_SEQ_LEN=MAX_SEQ_LEN,
                        num_buckets=num_buckets,
                        max_pos_ind=max_pos_ind,
                        max_attn_len=max_attn_len,
                        full_attn_size=full_attn_size,
                        time_bucket_incr=time_bucket_incr,
                        time_bucket_div=time_bucket_div,
                        time_delta=time_delta,
                        # pyre-ignore[61]
                        bias_ptrs=bias_ptrs if ATTN_BIAS_TYPE == "separate" else None,
                        contextual_seq_len=contextual_seq_len,
                        m_i=m_i,
                        acc=acc,
                        l_i=l_i,
                        # pyrefly: ignore [bad-argument-type]
                        IS_MASKLESS=False,
                        # pyrefly: ignore [bad-argument-type]
                        IS_SOFTMAX=True,
                        INVALID_MASK_TYPE=INVALID_MASK_TYPE,
                        CAUSAL=CAUSAL,
                        BUCKET_FN=BUCKET_FN,
                        ATTN_BIAS_TYPE=ATTN_BIAS_TYPE,
                        USE_TIME_BIAS=USE_TIME_BIAS,
                        USE_POS_BIAS=USE_POS_BIAS,
                        HAS_MAX_POS_IND=HAS_MAX_POS_IND,
                        HAS_MULTIPLE_TARGETS=HAS_MULTIPLE_TARGETS,
                        HAS_CONTEXTUAL_SEQ_LEN=HAS_CONTEXTUAL_SEQ_LEN,
                        HAS_MAX_ATTN_LEN=HAS_MAX_ATTN_LEN,
                        HAS_FULL_ATTN_SIZE=HAS_FULL_ATTN_SIZE,
                        ALLOW_TF32=ALLOW_TF32,
                        BLOCK_M=BLOCK_M,
                        BLOCK_N=BLOCK_N,
                        BLOCK_D_Q=BLOCK_D_Q,
                        BLOCK_D_V=BLOCK_D_V,
                    )
                else:  # SiLU heads
                    acc, l_i, m_i = _tlx_gfx950_ragged_hstu_attn_fwd_one_block(
                        start_n=start_n,
                        seq_len=seq_len,
                        offs_m=offs_m,
                        offs_n=cur_offs_n,
                        mask_m=mask_m,
                        mask_n=mask_n,
                        q=q,
                        K_base=K_base,
                        V_base=V_base,
                        stride_kn=stride_kn,
                        stride_vn=stride_vn,
                        lds_k=lds_k,
                        lds_v=lds_v,
                        n_targets=n_targets if HAS_MULTIPLE_TARGETS else None,
                        ts_1_ptrs=(
                            # pyre-ignore[61]
                            ts_1_ptrs if ATTN_BIAS_TYPE == "fused" and USE_TIME_BIAS else None),
                        # pyre-ignore[61]
                        ts_0=ts_0 if ATTN_BIAS_TYPE == "fused" and USE_TIME_BIAS else None,
                        TW=TW,
                        PW=PW,
                        alpha=alpha,
                        scale=scale,
                        MAX_SEQ_LEN=MAX_SEQ_LEN,
                        num_buckets=num_buckets,
                        max_pos_ind=max_pos_ind,
                        max_attn_len=max_attn_len,
                        full_attn_size=full_attn_size,
                        time_bucket_incr=time_bucket_incr,
                        time_bucket_div=time_bucket_div,
                        time_delta=time_delta,
                        # pyre-ignore[61]
                        bias_ptrs=bias_ptrs if ATTN_BIAS_TYPE == "separate" else None,
                        contextual_seq_len=contextual_seq_len,
                        m_i=m_i,
                        acc=acc,
                        l_i=l_i,
                        # pyrefly: ignore [bad-argument-type]
                        IS_MASKLESS=False,
                        # pyrefly: ignore [bad-argument-type]
                        IS_SOFTMAX=False,
                        INVALID_MASK_TYPE=INVALID_MASK_TYPE,
                        CAUSAL=CAUSAL,
                        BUCKET_FN=BUCKET_FN,
                        ATTN_BIAS_TYPE=ATTN_BIAS_TYPE,
                        USE_TIME_BIAS=USE_TIME_BIAS,
                        USE_POS_BIAS=USE_POS_BIAS,
                        HAS_MAX_POS_IND=HAS_MAX_POS_IND,
                        HAS_MULTIPLE_TARGETS=HAS_MULTIPLE_TARGETS,
                        HAS_CONTEXTUAL_SEQ_LEN=HAS_CONTEXTUAL_SEQ_LEN,
                        HAS_MAX_ATTN_LEN=HAS_MAX_ATTN_LEN,
                        HAS_FULL_ATTN_SIZE=HAS_FULL_ATTN_SIZE,
                        ALLOW_TF32=ALLOW_TF32,
                        BLOCK_M=BLOCK_M,
                        BLOCK_N=BLOCK_N,
                        BLOCK_D_Q=BLOCK_D_Q,
                        BLOCK_D_V=BLOCK_D_V,
                    )
        end_n = low
        if INVALID_MASK_TYPE == "lower_triangular":
            # Blocks fully below diagonal: start_n + BLOCK_N <= start_m
            # These blocks need no mask and no boundary check
            maskless_end = low + ((start_m - low) // BLOCK_N) * BLOCK_N
            # Clamp: maskless_end must be >= low and <= high
            # pyre-ignore[61]
            if maskless_end < low:
                # pyre-ignore[61]
                maskless_end = low
            # pyre-ignore[61]
            if maskless_end > high:
                # pyre-ignore[61]
                maskless_end = high
            if HAS_MULTIPLE_TARGETS:
                # When HAS_MULTIPLE_TARGETS, positions >= (seq_len - n_targets)
                # get clamped, which can make offs_n_minus_m == 0 for positions that
                # should be invalid. Limit maskless range so all KV positions are
                # below the clamping boundary.
                # pyre-ignore[61]
                maskless_end_mt = (low + ((seq_len - n_targets - low) // BLOCK_N) * BLOCK_N)
                # pyre-ignore[61]
                if maskless_end > maskless_end_mt:
                    # pyre-ignore[61]
                    maskless_end = maskless_end_mt

            if HAS_MAX_ATTN_LEN:
                # Tightest max_attn_len constraint from bottom row of Q block:
                # start_n >= start_m + BLOCK_M - 1 - max_attn_len
                max_attn_left = start_m + BLOCK_M - 1 - max_attn_len
                if max_attn_left <= 0:
                    # pyre-ignore[61]
                    maskless_left = low
                else:
                    maskless_left = (low + ((max_attn_left - low + BLOCK_N - 1) // BLOCK_N) * BLOCK_N)
                    # pyre-ignore[61]
                    if maskless_left < low:
                        # pyre-ignore[61]
                        maskless_left = low
            else:
                # pyre-ignore[61]
                maskless_left = low
            # Ensure maskless_left does not exceed maskless_end
            # pyre-ignore[61]
            if maskless_left > maskless_end:
                # pyre-ignore[61]
                maskless_left = maskless_end

            # Phase 1: Pre-maskless (low to maskless_left) - masked
            # pyre-ignore[61]
            for start_n in range(low, maskless_left, BLOCK_N):
                cur_offs_n = offs_n + start_n
                mask_n = cur_offs_n < seq_len
                if off_h + 1 < num_softmax_heads + 1:  # Softmax heads
                    acc, l_i, m_i = _tlx_gfx950_ragged_hstu_attn_fwd_one_block(
                        start_n=start_n,
                        seq_len=seq_len,
                        offs_m=offs_m,
                        offs_n=cur_offs_n,
                        mask_m=mask_m,
                        mask_n=mask_n,
                        q=q,
                        K_base=K_base,
                        V_base=V_base,
                        stride_kn=stride_kn,
                        stride_vn=stride_vn,
                        lds_k=lds_k,
                        lds_v=lds_v,
                        n_targets=n_targets if HAS_MULTIPLE_TARGETS else None,
                        ts_1_ptrs=(
                            # pyre-ignore[61]
                            ts_1_ptrs if ATTN_BIAS_TYPE == "fused" and USE_TIME_BIAS else None),
                        # pyre-ignore[61]
                        ts_0=ts_0 if ATTN_BIAS_TYPE == "fused" and USE_TIME_BIAS else None,
                        TW=TW,
                        PW=PW,
                        alpha=alpha,
                        scale=scale,
                        MAX_SEQ_LEN=MAX_SEQ_LEN,
                        num_buckets=num_buckets,
                        max_pos_ind=max_pos_ind,
                        time_bucket_incr=time_bucket_incr,
                        time_bucket_div=time_bucket_div,
                        time_delta=time_delta,
                        # pyre-ignore[61]
                        bias_ptrs=bias_ptrs if ATTN_BIAS_TYPE == "separate" else None,
                        contextual_seq_len=contextual_seq_len,
                        max_attn_len=max_attn_len,
                        full_attn_size=full_attn_size,
                        m_i=m_i,
                        acc=acc,
                        l_i=l_i,
                        # pyrefly: ignore [bad-argument-type]
                        IS_MASKLESS=False,
                        # pyrefly: ignore [bad-argument-type]
                        IS_SOFTMAX=True,
                        INVALID_MASK_TYPE=INVALID_MASK_TYPE,
                        CAUSAL=CAUSAL,
                        BUCKET_FN=BUCKET_FN,
                        ATTN_BIAS_TYPE=ATTN_BIAS_TYPE,
                        USE_TIME_BIAS=USE_TIME_BIAS,
                        USE_POS_BIAS=USE_POS_BIAS,
                        HAS_MAX_POS_IND=HAS_MAX_POS_IND,
                        HAS_MULTIPLE_TARGETS=HAS_MULTIPLE_TARGETS,
                        HAS_CONTEXTUAL_SEQ_LEN=HAS_CONTEXTUAL_SEQ_LEN,
                        HAS_MAX_ATTN_LEN=HAS_MAX_ATTN_LEN,
                        HAS_FULL_ATTN_SIZE=HAS_FULL_ATTN_SIZE,
                        ALLOW_TF32=ALLOW_TF32,
                        BLOCK_M=BLOCK_M,
                        BLOCK_N=BLOCK_N,
                        BLOCK_D_Q=BLOCK_D_Q,
                        BLOCK_D_V=BLOCK_D_V,
                    )
                else:  # SiLU heads
                    acc, l_i, m_i = _tlx_gfx950_ragged_hstu_attn_fwd_one_block(
                        start_n=start_n,
                        seq_len=seq_len,
                        offs_m=offs_m,
                        offs_n=cur_offs_n,
                        mask_m=mask_m,
                        mask_n=mask_n,
                        q=q,
                        K_base=K_base,
                        V_base=V_base,
                        stride_kn=stride_kn,
                        stride_vn=stride_vn,
                        lds_k=lds_k,
                        lds_v=lds_v,
                        n_targets=n_targets if HAS_MULTIPLE_TARGETS else None,
                        ts_1_ptrs=(
                            # pyre-ignore[61]
                            ts_1_ptrs if ATTN_BIAS_TYPE == "fused" and USE_TIME_BIAS else None),
                        # pyre-ignore[61]
                        ts_0=ts_0 if ATTN_BIAS_TYPE == "fused" and USE_TIME_BIAS else None,
                        TW=TW,
                        PW=PW,
                        alpha=alpha,
                        scale=scale,
                        MAX_SEQ_LEN=MAX_SEQ_LEN,
                        num_buckets=num_buckets,
                        max_pos_ind=max_pos_ind,
                        time_bucket_incr=time_bucket_incr,
                        time_bucket_div=time_bucket_div,
                        time_delta=time_delta,
                        # pyre-ignore[61]
                        bias_ptrs=bias_ptrs if ATTN_BIAS_TYPE == "separate" else None,
                        contextual_seq_len=contextual_seq_len,
                        max_attn_len=max_attn_len,
                        full_attn_size=full_attn_size,
                        m_i=m_i,
                        acc=acc,
                        l_i=l_i,
                        # pyrefly: ignore [bad-argument-type]
                        IS_MASKLESS=False,
                        # pyrefly: ignore [bad-argument-type]
                        IS_SOFTMAX=False,
                        INVALID_MASK_TYPE=INVALID_MASK_TYPE,
                        CAUSAL=CAUSAL,
                        BUCKET_FN=BUCKET_FN,
                        ATTN_BIAS_TYPE=ATTN_BIAS_TYPE,
                        USE_TIME_BIAS=USE_TIME_BIAS,
                        USE_POS_BIAS=USE_POS_BIAS,
                        HAS_MAX_POS_IND=HAS_MAX_POS_IND,
                        HAS_MULTIPLE_TARGETS=HAS_MULTIPLE_TARGETS,
                        HAS_CONTEXTUAL_SEQ_LEN=HAS_CONTEXTUAL_SEQ_LEN,
                        HAS_MAX_ATTN_LEN=HAS_MAX_ATTN_LEN,
                        HAS_FULL_ATTN_SIZE=HAS_FULL_ATTN_SIZE,
                        ALLOW_TF32=ALLOW_TF32,
                        BLOCK_M=BLOCK_M,
                        BLOCK_N=BLOCK_N,
                        BLOCK_D_Q=BLOCK_D_Q,
                        BLOCK_D_V=BLOCK_D_V,
                    )
                end_n += BLOCK_N

            # Phase 2: Maskless (maskless_left to maskless_end) - no masks needed
            # pyre-ignore[61]
            for start_n in range(maskless_left, maskless_end, BLOCK_N):
                cur_offs_n = offs_n + start_n
                if off_h + 1 < num_softmax_heads + 1:  # Softmax heads
                    acc, l_i, m_i = _tlx_gfx950_ragged_hstu_attn_fwd_one_block(
                        start_n=start_n,
                        seq_len=seq_len,
                        offs_m=offs_m,
                        offs_n=cur_offs_n,
                        mask_m=mask_m,
                        mask_n=mask_m,  # placeholder, unused when IS_MASKLESS=True
                        q=q,
                        K_base=K_base,
                        V_base=V_base,
                        stride_kn=stride_kn,
                        stride_vn=stride_vn,
                        lds_k=lds_k,
                        lds_v=lds_v,
                        n_targets=n_targets if HAS_MULTIPLE_TARGETS else None,
                        ts_1_ptrs=(
                            # pyre-ignore[61]
                            ts_1_ptrs if ATTN_BIAS_TYPE == "fused" and USE_TIME_BIAS else None),
                        # pyre-ignore[61]
                        ts_0=ts_0 if ATTN_BIAS_TYPE == "fused" and USE_TIME_BIAS else None,
                        TW=TW,
                        PW=PW,
                        alpha=alpha,
                        scale=scale,
                        MAX_SEQ_LEN=MAX_SEQ_LEN,
                        num_buckets=num_buckets,
                        max_pos_ind=max_pos_ind,
                        time_bucket_incr=time_bucket_incr,
                        time_bucket_div=time_bucket_div,
                        time_delta=time_delta,
                        # pyre-ignore[61]
                        bias_ptrs=bias_ptrs if ATTN_BIAS_TYPE == "separate" else None,
                        contextual_seq_len=contextual_seq_len,
                        max_attn_len=max_attn_len,
                        full_attn_size=full_attn_size,
                        m_i=m_i,
                        acc=acc,
                        l_i=l_i,
                        # pyrefly: ignore [bad-argument-type]
                        IS_MASKLESS=True,
                        # pyrefly: ignore [bad-argument-type]
                        IS_SOFTMAX=True,
                        INVALID_MASK_TYPE=INVALID_MASK_TYPE,
                        CAUSAL=CAUSAL,
                        BUCKET_FN=BUCKET_FN,
                        ATTN_BIAS_TYPE=ATTN_BIAS_TYPE,
                        USE_TIME_BIAS=USE_TIME_BIAS,
                        USE_POS_BIAS=USE_POS_BIAS,
                        HAS_MAX_POS_IND=HAS_MAX_POS_IND,
                        HAS_MULTIPLE_TARGETS=HAS_MULTIPLE_TARGETS,
                        HAS_CONTEXTUAL_SEQ_LEN=HAS_CONTEXTUAL_SEQ_LEN,
                        HAS_MAX_ATTN_LEN=HAS_MAX_ATTN_LEN,
                        HAS_FULL_ATTN_SIZE=HAS_FULL_ATTN_SIZE,
                        ALLOW_TF32=ALLOW_TF32,
                        BLOCK_M=BLOCK_M,
                        BLOCK_N=BLOCK_N,
                        BLOCK_D_Q=BLOCK_D_Q,
                        BLOCK_D_V=BLOCK_D_V,
                    )
                else:  # SiLU heads
                    acc, l_i, m_i = _tlx_gfx950_ragged_hstu_attn_fwd_one_block(
                        start_n=start_n,
                        seq_len=seq_len,
                        offs_m=offs_m,
                        offs_n=cur_offs_n,
                        mask_m=mask_m,
                        mask_n=mask_m,  # placeholder, unused when IS_MASKLESS=True
                        q=q,
                        K_base=K_base,
                        V_base=V_base,
                        stride_kn=stride_kn,
                        stride_vn=stride_vn,
                        lds_k=lds_k,
                        lds_v=lds_v,
                        n_targets=n_targets if HAS_MULTIPLE_TARGETS else None,
                        ts_1_ptrs=(
                            # pyre-ignore[61]
                            ts_1_ptrs if ATTN_BIAS_TYPE == "fused" and USE_TIME_BIAS else None),
                        # pyre-ignore[61]
                        ts_0=ts_0 if ATTN_BIAS_TYPE == "fused" and USE_TIME_BIAS else None,
                        TW=TW,
                        PW=PW,
                        alpha=alpha,
                        scale=scale,
                        MAX_SEQ_LEN=MAX_SEQ_LEN,
                        num_buckets=num_buckets,
                        max_pos_ind=max_pos_ind,
                        time_bucket_incr=time_bucket_incr,
                        time_bucket_div=time_bucket_div,
                        time_delta=time_delta,
                        # pyre-ignore[61]
                        bias_ptrs=bias_ptrs if ATTN_BIAS_TYPE == "separate" else None,
                        contextual_seq_len=contextual_seq_len,
                        max_attn_len=max_attn_len,
                        full_attn_size=full_attn_size,
                        m_i=m_i,
                        acc=acc,
                        l_i=l_i,
                        # pyrefly: ignore [bad-argument-type]
                        IS_MASKLESS=True,
                        # pyrefly: ignore [bad-argument-type]
                        IS_SOFTMAX=False,
                        INVALID_MASK_TYPE=INVALID_MASK_TYPE,
                        CAUSAL=CAUSAL,
                        BUCKET_FN=BUCKET_FN,
                        ATTN_BIAS_TYPE=ATTN_BIAS_TYPE,
                        USE_TIME_BIAS=USE_TIME_BIAS,
                        USE_POS_BIAS=USE_POS_BIAS,
                        HAS_MAX_POS_IND=HAS_MAX_POS_IND,
                        HAS_MULTIPLE_TARGETS=HAS_MULTIPLE_TARGETS,
                        HAS_CONTEXTUAL_SEQ_LEN=HAS_CONTEXTUAL_SEQ_LEN,
                        HAS_MAX_ATTN_LEN=HAS_MAX_ATTN_LEN,
                        HAS_FULL_ATTN_SIZE=HAS_FULL_ATTN_SIZE,
                        ALLOW_TF32=ALLOW_TF32,
                        BLOCK_M=BLOCK_M,
                        BLOCK_N=BLOCK_N,
                        BLOCK_D_Q=BLOCK_D_Q,
                        BLOCK_D_V=BLOCK_D_V,
                    )
                end_n += BLOCK_N

            # Phase 3: Post-maskless (maskless_end to high) - masked (diagonal region)
            # pyre-ignore[61]
            for start_n in range(maskless_end, high, BLOCK_N):
                cur_offs_n = offs_n + start_n
                mask_n = cur_offs_n < seq_len
                if off_h + 1 < num_softmax_heads + 1:  # Softmax heads
                    acc, l_i, m_i = _tlx_gfx950_ragged_hstu_attn_fwd_one_block(
                        start_n=start_n,
                        seq_len=seq_len,
                        offs_m=offs_m,
                        offs_n=cur_offs_n,
                        mask_m=mask_m,
                        mask_n=mask_n,
                        q=q,
                        K_base=K_base,
                        V_base=V_base,
                        stride_kn=stride_kn,
                        stride_vn=stride_vn,
                        lds_k=lds_k,
                        lds_v=lds_v,
                        n_targets=n_targets if HAS_MULTIPLE_TARGETS else None,
                        ts_1_ptrs=(
                            # pyre-ignore[61]
                            ts_1_ptrs if ATTN_BIAS_TYPE == "fused" and USE_TIME_BIAS else None),
                        # pyre-ignore[61]
                        ts_0=ts_0 if ATTN_BIAS_TYPE == "fused" and USE_TIME_BIAS else None,
                        TW=TW,
                        PW=PW,
                        alpha=alpha,
                        scale=scale,
                        MAX_SEQ_LEN=MAX_SEQ_LEN,
                        num_buckets=num_buckets,
                        max_pos_ind=max_pos_ind,
                        time_bucket_incr=time_bucket_incr,
                        time_bucket_div=time_bucket_div,
                        time_delta=time_delta,
                        # pyre-ignore[61]
                        bias_ptrs=bias_ptrs if ATTN_BIAS_TYPE == "separate" else None,
                        contextual_seq_len=contextual_seq_len,
                        max_attn_len=max_attn_len,
                        full_attn_size=full_attn_size,
                        m_i=m_i,
                        acc=acc,
                        l_i=l_i,
                        # pyrefly: ignore [bad-argument-type]
                        IS_MASKLESS=False,
                        # pyrefly: ignore [bad-argument-type]
                        IS_SOFTMAX=True,
                        INVALID_MASK_TYPE=INVALID_MASK_TYPE,
                        CAUSAL=CAUSAL,
                        BUCKET_FN=BUCKET_FN,
                        ATTN_BIAS_TYPE=ATTN_BIAS_TYPE,
                        USE_TIME_BIAS=USE_TIME_BIAS,
                        USE_POS_BIAS=USE_POS_BIAS,
                        HAS_MAX_POS_IND=HAS_MAX_POS_IND,
                        HAS_MULTIPLE_TARGETS=HAS_MULTIPLE_TARGETS,
                        HAS_CONTEXTUAL_SEQ_LEN=HAS_CONTEXTUAL_SEQ_LEN,
                        HAS_MAX_ATTN_LEN=HAS_MAX_ATTN_LEN,
                        HAS_FULL_ATTN_SIZE=HAS_FULL_ATTN_SIZE,
                        ALLOW_TF32=ALLOW_TF32,
                        BLOCK_M=BLOCK_M,
                        BLOCK_N=BLOCK_N,
                        BLOCK_D_Q=BLOCK_D_Q,
                        BLOCK_D_V=BLOCK_D_V,
                    )
                else:  # SiLU heads
                    acc, l_i, m_i = _tlx_gfx950_ragged_hstu_attn_fwd_one_block(
                        start_n=start_n,
                        seq_len=seq_len,
                        offs_m=offs_m,
                        offs_n=cur_offs_n,
                        mask_m=mask_m,
                        mask_n=mask_n,
                        q=q,
                        K_base=K_base,
                        V_base=V_base,
                        stride_kn=stride_kn,
                        stride_vn=stride_vn,
                        lds_k=lds_k,
                        lds_v=lds_v,
                        n_targets=n_targets if HAS_MULTIPLE_TARGETS else None,
                        ts_1_ptrs=(
                            # pyre-ignore[61]
                            ts_1_ptrs if ATTN_BIAS_TYPE == "fused" and USE_TIME_BIAS else None),
                        # pyre-ignore[61]
                        ts_0=ts_0 if ATTN_BIAS_TYPE == "fused" and USE_TIME_BIAS else None,
                        TW=TW,
                        PW=PW,
                        alpha=alpha,
                        scale=scale,
                        MAX_SEQ_LEN=MAX_SEQ_LEN,
                        num_buckets=num_buckets,
                        max_pos_ind=max_pos_ind,
                        time_bucket_incr=time_bucket_incr,
                        time_bucket_div=time_bucket_div,
                        time_delta=time_delta,
                        # pyre-ignore[61]
                        bias_ptrs=bias_ptrs if ATTN_BIAS_TYPE == "separate" else None,
                        contextual_seq_len=contextual_seq_len,
                        max_attn_len=max_attn_len,
                        full_attn_size=full_attn_size,
                        m_i=m_i,
                        acc=acc,
                        l_i=l_i,
                        # pyrefly: ignore [bad-argument-type]
                        IS_MASKLESS=False,
                        # pyrefly: ignore [bad-argument-type]
                        IS_SOFTMAX=False,
                        INVALID_MASK_TYPE=INVALID_MASK_TYPE,
                        CAUSAL=CAUSAL,
                        BUCKET_FN=BUCKET_FN,
                        ATTN_BIAS_TYPE=ATTN_BIAS_TYPE,
                        USE_TIME_BIAS=USE_TIME_BIAS,
                        USE_POS_BIAS=USE_POS_BIAS,
                        HAS_MAX_POS_IND=HAS_MAX_POS_IND,
                        HAS_MULTIPLE_TARGETS=HAS_MULTIPLE_TARGETS,
                        HAS_CONTEXTUAL_SEQ_LEN=HAS_CONTEXTUAL_SEQ_LEN,
                        HAS_MAX_ATTN_LEN=HAS_MAX_ATTN_LEN,
                        HAS_FULL_ATTN_SIZE=HAS_FULL_ATTN_SIZE,
                        ALLOW_TF32=ALLOW_TF32,
                        BLOCK_M=BLOCK_M,
                        BLOCK_N=BLOCK_N,
                        BLOCK_D_Q=BLOCK_D_Q,
                        BLOCK_D_V=BLOCK_D_V,
                    )
                end_n += BLOCK_N
        else:
            # upper_triangular or other: existing loop unchanged
            # pyre-ignore[61]
            for start_n in range(low, high, BLOCK_N):
                cur_offs_n = offs_n + start_n
                mask_n = cur_offs_n < seq_len
                if off_h + 1 < num_softmax_heads + 1:  # Softmax heads
                    acc, l_i, m_i = _tlx_gfx950_ragged_hstu_attn_fwd_one_block(
                        start_n=start_n,
                        seq_len=seq_len,
                        offs_m=offs_m,
                        offs_n=cur_offs_n,
                        mask_m=mask_m,
                        mask_n=mask_n,
                        q=q,
                        K_base=K_base,
                        V_base=V_base,
                        stride_kn=stride_kn,
                        stride_vn=stride_vn,
                        lds_k=lds_k,
                        lds_v=lds_v,
                        n_targets=n_targets if HAS_MULTIPLE_TARGETS else None,
                        ts_1_ptrs=(
                            # pyre-ignore[61]
                            ts_1_ptrs if ATTN_BIAS_TYPE == "fused" and USE_TIME_BIAS else None),
                        # pyre-ignore[61]
                        ts_0=ts_0 if ATTN_BIAS_TYPE == "fused" and USE_TIME_BIAS else None,
                        TW=TW,
                        PW=PW,
                        alpha=alpha,
                        scale=scale,
                        MAX_SEQ_LEN=MAX_SEQ_LEN,
                        num_buckets=num_buckets,
                        max_pos_ind=max_pos_ind,
                        time_bucket_incr=time_bucket_incr,
                        time_bucket_div=time_bucket_div,
                        time_delta=time_delta,
                        # pyre-ignore[61]
                        bias_ptrs=bias_ptrs if ATTN_BIAS_TYPE == "separate" else None,
                        contextual_seq_len=contextual_seq_len,
                        max_attn_len=max_attn_len,
                        full_attn_size=full_attn_size,
                        m_i=m_i,
                        acc=acc,
                        l_i=l_i,
                        # pyrefly: ignore [bad-argument-type]
                        IS_MASKLESS=False,
                        # pyrefly: ignore [bad-argument-type]
                        IS_SOFTMAX=True,
                        INVALID_MASK_TYPE=INVALID_MASK_TYPE,
                        CAUSAL=CAUSAL,
                        BUCKET_FN=BUCKET_FN,
                        ATTN_BIAS_TYPE=ATTN_BIAS_TYPE,
                        USE_TIME_BIAS=USE_TIME_BIAS,
                        USE_POS_BIAS=USE_POS_BIAS,
                        HAS_MAX_POS_IND=HAS_MAX_POS_IND,
                        HAS_MULTIPLE_TARGETS=HAS_MULTIPLE_TARGETS,
                        HAS_CONTEXTUAL_SEQ_LEN=HAS_CONTEXTUAL_SEQ_LEN,
                        HAS_MAX_ATTN_LEN=HAS_MAX_ATTN_LEN,
                        HAS_FULL_ATTN_SIZE=HAS_FULL_ATTN_SIZE,
                        ALLOW_TF32=ALLOW_TF32,
                        BLOCK_M=BLOCK_M,
                        BLOCK_N=BLOCK_N,
                        BLOCK_D_Q=BLOCK_D_Q,
                        BLOCK_D_V=BLOCK_D_V,
                    )
                else:  # SiLU heads
                    acc, l_i, m_i = _tlx_gfx950_ragged_hstu_attn_fwd_one_block(
                        start_n=start_n,
                        seq_len=seq_len,
                        offs_m=offs_m,
                        offs_n=cur_offs_n,
                        mask_m=mask_m,
                        mask_n=mask_n,
                        q=q,
                        K_base=K_base,
                        V_base=V_base,
                        stride_kn=stride_kn,
                        stride_vn=stride_vn,
                        lds_k=lds_k,
                        lds_v=lds_v,
                        n_targets=n_targets if HAS_MULTIPLE_TARGETS else None,
                        ts_1_ptrs=(
                            # pyre-ignore[61]
                            ts_1_ptrs if ATTN_BIAS_TYPE == "fused" and USE_TIME_BIAS else None),
                        # pyre-ignore[61]
                        ts_0=ts_0 if ATTN_BIAS_TYPE == "fused" and USE_TIME_BIAS else None,
                        TW=TW,
                        PW=PW,
                        alpha=alpha,
                        scale=scale,
                        MAX_SEQ_LEN=MAX_SEQ_LEN,
                        num_buckets=num_buckets,
                        max_pos_ind=max_pos_ind,
                        time_bucket_incr=time_bucket_incr,
                        time_bucket_div=time_bucket_div,
                        time_delta=time_delta,
                        # pyre-ignore[61]
                        bias_ptrs=bias_ptrs if ATTN_BIAS_TYPE == "separate" else None,
                        contextual_seq_len=contextual_seq_len,
                        max_attn_len=max_attn_len,
                        full_attn_size=full_attn_size,
                        m_i=m_i,
                        acc=acc,
                        l_i=l_i,
                        # pyrefly: ignore [bad-argument-type]
                        IS_MASKLESS=False,
                        # pyrefly: ignore [bad-argument-type]
                        IS_SOFTMAX=False,
                        INVALID_MASK_TYPE=INVALID_MASK_TYPE,
                        CAUSAL=CAUSAL,
                        BUCKET_FN=BUCKET_FN,
                        ATTN_BIAS_TYPE=ATTN_BIAS_TYPE,
                        USE_TIME_BIAS=USE_TIME_BIAS,
                        USE_POS_BIAS=USE_POS_BIAS,
                        HAS_MAX_POS_IND=HAS_MAX_POS_IND,
                        HAS_MULTIPLE_TARGETS=HAS_MULTIPLE_TARGETS,
                        HAS_CONTEXTUAL_SEQ_LEN=HAS_CONTEXTUAL_SEQ_LEN,
                        HAS_MAX_ATTN_LEN=HAS_MAX_ATTN_LEN,
                        HAS_FULL_ATTN_SIZE=HAS_FULL_ATTN_SIZE,
                        ALLOW_TF32=ALLOW_TF32,
                        BLOCK_M=BLOCK_M,
                        BLOCK_N=BLOCK_N,
                        BLOCK_D_Q=BLOCK_D_Q,
                        BLOCK_D_V=BLOCK_D_V,
                    )
                end_n += BLOCK_N

        if HAS_MULTIPLE_TARGETS and INVALID_MASK_TYPE == "lower_triangular":
            # pyre-ignore[61]
            if uih_end < start_m:
                low_delta = start_m
                # When high (= seq_len - n_targets) is not block-aligned, the main
                # loop's last block may extend past high into the target key region,
                # potentially overlapping with the diagonal. Avoid reprocessing keys
                # already covered by the main loop by starting from end_n instead.
                if end_n > start_m:
                    low_delta = end_n
                high_delta = start_m + BLOCK_M
                for start_delta in tl.range(
                        # pyrefly: ignore [bad-argument-type]
                        low_delta,
                        high_delta,
                        BLOCK_N,
                        # pyrefly: ignore [bad-argument-type]
                        num_stages=1,
                ):
                    cur_offs_n = offs_n + start_delta
                    mask_n = cur_offs_n < seq_len
                    if off_h + 1 < num_softmax_heads + 1:  # Softmax heads
                        acc, l_i, m_i = _tlx_gfx950_ragged_hstu_attn_fwd_one_block(
                            start_n=start_delta,
                            seq_len=seq_len,
                            offs_m=offs_m,
                            offs_n=cur_offs_n,
                            mask_m=mask_m,
                            mask_n=mask_n,
                            q=q,
                            K_base=K_base,
                            V_base=V_base,
                            stride_kn=stride_kn,
                            stride_vn=stride_vn,
                            lds_k=lds_k,
                            lds_v=lds_v,
                            n_targets=n_targets if HAS_MULTIPLE_TARGETS else None,
                            ts_1_ptrs=(
                                # pyre-ignore[61]
                                ts_1_ptrs if ATTN_BIAS_TYPE == "fused" and USE_TIME_BIAS else None),
                            ts_0=(
                                # pyre-ignore[61]
                                ts_0 if ATTN_BIAS_TYPE == "fused" and USE_TIME_BIAS else None),
                            TW=TW,
                            PW=PW,
                            alpha=alpha,
                            scale=scale,
                            MAX_SEQ_LEN=MAX_SEQ_LEN,
                            num_buckets=num_buckets,
                            max_pos_ind=max_pos_ind,
                            time_bucket_incr=time_bucket_incr,
                            time_bucket_div=time_bucket_div,
                            time_delta=time_delta,
                            # pyre-ignore[61]
                            bias_ptrs=bias_ptrs if ATTN_BIAS_TYPE == "separate" else None,
                            contextual_seq_len=contextual_seq_len,
                            max_attn_len=max_attn_len,
                            full_attn_size=full_attn_size,
                            m_i=m_i,
                            acc=acc,
                            l_i=l_i,
                            # pyrefly: ignore [bad-argument-type]
                            IS_MASKLESS=False,
                            # pyrefly: ignore [bad-argument-type]
                            IS_SOFTMAX=True,
                            INVALID_MASK_TYPE=INVALID_MASK_TYPE,
                            CAUSAL=CAUSAL,
                            BUCKET_FN=BUCKET_FN,
                            ATTN_BIAS_TYPE=ATTN_BIAS_TYPE,
                            USE_TIME_BIAS=USE_TIME_BIAS,
                            USE_POS_BIAS=USE_POS_BIAS,
                            HAS_MAX_POS_IND=HAS_MAX_POS_IND,
                            HAS_MULTIPLE_TARGETS=HAS_MULTIPLE_TARGETS,
                            HAS_CONTEXTUAL_SEQ_LEN=HAS_CONTEXTUAL_SEQ_LEN,
                            HAS_MAX_ATTN_LEN=HAS_MAX_ATTN_LEN,
                            HAS_FULL_ATTN_SIZE=HAS_FULL_ATTN_SIZE,
                            ALLOW_TF32=ALLOW_TF32,
                            BLOCK_M=BLOCK_M,
                            BLOCK_N=BLOCK_N,
                            BLOCK_D_Q=BLOCK_D_Q,
                            BLOCK_D_V=BLOCK_D_V,
                        )
                    else:  # SiLU heads
                        acc, l_i, m_i = _tlx_gfx950_ragged_hstu_attn_fwd_one_block(
                            start_n=start_delta,
                            seq_len=seq_len,
                            offs_m=offs_m,
                            offs_n=cur_offs_n,
                            mask_m=mask_m,
                            mask_n=mask_n,
                            q=q,
                            K_base=K_base,
                            V_base=V_base,
                            stride_kn=stride_kn,
                            stride_vn=stride_vn,
                            lds_k=lds_k,
                            lds_v=lds_v,
                            n_targets=n_targets if HAS_MULTIPLE_TARGETS else None,
                            ts_1_ptrs=(
                                # pyre-ignore[61]
                                ts_1_ptrs if ATTN_BIAS_TYPE == "fused" and USE_TIME_BIAS else None),
                            ts_0=(
                                # pyre-ignore[61]
                                ts_0 if ATTN_BIAS_TYPE == "fused" and USE_TIME_BIAS else None),
                            TW=TW,
                            PW=PW,
                            alpha=alpha,
                            scale=scale,
                            MAX_SEQ_LEN=MAX_SEQ_LEN,
                            num_buckets=num_buckets,
                            max_pos_ind=max_pos_ind,
                            time_bucket_incr=time_bucket_incr,
                            time_bucket_div=time_bucket_div,
                            time_delta=time_delta,
                            # pyre-ignore[61]
                            bias_ptrs=bias_ptrs if ATTN_BIAS_TYPE == "separate" else None,
                            contextual_seq_len=contextual_seq_len,
                            max_attn_len=max_attn_len,
                            full_attn_size=full_attn_size,
                            m_i=m_i,
                            acc=acc,
                            l_i=l_i,
                            # pyrefly: ignore [bad-argument-type]
                            IS_MASKLESS=False,
                            # pyrefly: ignore [bad-argument-type]
                            IS_SOFTMAX=False,
                            INVALID_MASK_TYPE=INVALID_MASK_TYPE,
                            CAUSAL=CAUSAL,
                            BUCKET_FN=BUCKET_FN,
                            ATTN_BIAS_TYPE=ATTN_BIAS_TYPE,
                            USE_TIME_BIAS=USE_TIME_BIAS,
                            USE_POS_BIAS=USE_POS_BIAS,
                            HAS_MAX_POS_IND=HAS_MAX_POS_IND,
                            HAS_MULTIPLE_TARGETS=HAS_MULTIPLE_TARGETS,
                            HAS_CONTEXTUAL_SEQ_LEN=HAS_CONTEXTUAL_SEQ_LEN,
                            HAS_MAX_ATTN_LEN=HAS_MAX_ATTN_LEN,
                            HAS_FULL_ATTN_SIZE=HAS_FULL_ATTN_SIZE,
                            ALLOW_TF32=ALLOW_TF32,
                            BLOCK_M=BLOCK_M,
                            BLOCK_N=BLOCK_N,
                            BLOCK_D_Q=BLOCK_D_Q,
                            BLOCK_D_V=BLOCK_D_V,
                        )

        # Finalize accumulator based on head type
        if num_softmax_heads > 0:
            acc = forward_epilogue(
                acc,
                l_i,
                m_i,
                offs_m,
                seq_len,
                num_softmax_heads,
                off_h,
                M_buffer,
                seq_start,
                BLOCK_M,
            )

        # rematerialize offsets to save registers
        start_m = pid * BLOCK_M
        offs_m = start_m + tl.arange(0, BLOCK_M)
        offs_v_d = tl.arange(0, BLOCK_D_V)
        off_o = Out + seq_start * stride_om + off_h * DimV
        out_ptrs = off_o + offs_m[:, None] * stride_om + offs_v_d[None, :]
        tl.store(out_ptrs, acc, mask=(offs_m < seq_len)[:, None])


@triton.autotune(
    configs=_get_fw_configs(),
    key=[
        "AUTOTUNE_Z",
        "H",
        "AUTOTUNE_MAX_SEQ_LEN",
        "DimQ",
        "DimV",
        "BUCKET_FN",
        "ATTN_BIAS_TYPE",
    ],
)
@triton.jit
def _tlx_gfx950_ragged_hstu_attn_fwd(  # noqa C901
    Q,
    K,
    V,
    seq_offsets,
    TS,
    TW,
    PW,
    Bias,
    seq2_offsets,
    num_targets,
    attn_scale,
    Out,
    M_buffer,
    stride_qm,
    stride_qh,
    stride_kn,
    stride_kh,
    stride_vn,
    stride_vh,
    stride_ts,
    stride_om,
    alpha,
    Z,
    AUTOTUNE_Z,
    H,
    MAX_SEQ_LEN,
    AUTOTUNE_MAX_SEQ_LEN,  # Quantized MAX_SEQ_LEN used as an autotuning key
    DimQ,
    DimV,
    num_buckets,
    max_pos_ind,
    time_bucket_incr,
    time_bucket_div,
    time_delta,
    contextual_seq_len,
    max_attn_len,
    full_attn_size,
    num_softmax_heads,
    INVALID_MASK_TYPE: tl.constexpr,
    CAUSAL: tl.constexpr,
    BUCKET_FN: tl.constexpr,
    ATTN_BIAS_TYPE: tl.constexpr,
    ATTN_SCALE_TYPE: tl.constexpr,
    USE_TIME_BIAS: tl.constexpr,
    USE_POS_BIAS: tl.constexpr,
    HAS_MAX_POS_IND: tl.constexpr,
    HAS_MULTIPLE_TARGETS: tl.constexpr,
    ALLOW_TF32: tl.constexpr,
    BLOCK_D_Q: tl.constexpr,
    BLOCK_D_V: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HAS_MAX_ATTN_LEN: tl.constexpr,
    HAS_CONTEXTUAL_SEQ_LEN: tl.constexpr,
    HAS_FULL_ATTN_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    off_hz = tl.program_id(1)

    n_tile_num = tl.cdiv(MAX_SEQ_LEN, BLOCK_M)
    pid, off_hz = pid_swizzle(pid, off_hz, n_tile_num, H * Z)

    off_z = off_hz // H
    off_h = off_hz % H
    _tlx_gfx950_ragged_hstu_attn_fwd_compute(
        Q=Q,
        K=K,
        V=V,
        seq_offsets=seq_offsets,
        TS=TS,
        TW=TW,
        PW=PW,
        Bias=Bias,
        seq2_offsets=seq2_offsets,
        num_targets=num_targets,
        attn_scale=attn_scale,
        Out=Out,
        M_buffer=M_buffer,
        stride_qm=stride_qm,
        stride_qh=stride_qh,
        stride_kn=stride_kn,
        stride_kh=stride_kh,
        stride_vn=stride_vn,
        stride_vh=stride_vh,
        stride_ts=stride_ts,
        stride_om=stride_om,
        alpha=alpha,
        Z=Z,
        H=H,
        MAX_SEQ_LEN=MAX_SEQ_LEN,
        DimQ=DimQ,
        DimV=DimV,
        num_buckets=num_buckets,
        max_pos_ind=max_pos_ind,
        time_bucket_incr=time_bucket_incr,
        time_bucket_div=time_bucket_div,
        time_delta=time_delta,
        contextual_seq_len=contextual_seq_len,
        max_attn_len=max_attn_len,
        full_attn_size=full_attn_size,
        off_z=off_z,
        off_h=off_h,
        pid=pid,
        num_softmax_heads=num_softmax_heads,
        INVALID_MASK_TYPE=INVALID_MASK_TYPE,
        CAUSAL=CAUSAL,
        BUCKET_FN=BUCKET_FN,
        ATTN_BIAS_TYPE=ATTN_BIAS_TYPE,
        ATTN_SCALE_TYPE=ATTN_SCALE_TYPE,
        USE_TIME_BIAS=USE_TIME_BIAS,
        USE_POS_BIAS=USE_POS_BIAS,
        HAS_MAX_POS_IND=HAS_MAX_POS_IND,
        HAS_MULTIPLE_TARGETS=HAS_MULTIPLE_TARGETS,
        ALLOW_TF32=ALLOW_TF32,
        BLOCK_D_Q=BLOCK_D_Q,
        BLOCK_D_V=BLOCK_D_V,
        HAS_MAX_ATTN_LEN=HAS_MAX_ATTN_LEN,
        HAS_CONTEXTUAL_SEQ_LEN=HAS_CONTEXTUAL_SEQ_LEN,
        HAS_FULL_ATTN_SIZE=HAS_FULL_ATTN_SIZE,
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
    )


_FWD_CONFIGS = _get_fw_configs()
_FWD_SMOKE_CONFIGS = [
    config for config in _FWD_CONFIGS if config.kwargs["BLOCK_M"] == 64 and config.kwargs["BLOCK_N"] == 32
    and config.kwargs["matrix_instr_nonkdim"] == 16 and config.num_stages == 1 and config.num_warps == 4
]
assert len(_FWD_SMOKE_CONFIGS) == 1

_tlx_gfx950_ragged_hstu_attn_fwd_jit = _tlx_gfx950_ragged_hstu_attn_fwd
_tlx_gfx950_ragged_hstu_attn_fwd = triton_autotune(
    configs=_FWD_CONFIGS,
    key=[
        "AUTOTUNE_Z",
        "H",
        "AUTOTUNE_MAX_SEQ_LEN",
        "DimQ",
        "DimV",
        "BUCKET_FN",
        "ATTN_BIAS_TYPE",
    ],
)(_tlx_gfx950_ragged_hstu_attn_fwd_jit.fn)
_tlx_gfx950_ragged_hstu_attn_fwd_smoke = triton_autotune(
    configs=_FWD_SMOKE_CONFIGS,
    key=[
        "AUTOTUNE_Z",
        "H",
        "AUTOTUNE_MAX_SEQ_LEN",
        "DimQ",
        "DimV",
        "BUCKET_FN",
        "ATTN_BIAS_TYPE",
    ],
)(_tlx_gfx950_ragged_hstu_attn_fwd_jit.fn)

# The public operator selects the reduced smoke space for correctness tests.
# Direct kernel/performance callers retain the full space by default.
_SPACE = "full"


@maybe_register_custom_op("hammer::tlx_gfx950_ragged_hstu_attn_fwd", mutates_args=())
def tlx_gfx950_ragged_attention_fwd(
    N: int,
    alpha: float,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    seq_offsets: torch.Tensor,
    invalid_attn_mask_type: str,
    num_targets: Optional[torch.Tensor],
    attn_scale: Optional[torch.Tensor],
    max_attn_len: int,
    contextual_seq_len: int,
    full_attn_size: int,
    num_softmax_heads: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    assert invalid_attn_mask_type in [
        "lower_triangular",
        "upper_triangular",
        "none",
    ], f"Invalid {invalid_attn_mask_type=}"
    if invalid_attn_mask_type != "lower_triangular":
        assert contextual_seq_len == 0
        assert full_attn_size == 0
        if invalid_attn_mask_type != "none":
            assert max_attn_len == 0
    # Plain causal SiLU attention is `hstu_cross_attn` with q and KV offsets equal and causal=True; that kernel is
    # double-buffered with a three-VALU SiLU, masks only diagonal blocks and launches the longest causal tiles first.
    if (invalid_attn_mask_type == "lower_triangular" and num_targets is None and not contextual_seq_len
            and not max_attn_len and not full_attn_size and num_softmax_heads == 0
            and (attn_scale is None or attn_scale.ndim == 0) and q.shape[2] == v.shape[2] and q.shape[2] in (64, 128)):
        if attn_scale is None:
            attn_scale = torch.full((), 1.0 / N, dtype=torch.float32, device=q.device)
        out, _ = _tlx_gfx950_cross_attn_fwd_impl(N, alpha, q, k, v, seq_offsets, seq_offsets, N, attn_scale, 1,
                                                 causal=True)
        return out, torch.empty(1, dtype=torch.float32, device=v.device)
    Z = seq_offsets.numel() - 1
    AUTOTUNE_Z = prev_power_of_2(Z)
    L, H, DimQ = q.shape
    _, _, DimV = v.shape

    out_buffer: Optional[torch.Tensor] = None
    M_buffer: torch.Tensor
    if num_softmax_heads > 0:
        out = torch.empty((L, H, DimV), dtype=v.dtype, device=v.device)
        out_buffer = out.view(-1)
        M_buffer = torch.empty((L, num_softmax_heads), dtype=torch.float32, device=v.device)
    else:
        out = torch.empty_like(v)
        out_buffer = out.view(-1)
        M_buffer = torch.empty(1, dtype=torch.float32, device=v.device)

    max_attn_len = max_attn_len or 0
    contextual_seq_len = contextual_seq_len or 0
    full_attn_size = full_attn_size or 0
    has_multiple_targets = num_targets is not None
    has_contextual_seq_len = contextual_seq_len > 0
    has_max_attn_len = max_attn_len > 0
    has_full_attn_size = full_attn_size > 0
    attn_scale_type: str = "none"
    if attn_scale is not None:
        if attn_scale.ndim == 0:
            attn_scale_type = "scalar"
        else:
            attn_scale_type = "dynamic"

    if L == 0:
        if num_softmax_heads > 0:
            M = torch.empty(0, num_softmax_heads, dtype=torch.float32, device=v.device)
        else:
            M = torch.empty(1, dtype=torch.float32, device=v.device)
        return out, M

    grid = lambda meta: (  # noqa E731
        triton.cdiv(N, meta["BLOCK_M"]),
        Z * H,
    )
    fwd_kernel = _tlx_gfx950_ragged_hstu_attn_fwd if _SPACE == "full" else _tlx_gfx950_ragged_hstu_attn_fwd_smoke
    fwd_kernel[grid](
        Q=q,
        K=k,
        V=v,
        seq_offsets=seq_offsets,
        TS=None,
        TW=None,
        PW=None,
        Bias=None,
        seq2_offsets=None,
        num_targets=num_targets,
        attn_scale=attn_scale,
        Out=out_buffer,
        M_buffer=M_buffer,
        stride_qm=q.stride(0),
        stride_qh=q.stride(1),
        stride_kn=k.stride(0),
        stride_kh=k.stride(1),
        stride_vn=v.stride(0),
        stride_vh=v.stride(1),
        stride_ts=None,
        stride_om=H * DimV,
        alpha=alpha,
        Z=Z,
        AUTOTUNE_Z=AUTOTUNE_Z,
        H=H,
        MAX_SEQ_LEN=N,
        AUTOTUNE_MAX_SEQ_LEN=autotune_max_seq_len(N),
        DimQ=DimQ,
        DimV=DimV,
        num_buckets=None,
        max_pos_ind=None,
        time_bucket_incr=None,
        time_bucket_div=None,
        time_delta=None,
        contextual_seq_len=contextual_seq_len,
        max_attn_len=max_attn_len,
        full_attn_size=full_attn_size,
        num_softmax_heads=num_softmax_heads,
        INVALID_MASK_TYPE=invalid_attn_mask_type,
        CAUSAL=None,
        BUCKET_FN="none",
        ATTN_BIAS_TYPE="none",
        ATTN_SCALE_TYPE=attn_scale_type,
        USE_TIME_BIAS=False,
        USE_POS_BIAS=False,
        HAS_MAX_POS_IND=False,
        HAS_MULTIPLE_TARGETS=has_multiple_targets,
        ALLOW_TF32=torch.backends.cuda.matmul.allow_tf32,
        BLOCK_D_Q=DimQ,
        BLOCK_D_V=DimV,
        HAS_CONTEXTUAL_SEQ_LEN=has_contextual_seq_len,
        HAS_MAX_ATTN_LEN=has_max_attn_len,
        HAS_FULL_ATTN_SIZE=has_full_attn_size,
    )

    if num_softmax_heads > 0:
        M = M_buffer
    else:
        # Create a dummy M tensor with valid memory for kernel pointer arithmetic
        M = torch.empty(1, dtype=torch.float32, device=v.device)

    return out, M


class TlxGfx950RaggedAttentionFunction(torch.autograd.Function):

    @staticmethod
    # pyre-ignore[14]
    def forward(
        ctx,
        N: int,
        alpha: float,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        seq_offsets: torch.Tensor,
        invalid_attn_mask_type: str,
        num_targets: Optional[torch.Tensor],
        attn_scale: Optional[torch.Tensor],
        attn_bias: Optional[torch.Tensor],
        seq2_offsets: Optional[torch.Tensor],
        max_attn_len: int,
        contextual_seq_len: int,
        sort_by_length: bool,
        full_attn_size: int,
        num_softmax_heads: int,
    ) -> torch.Tensor:
        sort_by_length_indices = None
        if sort_by_length:
            seq_lengths = seq_offsets[1:] - seq_offsets[:-1]
            _, sort_by_length_indices = torch.sort(seq_lengths, descending=True, stable=False)
        saved_tensors = [q, k, v, seq_offsets]
        if num_targets is not None:
            saved_tensors.append(num_targets)
        if attn_scale is not None:
            saved_tensors.append(attn_scale)
        assert attn_bias is None
        assert seq2_offsets is None
        if sort_by_length_indices is not None:
            saved_tensors.append(sort_by_length_indices)
        ctx.alpha = alpha
        ctx.invalid_attn_mask_type = invalid_attn_mask_type
        ctx.has_multiple_targets = num_targets is not None
        ctx.has_attn_scale = attn_scale is not None
        ctx.max_attn_len = max_attn_len
        ctx.full_attn_size = full_attn_size
        ctx.N = N
        ctx.contextual_seq_len = contextual_seq_len
        ctx.sort_by_length = sort_by_length
        ctx.num_softmax_heads = num_softmax_heads
        ctx.save_for_backward(*saved_tensors)
        out, M = tlx_gfx950_ragged_attention_fwd(
            N=N,
            alpha=alpha,
            q=q,
            k=k,
            v=v,
            seq_offsets=seq_offsets,
            invalid_attn_mask_type=invalid_attn_mask_type,
            num_targets=num_targets,
            attn_scale=attn_scale,
            max_attn_len=max_attn_len,
            contextual_seq_len=contextual_seq_len,
            full_attn_size=full_attn_size,
            num_softmax_heads=num_softmax_heads,
        )
        ctx.M = M
        ctx.out = out if num_softmax_heads > 0 else None
        return out

    @staticmethod
    # pyre-ignore[14]
    def backward(
        ctx, dout: torch.Tensor
    ) -> Tuple[
            None,
            None,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
    ]:
        with torch.inference_mode():
            q, k, v, seq_offsets = ctx.saved_tensors[:4]
            idx = 4
            if ctx.has_multiple_targets:
                num_targets = ctx.saved_tensors[idx]
                idx += 1
            else:
                num_targets = None
            if ctx.has_attn_scale:
                attn_scale = ctx.saved_tensors[idx]
                idx += 1
            else:
                attn_scale = None
            if ctx.sort_by_length:
                sort_by_length_indices = ctx.saved_tensors[idx]
            else:
                sort_by_length_indices = None

            dq = torch.empty_like(q)
            dk = torch.empty_like(k)
            dv = torch.empty_like(v)
            kv_parallel = getattr(ctx, "kv_parallel", None)
            if kv_parallel is None:
                kv_parallel = (ctx.N >= 2048 and ctx.invalid_attn_mask_type == "lower_triangular"
                               and ctx.has_multiple_targets and ctx.contextual_seq_len == 0 and ctx.max_attn_len == 0
                               and ctx.full_attn_size == 0 and ctx.num_softmax_heads == 0 and not ctx.sort_by_length
                               and getattr(ctx, "native_mfma_dq_warps", 0) == 0)
            tlx_gfx950_ragged_attention_bwd(
                dout=dout,
                q=q,
                k=k,
                v=v,
                dq=dq,
                dk=dk,
                dv=dv,
                seq_offsets=seq_offsets,
                num_targets=num_targets,
                attn_scale=attn_scale,
                N=ctx.N,
                alpha=ctx.alpha,
                max_attn_len=ctx.max_attn_len,
                invalid_attn_mask_type=ctx.invalid_attn_mask_type,
                contextual_seq_len=ctx.contextual_seq_len,
                sort_by_length_indices=sort_by_length_indices,
                full_attn_size=ctx.full_attn_size,
                native_mfma_dq_warps=getattr(ctx, "native_mfma_dq_warps", 0),
                kv_parallel=kv_parallel,
                fa_schedule=getattr(ctx, "fa_schedule", False),
                fa_schedule_block_n=getattr(ctx, "fa_schedule_block_n", 128),
                fa_schedule_direct_qdo_g2l=getattr(ctx, "fa_schedule_direct_qdo_g2l", False),
                fa_schedule_mask_peel=getattr(ctx, "fa_schedule_mask_peel", False),
                fa_schedule_resident_k_score=getattr(ctx, "fa_schedule_resident_k_score", False),
                fa_schedule_dr_resident=getattr(ctx, "fa_schedule_dr_resident", False),
                fa_schedule_early_do_t=getattr(ctx, "fa_schedule_early_do_t", False),
                num_softmax_heads=ctx.num_softmax_heads,
                M=ctx.M,
                Out=ctx.out,
            )
            return (
                None,
                None,
                dq,
                dk,
                dv,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
            )


class TlxGfx950RaggedAttentionNativeMFMA4WaveFunction(TlxGfx950RaggedAttentionFunction):

    @staticmethod
    # pyre-ignore[14]
    def backward(ctx, dout: torch.Tensor):
        ctx.native_mfma_dq_warps = 4
        return TlxGfx950RaggedAttentionFunction.backward(ctx, dout)


class TlxGfx950RaggedAttentionNativeMFMA8WaveFunction(TlxGfx950RaggedAttentionFunction):

    @staticmethod
    # pyre-ignore[14]
    def backward(ctx, dout: torch.Tensor):
        ctx.native_mfma_dq_warps = 8
        return TlxGfx950RaggedAttentionFunction.backward(ctx, dout)


class TlxGfx950RaggedAttentionKVParallelFunction(TlxGfx950RaggedAttentionFunction):

    @staticmethod
    # pyre-ignore[14]
    def backward(ctx, dout: torch.Tensor):
        ctx.kv_parallel = True
        return TlxGfx950RaggedAttentionFunction.backward(ctx, dout)


class TlxGfx950RaggedAttentionKVParallelNativeMFMA4WaveFunction(TlxGfx950RaggedAttentionFunction):

    @staticmethod
    # pyre-ignore[14]
    def backward(ctx, dout: torch.Tensor):
        ctx.native_mfma_dq_warps = 4
        ctx.kv_parallel = True
        return TlxGfx950RaggedAttentionFunction.backward(ctx, dout)


class TlxGfx950RaggedAttentionKVParallelFAScheduleFunction(TlxGfx950RaggedAttentionFunction):

    @staticmethod
    # pyre-ignore[14]
    def backward(ctx, dout: torch.Tensor):
        ctx.native_mfma_dq_warps = 4
        ctx.kv_parallel = True
        ctx.fa_schedule = True
        return TlxGfx950RaggedAttentionFunction.backward(ctx, dout)


class TlxGfx950RaggedAttentionKVParallelFAScheduleDirectQDOG2LFunction(TlxGfx950RaggedAttentionFunction):

    @staticmethod
    # pyre-ignore[14]
    def backward(ctx, dout: torch.Tensor):
        ctx.native_mfma_dq_warps = 4
        ctx.kv_parallel = True
        ctx.fa_schedule = True
        ctx.fa_schedule_direct_qdo_g2l = True
        return TlxGfx950RaggedAttentionFunction.backward(ctx, dout)


class TlxGfx950RaggedAttentionKVParallelFAScheduleMaskPeelFunction(TlxGfx950RaggedAttentionFunction):

    @staticmethod
    # pyre-ignore[14]
    def backward(ctx, dout: torch.Tensor):
        ctx.native_mfma_dq_warps = 4
        ctx.kv_parallel = True
        ctx.fa_schedule = True
        ctx.fa_schedule_direct_qdo_g2l = True
        ctx.fa_schedule_mask_peel = True
        return TlxGfx950RaggedAttentionFunction.backward(ctx, dout)


class TlxGfx950RaggedAttentionKVParallelFAScheduleMaskPeelResidentKFunction(TlxGfx950RaggedAttentionFunction):

    @staticmethod
    # pyre-ignore[14]
    def backward(ctx, dout: torch.Tensor):
        ctx.native_mfma_dq_warps = 4
        ctx.kv_parallel = True
        ctx.fa_schedule = True
        ctx.fa_schedule_direct_qdo_g2l = True
        ctx.fa_schedule_mask_peel = True
        ctx.fa_schedule_resident_k_score = True
        return TlxGfx950RaggedAttentionFunction.backward(ctx, dout)


class TlxGfx950RaggedAttentionKVParallelFAScheduleMaskPeelResidentKDRResidentFunction(TlxGfx950RaggedAttentionFunction):

    @staticmethod
    # pyre-ignore[14]
    def backward(ctx, dout: torch.Tensor):
        ctx.native_mfma_dq_warps = 4
        ctx.kv_parallel = True
        ctx.fa_schedule = True
        ctx.fa_schedule_direct_qdo_g2l = True
        ctx.fa_schedule_mask_peel = True
        ctx.fa_schedule_resident_k_score = True
        ctx.fa_schedule_dr_resident = True
        return TlxGfx950RaggedAttentionFunction.backward(ctx, dout)


class TlxGfx950RaggedAttentionKVParallelFAScheduleMaskPeelResidentKDREarlyDOTFunction(TlxGfx950RaggedAttentionFunction):

    @staticmethod
    # pyre-ignore[14]
    def backward(ctx, dout: torch.Tensor):
        ctx.native_mfma_dq_warps = 4
        ctx.kv_parallel = True
        ctx.fa_schedule = True
        ctx.fa_schedule_direct_qdo_g2l = True
        ctx.fa_schedule_mask_peel = True
        ctx.fa_schedule_resident_k_score = True
        ctx.fa_schedule_dr_resident = True
        ctx.fa_schedule_early_do_t = True
        return TlxGfx950RaggedAttentionFunction.backward(ctx, dout)


class TlxGfx950RaggedAttentionKVParallelFAScheduleBN256Function(TlxGfx950RaggedAttentionFunction):

    @staticmethod
    # pyre-ignore[14]
    def backward(ctx, dout: torch.Tensor):
        ctx.native_mfma_dq_warps = 4
        ctx.kv_parallel = True
        ctx.fa_schedule = True
        ctx.fa_schedule_block_n = 256
        return TlxGfx950RaggedAttentionFunction.backward(ctx, dout)


class TlxGfx950RaggedAttentionKVParallelFAScheduleBN256DirectQDOG2LFunction(TlxGfx950RaggedAttentionFunction):

    @staticmethod
    # pyre-ignore[14]
    def backward(ctx, dout: torch.Tensor):
        ctx.native_mfma_dq_warps = 4
        ctx.kv_parallel = True
        ctx.fa_schedule = True
        ctx.fa_schedule_block_n = 256
        ctx.fa_schedule_direct_qdo_g2l = True
        return TlxGfx950RaggedAttentionFunction.backward(ctx, dout)


def tlx_gfx950_ragged_attention_relative_bias_fwd(
    N: int,
    alpha: float,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    seq_offsets: torch.Tensor,
    invalid_attn_mask_type: str,
    timestamps: torch.Tensor,
    ts_weights: torch.Tensor,
    pos_weights: torch.Tensor,
    causal: bool,
    num_buckets: int,
    time_bucket_fn: str,
    time_bucket_incr: float,
    time_bucket_div: float,
    time_delta: float,
    max_pos_ind: Optional[int],
    num_targets: Optional[torch.Tensor],
    attn_scale: Optional[torch.Tensor],
    relative_bias_type: str,
    max_attn_len: int,
    use_time_bias: bool,
    use_pos_bias: bool,
    contextual_seq_len: int,
    full_attn_size: int,
    num_softmax_heads: int = 0,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    Z = timestamps.size(0)
    AUTOTUNE_Z = prev_power_of_2(Z)
    N = timestamps.size(1) - 1
    has_multiple_targets = num_targets is not None
    has_max_pos_id = max_pos_ind is not None
    has_contextual_seq_len = contextual_seq_len > 0
    has_max_attn_len = max_attn_len > 0
    has_full_attn_size = full_attn_size > 0
    attn_scale_type: str = "none"
    if attn_scale is not None:
        if attn_scale.ndim == 0:
            attn_scale_type = "scalar"
        else:
            attn_scale_type = "dynamic"

    L, H, DimQ = q.shape
    _, _, DimV = v.shape

    out_buffer: Optional[torch.Tensor] = None
    M_buffer: torch.Tensor
    if num_softmax_heads > 0:
        out = torch.empty((L, H, DimV), dtype=v.dtype, device=v.device)
        out_buffer = out.view(-1)
        M_buffer = torch.empty((L, num_softmax_heads), dtype=torch.float32, device=v.device)
    else:
        out = torch.empty_like(v)
        out_buffer = out.view(-1)
        M_buffer = torch.empty(1, dtype=torch.float32, device=v.device)

    if L == 0:
        if num_softmax_heads > 0:
            M = torch.empty(0, num_softmax_heads, dtype=torch.float32, device=v.device)
        else:
            M = torch.empty(1, dtype=torch.float32, device=v.device)
        return out, M

    grid = lambda meta: (  # noqa E731
        triton.cdiv(N, meta["BLOCK_M"]),
        Z * H,
    )

    _tlx_gfx950_ragged_hstu_attn_fwd[grid](
        Q=q,
        K=k,
        V=v,
        seq_offsets=seq_offsets,
        TS=timestamps,
        TW=ts_weights,
        PW=pos_weights,
        Bias=None,
        seq2_offsets=None,
        num_targets=num_targets,
        attn_scale=attn_scale,
        Out=out_buffer,
        M_buffer=M_buffer,
        stride_qm=q.stride(0),
        stride_qh=q.stride(1),
        stride_kn=k.stride(0),
        stride_kh=k.stride(1),
        stride_vn=v.stride(0),
        stride_vh=v.stride(1),
        stride_ts=timestamps.stride(0),
        stride_om=H * DimV,
        alpha=alpha,
        Z=Z,
        AUTOTUNE_Z=AUTOTUNE_Z,
        H=H,
        MAX_SEQ_LEN=N,
        AUTOTUNE_MAX_SEQ_LEN=autotune_max_seq_len(N),
        DimQ=DimQ,
        DimV=DimV,
        num_buckets=num_buckets,
        max_pos_ind=max_pos_ind,
        time_bucket_incr=time_bucket_incr,
        time_bucket_div=time_bucket_div,
        time_delta=time_delta,
        contextual_seq_len=contextual_seq_len,
        max_attn_len=max_attn_len,
        full_attn_size=full_attn_size,
        INVALID_MASK_TYPE=invalid_attn_mask_type,
        CAUSAL=causal,
        BUCKET_FN=time_bucket_fn,
        ATTN_BIAS_TYPE="fused",
        ATTN_SCALE_TYPE=attn_scale_type,
        USE_TIME_BIAS=use_time_bias,
        USE_POS_BIAS=use_pos_bias,
        HAS_MAX_POS_IND=has_max_pos_id,
        HAS_MULTIPLE_TARGETS=has_multiple_targets,
        ALLOW_TF32=torch.backends.cuda.matmul.allow_tf32,
        BLOCK_D_Q=DimQ,
        BLOCK_D_V=DimV,
        HAS_MAX_ATTN_LEN=has_max_attn_len,
        HAS_CONTEXTUAL_SEQ_LEN=has_contextual_seq_len,
        HAS_FULL_ATTN_SIZE=has_full_attn_size,
        num_softmax_heads=num_softmax_heads,
    )

    if num_softmax_heads > 0:
        M = M_buffer
    else:
        M = torch.empty(1, dtype=torch.float32, device=v.device)

    return out, M


class TlxGfx950RaggedAttentionRelativeBiasFunction(torch.autograd.Function):

    @staticmethod
    # pyre-ignore[14]
    def forward(
        ctx,
        N: int,
        alpha: float,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        seq_offsets: torch.Tensor,
        invalid_attn_mask_type: str,
        timestamps: torch.Tensor,
        ts_weights: torch.Tensor,
        pos_weights: torch.Tensor,
        causal: bool,
        num_buckets: int,
        time_bucket_fn: str,
        time_bucket_incr: float,
        time_bucket_div: float,
        time_delta: float,
        max_pos_ind: Optional[int],
        num_targets: Optional[torch.Tensor],
        attn_scale: Optional[torch.Tensor],
        relative_bias_type: str,
        max_attn_len: int,
        contextual_seq_len: int,
        sort_by_length: bool,
        full_attn_size: int,
        num_softmax_heads: int = 0,
    ) -> torch.Tensor:
        use_time_bias = relative_bias_type == "TIME" or relative_bias_type == "ALL"
        use_pos_bias = relative_bias_type == "POSITION" or relative_bias_type == "ALL"
        sort_by_length_indices = None
        if sort_by_length:
            seq_lengths = seq_offsets[1:] - seq_offsets[:-1]
            _, sort_by_length_indices = torch.sort(seq_lengths, descending=True, stable=False)
        saved_tensors: List[torch.Tensor] = [
            timestamps,
            ts_weights,
            pos_weights,
            q,
            k,
            v,
            seq_offsets,
        ]
        if num_targets is not None:
            saved_tensors.append(num_targets)
        if attn_scale is not None:
            saved_tensors.append(attn_scale)
        if sort_by_length_indices is not None:
            saved_tensors.append(sort_by_length_indices)
        ctx.save_for_backward(*saved_tensors)
        ctx.alpha = alpha
        ctx.invalid_attn_mask_type = invalid_attn_mask_type
        ctx.has_multiple_targets = num_targets is not None
        ctx.has_attn_scale = attn_scale is not None
        ctx.max_pos_ind = max_pos_ind
        ctx.N = N
        ctx.num_buckets = num_buckets
        ctx.time_bucket_fn = time_bucket_fn
        ctx.time_bucket_incr = time_bucket_incr
        ctx.time_bucket_div = time_bucket_div
        ctx.causal = causal
        ctx.time_delta = time_delta
        ctx.use_time_bias = use_time_bias
        ctx.use_pos_bias = use_pos_bias
        ctx.max_attn_len = max_attn_len
        ctx.full_attn_size = full_attn_size
        ctx.contextual_seq_len = contextual_seq_len
        ctx.sort_by_length = sort_by_length
        ctx.num_softmax_heads = num_softmax_heads
        out, M = tlx_gfx950_ragged_attention_relative_bias_fwd(
            N=N,
            alpha=alpha,
            q=q,
            k=k,
            v=v,
            seq_offsets=seq_offsets,
            invalid_attn_mask_type=invalid_attn_mask_type,
            timestamps=timestamps,
            ts_weights=ts_weights,
            pos_weights=pos_weights,
            causal=causal,
            num_buckets=num_buckets,
            time_bucket_fn=time_bucket_fn,
            time_bucket_incr=time_bucket_incr,
            time_bucket_div=time_bucket_div,
            time_delta=time_delta,
            max_pos_ind=max_pos_ind,
            num_targets=num_targets,
            attn_scale=attn_scale,
            relative_bias_type=relative_bias_type,
            max_attn_len=max_attn_len,
            use_time_bias=use_time_bias,
            use_pos_bias=use_pos_bias,
            contextual_seq_len=contextual_seq_len,
            full_attn_size=full_attn_size,
            num_softmax_heads=num_softmax_heads,
        )
        ctx.M = M
        ctx.out = out if num_softmax_heads > 0 else None
        return out

    @staticmethod
    # pyre-ignore[14]
    def backward(ctx, *args):  # pyre-ignore[3]
        raise NotImplementedError("the relative-bias backward is not ported yet: it needs "
                                  "_attn_bias_bwd and triton_ragged_attention_relative_bias_bwd "
                                  "from hammer/ops/triton/triton_ragged_hstu_attention.py.")


@tlx_gfx950_ragged_attention_fwd.register_fake
@tlx_gfx950_ragged_attention_fwd.register_kernel("cpu")
def _tlx_gfx950_ragged_attention_fwd_fake(
    N: int,
    alpha: float,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    seq_offsets: torch.Tensor,
    invalid_attn_mask_type: str,
    num_targets: Optional[torch.Tensor],
    attn_scale: Optional[torch.Tensor],
    max_attn_len: int,
    contextual_seq_len: int,
    full_attn_size: int,
    num_softmax_heads: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    L, H, _ = q.shape
    _, _, DimV = v.shape
    out = torch.empty((L, H, DimV), dtype=v.dtype, device=v.device)
    if num_softmax_heads > 0:
        M = torch.empty((L, num_softmax_heads), dtype=torch.float32, device=v.device)
    else:
        M = torch.empty(1, dtype=torch.float32, device=v.device)
    return out, M


# -----------------------------------------------------------------------------
# Backward variants and public entry points
# -----------------------------------------------------------------------------
#
# The autograd Functions above differ only in which backward schedule they pick,
# so callers that just want "the gfx950 TLX HSTU kernel" go through
# `tlx_gfx950_hstu_mha` and name a variant. Same shape as the sibling
# `tlx_bw_hstu_attention.tlx_bw_hstu_mha` so both can be driven from one harness.

BWD_VARIANTS = {
    "default":
    TlxGfx950RaggedAttentionFunction,
    "native_mfma_4wave":
    TlxGfx950RaggedAttentionNativeMFMA4WaveFunction,
    "native_mfma_8wave":
    TlxGfx950RaggedAttentionNativeMFMA8WaveFunction,
    "kv_parallel":
    TlxGfx950RaggedAttentionKVParallelFunction,
    "kv_parallel_native_mfma_4wave": (TlxGfx950RaggedAttentionKVParallelNativeMFMA4WaveFunction),
    "kv_parallel_fa_schedule":
    TlxGfx950RaggedAttentionKVParallelFAScheduleFunction,
    "kv_parallel_fa_schedule_direct_qdo_g2l": (TlxGfx950RaggedAttentionKVParallelFAScheduleDirectQDOG2LFunction),
    "kv_parallel_fa_schedule_mask_peel": (TlxGfx950RaggedAttentionKVParallelFAScheduleMaskPeelFunction),
    "kv_parallel_fa_schedule_mask_peel_resident_k":
    (TlxGfx950RaggedAttentionKVParallelFAScheduleMaskPeelResidentKFunction),
    "kv_parallel_fa_schedule_mask_peel_resident_k_dr_resident":
    (TlxGfx950RaggedAttentionKVParallelFAScheduleMaskPeelResidentKDRResidentFunction),
    "kv_parallel_fa_schedule_mask_peel_resident_k_dr_early_do_t":
    (TlxGfx950RaggedAttentionKVParallelFAScheduleMaskPeelResidentKDREarlyDOTFunction),
    "kv_parallel_fa_schedule_bn256": (TlxGfx950RaggedAttentionKVParallelFAScheduleBN256Function),
    "kv_parallel_fa_schedule_bn256_direct_qdo_g2l":
    (TlxGfx950RaggedAttentionKVParallelFAScheduleBN256DirectQDOG2LFunction),
}

# Cumulative tip of the schedule stack: resident-K mask-peel + register-resident
# dR + preloaded dO transpose.
DEFAULT_BWD_VARIANT: str = "kv_parallel_fa_schedule_mask_peel_resident_k_dr_early_do_t"


def tlx_gfx950_hstu_mha(
    max_seq_len: int,
    alpha: float,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    seq_offsets: torch.Tensor,
    attn_scale: Optional[torch.Tensor] = None,
    num_targets: Optional[torch.Tensor] = None,
    invalid_attn_mask_type: str = "lower_triangular",
    max_attn_len: int = 0,
    contextual_seq_len: int = 0,
    full_attn_size: int = 0,
    sort_by_length: bool = False,
    num_softmax_heads: int = 0,
    bwd_variant: str = DEFAULT_BWD_VARIANT,
) -> torch.Tensor:
    """gfx950 TLX ragged HSTU attention (fwd + bwd) as a single callable.

    `bwd_variant` selects the backward schedule; it has no effect on the
    forward. See `BWD_VARIANTS` for the list.
    """
    try:
        autograd_fn = BWD_VARIANTS[bwd_variant]
    except KeyError:
        raise ValueError(f"unknown bwd_variant {bwd_variant!r}; "
                         f"expected one of {sorted(BWD_VARIANTS)}") from None
    return autograd_fn.apply(
        max_seq_len,
        alpha,
        q,
        k,
        v,
        seq_offsets,
        invalid_attn_mask_type,
        num_targets,
        attn_scale,
        None,  # attn_bias
        None,  # seq2_offsets
        max_attn_len,
        contextual_seq_len,
        sort_by_length,
        full_attn_size,
        num_softmax_heads,
    )


def hstu_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    seq_offsets: torch.Tensor,
    max_seq_len: int,
    alpha: float,
    causal: bool = True,
    attn_scale: Optional[torch.Tensor] = None,
    num_targets: Optional[torch.Tensor] = None,
    max_attn_len: int = 0,
    contextual_seq_len: int = 0,
    *,
    space: str = "full",
) -> torch.Tensor:
    """HSTU ragged attention over ``(total_tokens, H, HEAD_DIM)``.

    The fully interleaved gfx950 backward is selected for causal D=128
    attention, with or without targets and with a scalar or default attention
    scale. Other supported shapes use the general backward.
    ``space="full"`` uses the complete forward autotune space, while
    ``space="smoke"`` uses one representative configuration for correctness.
    """
    if not causal:
        raise ValueError("hstu_attn is causal-only; causal=False is not implemented")
    if space not in ("full", "smoke"):
        raise ValueError(f"hstu_attn does not provide space={space!r}")
    global _SPACE
    _SPACE = space
    # Without targets, N <= 128 is a single FA-schedule KV block: the general backward's one launch is as fast as
    # the FA schedule's three (dQ scratch zeroing, backward, dQ conversion).
    use_fa_schedule = ((attn_scale is None or attn_scale.ndim == 0) and max_attn_len == 0 and contextual_seq_len == 0
                       and q.shape[-1] == 128 and v.shape[-1] == 128 and (num_targets is not None or max_seq_len > 128))
    bwd_variant = DEFAULT_BWD_VARIANT if use_fa_schedule else "default"
    return tlx_gfx950_hstu_mha(
        max_seq_len=max_seq_len,
        alpha=alpha,
        q=q,
        k=k,
        v=v,
        seq_offsets=seq_offsets,
        attn_scale=attn_scale,
        num_targets=num_targets,
        max_attn_len=max_attn_len,
        contextual_seq_len=contextual_seq_len,
        bwd_variant=bwd_variant,
    )
