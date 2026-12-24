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
"""gfx950 HSTU cross attention backward, for ``gfx950.py``.

`_tlx_gfx950_cross_attn_bwd_impl` computes dQ, dK and dV with the generic
`_tlx_gfx950_cross_attn_bwd` kernel (also its reduce-dQ variant), the
split-softmax kernels or the pipeline backward of `_backward_pipeline`, as
`bwd_variant` selects; `backward_route` selects the softmax fast paths of
`_backward_small` and `_backward_retained`.
"""

from typing import List, Optional, Tuple

import torch

# @manual=//triton:triton
import triton

# @manual=//triton:triton
import triton.language as tl

# @manual=//triton:triton
import triton.language.extra.tlx as tlx
from ._backward_pipeline import _tlx_gfx950_cross_attn_v3_ttgir_bwd
from ._backward_small import coarse_softmax_backward, compact_softmax_backward, small_softmax_backward
from ._backward_retained import retained_softmax_backward
from ..hstu_attn._util import backward_softmax_activation_scaled_alpha
from ._util import (
    _attn_bwd_preprocess,
    _space_autotune,
    autotune_max_seq_len,
    backward_common_preprocess,
    backward_d_silu_activation,
    backward_d_softmax_activation,
    backward_silu_activation,
    backward_valid_mask,
    next_power_of_2,
    switch_to_contiguous_if_needed,
    target_common_preprocess,
    uih_common_preprocess,
)

SPLIT_SOFTMAX_DKDV_BLOCK_M: int = 64
SPLIT_SOFTMAX_DKDV_BLOCK_N: int = 128
SPLIT_SOFTMAX_DKDV_NUM_WARPS: int = 4
SPLIT_SOFTMAX_DKDV_MATRIX_INSTR_NONKDIM: int = 16
SPLIT_SOFTMAX_DKDV_WAVES_PER_EU: int = 1
SPLIT_SOFTMAX_DKDV_NUM_STAGES: int = 1
SPLIT_SOFTMAX_DQ_BLOCK_M: int = 64
SPLIT_SOFTMAX_DQ_BLOCK_N: int = 128
SPLIT_SOFTMAX_DQ_NUM_WARPS: int = 4
SPLIT_SOFTMAX_DQ_MATRIX_INSTR_NONKDIM: int = 16
SPLIT_SOFTMAX_DQ_WAVES_PER_EU: int = 1
SPLIT_SOFTMAX_DQ_NUM_STAGES: int = 1


@triton.jit
def _compute_bwd_reduce_dq_offsets(
    H,
    G,
    BLOCK_N,
    seq_offsets_q,
    seq_offsets,
    max_seq_len,
    TRUNCATE_METHOD: tl.constexpr,
):
    off_hz = tl.program_id(0)
    off_z = off_hz // H
    off_h = off_hz % H
    off_h_kv = off_h // G
    start_n = tl.program_id(1) * BLOCK_N
    seq_start_kv = tl.load(seq_offsets + off_z).to(tl.int32)
    seq_end_kv = tl.load(seq_offsets + off_z + 1).to(tl.int32)
    seq_len_kv = (seq_end_kv - seq_start_kv).to(tl.int32)
    # Truncate to last max_seq_len KV tokens if actual seq len exceeds max_seq_len
    if TRUNCATE_METHOD != "none":
        truncated_len = tl.minimum(seq_len_kv, max_seq_len.to(tl.int32))
        if TRUNCATE_METHOD == "keep_last":
            seq_start_kv = seq_start_kv + (seq_len_kv - truncated_len)
        seq_len_kv = truncated_len
    seq_start_q = tl.load(seq_offsets_q + off_z).to(tl.int32)
    seq_end_q = tl.load(seq_offsets_q + off_z + 1).to(tl.int32)
    seq_len_q = (seq_end_q - seq_start_q).to(tl.int32)

    return (
        off_h,
        off_h_kv,
        start_n,
        seq_start_kv,
        seq_len_kv,
        seq_start_q,
        seq_len_q,
        off_z,
    )


def _bwd_pre_hook_redq(nargs):
    """
    The redq variant reduces DQ through memory:
    - DQ: many KV blocks accumulate into the same Q rows, so it must be zeroed.
    - DK, DV: each instance owns distinct K/V rows and uses tl.store, except
      under GQA without PER_KV_HEAD, where Q heads sharing a KV head collide.
    """
    if "DQ" in nargs:
        nargs["DQ"].zero_()
        if nargs["TRUNCATE_METHOD"] != "none":
            # When truncating KV, we need to zero out the entire dk/dv tensor
            nargs["DK"].zero_()
            if not nargs["SHARED_KV"]:
                nargs["DV"].zero_()
    # When G > 1 (GQA), multiple Q heads write to the same K/V head,
    # so dk/dv must be zero-initialized for atomic accumulation
    if nargs["G"] > 1 and not nargs.get("PER_KV_HEAD", False) and "DK" in nargs:
        nargs["DK"].zero_()
        if not nargs["SHARED_KV"]:
            nargs["DV"].zero_()


def _get_bw_redq_configs() -> List[triton.Config]:
    # Split ds_read2_b64 pairs (combine_ds_read_b64=False) help the larger
    # training keys and hurt the small-query ones with the same winning tile,
    # so neither an unconditional launch kwarg nor stock alone is right.
    # _prune_bw_redq_configs keeps the small-query keys on stock and lets the
    # tuner choose above them. None keeps the LLVM default (combine). Only
    # the BLOCK_N=128 families carry split variants: they hold every winner
    # measured on the training shapes, and splitting the BLOCK_N=64 configs,
    # which the tuner never picked, split or not, would only add compile and
    # benchmark work to a kernel that retunes in every process because of
    # its pre_hook.
    configs = []
    for M in [32, 64]:
        for N in [64, 128]:
            for waves_per_eu in [1, 2, 3]:
                for combine_ds_read_b64 in (None, False) if N == 128 else (None, ):
                    configs.append(
                        triton.Config(
                            {
                                "BLOCK_M": M,
                                "BLOCK_N": N,
                                "matrix_instr_nonkdim": 16,
                                "waves_per_eu": waves_per_eu,
                            },
                            num_stages=1,
                            num_warps=4,
                            pre_hook=_bwd_pre_hook_redq,
                            combine_ds_read_b64=combine_ds_read_b64,
                        ))
    return configs


def _bwd_smoke_configs() -> List[triton.Config]:
    return [
        c for c in _get_bw_redq_configs() if c.kwargs["BLOCK_M"] == 32 and c.kwargs["BLOCK_N"] == 64
        and c.kwargs["waves_per_eu"] == 1 and c.combine_ds_read_b64 is None
    ]


def _prune_bw_redq_configs(configs, named_args, **kwargs):
    # The tuner cannot be trusted with the split variants at small query
    # lengths: its benchmark loop ranks split candidates that lose in
    # steady state above the stock winner there, in both directions of
    # tile, so curated space keeps only stock configs when the autotune
    # key's max_q_len is at most 64. Full space stays unpruned.
    if kwargs["max_q_len"] <= 64:
        return [c for c in configs if c.combine_ds_read_b64 is None]
    return configs


@triton.jit
def _bwd_load_2d(
    BASE,
    row_start,
    head_col,
    row_stride,
    row_end,
    BLOCK: tl.constexpr,
    DIM: tl.constexpr,
):
    """Load a [BLOCK, DIM] tile by pointer arithmetic.

    The backward kernels operate on tensors packed as [n_rows, H * DIM] (row =
    flattened sequence position, columns = heads concatenated along the last
    dim). ``head_col`` is the column offset of the current head within that
    packed layout (i.e. ``off_h * stride_head``). ``row_start`` is the absolute
    starting row and ``row_end`` is the absolute end row (exclusive) used to
    mask out-of-bounds rows.
    """
    offs_r = row_start + tl.arange(0, BLOCK)
    offs_d = tl.arange(0, DIM)
    ptrs = (BASE + offs_r.to(tl.int64)[:, None] * row_stride.to(tl.int64) + (head_col + offs_d)[None, :])
    mask = (offs_r < row_end)[:, None]
    return tl.load(ptrs, mask=mask, other=0.0)


@triton.jit
def _tlx_gfx950_cross_attn_bwd_inner(  # noqa C901
    start_n,
    seq_start_kv,
    seq_len_kv,
    seq_start_q,
    seq_len_q,
    DV,
    stride_qh,
    stride_kh,
    stride_vh,
    stride_doh,
    stride_dvn,
    stride_dvh,
    alpha,
    attn_scale,
    M,
    Delta,
    stride_mm,
    off_h,
    off_h_kv,
    uih_len_q,
    num_softmax_heads: tl.constexpr,
    DimQ: tl.constexpr,
    DimV: tl.constexpr,
    ALLOW_TF32: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    GQA_ATOMIC_ADD: tl.constexpr,
    SHARED_KV: tl.constexpr,
    MASK_KV: tl.constexpr,
    HAS_CAUSAL: tl.constexpr,
    Q,
    K,
    V,
    DO,
    DQ,
    DK,
    stride_qm,
    stride_kn,
    stride_vn,
    stride_dom,
    stride_dqm,
    stride_dkn,
):
    kv_offset = (seq_start_kv + start_n).to(tl.int32)
    end_kv = seq_start_kv + seq_len_kv
    end_dq = seq_start_q + seq_len_q
    k = _bwd_load_2d(
        K,
        kv_offset,
        off_h_kv * stride_kh,
        stride_kn,
        end_kv,
        BLOCK=BLOCK_N,
        DIM=DimQ,
    )
    if SHARED_KV:
        v = k
    else:
        v = _bwd_load_2d(
            V,
            kv_offset,
            off_h_kv * stride_vh,
            stride_vn,
            end_kv,
            BLOCK=BLOCK_N,
            DIM=DimV,
        )

    dk = tl.zeros([BLOCK_N, DimQ], dtype=tl.float32)
    if not SHARED_KV:
        dv = tl.zeros([BLOCK_N, DimV], dtype=tl.float32)
    # Offset DV pointers by sequence start and head offset
    if not SHARED_KV:
        DV = (DV + tl.cast(seq_start_kv, tl.int64) * tl.cast(stride_dvn, tl.int64) +
              off_h_kv * tl.cast(stride_dvh, tl.int64))
    scale = tl.load(attn_scale).to(tl.float32)

    M_off, Delta_off = backward_common_preprocess(M, Delta, off_h, num_softmax_heads, seq_start_q, stride_mm)

    offs_n = start_n + tl.arange(0, BLOCK_N)
    if off_h < num_softmax_heads:
        scaled_alpha = alpha * 1.44269504
    else:
        scaled_alpha = alpha
    if HAS_CAUSAL:
        low_q = max(0, start_n + uih_len_q - seq_len_kv)
    else:
        low_q = 0

    # Single-buffered LDS staging for the two tiles the q loop reloads every
    # iteration. k and v are loop-invariant and stay on `tl.load`: staging them
    # too would reach 64KB at BLOCK_M=64 / BLOCK_N=128 with DimQ=DimV=128,
    # which is where the autotuner would start trading block size for LDS.
    #
    # The transposes stay in registers. Both tiles are consumed in both
    # orientations -- q as `k @ q.T` and then `dqk.T @ q`, do as `act_qk.T @ do`
    # and then `v @ do.T` -- and serving both from one staged buffer via
    # `tlx.local_trans` fails in `TlxPropagateLayout`, because the two
    # `local_load`s want different MFMA operand layouts out of the same shared
    # allocation. The forward avoids this: each buffer there has a single
    # consumer orientation. So what staging buys the backward is the
    # global-to-LDS copy and the one-group overlap of the q and do loads, not
    # the transposes.
    # pyrefly: ignore [bad-argument-type]
    lds_q = tlx.local_alloc((BLOCK_M, DimQ), tlx.dtype_of(Q), 1)
    # pyrefly: ignore [bad-argument-type]
    lds_do = tlx.local_alloc((BLOCK_M, DimV), tlx.dtype_of(DO), 1)

    for start_m in tl.range(low_q, seq_len_q, BLOCK_M):
        offs_m = start_m + tl.arange(0, BLOCK_M)
        mask_m = offs_m < seq_len_q
        q_offset = seq_start_q + start_m
        offs_r_m = q_offset + tl.arange(0, BLOCK_M)
        mask_r_m = (offs_r_m < end_dq)[:, None]
        q_ptrs = (Q + offs_r_m.to(tl.int64)[:, None] * stride_qm.to(tl.int64) +
                  (off_h * stride_qh + tl.arange(0, DimQ))[None, :])
        do_ptrs = (DO + offs_r_m.to(tl.int64)[:, None] * stride_dom.to(tl.int64) +
                   (off_h * stride_doh + tl.arange(0, DimV))[None, :])
        q_local = tlx.local_view(lds_q, 0)
        do_local = tlx.local_view(lds_do, 0)
        # One async group: do's address does not depend on the QK dot, so
        # issuing it here costs the iteration one global latency, not two.
        tok_q = tlx.async_load(q_ptrs, q_local, mask=mask_r_m)
        tok_do = tlx.async_load(do_ptrs, do_local, mask=mask_r_m)
        tlx.async_load_commit_group([tok_q, tok_do])
        # pyrefly: ignore [bad-argument-type]
        wait_tok = tlx.async_load_wait_group(0)
        q = tlx.local_load(q_local, token=wait_tok)
        qk_trans = tl.dot(
            k,
            tl.trans(q),
        )
        if MASK_KV or HAS_CAUSAL:
            valid_mask_trans = backward_valid_mask(
                offs_m,
                offs_n,
                uih_len_q,
                seq_len_q,
                seq_len_kv,
                HAS_CAUSAL,
            )
        else:
            valid_mask_trans = offs_m[None, :] < seq_len_q
        if off_h < num_softmax_heads:
            qk_trans, act_qk_trans, pT = backward_softmax_activation_scaled_alpha(
                qk_trans,
                scaled_alpha,
                valid_mask_trans,
                M_off,
                offs_m,
                stride_mm,
                mask_m,
                k,
            )
        else:
            qk_trans, act_qk_trans, pT = backward_silu_activation(qk_trans, alpha, valid_mask_trans, k.dtype, scale)
        do = tlx.local_load(do_local, token=wait_tok)

        if SHARED_KV:
            dk = tl.dot(act_qk_trans, do, dk, allow_tf32=ALLOW_TF32)
        else:
            # pyrefly: ignore [unbound-name]
            dv = tl.dot(act_qk_trans, do, dv, allow_tf32=ALLOW_TF32)

        dact_qk_trans = tl.dot(v, tl.trans(do), allow_tf32=ALLOW_TF32)
        if off_h < num_softmax_heads:
            dqk_trans = backward_d_softmax_activation(dact_qk_trans, Delta_off, offs_m, stride_mm, mask_m, pT)
        else:
            dqk_trans = backward_d_silu_activation(dact_qk_trans, pT, qk_trans, scale, valid_mask_trans)
        dqk_trans = dqk_trans.to(k.dtype)
        if SHARED_KV:
            dk_attn = tl.dot(dqk_trans, q, allow_tf32=ALLOW_TF32)
            dk = dk + dk_attn * alpha
        else:
            dk = tl.dot(dqk_trans, q, dk, allow_tf32=ALLOW_TF32)
        dq_trans = tl.dot(tl.trans(k), dqk_trans)
        dq_trans = dq_trans * alpha
        dq = tl.trans(dq_trans)
        offs_qk_d = tl.arange(0, DimQ)
        dq_ptrs = (DQ + (seq_start_q + offs_m).to(tl.int64)[:, None] * stride_dqm.to(tl.int64) +
                   (DimQ * off_h + offs_qk_d)[None, :])
        cur = tl.load(dq_ptrs, mask=mask_m[:, None], other=0.0)
        tl.store(
            dq_ptrs,
            cur + dq.to(DQ.dtype.element_ty),
            mask=mask_m[:, None],
        )

    offs_n = start_n + tl.arange(0, BLOCK_N)
    if not SHARED_KV:
        offs_v_d = tl.arange(0, DimV)
        dv_ptrs = DV + (offs_n[:, None] * stride_dvn + offs_v_d[None, :])
        if MASK_KV:
            mask_n = offs_n < seq_len_kv
            if GQA_ATOMIC_ADD:
                tl.atomic_add(
                    dv_ptrs,
                    # pyrefly: ignore [unbound-name]
                    dv.to(k.dtype),
                    mask=mask_n[:, None],
                    sem="relaxed",
                )
            else:
                tl.store(
                    dv_ptrs,
                    # pyrefly: ignore [unbound-name]
                    dv.to(k.dtype),
                    mask=mask_n[:, None],
                )
        else:
            if GQA_ATOMIC_ADD:
                tl.atomic_add(
                    dv_ptrs,
                    # pyrefly: ignore [unbound-name]
                    dv.to(k.dtype),
                    sem="relaxed",
                )
            else:
                tl.store(
                    dv_ptrs,
                    # pyrefly: ignore [unbound-name]
                    dv.to(k.dtype),
                )

    if not SHARED_KV:
        dk = dk * alpha

    offs_qk_d = tl.arange(0, DimQ)
    dk_ptrs = (DK + (kv_offset + tl.arange(0, BLOCK_N)).to(tl.int64)[:, None] * stride_dkn.to(tl.int64) +
               (DimQ * off_h_kv + offs_qk_d)[None, :])
    mask_n = offs_n < seq_len_kv
    if GQA_ATOMIC_ADD:
        tl.atomic_add(
            dk_ptrs,
            dk.to(DK.dtype.element_ty),
            mask=mask_n[:, None],
            sem="relaxed",
        )
    else:
        tl.store(dk_ptrs, dk.to(DK.dtype.element_ty), mask=mask_n[:, None])


@_space_autotune(
    configs=_get_bw_redq_configs(),
    smoke_configs=_bwd_smoke_configs(),
    curated_prune=_prune_bw_redq_configs,
    key=[
        "AUTOTUNE_Z",
        "H",
        "max_q_len",
        "AUTOTUNE_MAX_SEQ_LEN",
        "DimQ",
        "DimV",
        "num_softmax_heads",
    ],
)
@triton.jit
def _tlx_gfx950_cross_attn_bwd(  # noqa C901
    Q,
    K,
    V,
    DO,
    seq_offsets,
    seq_offsets_q,
    DQ,
    DK,
    DV,
    stride_qm,
    stride_qh,
    stride_kn,
    stride_kh,
    stride_vn,
    stride_vh,
    stride_dom,
    stride_doh,
    stride_dqm,
    stride_dqh,
    stride_dkn,
    stride_dkh,
    stride_dvn,
    stride_dvh,
    alpha,
    max_seq_len,
    attn_scale,
    M,
    Delta,
    stride_mm,
    num_targets,
    Z,
    AUTOTUNE_Z,
    H,
    G: tl.constexpr,
    num_softmax_heads: tl.constexpr,
    max_q_len: tl.constexpr,
    AUTOTUNE_MAX_SEQ_LEN,  # Quantized MAX_SEQ_LEN used as an autotuning key
    DimQ: tl.constexpr,
    DimV: tl.constexpr,
    ALLOW_TF32: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SHARED_KV: tl.constexpr,
    TRUNCATE_METHOD: tl.constexpr,
    HAS_CAUSAL: tl.constexpr,
    HAS_NUM_TARGETS: tl.constexpr,
    # pyrefly: ignore [bad-function-definition]
    PER_KV_HEAD: tl.constexpr = False,
):
    if PER_KV_HEAD:
        # Per-KV-head (atomic-free GQA) variant: one program owns a KV head and
        # walks its G query heads, so dk/dv reduce in registers.
        H_kv = H // G
        off_hz = tl.program_id(0)
        off_z = off_hz // H_kv
        off_h_kv = off_hz % H_kv
        seq_start_kv = tl.load(seq_offsets + off_z).to(tl.int32)
        seq_end_kv = tl.load(seq_offsets + off_z + 1).to(tl.int32)
        seq_len_kv = (seq_end_kv - seq_start_kv).to(tl.int32)
        if TRUNCATE_METHOD != "none":
            truncated_len = tl.minimum(seq_len_kv, max_seq_len.to(tl.int32))
            if TRUNCATE_METHOD == "keep_last":
                seq_start_kv = seq_start_kv + (seq_len_kv - truncated_len)
            seq_len_kv = truncated_len
        seq_start_q = tl.load(seq_offsets_q + off_z).to(tl.int32)
        seq_end_q = tl.load(seq_offsets_q + off_z + 1).to(tl.int32)
        seq_len_q = (seq_end_q - seq_start_q).to(tl.int32)
        if HAS_CAUSAL:
            n_targets = target_common_preprocess(off_z, num_targets, HAS_NUM_TARGETS)
            uih_len_q = uih_common_preprocess(n_targets, seq_len_q, HAS_NUM_TARGETS)
        else:
            uih_len_q = seq_len_q
        if seq_len_kv == 0 or seq_len_q == 0:
            return

        end_dq = seq_start_q + seq_len_q
        offs_qk_d = tl.arange(0, DimQ)
        offs_v_d = tl.arange(0, DimV)
        scale = tl.load(attn_scale).to(tl.float32)

        # Same staging as `_tlx_gfx950_cross_attn_bwd_inner`: the q loop reloads
        # q and do every iteration, so both are copied into LDS once per
        # iteration and issued as a single async group. k and v are
        # loop-invariant and stay on `tl.load`.
        # pyrefly: ignore [bad-argument-type]
        lds_q = tlx.local_alloc((BLOCK_M, DimQ), tlx.dtype_of(Q), 1)
        # pyrefly: ignore [bad-argument-type]
        lds_do = tlx.local_alloc((BLOCK_M, DimV), tlx.dtype_of(DO), 1)

        # pyrefly: ignore [bad-argument-type]
        for start_n in tl.range(0, seq_len_kv, BLOCK_N, num_stages=1):
            offs_n = start_n + tl.arange(0, BLOCK_N)
            mask_n = offs_n < seq_len_kv
            k_offset = (seq_start_kv + start_n).to(tl.int32)
            k = _bwd_load_2d(
                K,
                k_offset,
                off_h_kv * stride_kh,
                stride_kn,
                seq_start_kv + seq_len_kv,
                BLOCK=BLOCK_N,
                DIM=DimQ,
            )
            if SHARED_KV:
                v = k
            else:
                v = _bwd_load_2d(
                    V,
                    k_offset,
                    off_h_kv * stride_vh,
                    stride_vn,
                    seq_start_kv + seq_len_kv,
                    BLOCK=BLOCK_N,
                    DIM=DimV,
                )
            dk = tl.zeros([BLOCK_N, DimQ], dtype=tl.float32)
            if not SHARED_KV:
                dv = tl.zeros([BLOCK_N, DimV], dtype=tl.float32)
            for g in range(G):
                off_h = off_h_kv * G + g
                if off_h < num_softmax_heads:
                    scaled_alpha = alpha * 1.44269504
                else:
                    scaled_alpha = alpha
                M_off, Delta_off = backward_common_preprocess(M, Delta, off_h, num_softmax_heads, seq_start_q,
                                                              stride_mm)
                # pyrefly: ignore [bad-argument-type]
                for start_m in tl.range(0, seq_len_q, BLOCK_M, num_stages=1):
                    offs_m = start_m + tl.arange(0, BLOCK_M)
                    mask_m = offs_m < seq_len_q
                    valid_mask_trans = backward_valid_mask(offs_m, offs_n, uih_len_q, seq_len_q, seq_len_kv, HAS_CAUSAL)
                    q_offset = (seq_start_q + start_m).to(tl.int32)
                    offs_r_m = q_offset + tl.arange(0, BLOCK_M)
                    mask_r_m = (offs_r_m < end_dq)[:, None]
                    q_ptrs = (Q + offs_r_m.to(tl.int64)[:, None] * stride_qm.to(tl.int64) +
                              (off_h * stride_qh + offs_qk_d)[None, :])
                    do_ptrs = (DO + offs_r_m.to(tl.int64)[:, None] * stride_dom.to(tl.int64) +
                               (off_h * stride_doh + offs_v_d)[None, :])
                    q_local = tlx.local_view(lds_q, 0)
                    do_local = tlx.local_view(lds_do, 0)
                    tok_q = tlx.async_load(q_ptrs, q_local, mask=mask_r_m)
                    tok_do = tlx.async_load(do_ptrs, do_local, mask=mask_r_m)
                    tlx.async_load_commit_group([tok_q, tok_do])
                    # pyrefly: ignore [bad-argument-type]
                    wait_tok = tlx.async_load_wait_group(0)
                    q = tlx.local_load(q_local, token=wait_tok)
                    do = tlx.local_load(do_local, token=wait_tok)
                    qk_trans = tl.dot(k, tl.trans(q), allow_tf32=ALLOW_TF32)
                    if off_h < num_softmax_heads:
                        qk_trans, act_qk_trans, pT = (backward_softmax_activation_scaled_alpha(
                            qk_trans,
                            scaled_alpha,
                            valid_mask_trans,
                            M_off,
                            offs_m,
                            stride_mm,
                            mask_m,
                            k,
                        ))
                    else:
                        qk_trans, act_qk_trans, pT = backward_silu_activation(qk_trans, alpha, valid_mask_trans,
                                                                              k.dtype, scale)
                    if SHARED_KV:
                        dk += tl.dot(act_qk_trans, do, allow_tf32=ALLOW_TF32)
                    else:
                        # pyrefly: ignore [unbound-name]
                        dv += tl.dot(act_qk_trans, do, allow_tf32=ALLOW_TF32)
                    dact_qk_trans = tl.dot(v, tl.trans(do), allow_tf32=ALLOW_TF32)
                    if off_h < num_softmax_heads:
                        dqk_trans = backward_d_softmax_activation(dact_qk_trans, Delta_off, offs_m, stride_mm, mask_m,
                                                                  pT)
                    else:
                        dqk_trans = backward_d_silu_activation(dact_qk_trans, pT, qk_trans, scale, valid_mask_trans)
                    dqk_trans = dqk_trans.to(k.dtype)
                    dk += tl.dot(dqk_trans, q, allow_tf32=ALLOW_TF32) * alpha
                    dq_trans = (tl.dot(tl.trans(k), dqk_trans, allow_tf32=ALLOW_TF32) * alpha)
                    dq = tl.trans(dq_trans)
                    offs_d = tl.arange(0, DimQ)
                    dq_ptrs = (DQ + (seq_start_q + offs_m).to(tl.int64)[:, None] * stride_dqm.to(tl.int64) +
                               (DimQ * off_h + offs_d)[None, :])
                    cur = tl.load(dq_ptrs, mask=mask_m[:, None], other=0.0)
                    tl.store(
                        dq_ptrs,
                        cur + dq.to(DQ.dtype.element_ty),
                        mask=mask_m[:, None],
                    )
            DK_off = (DK + tl.cast(seq_start_kv, tl.int64) * tl.cast(stride_dkn, tl.int64) +
                      off_h_kv * tl.cast(stride_dkh, tl.int64))
            dk_ptrs = DK_off + (offs_n[:, None] * stride_dkn + offs_qk_d[None, :])
            tl.store(dk_ptrs, dk.to(k.dtype), mask=mask_n[:, None])
            if not SHARED_KV:
                DV_off = (DV + tl.cast(seq_start_kv, tl.int64) * tl.cast(stride_dvn, tl.int64) +
                          off_h_kv * tl.cast(stride_dvh, tl.int64))
                dv_ptrs = DV_off + (offs_n[:, None] * stride_dvn + offs_v_d[None, :])
                # pyrefly: ignore [unbound-name]
                tl.store(dv_ptrs, dv.to(k.dtype), mask=mask_n[:, None])
        return
    (
        off_h,
        off_h_kv,
        start_n,
        seq_start_kv,
        seq_len_kv,
        seq_start_q,
        seq_len_q,
        off_z,
    ) = _compute_bwd_reduce_dq_offsets(
        H,
        G,
        BLOCK_N,
        seq_offsets_q,
        seq_offsets,
        max_seq_len,
        TRUNCATE_METHOD,
    )
    n_targets = target_common_preprocess(off_z, num_targets, HAS_NUM_TARGETS)
    uih_len_q = uih_common_preprocess(n_targets, seq_len_q, HAS_NUM_TARGETS)
    if seq_len_kv == 0:
        return
    last_block_start_n = tl.maximum(0, (tl.cdiv(seq_len_kv, BLOCK_N) - 1) * BLOCK_N)
    for start_n in tl.range(0, last_block_start_n, BLOCK_N):
        _tlx_gfx950_cross_attn_bwd_inner(
            start_n,
            seq_start_kv,
            seq_len_kv,
            seq_start_q,
            seq_len_q,
            DV,
            stride_qh,
            stride_kh,
            stride_vh,
            stride_doh,
            stride_dvn,
            stride_dvh,
            alpha,
            attn_scale,
            M,
            Delta,
            stride_mm,
            off_h,
            off_h_kv,
            uih_len_q,
            num_softmax_heads,
            DimQ,
            DimV,
            ALLOW_TF32,
            BLOCK_M,
            BLOCK_N,
            GQA_ATOMIC_ADD=G > 1,
            SHARED_KV=SHARED_KV,
            # pyrefly: ignore [bad-argument-type]
            MASK_KV=False,
            HAS_CAUSAL=HAS_CAUSAL,
            Q=Q,
            K=K,
            V=V,
            DO=DO,
            DQ=DQ,
            DK=DK,
            stride_qm=stride_qm,
            stride_kn=stride_kn,
            stride_vn=stride_vn,
            stride_dom=stride_dom,
            stride_dqm=stride_dqm,
            stride_dkn=stride_dkn,
        )
    # Handle last block with masking
    _tlx_gfx950_cross_attn_bwd_inner(
        last_block_start_n,
        seq_start_kv,
        seq_len_kv,
        seq_start_q,
        seq_len_q,
        DV,
        stride_qh,
        stride_kh,
        stride_vh,
        stride_doh,
        stride_dvn,
        stride_dvh,
        alpha,
        attn_scale,
        M,
        Delta,
        stride_mm,
        off_h,
        off_h_kv,
        uih_len_q,
        num_softmax_heads,
        DimQ,
        DimV,
        ALLOW_TF32,
        BLOCK_M,
        BLOCK_N,
        GQA_ATOMIC_ADD=G > 1,
        SHARED_KV=SHARED_KV,
        # pyrefly: ignore [bad-argument-type]
        MASK_KV=True,
        HAS_CAUSAL=HAS_CAUSAL,
        Q=Q,
        K=K,
        V=V,
        DO=DO,
        DQ=DQ,
        DK=DK,
        stride_qm=stride_qm,
        stride_kn=stride_kn,
        stride_vn=stride_vn,
        stride_dom=stride_dom,
        stride_dqm=stride_dqm,
        stride_dkn=stride_dkn,
    )


@triton.jit
def _tlx_gfx950_cross_attn_bwd_split_softmax_dkdv(  # noqa: TR001
    Q,
    K,
    DOut,
    DK,
    seq_offsets,
    seq_offsets_q,
    M,
    Delta,
    stride_qm,
    stride_qh,
    stride_kn,
    stride_kh,
    stride_dom,
    stride_doh,
    stride_dkn,
    stride_dkh,
    stride_mm,
    alpha,
    H: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    ALLOW_TF32: tl.constexpr,
):
    off_hz = tl.program_id(0)
    off_z = off_hz // H
    off_h = (off_hz % H).to(tl.int64)
    start_n = tl.program_id(1) * BLOCK_N
    seq_start_kv = tl.load(seq_offsets + off_z).to(tl.int64)
    seq_end_kv = tl.load(seq_offsets + off_z + 1)
    seq_len_kv = (seq_end_kv - seq_start_kv).to(tl.int32)
    if start_n >= seq_len_kv:
        return
    seq_start_q = tl.load(seq_offsets_q + off_z).to(tl.int64)
    seq_end_q = tl.load(seq_offsets_q + off_z + 1)
    seq_len_q = (seq_end_q - seq_start_q).to(tl.int32)

    Q += seq_start_q * stride_qm + off_h * stride_qh
    K += seq_start_kv * stride_kn + off_h * stride_kh
    DOut += seq_start_q * stride_dom + off_h * stride_doh
    DK += seq_start_kv * stride_dkn + off_h * stride_dkh

    offs_n = start_n + tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, BLOCK_D)
    mask_n = offs_n < seq_len_kv
    k = tl.load(
        K + offs_n[:, None] * stride_kn + offs_d[None, :],
        mask=mask_n[:, None] & (offs_d[None, :] < BLOCK_D),
        other=0.0,
    )
    dk = tl.zeros([BLOCK_N, BLOCK_D], tl.float32)
    scaled_alpha = alpha * 1.44269504
    offs_m_base = tl.arange(0, BLOCK_M)
    for start_m in tl.range(0, seq_len_q, BLOCK_M):
        offs_m = start_m + offs_m_base
        mask_m = offs_m < seq_len_q
        q = tl.load(
            Q + offs_m[:, None] * stride_qm + offs_d[None, :],
            mask=mask_m[:, None] & (offs_d[None, :] < BLOCK_D),
            other=0.0,
        )
        q_trans = tl.trans(q)
        do = tl.load(
            DOut + offs_m[:, None] * stride_dom + offs_d[None, :],
            mask=mask_m[:, None] & (offs_d[None, :] < BLOCK_D),
            other=0.0,
        )
        do_trans = tl.trans(do)
        valid = mask_n[:, None] & mask_m[None, :]
        qk_trans = tl.dot(k, q_trans, allow_tf32=ALLOW_TF32)
        m = tl.load(
            M + seq_start_q * stride_mm + off_h + offs_m * stride_mm,
            mask=mask_m,
        )
        p = tl.math.exp2(qk_trans * scaled_alpha - m[None, :])
        p = tl.where(valid, p, 0.0)
        p_bf16 = p.to(k.dtype)
        dk += tl.dot(p_bf16, do, allow_tf32=ALLOW_TF32)
        dact = tl.dot(k, do_trans, allow_tf32=ALLOW_TF32)
        delta = tl.load(
            Delta + seq_start_q * stride_mm + off_h + offs_m * stride_mm,
            mask=mask_m,
        )
        dqk = (p * (dact - delta[None, :])).to(k.dtype)
        dk += tl.dot(dqk, q, allow_tf32=ALLOW_TF32) * alpha

    tl.store(
        DK + offs_n[:, None] * stride_dkn + offs_d[None, :],
        dk.to(k.dtype),
        mask=mask_n[:, None] & (offs_d[None, :] < BLOCK_D),
    )


@triton.jit
def _tlx_gfx950_cross_attn_bwd_split_softmax_dq(  # noqa: TR001
    Q,
    K,
    DOut,
    DQ,
    seq_offsets,
    seq_offsets_q,
    M,
    Delta,
    stride_qm,
    stride_qh,
    stride_kn,
    stride_kh,
    stride_dom,
    stride_doh,
    stride_dqm,
    stride_dqh,
    stride_mm,
    alpha,
    H: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    ALLOW_TF32: tl.constexpr,
):
    off_hz = tl.program_id(0)
    off_z = off_hz // H
    off_h = (off_hz % H).to(tl.int64)
    start_m = tl.program_id(1) * BLOCK_M
    seq_start_kv = tl.load(seq_offsets + off_z).to(tl.int64)
    seq_end_kv = tl.load(seq_offsets + off_z + 1)
    seq_len_kv = (seq_end_kv - seq_start_kv).to(tl.int32)
    seq_start_q = tl.load(seq_offsets_q + off_z).to(tl.int64)
    seq_end_q = tl.load(seq_offsets_q + off_z + 1)
    seq_len_q = (seq_end_q - seq_start_q).to(tl.int32)
    if start_m >= seq_len_q:
        return

    Q += seq_start_q * stride_qm + off_h * stride_qh
    K += seq_start_kv * stride_kn + off_h * stride_kh
    DOut += seq_start_q * stride_dom + off_h * stride_doh
    DQ += seq_start_q * stride_dqm + off_h * stride_dqh

    offs_m = start_m + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, BLOCK_D)
    mask_m = offs_m < seq_len_q
    q = tl.load(
        Q + offs_m[:, None] * stride_qm + offs_d[None, :],
        mask=mask_m[:, None] & (offs_d[None, :] < BLOCK_D),
        other=0.0,
    )
    do = tl.load(
        DOut + offs_m[:, None] * stride_dom + offs_d[None, :],
        mask=mask_m[:, None] & (offs_d[None, :] < BLOCK_D),
        other=0.0,
    )
    m = tl.load(
        M + seq_start_q * stride_mm + off_h + offs_m * stride_mm,
        mask=mask_m,
    )
    delta = tl.load(
        Delta + seq_start_q * stride_mm + off_h + offs_m * stride_mm,
        mask=mask_m,
    )
    dq = tl.zeros([BLOCK_M, BLOCK_D], tl.float32)
    scaled_alpha = alpha * 1.44269504
    offs_n_base = tl.arange(0, BLOCK_N)
    for start_n in tl.range(0, seq_len_kv, BLOCK_N):
        offs_n = start_n + offs_n_base
        mask_n = offs_n < seq_len_kv
        k = tl.load(
            K + offs_n[:, None] * stride_kn + offs_d[None, :],
            mask=mask_n[:, None] & (offs_d[None, :] < BLOCK_D),
            other=0.0,
        )
        k_trans = tl.trans(k)
        valid = mask_m[:, None] & mask_n[None, :]
        qk = tl.dot(q, k_trans, allow_tf32=ALLOW_TF32)
        p = tl.math.exp2(qk * scaled_alpha - m[:, None])
        p = tl.where(valid, p, 0.0)
        dact = tl.dot(do, k_trans, allow_tf32=ALLOW_TF32)
        dqk = (p * (dact - delta[:, None])).to(k.dtype)
        dq += tl.dot(dqk, k, allow_tf32=ALLOW_TF32) * alpha

    tl.store(
        DQ + offs_m[:, None] * stride_dqm + offs_d[None, :],
        dq.to(q.dtype),
        mask=mask_m[:, None] & (offs_d[None, :] < BLOCK_D),
    )


def _validate_backward_variant(bwd_variant, truncate_method):
    torch._assert(
        bwd_variant in (None, "redq", "split_softmax", "v3_ttgir", "fp32_pipeline_qdo", "v3_ttgir_fp32_pipeline_qdo"),
        "Unsupported HSTU cross-attention backward variant",
    )
    if bwd_variant not in (None, "redq", "split_softmax"):
        torch._assert(truncate_method == "none", "Pipeline backward does not support truncation")


def _tlx_gfx950_cross_attn_bwd_impl(  # noqa C901
    dout: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    seq_offsets: torch.Tensor,
    attn_scale: torch.Tensor,
    max_seq_len: int,
    alpha: float,
    max_q_len: Optional[int],
    seq_offsets_q: Optional[torch.Tensor],
    num_targets: Optional[torch.Tensor],
    causal: bool,
    shared_kv: bool,
    G: int,
    num_softmax_heads: int = 0,
    M: Optional[torch.Tensor] = None,
    Delta: Optional[torch.Tensor] = None,
    stride_mm: int = 0,
    truncate_method: str = "none",
    enable_tma: bool = False,
    bwd_variant: Optional[str] = None,
    OUT: Optional[torch.Tensor] = None,
    backward_route: Optional[str] = None,
    space: Optional[str] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    assert not enable_tma, "TMA is CUDA-only and not supported on gfx950"
    torch._assert(space in (None, "curated", "full", "smoke"), "Unsupported HSTU cross-attention autotune space")
    _validate_backward_variant(bwd_variant, truncate_method)
    if max_q_len is None:
        max_q_len = max_seq_len
        assert seq_offsets_q is None
        seq_offsets_q = seq_offsets

    q = switch_to_contiguous_if_needed(q)
    k = switch_to_contiguous_if_needed(k)
    v = k if shared_kv else switch_to_contiguous_if_needed(v)
    if num_targets is not None:
        num_targets = num_targets.contiguous()
    dout = dout.contiguous()

    # Validate dtype consistency: q, k, v must have matching dtypes for
    # correct type casting in kernels (e.g., dk.to(q.dtype))
    assert q.dtype == k.dtype, f"q.dtype ({q.dtype}) != k.dtype ({k.dtype})"
    assert q.dtype == v.dtype, f"q.dtype ({q.dtype}) != v.dtype ({v.dtype})"
    # Both backward paths read the scale with a scalar `tl.load`, matching the
    # forward.
    assert attn_scale.ndim == 0, ("per-row attn_scale is not supported; pass a 0-dim tensor")

    if dout.shape[0] == 0:
        dv = torch.empty(0, dtype=v.dtype, device=v.device) if shared_kv else torch.zeros_like(v)
        return torch.zeros_like(q), torch.zeros_like(k), dv
    Z = seq_offsets.numel() - 1
    total_seq_len_q, H, DimQ = q.shape
    _, _, DimV = v.shape

    # Pointer loads read DO using q's folded row layout. In the GQA fold,
    # forward saves q as [total * G, H_kv, D] but returns out as [total, H, D],
    # so reshape dout back to the saved-q layout before deriving DO strides.
    dout = dout.reshape(total_seq_len_q, H, dout.shape[-1])

    seq_offsets = seq_offsets.contiguous()
    seq_offsets_q = seq_offsets_q.contiguous()
    if backward_route is not None:
        assert backward_route in ("retained", "coarse", "coarse_cached", "compact", "small")
        # Saved-tensor hooks can return equal values with different strides.
        q = q.contiguous()
        k = k.contiguous()
        v = k if shared_kv else v.contiguous()
        eligible = (G == 1 and max_q_len == 256 and H == k.shape[1] == v.shape[1] == num_softmax_heads
                    and DimQ == DimV == 128 and not causal and not enable_tma and truncate_method == "none"
                    and q.dtype == k.dtype == v.dtype == dout.dtype == torch.bfloat16 and M is not None
                    and OUT is not None and seq_offsets.dtype == seq_offsets_q.dtype
                    and seq_offsets.dtype in (torch.int32, torch.int64)
                    and (backward_route != "retained" or seq_offsets.dtype == torch.int64)
                    and seq_offsets.ndim == seq_offsets_q.ndim == 1 and seq_offsets.numel() == seq_offsets_q.numel())
        if eligible:
            M = M.contiguous()
            OUT = OUT.contiguous()
            if backward_route == "retained":
                assert shared_kv and H == 1 and Z >= 256 and max_seq_len in (256, 512, 1024, 2048)
                dq_fast, dk_fast = retained_softmax_backward(q, k, dout, M, OUT, seq_offsets_q, seq_offsets, alpha)
                dv_fast = None
            elif backward_route in ("coarse", "coarse_cached"):
                assert shared_kv and H == 1 and 4 < Z <= 64 and 384 <= max_seq_len <= 2048
                dq_fast, dk_fast, dv_fast = coarse_softmax_backward(q, k, dout, M, OUT, seq_offsets_q, seq_offsets,
                                                                    alpha,
                                                                    cache_delta=backward_route == "coarse_cached")
            elif backward_route == "compact":
                assert 0 < Z <= 4 and 0 < max_seq_len <= 2048
                dq_fast, dk_fast, dv_fast = compact_softmax_backward(q, k, v, dout, M, OUT, seq_offsets_q, seq_offsets,
                                                                     max_seq_len, alpha, shared_kv)
            else:
                assert 0 < Z <= 64 and 0 < max_seq_len <= 2048
                dq_fast, dk_fast, dv_fast = small_softmax_backward(q, k, v, dout, M, OUT, seq_offsets_q, seq_offsets,
                                                                   max_seq_len, alpha, shared_kv)
            if shared_kv:
                dv_fast = torch.empty(0, dtype=v.dtype, device=v.device)
            return dq_fast, dk_fast, dv_fast

    if num_softmax_heads > 0:
        assert M is not None
        M = M.contiguous()
        stride_mm = M.stride(0)
        if Delta is None:
            assert OUT is not None, "Softmax backward requires Delta or the saved output"
            OUT = OUT.contiguous()
            Delta = torch.empty_like(M)
            pre_grid = (triton.cdiv(OUT.shape[0], 128), num_softmax_heads)
            _attn_bwd_preprocess[pre_grid](OUT, dout, Delta, OUT.shape[0], H=OUT.shape[1],
                                           softmax_heads=num_softmax_heads, BLOCK_M=128, HEAD_DIM=OUT.shape[2])
        else:
            Delta = Delta.contiguous()
    else:
        # The SiLU fallback still forms pointer expressions for both placeholders.
        if M is None:
            M = torch.empty(0, dtype=torch.float32, device=q.device)
        if Delta is None:
            Delta = torch.empty(0, dtype=torch.float32, device=q.device)

    if bwd_variant == "fp32_pipeline_qdo":
        bwd_variant = "v3_ttgir_fp32_pipeline_qdo"

    if bwd_variant == "split_softmax":
        torch._assert(G == 1, "Split-softmax requires G=1")
        torch._assert(H == 1, "Split-softmax requires one attention head")
        torch._assert(
            DimQ == 128 and DimV == 128,
            "Split-softmax requires D=128",
        )
        torch._assert(
            num_softmax_heads == H,
            "Split-softmax requires all heads to use softmax",
        )
        torch._assert(not causal, "Split-softmax is non-causal")
        torch._assert(
            attn_scale.ndim == 0,
            "Split-softmax requires scalar attention scale",
        )
        torch._assert(shared_kv, "Split-softmax requires shared K/V")
        torch._assert(
            seq_offsets_q is not None,
            "Split-softmax requires query offsets",
        )
        dq_softmax = torch.empty_like(q)
        dk_softmax = torch.empty_like(k)
        _tlx_gfx950_cross_attn_bwd_split_softmax_dkdv[(Z * H, triton.cdiv(max_seq_len, SPLIT_SOFTMAX_DKDV_BLOCK_N))](
            Q=q,
            K=k,
            DOut=dout,
            DK=dk_softmax,
            seq_offsets=seq_offsets,
            seq_offsets_q=seq_offsets_q,
            M=M,
            Delta=Delta,
            stride_qm=q.stride(0),
            stride_qh=q.stride(1),
            stride_kn=k.stride(0),
            stride_kh=k.stride(1),
            stride_dom=dout.stride(0),
            stride_doh=dout.stride(1),
            stride_dkn=dk_softmax.stride(0),
            stride_dkh=dk_softmax.stride(1),
            stride_mm=stride_mm,
            alpha=alpha,
            # pyrefly: ignore [bad-argument-type]
            H=H,
            # pyrefly: ignore [bad-argument-type]
            BLOCK_M=SPLIT_SOFTMAX_DKDV_BLOCK_M,
            # pyrefly: ignore [bad-argument-type]
            BLOCK_N=SPLIT_SOFTMAX_DKDV_BLOCK_N,
            # pyrefly: ignore [bad-argument-type]
            BLOCK_D=DimQ,
            # pyrefly: ignore [bad-argument-type]
            ALLOW_TF32=torch.backends.cuda.matmul.allow_tf32,
            # pyrefly: ignore [unexpected-keyword]
            num_warps=SPLIT_SOFTMAX_DKDV_NUM_WARPS,
            # pyrefly: ignore [unexpected-keyword]
            num_stages=SPLIT_SOFTMAX_DKDV_NUM_STAGES,
            # pyrefly: ignore [unexpected-keyword]
            matrix_instr_nonkdim=SPLIT_SOFTMAX_DKDV_MATRIX_INSTR_NONKDIM,
            # pyrefly: ignore [unexpected-keyword]
            waves_per_eu=SPLIT_SOFTMAX_DKDV_WAVES_PER_EU,
        )
        _tlx_gfx950_cross_attn_bwd_split_softmax_dq[(Z * H, triton.cdiv(max_q_len, SPLIT_SOFTMAX_DQ_BLOCK_M))](
            Q=q,
            K=k,
            DOut=dout,
            DQ=dq_softmax,
            seq_offsets=seq_offsets,
            seq_offsets_q=seq_offsets_q,
            M=M,
            Delta=Delta,
            stride_qm=q.stride(0),
            stride_qh=q.stride(1),
            stride_kn=k.stride(0),
            stride_kh=k.stride(1),
            stride_dom=dout.stride(0),
            stride_doh=dout.stride(1),
            stride_dqm=dq_softmax.stride(0),
            stride_dqh=dq_softmax.stride(1),
            stride_mm=stride_mm,
            alpha=alpha,
            # pyrefly: ignore [bad-argument-type]
            H=H,
            # pyrefly: ignore [bad-argument-type]
            BLOCK_M=SPLIT_SOFTMAX_DQ_BLOCK_M,
            # pyrefly: ignore [bad-argument-type]
            BLOCK_N=SPLIT_SOFTMAX_DQ_BLOCK_N,
            # pyrefly: ignore [bad-argument-type]
            BLOCK_D=DimQ,
            # pyrefly: ignore [bad-argument-type]
            ALLOW_TF32=torch.backends.cuda.matmul.allow_tf32,
            # pyrefly: ignore [unexpected-keyword]
            num_warps=SPLIT_SOFTMAX_DQ_NUM_WARPS,
            # pyrefly: ignore [unexpected-keyword]
            num_stages=SPLIT_SOFTMAX_DQ_NUM_STAGES,
            # pyrefly: ignore [unexpected-keyword]
            matrix_instr_nonkdim=SPLIT_SOFTMAX_DQ_MATRIX_INSTR_NONKDIM,
            # pyrefly: ignore [unexpected-keyword]
            waves_per_eu=SPLIT_SOFTMAX_DQ_WAVES_PER_EU,
        )
        return (
            dq_softmax,
            dk_softmax,
            torch.empty(0, dtype=v.dtype, device=v.device),
        )

    if bwd_variant not in (None, "redq"):
        torch._assert(
            seq_offsets.dtype == seq_offsets_q.dtype == torch.int64,
            "FP32 pipeline requires int64 sequence offsets",
        )
        torch._assert(G == 1, "V3 TTGIR baseline requires G=1")
        torch._assert(
            H == 1 and k.shape[1] == 1 and v.shape[1] == 1,
            "V3 TTGIR baseline requires one Q/K/V head",
        )
        torch._assert(
            DimQ == 128 and DimV == 128,
            "V3 TTGIR baseline requires D=128",
        )
        torch._assert(
            q.dtype == torch.bfloat16 and k.dtype == torch.bfloat16 and v.dtype == torch.bfloat16
            and dout.dtype == torch.bfloat16,
            "V3 TTGIR baseline requires BF16 tensors",
        )
        torch._assert(max_q_len == 256, "V3 TTGIR baseline requires max Q=256")
        torch._assert(
            num_softmax_heads == 1,
            "V3 TTGIR baseline requires one softmax head",
        )
        torch._assert(not causal, "V3 TTGIR baseline is non-causal")
        torch._assert(
            attn_scale.ndim == 0,
            "V3 TTGIR baseline requires scalar attention scale",
        )
        torch._assert(shared_kv, "V3 TTGIR baseline requires shared K/V")
        torch._assert(
            k.data_ptr() == v.data_ptr(),
            "V3 TTGIR baseline requires aliased K/V storage",
        )
        torch._assert(
            num_targets is not None,
            "V3 TTGIR baseline requires target counts",
        )
        torch._assert(
            seq_offsets_q is not None,
            "V3 TTGIR baseline requires query offsets",
        )
        single_kv_tile = bwd_variant == "v3_ttgir_fp32_pipeline_qdo" and max_seq_len == 128
        if single_kv_tile:
            # The single-tile path writes final dQ without FP32 scratch.
            dq_v3 = torch.empty_like(q)
        elif bwd_variant == "v3_ttgir_fp32_pipeline_qdo":
            dq_v3 = torch.empty_like(q, dtype=torch.float32)
        else:
            dq_v3 = torch.zeros_like(q, dtype=torch.float32)
        dq_final = (dq_v3 if single_kv_tile else
                    torch.empty_like(dq_v3, dtype=q.dtype) if bwd_variant == "v3_ttgir_fp32_pipeline_qdo" else None)
        dk_v3 = torch.empty_like(k)
        dv_v3 = torch.empty((0, v.shape[1], v.shape[2]), dtype=v.dtype, device=v.device)
        _tlx_gfx950_cross_attn_v3_ttgir_bwd[(Z * H, 1)](
            q,
            k,
            dout,
            q.shape[0],
            seq_offsets,
            seq_offsets_q,
            dq_v3,
            dk_v3,
            q.stride(0),
            k.stride(0),
            dout.stride(0),
            dq_v3.stride(0),
            dk_v3.stride(0),
            alpha,
            M,
            Delta,
            # pyrefly: ignore [bad-argument-type]
            PIPELINE_QDO=bwd_variant == "v3_ttgir_fp32_pipeline_qdo",
            DQ_FINAL=dq_final,
            EARLY_TAIL_QDO=(bwd_variant == "v3_ttgir_fp32_pipeline_qdo" and max_seq_len <= 128),
            SINGLE_KV_TILE=single_kv_tile,
            # Packed Q lengths are at most 256, so equality proves every length is 256.
            PACKED_FIXED_Q=(single_kv_tile or (bwd_variant == "v3_ttgir_fp32_pipeline_qdo" and max_seq_len == 384))
            and total_seq_len_q == Z * 256,
            FIXED_KV=(384 if bwd_variant == "v3_ttgir_fp32_pipeline_qdo" and max_seq_len == 384
                      and total_seq_len_q == Z * 256 and k.shape[0] == Z * 384 else 0),
            NATIVE_Q_SCORE=(bwd_variant == "v3_ttgir_fp32_pipeline_qdo" and max_seq_len == 384
                            and total_seq_len_q == Z * 256),
            CACHE_K=(bwd_variant == "v3_ttgir_fp32_pipeline_qdo" and max_seq_len >= 1024),
            # pyrefly: ignore [unexpected-keyword]
            num_warps=4,
            # pyrefly: ignore [unexpected-keyword]
            num_stages=1,
            # pyrefly: ignore [unexpected-keyword]
            matrix_instr_nonkdim=16,
            # pyrefly: ignore [unexpected-keyword]
            waves_per_eu=1,
            # pyrefly: ignore [unexpected-keyword]
            regclass_priority_trumps_globalness=bwd_variant == "v3_ttgir_fp32_pipeline_qdo",
        )
        return (
            dq_final if dq_final is not None else dq_v3.to(q.dtype),
            dk_v3,
            dv_v3.reshape(-1),
        )

    # The generic kernel reduces dQ through FP32 memory.
    use_per_kv_head = G > 1
    dq = switch_to_contiguous_if_needed(torch.empty_like(q, dtype=torch.float32))
    dk = switch_to_contiguous_if_needed(torch.empty_like(k, dtype=k.dtype))
    dv = dk if shared_kv else switch_to_contiguous_if_needed(torch.empty_like(v, dtype=k.dtype))

    if use_per_kv_head:
        H_kv = H // G
        grid = lambda meta: (Z * H_kv, )  # noqa E731
    else:
        grid = lambda meta: (Z * H, 1)  # noqa E731
    _tlx_gfx950_cross_attn_bwd.select(space)[grid](
        Q=q,
        K=k,
        V=v,
        DO=dout,
        seq_offsets=seq_offsets,
        seq_offsets_q=seq_offsets_q,
        DQ=dq,
        DK=dk,
        DV=dv,
        stride_qm=q.stride(0),
        stride_qh=q.stride(1),
        stride_kn=k.stride(0),
        stride_kh=k.stride(1),
        stride_vn=v.stride(0),
        stride_vh=v.stride(1),
        stride_dom=dout.stride(0),
        stride_doh=dout.stride(1),
        stride_dqm=dq.stride(0),
        stride_dqh=dq.stride(1),
        stride_dkn=dk.stride(0),
        stride_dkh=dk.stride(1),
        stride_dvn=dv.stride(0),
        stride_dvh=dv.stride(1),
        alpha=alpha,
        max_seq_len=max_seq_len,
        attn_scale=attn_scale,
        M=M,
        Delta=Delta,
        stride_mm=stride_mm,
        num_targets=num_targets,
        Z=Z,
        AUTOTUNE_Z=next_power_of_2(Z),
        H=H,
        G=G,
        num_softmax_heads=num_softmax_heads,
        max_q_len=next_power_of_2(max_q_len),
        AUTOTUNE_MAX_SEQ_LEN=autotune_max_seq_len(max_seq_len),
        DimQ=DimQ,
        DimV=DimV,
        ALLOW_TF32=torch.backends.cuda.matmul.allow_tf32,
        SHARED_KV=shared_kv,
        TRUNCATE_METHOD=truncate_method,
        HAS_CAUSAL=causal,
        HAS_NUM_TARGETS=num_targets is not None,
        PER_KV_HEAD=use_per_kv_head,
    )

    # The functional operator schema requires distinct output storage.
    # Shared KV uses one combined gradient and an empty dv placeholder.
    if shared_kv:
        dv = torch.empty(0, dtype=v.dtype, device=v.device)
    return dq.to(q.dtype), dk.to(k.dtype), dv.to(v.dtype)
