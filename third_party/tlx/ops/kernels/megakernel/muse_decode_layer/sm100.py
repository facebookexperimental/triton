"""One Muse Spark Open decode layer of one TP4 rank in one persistent launch on Blackwell (sm100).

The launch keeps one CTA per SM resident (8 warps at T = 1; 12 at T >= 2, where the expert phase is warp-specialized:
the 8 compute warps, a TMA warp and an MMA warp, padded to whole warp groups, so two warps are idle) and walks a fixed
list of stages: every CTA runs its tasks of each stage, task ``i`` of a stage on CTA ``(base + i) % G``. Stages hand
data to each other through scratch buffers and flag words that hold the launch tag (a consumer waits only for the tiles
it reads), and across ranks through one-shot push planes (Lamport words: a zero word means "not arrived", the receiver
re-zeroes what it read, two planes alternate by layer parity). Every rank holds a quarter of each expert's intermediate
columns (expert TP), so the expert work of a rank does not depend on the routing.

Stages (T decode rows, per rank):
  qkvg     [T, 8192] x [4608, 8192]^T -> qkv (BF16)
  head     q/k head RMSNorm (+ RoPE on sliding layers), FP8 q, FP8 K/V rows into the paged cache
  attn     split-KV paged FP8 decode attention (S splits per row and KV head)
  merge    split merge, per-head output RMSNorm x sigmoid(gate) -> z
  oproj    [T, 2048] x [8192, 2048]^T -> BF16 partial, pushed to every rank (X1)
  bnd1     rank-order sum of the 4 partials, post-attention norm, residual gate, pre-FFN norm (+ FP32 router input)
  router   FP32 router logits; pool: pooler rows [1024r, 1024r + 1024) pushed to every rank (X2)
  topk     sigmoid + bias top-8; quant: pre-expert RMSNorm + per-token NVFP4 quantization of the pooled row
  experts  NVFP4 gate/up of every routed slot over this rank's intermediate slice (tcgen05 block-scaled MMA),
           SiLU(gate) * up, per-slot NVFP4 requantization, down GEMM -> partial slot rows pushed to every rank (X3T)
  fin      rank-order sum of the partial slot rows, post-expert RMSNorm x routing weight, slot-order sum
  unpool   [T, 4096] x [2048, 4096]^T (this rank's unpooler rows) pushed to every rank (X4)
  bnd2     post-FFN norm (input scale), residual gate, next layer's input norm -> next attention input + stream

The per-width choices (attention splits and path, which exchanges carry partial sums, the warp-specialized expert
phase) come from ``_plan.plan_for``; the host side (``Workspace``, ``prepare_weights``, ``launch``) validates every
input and the launch geometry before a launch.
"""

from __future__ import annotations

import functools
import hashlib
import inspect
import re
import threading

import torch
import triton
import triton.language as tl
import triton.language.extra.tlx as tlx
from triton import knobs
from triton.runtime import driver
from triton.tools.tensor_descriptor import TensorDescriptor

from ...._catalog import InvalidInput
from . import _experts as _XT
from . import _plan
from . import _sync as _S
from ._plan import DIMS
from ._exchange import _bf16_words, _gather_rows, _norm2_one_exchange, _push, _recv, _sum_parts, _unp_push
from ._attention import _attn_pre, _attn_run, _attn_task_tc, _head_fused, _head_inputs, _merge_task
from ._rows import _quant_row_fast, _quant_w_cols, _topk_row
from ._dense import _dense_pre, _dense_pre_part, _dense_run, _router_pre, _router_run
from ._layout import (
    H,
    HK,
    D,
    NQKV,
    QD,
    GATE_OFF,
    TOPK,
    HP,
    PSL,
    USL,
    PAGE,
    WINDOW,
    TMAX,
    X1W,
    X2W,
    X3W,
    X4W,
    BK,
    KT,
    NBN,
    ATT_SPLITS,
    POISON_OFF,
    X3T_OFF,
    X3T_WORDS,
    X4S_OFF,
    X4S_WORDS,
    F_QKV,
    F_HEAD,
    F_MERGE,
    F_POOL,
    F_TOPK,
    F_QUANT,
    F_UNP,
    CB,
    CW,
    F_B1,
    F_OPP,
    F_COMBC,
    F_RTRX,
    N_FLAGS,
    B_BND,
    B_ROW,
    B_POOL,
    B_RTR,
    B_QNT,
    B_UNP,
    MIN_GRID,
    TREE,
    NUM_WARPS,
    NUM_STAGES,
)

# ----------------------------------------------------------------------------------------------- the layer kernel
# The launch counter ``Workspace.epoch`` holds launches << LAUNCH_SHIFT (2^LAUNCH_SHIFT > any grid).
LAUNCH_SHIFT = tl.constexpr(20)


@triton.jit(do_not_specialize=["layer", "rank"])
def _mono_layer_kernel(
        # inputs / outputs
        X_IN, STREAM_IN, X_OUT, STREAM_OUT,
        # attention metadata and cache
        POS, SEQ, LOC, PT, pt_stride, KC, VC, COS_SIN, kv_kdesc, kv_vdesc,
        # dense weights and norm parameters
        wqkv_desc, wo_desc, wp_desc, wr_desc, RBIAS, wu_desc, A1, B1, PRE1, PEW, POSTW, POSTW2, A2, B2, NEXTW,
        # experts
        a1_desc, a1s_desc, a2_desc, a2s_desc, G1A, G1C, G2A,
        # scratch
        QKV, Q8, ATT_ACC, ATT_ML, ATT_O, Y, XF, SMID, RIN, LOGITS, RID, RWT, POOLED, XQ, XS, PTS, H1, HQ, HS, TS2, EO,
        COMB, UNP, QKVP, POOLP, RLP, UNPP, ERR, PEERS, EPOCH, FLAGS, ECNT, OPP, ACNT, SSW, SSX, RED, GTAB,
        # scalars
        rank, layer, qk_eps, qk_scale, post_eps, pre_eps, fin_eps, router_mult, route_eps,
        # shape, plan (_plan.LayerPlan.constexprs) and test hooks
        T: tl.constexpr, W: tl.constexpr, G: tl.constexpr, ROPE: tl.constexpr, WIN: tl.constexpr, LOOP: tl.constexpr,
        SPL: tl.constexpr, USE_ATC: tl.constexpr, PX2_ON: tl.constexpr, B2X_ON: tl.constexpr, XWS_ON: tl.constexpr,
        TMO: tl.constexpr, DLY_GATE: tl.constexpr = 0, DLY_H1: tl.constexpr = 0, FAULT: tl.constexpr = 0):
    pid = tl.program_id(0)
    TP: tl.constexpr = 1 if T == 1 else (2 if T == 2 else (4 if T <= 4 else 8))
    NS: tl.constexpr = 8 * TP
    tl.static_assert(T <= TMAX)
    tl.static_assert(SPL <= ATT_SPLITS)
    tl.static_assert(G >= MIN_GRID)
    tl.static_assert(G < (1 << LAUNCH_SHIFT))
    phase = layer & 1
    ring = tlx.storage_alias_spec(storage=tlx.storage_kind.smem)
    a_tiles = tlx.local_alloc((128, BK // 2), tl.uint8, NUM_STAGES, reuse=ring)
    a_bf = tlx.local_alloc((128, 128), tl.bfloat16, NUM_STAGES, reuse=ring)
    a_f32 = tlx.local_alloc((128, 64), tl.float32, NUM_STAGES, reuse=ring)
    a_scales = tlx.local_alloc((1, 1, KT, 2, 256), tl.float8e4nv, NUM_STAGES)
    if USE_ATC:
        # tcgen05 attention: its P^T tiles share the expert B tiles' storage (no expert stage runs during attention).
        bt = tlx.storage_alias_spec(storage=tlx.storage_kind.smem)
        b_tiles = tlx.local_alloc((NBN, BK // 2), tl.uint8, KT, reuse=bt)
        tc_p = tlx.local_alloc((128, 16), tl.float8e4nv, 5, reuse=bt)
    else:
        b_tiles = tlx.local_alloc((NBN, BK // 2), tl.uint8, KT)
    # The expert B-scale staging and the dense activation slices are never live at once on a CTA (each dense task waits
    # for its MMAs; the expert phase ends with an accumulator wait): one SMEM region for both frees 16 KB of scratch for
    # the attention tiles.
    bx = tlx.storage_alias_spec(storage=tlx.storage_kind.smem)
    b_scales = tlx.local_alloc((1, 1, KT, 2, 256), tl.float8e4nv, KT, reuse=bx)
    # Warp-specialized expert phase (experts_tp_ws) at this width: two TMEM accumulators and its own barriers.
    acc = tlx.local_alloc((128, NBN), tl.float32, 2 if XWS_ON else 1, tlx.storage_kind.tmem)
    accd = tlx.local_alloc((128, 16), tl.float32, 1, tlx.storage_kind.tmem)
    xb = tlx.local_alloc((16, 128), tl.bfloat16, NUM_STAGES, reuse=bx)
    if USE_ATC:
        tc_q = tlx.local_alloc((8, D), tl.float8e4nv, 1, reuse=bx)
    # tcgen05 attention: tiles per chunk (a sliding split spans up to cdiv(33, SPL) pages) and K / V stages.
    TC_TPS: tl.constexpr = ((((WIN // PAGE + 1) + SPL - 1) // SPL + 1) // 2) if WIN > 0 else 4
    # One chunk per split (and one split per CTA) on sliding layers: a single K / V stage; full layers stream chunks
    # of 512 keys through two stages.
    TC_NSTG: tl.constexpr = 1 if WIN > 0 else 2
    # Ring stages (32 KB = 4 tiles) the attention leaves free: o_proj's first TC_NPRE weight tiles go there before it.
    TC_NPRE: tl.constexpr = NUM_STAGES - (2 * TC_TPS * TC_NSTG + 3) // 4 if TC_TPS <= 5 else 0
    if USE_ATC:
        tl.static_assert(TC_TPS <= 5)
        kvt = tlx.local_alloc((2, PAGE, D), tl.float8e4nv, 16, reuse=ring)
        tbar = tlx.alloc_barriers(TC_NSTG, arrive_count=1)
        tmbar = tlx.alloc_barriers(1, arrive_count=1)
        tc_s = tlx.local_alloc((128, 8), tl.float32, TC_TPS, tlx.storage_kind.tmem)
        tc_o = tlx.local_alloc((D, 16), tl.float32, 1, tlx.storage_kind.tmem)
    full = tlx.alloc_barriers(NUM_STAGES, arrive_count=1)
    mma_bar = tlx.alloc_barriers(NUM_STAGES, arrive_count=1)
    acc_bar = tlx.alloc_barriers(1, arrive_count=1)
    if XWS_ON:
        accf = tlx.alloc_barriers(2, arrive_count=1)
        acce = tlx.alloc_barriers(2, arrive_count=1)
        bfull = tlx.alloc_barriers(3, arrive_count=1)
    kc = 0
    ac = 0
    # Before the programmatic-dependent-launch wait (the previous layer may still run): only static weights, the first
    # ring stages of this CTA's qkvg task.
    NQT: tl.constexpr = (NQKV // 128) * 4
    tl.static_assert(NQT <= MIN_GRID)
    if pid < NQT:
        _dense_pre(wqkv_desc, a_bf, full, mma_bar, 0, (pid // 4) * 128, (pid % 4) * 2048, 16)
    tl.extra.cuda.gdc_wait()
    # The next layer's CTAs land on SMs as this launch's CTAs exit.
    tl.extra.cuda.gdc_launch_dependents()
    # The launch tag: the device-side launch counter (EPOCH >> LAUNCH_SHIFT, advanced by every launch at its end,
    # below), mapped to [1, 2^31 - 1] so that it is never 0, the value of a cleared flag. Tags repeat after 2^31 - 1
    # launches.
    tag = ((tl.load(EPOCH) >> LAUNCH_SHIFT) % 0x7FFFFFFF + 1).to(tl.int32)
    tr = tl.arange(0, 16)
    c128 = tl.arange(0, 128)
    X4OFF = 2 * W * TMAX * (X1W + X2W + X3W)
    # Test hooks (FAULT): 1: rank 0 drops its attention-output push to rank 1; 2: also its pooled and unpooler pushes;
    # 3: CTA 1 publishes none of its flags (as if it were not resident); 4: rank 0 drops one sum-of-squares word of
    # the attention boundary; 5: rank 0 drops the gate/up words of the first 64 intermediate columns of every slot.
    drop1 = tl.where(((FAULT == 1) | (FAULT == 2)) & (rank == 0), 1, -1)
    drop2 = tl.where((FAULT == 2) & (rank == 0), 1, -1)
    ptag = tag
    if FAULT == 3:
        ptag = tl.where(pid == 1, 0, tag)

    # qkvg: 144 tasks = 36 tiles of 128 rows x 4 K-quarters, FP32 partials, one flag each.
    for task in range(pid, NQT, G):
        tile = task // 4
        kq = task % 4
        o, kc, ac = _dense_run(wqkv_desc, a_bf, xb, accd, full, mma_bar, acc_bar, kc, ac, tile * 128, kq * 2048, 16,
                               X_IN, H, T)
        if DLY_GATE > 0:
            # Test hook: hold back the gate tiles (columns >= GATE_OFF) so that a consumer that reads them without
            # waiting for their flags sees the previous launch's partials.
            if tile * 128 >= GATE_OFF:
                for _ in range(DLY_GATE):
                    _S.nanosleep(1000)
        tl.store(QKVP + (kq * TMAX + tr[:, None]) * NQKV + tile * 128 + c128[None, :], o, mask=tr[:, None] < T)
        _S.publish(FLAGS, F_QKV + task, ptag)

    # head (t, h): one poll of the q, k / v and gate tiles of head h (the merge, after an F_HEAD acquire of every
    # split, then reads the gate partials without a flag wait of its own).
    for task in range((pid + G - B_ROW) % G, T * HK, G):
        t = task // HK
        h = task % HK
        hc, hs, hslot = _head_inputs(POS, LOC, COS_SIN, t, ROPE)
        i64 = tl.arange(0, 64)
        qi = i64 % 16
        ki = (i64 - 16) % 8
        gi = (i64 - 24) % 16
        fl = tl.where(
            i64 < 16, (h * 4 + qi // 4) * 4 + qi % 4,
            tl.where(i64 < 24, tl.where(ki < 4, (16 + h // 2) * 4 + ki % 4, (18 + h // 2) * 4 + ki % 4),
                     tl.where(i64 < 40, (20 + h * 4 + gi // 4) * 4 + gi % 4, (h * 4 + qi // 4) * 4 + qi % 4)))
        _S.wait(FLAGS, F_QKV + fl, tag, ERR, TMO)
        _head_fused(QKVP, QKV, Q8, KC, VC, t, h, qk_eps, ROPE, True, hc, hs, hslot)
        _S.publish(FLAGS, F_HEAD + task, ptag)
    # o_proj's first ring tiles go out before the attention (a CTA holds at most one o_proj task: 128 tasks <= G). The
    # register-path attention does not use the ring; the tcgen05 attention leaves TC_NPRE ring stages free.
    OPRE_ON: tl.constexpr = not USE_ATC
    OPRE_TC: tl.constexpr = USE_ATC and (TC_NPRE > 0)
    TC_OPF0: tl.constexpr = TC_NPRE if OPRE_TC else 0
    tc_tb = ((kc + TC_OPF0) % NUM_STAGES) * 4
    if OPRE_TC:
        if pid < (H // 128) * 2:
            _dense_pre_part(wo_desc, a_bf, full, mma_bar, kc, (pid // 2) * 128, (pid % 2) * (QD // 2), 0, TC_NPRE)
    if OPRE_ON:
        if pid < (H // 128) * 2:
            _dense_pre(wo_desc, a_bf, full, mma_bar, kc, (pid // 2) * 128, (pid % 2) * (QD // 2), QD // 256)

    # attention splits (SPL per row and KV head, fewer for more rows); the last split of (t, h) to finish (an arrival
    # counter per width that advances by SPL per launch) merges them and applies the output norm x gate. The register
    # path: bounds, page ids and the first page's K / V gathered before the head wait, one page per softmax step.
    ait = 0
    tmit = 0
    for task in range(pid, T * HK * SPL, G):
        th = task // SPL
        if USE_ATC:
            ait, tmit = _attn_task_tc(Q8, KC, VC, kv_kdesc, kv_vdesc, kvt, tc_q, tc_p, tc_s, tc_o, tbar, tmbar, PT,
                                      pt_stride, SEQ, ATT_ACC, ATT_ML, FLAGS, F_HEAD + th, tag, ERR, th // HK, th % HK,
                                      task % SPL, qk_scale, ait, tmit, tc_tb, WIN, SPL, TC_TPS, TC_NSTG, TMO)
        else:
            L_, lo_, b0_, b1_, kvo_, kn_, vn_ = _attn_pre(KC, VC, PT, pt_stride, SEQ, th // HK, th % HK, task % SPL,
                                                          WIN, SPL, 1)
            _S.wait1(FLAGS, F_HEAD + th, tag, ERR, TMO)
            _attn_run(Q8, KC, VC, PT, pt_stride, ATT_ACC, ATT_ML, th // HK, th % HK, task % SPL, qk_scale, L_, lo_, b0_,
                      b1_, kvo_, kn_, vn_, SPL, 1)
        tl.debug_barrier()
        # Arrival counters per (width, layer kind): full and sliding layers may use different split counts.
        old = tl.atomic_add(ACNT + ((TP // 2) + (5 if WIN == 0 else 0)) * (TMAX * HK) + th, 1, sem="acq_rel",
                            scope="gpu")
        if ((old + 1) & (SPL - 1)) == 0:
            h = th % HK
            _merge_task(ATT_ACC, ATT_ML, QKVP, QKV, Y, ATT_O, th // HK, h, qk_eps, True, SPL)
            _S.publish(FLAGS, F_MERGE + th, ptag)
    if USE_ATC:
        # The ring returns to the weight TMA loads (async proxy) after the generic-proxy reads of the K/V stages.
        tl.debug_barrier()
        tlx.fence_async_shared()

    # o_proj partial: 128 tasks = 64 tiles of 128 rows x 2 K-halves (heads 0-1 / 2-3, each waits only for its
    # heads' merges); the second half hands its FP32 partial to the first, which adds it, rounds to BF16 once and
    # pushes X1. Weights go out before the waits.
    for task in range(pid, (H // 128) * 2, G):
        tile = task // 2
        kh = task % 2
        if OPRE_TC:
            _dense_pre_part(wo_desc, a_bf, full, mma_bar, kc, tile * 128, kh * (QD // 2), TC_NPRE, NUM_STAGES)
        elif not OPRE_ON:
            _dense_pre(wo_desc, a_bf, full, mma_bar, kc, tile * 128, kh * (QD // 2), QD // 256)
        mi = tl.arange(0, 16)
        _S.wait(FLAGS, F_MERGE + tl.where(mi < T * 2, (mi // 2) * HK + kh * 2 + mi % 2, kh * 2), tag, ERR, TMO)
        o, kc, ac = _dense_run(wo_desc, a_bf, xb, accd, full, mma_bar, acc_bar, kc, ac, tile * 128, kh * (QD // 2),
                               QD // 256, Y, QD, T)
        if kh == 1:
            tl.store(OPP + tr[:, None] * H + tile * 128 + c128[None, :], o, mask=tr[:, None] < T)
            _S.publish(FLAGS, F_OPP + tile, ptag)
        else:
            _S.wait1(FLAGS, F_OPP + tile, tag, ERR, TMO)
            o = o + tl.load(OPP + tr[:, None] * H + tile * 128 + c128[None, :], mask=tr[:, None] < T, other=0.0)
            words = _bf16_words(o.to(tl.bfloat16))
            off = ((phase * W + rank) * TMAX + tr[:, None]) * X1W + tile * 64 + tl.arange(0, 64)[None, :]
            _push(PEERS, off, words, tr[:, None] < T, rank, TMAX * X1W, W, LOOP, True, drop1)

    # attention boundary, row t in CB chunks of CW columns: X1 receive, rank-order sum, norms with one sum-of-squares
    # exchange (_norm2_one_exchange). The pooler / router task of this CTA issues its first ring tiles first.
    cw = tl.arange(0, CW)
    RKP: tl.constexpr = 32  # router K parts: each task's tiles must fit the ring
    tl.static_assert(8192 // RKP // 64 <= NUM_STAGES)
    RNS: tl.constexpr = 8192 // RKP // 64
    hp = (pid + G - B_POOL) % G
    if hp < 64:
        _dense_pre(wp_desc, a_bf, full, mma_bar, kc, (hp // 8) * 128, (hp % 8) * 1024, 8)
    hr = (pid + G - B_RTR) % G
    if hr < 2 * RKP:
        _router_pre(wr_desc, a_f32, full, mma_bar, kc, (hr // RKP) * 128, (hr % RKP) * (64 * RNS), RNS)
    for q in range((pid + G - B_BND) % G, T * CB, G):
        t = q // CB
        c = q % CB
        col = c * CW + cw
        # Per-column inputs of the norms before the X1 wait (their load latency off the critical path).
        s_in = tl.load(STREAM_IN + t * H + col)
        a1 = tl.load(A1 + col)
        b1 = tl.load(B1 + col)
        pre1 = tl.load(PRE1 + col).to(tl.float32)
        ta1 = tl.sum((a1 * s_in) * (a1 * s_in), 0, reduction_ordering=TREE)
        # One tensor per source (same layout): the rank-order sum is elementwise (no cross-warp reductions).
        o1 = (phase * W * TMAX + t) * X1W + c * (CW // 2) + tl.arange(0, CW // 2)[None, :]
        v0, v1, v2, v3 = _XT._recv4(PEERS, ERR, rank, o1, TMAX * X1W, LOOP, TMO)
        attn_out = tl.reshape(_XT._rank_sum4(v0, v1, v2, v3), [CW])
        tl.store(UNP + t * H + col, attn_out)
        x = attn_out.to(tl.float32)
        new_stream, r2 = _norm2_one_exchange(x, s_in, a1, b1, SSW, 0, t, c, post_eps, pre_eps, tag, ERR, ta1, TMO,
                                             FAULT == 4, rank)
        tl.store(SMID + t * H + col, new_stream)
        out = new_stream * r2 * pre1
        tl.store(XF + t * H + col, out.to(tl.bfloat16))
        tl.store(RIN + t * H + col, out)
        _S.publish(FLAGS, F_B1 + q, ptag)

    # pooler (64 tasks = 8 tiles x 8 K-parts) and router (64 tasks = 2 tiles x 32 K-parts): weights first.
    trow = tl.where(tl.arange(0, 8) < T, tl.arange(0, 8), 0)
    tchunk = tl.where(tl.arange(0, 64) < T * CB, tl.arange(0, 64), 0)
    for task in range((pid + G - B_POOL) % G, 64, G):
        tile = task // 8
        kp = task % 8
        _S.wait(FLAGS, F_B1 + tchunk, tag, ERR, TMO)
        o, kc, ac = _dense_run(wp_desc, a_bf, xb, accd, full, mma_bar, acc_bar, kc, ac, tile * 128, kp * 1024, 8, XF, H,
                               T)
        tl.store(POOLP + (kp * TMAX + tr[:, None]) * PSL + tile * 128 + c128[None, :], o, mask=tr[:, None] < T)
        if PX2_ON:
            # Arrival counter per tile (advances by 8 per launch): the last K-part sums the partials in K-part order
            # (the quant row's _sum_parts arithmetic) and pushes this tile's 64 X2 words of every row.
            tl.debug_barrier()
            old = tl.atomic_add(ECNT + tile, 1, sem="acq_rel", scope="gpu")
            if ((old + 1) & 7) == 0:
                pp = POOLP + tr[:, None] * PSL + tile * 128 + c128[None, :]
                ps = tl.load(pp, mask=tr[:, None] < T, other=0.0)
                for p in tl.static_range(1, 8):
                    ps += tl.load(pp + p * (TMAX * PSL), mask=tr[:, None] < T, other=0.0)
                off2 = (2 * W * TMAX * X1W + ((phase * W + rank) * TMAX + tr[:, None]) * X2W + tile * 64 +
                        tl.arange(0, 64)[None, :])
                _push(PEERS, off2, _bf16_words(ps.to(tl.bfloat16)), tr[:, None] < T, rank, TMAX * X2W, W, LOOP, True,
                      drop2)
        else:
            _S.publish(FLAGS, F_POOL + task, ptag)
    for task in range((pid + G - B_RTR) % G, 2 * RKP, G):
        et = task // RKP
        kp = task % RKP
        _S.wait(FLAGS, F_B1 + tchunk, tag, ERR, TMO)
        o, kc = _router_run(wr_desc, a_f32, full, mma_bar, kc, et * 128, kp * (64 * RNS), RNS, RIN, H, T)
        tl.store(RLP + (kp * TMAX + tr[:, None]) * 256 + et * 128 + c128[None, :], o, mask=tr[:, None] < T)
        _S.publish(FLAGS, F_RTRX + task, ptag)

    # top-8 per row and pre-expert norm + quant of the gathered pooled row.
    for t in range((pid + G - B_ROW) % G, T, G):
        live = True
        _S.wait(FLAGS, F_RTRX + tl.arange(0, 2 * RKP), tag, ERR, TMO)
        e256 = tl.arange(0, 256)
        lg = _sum_parts(RLP + t * 256 + e256[None, :], TMAX * 256, RKP)
        tl.store(LOGITS + t * 256 + e256, lg, mask=live)
        tl.debug_barrier()
        _topk_row(LOGITS, RBIAS, RID, RWT, t, router_mult, route_eps, live)
        _S.publish(FLAGS, F_TOPK + t, ptag)
    for t in range((pid + G - B_QNT) % G, T, G):
        if DLY_H1 > 0:
            # Test hook: hold back the zeroing of the row's marked H1 words (a down-group poller that has not
            # acquired this row's F_QUANT sees the previous launch's words).
            for _ in range(DLY_H1):
                _S.nanosleep(1000)
        # The fence-free H1 handoff: this row's slots' marked words are zeroed before the row's F_QUANT publish.
        _XT.h1_reset_row(H1, t)
        live = True
        wq = _quant_w_cols(PEW)
        if not PX2_ON:
            _S.wait(FLAGS, F_POOL + tl.arange(0, 64), tag, ERR, TMO)
            c1k = tl.arange(0, PSL)
            ps = _sum_parts(POOLP + t * PSL + c1k[None, :], TMAX * PSL, 8)
            off2 = 2 * W * TMAX * X1W + ((phase * W + rank) * TMAX + t) * X2W + tl.arange(0, X2W)
            _push(PEERS, off2, _bf16_words(ps.to(tl.bfloat16)), off2 >= 0, rank, TMAX * X2W, W, LOOP, live, drop2)
        v = _recv(PEERS, ERR, rank, 2 * W * TMAX * X1W + (phase * W * TMAX + t) * X2W, X2W, W, LOOP, TMO, live)
        tl.store(POOLED + t * HP + tl.arange(0, W * 2 * X2W), _gather_rows(v, W, X2W), mask=live)
        _quant_row_fast(POOLED, PEW, XQ, XS, PTS, t, pre_eps, live, v, wq)
        _S.publish(FLAGS, F_QUANT + t, ptag)

    # Experts (_experts): every rank computes all T * 8 slots over its 1024-value intermediate slice; the down
    # epilogues push the partial rows (X3T); the finalize chunks sum them in rank order (replicated on every rank). Each
    # CTA keeps its group table in its own GTAB slice: indices from it address the stores, so no other stage may write
    # there (after a wait gave up, other stages of the launch can still be running).
    xok = _S.wait(FLAGS, F_TOPK + trow, tag, ERR, TMO)
    if XWS_ON:
        kc, ac = _XT.experts_tp_ws(a1_desc, a1s_desc, a2_desc, a2s_desc, a_tiles, a_scales, b_tiles, b_scales, acc,
                                   full, mma_bar, accf, acce, bfull, kc, ac, RID, XQ, XS, PTS, G1A, G1C, G2A, H1, HQ,
                                   HS, TS2, EO, PEERS, X3T_OFF, phase, FLAGS, F_QUANT, tag, ERR, rank, pid, G, GTAB,
                                   xok, T, NS, W, LOOP, TMO, FAULT == 5)
    else:
        kc, ac = _XT.experts_tp(a1_desc, a1s_desc, a2_desc, a2s_desc, a_tiles, a_scales, b_tiles, b_scales, acc, full,
                                mma_bar, acc_bar, kc, ac, RID, XQ, XS, PTS, G1A, G1C, G2A, H1, HQ, HS, TS2, EO, PEERS,
                                X3T_OFF, phase, FLAGS, F_QUANT, tag, ERR, rank, pid, G, GTAB, T, NS, W, LOOP, TMO,
                                FAULT == 5)
    # This CTA's unpooler task issues its first ring tiles before its finalize chunk.
    hu = (pid + G - B_UNP) % G
    if hu < 128:
        _dense_pre(wu_desc, a_bf, full, mma_bar, kc, (hu // 8) * 128, (hu % 8) * 512, 4)
    for q in range((pid + G - B_ROW) % G, T * CB, G):
        _XT.finalize_tp_chunk(RWT, POSTW, COMB, RED, PEERS, FLAGS, F_COMBC, SSX, ERR, X3T_OFF, phase, q // CB, q % CB,
                              rank, fin_eps, tag, ptag, W, CB, LOOP, TMO)

    # unpooler rows of this rank (128 tasks = 16 tiles x 8 K-parts): weights first.
    for task in range((pid + G - B_UNP) % G, 128, G):
        tile = task // 8
        kp = task % 8
        _S.wait(FLAGS, F_COMBC + trow * CB + kp, tag, ERR, TMO)
        o, kc, ac = _dense_run(wu_desc, a_bf, xb, accd, full, mma_bar, acc_bar, kc, ac, tile * 128, kp * 512, 4, COMB,
                               HP, T)
        tl.store(UNPP + (kp * TMAX + tr[:, None]) * USL + tile * 128 + c128[None, :], o, mask=tr[:, None] < T)
        if B2X_ON:
            # Arrival counter per tile (+8 per launch; ECNT 16 .. 31): the last K-part sums and pushes the tile.
            tl.debug_barrier()
            uold = tl.atomic_add(ECNT + 16 + tile, 1, sem="acq_rel", scope="gpu")
            if ((uold + 1) & 7) == 0:
                _unp_push(UNPP, SMID, POSTW2, A2, B2, PEERS, rank, tile, phase, X4OFF, T, W, LOOP, drop2)
        else:
            _S.publish(FLAGS, F_UNP + task, ptag)

    # FFN boundary, row t in CB chunks: each chunk CTA sums the K-parts of USL / CB of this rank's unpooler columns
    # and pushes them (X4), then receives its CW gathered columns (one source rank) and runs the norms.
    SL: tl.constexpr = USL // CB
    for q in range((pid + G - B_BND) % G, T * CB, G):
        t = q // CB
        c = q % CB
        col = c * CW + cw
        # Per-column inputs of the norms before the waits (SMID: this CTA's own boundary-1 output).
        pw2 = tl.load(POSTW2 + col).to(tl.float32)
        smid = tl.load(SMID + t * H + col)
        a2 = tl.load(A2 + col)
        b2 = tl.load(B2 + col)
        nw = tl.load(NEXTW + col).to(tl.float32)
        ta2 = tl.sum((a2 * smid) * (a2 * smid), 0, reduction_ordering=TREE)
        if B2X_ON:
            src = (c * CW) // USL
            v = _recv(PEERS, ERR, rank, X4OFF + ((phase * W + src) * TMAX + t) * X4W + ((c * CW) % USL) // 2, CW // 2,
                      1, LOOP, TMO)
            branch = _gather_rows(v, 1, CW // 2)
            tl.store(UNP + (TMAX + t) * H + col, branch)
            x = (branch.to(tl.float32) * pw2).to(tl.bfloat16).to(tl.float32)
            # The 64 tiles' four sums of row t (rank-major = column order), combined in one balanced tree.
            sv = _recv(PEERS, ERR, rank, X4S_OFF + ((phase * W * TMAX + t) * CB + c) * 64, 64, W, LOOP, TMO, True,
                       CB * 64)
            tot = tl.sum(tl.reshape(sv.to(tl.float32, bitcast=True), [W * 16, 4]), 0, reduction_ordering=TREE)
            j4 = tl.arange(0, 4)
            t0 = tl.sum(tl.where(j4 == 0, tot, 0.0), 0)
            ta = tl.sum(tl.where(j4 == 1, tot, 0.0), 0)
            tb = tl.sum(tl.where(j4 == 2, tot, 0.0), 0)
            tc = tl.sum(tl.where(j4 == 3, tot, 0.0), 0)
            r1 = tl.rsqrt(t0 / H + post_eps)
            new_stream = a2 * smid + b2 * (x * r1).to(tl.bfloat16).to(tl.float32)
            r2 = tl.rsqrt(tl.maximum(ta + 2.0 * r1 * tb + r1 * r1 * tc, 0.0) / H + pre_eps)
            tl.store(STREAM_OUT + t * H + col, new_stream)
        else:
            # Only the unpooler tiles of this chunk's SL columns (SL / 128 tiles x 8 K-parts), not all of them.
            u16 = tl.arange(0, (SL // 128) * 8)
            _S.wait(FLAGS, F_UNP + ((c * SL) // 128 + u16 // 8) * 8 + u16 % 8, tag, ERR, TMO)
            cs = c * SL + tl.arange(0, SL)
            us = _sum_parts(UNPP + t * USL + cs[None, :], TMAX * USL, 8)
            off4 = X4OFF + ((phase * W + rank) * TMAX + t) * X4W + c * (SL // 2) + tl.arange(0, SL // 2)
            _push(PEERS, off4, _bf16_words(us.to(tl.bfloat16)), off4 >= 0, rank, TMAX * X4W, W, LOOP, True, drop2)
            src = (c * CW) // USL
            v = _recv(PEERS, ERR, rank, X4OFF + ((phase * W + src) * TMAX + t) * X4W + ((c * CW) % USL) // 2, CW // 2,
                      1, LOOP, TMO)
            branch = _gather_rows(v, 1, CW // 2)
            tl.store(UNP + (TMAX + t) * H + col, branch)
            x = (branch.to(tl.float32) * pw2).to(tl.bfloat16).to(tl.float32)
            new_stream, r2 = _norm2_one_exchange(x, smid, a2, b2, SSW, 2, t, c, post_eps, pre_eps, tag, ERR, ta2, TMO)
            tl.store(STREAM_OUT + t * H + col, new_stream)
        out = new_stream * r2 * nw
        tl.store(X_OUT + t * H + col, out.to(tl.bfloat16))

    # Advance the launch counter by one launch: the G CTAs' additions sum to 2^LAUNCH_SHIFT (CTA 0 adds the rest), and
    # any proper subset of them sums to less, so a CTA that reads EPOCH before its own addition sees this launch's
    # count whatever the other CTAs have added. The adds return nothing (no CTA waits for an atomic at its exit); stream
    # order, or the next launch's programmatic-dependent-launch wait, orders them before the next launch's reads.
    tl.atomic_add(EPOCH, tl.where(pid == 0, (1 << LAUNCH_SHIFT) - (G - 1), 1).to(tl.int64), sem="relaxed", scope="gpu")


# ----------------------------------------------------------------------------------------------- host side
@functools.lru_cache(maxsize=None)
def num_sms(device_index):
    return torch.cuda.get_device_properties(device_index).multi_processor_count


DEFAULT_TIMEOUT_NS = 20_000_000_000


def plane_words(world=DIMS.world):
    """32-bit words of one rank's push plane (X1..X4, two phases each, 16 poison words, the expert partial rows and the
    FFN boundary partial sums)."""
    if world != DIMS.world:
        raise InvalidInput(f"muse_decode_layer: world {world} != {DIMS.world}")
    return 2 * world * TMAX.value * (X1W.value + X2W.value + X3W.value + X4W.value) + 16 + X3T_WORDS + X4S_WORDS


def _plane_layout():
    return (plane_words(), POISON_OFF.value, X3T_OFF.value, X4S_OFF.value, N_FLAGS, MIN_GRID.value)


def protocol_digest(timeout_ns=DEFAULT_TIMEOUT_NS):
    """Hash of the cross-rank protocol of this build: model dimensions, the per-width plans, the plane layout, the
    deadline and the kernel source (Triton's cache key of the layer kernel covers its source, the functions it calls
    and the globals they read). Ranks whose digests differ would wait for words that never come."""
    return protocol_digest_of(_mono_layer_kernel.cache_key, timeout_ns)


def protocol_digest_of(kernel_key, timeout_ns=DEFAULT_TIMEOUT_NS):
    return _plan.protocol_digest("sm100", DIMS.world, extra=(_plane_layout(), timeout_ns, kernel_key))


def check_protocol_agreement(digests):
    """Raise ``InvalidInput`` unless every rank's ``protocol_digest()`` (``digests[r]``) is the same."""
    bad = [r for r, d in enumerate(digests) if d != digests[0]]
    if bad:
        raise InvalidInput(f"muse_decode_layer: ranks {bad} run a different kernel or plan than rank 0 (protocol "
                           f"digests {sorted(set(digests))}); every rank must run the same build")


class Workspace:
    """Per-rank state of the layer kernel: scratch buffers, flags, counters, the launch counter and the push plane.

    ``group`` (a ``torch.distributed`` process group of ``DIMS.world`` ranks, one GPU each, on one node): the plane is a
    symmetric-memory allocation peer-mapped over the group (collective), and every rank checks that all ranks run the
    same protocol (``protocol_digest``). ``group=None``: one GPU stands in for all ranks (for tests): this rank's pushes
    fill every source slot of its own plane, so each exchange sums ``world`` copies of this rank's partials. Calls on
    one workspace must not overlap (one stream, or ordered streams). ``timeout_s``: the deadline of every wait.

    Each launch takes its tag from a device-side launch counter that the launch itself advances, so CUDA-graph replays
    and repeated calls need no host action. ``err`` (int32, a word of this rank's plane) is 0 while healthy; a wait
    that gives up ORs in its bit (``_sync.ERR_*``: 2 a cross-rank receive, 4 a flag wait, 8 a sum-of-squares exchange,
    16 an expert handoff), and a cross-rank receive that gives up ORs 256 into every rank's ``err``. After that the
    outputs of every launch, on every rank, are undefined (every wait stops at its next check, so launches still
    complete) until ``reset()``. ``error()`` returns this rank's word, with 256 added when another rank's word is
    non-zero, so every rank reports every failure; once it has returned a non-zero value, ``launch`` raises until
    ``reset()``."""

    def __init__(self, device, *, group=None, timeout_s=DEFAULT_TIMEOUT_NS / 1e9, max_slots=64):
        device = torch.device(device)
        if device.type != "cuda":
            raise InvalidInput(f"muse_decode_layer: workspace device {device} is not a CUDA device")
        if device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        if max_slots < TMAX.value * TOPK.value:
            raise InvalidInput(f"muse_decode_layer: max_slots {max_slots} < {TMAX.value * TOPK.value}")
        if not 0.001 <= timeout_s <= 3600:
            raise InvalidInput(f"muse_decode_layer: timeout_s {timeout_s} must be in [0.001, 3600]")
        self.device, self.world, self.group = device, DIMS.world, group
        self.timeout_ns = int(timeout_s * 1e9)
        self._needs_reset = False
        with torch.cuda.device(device):
            if group is None:
                self.rank, self.single_gpu = 0, True
                self.plane = torch.zeros(plane_words(), dtype=torch.int32, device=device)
                peers = [self.plane.data_ptr()] * self.world
                self._peer_err = []
            else:
                import torch.distributed as dist
                import torch.distributed._symmetric_memory as symm_mem

                if dist.get_world_size(group) != self.world:
                    raise InvalidInput(f"muse_decode_layer: group of {dist.get_world_size(group)} ranks, "
                                       f"expected {self.world}")
                self.rank, self.single_gpu = dist.get_rank(group), False
                self.plane = symm_mem.empty(plane_words(), dtype=torch.int32, device=device)
                self.plane.zero_()
                handle = symm_mem.rendezvous(self.plane, group)
                peers = [int(p) for p in handle.buffer_ptrs]
                self._handle = handle
                self._peer_err = [
                    handle.get_buffer(r, (1, ), torch.int32, POISON_OFF.value)
                    for r in range(self.world)
                    if r != self.rank
                ]
                torch.cuda.synchronize(device)
                digests = [None] * self.world
                dist.all_gather_object(digests, protocol_digest(self.timeout_ns), group=group)
                check_protocol_agreement(digests)
            if len(peers) != self.world or any(p % 16 for p in peers):
                raise InvalidInput(f"muse_decode_layer: plane base addresses {peers} must be 16-byte aligned")
            self._alloc(device, peers, max_slots)

    def _alloc(self, device, peers, max_slots):
        f = dict(device=device)
        t, d = TMAX.value, DIMS
        self.qkv = torch.zeros(t, d.qkv_rows, dtype=torch.bfloat16, **f)
        self.q8 = torch.zeros(t, d.q_width, dtype=torch.float8_e4m3fn, **f)
        self.att_acc = torch.zeros(t * d.kv_heads * ATT_SPLITS.value, 8, d.head_dim, dtype=torch.float32, **f)
        self.att_ml = torch.zeros(t * d.kv_heads * ATT_SPLITS.value, 16, dtype=torch.float32, **f)
        self.att_o = torch.zeros(t, d.q_width, dtype=torch.bfloat16, **f)
        self.y = torch.zeros(t, d.q_width, dtype=torch.bfloat16, **f)
        self.xf = torch.zeros(t, d.hidden, dtype=torch.bfloat16, **f)
        self.smid = torch.zeros(t, d.hidden, dtype=torch.float32, **f)
        self.rin = torch.zeros(t, d.hidden, dtype=torch.float32, **f)
        self.logits = torch.zeros(t, d.experts, dtype=torch.float32, **f)
        self.rid = torch.full((t * d.top_k, ), -1, dtype=torch.int32, **f)
        self.rwt = torch.zeros(t * d.top_k, dtype=torch.float32, **f)
        self.pooled = torch.zeros(t, d.pooled, dtype=torch.bfloat16, **f)
        self.xq = torch.zeros(t, d.pooled // 2, dtype=torch.uint8, **f)
        self.xs = torch.zeros(t, d.pooled // 16, dtype=torch.uint8, **f)
        self.pts = torch.zeros(t, dtype=torch.float32, **f)
        self.h1 = torch.zeros(max_slots, d.pooled, dtype=torch.bfloat16, **f)
        self.hq = torch.zeros(max_slots, d.pooled // 2, dtype=torch.uint8, **f)
        self.hs = torch.zeros(max_slots, d.pooled // 16, dtype=torch.uint8, **f)
        self.ts2 = torch.zeros(max_slots, dtype=torch.float32, **f)
        self.eo = torch.zeros(max_slots, d.pooled, dtype=torch.bfloat16, **f)
        self.comb = torch.zeros(t, d.pooled, dtype=torch.bfloat16, **f)
        self.unp = torch.zeros(2 * t, d.hidden, dtype=torch.bfloat16, **f)
        self.qkvp = torch.zeros(4, t, d.qkv_rows, dtype=torch.float32, **f)
        self.poolp = torch.zeros(8, t, d.pool_rows, dtype=torch.float32, **f)
        self.rlp = torch.zeros(64, t, d.experts, dtype=torch.float32, **f)
        self.unpp = torch.zeros(8, t, d.unpool_rows, dtype=torch.float32, **f)
        self.err = self.plane[POISON_OFF.value:POISON_OFF.value + 1]
        self.peers = torch.tensor([int(p) for p in peers], dtype=torch.int64, **f)
        self.epoch = torch.zeros(1, dtype=torch.int64, **f)  # launches << LAUNCH_SHIFT
        self.flags = torch.zeros(N_FLAGS, dtype=torch.int32, **f)
        self.ecnt = torch.zeros(max_slots, dtype=torch.int32, **f)
        self.opp = torch.zeros(t, d.hidden, dtype=torch.float32, **f)
        self.acnt = torch.zeros(2 * 5 * t * 4, dtype=torch.int32, **f)
        self.ssw = torch.zeros(4 * t * 8 * 5, dtype=torch.int64, **f)
        self.ssx = torch.zeros(6 * t * 8 * 8, dtype=torch.float32, **f)
        self.red = torch.zeros(t * 8, d.pooled, dtype=torch.bfloat16, **f)
        self.gtab = torch.zeros(num_sms(device.index) * 576, dtype=torch.int32, **f)  # expert group table per CTA

    def error(self):
        """This rank's error word, with ``_sync.ERR_PEER`` (256) added when another rank's word is non-zero (read over
        the plane mapping); 0 when healthy. A non-zero value makes ``launch`` raise until ``reset()``."""
        e = int(self.err.item())
        if any(int(w.item()) for w in self._peer_err):
            e |= _S.ERR_PEER.value
        if e:
            self._needs_reset = True
        return e

    def reset(self):
        """Clear the error word, the planes, the flags and the counters after a failure. Collective over the group:
        every rank synchronizes its device, the ranks meet, each clears its own state (so no word of an earlier launch
        is left in any plane), and the ranks meet again before anyone launches."""
        torch.cuda.synchronize(self.device)
        if self.group is not None:
            import torch.distributed as dist

            dist.barrier(group=self.group)
        with torch.cuda.device(self.device):
            for t in (self.plane, self.flags, self.ecnt, self.acnt, self.ssw, self.ssx, self.epoch):
                t.zero_()
        torch.cuda.synchronize(self.device)
        if self.group is not None:
            dist.barrier(group=self.group)
        self._needs_reset = False

    def scratch_args(self):
        return (self.qkv, self.q8, self.att_acc, self.att_ml, self.att_o, self.y, self.xf, self.smid, self.rin,
                self.logits, self.rid, self.rwt, self.pooled, self.xq, self.xs, self.pts, self.h1, self.hq, self.hs,
                self.ts2, self.eo, self.comb, self.unp, self.qkvp, self.poolp, self.rlp, self.unpp, self.err,
                self.peers, self.epoch, self.flags, self.ecnt, self.opp, self.acnt, self.ssw, self.ssx, self.red,
                self.gtab)


# Every per-rank weight of a layer: name -> (shape, dtype). Expert weights are this rank's intermediate slice of every
# expert in the TensorRT-LLM NVFP4 layout (as ``moe_nvfp4`` reads them in place): ``w13`` [E, 2I, K/2] E2M1 pairs,
# ``s13`` [E, 2I, K/16] E4M3 (128x4-swizzled), ``w2`` [E, H_pooled, I/2], ``s2`` [E, H_pooled, I/16].
def _weight_specs():
    d, f32, bf16, u8, e4m3 = DIMS, torch.float32, torch.bfloat16, torch.uint8, torch.float8_e4m3fn
    i, e = d.expert_inter, d.experts
    specs = dict(wqkv=((d.qkv_rows, d.hidden), bf16), wo=((d.hidden, d.q_width), bf16),
                 wp=((d.pool_rows, d.hidden), bf16), wr=((e, d.hidden), f32), rbias=((e, ), f32),
                 wu=((d.unpool_rows, d.pooled), bf16), w13=((e, 2 * i, d.pooled // 2), u8),
                 s13=((e, 2 * i, d.pooled // 16), e4m3), w2=((e, d.pooled, i // 2), u8),
                 s2=((e, d.pooled, i // 16), e4m3), g1a=((e, ), f32), g1c=((e, ), f32), g2a=((e, ), f32))
    for k in ("a1", "b1", "a2", "b2"):
        specs[k] = ((d.hidden, ), f32)
    for k in ("pre1", "postw2", "nextw"):
        specs[k] = ((d.hidden, ), bf16)
    for k in ("pew", "postw"):
        specs[k] = ((d.pooled, ), bf16)
    return specs


CONSTS = ("qk_eps", "qk_scale", "post_eps", "pre_eps", "fin_eps", "router_mult", "route_eps")


class LayerWeights:
    """One layer's validated weights, their TMA descriptors and scalar constants (``prepare_weights``)."""

    def __init__(self, tensors, consts, full, device):
        self.tensors, self.consts, self.full, self.device = tensors, consts, full, device
        t = tensors

        def dense(w, cols):
            return TensorDescriptor.from_tensor(w, [128, cols])

        self.dense = (dense(t["wqkv"], 128), dense(t["wo"], 128), dense(t["wp"], 128), dense(t["wr"],
                                                                                             64), dense(t["wu"], 128))

        def scales(s):
            rows = s.shape[0] * s.shape[1]
            return TensorDescriptor.from_tensor(s.view(1, rows // 128, -1, 2, 256), [1, 1, KT.value, 2, 256])

        w13, w2 = t["w13"], t["w2"]
        self.experts = (TensorDescriptor.from_tensor(w13.view(-1, w13.shape[2]),
                                                     [128, BK.value // 2]), scales(t["s13"]),
                        TensorDescriptor.from_tensor(w2.view(-1, w2.shape[2]), [128, BK.value // 2]), scales(t["s2"]))


def _check_tensor(name, t, shape, dtype, device):
    if not isinstance(t, torch.Tensor) or tuple(t.shape) != tuple(shape) or t.dtype != dtype:
        got = (tuple(t.shape), t.dtype) if isinstance(t, torch.Tensor) else type(t).__name__
        raise InvalidInput(f"muse_decode_layer: {name} must be {dtype} of shape {tuple(shape)}; got {got}")
    if t.device != device or not t.is_contiguous() or t.data_ptr() % 16:
        raise InvalidInput(f"muse_decode_layer: {name} must be contiguous, 16-byte aligned and on {device}")
    if t.requires_grad and torch.is_grad_enabled():
        raise InvalidInput(f"muse_decode_layer: {name} requires grad; the op is forward only")


def prepare_weights(weights, consts, full, device):
    """Validate one layer's weights (``weights``: name -> tensor, see ``_weight_specs``; each contiguous, 16-byte
    aligned, on ``device``), its scalar constants (``consts``: the ``CONSTS`` names) and its kind (``full``: a
    whole-context NoPE layer, else a sliding-window RoPE layer), and build the TMA descriptors once."""
    device = torch.device(device)
    tensors = {}
    for name, (shape, dtype) in _weight_specs().items():
        if name not in weights:
            raise InvalidInput(f"muse_decode_layer: weight {name!r} is missing")
        _check_tensor(name, weights[name], shape, dtype, device)
        tensors[name] = weights[name]
    missing = [k for k in CONSTS if k not in consts]
    if missing:
        raise InvalidInput(f"muse_decode_layer: constants {missing} are missing")
    return LayerWeights(tensors, {k: float(consts[k]) for k in CONSTS}, bool(full), device)


def _check_meta(meta, T, device):
    """The attention metadata of a launch: positions (int64, RoPE row of each decode row), seq (int32 context length
    including the new token), loc (int64 cache slot of the new token), pt (int32 page table [rows, pages], unit
    stride), the FP8 K / V caches ([slots, kv_heads * head_dim], 16-byte aligned for TMA) and the RoPE table (fp32
    [positions, head_dim])."""
    for k in ("pos", "seq", "loc", "pt", "k_cache", "v_cache", "cos_sin"):
        if not isinstance(meta.get(k), torch.Tensor):
            raise InvalidInput(f"muse_decode_layer: meta[{k!r}] must be a tensor")
        if meta[k].device != device:
            raise InvalidInput(f"muse_decode_layer: meta[{k!r}] must be on {device}")
    for k, dt in (("pos", torch.int64), ("seq", torch.int32), ("loc", torch.int64)):
        v = meta[k]
        if v.dtype != dt or v.dim() != 1 or v.shape[0] < T or not v.is_contiguous():
            raise InvalidInput(f"muse_decode_layer: meta[{k!r}] must be a contiguous {dt} vector of >= {T} entries")
    pt = meta["pt"]
    if pt.dtype != torch.int32 or pt.dim() != 2 or pt.shape[0] < T or pt.stride(1) != 1:
        raise InvalidInput("muse_decode_layer: meta['pt'] must be an int32 [rows, pages] page table with unit stride")
    kvw = DIMS.kv_heads * DIMS.head_dim
    for k in ("k_cache", "v_cache"):
        c = meta[k]
        if (c.dtype != torch.float8_e4m3fn or c.dim() != 2 or c.shape[1] != kvw or not c.is_contiguous()
                or c.shape[0] < DIMS.page or c.data_ptr() % 16):
            raise InvalidInput(f"muse_decode_layer: meta[{k!r}] must be a contiguous, 16-byte aligned FP8 E4M3 "
                               f"[slots >= {DIMS.page}, {kvw}] cache")
    cs = meta["cos_sin"]
    if cs.dtype != torch.float32 or cs.dim() != 2 or cs.shape[1] != DIMS.head_dim or not cs.is_contiguous():
        raise InvalidInput(f"muse_decode_layer: meta['cos_sin'] must be a contiguous fp32 [positions, {DIMS.head_dim}]"
                           " table")


def _kv_descriptors(k_cache, v_cache):
    """TMA descriptors of the FP8 K / V caches as [pages, 64 tokens, 256 bytes], one KV head of one page per box (a
    trailing partial page of slots is never a valid page id)."""
    out = []
    for c in (k_cache, v_cache):
        n = c.shape[0] // PAGE.value
        v = c[:n * PAGE.value].view(n, PAGE.value, HK.value * D.value)
        out.append(TensorDescriptor(v, shape=list(v.shape), strides=list(v.stride()), block_shape=[1, 64, D.value]))
    return out


# The warp-specialize lowering emits the default warp group's CTA barriers (reductions, layout conversions,
# debug_barrier: `barrier.sync 0, 256`) without `.aligned`, because a partition barrier counts only that partition's
# threads. ptxas then treats the whole kernel as possibly warp-divergent: every shuffle and barrier gets a divergence
# check and an out-of-line copy (about twice the SASS instructions, and slower). This kernel's default group always runs
# whole, converged warps (block programming model), so its warp-specialized builds rewrite those barriers to the aligned
# `bar.sync 0, 256` (``_align_default_barriers``). A compile-stage hook does it; it is installed only around the one
# compile of each specialization of this kernel (``_compiled``, under a lock), and it touches only the PTX of this
# kernel's warp-specialized builds. Launches use the compiled kernel directly and never touch the global hook. While a
# compile of this kernel runs, kernels that other threads compile get the hook's key in their cache keys (a separate
# cache entry, same code) and other threads' launches take Triton's Python dispatch path. The rewrite is not needed
# once the lowering emits aligned barriers for warp-uniform partitions.
_HOOK_KEY = "muse_decode_layer.aligned_default_barriers.v2"
_ENTRY = re.compile(r"\.entry\s+_mono_layer_kernel\s*\(")
_WS_BUILD = re.compile(r"\bsetmaxnreg\.")
# The default partition's non-aligned CTA barrier (barrier 0, its NUM_WARPS warps), whatever the spacing.
_DEFAULT_BARRIER = re.compile(rf"(?<![\w.])barrier(?:\.cta)?\.sync\s+0\s*,\s*{NUM_WARPS * 32}\s*;")
_ALIGNED_DEFAULT_BARRIER = re.compile(rf"(?<![\w.])(?:bar(?:\.cta)?\.sync|barrier(?:\.cta)?\.sync\.aligned)\s+0\s*,"
                                      rf"\s*{NUM_WARPS * 32}\s*;")


def _align_default_barriers(ptx):
    """``ptx`` with the default partition's non-aligned CTA barriers of a warp-specialized build of this kernel
    rewritten to ``bar.sync 0, 256``; other PTX unchanged. Raises if a warp-specialized build has no default-partition
    barrier in either form (the lowering or the PTX printer changed: the rewrite would silently do nothing)."""
    if not (_ENTRY.search(ptx) and _WS_BUILD.search(ptx)):
        return ptx
    out, n = _DEFAULT_BARRIER.subn(f"bar.sync \t0, {NUM_WARPS * 32};", ptx)
    if n == 0 and not _ALIGNED_DEFAULT_BARRIER.search(ptx):
        raise RuntimeError("muse_decode_layer: the warp-specialized build has no default-partition CTA barrier "
                           f"(`barrier.sync 0, {NUM_WARPS * 32}`) to align; check the PTX rewrite")
    return out


def _stages_hook(prev):

    def hook(backend=None, stages=None, options=None, language=None, capability=None):
        if backend is None:
            key, digest = prev() if prev is not None else ("", "")
            return key + _HOOK_KEY, hashlib.sha256((digest + _HOOK_KEY).encode()).hexdigest()
        if prev is not None:
            prev(backend, stages, options, language, capability)
        make_ptx = stages["ptx"]
        stages["ptx"] = lambda src, metadata: _align_default_barriers(make_ptx(src, metadata))

    return hook


_COMPILE_LOCK = threading.Lock()
_COMPILED = {}
_PARAMS = list(inspect.signature(_mono_layer_kernel.fn).parameters.values())


def _compiled(args, kwargs, G, device, spec):
    """The compiled kernel of a launch and the values of its trailing (keyword) parameters, compiled on first use. The
    key holds everything Triton specializes the kernel on: the constexprs, and ``spec`` for the runtime arguments that
    can differ between launches (``launch``). The first compile of a key also checks that the persistent grid is
    co-resident: with one CTA per SM, the compiled kernel's registers and shared memory must fit an SM and G must not
    exceed the SM count (there is no cooperative launch)."""
    key = (device.index, G, tuple(sorted(kwargs.items())), spec)
    hit = _COMPILED.get(key)
    if hit is not None:
        return hit
    with _COMPILE_LOCK:
        hit = _COMPILED.get(key)
        if hit is not None:
            return hit
        prev = knobs.runtime.add_stages_inspection_hook
        knobs.runtime.add_stages_inspection_hook = _stages_hook(prev)
        try:
            k = _mono_layer_kernel.warmup(*args, grid=(G, ), **kwargs)
        finally:
            knobs.runtime.add_stages_inspection_hook = prev
        if hasattr(k, "result"):
            k = k.result()
        ptx = k.asm.get("ptx", "")
        if _WS_BUILD.search(ptx) and _DEFAULT_BARRIER.search(ptx):
            raise RuntimeError("muse_decode_layer: a warp-specialized build kept non-aligned default-partition "
                               "barriers")
        k._init_handles()
        props = torch.cuda.get_device_properties(device)
        threads = k.metadata.num_warps * 32
        regs_ok = k.n_regs * threads <= props.regs_per_multiprocessor
        smem_ok = k.metadata.shared <= props.shared_memory_per_block_optin
        if not (regs_ok and smem_ok and G <= props.multi_processor_count):
            raise InvalidInput(f"muse_decode_layer: grid {G} is not co-resident (regs {k.n_regs} x {threads} threads, "
                               f"shared {k.metadata.shared} B, {props.multi_processor_count} SMs)")
        tail = tuple(kwargs[p.name] if p.name in kwargs else p.default for p in _PARAMS[len(args):])
        _COMPILED[key] = (k, tail)
        return k, tail


def _launch_compiled(k, G, vals):
    """Launch compiled kernel ``k`` on G CTAs of the current stream with the values of all its parameters (Triton's
    launcher path)."""
    stream = driver.active.get_current_stream(torch.cuda.current_device())
    k.run(G, 1, 1, stream, k.function, k.packed_metadata, k.launch_metadata((G, 1, 1), stream, *vals),
          knobs.runtime.launch_enter_hook, knobs.runtime.launch_exit_hook, *vals)


def launch(x_in, stream_in, x_out, stream_out, meta, lw, ws, layer, *, grid=None, _test=None):
    """One decode layer of this rank: ``x_out`` (BF16 [T, H], the next layer's normalized attention input) and
    ``stream_out`` (fp32 [T, H], the new residual stream) from ``x_in`` (BF16 [T, H], this layer's normalized attention
    input) and ``stream_in`` (fp32 [T, H]); writes this step's K / V rows into the caches in ``meta``.

    ``lw``: ``prepare_weights`` of this layer; ``ws``: the rank's ``Workspace``; ``layer``: the layer index (it selects
    the push plane parity; consecutive launches may share a parity). ``meta``: see ``_check_meta``. T is 1, 2, 4 or 8;
    every tensor is contiguous, 16-byte aligned and on the workspace's device; outputs do not overlap inputs. The grid
    is the device's SM count (at least ``MIN_GRID``; ``grid`` overrides it for tests), one CTA per SM, all resident:
    nothing else may hold an SM for the whole launch. Every rank makes the same sequence of launches. Raises after
    ``ws.error()`` returned non-zero, until ``ws.reset()``. ``_test``: test hooks (``dict(dly_gate=us, dly_h1=us,
    fault=1..5)``: delay the gate tiles or the H1 reset; plant one of the faults listed in the kernel)."""
    dev = ws.device
    if ws._needs_reset:
        raise InvalidInput("muse_decode_layer: the workspace reported an error; call reset() (collective) first")
    if not isinstance(lw, LayerWeights) or lw.device != dev:
        raise InvalidInput(f"muse_decode_layer: weights must come from prepare_weights on {dev}")
    if not isinstance(x_in, torch.Tensor) or x_in.dim() != 2:
        raise InvalidInput("muse_decode_layer: x_in must be a BF16 [T, H] tensor")
    T = x_in.shape[0]
    if T not in _plan.WIDTHS:
        raise InvalidInput(f"muse_decode_layer: T = {T} decode rows; supported: {_plan.WIDTHS}")
    for name, t, dt in (("x_in", x_in, torch.bfloat16), ("stream_in", stream_in, torch.float32),
                        ("x_out", x_out, torch.bfloat16), ("stream_out", stream_out, torch.float32)):
        _check_tensor(name, t, (T, DIMS.hidden), dt, dev)
    for o in (x_out, stream_out):
        for i in (x_in, stream_in):
            if torch._C._overlaps(o, i):
                raise InvalidInput("muse_decode_layer: outputs must not overlap the inputs")
    if not (isinstance(layer, int) and 0 <= layer < 2**31):
        raise InvalidInput(f"muse_decode_layer: layer {layer!r} must be a non-negative int")
    _check_meta(meta, T, dev)
    sms = num_sms(dev.index)
    G = sms if grid is None else grid
    if not MIN_GRID.value <= G <= sms:
        raise InvalidInput(f"muse_decode_layer: grid {G} must be in [{MIN_GRID.value}, {sms}] (the stage plan needs "
                           f"{MIN_GRID.value} CTAs, one per SM)")
    test = dict(_test or {})
    hooks = dict(DLY_GATE=int(test.pop("dly_gate", 0)), DLY_H1=int(test.pop("dly_h1", 0)),
                 FAULT=int(test.pop("fault", 0)))
    if test:
        raise InvalidInput(f"muse_decode_layer: unknown test hooks {sorted(test)}")
    plan = _plan.plan_for("sm100", ws.world, T)
    w, c = lw.tensors, lw.consts
    args = (x_in, stream_in, x_out, stream_out, meta["pos"], meta["seq"], meta["loc"], meta["pt"], meta["pt"].stride(0),
            meta["k_cache"], meta["v_cache"], meta["cos_sin"], *_kv_descriptors(meta["k_cache"], meta["v_cache"]),
            *lw.dense[:4], w["rbias"], lw.dense[4], w["a1"], w["b1"], w["pre1"], w["pew"], w["postw"], w["postw2"],
            w["a2"], w["b2"], w["nextw"], *lw.experts, w["g1a"], w["g1c"], w["g2a"], *ws.scratch_args(), ws.rank, layer,
            *(c[k] for k in CONSTS))
    kwargs = dict(T=T, W=ws.world, G=G, ROPE=not lw.full, WIN=0 if lw.full else WINDOW, LOOP=ws.single_gpu,
                  **plan.constexprs(), TMO=ws.timeout_ns, **hooks, num_warps=NUM_WARPS, num_stages=1,
                  enable_fp_fusion=False)
    # Triton specializes on pointer alignment and on integer divisibility: every other tensor is checked to be 16-byte
    # aligned and the descriptors' block shapes and dtypes are fixed, so only these vary between launches.
    spec = (tuple(meta[k].data_ptr() % 16 == 0 for k in ("pos", "seq", "loc", "pt", "cos_sin")),
            meta["pt"].stride(0) == 1, meta["pt"].stride(0) % 16 == 0)
    with torch.cuda.device(dev):
        k, tail = _compiled(args, kwargs, G, dev, spec)
        _launch_compiled(k, G, args + tail)
        return k
