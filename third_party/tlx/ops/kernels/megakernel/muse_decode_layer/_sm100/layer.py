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
phase) come from ``plan.plan_for``; the host side (``_runner``, and ``Workspace``, ``prepare_weights`` and ``launch``
in the backend entry ``sm100.py``) validates every input and the launch geometry before a launch.
"""

from __future__ import annotations

import triton
import triton.language as tl
import triton.language.extra.tlx as tlx

from . import experts as _XT
from . import sync as _S
from .exchange import _bf16_words, _gather_rows, _norm2_one_exchange, _push, _recv, _sum_parts, _unp_push
from .attention import _attn_pre, _attn_run, _attn_task_tc, _head_fused, _head_inputs, _merge_task
from .rows import _quant_row_fast, _quant_w_cols, _topk_row
from .dense import _dense_pre, _dense_pre_part, _dense_run, _router_pre, _router_run
from .layout import (
    H,
    HK,
    D,
    NQKV,
    QD,
    GATE_OFF,
    HP,
    PSL,
    USL,
    PAGE,
    TMAX,
    X1W,
    X2W,
    X3W,
    X4W,
    BK,
    KT,
    NBN,
    ATT_SPLITS,
    X3T_OFF,
    X4S_OFF,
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
    B_BND,
    B_ROW,
    B_POOL,
    B_RTR,
    B_QNT,
    B_UNP,
    MIN_GRID,
    TREE,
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
        # shape, plan (plan.LayerPlan.constexprs) and test hooks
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

    # Experts (experts.py): every rank computes all T * 8 slots over its 1024-value intermediate slice; the down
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
