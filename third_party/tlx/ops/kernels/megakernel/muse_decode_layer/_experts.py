"""Expert phase and finalize of the ``muse_decode_layer`` kernel (sm100): NVFP4 experts with expert tensor
parallelism.

Every rank holds the I/W = 1024 intermediate slice of all 256 experts (the TensorRT-LLM weight layout for
intermediate size 1024, i.e. the TP4 slices of the checkpoint prepared as for a TP-sharded MoE):
``w13`` [256, 2048, 2048] u8, ``s13`` [256, 2048, 256] E4M3, ``w2`` [256, 4096, 512] u8, ``s2`` [256, 4096, 64] E4M3.
Each rank computes every routed slot (all T * 8 are local) over its slice, so the expert work does not depend on how
many of a token's experts a rank would own under expert parallelism:
  * gate/up: per distinct expert (group of slots = the block-scaled MMA's N columns) 16 tiles of 128 rows, K = 4096;
    SiLU(gate) * up -> 1024 values per slot (the moe_nvfp4 epilogue, same instructions);
  * down: per group 32 tiles of 128 output rows, K = 1024 (2 k-steps); the slot's 1024-value slice is requantized
    per row (the moe_nvfp4 rule, applied to the slice as moe_nvfp4 does on the TP layout); the gate/up -> down
    handoff is fence-free: the gate/up epilogue stores each value as a marked word (0x10000 | BF16 bits) into H1 and
    the down tasks poll the words of their group's slots (H1 is zeroed by the slots' quant row before its F_QUANT
    release, and every consumer acquires F_QUANT before it polls);
  * one weight stream per CTA: gate/up tasks then down tasks as one flat sequence of ring steps, so the down weights
    are issued while the gate/up epilogues and the group waits run;
  * the down epilogue pushes each tile's BF16 partial rows to every rank (X3T plane, Lamport -0 marker);
  * finalize (CB chunks per row): rank-order FP32 sum of the 4 partials of each slot, one BF16 rounding (one-shot
    all-reduce rule), post-expert RMS norm per slot (one sum-of-squares exchange between the row's chunks), routing
    weight, slot-order sum -> COMB, identical on every rank.
T = 1 runs ``experts_tp`` on the kernel's 8 warps; T >= 2 runs ``experts_tp_ws``, the same tiles warp-specialized.
Numerics: per-rank partial rows bitwise to moe_nvfp4 on the same TP weights; against EP-sharded experts the result is
within tolerance, not bitwise (each rank requantizes its own 1024-value slice).
"""

import triton
import triton.language as tl
import triton.language.extra.tlx as tlx

from . import _sync as _S
from ._exchange import _bf16_words
from ._layout import BK, HP, NBN, NUM_STAGES, TMAX, TOPK, TREE, WEIGHT_EVICT
from ._rows import _rcp
from ._plan import DIMS

IS = tl.constexpr(DIMS.expert_inter)
KT1 = tl.constexpr(8)
KT2 = tl.constexpr(2)
M1T = tl.constexpr(16)
M2T = tl.constexpr(32)
SLOTS = tl.constexpr(64)
X3TW = tl.constexpr(DIMS.pooled // 2)
# Registers of the producer / MMA warp of the warp-specialized phase (setmaxnreg).
XWS_REGS = tl.constexpr(64)


@triton.jit
def _pack_e2m1(lo, hi):
    return tl.inline_asm_elementwise("{ .reg .b8 p; cvt.rn.satfinite.e2m1x2.f32 p, $2, $1; cvt.u32.u8 $0, p; }",
                                     constraints="=r,f,f", args=[lo, hi], dtype=tl.uint32, is_pure=True, pack=1)


@triton.jit
def _finish(acc, acc_bar, ac):
    tlx.tcgen05_commit(acc_bar[0])
    tlx.barrier_wait(acc_bar[0], ac & 1)
    return tlx.local_load(acc[0])


@triton.jit
def _swiglu(v, ts, gate_alpha, up_alpha):
    """SiLU(gate) * up of a gate/up tile's accumulator [128, N] (interleaved gate / up rows of the TensorRT-LLM
    layout), scaled by the token scales ``ts`` [N] and the expert's alphas -> [64, N] BF16."""
    v = v * ts[None, :]
    x = tl.reshape(tl.permute(tl.reshape(v, (4, 2, 2, 8, NBN)), (0, 3, 1, 4, 2)), (64, NBN, 2))
    up, gate = tl.split(x)
    g = gate * gate_alpha
    return (g * tl.sigmoid(g) * (up * up_alpha)).to(tl.bfloat16)


@triton.jit
def _groups_tp(RID, T: tl.constexpr, NS: tl.constexpr):
    """All T * 8 slots grouped by expert (groups numbered by their first slot): per slot i the expert e, the group id
    and the column (position among the group's slots); and the number of groups."""
    i = tl.arange(0, NS)
    valid = i < T * TOPK
    e = tl.load(RID + i, mask=valid, other=-1)
    same = (e[:, None] == e[None, :]) & valid[:, None] & valid[None, :]
    col = tl.sum((same & (i[None, :] < i[:, None])).to(tl.int32), 1)
    leader = valid & (col == 0)
    glead = tl.cumsum(leader.to(tl.int32), 0) - 1
    lead_idx = tl.min(tl.where(same, i[None, :], NS), 1)
    gid = tl.sum(tl.where(i[None, :] == lead_idx[:, None], glead[None, :], 0), 1)
    return valid, e, gid, col, tl.sum(leader.to(tl.int32), 0)


@triton.jit
def _groups_tp2(RID, T: tl.constexpr, NS: tl.constexpr):
    """_groups_tp with the groups numbered in expert-id order: group of slot i = number of distinct experts below
    e[i]; column = number of earlier slots with the same expert."""
    i = tl.arange(0, NS)
    valid = i < T * TOPK
    e = tl.load(RID + i, mask=valid, other=-1)
    same = (e[:, None] == e[None, :]) & valid[:, None] & valid[None, :]
    col = tl.sum((same & (i[None, :] < i[:, None])).to(tl.int32), 1)
    leader = valid & (col == 0)
    gid = tl.sum((leader[None, :] & (e[None, :] < e[:, None])).to(tl.int32), 1)
    return valid, e, gid, col, tl.sum(leader.to(tl.int32), 0)


@triton.jit
def _gtab_build(TAB, valid, e, gid, col, NS: tl.constexpr):
    """This CTA's group table (no reductions when read): TAB[g * 8 + c] = slot of column c of group g (-1 if none),
    TAB[512 + g] = the group's expert."""
    tl.store(TAB + tl.arange(0, 64 * NBN), tl.full([64 * NBN], -1, tl.int32))
    tl.debug_barrier()
    i = tl.arange(0, NS)
    tl.store(TAB + gid * NBN + col, i, mask=valid)
    tl.store(TAB + 64 * NBN + gid, e, mask=valid)
    tl.debug_barrier()


@triton.jit
def _gcols_t(TAB, g):
    """Columns 0..7 of group g from the table: (token row, slot, valid) per column and the group's expert."""
    slot = tl.load(TAB + g * NBN + tl.arange(0, NBN))
    v = slot >= 0
    slot = tl.where(v, slot, 0)
    return slot // TOPK, slot, v, tl.load(TAB + 64 * NBN + g)


@triton.jit
def _stage_b(b_tiles, b_scales, Q, S, rows, valid, rowlen: tl.constexpr, KTS: tl.constexpr):
    """B operand of an N tile (KTS k-steps): column c = row ``rows[c]`` of Q (E2M1 bytes, ``rowlen`` per row) with its
    linear E4M3 scales S in the swizzled 128x4 block layout; invalid columns zero (experts_sm100._stage_b,
    K-generic)."""
    cc = tl.arange(0, BK // 2)
    blk = tl.arange(0, 8)[:, None, None]
    c4 = tl.arange(0, 16)[None, None, :]
    rsel = tl.arange(0, NBN)
    r32 = tl.arange(0, 32)
    rows32 = tl.sum(tl.where(r32[:, None] == rsel[None, :], rows[None, :], 0), 1)
    val32 = tl.sum(tl.where((r32[:, None] == rsel[None, :]) & valid[None, :], 1, 0), 1) > 0
    rr = tl.reshape(rows32, (1, 32, 1))
    vv = tl.reshape(val32, (1, 32, 1))
    for kk in tl.static_range(KTS):
        q = tl.load(Q + rows[:, None] * rowlen + kk * (BK // 2) + cc[None, :], mask=valid[:, None], other=0)
        tlx.local_store(b_tiles[kk], q.to(tl.uint8))
        sv = tl.load(S + rr * (rowlen // 8) + kk * 32 + blk * 4 + c4, mask=vv & (c4 < 4), other=0)
        tlx.local_store(b_scales[kk], tl.reshape(sv.to(tl.uint8), [1, 1, 8, 2, 256]).to(tl.float8e4nv, bitcast=True))
    tlx.fence_async_shared()


@triton.jit
def _requant_words(H1W, HQ, HS, TS2, j, ERR, TMO: tl.constexpr):
    """moe_nvfp4's per-row NVFP4 requantization (linear scales) of slot j's 1024-value SiLU(gate) * up slice, read from
    its marked H1 words (polled until all 1024 are written; block-uniform wait with a deadline, ``_sync``)."""
    blk = tl.arange(0, IS // 16)
    e = tl.arange(0, 16)
    o = j * IS + blk[:, None] * 16 + e[None, :]
    w = tl.load(H1W + o, volatile=True)
    miss = tl.sum(tl.sum((w == 0).to(tl.int32), 1), 0)
    polls = 0
    stop = 0
    t0 = _S.start()
    while (miss > 0) & (stop == 0):
        w = tl.load(H1W + o, volatile=True)
        miss = tl.sum(tl.sum((w == 0).to(tl.int32), 1), 0)
        polls += 1
        if (polls % _S.CHECK_POLLS) == 0:
            stop = _S.check(ERR, t0, TMO)
    if miss > 0:
        tl.atomic_or(ERR, _S.ERR_H1, sem="relaxed", scope="sys")
    x = (w & 0xFFFF).to(tl.int16).to(tl.bfloat16, bitcast=True).to(tl.float32)
    amax = tl.max(tl.max(tl.abs(x), 1), 0)
    ts = amax * (1.0 / 2688.0)
    tl.store(TS2 + j, ts)
    ges = tl.where(ts != 0.0, _rcp(ts), 0.0)
    inv_ges = _rcp(ges)
    vmax = tl.max(tl.abs(x), 1)
    sf = (ges * (vmax * _rcp(6.0))).to(tl.float8e4nv)
    sf32 = sf.to(tl.float32)
    osc = tl.where(sf32 != 0.0, _rcp(sf32 * inv_ges), 0.0)
    x0, x1 = tl.split(tl.reshape(x * osc[:, None], [IS // 16, 8, 2]))
    tl.store(HQ + j * (IS // 2) + blk[:, None] * 8 + tl.arange(0, 8)[None, :], _pack_e2m1(x0, x1).to(tl.uint8))
    tl.store(HS + j * (IS // 16) + blk, sf.to(tl.uint8, bitcast=True))


@triton.jit
def h1_reset_row(H1, t):
    """Zero the marked H1 words of row t's 8 slots (before the row's F_QUANT publish)."""
    tl.store(
        H1.to(tl.pointer_type(tl.int32), bitcast=True) + t * TOPK * IS + tl.arange(0, TOPK * IS),
        tl.zeros([TOPK * IS], tl.int32))


@triton.jit
def _step_row(s, n1s, lo, lo2, TAB, xb, xt):
    """(gate/up?, weight row, k-step) of flat step s of this CTA (gate/up tasks [lo, ...) first, then down tasks
    [lo2, ...))."""
    is1 = s < n1s
    u1 = tl.where(s // KT1 < xb, lo + s // KT1, xt)
    u2 = lo2 + (s - n1s) // KT2
    g = tl.where(is1, u1 // M1T, u2 // M2T)
    eg = tl.load(TAB + 64 * NBN + g)
    row = tl.where(is1, eg * (2 * IS) + (u1 % M1T) * 128, eg * HP + (u2 % M2T) * 128)
    kk = tl.where(is1, s % KT1, (s - n1s) % KT2)
    return is1, row, kk


@triton.jit
def _issue_step(a1_desc, a1s_desc, a2_desc, a2s_desc, a_tiles, a_scales, full, mma_bar, gg, s, n1s, lo, lo2, TAB, xb,
                xt):
    """TMA loads of flat step s into ring position ``gg`` (running counter over the launch)."""
    is1, row, kk = _step_row(s, n1s, lo, lo2, TAB, xb, xt)
    buf = gg % NUM_STAGES
    if gg >= NUM_STAGES:
        tlx.barrier_wait(mma_bar[buf], ((gg // NUM_STAGES) - 1) & 1)
    tlx.barrier_expect_bytes(full[buf], 128 * (BK // 2) + 8 * 512)
    if is1:
        tlx.async_descriptor_load(a1_desc, a_tiles[buf], [row, kk * (BK // 2)], full[buf], eviction_policy=WEIGHT_EVICT)
        tlx.async_descriptor_load(a1s_desc, a_scales[buf], [0, row // 128, kk * 8, 0, 0], full[buf],
                                  eviction_policy=WEIGHT_EVICT)
    else:
        tlx.async_descriptor_load(a2_desc, a_tiles[buf], [row, kk * (BK // 2)], full[buf], eviction_policy=WEIGHT_EVICT)
        tlx.async_descriptor_load(a2s_desc, a_scales[buf], [0, row // 128, kk * 8, 0, 0], full[buf],
                                  eviction_policy=WEIGHT_EVICT)


@triton.jit
def _issue_rk(a1_desc, a1s_desc, a2_desc, a2s_desc, a_tiles, a_scales, full, mma_bar, gg, row, kk, is1):
    """TMA loads of one ring step (weight row, k-step, gate/up?) into ring position gg."""
    buf = gg % NUM_STAGES
    if gg >= NUM_STAGES:
        tlx.barrier_wait(mma_bar[buf], ((gg // NUM_STAGES) - 1) & 1)
    tlx.barrier_expect_bytes(full[buf], 128 * (BK // 2) + 8 * 512)
    if is1:
        tlx.async_descriptor_load(a1_desc, a_tiles[buf], [row, kk * (BK // 2)], full[buf], eviction_policy=WEIGHT_EVICT)
        tlx.async_descriptor_load(a1s_desc, a_scales[buf], [0, row // 128, kk * 8, 0, 0], full[buf],
                                  eviction_policy=WEIGHT_EVICT)
    else:
        tlx.async_descriptor_load(a2_desc, a_tiles[buf], [row, kk * (BK // 2)], full[buf], eviction_policy=WEIGHT_EVICT)
        tlx.async_descriptor_load(a2s_desc, a_scales[buf], [0, row // 128, kk * 8, 0, 0], full[buf],
                                  eviction_policy=WEIGHT_EVICT)


@triton.jit
def _peer(PEERS, p):
    # Plane bases are symmetric-memory allocations (>= 16-byte aligned): lets the plane loads / stores vectorize.
    return tl.multiple_of(tl.load(PEERS + p).to(tl.pointer_type(tl.int32)), 16)


@triton.jit
def experts_tp(a1_desc, a1s_desc, a2_desc, a2s_desc, a_tiles, a_scales, b_tiles, b_scales, acc, full, mma_bar, acc_bar,
               kc, ac, RID, XQ, XS, PTS, G1A, G1C, G2A, H1, HQ, HS, TS2, EO, PEERS, X3TOFF, phase, FLAGS, F_QUANT, tag,
               ERR, rank, pid, G, GTAB, T: tl.constexpr, NS: tl.constexpr, W: tl.constexpr, LOOP: tl.constexpr,
               TMO: tl.constexpr, DROP_H1: tl.constexpr = False):
    """This CTA's share of the expert phase at T = 1 (all warps run every step); pushes the down partial rows (X3T).
    Returns (kc, ac). GTAB: int32 scratch with 576 words per CTA for its group table. ``DROP_H1`` (test hook): rank 0
    does not write the gate/up words of the first 64 intermediate columns."""
    tl.static_assert(T == 1)
    kc = pid * 0 + kc
    ac = pid * 0 + ac
    valid, e, gid, col, ng = _groups_tp(RID, T, NS)
    TAB = GTAB + pid * 576
    _gtab_build(TAB, valid, e, gid, col, NS)
    n1 = ng * M1T
    n2 = ng * M2T
    # gate/up: contiguous runs (one task on each of the first n1 CTAs when they fit the grid); down: contiguous runs
    # over the CTAs rotated so the CTAs without a gate/up task come first.
    lo = pid * n1 // G
    n1t = (pid + 1) * n1 // G - lo
    if n1 <= G:
        lo = tl.minimum(pid, n1)
        n1t = tl.minimum(pid + 1, n1) - lo
    xb = n1t
    xt = 0
    n1c = tl.minimum(n1, G)
    q = (pid + G - n1c) % G
    lo2 = q * n2 // G
    hi2 = (q + 1) * n2 // G
    n1s = n1t * KT1
    nst = n1s + (hi2 - lo2) * KT2
    # One async-proxy fence at the phase entry: the proxy-fence pass otherwise keeps a fence in front of every ring TMA
    # of the loops below (the attention's generic reads of the aliased ring region reach the loop header unfenced).
    tlx.fence_async_shared()
    for i in tl.static_range(NUM_STAGES):
        if i < nst:
            _issue_step(a1_desc, a1s_desc, a2_desc, a2s_desc, a_tiles, a_scales, full, mma_bar, kc + i, i, n1s, lo, lo2,
                        TAB, xb, xt)
    m64 = tl.arange(0, 64)
    p = tl.arange(0, 128)
    cN = tl.arange(0, NBN)
    s = 0
    cur = -1
    # ---- gate/up tasks
    for a in range(n1t):
        u = tl.where(a < xb, lo + a, xt)
        g = u // M1T
        m = u % M1T
        trow, slot, v, eg = _gcols_t(TAB, g)
        if g != cur:
            fi = tl.where(v, trow, tl.max(tl.where(v, trow, 0), 0))
            _S.wait(FLAGS, F_QUANT + fi, tag, ERR, TMO)
            _stage_b(b_tiles, b_scales, XQ, XS, trow, v, HP // 2, KT1)
            cur = g
        # The epilogue's global loads (token scales, alphas) are issued before the tile's k-steps.
        ts = tl.where(v, tl.load(PTS + trow, mask=v, other=0.0), 0.0)
        ga = tl.load(G1A + eg)
        gc = tl.load(G1C + eg)
        for kk in range(KT1):
            gg = kc + s
            tlx.barrier_wait(full[gg % NUM_STAGES], (gg // NUM_STAGES) & 1)
            tlx.async_dot_scaled(a_tiles[gg % NUM_STAGES], tlx.local_trans(b_tiles[kk]), acc[0],
                                 a_scales[gg % NUM_STAGES], "e2m1", b_scales[kk], "e2m1", use_acc=kk > 0,
                                 out_dtype=tl.float32, mBarriers=[mma_bar[gg % NUM_STAGES]])
            if (s >= 1) & (s - 1 + NUM_STAGES < nst):
                _issue_step(a1_desc, a1s_desc, a2_desc, a2s_desc, a_tiles, a_scales, full, mma_bar, gg - 1 + NUM_STAGES,
                            s - 1 + NUM_STAGES, n1s, lo, lo2, TAB, xb, xt)
            s += 1
        vacc = _finish(acc, acc_bar, ac)
        ac = ac + 1
        hb = _swiglu(vacc, ts, ga, gc)  # [64, 8]
        hw = (hb.to(tl.int16, bitcast=True).to(tl.int32) & 0xFFFF) | 0x10000
        hmask = v[None, :]
        if DROP_H1:
            hmask = hmask & ((m + rank) > 0)
        tl.store(
            H1.to(tl.pointer_type(tl.int32), bitcast=True) + slot[None, :] * IS + m * 64 + m64[:, None], hw, mask=hmask)
    # ---- down tasks
    cur = -1
    for u in range(lo2, hi2):
        g = u // M2T
        m2 = u % M2T
        trow, slot, v, eg = _gcols_t(TAB, g)
        if g != cur:
            fi = tl.where(v, trow, tl.max(tl.where(v, trow, 0), 0))
            _S.wait(FLAGS, F_QUANT + fi, tag, ERR, TMO)
            for c in range(NBN):
                vc = tl.sum(tl.where((cN == c) & v, 1, 0), 0) > 0
                if vc:
                    _requant_words(H1.to(tl.pointer_type(tl.int32), bitcast=True), HQ, HS, TS2,
                                   tl.sum(tl.where(cN == c, slot, 0), 0), ERR, TMO)
            tl.debug_barrier()
            _stage_b(b_tiles, b_scales, HQ, HS, slot, v, IS // 2, KT2)
            cur = g
        ts2 = tl.where(v, tl.load(TS2 + slot, mask=v, other=0.0), 0.0)
        da = tl.load(G2A + eg)
        for kk in range(KT2):
            gg = kc + s
            tlx.barrier_wait(full[gg % NUM_STAGES], (gg // NUM_STAGES) & 1)
            tlx.async_dot_scaled(a_tiles[gg % NUM_STAGES], tlx.local_trans(b_tiles[kk]), acc[0],
                                 a_scales[gg % NUM_STAGES], "e2m1", b_scales[kk], "e2m1", use_acc=kk > 0,
                                 out_dtype=tl.float32, mBarriers=[mma_bar[gg % NUM_STAGES]])
            if (s >= 1) & (s - 1 + NUM_STAGES < nst):
                _issue_step(a1_desc, a1s_desc, a2_desc, a2s_desc, a_tiles, a_scales, full, mma_bar, gg - 1 + NUM_STAGES,
                            s - 1 + NUM_STAGES, n1s, lo, lo2, TAB, xb, xt)
            s += 1
        vacc = _finish(acc, acc_bar, ac)
        ac = ac + 1
        o = ((vacc * ts2[None, :]) * da).to(tl.bfloat16)
        # TensorRT-LLM's 32-row shuffle of down_proj: tile row p is hidden row (p // 32) * 32 + (p % 8) * 4 +
        # (p % 32) // 8; [128, 8] -> hidden order.
        oh = tl.reshape(tl.permute(tl.reshape(o, (4, 4, 8, NBN)), (0, 2, 1, 3)), (128, NBN))
        tl.store(EO + slot[None, :] * HP + m2 * 128 + p[:, None], oh, mask=v[None, :])
        words = _bf16_words(tl.trans(oh))  # [8, 64]
        off = X3TOFF + ((phase * W + rank) * SLOTS + slot[:, None]) * X3TW + m2 * 64 + m64[None, :]
        if LOOP:
            own = _peer(PEERS, 0)
            for pp in tl.static_range(W):
                tl.store(own + off + (pp - rank) * (SLOTS * X3TW), words, mask=v[:, None])
        else:
            for pp in tl.static_range(W):
                tl.store(_peer(PEERS, pp) + off, words, mask=v[:, None])
    return kc + nst, ac


@triton.jit
def _ld4(OWN, o, STRIDE: tl.constexpr):
    return (tl.load(OWN + o, volatile=True), tl.load(OWN + o + STRIDE, volatile=True),
            tl.load(OWN + o + 2 * STRIDE, volatile=True), tl.load(OWN + o + 3 * STRIDE, volatile=True))


@triton.jit
def _nmiss(v0, v1, v2, v3):
    z = ((v0 == 0) | (v1 == 0) | (v2 == 0) | (v3 == 0)).to(tl.int32)
    return tl.sum(tl.sum(z, 1), 0)


@triton.jit
def _recv4(PEERS, ERR, rank, o, STRIDE: tl.constexpr, LOOP: tl.constexpr, TMO: tl.constexpr):
    """The 4 sources' words at offsets ``o + p * STRIDE`` (p = 0..3; ``o`` any [R, C] offsets) of this rank's plane as
    four tensors of o's shape (the same elements of every source sit in the same thread, so the rank-order sum is
    elementwise); waits until no word is 0, then writes 0 back. Block-uniform wait (one reduction per poll) with a
    deadline (``_sync``): giving up sets ERR_RECV here and ERR_PEER on every rank."""
    OWN = _peer(PEERS, rank * (1 - LOOP))
    v0, v1, v2, v3 = _ld4(OWN, o, STRIDE)
    miss = _nmiss(v0, v1, v2, v3)
    polls = 0
    stop = 0
    t0 = _S.start()
    while (miss > 0) & (stop == 0):
        v0, v1, v2, v3 = _ld4(OWN, o, STRIDE)
        miss = _nmiss(v0, v1, v2, v3)
        polls += 1
        if (polls % _S.CHECK_POLLS) == 0:
            stop = _S.check(ERR, t0, TMO)
    if miss > 0:
        _S.fail_all(PEERS, ERR, _S.ERR_RECV)
    z = tl.zeros(o.shape, tl.int32)
    tl.store(OWN + o, z)
    tl.store(OWN + o + STRIDE, z)
    tl.store(OWN + o + 2 * STRIDE, z)
    tl.store(OWN + o + 3 * STRIDE, z)
    return v0, v1, v2, v3


@triton.jit
def _rank_sum4(v0, v1, v2, v3):
    """Rank-order FP32 sum of 4 sources' BF16 word pairs ([R, C] words), rounded once to BF16 (one-shot push
    all-reduce rule) -> [R, 2 C] BF16."""
    lo = (v0 << 16).to(tl.float32, bitcast=True)
    hi = (v0 & -65536).to(tl.float32, bitcast=True)
    lo = lo + (v1 << 16).to(tl.float32, bitcast=True)
    hi = hi + (v1 & -65536).to(tl.float32, bitcast=True)
    lo = lo + (v2 << 16).to(tl.float32, bitcast=True)
    hi = hi + (v2 & -65536).to(tl.float32, bitcast=True)
    lo = lo + (v3 << 16).to(tl.float32, bitcast=True)
    hi = hi + (v3 & -65536).to(tl.float32, bitcast=True)
    return tl.reshape(tl.join(lo.to(tl.bfloat16), hi.to(tl.bfloat16)), [v0.shape[0], 2 * v0.shape[1]])


@triton.jit
def finalize_tp_chunk(RWT, POSTW, COMB, RED, PEERS, FLAGS, F_COMBC, SSX, ERR, X3TOFF, phase, t, c, rank, eps, tag, ptag,
                      W: tl.constexpr, CB: tl.constexpr, LOOP: tl.constexpr, TMO: tl.constexpr):
    """Chunk c (HP / CB columns) of row t: the rank-order FP32 sum of the 4 partial rows (X3T) of each of the row's 8
    slots, rounded to BF16 (kept in RED for the second pass), post-expert RMS norm per slot (one sum-of-squares exchange
    between the row's CB chunks through value + tag words), routing weights, slot-order FMA sum -> COMB[t, chunk];
    publishes F_COMBC + t * CB + c with ``ptag`` (the launch tag; something else in a test hook). SSX (fp32 words):
    [TMAX, CB, 8] unused | [TMAX, CB, 8] int64 value+tag words | [TMAX, CB, 8] rstd (this chunk's copy)."""
    tl.static_assert(W == 4)
    CWF: tl.constexpr = HP // CB
    RW: tl.constexpr = CWF // 2
    cols = c * CWF + tl.arange(0, CWF)
    w = tl.load(POSTW + cols).to(tl.float32)
    kv = tl.arange(0, TOPK)
    o = X3TOFF + (phase * W * SLOTS + t * TOPK + kv[:, None]) * X3TW + c * RW + tl.arange(0, RW)[None, :]  # [8, RW]
    v0, v1, v2, v3 = _recv4(PEERS, ERR, rank, o, SLOTS * X3TW, LOOP, TMO)
    rows = _rank_sum4(v0, v1, v2, v3)  # [8, CWF] BF16
    tl.store(RED + (t * TOPK + kv[:, None]) * HP + cols[None, :], rows)
    x = rows.to(tl.float32) * w[None, :]
    ss = tl.sum(x * x, 1, reduction_ordering=TREE)  # [8]
    # Value + tag words (one 64-bit store per slot, no flag / fence): the row's CB x 8 words are polled directly.
    SW = SSX.to(tl.pointer_type(tl.int64), bitcast=True) + TMAX * CB * TOPK
    # 64-bit atomics: a plain int64 tensor load / store may be vectorized into 32-bit lanes (v4.b32), so a reader could
    # see this launch's tag with a stale value.
    word = (tag.to(tl.int64) << 32) | (ss.to(tl.int32, bitcast=True).to(tl.int64) & 0xFFFFFFFF)
    tl.atomic_xchg(SW + (t * CB + c) * TOPK + kv, word, sem="relaxed", scope="gpu")
    offs = (t * CB + tl.arange(0, CB))[:, None] * TOPK + kv[None, :]
    wv = tl.atomic_add(SW + offs, 0, sem="relaxed", scope="gpu")
    miss = tl.sum(tl.sum(((wv >> 32).to(tl.int32) != tag).to(tl.int32), 1), 0)
    n = 0
    stop = 0
    t0 = _S.start()
    while (miss > 0) & (stop == 0):
        wv = tl.atomic_add(SW + offs, 0, sem="relaxed", scope="gpu")
        miss = tl.sum(tl.sum(((wv >> 32).to(tl.int32) != tag).to(tl.int32), 1), 0)
        n += 1
        if (n % _S.CHECK_POLLS) == 0:
            stop = _S.check(ERR, t0, TMO)
    if miss > 0:
        tl.atomic_or(ERR, _S.ERR_SS, sem="relaxed", scope="sys")
    parts = (wv & 0xFFFFFFFF).to(tl.int32).to(tl.float32, bitcast=True)
    RS = SSX + 5 * TMAX * CB * TOPK + (t * CB + c) * TOPK
    tl.store(RS + kv, tl.rsqrt(tl.sum(parts, 0, reduction_ordering=TREE) / HP + eps))
    tl.debug_barrier()
    accv = tl.zeros([CWF], tl.float32)
    for k in tl.static_range(TOPK):
        # Unrolled: the 8 slot reloads are issued together (same slot-order FMA chain).
        xk = tl.load(RED + (t * TOPK + k) * HP + cols).to(tl.float32) * w
        accv = tl.fma(tl.load(RWT + t * TOPK + k), xk * tl.load(RS + k), accv)
    tl.store(COMB + t * HP + cols, accv.to(tl.bfloat16))
    _S.publish(FLAGS, F_COMBC + t * CB + c, ptag)


@triton.jit
def _gtab_tok(TAB, valid, e, gid, NS: tl.constexpr):
    """Token-column group table: TAB[g * 8 + t] = slot of token t in group g (-1 if token t is not routed to the
    group's expert; a token has at most one slot per expert), TAB[512 + g] = the group's expert."""
    tl.store(TAB + tl.arange(0, 64 * NBN), tl.full([64 * NBN], -1, tl.int32))
    tl.debug_barrier()
    i = tl.arange(0, NS)
    tl.store(TAB + gid * NBN + i // TOPK, i, mask=valid)
    tl.store(TAB + 64 * NBN + gid, e, mask=valid)
    tl.debug_barrier()


@triton.jit
def _stage_b_at(b_tiles, b_scales, Q, S, rows, valid, rowlen: tl.constexpr, KTS: tl.constexpr, base):
    """_stage_b into B slots base .. base + KTS - 1."""
    cc = tl.arange(0, BK // 2)
    blk = tl.arange(0, 8)[:, None, None]
    c4 = tl.arange(0, 16)[None, None, :]
    rsel = tl.arange(0, NBN)
    r32 = tl.arange(0, 32)
    rows32 = tl.sum(tl.where(r32[:, None] == rsel[None, :], rows[None, :], 0), 1)
    val32 = tl.sum(tl.where((r32[:, None] == rsel[None, :]) & valid[None, :], 1, 0), 1) > 0
    rr = tl.reshape(rows32, (1, 32, 1))
    vv = tl.reshape(val32, (1, 32, 1))
    for kk in tl.static_range(KTS):
        q = tl.load(Q + rows[:, None] * rowlen + kk * (BK // 2) + cc[None, :], mask=valid[:, None], other=0)
        tlx.local_store(b_tiles[base + kk], q.to(tl.uint8))
        sv = tl.load(S + rr * (rowlen // 8) + kk * 32 + blk * 4 + c4, mask=vv & (c4 < 4), other=0)
        tlx.local_store(b_scales[base + kk],
                        tl.reshape(sv.to(tl.uint8), [1, 1, 8, 2, 256]).to(tl.float8e4nv, bitcast=True))
    tlx.fence_async_shared()


@triton.jit
def _ws_last(ld, g0, n1t, lo2, hi2):
    """Local tile index of the last down tile of this CTA's down group ld (g0 + ld)."""
    return n1t + tl.minimum((g0 + ld + 1) * M2T, hi2) - lo2 - 1


@triton.jit
def _ws_stage_down(b_tiles, b_scales, TAB, H1, HQ, HS, TS2, ERR, g, p, T: tl.constexpr, TMO: tl.constexpr):
    """Requantize group g's slots (marked H1 words, polled) and stage the down B operand (token columns) into B slots
    2p, 2p + 1."""
    slot = tl.load(TAB + g * NBN + tl.arange(0, NBN))
    v = slot >= 0
    cN = tl.arange(0, NBN)
    for t in tl.static_range(T):
        st = tl.sum(tl.where(cN == t, slot, 0), 0)
        if st >= 0:
            _requant_words(H1.to(tl.pointer_type(tl.int32), bitcast=True), HQ, HS, TS2, st, ERR, TMO)
    tl.debug_barrier()
    _stage_b_at(b_tiles, b_scales, HQ, HS, tl.where(v, slot, 0), v, IS // 2, KT2, 2 * p)


@triton.jit
def _ws_plan(RID, pid, G, live, T: tl.constexpr, NS: tl.constexpr):
    """The static tile split of the warp-specialized phase, from the number of distinct experts (256-bin
    histogram of the routed ids): (ng, xb, lo, xt, n1t, lo2, hi2, n1s, nst, ntl, g0, nd). Evaluated inside each
    partition (a warp-specialized region may not capture tensors), so the partitions must read the same ids: with
    ``live`` 0 (the routing was not acquired) the plan is empty."""
    ie = tl.arange(0, NS)
    er = tl.load(RID + ie, mask=ie < T * TOPK, other=0)
    ng = tl.sum((tl.histogram(er, 256, mask=ie < T * TOPK) > 0).to(tl.int32), 0) * live
    n1 = ng * M1T
    n2 = ng * M2T
    xb = n1 // G
    lo = xb * pid
    q1 = pid
    xt = xb * G + q1
    n1t = xb + (q1 < n1 % G).to(tl.int32)
    n1c = tl.minimum(n1, G)
    q = (pid + G - n1c) % G
    lo2 = q * n2 // G
    hi2 = (q + 1) * n2 // G
    # With a remainder (n1 % G CTAs take one extra gate/up tile of the last groups), those CTAs take the LAST down
    # tiles and fewer of them (one gate/up tile weighs KT1 / KT2 down tiles), and the others take only down tiles of
    # groups whose gate/up tiles are all base tiles, so none of them waits for a remainder tile.
    rr = n1 % G
    if (rr > 0) & (n1 >= G):
        na2 = tl.maximum(rr * (n2 - (KT1 // KT2) * (G - rr)) // G, 0)
        na2 = tl.maximum(na2, n2 - ((xb * G) // M1T) * M2T)
        nb2 = n2 - na2
        lo2 = tl.where(q1 >= rr, (q1 - rr) * nb2 // (G - rr), nb2 + q1 * na2 // rr)
        hi2 = tl.where(q1 >= rr, (q1 - rr + 1) * nb2 // (G - rr), nb2 + (q1 + 1) * na2 // rr)
    n1s = n1t * KT1
    nst = n1s + (hi2 - lo2) * KT2
    ntl = n1t + (hi2 - lo2)
    g0 = lo2 // M2T
    nd = tl.where(hi2 > lo2, (hi2 - 1) // M2T - g0 + 1, 0)
    return ng, xb, lo, xt, n1t, lo2, hi2, n1s, nst, ntl, g0, nd


@triton.jit
def experts_tp_ws(a1_desc, a1s_desc, a2_desc, a2s_desc, a_tiles, a_scales, b_tiles, b_scales, acc, full, mma_bar, accf,
                  acce, bfull, kc, ac, RID, XQ, XS, PTS, G1A, G1C, G2A, H1, HQ, HS, TS2, EO, PEERS, X3TOFF, phase,
                  FLAGS, F_QUANT, tag, ERR, rank, pid, G, GTAB, live, T: tl.constexpr, NS: tl.constexpr,
                  W: tl.constexpr, LOOP: tl.constexpr, TMO: tl.constexpr, DROP_H1: tl.constexpr = False):
    """The expert phase at T >= 2 as a warp-specialized region: a TMA producer warp streams this
    CTA's flat sequence of weight steps (gate/up tiles, then down tiles) through the ring as far as the ring allows,
    an MMA warp issues the block-scaled MMAs into two TMEM accumulators, and the kernel's warps run the epilogues,
    the down groups' requant + B staging (two B slot pairs, a group is staged as soon as the MMAs of the group two
    back completed) and the X3T pushes. The gate/up B operand is the T token rows themselves (column t = token t;
    every MMA column accumulates independently), staged once. Returns (kc, ac). ``live``: 1 when the CTA acquired every
    row's routing (F_TOPK); 0 runs no expert step (a wait gave up: the routed ids may still change, and partitions that
    derived different plans from them would wait for each other's barriers forever). ``DROP_H1``: see
    ``experts_tp``."""
    kc = pid * 0 + kc
    TAB = GTAB + pid * 576
    # One async-proxy fence at the phase entry (see experts_tp).
    tlx.fence_async_shared()
    with tlx.async_tasks():
        with tlx.async_task("default"):
            ng, xb, lo, xt, n1t, lo2, hi2, n1s, nst, ntl, g0, nd = _ws_plan(RID, pid, G, live, T, NS)
            m64 = tl.arange(0, 64)
            p128 = tl.arange(0, 128)
            cN = tl.arange(0, NBN)
            sd = 0
            if (n1t > 0) | (nd > 0):
                # Every row's F_QUANT: the gate/up B rows, and the zeroing of the rows' marked H1 words (done before
                # that publish) before any down group polls H1 (a CTA without gate/up tiles polls right away).
                _S.wait(FLAGS, F_QUANT + cN % T, tag, ERR, TMO)
            if n1t > 0:
                # Gate/up B: the T quantized token rows, all 8 k-steps, once.
                _stage_b(b_tiles, b_scales, XQ, XS, cN, cN < T, HP // 2, KT1)
                tlx.barrier_arrive(bfull[2])
            # The group table (token columns), built while the producer streams the first weight steps.
            valid, e, gid, col, ng2 = _groups_tp2(RID, T, NS)
            _gtab_tok(TAB, valid, e, gid, NS)
            # A CTA without gate/up tiles stages its first two down groups right away.
            while (sd < nd) & (sd < 2) & (n1t == 0):
                _ws_stage_down(b_tiles, b_scales, TAB, H1, HQ, HS, TS2, ERR, g0 + sd, sd % 2, T, TMO)
                tlx.barrier_arrive(bfull[sd % 2])
                sd += 1
            tsg = tl.where(cN < T, tl.load(PTS + cN, mask=cN < T, other=0.0), 0.0)
            for i in range(ntl):
                ab = i % 2
                if i < n1t:
                    u = tl.where(i < xb, lo + i, xt)
                    g = u // M1T
                    m = u % M1T
                    slot = tl.load(TAB + g * NBN + cN)
                    v = slot >= 0
                    eg = tl.load(TAB + 64 * NBN + g)
                    ga = tl.load(G1A + eg)
                    gc = tl.load(G1C + eg)
                    tlx.barrier_wait(accf[ab], (i // 2) & 1)
                    vacc = tlx.local_load(acc[ab])
                    tlx.barrier_arrive(acce[ab])
                    hb = _swiglu(vacc, tsg, ga, gc)  # [64, 8]
                    hw = (hb.to(tl.int16, bitcast=True).to(tl.int32) & 0xFFFF) | 0x10000
                    hmask = v[None, :]
                    if DROP_H1:
                        hmask = hmask & ((m + rank) > 0)
                    tl.store(
                        H1.to(tl.pointer_type(tl.int32), bitcast=True) + slot[None, :] * IS + m * 64 + m64[:, None], hw,
                        mask=hmask)
                else:
                    u = lo2 + i - n1t
                    g = u // M2T
                    m2 = u % M2T
                    slot = tl.load(TAB + g * NBN + cN)
                    v = slot >= 0
                    slot = tl.where(v, slot, 0)
                    eg = tl.load(TAB + 64 * NBN + g)
                    ts2 = tl.where(v, tl.load(TS2 + slot, mask=v, other=0.0), 0.0)
                    da = tl.load(G2A + eg)
                    tlx.barrier_wait(accf[ab], (i // 2) & 1)
                    vacc = tlx.local_load(acc[ab])
                    tlx.barrier_arrive(acce[ab])
                    o = ((vacc * ts2[None, :]) * da).to(tl.bfloat16)
                    oh = tl.reshape(tl.permute(tl.reshape(o, (4, 4, 8, NBN)), (0, 2, 1, 3)), (128, NBN))
                    tl.store(EO + slot[None, :] * HP + m2 * 128 + p128[:, None], oh, mask=v[None, :])
                    words = _bf16_words(tl.trans(oh))  # [8, 64]
                    off = X3TOFF + ((phase * W + rank) * SLOTS + slot[:, None]) * X3TW + m2 * 64 + m64[None, :]
                    if LOOP:
                        own = _peer(PEERS, 0)
                        for pp in tl.static_range(W):
                            tl.store(own + off + (pp - rank) * (SLOTS * X3TW), words, mask=v[:, None])
                    else:
                        for pp in tl.static_range(W):
                            tl.store(_peer(PEERS, pp) + off, words, mask=v[:, None])
                # Stage every down group whose B slot pair is free: the first two after the last gate/up epilogue (this
                # CTA's own gate/up words are written), group ld >= 2 after the last tile of group ld - 2.
                while (sd < nd) & ((sd < 2) & (i >= n1t - 1) | (sd >= 2) & (_ws_last(sd - 2, g0, n1t, lo2, hi2) <= i)):
                    _ws_stage_down(b_tiles, b_scales, TAB, H1, HQ, HS, TS2, ERR, g0 + sd, sd % 2, T, TMO)
                    tlx.barrier_arrive(bfull[sd % 2])
                    sd += 1
        with tlx.async_task(num_warps=1, num_regs=XWS_REGS):
            # TMA producer: the CTA's flat weight-step sequence, as far ahead as the ring allows.
            ng, xb, lo, xt, n1t, lo2, hi2, n1s, nst, ntl, g0, nd = _ws_plan(RID, pid, G, live, T, NS)
            # Group g = the g-th distinct expert in id order (as _groups_tp2 numbers them).
            ie = tl.arange(0, NS)
            er = tl.load(RID + ie, mask=ie < T * TOPK, other=0)
            pres = (tl.histogram(er, 256, mask=ie < T * TOPK) > 0).to(tl.int32)
            rk = tl.cumsum(pres, 0) - 1
            xid = tl.arange(0, 256)
            gcur = -1
            ecur = 0
            for s in range(nst):
                gg = kc + s
                is1 = s < n1s
                u1 = tl.where(s // KT1 < xb, lo + s // KT1, xt)
                u2 = lo2 + (s - n1s) // KT2
                g = tl.where(is1, u1 // M1T, u2 // M2T)
                if g != gcur:
                    ecur = tl.sum(tl.where((pres > 0) & (rk == g), xid, 0), 0)
                    gcur = g
                row = tl.where(is1, ecur * (2 * IS) + (u1 % M1T) * 128, ecur * HP + (u2 % M2T) * 128)
                kk = tl.where(is1, s % KT1, (s - n1s) % KT2)
                _issue_rk(a1_desc, a1s_desc, a2_desc, a2s_desc, a_tiles, a_scales, full, mma_bar, gg, row, kk, is1)
        with tlx.async_task(num_warps=1, num_regs=XWS_REGS):
            # MMA issuer: per tile, wait for a free accumulator, 8 (gate/up) or 2 (down) k-steps, commit.
            ng, xb, lo, xt, n1t, lo2, hi2, n1s, nst, ntl, g0, nd = _ws_plan(RID, pid, G, live, T, NS)
            if n1t > 0:
                tlx.barrier_wait(bfull[2], 0)
            s = 0
            for i in range(ntl):
                ab = i % 2
                tlx.barrier_wait(acce[ab], ((i // 2) & 1) ^ 1)
                if i < n1t:
                    for kk in range(KT1):
                        gg = kc + s
                        buf = gg % NUM_STAGES
                        tlx.barrier_wait(full[buf], (gg // NUM_STAGES) & 1)
                        tlx.async_dot_scaled(a_tiles[buf], tlx.local_trans(b_tiles[kk]), acc[ab], a_scales[buf], "e2m1",
                                             b_scales[kk], "e2m1", use_acc=kk > 0, out_dtype=tl.float32,
                                             mBarriers=[mma_bar[buf]])
                        s += 1
                else:
                    u = lo2 + i - n1t
                    ld = u // M2T - g0
                    p = ld % 2
                    if (u == lo2) | (u % M2T == 0):
                        tlx.barrier_wait(bfull[p], (ld // 2) & 1)
                    for kk in range(KT2):
                        gg = kc + s
                        buf = gg % NUM_STAGES
                        tlx.barrier_wait(full[buf], (gg // NUM_STAGES) & 1)
                        tlx.async_dot_scaled(a_tiles[buf], tlx.local_trans(b_tiles[2 * p + kk]), acc[ab], a_scales[buf],
                                             "e2m1", b_scales[2 * p + kk], "e2m1", use_acc=kk > 0, out_dtype=tl.float32,
                                             mBarriers=[mma_bar[buf]])
                        s += 1
                tlx.tcgen05_commit(accf[ab])
    ng, xb, lo, xt, n1t, lo2, hi2, n1s, nst, ntl, g0, nd = _ws_plan(RID, pid, G, live, T, NS)
    return kc + nst, ac
