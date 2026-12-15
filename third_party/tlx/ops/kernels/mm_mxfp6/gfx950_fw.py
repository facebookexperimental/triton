"""Four-wave MXFP6 GEMM for gfx950 (MI350): ``a @ b.T`` in BF16 with 256x256 tiles and one wave per SIMD.

The tile is computed as four 128x128 dots (top/bottom A half x left/right B half), each spread over the four
waves as an MFMA layout with [2, 2] warps and 16x16x128 FP6 MFMAs. Each wave holds a 64x64 piece of every dot, so
its 128x128 FP32 accumulator fills its 256 AGPRs and the 256 VGPRs hold operands. Operands sit in LDS as dense FP6
rows (96 B per row per K step) and are read with pinned uint64 gathers that lower to plain ds_read_b64 straight
into the MFMA sources (gfx950 codegen keeps 8-byte LDS read pairs as ds_read_b64, not the slower ds_read2 forms).

LDS (160 KiB): four 4 KiB scale buffers (two windows of four K steps, double buffered) and six 24 KiB quarter
slots. A quarter image holds 128 rows of A or B for a K pair: a 192-B window per row whose four 48-B blocks are
rotated by (row % 16) // 4, which keeps the b64 gathers bank-conflict free. A pairs start at even K steps and B
pairs at odd ones (the first B pair holds only K step 0), so two quarter images start being read every step.
Images take slots round-robin in the order of their first read, which leaves 1.25-2 K steps between a slot
retiring and its next image being needed. Each step has two workgroup barriers: one publishes an image that
just landed, the other retires a slot so its refill can be issued. Each K pair's 24 LDS-DMA copies (one 1-KiB
copy per wave each) are spread over all five regions between its barriers, at most one every DSP MFMAs: with one
wave per SIMD, a copy whose issue stalls also stalls that SIMD's MFMAs.
"""

import torch
import triton
import triton.language as tl
import triton.language.extra.tlx as tlx

GRAN = tlx.padded_shared_layout_encoding.with_bases([[1 << 20, 16]],
                                                    [[0, 1], [0, 2], [0, 4], [0, 8]] + [[1 << i, 0] for i in range(8)],
                                                    [256, 16])
FLAT_W = tlx.padded_shared_layout_encoding.with_bases([[1 << 17, 2]], [[0, 1 << i] for i in range(9)], [1, 512])
FLAT_B = tlx.padded_shared_layout_encoding.with_bases([[1 << 20, 16]], [[0, 1 << i] for i in range(12)], [1, 4096])

# Word-space (128 rows, 16 words) images of the 128-row dot operands; word j = 4 c + i (i = 3 repeats i = 2).
IDX_A = tlx.layout(shape=((2, ) * 8, (2, ) * 4), stride=((16, 32, 64, 128, 4, 8, 0, 256), (1, 2, 512, 1024)))
IDX_B = tlx.layout(shape=((2, ) * 8, (2, ) * 4), stride=((16, 32, 64, 128, 4, 8, 256, 0), (1, 2, 512, 1024)))
DOT_A = tlx.layout(shape=((2, ) * 8, (2, ) * 7), stride=((128, 256, 512, 1024, 32, 64, 0, 2048),
                                                          (1, 2, 4, 8, 16, 4096, 8192)))
DOT_B = tlx.layout(shape=((2, ) * 8, (2, ) * 7), stride=((128, 256, 512, 1024, 32, 64, 2048, 0),
                                                          (1, 2, 4, 8, 16, 4096, 8192)))
SC_A = tlx.layout(shape=((2, ) * 8, (2, ) * 2), stride=((4, 8, 16, 32, 1, 2, 0, 64), (128, 256)))
SC_B = tlx.layout(shape=((2, ) * 8, (2, ) * 2), stride=((4, 8, 16, 32, 1, 2, 64, 0), (128, 256)))

# Instruction classes that may cross a workgroup barrier (ALU, VALU, SALU); MFMAs, LDS reads and copies stay put.
SYNC_SCHED_MASK = tl.constexpr(0x7)
SG_MFMA = tl.constexpr(0x8)
SG_VMEM = tl.constexpr(0x10)
SG_DS_READ = tl.constexpr(0x100)
# One 1-KiB LDS-DMA copy per wave after every DSP-th MFMA: 48 KiB per K step then needs about 47 B/clk per CU, under the
# 64 B/clk the copies can be issued at, and a burst no longer stalls the wave (and with it the SIMD's MFMAs).
DSP = tl.constexpr(4)


@triton.jit
def _clk():
    return tl.inline_asm_elementwise("s_memtime $0\n s_waitcnt lgkmcnt(0)", "=s", [], dtype=tl.int64, is_pure=False,
                                     pack=1)


@triton.jit
def _sync(N: tl.constexpr):
    """Wait until at most N copy groups are in flight, then a workgroup barrier."""
    tlx.amd_sched_barrier(SYNC_SCHED_MASK)
    tlx.async_load_wait_group(N)
    tl.debug_barrier()
    tlx.amd_sched_barrier(SYNC_SCHED_MASK)


@triton.jit
def _bytes_of(w):
    b0 = (w & 0xFF).to(tl.uint8)
    b1 = ((w >> 8) & 0xFF).to(tl.uint8)
    b2 = ((w >> 16) & 0xFF).to(tl.uint8)
    b3 = ((w >> 24) & 0xFF).to(tl.uint8)
    b4 = ((w >> 32) & 0xFF).to(tl.uint8)
    b5 = ((w >> 40) & 0xFF).to(tl.uint8)
    b6 = ((w >> 48) & 0xFF).to(tl.uint8)
    b7 = ((w >> 56) & 0xFF).to(tl.uint8)
    even = tl.join(tl.join(b0, b4), tl.join(b2, b6))
    odd = tl.join(tl.join(b1, b5), tl.join(b3, b7))
    return tl.join(even, odd)


@triton.jit
def _lane(B_SIDE: tl.constexpr):
    """(row within the 16-row group, K chunk, the wave's 16-row offset) of this lane (A: warp bit 1, B: bit 0)."""
    tid = tlx.thread_id(0)
    lane = tid % 64
    wv = tid // 64
    if B_SIDE:
        wrow = wv % 2
    else:
        wrow = wv // 2
    return lane % 16, lane // 16, wrow


@triton.jit
def _lbase(e: tl.constexpr, B_SIDE: tl.constexpr):
    """Per-lane word offset of window half e in a quarter image (the per-register part is 768 rep + min(i, 2))."""
    r, g, wrow = _lane(B_SIDE)
    return 24 * (r + 16 * wrow) + 6 * ((2 * e + g // 2 + r // 4) % 4) + 3 * (g % 2)


@triton.jit
def _opnd(view, base, LAY: tl.constexpr, DOT: tl.constexpr):
    """(128, 128) fp6_packed operand gathered at per-lane word offset ``base`` of the LDS word view (the mask keeps
    the offsets inside the view's padding interval, so no padding arithmetic is emitted)."""
    x = tlx.require_layout(tl.arange(0, 2048)[None, :], LAY)
    idx = base + 768 * (x // 512) + tl.minimum(x % 4, 2)
    idx = tlx.require_layout(idx, LAY)
    # Each slot's first read follows the async wait and barrier that publish its copy.
    v = tl.reshape(tlx.local_gather(view, idx, 1, relaxed=True), (128, 16))
    return tlx.require_layout(tl.reshape(_bytes_of(v), (128, 128)), DOT)


@triton.jit
def _opa(view, lb, slot):
    return _opnd(view, (lb + 2048 + 3072 * slot) & 0x7FFF, IDX_A, DOT_A)


@triton.jit
def _opb(view, lb, slot):
    return tl.trans(_opnd(view, (lb + 2048 + 3072 * slot) & 0x7FFF, IDX_B, DOT_B))


@triton.jit
def _sbase(B_SIDE: tl.constexpr):
    r, g, wrow = _lane(B_SIDE)
    return 16 * (r + 16 * wrow) + g


@triton.jit
def _sc(view, base, LAY: tl.constexpr, BLOCKED: tl.constexpr):
    """(128, 4) scales at per-lane byte offset ``base``; rows 32 rep + r: blocked atoms put rep at +4 rep,
    natural rows (16 B per row per window) at +512 rep."""
    x = tlx.require_layout(tl.arange(0, 512)[None, :], LAY)
    if BLOCKED:
        idx = base + 4 * (x // 128)
    else:
        idx = base + 512 * (x // 128)
    idx = tlx.require_layout(idx, LAY)
    return tl.reshape(tlx.local_gather(view, idx, 1, relaxed=True), (128, 4))


@triton.jit
def _scales(sview, sla, slb, s, BLOCKED: tl.constexpr):
    """Scales of K step s: A top/bottom, B left/right (window s // 4 in buffer pair (s // 4) % 2)."""
    w = (s // 4) % 2
    t = s % 4
    if BLOCKED:
        a0 = 8192 * w + 512 * t
    else:
        a0 = 8192 * w + 4 * t
    return (_sc(sview, (sla + a0) & 0x7FFF, SC_A, BLOCKED), _sc(sview, (sla + a0 + 2048) & 0x7FFF, SC_A, BLOCKED),
            _sc(sview, (slb + a0 + 4096) & 0x7FFF, SC_B, BLOCKED),
            _sc(sview, (slb + a0 + 6144) & 0x7FFF, SC_B, BLOCKED))


@triton.jit
def _q_off(u: tl.constexpr, K: tl.constexpr):
    """Byte offsets of unit u (granules 256 u .. 256 u + 255) of a quarter image: LDS granule q = 12 r + 3 pos + i
    holds window granule 3 ((pos - (r % 16) // 4) % 4) + i of row r."""
    gi = tl.arange(0, 256)[:, None]
    b = tl.arange(0, 16)[None, :]
    q = 256 * u + gi
    r = q // 12
    p = q % 12
    blk = (p // 3 + 4 - (r % 16) // 4) % 4
    return r * K + 16 * (3 * blk + p % 3) + b


@triton.jit
def _copy_q(gbuf, slot, src, K: tl.constexpr, U0: tl.constexpr = 0, U1: tl.constexpr = 6):
    """Units U0..U1-1 (one 1-KiB LDS-DMA copy per wave each) of a quarter image."""
    for u in tl.static_range(U0, U1):
        tlx.buffer_load_to_local(tlx.local_view(gbuf, 4 + 6 * slot + u), src, _q_off(u, K), contiguity=16)


@triton.jit
def _copy_q_first(gbuf, slot, src, K: tl.constexpr):
    """The first B window (K steps -1 and 0) of a row block at ``src``: only its second half is copied."""
    for u in tl.static_range(6):
        q = 256 * u + tl.arange(0, 256)[:, None] + 0 * tl.arange(0, 16)[None, :]
        p = q % 12
        blk = (p // 3 + 4 - (q // 12 % 16) // 4) % 4
        keep = blk >= 2
        off = tl.where(keep, _q_off(u, K) - 96, 0)
        tlx.buffer_load_to_local(tlx.local_view(gbuf, 4 + 6 * slot + u), src, off, mask=keep, contiguity=16)


@triton.jit
def _s_off(K: tl.constexpr, BLOCKED: tl.constexpr):
    """Scale-window copy offsets relative to the window's source: lane i copies 16 B to LDS byte 16 i."""
    i = tl.arange(0, 256)[:, None]
    b = tl.arange(0, 16)[None, :]
    if BLOCKED:
        return (i // 128) * (K // 128 * 512) + (i % 128) * 16 + b
    else:
        return i * (K // 32) + b


@triton.jit
def _copy_scales(gbuf, w, SA, SB, pm, pn, K: tl.constexpr, BLOCKED: tl.constexpr):
    off = _s_off(K, BLOCKED)
    if BLOCKED:
        sa = SA + (pm.to(tl.int64) * 2 * (K // 128) + 4 * w) * 512
        sb = SB + (pn.to(tl.int64) * 2 * (K // 128) + 4 * w) * 512
    else:
        sa = SA + pm.to(tl.int64) * 256 * (K // 32) + 16 * w
        sb = SB + pn.to(tl.int64) * 256 * (K // 32) + 16 * w
    tlx.buffer_load_to_local(tlx.local_view(gbuf, 2 * (w % 2)), sa, off, contiguity=16)
    tlx.buffer_load_to_local(tlx.local_view(gbuf, 2 * (w % 2) + 1), sb, off, contiguity=16)


@triton.jit
def _sgb(NREAD: tl.constexpr, PER: tl.constexpr, NMFMA: tl.constexpr, NDMA: tl.constexpr = 0, SP: tl.constexpr = 2):
    """Order the dot just emitted: PER LDS reads after each of its first MFMAs (NREAD in total) and one LDS-DMA copy
    after every SP-th MFMA (NDMA in total). One wave per SIMD, so a copy that stalls the issue stalls the MFMAs."""
    G: tl.constexpr = (NREAD + PER - 1) // PER
    for m in tl.static_range(NMFMA):
        tlx.amd_sched_group_barrier(SG_MFMA, 1, 1)
        if m < G:
            tlx.amd_sched_group_barrier(SG_DS_READ, PER, 1)
        if m % SP == 0 and m // SP < NDMA:
            tlx.amd_sched_group_barrier(SG_VMEM, 1, 1)


@triton.jit
def _dot(a, sa, A_FMT: tl.constexpr, b, sb, B_FMT: tl.constexpr, acc):
    return tlx.dot_scaled(a, sa, A_FMT, b, sb, B_FMT, acc, fp6_packed=True, register_class="agpr")


@triton.jit
def _tile_pm_pn(v, TM: tl.constexpr, TN: tl.constexpr, GROUP_M: tl.constexpr):
    T: tl.constexpr = TM * TN
    pid = (v % 8) * (T // 8) + v // 8
    first_m = pid // (GROUP_M * TN) * GROUP_M
    group_m = tl.minimum(TM - first_m, GROUP_M)
    pm = first_m + pid % (GROUP_M * TN) % group_m
    pn = pid % (GROUP_M * TN) // group_m
    return pm, pn


@triton.jit
def _store_q(acc, C, row0, col0, N: tl.constexpr):
    rows = row0 + tl.arange(0, 128)
    cols = col0 + tl.arange(0, 128)
    off = rows[:, None] * N + cols[None, :]
    tlx.buffer_store(acc.to(tl.bfloat16), C, off, cache=".cs")


@triton.jit
def _gemm_fw(A, B, C, SA, SB, CLK, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr, GROUP_M: tl.constexpr,
             A_FMT: tl.constexpr, B_FMT: tl.constexpr, BLOCKED: tl.constexpr, PER: tl.constexpr,
             TIMING: tl.constexpr):
    KT: tl.constexpr = K // 128
    P: tl.constexpr = KT // 2
    tl.static_assert(KT % 8 == 0)
    TM: tl.constexpr = M // 256
    TN: tl.constexpr = N // 256
    gbuf = tlx.local_alloc((256, 16), tl.uint8, 40, layout=GRAN)
    wview = tlx.local_reinterpret(tlx.local_view(gbuf, 0), tl.uint64, [1, 512], layout=FLAT_W)
    sview = tlx.local_reinterpret(tlx.local_view(gbuf, 0), tl.uint8, [1, 4096], layout=FLAT_B)
    la0 = _lbase(0, False)
    la1 = _lbase(1, False)
    lb0 = _lbase(0, True)
    lb1 = _lbase(1, True)
    sla = _sbase(False)
    slb = _sbase(True)
    pid = tl.program_id(0)
    pm, pn = _tile_pm_pn(pid, TM, TN, GROUP_M)
    a_top = A + pm.to(tl.int64) * 256 * K
    a_bot = a_top + 128 * K
    b_lef0 = B + pn.to(tl.int64) * 256 * K
    b_rig0 = b_lef0 + 128 * K
    # B pair q covers K steps 2q - 1 and 2q.
    b_lef = b_lef0 - 96
    b_rig = b_rig0 - 96
    if TIMING:
        t0 = _clk()
    # Images in order of first read: ab_p (#4p), bl_q (#4q - 3), br_q (#4q - 2), at_p (#4p - 1); image #k takes slot
    # k % 6. Copies are paced at about one 1-KiB copy per wave per DSP MFMAs: each K pair issues its 24 quarter units
    # (plus two scale copies every other pair) spread over the five regions between its barriers.
    # Prologue: at_0, bl_0, br_0 and scale window 0 are read before step 0; ab_0, bl_1 and half of br_1 follow.
    _copy_q(gbuf, 5, a_top, K)
    _copy_q_first(gbuf, 3, b_lef0, K)
    _copy_q_first(gbuf, 4, b_rig0, K)
    _copy_scales(gbuf, 0, SA, SB, pm, pn, K, BLOCKED)
    tlx.async_load_commit_group()
    _copy_q(gbuf, 0, a_bot, K)
    tlx.async_load_commit_group()
    _copy_q(gbuf, 1, b_lef + 192, K)
    _copy_q(gbuf, 2, b_rig + 192, K, 0, 3)
    tlx.async_load_commit_group()
    tlx.async_load_wait_group(2)
    tl.debug_barrier()
    at = _opa(wview, la0, 5)
    bl = _opb(wview, lb1, 3)
    sat, sab, sbl, sbr = _scales(sview, sla, slb, 0, BLOCKED)
    acc_tl = tl.zeros((128, 128), tl.float32)
    acc_tr = tl.zeros((128, 128), tl.float32)
    acc_bl = tl.zeros((128, 128), tl.float32)
    acc_br = tl.zeros((128, 128), tl.float32)
    if TIMING:
        t1 = _clk()
    # Copy groups per pair p, in issue order: G0 = br_{p+1} units 3-5, GA = at_{p+1}, GB = ab_{p+1} units 0-2,
    # GC = ab_{p+1} units 3-5 + bl_{p+2} units 0-2, GD = bl_{p+2} units 3-5 + br_{p+2} units 0-2 (+ scales). Every
    # image a barrier publishes was committed at least two groups earlier, hence wait_group(2) throughout.
    for j in tl.range(0, KT // 4, num_stages=1):
        for hp in tl.static_range(2):
            p = 2 * j + hp
            pa = tl.minimum(p + 1, P - 1)
            pb = tl.minimum(p + 2, P)
            # ---- step 2p (region 0: dot tl)
            _copy_q(gbuf, (4 * p + 2) % 6, b_rig + 192 * (p + 1), K, 3, 6)
            tlx.async_load_commit_group()
            br = _opb(wview, lb1, (4 * p + 4) % 6)
            sat2, sab2, sbl2, sbr2 = _scales(sview, sla, slb, 2 * p + 1, BLOCKED)
            acc_tl = _dot(at, sat, A_FMT, bl, sbl, B_FMT, acc_tl)
            _sgb(28, PER, 16, 3, DSP)
            # B1: ab_p landed; br_p and bl_p retired.
            _sync(2)
            _copy_q(gbuf, (4 * p + 3) % 6, a_top + 192 * pa, K)
            tlx.async_load_commit_group()
            ab = _opa(wview, la0, (4 * p) % 6)
            acc_tr = _dot(at, sat, A_FMT, br, sbr, B_FMT, acc_tr)
            _sgb(12, PER, 16, 3, DSP)
            at = _opa(wview, la1, (4 * p + 5) % 6)
            acc_bl = _dot(ab, sab, A_FMT, bl, sbl, B_FMT, acc_bl)
            _sgb(12, PER, 16, 3, DSP)
            # B2: bl_{p+1} landed; at_p retired.
            _sync(2)
            _copy_q(gbuf, (4 * p + 4) % 6, a_bot + 192 * pa, K, 0, 3)
            tlx.async_load_commit_group()
            bl = _opb(wview, lb0, (4 * p + 1) % 6)
            acc_br = _dot(ab, sab, A_FMT, br, sbr, B_FMT, acc_br)
            _sgb(12, PER, 16, 3, DSP)
            sat, sab, sbl, sbr = sat2, sab2, sbl2, sbr2
            # ---- step 2p + 1. B3: br_{p+1} landed.
            _sync(2)
            _copy_q(gbuf, (4 * p + 4) % 6, a_bot + 192 * pa, K, 3, 6)
            _copy_q(gbuf, (4 * p + 5) % 6, b_lef + 192 * pb, K, 0, 3)
            tlx.async_load_commit_group()
            br = _opb(wview, lb0, (4 * p + 2) % 6)
            sat2, sab2, sbl2, sbr2 = _scales(sview, sla, slb, 2 * p + 2, BLOCKED)
            acc_tl = _dot(at, sat, A_FMT, bl, sbl, B_FMT, acc_tl)
            _sgb(28, PER, 16, 3, DSP)
            ab = _opa(wview, la1, (4 * p) % 6)
            acc_tr = _dot(at, sat, A_FMT, br, sbr, B_FMT, acc_tr)
            _sgb(12, PER, 16, 3, DSP)
            # B4: at_{p+1} landed; ab_p retired.
            _sync(2)
            _copy_q(gbuf, (4 * p + 5) % 6, b_lef + 192 * pb, K, 3, 6)
            _copy_q(gbuf, (4 * p) % 6, b_rig + 192 * pb, K, 0, 3)
            if hp == 0:
                _copy_scales(gbuf, tl.minimum(j + 1, KT // 4 - 1), SA, SB, pm, pn, K, BLOCKED)
            tlx.async_load_commit_group()
            at = _opa(wview, la0, (4 * p + 3) % 6)
            acc_bl = _dot(ab, sab, A_FMT, bl, sbl, B_FMT, acc_bl)
            _sgb(12, PER, 16, 4 if hp == 0 else 3, DSP)
            bl = _opb(wview, lb1, (4 * p + 1) % 6)
            acc_br = _dot(ab, sab, A_FMT, br, sbr, B_FMT, acc_br)
            _sgb(12, PER, 16, 4 if hp == 0 else 3, DSP)
            sat, sab, sbl, sbr = sat2, sab2, sbl2, sbr2
    if TIMING:
        t2 = _clk()
    tlx.async_load_wait_group(0)
    c_off = pm.to(tl.int64) * 256 * N + pn * 256
    _store_q(acc_tl, C + c_off, 0, 0, N)
    _store_q(acc_tr, C + c_off, 0, 128, N)
    _store_q(acc_bl, C + c_off, 128, 0, N)
    _store_q(acc_br, C + c_off, 128, 128, N)
    if TIMING:
        t3 = _clk()
        tl.store(CLK + pid * 4 + 0, t1 - t0)
        tl.store(CLK + pid * 4 + 1, t2 - t1)
        tl.store(CLK + pid * 4 + 2, t3 - t2)


def supports(M, N, K, sf_layout, split_k=1):
    """Shapes this kernel takes: whole 256x256 tiles, K a multiple of 1024, and a tile count the XCD remap spreads
    evenly; everything else goes to the base kernels."""
    return (split_k == 1 and sf_layout in ("natural", "cublas_blocked") and M % 256 == 0 and N % 256 == 0
            and K % 1024 == 0 and (M // 256) * (N // 256) % 8 == 0)


def launch(a, a_scale, b, b_scale, out, a_format, b_format, blocked, group_m=4, per=3, clk=None):
    """Run ``_gemm_fw``; with ``clk`` (int64, tiles x 4) each tile records its prologue, K-loop and epilogue clocks."""
    M, K = a.shape
    N = b.shape[0]
    tiles = M // 256 * (N // 256)
    timing = clk is not None
    return _gemm_fw[(tiles, )](a, b, out, a_scale.view(torch.uint8), b_scale.view(torch.uint8),
                               clk if timing else out, M, N, K, group_m, a_format, b_format, blocked, per, timing,
                               num_warps=4, num_stages=1, matrix_instr_nonkdim=16,
                               reverse_local_assignment=True, disable_unclustered_high_rp_reschedule=True)


def mm_mxfp6(a, a_scale, b, b_scale, *, out=None, sf_layout="natural", space="full", split_k=1, a_format="e2m3",
             b_format="e3m2"):
    """``tlx.ops.mm_mxfp6`` through the four-wave kernel where ``supports`` holds, else the base gfx950 kernels."""
    from triton.tlx.ops.kernels.mm_mxfp6 import gfx950 as _g
    M, K = a.shape
    N = b.shape[0]
    if not supports(M, N, K, sf_layout, split_k):
        return _g.mm_mxfp6(a, a_scale, b, b_scale, out=out, sf_layout=sf_layout, space=space, split_k=split_k,
                           a_format=a_format, b_format=b_format)
    if out is None:
        out = torch.empty((M, N), device=a.device, dtype=torch.bfloat16)
    with torch.cuda.device(a.device):
        launch(a, a_scale, b, b_scale, out, a_format, b_format, sf_layout == "cublas_blocked")
    return out
