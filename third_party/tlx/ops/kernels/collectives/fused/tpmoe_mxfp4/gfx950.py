"""Decode MoE block with tensor-parallel MXFP4 experts in one persistent launch, on gfx950.

Every rank holds ``1 / W`` of every expert: the gate and up rows of its ``I_R = I / W`` intermediate columns and the
down rows of its ``C = H / W`` output columns. One call takes the pooled rows ``x`` (identical on every rank) and the
routing, and returns this rank's ``C`` finalized columns. All CTAs are resident at once (two per CU with at most 256
VGPRs each above T = 2, one per CU with up to 512 registers at T <= 2):

1. every CTA builds the routing tables in LDS from ``topk_ids`` (the slots sorted by expert, each expert's range, the
   active experts in ascending order), and issues the weights of its first work unit;
2. CTAs ``0 .. 8 T - 1`` quantize one 512-value chunk of ``x`` each to MXFP4 (``moe_mxfp._mxfp4_quant``);
3. the expert work is cut into units of 64 weight rows x K: a stage-1 unit (expert, 32 gate + 32 up rows) makes 32
   MXFP4 mid columns of the expert's rows (by the ``mids_quant`` rule) and pushes them to every rank; a stage-2 unit
   (expert, 64 output columns) reads the expert's gathered mids and writes BF16 slot rows. Units are dealt
   round-robin over the CTAs, stage 1 first. A CTA issues unit ``i + 1``'s K-step ``s`` right after unit ``i``'s
   K-step ``s`` is consumed, across the stage-1 / stage-2 boundary; the CU's other CTA computes while one waits;
4. token ``t`` is finalized by one CTA with ``moe_finalize_sharded``'s math and summation order (its row and word
   layouts), so the result is bit-identical to it: the per-slot partial sums of squares over the rank's columns are
   exchanged with the other ranks, then the slots are normalized and summed in slot order.

Every handoff is a 64-bit word holding a 32-bit payload over the call's tag, so a consumer polls the data itself and
no fence or flag round trip is needed: the quantized rows (local), the mids (every rank's receive buffer, two halves
by call parity), the slot rows (local) and the sums of squares (two halves). A quantized or gathered row is 128
groups of 5 words (four words of FP4 values and the group's E8M0 scale), so a stage-1 unit sends a row's group to a
rank in one store. All of these buffers are uncached, so CTAs on different XCDs see each other's stores. The tag is
the call count, kept per CTA on the device (skipping 0, the tag of a cleared word), so CUDA graph replays need no host
state.

Every wait is bounded by a poll count and by ``timeout_s`` of the real-time counter. A CTA whose wait gives up skips its
later waits and stores no more words, so the CTAs that wait for them give up too instead of taking words built from
stale inputs; at its end it sets the error word of every rank (``workspace.err``, uncached) and, with ``trap`` (the
default), traps, so a stalled peer aborts the processes. Every 64th poll also checks the error word. A CTA whose wait
gave up does not write its output row either, and a call that starts with the error word set skips every wait and
store (no output; it traps at its end), until ``workspace.reset()`` (collective) clears the buffers, so words that a
late peer stores after a timeout cannot reach a later call. Routing ids outside ``[0, E)`` set the error word to 2
(and trap) instead of hanging. As every CTA waits for others, another kernel that holds CUs at the same time (on
another stream, an RCCL collective say) can keep CTAs of the launch from starting until the waits time out.
"""

from __future__ import annotations

import ctypes
import math
import re

import torch
import triton
import triton.language as tl
import triton.language.extra.tlx as tlx

from triton.tlx.ops.kernels.moe_mxfp.gfx950 import (_mxfp4_quant, _pack_scales, _scale_pair_off, _shuf_off,
                                                    _shuffle_weights, _silu, _unpack_pair)

from triton.tlx.ops._catalog import InvalidInput, UnsupportedBackward, tpmoe_mxfp4_accepts

from ...all_reduce import gfx950 as comm
from ..moe_finalize_sharded.gfx950 import ACCUMULATE, _sum_sq, _weighted_add, next_tag, row_layout, sq, word_layout

MAX_TOKENS = 64
MAX_TOPK = 8
MAX_SLOTS = MAX_TOKENS * MAX_TOPK
UNIT_ROWS = 64
_WORD_TOPK = 16  # word slots per token of the sum-of-squares exchange (as ``moe_finalize_sharded``)
# The kernels' copies: a jitted function may read only constexpr globals (fbcode's Triton allows others).
_MAX_TOKENS_C = tl.constexpr(MAX_TOKENS)
_MAX_SLOTS_C = tl.constexpr(MAX_SLOTS)
_WORD_TOPK_C = tl.constexpr(_WORD_TOPK)
# At most this many tokens, one CTA per CU: twice the registers (AGPRs) per wave, enough to read the activation
# operand A_AHEAD_CPC1 K-steps ahead of its MFMAs (with two CTAs per CU the reads spill); more tokens give each CTA
# more units, and two CTAs per CU overlap one's weight wait with the other's MFMAs.
CPC1_MAX_TOKENS = 2
_NW_C = tl.constexpr(4)  # warps per CTA
A_AHEAD_CPC1 = 2
# Rules for quantizing the stage-1 intermediate ``silu(gate) * up`` to MXFP4 (``mids_quant``).
MIDS_QUANT = ("aiter", "flydsl")


@triton.jit
def _or(a, b):
    return a | b


@triton.jit
def _routing(ids, tab, E: tl.constexpr, S_PAD: tl.constexpr):
    """Routing tables in LDS (one int32 buffer ``tab``): the slots sorted by (expert, slot) at [0, S_PAD), each
    active expert's first and past-the-end sorted position at [S_PAD + e] and [S_PAD + 2 E + e], and the active
    experts in ascending order at [S_PAD + 4 E + j]. Returns the number of active experts."""
    s = tl.arange(0, S_PAD)
    keys = tl.sort(ids * S_PAD + s)
    e_s = keys // S_PAD
    prev = tl.gather(e_s, tl.maximum(s - 1, 0), 0)
    nxt = tl.gather(e_s, tl.minimum(s + 1, S_PAD - 1), 0)
    first = (e_s < E) & ((s == 0) | (prev != e_s))
    last = (e_s < E) & ((s == S_PAD - 1) | (nxt != e_s))
    rank = tl.cumsum(first.to(tl.int32), 0) - 1
    # Entries that are not written go to the unused slot E of each table.
    tlx.local_scatter(tab, keys % S_PAD, s, 0)
    tlx.local_scatter(tab, s, S_PAD + tl.where(first, e_s, E), 0)
    tlx.local_scatter(tab, s + 1, S_PAD + 2 * E + tl.where(last, e_s, E), 0)
    tlx.local_scatter(tab, e_s, S_PAD + 4 * E + tl.where(first, rank, E), 0)
    tlx.workgroup_barrier()
    return tl.sum(first.to(tl.int32), 0)


@triton.jit
def _lds1(tab, idx):
    """One int32 of an LDS table."""
    return tl.sum(tlx.local_gather(tab, tl.full((1, ), 0, tl.int32) + idx, 0), 0)


@triton.jit
def _decode(u, n_act, tab, E: tl.constexpr, NT1: tl.constexpr, NT2: tl.constexpr, S_PAD: tl.constexpr):
    """Unit u -> (stage 0/1, expert, column tile)."""
    u1 = n_act * NT1
    st = (u >= u1).to(tl.int32)
    v = tl.where(st == 0, u, u - u1)
    nt = tl.where(st == 0, NT1, NT2)
    j = tl.minimum(v // nt, E - 1)
    e = _lds1(tab, S_PAD + 4 * E + j)
    return st, tlx.assume_uniform(e), v % nt


@triton.jit
def _unit_bases(st, e, nn, W13, S13, W2, S2, K: tl.constexpr, I_R: tl.constexpr, C: tl.constexpr):
    """Base of the unit's 64 weight rows, of its packed scales, and the scales' K-pair stride."""
    e64 = e.to(tl.int64)
    if st == 0:
        wb = W13 + e64 * (2 * I_R * (K // 2)) + nn * (64 * (K // 2))
        sb = S13 + e64 * ((K // 512) * 2 * I_R * 16) + nn * (64 * 16)
    else:
        wb = W2 + e64 * (C * (K // 2)) + nn * (64 * (K // 2))
        sb = S2 + e64 * ((K // 512) * C * 16) + nn * (64 * 16)
    return wb, sb, tl.multiple_of(tl.where(st == 0, 2 * I_R * 16, C * 16), 16)


@triton.jit
def _group_slots(tab, e, base, R: tl.constexpr, S_PAD: tl.constexpr, E: tl.constexpr):
    """Slots of expert e's rows base .. base + R - 1 (its slots in slot order), their validity, and e's count."""
    first = _lds1(tab, S_PAD + e)
    count = _lds1(tab, S_PAD + 2 * E + e) - first
    m = tl.arange(0, R)
    valid = (base + m) < count
    return tlx.local_gather(tab, tl.where(valid, first + base + m, 0), 0), valid, count


@triton.jit
def _pack4(q, R: tl.constexpr, NW: tl.constexpr):
    """uint8 [R, 4 NW] -> int32 [R, NW], little-endian."""
    sh = 8 * tl.arange(0, 4)
    return tl.sum(tl.reshape(q, (R, NW, 4)).to(tl.int32) << sh[None, None, :], 2)


@triton.jit
def _unpack4(p, R: tl.constexpr, NW: tl.constexpr):
    """int32 [R, NW] -> uint8 [R, 4 NW], little-endian (inverse of ``_pack4``)."""
    b0 = (p & 0xFF).to(tl.uint8)
    b1 = ((p >> 8) & 0xFF).to(tl.uint8)
    b2 = ((p >> 16) & 0xFF).to(tl.uint8)
    b3 = ((p >> 24) & 0xFF).to(tl.uint8)
    return tl.reshape(tl.join(tl.join(b0, b2), tl.join(b1, b3)), (R, 4 * NW))


@triton.jit
def _word(payload, tag):
    return (payload.to(tl.int64) << 32) | (tag.to(tl.int64) & 0xFFFFFFFF)


@triton.jit
def _scale_pos(g):
    """Position of group g's scale among a row's packed scale bytes: per 512 values, [g % 4][g // 4 % 2][g // 8 % 2]
    (the packed pair order of ``moe_mxfp._scale_off``)."""
    return (g // 16) * 16 + (g % 4) * 4 + ((g // 4) % 2) * 2 + (g // 8) % 2


@triton.jit
def _pos_group(q):
    """Inverse of ``_scale_pos``."""
    r = q % 16
    return (q // 16) * 16 + r // 4 + 4 * ((r // 2) % 2) + 8 * (r % 2)


@triton.jit
def _fin_row(ybuf, kk: tl.constexpr, nw, HAS_NORM_W: tl.constexpr, C: tl.constexpr):
    """Slot row ``kk`` of the token (BF16 bits in LDS), times the norm weight, in FP32, in the finalize's row
    layout."""
    bits = tlx.local_load(tlx.local_slice(ybuf, [kk * C], [C]), layout=row_layout(C))
    x = bits.to(tl.bfloat16, bitcast=True).to(tl.float32)
    if HAS_NORM_W:
        x = (x * nw).to(tl.bfloat16).to(tl.float32)
    return x


@triton.constexpr_function
def _rows_layout(KP, C):
    """[KP, C] slot rows: each row distributed as ``row_layout(C)`` (C < 2048), the rows over registers."""
    assert C < 2048
    regs = [64 << i for i in range((C // 64).bit_length() - 1)] + [C << i for i in range(KP.bit_length() - 1)]
    return tlx.layout(shape=(tuple([2] * 8), tuple([2] * len(regs))),
                      stride=(tuple([1 << i for i in range(6)] + [0, 0]), tuple(regs)))


@triton.constexpr_function
def _a_tile_layout(K):
    """The LDS A tile [16, K / 2] with 16 bytes of padding after each row. Unpadded rows are K / 2 bytes apart, so the
    16 rows an MFMA operand read touches fall in one bank group (a 16-way conflict on every K-step)."""
    return tlx.padded_shared_layout_encoding.with_identity_for([(K // 2, 16)], [16, K // 2], [1, 0])


@triton.constexpr_function
def _mma_layout():
    return tlx.amd_mfma_layout(version=4, instr_shape=[16, 16, 128], transposed=True, warps_per_cta=[1, 4])


@triton.constexpr_function
def _bsp_layout():
    """Packed B scale pairs [64, 4, 2, 2]: lanes over (row % 16, g % 4), waves over row // 16, registers over
    (step, g // 4)."""
    return tlx.layout(shape=((2, 2, 2, 2, 2, 2, 2, 2), (2, 2)), stride=((16, 32, 64, 128, 4, 8, 256, 512), (1, 2)))


@triton.constexpr_function
def _asp_layout():
    """Packed A scale pairs [16, 4, 2, 2], the same in every wave."""
    return tlx.layout(shape=((2, 2, 2, 2, 2, 2, 2, 2), (2, 2)), stride=((16, 32, 64, 128, 4, 8, 0, 0), (1, 2)))


@triton.constexpr_function
def _gate_up_layout():
    """[16, 64] with columns c and c + 32 in one thread, so the gate / up split stays in registers."""
    return tlx.layout(shape=((2, 2, 2, 2, 2, 2, 2, 2), (2, 2)), stride=((2, 4, 8, 16, 64, 128, 256, 512), (1, 32)))


@triton.constexpr_function
def _row_layout():
    """[16, 64] with four consecutive columns per thread."""
    return tlx.layout(shape=((2, 2, 2, 2, 2, 2, 2, 2), (2, 2)), stride=((4, 8, 16, 32, 64, 128, 256, 512), (1, 2)))


@triton.jit
def _b_offsets(K: tl.constexpr):
    """Pinned offsets of one 64-row x 128-byte K-step of a unit, and of its packed scale pairs."""
    b_op: tl.constexpr = tlx.dot_operand_layout(1, _mma_layout(), k_width=16)
    b_off = tlx.require_layout(
        _shuf_off(tl.arange(0, 64)[None, :],
                  tl.arange(0, 128)[:, None], K // 2).to(tl.int32), b_op, pin=True)
    bsp_off = tlx.require_layout(_scale_pair_off(tl.arange(0, 64)).to(tl.int32), _bsp_layout(), pin=True)
    return b_off, bsp_off


@triton.jit
def _load_unit(wb, sb, ps, has, b_off, bsp_off, K: tl.constexpr):
    """Issue one unit's 64 x K weights (K / 256 steps) and its K / 512 packed scale pairs."""
    Bt = tl.tuple([])
    for s in tl.static_range(K // 256):
        Bt += tl.tuple([tlx.buffer_load(wb + s * 2048, b_off, mask=has, cache=".cg", contiguity=16)])
    BS = tl.tuple([])
    for p in tl.static_range(K // 512):
        BS += tl.tuple([tlx.buffer_load(sb + p * ps, bsp_off, mask=has, cache=".cg", contiguity=4)])
    return Bt, BS


@triton.jit
def _unit_mma(Bt, BS, a_data, a_sc, nwb, nsb, nps, has_n, b_off, bsp_off, K: tl.constexpr, ISSUE: tl.constexpr = True,
              AHEAD: tl.constexpr = 0):
    """acc[16, 64] = A (LDS: 16 rows of K FP4 values + packed scales) x the unit's weights (registers), one K-step of
    two 16x16x128 scaled MFMAs at a time, in K order. The next unit's step s is issued right after step s is consumed
    (masked off without ``has_n``). With ``AHEAD`` > 0 each step's activation operand and scales are read ``AHEAD``
    steps before its MFMAs, each step in its own scheduling region (the LDS round trip off the MFMA
    chain; needs the registers of one CTA per CU). The MFMA order is the same, so every engine of this op agrees bit
    for bit."""
    a_op: tl.constexpr = tlx.dot_operand_layout(0, _mma_layout(), k_width=16)
    NS: tl.constexpr = K // 256
    acc = tlx.zeros((16, 64), tl.float32, layout=_mma_layout())
    NB = tl.tuple([])
    NBS = tl.tuple([])
    if AHEAD == 0:
        for s in tl.static_range(NS):
            if s % 2 == 0:
                asp = tlx.local_load(tlx.local_slice(a_sc, [0, (s // 2) * 4, 0, 0], [16, 4, 2, 2]),
                                     layout=_asp_layout())
                a_pair = _unpack_pair(asp, 16)
                b_pair = _unpack_pair(BS[s // 2], 64)
                if ISSUE:
                    NBS += tl.tuple(
                        [tlx.buffer_load(nsb + (s // 2) * nps, bsp_off, mask=has_n, cache=".cg", contiguity=4)])
            a = tlx.local_load(tlx.local_slice(a_data, [0, s * 128], [16, 128]), layout=a_op)
            if ISSUE:
                NB += tl.tuple([tlx.buffer_load(nwb + s * 2048, b_off, mask=has_n, cache=".cg", contiguity=16)])
            acc = tl.dot_scaled(a, a_pair[s % 2], "e2m1", Bt[s], b_pair[s % 2], "e2m1", acc)
    else:
        ASC = tl.tuple([])
        A = tl.tuple([])
        # Iteration i reads step i's operand (and scales) and runs step i - AHEAD.
        for i in tl.static_range(NS + AHEAD):
            if i < NS:
                A += tl.tuple([tlx.local_load(tlx.local_slice(a_data, [0, i * 128], [16, 128]), layout=a_op)])
                if i % 2 == 0:
                    ASC += tl.tuple([
                        tlx.local_load(tlx.local_slice(a_sc, [0, (i // 2) * 4, 0, 0], [16, 4, 2, 2]),
                                       layout=_asp_layout())
                    ])
            if i >= AHEAD:
                if (i - AHEAD) % 2 == 0:
                    a_pair = _unpack_pair(ASC[(i - AHEAD) // 2], 16)
                    b_pair = _unpack_pair(BS[(i - AHEAD) // 2], 64)
                    if ISSUE:
                        NBS += tl.tuple([
                            tlx.buffer_load(nsb + ((i - AHEAD) // 2) * nps, bsp_off, mask=has_n, cache=".cg",
                                            contiguity=4)
                        ])
                if ISSUE:
                    NB += tl.tuple(
                        [tlx.buffer_load(nwb + (i - AHEAD) * 2048, b_off, mask=has_n, cache=".cg", contiguity=16)])
                acc = tl.dot_scaled(A[i - AHEAD], a_pair[(i - AHEAD) % 2], "e2m1", Bt[i - AHEAD],
                                    b_pair[(i - AHEAD) % 2], "e2m1", acc)
            tlx.amd_sched_barrier(0)
    return acc, NB, NBS


@triton.jit
def _mxfp4_quant_flydsl(x, BM: tl.constexpr, BN: tl.constexpr):
    """fp32 [BM, BN] -> (packed E2M1 uint8 [BM, BN // 2], E8M0 uint8 [BM, BN // 32]) with the scale rule of AITER
    FlyDSL's stage-1 FP4 output: E8M0 = max(biased exponent of (bits(amax) + 0x400000) - 2, 0); values rounded to
    E2M1 by the scaled pack (RNE, saturating), no zeroing of overflowing groups."""
    NG: tl.constexpr = BN // 32
    x = tl.reshape(x, (BM, NG, 32))
    amax = tl.max(tl.abs(x), axis=2)
    bits = (amax.to(tl.int32, bitcast=True) + 0x400000).to(tl.uint32, bitcast=True)
    sb = tl.maximum(((bits >> 23) & 0xFF).to(tl.int32) - 2, 0)
    sf = (sb << 23).to(tl.float32, bitcast=True)
    lo, hi = tl.split(tl.reshape(x, (BM, NG, 16, 2)))
    sf = tl.broadcast_to(sf[:, :, None], (BM, NG, 16))
    packed = tl.inline_asm_elementwise("v_cvt_scalef32_pk_fp4_f32 $0, $1, $2, $3", "=v,v,v,v", [lo, hi, sf],
                                       dtype=tl.int32, is_pure=True, pack=1)
    return tl.reshape(packed.to(tl.uint8), (BM, BN // 2)), tl.reshape(sb.to(tl.uint8), (BM, NG))


@triton.jit
def _mids_quant(h, BM: tl.constexpr, BN: tl.constexpr, MIDS_FLYDSL: tl.constexpr):
    """The stage-1 intermediate ``h = silu(gate) * up`` (fp32) -> MXFP4 by the ``mids_quant`` rule: ``"aiter"``
    rounds ``h`` to BF16 and quantizes it as AITER's ``dynamic_mxfp4_quant`` (``moe_mxfp4``'s stage 1);
    ``"flydsl"`` quantizes the fp32 ``h`` as AITER FlyDSL's fused stage 1."""
    if MIDS_FLYDSL:
        return _mxfp4_quant_flydsl(h, BM, BN)
    else:
        return _mxfp4_quant(h.to(tl.bfloat16).to(tl.float32), BM, BN)


@triton.jit
def _swiglu_mxfp4(acc, MIDS_FLYDSL: tl.constexpr):
    """Stage-1 unit accumulator [16, 32 gate | 32 up] -> MXFP4 mids (uint8 [16, 16]) and E8M0 scales (uint8 [16, 1])."""
    g, u = tl.split(tl.permute(tl.reshape(tlx.require_layout(acc, _gate_up_layout()), (16, 2, 32)), (0, 2, 1)))
    return _mids_quant(_silu(g) * u, 16, 32, MIDS_FLYDSL)


@triton.jit
def _a_group_ptrs(rows_ptr, ids, e, base, st, ROWW: tl.constexpr, K: tl.constexpr, TOP_K: tl.constexpr,
                  S_PAD: tl.constexpr, E: tl.constexpr):
    """Word offsets (from rows_ptr) of expert e's rows base .. base + 3 (data [4, K / 8], scales [4, K / 32]) and
    their validity [4, 1]."""
    slots, valid, count = _group_slots(ids, e, base, 4, S_PAD, E)
    arow = tl.where(st == 0, slots // TOP_K, slots) * ROWW
    w = tl.arange(0, K // 8)
    doff = arow[:, None] + ((w // 4) * 5 + w % 4)[None, :]
    soff = arow[:, None] + (_pos_group(tl.arange(0, K // 32)) * 5 + 4)[None, :]
    return doff, soff, valid[:, None]


@triton.jit
def _peek(base, offs, mask, VEC: tl.constexpr = 1):
    """One uncached, branch-free read of tagged words (the first poll; masked words read as 0)."""
    return tlx.buffer_load(base, offs, mask=mask, other=0, cache=".cv", contiguity=VEC)


@triton.jit
def _respin(w, base, offs, mask, tag, failed, ERR, MAX_SPINS: tl.constexpr, TIMEOUT: tl.constexpr,
            SMALL: tl.constexpr = False):
    """Poll tagged words (already read once into ``w``) until every masked word carries ``tag``; returns them and the
    CTA's failed flag, set when the wait gives up (MAX_SPINS polls, TIMEOUT ticks, or the error word set elsewhere).
    Skipped once ``failed`` is set. Keep ``w`` the loop's only consumer (no check before the loop): with a second use
    the compiler may issue the first read twice, in two layouts, and a wave can return words read before the CTA's
    check passed on the other read. The poll state folds ``failed`` and the late flag into the reduction of the words
    (see ``comm.poll_late``); with SMALL (fewer words than threads, so every warp reads them) it is then reduced over
    the program's warps as well (``comm.program_max``), so all warps leave the poll together."""
    n = 0
    late = failed * 2
    st = 1
    t0 = tl.to_tensor(0).to(tl.int64)
    while (st == 1) & (n < MAX_SPINS):
        st = tl.max(tl.where(mask, w.to(tl.int32) != tag, False).to(tl.int32) | late)
        if SMALL:
            st = comm.program_max(st, _NW_C)
        if st == 1:
            w = tl.load(base + offs, mask=mask, other=0, volatile=True)
            n += 1
            late, t0 = comm.poll_late(t0, n, ERR, TIMEOUT, _NW_C)
    return w, failed | (st != 0).to(tl.int32)


@triton.jit
def _fail(ERR_PTRS, code, W: tl.constexpr, TRAP: tl.constexpr):
    """Raise every rank's error word to ``code`` (1: a wait gave up, 2: invalid routing ids) and, with TRAP, trap."""
    comm.raise_err(ERR_PTRS, code, W)
    if TRAP:
        comm.trap()


@triton.jit
def _a_group_store(words, swords, rg: tl.constexpr, a_data, a_sc, K: tl.constexpr):
    """Rows 4 rg .. of the LDS A tile from their tagged words: the FP4 bytes and the packed scale bytes."""
    tlx.local_store(tlx.local_slice(a_data, [4 * rg, 0], [4, K // 2]), _unpack4((words >> 32).to(tl.int32), 4, K // 8))
    sb = ((swords >> 32) & 0xFF).to(tl.uint8)
    tlx.local_store(tlx.local_slice(a_sc, [4 * rg, 0, 0, 0], [4, K // 128, 2, 2]), tl.reshape(sb, (4, K // 128, 2, 2)))


@triton.jit
def _load_a_group(rows_ptr, ids, e, rg: tl.constexpr, st, a_data, a_sc, tag, failed, ERR, ROWW: tl.constexpr,
                  K: tl.constexpr, TOP_K: tl.constexpr, S_PAD: tl.constexpr, MAX_SPINS: tl.constexpr,
                  TIMEOUT: tl.constexpr, base, E: tl.constexpr):
    """Rows base + 4 rg .. of expert e: wait for their tagged words, then put them into rows 4 rg .. of the A tile."""
    doff, soff, valid = _a_group_ptrs(rows_ptr, ids, e, base + 4 * rg, st, ROWW, K, TOP_K, S_PAD, E)
    words = _peek(rows_ptr, doff, valid)
    swords = _peek(rows_ptr, soff, valid)
    words, failed = _respin(words, rows_ptr, doff, valid, tag, failed, ERR, MAX_SPINS, TIMEOUT)
    swords, failed = _respin(swords, rows_ptr, soff, valid, tag, failed, ERR, MAX_SPINS, TIMEOUT)
    _a_group_store(words, swords, rg, a_data, a_sc, K)
    return failed


@triton.jit
def _load_a(rows_ptr, ids, e, st, a_data, a_sc, tag, failed, ERR, ROWW: tl.constexpr, K: tl.constexpr,
            TOP_K: tl.constexpr, S_PAD: tl.constexpr, MAX_SPINS: tl.constexpr, TIMEOUT: tl.constexpr, base, count,
            E: tl.constexpr):
    for rg in tl.static_range(4):
        if base + 4 * rg < count:
            failed = _load_a_group(rows_ptr, ids, e, rg, st, a_data, a_sc, tag, failed, ERR, ROWW, K, TOP_K, S_PAD,
                                   MAX_SPINS, TIMEOUT, base, E)
    tlx.workgroup_barrier()
    return failed


@triton.jit
def _epilogue(st, acc, ids, e, nn, base, MID_PTRS, YS, tag, half, rank, drop, ebuf, K: tl.constexpr, I_R: tl.constexpr,
              C: tl.constexpr, W: tl.constexpr, ROWW: tl.constexpr, S_PAD: tl.constexpr, E: tl.constexpr,
              MIDS_FLYDSL: tl.constexpr):
    slots, valid, count = _group_slots(ids, e, base, 16, S_PAD, E)
    slot64 = slots.to(tl.int64)
    if st == 0:
        q, qs = _swiglu_mxfp4(acc, MIDS_FLYDSL)
        # The row's group (4 data words and the scale word, contiguous) as one [16, 8] store per rank: bytes 0..15
        # the FP4 values, byte 16 the scale.
        q32 = tl.reshape(tl.permute(tl.join(q, tl.zeros_like(q)), (0, 2, 1)), (16, 32))
        b = tl.arange(0, 32)[None, :]
        q32 = tl.where(b == 16, tl.broadcast_to(qs, (16, 32)), q32)
        words = _word(_pack4(q32, 16, 8), tag)  # [16, 8], words 5 .. 7 unused
        # Through LDS, so each group of 4 rows goes to all ranks in one [W, 4, 8] store: few store instructions,
        # which queue behind the next unit's weight loads.
        tlx.local_store(ebuf, words)
        tlx.workgroup_barrier()
        peers = tl.load(MID_PTRS + tl.arange(0, W)).to(tl.pointer_type(tl.int64)) + half
        k8 = tl.arange(0, 8)[None, :]
        for g in tl.static_range(4):
            if base + 4 * g < count:
                w4 = tlx.local_load(tlx.local_slice(ebuf, [4 * g, 0], [4, 8]))
                s4, v4, _ = _group_slots(ids, e, base + 4 * g, 4, S_PAD, E)
                keep = (v4 & (drop == 0))[:, None] & (k8 < 5)
                dst = s4.to(tl.int64)[:, None] * ROWW + (rank * (I_R // 32) + nn) * 5 + k8
                tl.store(peers[:, None, None] + dst[None, :, :], tl.broadcast_to(w4[None, :, :], (W, 4, 8)),
                         mask=tl.broadcast_to(keep[None, :, :], (W, 4, 8)))
    else:
        y0, y1 = tl.split(tl.reshape(tlx.require_layout(acc, _row_layout()).to(tl.bfloat16), (16, 32, 2)))
        p = (y0.to(tl.int16, bitcast=True).to(tl.int32) & 0xFFFF) | (y1.to(tl.int16, bitcast=True).to(tl.int32) << 16)
        j = tl.arange(0, 32)
        tl.store(YS + slot64[:, None] * (C // 2) + nn * 32 + j[None, :], _word(p, tag),
                 mask=valid[:, None] & (drop == 0))


@triton.jit
def _bad_ids(ids_v, S, E: tl.constexpr, S_PAD: tl.constexpr):
    """1 if a routing id is outside [0, E); the ids with out-of-range ones replaced by the padding id E."""
    sl = tl.arange(0, S_PAD)
    bad = (sl < S) & ((ids_v < 0) | (ids_v >= E))
    return tl.max(bad.to(tl.int32), 0), tl.where(bad, E, ids_v)


# T and the rank stay runtime values (no specialization on 1 or multiples of 16): every rank, and every token count
# that selects the same variant (S_PAD, the unit order, CTAs per CU), runs one binary.
@triton.jit(do_not_specialize=["T", "rank"])
def _tp_experts_kernel(X, IDS, WTS, W13, S13, W2, S2, NORM_W, OUT, XQ, YS, MID_PTRS, WORD_PTRS, EPOCH, ERR, ERR_PTRS, T,
                       rank, eps, gain, E: tl.constexpr, K: tl.constexpr, I_R: tl.constexpr, C: tl.constexpr,
                       TOP_K: tl.constexpr, TOP_K_PAD: tl.constexpr, W: tl.constexpr, S_PAD: tl.constexpr,
                       HAS_NORM_W: tl.constexpr, MAX_SPINS: tl.constexpr, TIMEOUT: tl.constexpr, TRAP: tl.constexpr,
                       FAULT: tl.constexpr, TAB: tl.constexpr, MIDS_FLYDSL: tl.constexpr, FP32_ACC: tl.constexpr,
                       ROWS2D: tl.constexpr, A_AHEAD: tl.constexpr, EPOCH_COPIES: tl.constexpr, EPOCHS: tl.constexpr):
    failed = comm.entry_failed(ERR, _NW_C)
    pid = tl.program_id(0)
    G = tl.num_programs(0)
    ROWW: tl.constexpr = K // 8 + K // 32
    NT1: tl.constexpr = I_R // 32
    NT2: tl.constexpr = C // 64
    QCH: tl.constexpr = K // 512

    tag = next_tag(tl.load(EPOCH + pid))
    # & 1, not % 2: the int32 counter wraps to negative values after 2^31 calls, where % 2 is -1.
    par = tag & 1
    S = T * TOP_K
    half = par.to(tl.int64) * (_MAX_SLOTS_C * ROWW)
    mids_own = tl.load(MID_PTRS + rank).to(tl.pointer_type(tl.int64)) + half

    # 1. The routing ids, then the first two quantization chunks' inputs, so these loads do not queue behind the
    # weights.
    sl = tl.arange(0, S_PAD)
    ids_v = tl.load(IDS + sl, mask=sl < S, other=E)
    bad, ids_v = _bad_ids(ids_v, S, E, S_PAD)
    xv = tl.load(X + (pid // QCH) * K + (pid % QCH) * 512 + tl.arange(0, 512), mask=pid < T * QCH, other=0.0)
    xv2 = tl.load(X + ((pid + G) // QCH) * K + ((pid + G) % QCH) * 512 + tl.arange(0, 512), mask=pid + G < T * QCH,
                  other=0.0)

    # 2. Routing layout, and the first unit's weights.
    ids = tlx.local_alloc((TAB * 1, ), tl.int32, 1)[0]
    n_act = _routing(ids_v, ids, E, S_PAD)
    if bad != 0:
        # Every CTA of every rank sees the same ids: all skip their waits and stores, and raise code 2 at the end.
        failed = failed | 2
    U = n_act * (NT1 + NT2)
    b_off, bsp_off = _b_offsets(K)
    st0, e0, nn0 = _decode(pid, n_act, ids, E, NT1, NT2, S_PAD)
    wb, sb, ps = _unit_bases(st0, e0, nn0, W13, S13, W2, S2, K, I_R, C)
    Bt, BS = _load_unit(wb, sb, ps, pid < U, b_off, bsp_off, K)
    tlx.amd_sched_barrier(0)

    # 3. Quantize chunks pid, pid + G, ... (512 values of row qt) into tagged words of XQ row qt.
    for qi in range(pid, T * QCH, G):
        if qi == pid + G:
            xv = xv2
        elif qi != pid:
            xv = tl.load(X + (qi // QCH) * K + (qi % QCH) * 512 + tl.arange(0, 512))
        qt = qi // QCH
        qc = qi % QCH
        q, qs = _mxfp4_quant(tl.reshape(xv.to(tl.float32), (1, 512)), 1, 512)
        xrow = XQ + qt.to(tl.int64) * ROWW
        wd = tl.arange(0, 64)
        tl.store(xrow + (qc * 16 + wd // 4) * 5 + wd % 4, _word(tl.reshape(_pack4(q, 1, 64), (64, )), tag))
        gi = tl.arange(0, 16)
        tl.store(xrow + (qc * 16 + gi) * 5 + 4, _word(tl.reshape(qs, (16, )).to(tl.int32), tag))

    # 4. Units.
    a_data = tlx.local_alloc((16, K // 2), tl.uint8, 1, layout=_a_tile_layout(K))[0]
    a_sc = tlx.local_alloc((16, K // 128, 2, 2), tl.uint8, 1)[0]
    ebuf = tlx.local_alloc((16, 8), tl.int64, 1)[0]
    n_my = tl.where(pid < U, (U - pid + G - 1) // G, 0)
    for i in range(n_my):
        u = pid + i * G
        st, e, nn = _decode(u, n_act, ids, E, NT1, NT2, S_PAD)
        count = _lds1(ids, S_PAD + 2 * E + e) - _lds1(ids, S_PAD + e)
        if st == 0:
            rows_ptr = XQ
        else:
            rows_ptr = mids_own
        wtag = tag
        if FAULT == 2:
            wtag = tag + ((u == n_act * NT1) & (rank == 0)).to(tl.int32)
        failed = _load_a(rows_ptr, ids, e, st, a_data, a_sc, wtag, failed, ERR, ROWW, K, TOP_K, S_PAD, MAX_SPINS,
                         TIMEOUT, 0, count, E)
        nu = u + G
        stn, en, nnn = _decode(nu, n_act, ids, E, NT1, NT2, S_PAD)
        nwb, nsb, nps = _unit_bases(stn, en, nnn, W13, S13, W2, S2, K, I_R, C)
        acc, NB, NBS = _unit_mma(Bt, BS, a_data, a_sc, nwb, nsb, nps, nu < U, b_off, bsp_off, K, True, A_AHEAD)
        fault_hit = 0
        if FAULT == 1:
            fault_hit = ((st == 0) & (nn == 0) & (u == 0) & (rank == 0)).to(tl.int32)
        # A CTA whose wait gave up stores no words (its consumers then give up too, instead of taking words built
        # from stale inputs).
        _epilogue(st, acc, ids, e, nn, 0, MID_PTRS, YS, tag, half, rank, fault_hit | failed, ebuf, K, I_R, C, W, ROWW,
                  S_PAD, E, MIDS_FLYDSL)
        # An expert with more than 16 slots: further 16-row blocks re-read the unit's weights (from L2 if it held).
        if count > 16:
            cur_wb, cur_sb, cur_ps = _unit_bases(st, e, nn, W13, S13, W2, S2, K, I_R, C)
            for mb in range(1, (count + 15) // 16):
                tlx.workgroup_barrier()
                if st == 0:
                    failed = _load_a(XQ, ids, e, st, a_data, a_sc, tag, failed, ERR, ROWW, K, TOP_K, S_PAD, MAX_SPINS,
                                     TIMEOUT, mb * 16, count, E)
                else:
                    failed = _load_a(mids_own, ids, e, st, a_data, a_sc, tag, failed, ERR, ROWW, K, TOP_K, S_PAD,
                                     MAX_SPINS, TIMEOUT, mb * 16, count, E)
                Bc, BSc = _load_unit(cur_wb, cur_sb, cur_ps, True, b_off, bsp_off, K)
                acc2, _, _ = _unit_mma(Bc, BSc, a_data, a_sc, cur_wb, cur_sb, cur_ps, False, b_off, bsp_off, K, False,
                                       A_AHEAD)
                _epilogue(st, acc2, ids, e, nn, mb * 16, MID_PTRS, YS, tag, half, rank, failed, ebuf, K, I_R, C, W,
                          ROWW, S_PAD, E, MIDS_FLYDSL)
        Bt = NB
        BS = NBS
        tlx.workgroup_barrier()
    # 5. Finalize: token t on the t-th CTA after the last unit's CTA, row by row in the order and the layouts of
    # moe_finalize_sharded, so the result is bit-identical to it.
    t = (pid - U % G + G) % G
    if t < T:
        k = tl.arange(0, TOP_K_PAD)
        kmask = k < TOP_K
        # The norm weight and the routing weights first: loads return in order, so issued after the polls they
        # would return only after them.
        c = tlx.require_layout(tl.arange(0, C), row_layout(C))
        if HAS_NORM_W and ROWS2D:
            nw = (tl.load(NORM_W + rank * C + tl.arange(0, C)).to(tl.float32) + gain).to(tl.bfloat16).to(tl.float32)
        elif HAS_NORM_W:
            nw = (tl.load(NORM_W + rank * C + c).to(tl.float32) + gain).to(tl.bfloat16).to(tl.float32)
        else:
            nw = tl.zeros((C, ), tl.float32)
        sw = tl.load(WTS + t * TOP_K + k, mask=kmask, other=0.0)
        WH: tl.constexpr = W * _MAX_TOKENS_C * _WORD_TOPK_C
        whalf = par.to(tl.int64) * WH
        wpeers = tl.load(WORD_PTRS + tl.arange(0, W)).to(tl.pointer_type(tl.int64)) + whalf
        wown = tl.load(WORD_PTRS + rank).to(tl.pointer_type(tl.int64)) + whalf
        c2 = tl.arange(0, C // 2)
        yoff = (t * TOP_K + k)[:, None] * (C // 2) + c2[None, :]
        yw, failed = _respin(_peek(YS, yoff, kmask[:, None]), YS, yoff, kmask[:, None], tag, failed, ERR, MAX_SPINS,
                             TIMEOUT)
        # The token's slot rows go through LDS once; each pass reads them back a row at a time.
        yp = (yw >> 32).to(tl.int32)
        ybits = tl.reshape(tl.join((yp & 0xFFFF).to(tl.int16), ((yp >> 16) & 0xFFFF).to(tl.int16)), (TOP_K_PAD * C, ))
        if ROWS2D and HAS_NORM_W:
            # Stage the rows already multiplied by the norm weight (an elementwise BF16 rounding, so the same bits as
            # ``_fin_row``'s).
            yb2 = tl.reshape(ybits, (TOP_K_PAD, C)).to(tl.bfloat16, bitcast=True).to(tl.float32)
            ybits = tl.reshape((yb2 * nw[None, :]).to(tl.bfloat16).to(tl.int16, bitcast=True), (TOP_K_PAD * C, ))
        ybuf = tlx.local_alloc((TOP_K_PAD * C, ), tl.int16, 1)[0]
        tlx.local_store(ybuf, ybits)
        tlx.workgroup_barrier()
        if ROWS2D:
            # Every slot row's sum of squares in one reduction: each row keeps row_layout's element order, so the
            # sums equal the per-row ``_sum_sq``.
            L2: tl.constexpr = _rows_layout(TOP_K_PAD, C)
            bits2 = tlx.local_load(tlx.local_reshape(ybuf, [TOP_K_PAD, C]), layout=L2)
            x2 = bits2.to(tl.bfloat16, bitcast=True).to(tl.float32)
            p2 = tl.sum(sq(x2), axis=1)
            k2 = tl.arange(0, TOP_K_PAD)
            # Back to the plain layout of ``k`` (a slice of the linear layout cannot be broadcast below).
            partial = tl.zeros((TOP_K_PAD, ), tl.float32)
            for kk in tl.static_range(TOP_K):
                partial = tl.where(k == kk, tl.sum(tl.where(k2 == kk, p2, 0.0)), partial)
        else:
            partial = tl.zeros((TOP_K_PAD, ), tl.float32)
            for kk in tl.static_range(TOP_K):
                n = _fin_row(ybuf, kk, nw, HAS_NORM_W, C)
                partial = tl.where(k == kk, _sum_sq(n, C, True), partial)
        word = _word(partial.to(tl.int32, bitcast=True), tag)
        slot_off = (rank * _MAX_TOKENS_C + t) * _WORD_TOPK_C + k
        tl.atomic_store(wpeers[:, None] + slot_off[None, :], tl.broadcast_to(word[None, :], (W, TOP_K_PAD)),
                        mask=kmask[None, :] & (failed == 0), sem="relaxed", scope="sys")
        soff = (tl.arange(0, W)[:, None] * _MAX_TOKENS_C + t) * _WORD_TOPK_C + k[None, :]
        words, failed = _respin(_peek(wown, soff, kmask[None, :]), wown, soff, kmask[None, :], tag, failed, ERR,
                                MAX_SPINS, TIMEOUT, True)
        total = tl.sum(
            tlx.require_layout((words >> 32).to(tl.int32).to(tl.float32, bitcast=True), word_layout(W, TOP_K_PAD),
                               pin=True), axis=0)
        scale = tl.rsqrt(total / (C * W) + eps)
        acc_o = tl.zeros((C, ), tl.float32)
        for kk in tl.static_range(TOP_K):
            n = _fin_row(ybuf, kk, nw, HAS_NORM_W and not ROWS2D, C)
            acc_o = _weighted_add(acc_o, n, tl.sum(tl.where(k == kk, scale, 0.0)), tl.sum(tl.where(k == kk, sw, 0.0)),
                                  FP32_ACC)
        if failed == 0:
            tl.store(OUT + t.to(tl.int64) * C + c, acc_o.to(tl.bfloat16))
    # Every counter of the workspace (the slots of a larger grid too) advances, so calls with different grids can
    # follow each other.
    for j in tl.static_range(EPOCH_COPIES):
        tl.store(EPOCH + pid + j * G, tag, mask=pid + j * G < EPOCHS)
    if failed != 0:
        # Code 2 (invalid routing) over 1 (a wait gave up). The only trap of the kernel is here, at its end.
        _fail(ERR_PTRS, 1 + ((failed >> 1) & 1), W, TRAP)


# ---- The same work as separate launches, on the existing ops' formats (the comparison chain) ----


@triton.jit
def _chain_rows(SIDS, NV, pid_m, h: tl.constexpr, T, TOP_K: tl.constexpr):
    """Rows 16 h .. of sorted block pid_m: (token, slot, valid)."""
    r = pid_m * 32 + h * 16 + tl.arange(0, 16)
    sid = tl.load(SIDS + r, mask=r < tl.load(NV), other=T)
    tok = sid & 0xFFFFFF
    valid = tok < T
    return tl.where(valid, tok, 0), tl.where(valid, tok * TOP_K + (sid >> 24), 0), valid


@triton.jit
def _stage1_kernel(XQ, XS, SIDS, SEIDS, NV, W13, S13, MIDS, MS, T, K: tl.constexpr, I_R: tl.constexpr,
                   TOP_K: tl.constexpr, MIDS_FLYDSL: tl.constexpr):
    """One stage-1 unit (sorted 32-row block, 32 gate + 32 up rows) from ``moe_mxfp4_sort_quant``'s outputs; mids
    [T * TOP_K, I_R / 2] and their scales [rows, I_R / 32] in slot order."""
    pid_m = tl.program_id(0)
    nn = tl.program_id(1)
    if pid_m * 32 >= tl.load(NV):
        return
    e = tl.load(SEIDS + pid_m)
    b_off, bsp_off = _b_offsets(K)
    wb, sb, ps = _unit_bases(0, e, nn, W13, S13, W13, S13, K, I_R, 64)
    Bt, BS = _load_unit(wb, sb, ps, True, b_off, bsp_off, K)
    a_data = tlx.local_alloc((16, K // 2), tl.uint8, 1, layout=_a_tile_layout(K))[0]
    a_sc = tlx.local_alloc((16, K // 128, 2, 2), tl.uint8, 1)[0]
    for h in tl.static_range(2):
        tok, slot, valid = _chain_rows(SIDS, NV, pid_m, h, T, TOP_K)
        if tl.max(valid.to(tl.int32), 0) > 0:
            cb = tl.arange(0, K // 2)
            tlx.local_store(
                a_data, tl.load(XQ + tok.to(tl.int64)[:, None] * (K // 2) + cb[None, :], mask=valid[:, None], other=0))
            # sort_quant's scale tiles: byte (row r, group g) of [M/32, N/8, 4, 16] uint32 words.
            r = (pid_m * 32 + h * 16 + tl.arange(0, 16))[:, None]
            g = _pos_group(tl.arange(0, K // 32))[None, :]
            word = (r // 32) * ((K // 256) * 64) + (g // 8) * 64 + (g % 4) * 16 + (r % 16)
            sc = tl.load(XS + word * 4 + (r // 16) % 2 + 2 * ((g // 4) % 2), mask=valid[:, None], other=0)
            tlx.local_store(a_sc, tl.reshape(sc, (16, K // 128, 2, 2)))
            tlx.workgroup_barrier()
            acc, _, _ = _unit_mma(Bt, BS, a_data, a_sc, wb, sb, ps, False, b_off, bsp_off, K, False)
            q, qs = _swiglu_mxfp4(acc, MIDS_FLYDSL)
            j = tl.arange(0, 16)
            tl.store(MIDS + slot.to(tl.int64)[:, None] * (I_R // 2) + nn * 16 + j[None, :], q, mask=valid[:, None])
            tl.store(MS + slot.to(tl.int64) * (I_R // 32) + nn, tl.reshape(qs, (16, )), mask=valid)
            tlx.workgroup_barrier()


@triton.jit
def _stage2_kernel(A, AS, SIDS, SEIDS, NV, W2, S2, Y, T, K: tl.constexpr, C: tl.constexpr, W: tl.constexpr,
                   TOP_K: tl.constexpr):
    """One stage-2 unit (sorted 32-row block, 64 output columns) from ``moe_mxfp4_mids_all_gather``'s views: mids
    [T * TOP_K, K / 2], scales in 32-row blocks of [W][32][K / (32 W)]; BF16 slot rows Y [T * TOP_K, C]."""
    pid_m = tl.program_id(0)
    nn = tl.program_id(1)
    if pid_m * 32 >= tl.load(NV):
        return
    e = tl.load(SEIDS + pid_m)
    b_off, bsp_off = _b_offsets(K)
    wb, sb, ps = _unit_bases(1, e, nn, W2, S2, W2, S2, K, 64, C)
    Bt, BS = _load_unit(wb, sb, ps, True, b_off, bsp_off, K)
    a_data = tlx.local_alloc((16, K // 2), tl.uint8, 1, layout=_a_tile_layout(K))[0]
    a_sc = tlx.local_alloc((16, K // 128, 2, 2), tl.uint8, 1)[0]
    SR: tl.constexpr = K // 32 // W
    for h in tl.static_range(2):
        tok, slot, valid = _chain_rows(SIDS, NV, pid_m, h, T, TOP_K)
        if tl.max(valid.to(tl.int32), 0) > 0:
            s64 = slot.to(tl.int64)[:, None]
            cb = tl.arange(0, K // 2)
            tlx.local_store(a_data, tl.load(A + s64 * (K // 2) + cb[None, :], mask=valid[:, None], other=0))
            g = _pos_group(tl.arange(0, K // 32))[None, :]
            off = (s64 // 32) * (W * 32 * SR) + (g // SR) * (32 * SR) + (s64 % 32) * SR + g % SR
            tlx.local_store(a_sc, tl.reshape(tl.load(AS + off, mask=valid[:, None], other=0), (16, K // 128, 2, 2)))
            tlx.workgroup_barrier()
            acc, _, _ = _unit_mma(Bt, BS, a_data, a_sc, wb, sb, ps, False, b_off, bsp_off, K, False)
            cc = tl.arange(0, 64)
            tl.store(Y + s64 * C + nn * 64 + cc[None, :], acc.to(tl.bfloat16), mask=valid[:, None])
            tlx.workgroup_barrier()


def prepare_tp_w13(w13: torch.Tensor, w13_scale: torch.Tensor):
    """This rank's natural stage-1 slice (uint8 [E, 2 I_R, K/2], gate rows then up rows, and E8M0 [E, 2 I_R, K/32])
    -> the kernel layout: 64-row units of 32 gate + 32 up rows, pre-shuffled, packed scales [E, K/512, 2 I_R, 16]."""
    E, two_ir, kp = w13.shape
    ir = two_ir // 2
    if ir % 32 or (2 * kp) % 512:
        raise InvalidInput("prepare_tp_w13 expects I_R a multiple of 32 and K a multiple of 512")

    def units(t):
        g, u = t[:, :ir], t[:, ir:]
        return torch.stack([g.reshape(E, ir // 32, 32, -1), u.reshape(E, ir // 32, 32, -1)], 2).reshape(E, two_ir, -1)

    return _shuffle_weights(units(w13).contiguous()), _pack_scales(units(w13_scale).contiguous())


def prepare_tp_w2(w2: torch.Tensor, w2_scale: torch.Tensor):
    """This rank's natural stage-2 slice (uint8 [E, C, I/2], E8M0 [E, C, I/32]) -> pre-shuffled, packed scales."""
    if w2.shape[1] % 64:
        raise InvalidInput("prepare_tp_w2 expects C a multiple of 64")
    return _shuffle_weights(w2.contiguous()), _pack_scales(w2_scale.contiguous())


class TpExpertsWorkspace:
    """Buffers of ``tpmoe_mxfp4`` for one process group: uncached local rows (the quantized input and the
    slot rows), uncached peer-mapped receive buffers (the mids and the sums of squares, two halves each), the per-CTA
    call counters, an uncached peer-mapped error word (``err``, int32: 1 after a wait gave up, 2 after routing ids
    outside ``[0, E)``; set on every rank). Calls must not overlap. Setup is collective."""

    def __init__(self, K: int = 4096, C: int = 512, group=None):
        import torch.distributed as dist

        self.group = group or dist.group.WORLD
        self.world = dist.get_world_size(self.group)
        self.rank = dist.get_rank(self.group)
        self.K, self.C = K, C
        self.row_words = K // 8 + K // 32
        self.device = torch.device("cuda", torch.cuda.current_device())
        self._hip = comm._hip()
        self._owned, self._opened, self._sizes = [], [], []
        self.closed = False
        try:
            self._setup(C)
        except BaseException:
            self._free()
            raise

    def _setup(self, C):
        # Every rank learns whether every other rank's allocations and mappings succeeded: a rank that raised alone
        # would leave the others waiting in the next collective.
        local = error = None
        try:
            grid_max = 4 * torch.cuda.get_device_properties(self.device).multi_processor_count
            xq = self._alloc(MAX_TOKENS * self.row_words * 8)
            ys = self._alloc(MAX_SLOTS * (C // 2) * 8)
            mids = self._alloc(2 * MAX_SLOTS * self.row_words * 8)
            words = self._alloc(2 * self.world * MAX_TOKENS * _WORD_TOPK * 8)
            errs = self._alloc(256)
            self.xq = comm._device_bytes(xq, MAX_TOKENS * self.row_words * 8, self.device).view(torch.int64)
            self.ys = comm._device_bytes(ys, MAX_SLOTS * (C // 2) * 8, self.device).view(torch.int64)
            self.epoch = torch.zeros(grid_max, dtype=torch.int32, device=self.device)
            self.err = comm._device_bytes(errs, 4, self.device).view(torch.int32)
            comm._check(self._hip.hipDeviceSynchronize(), "hipDeviceSynchronize")
            local = (self._ipc(mids), self._ipc(words), self._ipc(errs))
        except Exception as exc:
            error = exc
        handles = self._agree(local, error)
        try:
            self.mid_ptrs = self._open(mids, [h[0] for h in handles])
            self.word_ptrs = self._open(words, [h[1] for h in handles])
            self.err_ptrs = self._open(errs, [h[2] for h in handles])
            torch.cuda.synchronize(self.device)
        except Exception as exc:
            error = exc
        self._agree(True, error)

    def _agree(self, value, error):
        """Every rank's ``value``, or an error on every rank when any rank failed."""
        import torch.distributed as dist

        gathered = [None] * self.world
        dist.all_gather_object(gathered, None if error is not None else value, group=self.group)
        failed = [rank for rank, item in enumerate(gathered) if item is None]
        if failed:
            if error is not None:
                raise error
            raise RuntimeError(f"tpmoe_mxfp4_workspace: setup failed on rank(s) {failed}")
        return gathered

    def _alloc(self, nbytes):
        ptr = ctypes.c_void_p()
        comm._check(
            self._hip.hipExtMallocWithFlags(ctypes.byref(ptr), ctypes.c_size_t(nbytes),
                                            ctypes.c_uint(comm._HIP_DEVICE_MALLOC_UNCACHED)), "hipExtMallocWithFlags")
        self._owned.append(ptr.value)
        self._sizes.append((ptr.value, nbytes))
        comm._check(self._hip.hipMemset(ptr, 0, ctypes.c_size_t(nbytes)), "hipMemset")
        return ptr.value

    def _ipc(self, ptr):
        handle = comm._IpcHandle()
        comm._check(self._hip.hipIpcGetMemHandle(ctypes.byref(handle), ctypes.c_void_p(ptr)), "hipIpcGetMemHandle")
        return bytes(handle)

    def _open(self, ptr, handles):
        ptrs = []
        for peer, raw in enumerate(handles):
            if peer == self.rank:
                ptrs.append(ptr)
                continue
            mapped = ctypes.c_void_p()
            comm._check(
                self._hip.hipIpcOpenMemHandle(ctypes.byref(mapped), comm._IpcHandle.from_buffer_copy(raw),
                                              ctypes.c_uint(comm._HIP_IPC_MEM_LAZY_ENABLE_PEER_ACCESS)),
                "hipIpcOpenMemHandle")
            self._opened.append(mapped.value)
            ptrs.append(mapped.value)
        return torch.tensor(ptrs, device=self.device, dtype=torch.int64)

    def reset(self):
        """After a timeout (``err`` set): clear every buffer, counter and the error word on every rank. Collective:
        every rank's calls have finished (and a late peer's stores landed) before any rank clears."""
        import torch.distributed as dist

        if self.closed:
            raise ValueError("workspace is closed")
        torch.cuda.synchronize(self.device)
        dist.barrier(self.group)
        for ptr, nbytes in self._sizes:
            comm._check(self._hip.hipMemset(ctypes.c_void_p(ptr), 0, ctypes.c_size_t(nbytes)), "hipMemset")
        self.epoch.zero_()
        self.err.zero_()
        torch.cuda.synchronize(self.device)
        dist.barrier(self.group)

    def close(self):
        """Release the buffers (collective; a second call does nothing)."""
        import torch.distributed as dist

        if self.closed:
            return
        torch.cuda.synchronize(self.device)
        dist.barrier(self.group)
        self._free()

    def _free(self):
        for ptr in self._opened:
            self._hip.hipIpcCloseMemHandle(ctypes.c_void_p(ptr))
        for ptr in self._owned:
            self._hip.hipFree(ctypes.c_void_p(ptr))
        self._opened, self._owned, self._sizes = [], [], []
        self.closed = True


_LDS_PER_CU = 160 * 1024
_VGPRS_PER_SIMD_LANE = 512
_VGPR_GRANULE = 8
_WAVES_PER_SIMD = 8
_SIMDS_PER_CU = 4


def wave_vgprs(compiled):
    """VGPRs one wave of ``compiled`` allocates. Architectural and accumulation registers (AGPRs) share one file of 512
    per lane, the AGPRs after the 4-aligned ``accum_offset``, allocated in granules of 8. Takes the largest count the
    code object reports, so it errs on the side of fewer resident waves. Raises when the code object does not report
    ``.amdhsa_next_free_vgpr``: ``n_regs`` alone leaves out the AGPRs and would admit too many CTAs."""
    asm = compiled.asm.get("amdgcn", "") if hasattr(compiled, "asm") else ""

    def field(name):
        m = re.search(rf"\.{name}:?\s+(\d+)", asm)
        return int(m.group(1)) if m else 0

    if not re.search(r"\.amdhsa_next_free_vgpr\s+\d+", asm):
        raise RuntimeError("tpmoe_mxfp4: the code object reports no .amdhsa_next_free_vgpr, so the co-resident CTAs "
                           "cannot be bounded")
    total = max(compiled.n_regs, field("vgpr_count"), field("amdhsa_next_free_vgpr"),
                field("amdhsa_accum_offset") + field("agpr_count"))
    return triton.cdiv(max(total, 1), _VGPR_GRANULE) * _VGPR_GRANULE


def resident_ctas(compiled, num_warps, num_cus):
    """CTAs the device keeps resident at once for a compiled kernel: per CU, the LDS bound and the VGPR bound (one SIMD
    runs ``512 // wave_vgprs`` waves, at most 8; a CTA's waves spread over the 4 SIMDs)."""
    lds = compiled.metadata.shared
    by_lds = _LDS_PER_CU // lds if lds else 1 << 20
    by_vgpr = min(_VGPRS_PER_SIMD_LANE // wave_vgprs(compiled), _WAVES_PER_SIMD) * _SIMDS_PER_CU // num_warps
    return min(by_lds, by_vgpr) * num_cus


_checked = {}
_barriered = set()


def _tensor(t):
    return isinstance(t, torch.Tensor)


def _validate(x, topk_ids, topk_weights, w13, w13_scale, w2, w2_scale, workspace, norm_weight, out, max_spins, grid,
              ctas_per_cu, mids_quant, accumulate, timeout_s, gain):
    """The launch's preconditions, as InvalidInput (they hold under ``python -O`` too)."""
    name = "tpmoe_mxfp4"
    if getattr(workspace, "closed", True) or not hasattr(workspace, "mid_ptrs"):
        raise InvalidInput(f"{name} expects an open TpExpertsWorkspace")
    tensors = (x, topk_ids, topk_weights, w13, w13_scale, w2, w2_scale)
    if not all(_tensor(t) for t in tensors) or not all(t.is_contiguous() for t in tensors):
        raise InvalidInput(f"{name} expects contiguous tensors")
    if len({t.device for t in tensors}) != 1 or x.device != workspace.device:
        raise InvalidInput(f"{name} expects every tensor on the workspace's GPU")
    if x.ndim != 2 or x.dtype != torch.bfloat16 or not 1 <= x.shape[0] <= MAX_TOKENS:
        raise InvalidInput(f"{name} expects BF16 x (T, H) with 1 <= T <= {MAX_TOKENS}")
    T, H = x.shape
    if (topk_ids.ndim != 2 or topk_ids.shape[0] != T or topk_ids.dtype != torch.int32
            or not 1 <= topk_ids.shape[1] <= MAX_TOPK or topk_weights.shape != topk_ids.shape
            or topk_weights.dtype != torch.float32):
        raise InvalidInput(f"{name} expects int32 topk_ids and fp32 topk_weights (T, topk), topk <= {MAX_TOPK}")
    W = workspace.world
    C = workspace.C
    if w13.ndim != 3 or not tpmoe_mxfp4_accepts(T, H, topk_ids.shape[1], w13.shape[0], W):
        raise InvalidInput(f"{name} covers H = 4096, world 2, 4 or 8, top 1-8 of 32-256 experts (a power of two) and "
                           f"1-64 tokens; got T = {T}, H = {H}, top {topk_ids.shape[1]} of {w13.shape[0]}, world {W}")
    if (w13.ndim != 3 or w13.dtype != torch.uint8 or H != workspace.K or C * W != H or w13.shape[0] % 32
            or w13.shape[1:] != (2 * H // W, H // 2) or w2.dtype != torch.uint8 or w2.shape != (w13.shape[0], C, H // 2)
            or w13_scale.shape != (w13.shape[0], H // 512, 2 * H // W, 16) or w13_scale.dtype != torch.uint8
            or w2_scale.shape != (w13.shape[0], H // 512, C, 16) or w2_scale.dtype != torch.uint8 or C > 4096):
        raise InvalidInput(f"{name} expects weights from prepare_tp_w13 / prepare_tp_w2 for H = {workspace.K} over "
                           f"{W} ranks, with a multiple of 32 experts")
    if norm_weight is not None and (not _tensor(norm_weight) or norm_weight.shape != (H, )
                                    or norm_weight.dtype not in (torch.bfloat16, torch.float32)
                                    or not norm_weight.is_contiguous() or norm_weight.device != x.device):
        raise InvalidInput(f"{name} expects a contiguous BF16 or FP32 norm_weight of shape ({H},)")
    if norm_weight is None and gain != 0.0:
        raise InvalidInput(f"{name}: gain needs norm_weight")
    if out is not None and (not _tensor(out) or out.shape != (T, C) or out.dtype != torch.bfloat16
                            or not out.is_contiguous() or out.device != x.device):
        raise InvalidInput(f"{name} expects a contiguous BF16 out of shape ({T}, {C})")
    if mids_quant not in MIDS_QUANT or accumulate not in ACCUMULATE:
        raise InvalidInput(f"{name} expects mids_quant in {MIDS_QUANT} and accumulate in {ACCUMULATE}")
    if not 1 <= max_spins < 1 << 31 or (timeout_s is not None and not 0 < timeout_s < math.inf):
        raise InvalidInput(f"{name} expects 1 <= max_spins < 2^31 and a positive finite timeout_s or None")
    # One CTA finalizes each token: a smaller grid would leave rows unwritten.
    if (grid is not None and not T <= grid <= workspace.epoch.numel()) or ctas_per_cu not in (None, 1, 2):
        raise InvalidInput(f"{name} expects T <= grid <= {workspace.epoch.numel()} and ctas_per_cu 1 or 2")
    if any(t is not None and t.data_ptr() % 16 for t in tensors + (norm_weight, out)):
        raise InvalidInput(f"{name} expects 16-byte aligned tensors")
    if torch.is_grad_enabled() and any(getattr(t, "requires_grad", False) for t in (x, topk_weights, norm_weight, out)):
        raise UnsupportedBackward(f"{name} does not support backward")


def tpmoe_mxfp4(x, topk_ids, topk_weights, w13, w13_scale, w2, w2_scale, workspace, norm_weight=None, eps=1e-6,
                gain=0.0, out=None, max_spins=None, fault=0, grid=None, ctas_per_cu=None, mids_quant="aiter",
                accumulate="bf16", a_ahead=None, timeout_s=comm.TIMEOUT_S, trap=True):
    """One call of the block (see the module docstring); the arguments of the public ``tlx.ops`` op plus launch
    controls. ``timeout_s`` (seconds, or None) bounds every wait, counted from its 64th poll, so calls that start more
    than ``timeout_s`` apart on two ranks (a host stall) also give up; ``max_spins`` bounds the polls of a wait
    (default: 2^22 with ``timeout_s=None``, else 2^30); with ``trap`` a wait that gives up traps (every process
    aborts), else the caller checks ``workspace.err`` and calls ``workspace.reset()``. Tensors start 16-byte aligned.
    ``fault`` is a test hook: 1 drops rank 0's first stage-1 store, 2 makes rank 0's first stage-2 unit wait for a tag
    no word carries while every input exists."""
    if max_spins is None:
        max_spins = comm.max_spins(timeout_s)
    _validate(x, topk_ids, topk_weights, w13, w13_scale, w2, w2_scale, workspace, norm_weight, out, max_spins, grid,
              ctas_per_cu, mids_quant, accumulate, timeout_s, gain)
    T, H = x.shape
    topk = topk_ids.shape[1]
    E, two_ir, kp = w13.shape
    C = w2.shape[1]
    K = 2 * kp
    W = workspace.world
    if out is None:
        out = torch.empty((T, C), dtype=torch.bfloat16, device=x.device)
    num_cus = torch.cuda.get_device_properties(x.device).multi_processor_count
    if ctas_per_cu is None:
        ctas_per_cu = 1 if T <= CPC1_MAX_TOKENS else 2
    if a_ahead is None:
        a_ahead = A_AHEAD_CPC1 if ctas_per_cu == 1 else 0
    G = grid or ctas_per_cu * num_cus
    args = (x, topk_ids, topk_weights, w13, w13_scale, w2, w2_scale, norm_weight if norm_weight is not None else x, out,
            workspace.xq, workspace.ys, workspace.mid_ptrs, workspace.word_ptrs, workspace.epoch, workspace.err,
            workspace.err_ptrs, T, workspace.rank, float(eps), float(gain))
    meta = dict(E=E, K=K, I_R=two_ir // 2, C=C, TOP_K=topk, TOP_K_PAD=triton.next_power_of_2(topk), W=W,
                S_PAD=max(triton.next_power_of_2(T * topk), 64), HAS_NORM_W=norm_weight is not None,
                MAX_SPINS=max_spins, TIMEOUT=comm.timeout_ticks(timeout_s), TRAP=bool(trap), FAULT=int(fault),
                MIDS_FLYDSL=mids_quant == "flydsl", FP32_ACC=accumulate == "fp32", A_AHEAD=a_ahead, num_warps=4,
                num_stages=1, matrix_instr_nonkdim=16)
    meta["TAB"] = triton.next_power_of_2(meta["S_PAD"] + 6 * E)
    # CTA pid keeps counters pid, pid + G, ... current: every counter of the workspace, whatever the grid.
    meta["EPOCHS"] = workspace.epoch.numel()
    meta["EPOCH_COPIES"] = triton.cdiv(meta["EPOCHS"], G)
    # The slot rows' sums of squares in one reduction where a row is one wave's (C < 2048, see ``row_layout``).
    meta["ROWS2D"] = C < 2048
    # Two CTAs a CU (at most 256 VGPRs each): while one waits for its weights the other computes.
    meta["waves_per_eu"] = ctas_per_cu
    key = (x.device, G, tuple(a.data_ptr() % 16 == 0 for a in args if _tensor(a)), tuple(sorted(meta.items())))
    if key not in _checked:
        # Every CTA spins on others: a grid the device cannot hold at once would deadlock, so refuse it.
        ck = _tp_experts_kernel.warmup(*args, grid=(G, ), **meta)
        ck._init_handles()
        resident = resident_ctas(ck, 4, num_cus)
        if G > resident:
            raise InvalidInput(f"tpmoe_mxfp4: grid {G} exceeds the {resident} co-resident CTAs")
        _checked[key] = resident
    # A rank still compiling would keep the others in their bounded waits: start together (graph capture only records
    # the launch). The key holds only what is the same on every rank, and the group itself (not its id, which a later
    # group could reuse).
    bkey = (workspace.group, G, comm.meta_key(meta))
    if bkey not in _barriered:
        if not torch.cuda.is_current_stream_capturing():
            import torch.distributed as dist

            dist.barrier(workspace.group)
        _barriered.add(bkey)
    _tp_experts_kernel[(G, )](*args, **meta)
    return out


def stage1(x_fp4, sorted_scales, sorted_ids, sorted_expert_ids, num_valid, w13, w13_scale, T, topk, mids_quant="aiter"):
    """Chain stage 1 on ``moe_mxfp4_sort_quant``'s outputs -> (mids uint8 [T, topk, I_R / 2], scales uint8
    [rows, I_R / 32] in slot order, rows = T * topk rounded up to 32), quantized by the ``mids_quant`` rule."""
    assert mids_quant in MIDS_QUANT
    E, two_ir, kp = w13.shape
    ir = two_ir // 2
    rows = triton.cdiv(T * topk, 32) * 32
    mids = torch.empty((T, topk, ir // 2), dtype=torch.uint8, device=x_fp4.device)
    ms = torch.empty((rows, ir // 32), dtype=torch.uint8, device=x_fp4.device)
    blocks = min(sorted_expert_ids.numel(), T * topk)
    _stage1_kernel[(blocks, ir // 32)](x_fp4, sorted_scales, sorted_ids, sorted_expert_ids, num_valid, w13, w13_scale,
                                       mids, ms, T, K=2 * kp, I_R=ir, TOP_K=topk, MIDS_FLYDSL=mids_quant == "flydsl",
                                       num_warps=4, num_stages=1, matrix_instr_nonkdim=16)
    return mids, ms


def stage2(mids, mid_scales, sorted_ids, sorted_expert_ids, num_valid, w2, w2_scale, T, topk, world):
    """Chain stage 2 on ``moe_mxfp4_mids_all_gather``'s views -> BF16 slot rows [T * topk, C]."""
    E, C, kp = w2.shape
    y = torch.empty((T * topk, C), dtype=torch.bfloat16, device=mids.device)
    blocks = min(sorted_expert_ids.numel(), T * topk)
    _stage2_kernel[(blocks, C // 64)](mids, mid_scales, sorted_ids, sorted_expert_ids, num_valid, w2, w2_scale, y, T,
                                      K=2 * kp, C=C, W=world, TOP_K=topk, num_warps=4, num_stages=1,
                                      matrix_instr_nonkdim=16)
    return y
