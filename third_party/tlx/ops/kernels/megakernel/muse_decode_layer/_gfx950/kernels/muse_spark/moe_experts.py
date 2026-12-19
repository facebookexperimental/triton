"""The MXFP4 experts of one rank (MoE TP8: every expert's slices): slt, xq, ex1, ex2.

* slt, 1 task: the slot table. The launch's picks (``TOP_K`` a row) become a union of distinct experts, one slot
  each, and a ``[pick, row]`` table of every row's pick of each slot's expert.
* xq, :func:`xq_tasks`: the pooled rows' RMS norm and MXFP4 quantization, a K quarter and a row group a task.
* ex1, ``EX1_TASKS``: w13 products of every slot over the whole K, a 64-column block of one slot an item (items
  ``EX1_TASKS`` apart a task, two a ``BLOCK_N`` tile), then SiLU(gate) * up and its MXFP4 quantization to ``h1``.
  Up to 2 rows (``widths.ksplit``: at most 16 slots, 256 items or fewer, half of each tile empty) a CTA streams too
  few bytes at a time, and at one row half the CTAs have no item, so there ex1 splits K instead: a lane (``LANES``
  slots apart), a column block and a K quarter a task, FP32 partial sums to ``p1``; and exr sums them, then SiLU
  and the quantization to ``h1``.
* ex2, ``EX2_TASKS``: w2 products of every slot from one gather of ``h1``; BF16 outputs: at one row tagged pairs to the
  column owner's ``rr``; past one row (``widths.partials_in_rz``) zero-sentinel ``rz`` words, to the column owner at 2
  and 4 rows and to the row's owner at 8 and 16 rows (``widths.row_owner_combine``).

Covers up to 16 rows and MXFP4 experts only. Up to 8 rows (``NP <= 64`` picks) the slot table is a ballot
(:func:`_ballot_slots`) and ex2 runs every slot from one gather; past 8 rows (``widths.wide``) the slot table of 128
picks is built by compares (:func:`_wide_slots`) and ex2 gathers a lane's slots in two batches
(:func:`_ex2_tail_batch`); ex1 looks the slots up in the union as up to 8 rows. Also past 8 rows, each form with the
same values bit for bit:

* ex1's first tile's second K quarter goes straight to an LDS stash (direct-to-LDS buffer loads) with the first
  quarter's register loads, before the A operand's poll, so two quarters of a CTA's w13 (not one) stream in between
  the union and the xq rows' arrival (:func:`ex1_first`).
* h1 is slot-major: slot ``s``'s RP rows of H1_WORDS pairs are one contiguous block in row ``s // LANES``'s h1, at
  ``(s % LANES) RP H1_WORDS`` (a scalar base, :func:`_h1s_base`), with a ready hint a slot and item in ``h1f``.
  ex2's second-batch slots (past 64 distinct experts) go to the lanes in the reverse of EX1_PAIR_ORDER, so the lanes
  whose CTAs run the paired tail tiles (and end ex1 last) get them last; a lane gathers them after a pre-poll of their
  hints, only as many as it has.
* ex1 takes its row picks from a packed slot table: the union's slot table is packed once before ex1's xq wait
  (:func:`ex1_pack_union`, stored in LDS as ``[rows, picks]``), and ex1's epilogue takes an item's ``[M_DUP]`` row
  picks from it as one vector in ``L_W8``'s rows (:func:`_packed_row_picks`, a lane-local reduction) instead of 16
  scalar extractions a call and four calls a tile: no layout conversion in ex1's loop, and the scale bytes' puts use
  ``L_W8`` too. ex2 reads a register copy of the packed table (:func:`ex2_packed_union`).
* ex2's gathers store the A operand's scale bytes into LDS as bytes, through the buffer's uint8 view, not packed into
  words first (two splits and two layout conversions).
* ex2's second batch is rebalanced off the lanes of the paired tail tiles: at 65 .. 80 distinct experts U (up to 16
  second-batch slots), it skips the lanes whose CTAs run ex1's tail tiles: pair positions in EX1_PAIR_ORDER below
  K = ceil((U - 64) / 4), 8 (U - 64) CTAs, whose ex1 ends last. The other lanes, q = 7 - pair position < R = 8 - K,
  take the U - 64 slots as receiver r = (q + R - 1) mod R (q 0, the latest-starting of them, last): position j is
  slot 64 + r + R j. The first batch is unchanged.

Layouts are pinned (``glayouts.G``): ``cvt(x, L)`` re-lays out ``x`` (``pin(tlx.release_layout(x), L)``) and
``ar(n, L)`` is an ``arange`` in ``L``. ``tl.inline_asm_elementwise`` needs one shape for all of its operands, so the
slot table's asm runs over the picks a lane each, its ``RP`` table registers as ``RP`` outputs (rejoined by
``where``) and the SGPR slot count as a per-element output; and polls of several shapes are one poll each.
"""

from __future__ import annotations

import triton
import triton.experimental.gluon.language as gl
import triton.language as tl
import triton.language.extra.tlx as tlx
from triton.experimental.gluon.language.amd.cdna4 import get_mfma_scale_layout

from .. import mx, schedule
from .._tlx import barrier, lanes, shared
from ..glayouts import G, blocked, local_load, pin
from .moe_tail import CZ_ROW_WORDS, RZ_ROW_WORDS, RZ_SLOT_WORDS
from .widths import comb_in_cz, ksplit, partials_in_rz, row_owner_combine, slots_by_readiness, wide

TOP_K = tl.constexpr(8)
EXPERTS = tl.constexpr(256)
LANES = tl.constexpr(8)
INTER = tl.constexpr(512)
W13_N = tl.constexpr(1024)
BLOCK_N = tl.constexpr(128)
M_DUP = tl.constexpr(16)
KSPLIT = tl.constexpr(4)
K_SLICE = tl.constexpr(1024)
NB1 = tl.constexpr(8)  # ex1's column blocks a slot, where it splits K
NB2 = tl.constexpr(32)
EXR_LANE_TASKS = tl.constexpr(64)
EXR_PARTS = tl.constexpr(4)
# ex1 items: a 64-column block of w13 (32 intermediate values, one MXFP4 group) of one slot, over the whole K
ITEM_N = tl.constexpr(64)
NB64 = tl.constexpr(16)  # W13_N // ITEM_N
# h1 a (row, pick): INTER // 8 words of FP4 values, then a word an item for its scale byte (each item's own word)
H1_WORDS = tl.constexpr(80)
EX2_BLOCKS = tl.constexpr(1)
EX2_GATHER = tl.constexpr(8)
EX2_TAIL = tl.constexpr(2)  # slots of ex2's short second batch, just past 64 distinct experts
OWNED_OUT = tl.constexpr(512)
PRE_EPS = tl.constexpr(1e-5)
POOLED = tl.constexpr(4096)
SLT_PICKS = tl.constexpr(128)
XQ_QUARTER_WORDS = tl.constexpr(136)
EX1_TASKS = tl.constexpr(256)
H1_BF16_WORDS = tl.constexpr(256)
EX2_TASKS = tl.constexpr(256)  # LANES * NB2 // EX2_BLOCKS
SLT_WORDS = tl.constexpr(128 + 128 * 16)
XQ_GROUPS = tl.constexpr(8)  # xq row groups: one row a group up to 8 rows
REBALANCE_MAX_SLOTS = tl.constexpr(16)  # up to 16 second-batch slots (the second-batch rebalance)
# Paired tail tiles: past 8 rows, ex1 runs its tail items (>= EX1_HEAD_ITEMS: the second batch's slots) in full
# two-item tiles on P = ceil(T / 2) CTAs (T tail items, up to EX1_PAIR_MAX), not a half-empty tile on each of T CTAs;
# the CTAs ranked by EX1_PAIR_ORDER (nibble g: the position of CTA group g, 32 CTAs a group; in position order the
# groups are 1 3 4 2 6 7 0 5, the group whose ex1 starts earliest first).
EX1_HEAD_ITEMS = tl.constexpr(1024)
EX1_PAIR_MAX = tl.constexpr(512)
EX1_PAIR_ORDER = tl.constexpr(0x54721306)
# An ex2 task issues its first EX2_AHEAD slots' weights before the gather, then each slot's that many slots ahead of
# its product. More would not fit the layer's VGPR budget: the weights in flight spill.
EX2_AHEAD = tl.constexpr(2)
# Bytes past each row of an MFMA A-operand buffer in LDS: rows a power of two bytes long would put every row's
# 16 bytes of a dot-operand load in the same banks.
A_PAD = tl.constexpr(16)
WORLD = tl.constexpr(8)
PEERS = ("rr", )
FIXED = ()


# ---------------------------------------------------------------------------------------------------- host side
def regions(rows):
    """The mailbox regions of the expert stages, per row (``p1``, ex1's partial sums, where it splits K)."""
    k = int(TOP_K)
    p1 = (("p1", k * int(NB1) * int(KSPLIT) * int(BLOCK_N)), ) if ksplit(rows) else ()
    return (
        ("slt", int(SLT_WORDS) // 2),
        ("sltf", 1),
        ("xq", int(KSPLIT) * int(XQ_QUARTER_WORDS) // 2),
        ("xqf", int(KSPLIT) * int(XQ_GROUPS)),
    ) + p1 + (
        ("h1", k * max(int(H1_WORDS), int(H1_BF16_WORDS))),
        ("rr", int(WORLD) * k * int(OWNED_OUT) // 2),
    ) if not wide(rows) else (
        ("slt", int(SLT_WORDS) // 2),
        ("sltf", 1),
        ("xq", int(KSPLIT) * int(XQ_QUARTER_WORDS) // 2),
        ("xqf", int(KSPLIT) * int(XQ_GROUPS)),
        # Slot-major h1: row q's h1 holds slots LANES q .. LANES q + 7, RP rows of H1_WORDS pairs each; h1f their
        # items' hints.
        ("h1", int(LANES) * (1 << (rows - 1).bit_length()) * int(H1_WORDS)),
        ("h1f", int(LANES) * int(NB64)),
        ("rr", int(WORLD) * k * int(OWNED_OUT) // 2),
    )


def xq_tasks(rows):
    """xq tasks of a launch of ``rows`` rows: a K quarter of a group of :func:`xq_rows` rows each."""
    rp = 1 << (rows - 1).bit_length()
    return int(KSPLIT) * (rp // max(1, rp // int(XQ_GROUPS)))


def stages(bases, rows, exr_parts):
    """slt, xq, ex1 and ex2, placed by ``bases``; where ex1 splits K, exr between them (``exr_parts`` tasks a lane and
    block)."""
    from ..plan import Stage, placement
    if not ksplit(rows):
        # Past 2 rows every ex1 CTA builds the union from route itself (:func:`ex1_union`), so there
        # is no slt stage: no route -> slt -> ex1 hop, no slot-table stores and reloads.
        slt, xq, ex1, ex2 = placement(bases, ("slt", "xq", "ex1", "ex2"))
        return (
            Stage("xq", xq_tasks(rows), xq, reads=("cg", ), writes=("xq", "xqf")),
            Stage("ex1", int(EX1_TASKS), ex1, reads=("xq", "xqf", "route"),
                  writes=("h1", ) + (("h1f", ) if wide(rows) else ())),
            Stage("ex2", int(EX2_TASKS), ex2, reads=("route", "h1") + (("h1f", ) if wide(rows) else ()),
                  writes=("rr", "rz")),
        )
    if exr_parts not in (1, 2, int(EXR_PARTS)):
        raise ValueError(f"exr parts: 1, 2 or {int(EXR_PARTS)}, got {exr_parts}")
    slt, xq, ex1, exr, ex2 = placement(bases, ("slt", "xq", "ex1", "exr", "ex2"))
    return (
        Stage("slt", 1, slt, reads=("route", ), writes=("slt", "sltf")),
        Stage("xq", xq_tasks(rows), xq, reads=("cg", ), writes=("xq", "xqf")),
        Stage("ex1", int(EX1_TASKS), ex1, reads=("slt", "sltf", "xq", "xqf", "route"), writes=("p1", )),
        Stage("exr",
              int(EXR_LANE_TASKS) * exr_parts, exr, reads=("route", "p1"), writes=("h1", )),
        Stage("ex2", int(EX2_TASKS), ex2, reads=("route", "h1"), writes=("rr", "rz")),
    )


NW = 8  # num_warps of every stage (the layer's)


@triton.constexpr_function
def _b(spt, tpw, wpc, order):
    return G(
        gl.BlockedLayout([int(v) for v in spt], [int(v) for v in tpw], [int(v) for v in wpc], [int(v) for v in order]))


# The direct MXFP4 MFMA layouts: M_DUP rows, BLOCK_N columns, 8 warps along N.
_MFMA = gl.amd.AMDMFMALayout(version=4, instr_shape=[16, 16, 128], transposed=True, warps_per_cta=[1, NW])
_DOT_A = gl.DotOperandLayout(operand_index=0, parent=_MFMA, k_width=16)
_DOT_B = gl.DotOperandLayout(operand_index=1, parent=_MFMA, k_width=16)
L_MFMA = tl.constexpr(G(_MFMA))
L_DOT_A = tl.constexpr(G(_DOT_A))
L_DOT_B = tl.constexpr(G(_DOT_B))
L_A_SCALE = tl.constexpr(G(get_mfma_scale_layout(_DOT_A, [16, 4])))
L_B_SCALE = tl.constexpr(G(get_mfma_scale_layout(_DOT_B, [128, 4])))
L_MFMA_M = tl.constexpr(G(gl.SliceLayout(1, _MFMA)))
L_MFMA_N = tl.constexpr(G(gl.SliceLayout(0, _MFMA)))
L_DOT_B_K = tl.constexpr(G(gl.SliceLayout(1, _DOT_B)))
L_DOT_B_N = tl.constexpr(G(gl.SliceLayout(0, _DOT_B)))

_LANES_G = gl.BlockedLayout([1], [64], [NW], [0])
L_LANES = tl.constexpr(G(_LANES_G))
_CG = gl.BlockedLayout([1, 1, 1], [1, 1, 64], [1, 1, NW], [2, 1, 0])
L_CG = tl.constexpr(G(_CG))
L_CG_G = tl.constexpr(G(gl.SliceLayout(1, gl.SliceLayout(2, _CG))))
L_CG_Q = tl.constexpr(G(gl.SliceLayout(0, gl.SliceLayout(2, _CG))))
L_CG_J = tl.constexpr(G(gl.SliceLayout(0, gl.SliceLayout(1, _CG))))
L_CG_GJ = tl.constexpr(G(gl.SliceLayout(1, _CG)))
_PL = gl.BlockedLayout([1, 4, 2], [1, 1, 64], [NW, 1, 1], [2, 1, 0])  # exr [row, K quarter, column]
L_PL = tl.constexpr(G(_PL))
L_PL_R = tl.constexpr(G(gl.SliceLayout(1, gl.SliceLayout(2, _PL))))
L_PL_K = tl.constexpr(G(gl.SliceLayout(0, gl.SliceLayout(2, _PL))))
L_PL_N = tl.constexpr(G(gl.SliceLayout(0, gl.SliceLayout(1, _PL))))
L_PL_RN = tl.constexpr(G(gl.SliceLayout(1, _PL)))
L_XQ_SC = tl.constexpr(G(gl.BlockedLayout([1, 4], [8, 8], [NW, 1], [1, 0])))  # xq scales: a word's 4 bytes a thread
L_XQ_W = tl.constexpr(G(gl.BlockedLayout([1, 1], [1, 64], [NW, 1], [1, 0])))  # xq words: a word a thread
L_P1_PUT = tl.constexpr(G(gl.BlockedLayout([1, 1], [1, 64], [NW // 2, 2], [1, 0])))  # ex1 p1 put: a value a thread
# A pair (the split axis) in one thread.
L_PAIRS2 = tl.constexpr(G(gl.BlockedLayout([1, 2], [64, 1], [NW, 1], [1, 0])))
L_ACC2 = tl.constexpr(G(gl.BlockedLayout([1, 2], [1, 64], [NW, 1], [1, 0])))  # [M, N]: column pairs a thread
L_HALF64 = tl.constexpr(G(gl.BlockedLayout([1, 1], [1, 64], [NW, 1], [1, 0])))  # [M, 64] fp32 (lone tiles)
L_W8 = tl.constexpr(G(gl.BlockedLayout([1, 1], [8, 8], [NW, 1], [1, 0])))  # ex1's h1 words [M_DUP, 8]
L_S2 = tl.constexpr(G(gl.BlockedLayout([1, 1], [32, 2], [NW, 1], [1, 0])))  # ex1's h1 scale words [M_DUP, 2]
L_PAIRS3 = tl.constexpr(G(gl.BlockedLayout([1, 1, 2], [1, 64, 1], [NW, 1, 1], [2, 1, 0])))
L_PAIRS4 = tl.constexpr(G(gl.BlockedLayout([1, 1, 2, 2], [1, 64, 1, 1], [NW, 1, 1, 1], [3, 2, 1, 0])))
# A slot's 16 row picks in LDS (ex2, past one row): a row a wave.
L_PICKS_ROW = tl.constexpr(G(gl.BlockedLayout([1, 1], [1, 64], [NW, 1], [1, 0])))
# ex2's BF16 pair words [M_DUP, BLOCK_N // 2] as the transposed MFMA accumulator holds them: lane l of warp w
# has row l % 16 and columns 16 w + 4 (l // 16) .. + 3, i.e. pairs 8 w + 2 (l // 16) and the next. The pairs come
# from the accumulator in registers (reshape, split), with no layout conversion.
L_EP = tl.constexpr(G(gl.BlockedLayout([1, 2], [16, 4], [1, NW], [0, 1])))
# L_EP with a thread's two words split off ([M_DUP, BLOCK_N // 4, 2], the same register map), and the
# [M_DUP, BLOCK_N // 4] layout of each half: a thread's even / odd word, stored as one dwordx2 (``rz``).
_EP3 = gl.BlockedLayout([1, 1, 2], [16, 4, 1], [1, NW, 1], [2, 0, 1])
L_EP3 = tl.constexpr(G(_EP3))
# L_EP2 is SliceLayout(2, _EP3) written as the 2-D blocked layout with the same register, lane and warp bases (the
# slice drops _EP3's in-register dimension 2). The TLX layout verifier stops at its layout reconciliation iteration
# limit when the rz puts pin the slice form, past one row. #6535 fixes this; this workaround can go when #6535 lands.
L_EP2 = tl.constexpr(G(gl.BlockedLayout([1, 1], [16, 4], [1, NW], [0, 1])))
# Rows combined on their owner: ex2's [M_DUP, BLOCK_N // 4] word pairs with rows 2 w, 2 w + 1 in wave w (32 lanes a
# row), so a wave's (or a half-wave's) pairs go to one row owner.
L_ROW_OWNER = tl.constexpr(G(gl.BlockedLayout([1, 1], [2, 32], [NW, 1], [1, 0])))


@triton.constexpr_function
def _table_layout(RP):
    """``[pick, row]`` of the slot table: a pick's row picks in its lane's registers."""
    return _b([1, int(RP)], [64, 1], [NW, 1], [1, 0])


@triton.constexpr_function
def _packed_table_layout(RP):
    """The packed slot table's layout ``[128 picks, RP rows]`` (:func:`ex1_pack_union`): 16 picks a thread x 8 lanes;
    rows on lanes 8 .. 63 and the warps, as ``_sl(1, L_W8)`` holds ``M_DUP`` rows (its reduction over picks: in a
    warp, already in that layout)."""
    return _b([16, 1], [8, 8], [1, NW], [0, 1])


@triton.constexpr_function
def _packed_table_rows_layout(NP):
    """The packed slot table as ``[16 rows, NP picks]``, as its LDS copy is loaded: L_W8 with 16 picks a thread (rows
    on lanes 8 .. 63 and the warps)."""
    return _b([1, int(NP) // 8], [8, 8], [NW, 1], [1, 0])


@triton.constexpr_function
def _s2_layout(packed):
    """ex1's scale-byte puts' layout: ``L_W8``, as the words' picks, with row picks from the packed slot table
    (``packed``), else ``L_S2``."""
    return L_W8.value if packed else L_S2.value


@triton.constexpr_function
def _sl(dim, L):
    return G(gl.SliceLayout(int(dim), L.g))


@triton.constexpr_function
def _words_layout(cols):
    lanes = min(64, int(cols))
    return _b([1, 1], [64 // lanes, lanes], [NW, 1], [1, 0])


@triton.constexpr_function
def _downcast_layout(block_m, block_n):
    """The layout the FP4 downcast takes: up to 16 consecutive values a thread."""
    block_m, block_n = int(block_m), int(block_n)
    per_thread = min(16, block_n)
    lanes_n = max(1, min(8, block_n // per_thread))
    lanes_m = 64 // lanes_n
    warps_m = max(1, min(NW, block_m // lanes_m))
    return _b([1, per_thread], [lanes_m, lanes_n], [warps_m, NW // warps_m], [1, 0])


@triton.constexpr_function
def _half_layout(block_m, block_n):
    """The downcast's result layout: the downcast layout with half the values a thread (two a byte)."""
    L = _downcast_layout(block_m, block_n).g
    return _b([1, L.size_per_thread[1] // 2], L.threads_per_warp, L.warps_per_cta, L.order)


@triton.constexpr_function
def _l3(RP):
    return _b([1, 1, int(RP)], [1, 64, 1], [NW, 1, 1], [2, 1, 0])


@triton.constexpr_function
def _next_pow2(n):
    n = int(n)  # not triton.next_power_of_2: SGLang replaces it with a plain function (see _tlx.next_pow2)
    return 1 << (n - 1).bit_length() if n > 0 else 0


@triton.constexpr_function
def _cmin(a, b):
    return min(int(a), int(b))


@triton.constexpr_function
def _ex2_ahead(S):
    """ex2's slots of weights in flight ahead of the products: max(2, min(S, EX2_AHEAD)), 1 at S = 1."""
    S = int(S)
    return max(2, min(S, int(EX2_AHEAD))) if S > 1 else 1


@triton.constexpr_function
def xq_rows(rows):
    """Rows of an xq row group in a launch of ``rows`` rows."""
    rp = 1 << (int(rows) - 1).bit_length()
    return max(1, rp // int(XQ_GROUPS))


@triton.jit
def cvt(x, L: tl.constexpr):
    """``x`` re-laid out to ``L``."""
    return pin(tlx.release_layout(x), L)


@triton.jit
def ar(N: tl.constexpr, L: tl.constexpr):
    """``arange(0, N)`` in layout ``L``."""
    return pin(tl.arange(0, N), L)


# ---------------------------------------------------------------------------------------------------- slot table
@triton.constexpr_function
def _slots_asm_text(RP):
    """The slot table's asm, in the operand numbering of ``inline_asm_elementwise(pack=1)``: owner, slot, count
    (SGPR), table (RP), lane, row, seen, hit, t, sq (SGPR); input ident.

    Lane ``p`` holds pick ``p``'s expert id. It owns a slot unless an earlier row picked the same expert; ``slot`` is
    its index among the owners (a prefix count of the owners' ballot), ``count`` the number of slots, and ``table[r]``
    the pick in row ``r`` of the lane's expert (-1: none)."""
    RP = int(RP)
    owner, slot, count = "$0", "$1", "$2"
    table = [f"${3 + r}" for r in range(RP)]
    lane, row, seen, hit, t = (f"${3 + RP + i}" for i in range(5))
    sq = f"${8 + RP}"
    ident = f"${9 + RP}"
    NP = RP * 8
    a = [
        # Five independent VALUs precede the first input lane read.
        f"v_mbcnt_lo_u32_b32 {lane}, -1, 0",
        f"v_mbcnt_hi_u32_b32 {lane}, -1, {lane}",
        f"v_and_b32 {lane}, {NP - 1}, {lane}",
        f"v_lshrrev_b32 {row}, 3, {lane}",
        f"v_mov_b32 {seen}, 0",
    ]
    # A VALU reads an SGPR that a VALU (v_readlane) wrote only 2 wait states later: pick q + 1's id is read right
    # after pick q's compare, and its two v_cndmask pass before the next compare.
    a += [f"v_readlane_b32 {sq}, {ident}, 0"]
    a += [f"v_mov_b32 {x}, -1" for x in table]
    for r in range(RP):
        a += [f"v_mov_b32 {hit}, 0"]
        for k in range(8):
            q = r * 8 + k
            a += [f"v_cmp_eq_u32_e32 vcc, {sq}, {ident}"]
            if q + 1 < NP:
                a += [f"v_readlane_b32 {sq}, {ident}, {q + 1}"]
            a += [
                f"v_cndmask_b32_e64 {table[r]}, {table[r]}, {k}, vcc",
                f"v_cndmask_b32_e64 {hit}, {hit}, 1, vcc",
            ]
        a += [
            f"v_cmp_lt_u32_e32 vcc, {r}, {row}",
            f"v_or_b32 {t}, {seen}, {hit}",
            f"v_cndmask_b32_e32 {seen}, {seen}, {t}, vcc",
        ]
    a += [f"v_sub_u32 {owner}, 1, {seen}", f"v_cmp_ne_u32_e32 vcc, 0, {owner}"]
    if NP == 64:
        a += [
            # CDNA4 ISA Table 11: VALU VCC -> mbcnt constant; s_bcnt fills state 2.
            "s_nop 0",
            f"s_bcnt1_i32_b64 {count}, vcc",
            f"v_mbcnt_lo_u32_b32 {slot}, vcc_lo, 0",
            f"v_mbcnt_hi_u32_b32 {slot}, vcc_hi, {slot}",
        ]
    else:
        a += [
            # VALU -> SALU is interlocked; later VALUs read SALU-written VCC.
            f"s_and_b32 vcc_lo, vcc_lo, {(1 << NP) - 1:#x}",
            f"s_bcnt1_i32_b32 {count}, vcc_lo",
            f"v_bfm_b32 {t}, {lane}, 0",
            f"v_and_b32 {t}, vcc_lo, {t}",
            f"v_bcnt_u32_b32 {slot}, {t}, 0",
        ]
    return "\n".join(a)


@triton.constexpr_function
def _slots_constraints(RP):
    return ",".join(["=&v", "=&v", "=&s"] + ["=&v"] * int(RP) + ["=&v"] * 5 + ["=&s"] + ["v"]) + ",~{vcc},~{scc}"


@triton.constexpr_function
def _slots_dtypes(RP):
    return (tl.int32, ) * (9 + int(RP))


@triton.jit
def _ballot_slots(ids, RP: tl.constexpr):
    """The slot table of ``ids``, a pick a lane (up to 64 picks): ``(ids, owner, slot, count, table)``."""
    NP: tl.constexpr = ids.shape[0]
    ids = pin(ids, L_LANES)
    out = tl.inline_asm_elementwise(_slots_asm_text(RP), _slots_constraints(RP), [ids], dtype=_slots_dtypes(RP),
                                    is_pure=True, pack=1)
    owner = pin(out[0], L_LANES)
    slot = pin(out[1], L_LANES)
    count = tl.max(pin(out[2], L_LANES), axis=0)
    TL: tl.constexpr = _table_layout(RP)
    col = ar(RP, _sl(0, TL))[None, :]
    table = pin(tl.full([NP, RP], -1, tl.int32), TL)
    for r in tl.static_range(RP):
        table = pin(tl.where(col == r, cvt(out[3 + r], _sl(1, TL))[:, None], table), TL)
    return ids, owner, slot, count, table


# [pick p, row r, pick k of row r] of the slot table past 64 picks (16 rows): the picks over 4 lanes and the 8 waves,
# the rows over 16 lanes, a row's 8 picks in a thread.
@triton.constexpr_function
def _wide_l3(RP):
    return _b([1, 1, 8], [64 // int(RP), int(RP), 1], [NW, 1, 1], [2, 1, 0])


# [pick p, pick q] for the slots' prefix count past 64 picks.
L_WIDE_PQ = tl.constexpr(G(gl.BlockedLayout([1, 8], [8, 8], [NW, 1], [1, 0])))


@triton.jit
def _wide_slots(ids, RP: tl.constexpr):
    """The slot table past 64 picks (16 rows of 8 picks), by compares of every pick
    with every pick instead of wave ballots: ``table[p, r]`` is row ``r``'s pick (``k`` of 8) of pick ``p``'s expert,
    or -1; a pick owns its expert unless an earlier row picked it; its slot counts the owner picks below it; ``count``
    all owner picks. Returns the same ``(ids, owner, slot, count, table)`` as :func:`_ballot_slots`."""
    NP: tl.constexpr = ids.shape[0]
    ids = pin(ids, L_LANES)  # as _ballot_slots: owner / slot are in L_LANES, and _slot_expert selects ids by them
    L3: tl.constexpr = _wide_l3(RP)
    SH: tl.constexpr = [NP, RP, 8]
    T2: tl.constexpr = _sl(2, L3)
    mine = pin(tl.broadcast_to(cvt(ids, _sl(1, _sl(2, L3)))[:, None, None], SH), L3)
    theirs = pin(tl.broadcast_to(tl.reshape(cvt(ids, _sl(0, _sl(2, L3))), [1, RP, 8]), SH), L3)
    k = pin(tl.broadcast_to(ar(8, _sl(0, _sl(1, L3)))[None, None, :], SH), L3)
    table = pin(tl.max(pin(tl.where(mine == theirs, k, -1), L3), axis=2), T2)  # [NP, RP]
    p2 = pin(tl.broadcast_to(ar(NP, _sl(1, T2))[:, None], [NP, RP]), T2)
    r2 = pin(tl.broadcast_to(ar(RP, _sl(0, T2))[None, :], [NP, RP]), T2)
    seen = tl.max(pin(tl.where((r2 < p2 // TOP_K) & (table >= 0), 1, 0), T2), axis=1)
    owner = cvt(1 - seen, L_LANES)
    PQ: tl.constexpr = L_WIDE_PQ
    pp = pin(tl.broadcast_to(ar(NP, _sl(1, PQ))[:, None], [NP, NP]), PQ)
    qq = pin(tl.broadcast_to(ar(NP, _sl(0, PQ))[None, :], [NP, NP]), PQ)
    oq = pin(tl.broadcast_to(cvt(owner, _sl(0, PQ))[None, :], [NP, NP]), PQ)
    slot = cvt(tl.sum(pin(tl.where(qq < pp, oq, 0), PQ), axis=1), L_LANES)
    count = tl.sum(owner, axis=0)
    return ids, owner, slot, count, cvt(table, _table_layout(RP))


@triton.jit
def _slot_union(mb):
    """The union of the launch's picks from ``route`` (polled): ``(ids, owner, slot, count, table)``, by
    :func:`_ballot_slots` up to 64 picks (8 rows) and :func:`_wide_slots` past them (up to 16 rows)."""
    R: tl.constexpr = schedule.rows(mb.plan)
    RP: tl.constexpr = _next_pow2(R)
    NP: tl.constexpr = RP * TOP_K
    tl.static_assert(NP <= 128, "the slot table covers up to 16 rows")
    pk = ar(NP, L_LANES)
    row_at = mb.row_offset(tl.minimum(pk // TOP_K, R - 1))
    ids = mb.poll_pinned("route", row_at + (pk % TOP_K), L_LANES)
    if not wide(R):
        return _ballot_slots(ids, RP)
    else:
        return _wide_slots(ids, RP)


@triton.jit
def ex1_union(mb):
    """The union ex1 and ex2 use past 2 rows: built by the CTA itself from ``route``
    (:func:`_slot_union`, the slt stage's own computation, so the same integers), instead of polling the slt stage's
    flag and loading its words and table."""
    return _slot_union(mb)


@triton.jit
def slot_table_stage(mb):
    """The slot table: polls every row's picks (``route``), builds the union of their experts (:func:`_ballot_slots`
    up to 64 picks, 8 rows; :func:`_wide_slots` past them, up to 16 rows) and publishes a word a pick
    (``id | slot << 8 | owner << 15 | count << 16``) and the ``[pick, row]`` table in ``slt``, then the ``sltf``
    flag."""
    R: tl.constexpr = schedule.rows(mb.plan)
    RP: tl.constexpr = _next_pow2(R)
    NP: tl.constexpr = RP * TOP_K
    ids, owner, slot, count, table = _slot_union(mb)
    p = ar(NP, L_LANES)
    word = pin(ids | (slot << 8) | (owner << 15) | (count << 16), L_LANES)
    mb.store_words("slt", p, word)
    TL: tl.constexpr = _table_layout(RP)
    tp = ar(NP, _sl(1, TL))[:, None]
    tr = ar(RP, _sl(0, TL))[None, :]
    mb.store_words("slt", pin(SLT_PICKS + tp * RP + tr, TL), table)
    mb.raise_flag("sltf", 0)


@triton.jit
def union_of(polled):
    words, table = polled
    ids = words & 0xFF
    slot = (words >> 8) & 0x7F
    owner = (words >> 15) & 1
    count = tl.max(words >> 16, axis=0)
    return ids, owner, slot, count, table


@triton.jit
def _slot_expert(union, i):
    ids, owner, slot, _, _ = union
    return tl.max(tl.where((owner > 0) & (slot == i), ids, -1), axis=0)


@triton.jit
def _row_picks(union, expert, R: tl.constexpr):
    ids, owner, _, _, table = union
    RP: tl.constexpr = table.shape[1]
    TL: tl.constexpr = _table_layout(RP)
    mine = cvt(ids, _sl(1, TL))
    own = cvt(owner, _sl(1, TL))
    hit = ((own > 0) & (mine == expert))[:, None]
    row = tl.max(tl.where(hit, table, -1), axis=0)
    r = ar(RP, _sl(0, TL))
    picks = ()
    for i in tl.static_range(R):
        picks += (tl.max(tl.where(r == i, row, -1), axis=0), )
    return picks


@triton.jit
def ex1_pack_union(union):
    """The union with its slot table packed for ex1's epilogue (past 8 rows): each entry ``(pick + 1) << 16 |
    key`` (key: the pick's expert if it owns it, else 511, which matches no expert nor -1), in
    :func:`_packed_table_layout`, stored once to LDS as ``[rows, picks]``."""
    ids, owner, slot, count, table = union
    NP: tl.constexpr = table.shape[0]
    RP: tl.constexpr = table.shape[1]
    tl.static_assert(NP == 128 and RP == M_DUP, "the packed slot table: 16 rows of 8 picks")
    TW: tl.constexpr = _packed_table_layout(RP)
    key = cvt(tl.where(owner > 0, ids, 511), _sl(1, TW))
    w = pin(((cvt(table, TW) + 1) << 16) | pin(tl.broadcast_to(key[:, None], [NP, RP]), TW), TW)
    # [rows, picks] in LDS, once; every wave's stores visible before ex1's first load
    tsm = tlx.local_view(tlx.local_alloc((RP, NP), tl.int32, 1), 0)
    tlx.local_store(tsm, cvt(tl.trans(w), _packed_table_rows_layout(NP)))
    barrier()
    return ids, owner, slot, count, tsm


@triton.jit
def _rows_t(union):
    """The packed slot table ``[rows, picks]`` from LDS in :func:`_packed_table_rows_layout`."""
    tsm = union[4]
    return local_load(tsm, _packed_table_rows_layout(tsm.shape[1]))


@triton.jit
def ex2_packed_union(union):
    """After ex1's tile loop: the packed slot table from LDS into registers (``_packed_table_rows_layout``), then one
    CTA barrier; ex2 reads only this copy. So ex2 never reads the table's LDS, and no wave starts ex2's LDS writes (some
    of which reuse ex1's A operand and weight ring) while another wave is still in ex1. The copy lives from ex1's end
    into ex2's head only, not across ex1."""
    wt = _rows_t(union)
    barrier()
    return union[0], union[1], union[2], union[3], wt


@triton.jit
def _packed_row_picks(wt, expert):
    """Row ``r``'s pick of ``expert`` (-1: none) for every row ``r``, from :func:`_rows_t`'s packed slot table:
    ``[M_DUP]`` in ``_sl(1, _packed_table_rows_layout)`` (``_sl(1, L_W8)``)."""
    # wt is _rows_t's local_load, already in _packed_table_rows_layout, and these elementwise ops keep it: no pins. The
    # TLX layout verifier stops at its layout reconciliation iteration limit when they re-pin it (at 16 rows). #6535
    # fixes this; this workaround can go when #6535 lands.
    hit = (wt & 0xFFFF) == expert
    return tl.max(tl.where(hit, (wt >> 16) - 1, -1), axis=1)


# ---------------------------------------------------------------------------------------------------- MFMA
@triton.jit
def _w_offset(w_expert_off, k_pack, n_col, n_phys):
    """Byte offset of packed K ``k_pack``, column ``n_col`` in the preshuffled MXFP4 weights: 128 x 128 tiles, in a
    tile 16-column blocks of 64-byte K halves, each four 16-byte K quads of 16 columns."""
    k_in_block = k_pack % 128
    n_in_block = n_col % 128
    k_within = k_in_block % 16
    k_quad = (k_in_block // 16) % 4
    k_block = k_in_block // 64
    n_in_sub = n_in_block % 16
    n_block = n_in_block // 16
    # In int32: the caller takes a 32-bit buffer offset. Built in int64 and truncated, the offset gave byte loads;
    # built in int32, the tile loads stay 16 bytes wide.
    in_tile = n_block * 2048 + k_block * 1024 + k_quad * 256 + n_in_sub * 16 + k_within
    n_tiles = n_phys // 128
    tile_id = (k_pack // 128) * n_tiles + (n_col // 128)
    return w_expert_off + tile_id * (128 * 128) + in_tile


@triton.jit
def _s_offset(scale_expert_off, n_col, k_scale, stride_slin, stride_snb):
    """Offset of the scale of column ``n_col``, scale K ``k_scale`` in CDNA4's swizzled MXFP4 scale layout."""
    n_block = n_col // 32
    n_mix = (n_col % 16) * 4 + ((n_col % 32) // 16)
    k_lin = ((k_scale // 8).to(tl.int64) * 256 + (k_scale % 4).to(tl.int64) * 64 +
             ((k_scale % 8) // 4).to(tl.int64) * 2 + n_mix.to(tl.int64))
    return scale_expert_off + k_lin * stride_slin + n_block.to(tl.int64) * stride_snb


@triton.jit
def _load_b(w, ws, expert, stride_we, stride_se, stride_slin, stride_snb, n0, kt0, KT: tl.constexpr,
            N_PHYS: tl.constexpr, active):
    bk = ar(64, _sl(1, L_DOT_B))[:, None]
    bn = n0 + ar(BLOCK_N, _sl(0, L_DOT_B))[None, :]
    sn = n0 + ar(BLOCK_N, _sl(1, L_B_SCALE))[:, None]
    sk = ar(4, _sl(0, L_B_SCALE))[None, :]
    on = active & (expert >= 0)
    expert = tl.maximum(expert, 0)
    w_off = expert * stride_we  # int32, as in _w_offset
    s_off = expert.to(tl.int64) * stride_se
    tiles = ()
    for i in tl.static_range(KT):
        kt = kt0 + i
        boff = pin(_w_offset(w_off, kt * 64 + bk, bn, N_PHYS).to(tl.int32), L_DOT_B)
        bmask = pin(tl.broadcast_to((bk >= 0) & on, [64, BLOCK_N]), L_DOT_B)
        b = tlx.buffer_load(w, boff, mask=bmask, cache=".cg")
        soff = pin(_s_offset(s_off, sn, kt * 4 + sk, stride_slin, stride_snb).to(tl.int32), L_B_SCALE)
        smask = pin(tl.broadcast_to((sk >= 0) & on, [BLOCK_N, 4]), L_B_SCALE)
        s = tlx.buffer_load(ws, soff, mask=smask)
        tiles += ((b, s), )
    return tiles


@triton.jit
def _mma_rows(packed_smem, scale_smem, tiles, ROW0: tl.constexpr = 0):
    """MFMA rows ``ROW0 ..`` of the LDS A (one slice of the whole buffer: a slice of a slice fails to verify)."""
    acc = tl.zeros([M_DUP, BLOCK_N], tl.float32)
    for i in tl.static_range(len(tiles)):
        a = local_load(tlx.local_slice(packed_smem, [ROW0, i * 64], [M_DUP, 64]), L_DOT_A)
        a_s = local_load(tlx.local_slice(scale_smem, [ROW0, i * 4], [M_DUP, 4]), L_A_SCALE)
        acc = tl.dot_scaled(a, a_s, "e2m1", tiles[i][0], tiles[i][1], "e2m1", acc)
    return acc


# ---------------------------------------------------------------------------------------------------- xq
@triton.jit
def _words(x):
    """Bytes ``[M, 4 W]`` as little-endian int32 words ``[M, W]``."""
    M: tl.constexpr = x.shape[0]
    W: tl.constexpr = x.shape[1] // 4
    lo, hi = tl.split(tl.reshape(x.to(tl.int32), [M, W, 2, 2]))
    lo, hi = tl.split(lo | (hi << 8))
    return lo | (hi << 16)


@triton.jit
def _quantize_impl(vals):
    """MXFP4 quantization of ``vals`` (FP32, in the downcast layout): a power-of-two scale a 32-value group from its
    absolute maximum, then the FP4 downcast. Returns the packed bytes and the scale bytes."""
    BLOCK_M: tl.constexpr = vals.shape[0]
    N: tl.constexpr = vals.shape[1]
    Q: tl.constexpr = N // 32
    grouped = tl.reshape(vals, (BLOCK_M, Q, 32))
    amax = tl.max(tl.abs(grouped), axis=2)
    amax_bits = amax.to(tl.uint32, bitcast=True)
    rounded_bits = (amax_bits + 0x200000) & 0x7F800000
    exp_biased = (rounded_bits >> 23).to(tl.int32)
    scale_i = tl.minimum(tl.maximum(exp_biased - 2, 0), 254)
    scale_byte = scale_i.to(tl.uint8)
    packed = pin(_downcast_fp4(vals, scale_byte), _half_layout(BLOCK_M, N))
    return packed, scale_byte


@triton.jit
def _downcast_fp4(vals, scale_byte):
    """Pack two scaled E2M1 values per byte along the columns, one E8M0 scale byte a 32-value group."""
    return tlx.amd_scaled_downcast_fp4(vals, scale_byte, axis=1)


@triton.jit
def _quantize_tile(out):
    """:func:`_quantize_impl` of ``out`` rounded to BF16."""
    DL: tl.constexpr = _downcast_layout(out.shape[0], out.shape[1])
    return _quantize_impl(cvt(out.to(tl.bfloat16).to(tl.float32), DL))


@triton.jit
def xq_norm(got, ks, pre_gain):
    """K quarter ``ks`` of the polled ``cg`` rows ``got`` (``[G, KSPLIT, K_SLICE / 2]`` BF16 pairs): the RMS norm
    over the whole pooled row, times the pre-expert gain, FP32 ``(lo, hi)`` ``[G, K_SLICE / 2]`` in ``L_CG_GJ``."""
    G_: tl.constexpr = got.shape[0]
    q = ar(KSPLIT, L_CG_Q)[None, :, None]
    j = ar(K_SLICE // 2, L_CG_J)
    c = ks * K_SLICE + 2 * j
    # Buffer loads: Triton's coalesce pass relays out a pointer-tensor tl.load and converts it back through LDS.
    gain_lo = pin(tlx.buffer_load(pre_gain, pin(c, L_CG_J)), L_CG_J)
    gain_hi = pin(tlx.buffer_load(pre_gain, pin(c + 1, L_CG_J)), L_CG_J)
    got = pin(got, L_CG)
    lo = pin((got << 16).to(tl.float32, bitcast=True), L_CG)
    hi = pin((got & -65536).to(tl.float32, bitcast=True), L_CG)
    sq = pin(lo * lo + hi * hi, L_CG)
    inv = tl.rsqrt(tl.sum(pin(tl.sum(sq, axis=1), L_CG_GJ), axis=1) / POOLED + PRE_EPS)[:, None]
    mine = pin(tl.broadcast_to(q == ks, got.shape), L_CG)
    # Explicit broadcasts: with one row (G = 1) the implicit [1, 1] / [1, N] broadcasts make TLXFixup loop.
    inv = pin(tl.broadcast_to(inv, [G_, K_SLICE // 2]), L_CG_GJ)
    glo = pin(tl.broadcast_to(gain_lo[None, :], [G_, K_SLICE // 2]), L_CG_GJ)
    ghi = pin(tl.broadcast_to(gain_hi[None, :], [G_, K_SLICE // 2]), L_CG_GJ)
    lo = pin(pin(pin(tl.sum(pin(tl.where(mine, lo, 0.0), L_CG), axis=1), L_CG_GJ) * inv, L_CG_GJ) * glo, L_CG_GJ)
    hi = pin(pin(pin(tl.sum(pin(tl.where(mine, hi, 0.0), L_CG), axis=1), L_CG_GJ) * inv, L_CG_GJ) * ghi, L_CG_GJ)
    return lo, hi


@triton.jit
def _xq_quantize(got, ks, pre_gain):
    G_: tl.constexpr = got.shape[0]
    lo, hi = xq_norm(got, ks, pre_gain)
    x = tl.reshape(tl.join(lo, hi), [G_, K_SLICE]).to(tl.bfloat16)
    DL: tl.constexpr = _downcast_layout(G_, K_SLICE)
    packed, scales = _quantize_impl(cvt(x, DL).to(tl.float32))
    return _words(packed), _words(cvt(scales, L_XQ_SC))


@triton.jit
def _rearm_cz(mb, row0, ks, ROWS: tl.constexpr):
    """Re-arm the combine rows' zero-sentinel words: store 0 to words ``(CZ_ROW_WORDS / KSPLIT) ks ..`` of cz rows
    ``row0 .. row0 + ROWS - 1`` (``mb``: the launch's mailbox), system scope: a lane a word, the lanes past the words
    repeat the last one."""
    nw: tl.constexpr = tlx.num_warps()
    N: tl.constexpr = CZ_ROW_WORDS // KSPLIT
    M: tl.constexpr = ROWS * N if ROWS * N > 64 * nw else 64 * nw
    tl.static_assert(M % (64 * nw) == 0)
    RL: tl.constexpr = blocked([M // (64 * nw)], [64], [nw], [0])
    i = tl.minimum(ar(M, RL), ROWS * N - 1)
    mb.zs_rearm_pinned("cz", pin((row0 + i // N) * CZ_ROW_WORDS + ks * N + i % N, RL), RL)


@triton.jit
def xq_stage(mb, task, pre_gain):
    R: tl.constexpr = schedule.rows(mb.plan)
    G_: tl.constexpr = xq_rows(R)
    ks = task % KSPLIT
    grp = task // KSPLIT
    gr = ar(G_, L_CG_G)[:, None, None]
    q = ar(KSPLIT, L_CG_Q)[None, :, None]
    j = ar(K_SLICE // 2, L_CG_J)
    pair = q * (K_SLICE // 2) + j[None, None, :]
    if comb_in_cz(R, bf16_experts=False):
        # Re-arm this rank's zero-sentinel cz words of the launch (pooled pairs 512 ks .. of the group's rows) while
        # waiting for cg: raise_flag's vmcnt wait lands them before xqf, so before any rz put (ex2 runs after ex1,
        # which polls every xqf flag), so before any comb task's cz put to this rank.
        _rearm_cz(mb, grp * G_, ks, G_)
    got = mb.poll_pinned("cg", mb.row_offset(grp * G_ + gr) + pair, L_CG)
    words, scales = _xq_quantize(got, ks, pre_gain)
    words = cvt(words, L_XQ_W)
    scales = cvt(scales, L_XQ_W)
    pr = grp * G_ + ar(G_, _sl(1, L_XQ_W))[:, None]
    pw = ar(K_SLICE // 8, _sl(0, L_XQ_W))[None, :]
    mb.store_words("xq", pin(2 * mb.row_offset(pr) + ks * XQ_QUARTER_WORDS + pw, L_XQ_W), words, mask=pin(
        (pr < R) & (pw >= 0), L_XQ_W))
    sr = grp * G_ + ar(G_, _sl(1, L_XQ_W))[:, None]
    sw = ar(K_SLICE // 128, _sl(0, L_XQ_W))[None, :]
    mb.store_words("xq", pin(2 * mb.row_offset(sr) + ks * XQ_QUARTER_WORDS + K_SLICE // 8 + sw, L_XQ_W), scales,
                   mask=pin((sr < R) & (sw >= 0), L_XQ_W))
    mb.raise_flag("xqf", ks * XQ_GROUPS + grp)


# ---------------------------------------------------------------------------------------------------- ex1
@triton.jit
def ex1_poll_slt(mb):
    """The slot table (after its flag): the picks a lane, and the ``[pick, row]`` table."""
    R: tl.constexpr = schedule.rows(mb.plan)
    RP: tl.constexpr = _next_pow2(R)
    NP: tl.constexpr = RP * TOP_K
    pk = ar(NP, L_LANES)
    TL: tl.constexpr = _table_layout(RP)
    tp = ar(NP, _sl(1, TL))[:, None]
    tr = ar(RP, _sl(0, TL))[None, :]
    i = ar(2, L_LANES)
    mb.poll_pinned("sltf", i * 0, L_LANES)
    tl.debug_barrier()
    return (pin(mb.load_words("slt", pk), L_LANES), pin(mb.load_words("slt", pin(SLT_PICKS + tp * RP + tr, TL)), TL))


@triton.jit
def ex2_first_expert(mb, task2):
    """The first expert of the task's ex2 lane: slot ``lane`` (< LANES) of the union is row 0's pick ``lane``, so it
    is read from ``route`` without waiting for the slot table, and the first w2 loads need not wait behind it."""
    i = ar(2, L_LANES)
    firsts = mb.poll_pinned("route", i * 0 + task2 // (NB2 // EX2_BLOCKS), L_LANES)
    return tl.max(firsts, axis=0)


# Slots by readiness (``widths.slots_by_readiness``): at 4 and 8 rows (ex1 by items, not split K) and
# READINESS_MIN_EXPERTS .. READINESS_MAX_EXPERTS distinct experts U, ex2's lanes take their slots in the order ex1
# finishes them. There CTA t's ex1 runs items t, t + 256 as a pair and item t + 512 alone (a lone tile), on CTAs
# 0 .. 16 U - 513: the lone items are slots 32 .. U - 1, slot s on lane (s - 32) // 2's CTAs, and they end well after
# the pairs. With lane l gathering slots l, l + 8, .., lanes 0 .. U - 33 each hold a lone slot, so their one gather
# waits for the lone tiles, and the lone CTAs then run a full lane of slots after their lone tile. Instead each lone
# lane (a = ceil((U - 32) / 2) of them) gets its own two lone slots, and slots 0 .. 31 round-robin over the other
# b = 8 - a lanes, up to 8 a lane (S); the rest (b < 4) round-robin over the lone lanes after their lone slots. A
# permutation of the slots over the lanes: each slot's products are its own and comb sums by pick, so the values are
# the same bit for bit.
READINESS_MIN_EXPERTS = tl.constexpr(33)
READINESS_MAX_EXPERTS = tl.constexpr(44)  # past 44 lone lanes keep as many slots as lane-strided ones: no gain


@triton.jit
def _lane_slot(lane, k, count):
    """Slot of lane ``lane``'s ``k``-th position by readiness (scalar or tensor ``k``), -1 where it has none."""
    on = (count >= READINESS_MIN_EXPERTS) & (count <= READINESS_MAX_EXPERTS)
    a = (count - 31) // 2
    b = LANES - a
    s_lone = 32 + 2 * lane + k
    s_over = 8 * b + (k - 2) * a + lane
    v_lone = tl.where(k < 2, s_lone < count, s_over < 32)
    s_lo = tl.where(k < 2, s_lone, s_over)
    s_rest = (lane - a) + k * b
    v_rest = s_rest < tl.minimum(32, 8 * b)
    s_ready = tl.where(lane < a, s_lo, s_rest)
    v_ready = tl.where(lane < a, v_lone, v_rest)
    s_id = lane + k * LANES
    s = tl.where(on, s_ready, s_id)
    v = tl.where(on, v_ready, s_id < count)
    return tl.where(v, s, -1)


@triton.jit
def ex2_first_ready_expert(union, task2):
    """The first expert of the task's ex2 lane by readiness (its position 0), from the union."""
    return _slot_expert(union, _lane_slot(task2 // (NB2 // EX2_BLOCKS), 0, union[3]))


@triton.jit
def ex1_xq(mb):
    """The A operand of every ex1 task: the launch's MXFP4 rows over the whole K (the four xq quarters, after their
    flags), ``M_DUP`` MFMA rows (rows past ``RP`` zero) in LDS."""
    R: tl.constexpr = schedule.rows(mb.plan)
    RP: tl.constexpr = _next_pow2(R)
    NG: tl.constexpr = RP // xq_rows(R)
    if NG == XQ_GROUPS:
        # The flags polled on the scalar path, so the poll does not wait for the first weight loads ex1 issued before
        # it: a vector poll's vmcnt(0) would retire them first (vmcnt counts in issue order).
        mb.poll_flags_scalar("xqf", 0, KSPLIT * XQ_GROUPS)  # every flag, contiguous (NG == XQ_GROUPS)
    else:
        f = ar(KSPLIT * XQ_GROUPS, L_LANES)
        mb.poll_pinned("xqf", (f // XQ_GROUPS) * XQ_GROUPS + tl.minimum(f % XQ_GROUPS, NG - 1), L_LANES)
    tl.debug_barrier()
    PW: tl.constexpr = K_SLICE // 8  # packed words a quarter
    SW: tl.constexpr = K_SLICE // 128  # scale words a quarter
    PL: tl.constexpr = _words_layout(KSPLIT * PW)
    SL: tl.constexpr = _words_layout(KSPLIT * SW)
    pr1 = ar(M_DUP, _sl(1, PL))
    pc = ar(KSPLIT * PW, _sl(0, PL))
    sr1 = ar(M_DUP, _sl(1, SL))
    sc = ar(KSPLIT * SW, _sl(0, SL))
    pr = pr1[:, None]
    sr = sr1[:, None]
    # Row r's words start at word 2 row_offset(r); quarter q's at q XQ_QUARTER_WORDS, its scales past its PW words.
    p_at = pin(
        pin(2 * mb.row_offset(pr1), _sl(1, PL))[:, None] + pin(
            (pc // PW) * XQ_QUARTER_WORDS + pc % PW, _sl(0, PL))[None, :], PL)
    s_at = pin(
        pin(2 * mb.row_offset(sr1), _sl(1, SL))[:, None] + pin(
            (sc // SW) * XQ_QUARTER_WORDS + PW + sc % SW, _sl(0, SL))[None, :], SL)
    words = pin(mb.load_words("xq", p_at), PL)
    scales = pin(mb.load_words("xq", s_at), SL)
    K: tl.constexpr = KSPLIT * K_SLICE
    p_words, p_smem = _a_buffer(M_DUP, K // 2)
    s_words, s_smem = _a_buffer(M_DUP, K // 32)
    tlx.local_store(p_words, pin(tl.where(pin(tl.broadcast_to(pr < RP, [M_DUP, KSPLIT * PW]), PL), words, 0), PL))
    tlx.local_store(s_words, pin(tl.where(pin(tl.broadcast_to(sr < RP, [M_DUP, KSPLIT * SW]), SL), scales, 0), SL))
    tl.debug_barrier()
    return p_smem, s_smem


@triton.jit
def _a_buffer(ROWS: tl.constexpr, COLS: tl.constexpr):
    """An LDS A-operand buffer of ``ROWS`` rows of ``COLS`` bytes, ``A_PAD`` bytes of padding after each row: the int32
    view [ROWS, COLS / 4] to store words into and the uint8 view [ROWS, COLS] to slice dot operands from."""
    words = shared([ROWS, COLS // 4], tl.int32, mx._padded_rows([ROWS, COLS // 4], COLS // 4, A_PAD // 4))
    return words, tlx.local_reinterpret(words, tl.uint8, [ROWS, COLS], layout=mx._padded_rows([ROWS, COLS], COLS,
                                                                                              A_PAD))


@triton.jit
def _ex1_item(union, g, items):
    """Item ``g``: ``(expert, block)``, 64-column block ``block`` of w13 (``ITEM_N``: 32 intermediate values, one
    MXFP4 group) of slot ``g // NB64``'s expert; expert -1 past the launch's ``items``."""
    e = _slot_expert(union, g // NB64)
    return tl.where(g < items, e, -1), g % NB64


@triton.jit
def _load_b2(w, ws, ea, ja, eb, jb, stride_we, stride_se, stride_slin, stride_snb, kt0, KT: tl.constexpr):
    """:func:`_load_b` of a ``BLOCK_N`` tile of two items: columns ``0 .. 63`` block ``ja`` of expert ``ea``, columns
    ``64 ..`` block ``jb`` of expert ``eb`` (an expert of -1 loads nothing)."""
    bk = ar(64, _sl(1, L_DOT_B))[:, None]
    n = ar(BLOCK_N, _sl(0, L_DOT_B))
    hb = n >= ITEM_N
    e = tl.where(hb, eb, ea)
    col = pin(tl.where(hb, jb * ITEM_N + n - ITEM_N, ja * ITEM_N + n), _sl(0, L_DOT_B))[None, :]
    on = pin(e >= 0, _sl(0, L_DOT_B))[None, :]
    w_off = pin(tl.maximum(e, 0) * stride_we, _sl(0, L_DOT_B))[None, :]  # int32, as in _w_offset
    sn_ = ar(BLOCK_N, _sl(1, L_B_SCALE))
    hs = sn_ >= ITEM_N
    es = tl.where(hs, eb, ea)
    sn = pin(tl.where(hs, jb * ITEM_N + sn_ - ITEM_N, ja * ITEM_N + sn_), _sl(1, L_B_SCALE))[:, None]
    s_on = pin(es >= 0, _sl(1, L_B_SCALE))[:, None]
    s_off = pin(tl.maximum(es, 0).to(tl.int64) * stride_se, _sl(1, L_B_SCALE))[:, None]
    sk = ar(4, _sl(0, L_B_SCALE))[None, :]
    tiles = ()
    for i in tl.static_range(KT):
        kt = kt0 + i
        boff = pin(_w_offset(w_off, kt * 64 + bk, col, W13_N).to(tl.int32), L_DOT_B)
        bmask = pin((bk >= 0) & on, L_DOT_B)
        b = tlx.buffer_load(w, boff, mask=bmask, cache=".cg")
        soff = pin(_s_offset(s_off, sn, kt * 4 + sk, stride_slin, stride_snb).to(tl.int32), L_B_SCALE)
        smask = pin((sk >= 0) & s_on, L_B_SCALE)
        s = tlx.buffer_load(ws, soff, mask=smask)
        tiles += ((b, s), )
    return tiles


@triton.jit
def _mma_quarter(packed_smem, scale_smem, tiles, Q: tl.constexpr):
    """K quarter ``Q``'s products of the LDS A with ``tiles`` (its ``K_SLICE // 128`` B tiles), from zero: what one
    ex1 task of the K-split ex1 computed."""
    KT: tl.constexpr = K_SLICE // 128
    acc = tl.zeros([M_DUP, BLOCK_N], tl.float32)
    for i in tl.static_range(KT):
        a = local_load(tlx.local_slice(packed_smem, [0, (Q * KT + i) * 64], [M_DUP, 64]), L_DOT_A)
        a_s = local_load(tlx.local_slice(scale_smem, [0, (Q * KT + i) * 4], [M_DUP, 4]), L_A_SCALE)
        acc = tl.dot_scaled(a, a_s, "e2m1", tiles[i][0], tiles[i][1], "e2m1", acc)
    return acc


@triton.jit
def _ex1_picks(union, expert, R: tl.constexpr, L: tl.constexpr):
    """``[M_DUP]`` in ``L``: MFMA row ``r``'s pick of ``expert`` (rows past ``R``, and rows that did not pick it:
    -1)."""
    picks = _row_picks(union, expert, R)
    m = ar(M_DUP, L)
    k = pin(tl.full([M_DUP], -1, tl.int32), L)
    for r in tl.static_range(R):
        k = tl.where(m == r, picks[r], k)
    return k


@triton.jit
def _ex1_epilogue(mb, union, q, ea, ja, eb, jb, sa=None, sb=None):
    """The two items' K sums (the four quarters in order, from zero, as exr summed ex1's partials), SiLU(gate) * up
    and its MXFP4 quantization, put in ``h1`` of every row that picked the item's expert: its 4 words at
    ``4 block``, its scale byte at word ``INTER // 8 + block``."""
    R: tl.constexpr = schedule.rows(mb.plan)
    acc = pin(tl.zeros([M_DUP, BLOCK_N], tl.float32), L_ACC2)
    for k in tl.static_range(KSPLIT):
        acc = pin(acc + cvt(q[k], L_ACC2), L_ACC2)
    gate, up = tl.split(pin(tl.reshape(acc, [M_DUP, BLOCK_N // 2, 2]), L_PAIRS3))
    inter = gate / (1.0 + tl.exp(-gate)) * up
    packed, scales = _quantize_tile(inter)
    WPI: tl.constexpr = ITEM_N // 16  # h1 words an item (32 FP4 values)
    words = cvt(_words(packed), L_W8)  # [M_DUP, 2 WPI]: item a's words, then item b's
    LS: tl.constexpr = _s2_layout(wide(R))
    if wide(R):
        # The packed slot table from LDS (once an epilogue), each item's row picks a lane-local reduction in L_W8's
        # rows: no layout conversion
        wt = _rows_t(union)
        m4 = ar(M_DUP, _sl(1, L_W8))
        ka = pin(tl.where(m4 < R, cvt(_packed_row_picks(wt, ea), _sl(1, L_W8)), -1)[:, None], L_W8)
        kb = pin(tl.where(m4 < R, cvt(_packed_row_picks(wt, eb), _sl(1, L_W8)), -1)[:, None], L_W8)
        ka2 = ka
        kb2 = kb
    else:
        ka = pin(_ex1_picks(union, ea, R, _sl(1, L_W8))[:, None], L_W8)
        kb = pin(_ex1_picks(union, eb, R, _sl(1, L_W8))[:, None], L_W8)
    m = pin(ar(M_DUP, _sl(1, L_W8))[:, None], L_W8)
    c = pin(ar(2 * WPI, _sl(0, L_W8))[None, :], L_W8)
    hb = pin(c >= WPI, L_W8)
    k = pin(tl.where(hb, kb, ka), L_W8)
    if wide(R):
        # Slot-major h1: item a's (b's) words at its slot's block, row m, the same mask (the rows that picked it).
        # The caller passes the items' slots (item // NB64).
        ha = _h1s_base(mb, sa)
        hbb = _h1s_base(mb, sb)
        base = pin(tl.where(hb, hbb, ha), L_W8)
        at = pin(base + m * H1_WORDS + tl.where(hb, jb * WPI + c - WPI, ja * WPI + c), L_W8)
        mb.put("h1", at, words, mask=pin(k >= 0, L_W8))
    else:
        at = pin(k * H1_WORDS + tl.where(hb, jb * WPI + c - WPI, ja * WPI + c), L_W8)
        mb.put("h1", pin(pin(mb.row_offset(m), L_W8) + at, L_W8), words, mask=pin(k >= 0, L_W8))
    sc = cvt(scales.to(tl.int32), LS)  # [M_DUP, 2]: item a's scale byte, item b's
    if not wide(R):
        ka2 = pin(_ex1_picks(union, ea, R, _sl(1, LS))[:, None], LS)
        kb2 = pin(_ex1_picks(union, eb, R, _sl(1, LS))[:, None], LS)
    m2 = pin(ar(M_DUP, _sl(1, LS))[:, None], LS)
    c2 = pin(ar(2, _sl(0, LS))[None, :], LS)
    hb2 = pin(c2 > 0, LS)
    k2 = pin(tl.where(hb2, kb2, ka2), LS)
    if wide(R):
        base2 = pin(tl.where(hb2, _h1s_base(mb, sb), _h1s_base(mb, sa)), LS)
        at2 = pin(base2 + m2 * H1_WORDS + INTER // 8 + tl.where(hb2, jb, ja), LS)
        mb.put("h1", at2, sc, mask=pin(k2 >= 0, LS))
        # The items' ready hints (after their data puts; a throttle only: ex2 still polls every pair): one pair
        # an item, at h1f of its slot's row, (slot % LANES) NB64 + block; only second-batch slots (>= 64), the only
        # ones ex2 pre-polls.
        s2 = pin(tl.where(hb2, sb, sa), LS)
        e2 = pin(tl.broadcast_to(tl.where(hb2, eb, ea), [M_DUP, 2]), LS)
        hat = pin(
            tl.broadcast_to(
                mb.row_offset(tl.maximum(s2, 0) // LANES) + (tl.maximum(s2, 0) % LANES) * NB64 + tl.where(hb2, jb, ja),
                [M_DUP, 2]), LS)
        mb.put("h1f", hat, pin(tl.full([M_DUP, 2], 1, tl.int32), LS), mask=pin(
            (m2 == 0) & (e2 >= 0) & (s2 >= EX2_GATHER * LANES), LS))
    else:
        at2 = pin(k2 * H1_WORDS + INTER // 8 + tl.where(hb2, jb, ja), LS)
        mb.put("h1", pin(pin(mb.row_offset(m2), LS) + at2, LS), sc, mask=pin(k2 >= 0, LS))


@triton.jit
def _h1s_base(mb, s):
    """Pair offset (from h1's row 0) of slot ``s``'s block in the slot-major h1: row ``s // LANES``'s h1,
    ``(s % LANES) RP H1_WORDS`` in (a slot of -1: slot 0's, masked by its caller)."""
    RP: tl.constexpr = _next_pow2(schedule.rows(mb.plan))
    s0 = tl.maximum(s, 0)
    return mb.row_offset(s0 // LANES) + (s0 % LANES) * (RP * H1_WORDS)


# The stash copy's offsets: a thread's 16 K bytes of one column, lanes 4 K quads then 16 columns, warps along the
# columns: the order in which the direct-to-LDS copy writes the stash layout below (``L_DOT_B``'s lanes-columns-first
# order does not match it). ``L_DOT_B`` reads the stash back after a barrier.
L_STASH = tl.constexpr(G(gl.BlockedLayout([16, 1], [4, 16], [1, NW], [0, 1])))


@triton.constexpr_function
def _stash_layout():
    """The LDS layout of a ``[64, BLOCK_N]`` w13 quarter-tile of the stash, dense, in the order the direct-to-LDS
    copy writes it from ``L_STASH`` offsets: a thread's 16 K bytes of a column, then its lanes (4 K quads, then 16
    columns), then its warps, so each wave writes one contiguous 1 KB run."""
    k = [[1, 0], [2, 0], [4, 0], [8, 0]]
    bases = k + [[16, 0], [32, 0], [0, 1], [0, 2], [0, 4], [0, 8]]
    return tlx.shared_linear_layout_encoding(bases + [[0, 16], [0, 32], [0, 64]], [], alignment=16)


@triton.jit
def _stash_issue(ring, w, ws, ea, ja, eb, jb, stride_we, stride_se, stride_slin, stride_snb, kt0, KT: tl.constexpr):
    """:func:`_load_b2`'s tiles of K steps ``kt0 ..`` straight into ``ring`` (one buffer a K step, one commit group;
    offsets in ``L_STASH``); their scales to registers (returned, as :func:`_load_b2` loads them)."""
    bk = ar(64, _sl(1, L_STASH))[:, None]
    n = ar(BLOCK_N, _sl(0, L_STASH))
    hb = n >= ITEM_N
    e = tl.where(hb, eb, ea)
    col = pin(tl.where(hb, jb * ITEM_N + n - ITEM_N, ja * ITEM_N + n), _sl(0, L_STASH))[None, :]
    on = pin(e >= 0, _sl(0, L_STASH))[None, :]
    w_off = pin(tl.maximum(e, 0) * stride_we, _sl(0, L_STASH))[None, :]  # int32, as in _w_offset
    sn_ = ar(BLOCK_N, _sl(1, L_B_SCALE))
    hs = sn_ >= ITEM_N
    es = tl.where(hs, eb, ea)
    sn = pin(tl.where(hs, jb * ITEM_N + sn_ - ITEM_N, ja * ITEM_N + sn_), _sl(1, L_B_SCALE))[:, None]
    s_on = pin(es >= 0, _sl(1, L_B_SCALE))[:, None]
    s_off = pin(tl.maximum(es, 0).to(tl.int64) * stride_se, _sl(1, L_B_SCALE))[:, None]
    sk = ar(4, _sl(0, L_B_SCALE))[None, :]
    scales = ()
    for i in tl.static_range(KT):
        kt = kt0 + i
        boff = pin(_w_offset(w_off, kt * 64 + bk, col, W13_N).to(tl.int32), L_STASH)
        bmask = pin((bk >= 0) & on, L_STASH)
        tlx.buffer_load_to_local(tlx.local_view(ring, i), w, boff, mask=bmask, cache_modifier=".cg")
        soff = pin(_s_offset(s_off, sn, kt * 4 + sk, stride_slin, stride_snb).to(tl.int32), L_B_SCALE)
        smask = pin((sk >= 0) & s_on, L_B_SCALE)
        scales += (tlx.buffer_load(ws, soff, mask=smask), )
    tlx.async_load_commit_group()
    return scales


@triton.jit
def _stash_tiles(ring, scales):
    """The stash's tiles in ``L_DOT_B`` with their ``scales`` (after the copies' wait and a barrier)."""
    tiles = ()
    for i in tl.static_range(len(scales)):
        tiles += ((local_load(tlx.local_view(ring, i), L_DOT_B), scales[i]), )
    return tiles


@triton.jit
def _load_b2_k2(w, ws, e, j, stride_we, stride_se, stride_slin, stride_snb, kta, ktb, KT: tl.constexpr):
    """A lone item's two K quarters in one ``BLOCK_N`` tile: columns ``0 .. 63`` block ``j`` of expert ``e`` from
    K tile ``kta``, columns ``64 ..`` the same block from K tile ``ktb``. Each half is that quarter's B tile as
    :func:`_load_b2` loads it (only the K start differs), so its products are the same bit for bit."""
    bk = ar(64, _sl(1, L_DOT_B))[:, None]
    n = ar(BLOCK_N, _sl(0, L_DOT_B))
    hb = n >= ITEM_N
    col = pin(j * ITEM_N + n % ITEM_N, _sl(0, L_DOT_B))[None, :]
    kb0 = pin(tl.where(hb, ktb, kta), _sl(0, L_DOT_B))[None, :]
    w_off = tl.maximum(e, 0) * stride_we  # int32, as in _w_offset
    sn_ = ar(BLOCK_N, _sl(1, L_B_SCALE))
    sn = pin(j * ITEM_N + sn_ % ITEM_N, _sl(1, L_B_SCALE))[:, None]
    ks0 = pin(tl.where(sn_ >= ITEM_N, ktb, kta), _sl(1, L_B_SCALE))[:, None]
    s_off = tl.maximum(e, 0).to(tl.int64) * stride_se
    sk = ar(4, _sl(0, L_B_SCALE))[None, :]
    tiles = ()
    for i in tl.static_range(KT):
        boff = pin(_w_offset(w_off, (kb0 + i) * 64 + bk, col, W13_N).to(tl.int32), L_DOT_B)
        b = tlx.buffer_load(w, boff, cache=".cg")
        soff = pin(_s_offset(s_off, sn, (ks0 + i) * 4 + sk, stride_slin, stride_snb).to(tl.int32), L_B_SCALE)
        s = tlx.buffer_load(ws, soff)
        tiles += ((b, s), )
    return tiles


@triton.jit
def _upper_to_lower(acc):
    """``acc`` with its columns ``64 ..`` copied over ``0 .. 63`` (through LDS; LDS views are aligned to their
    own extent, so the move is a 64-column load and store). Columns ``64 ..`` keep their values."""
    buf = shared([M_DUP, BLOCK_N], tl.float32, mx._padded_rows([M_DUP, BLOCK_N], BLOCK_N, 4))
    tlx.local_store(buf, cvt(acc, L_ACC2))
    tl.debug_barrier()
    hi = local_load(tlx.local_slice(buf, [0, ITEM_N], [M_DUP, ITEM_N]), L_HALF64)
    tl.debug_barrier()
    tlx.local_store(tlx.local_slice(buf, [0, 0], [M_DUP, ITEM_N]), hi)
    tl.debug_barrier()
    return local_load(buf, L_ACC2)


@triton.jit
def ex1_first(task, union, w13, w13s, stride_we, stride_se, stride_slin, stride_snb, STASH: tl.constexpr = False):
    """Ex1 task ``task``'s first tile (items ``task`` and ``task + EX1_TASKS``) and its first K quarter's weights,
    issued before the A operand's poll. ``STASH`` (past 8 rows): also its second K quarter's weights,
    straight to an LDS stash (every CTA runs an ex1 task: ``EX1_TASKS`` is the grid, so :func:`ex1_stage` always drains
    it)."""
    KT: tl.constexpr = K_SLICE // 128
    items = union[3] * NB64
    ea, ja = _ex1_item(union, task, items)
    eb, jb = _ex1_item(union, task + EX1_TASKS, items)
    tiles = _load_b2(w13, w13s, ea, ja, eb, jb, stride_we, stride_se, stride_slin, stride_snb, 0, KT)
    if STASH:
        ring = tlx.local_alloc((64, BLOCK_N), tl.uint8, KT, layout=_stash_layout())
        sc = _stash_issue(ring, w13, w13s, ea, ja, eb, jb, stride_we, stride_se, stride_slin, stride_snb, KT, KT)
        # (item a's expert and block, item b's expert and block, the first quarter's tiles, the stash and its scales)
        return ea, ja, eb, jb, tiles, ring, sc
    else:
        # (item a's expert and block, item b's expert and block, the first quarter's tiles)
        return ea, ja, eb, jb, tiles


@triton.jit
def _ex1_pairing(task, items):
    """Paired tail tiles: ``(rank, P)``, the task's rank for the tail tiles and the number of tail tiles' CTAs. Up to
    EX1_PAIR_MAX tail items the tail tile of rank ``r < P`` holds items ``EX1_HEAD_ITEMS + r`` and ``+ r + P``;
    past it rank = task and P = EX1_TASKS (items ``task + 1024``, ``+ 1280``: the plain order)."""
    t = items - EX1_HEAD_ITEMS
    pair = t <= EX1_PAIR_MAX
    pos = (EX1_PAIR_ORDER >> (4 * (task // 32))) & 15
    rank = tl.where(pair, pos * 32 + task % 32, task)
    return rank, tl.where(pair, (t + 1) // 2, EX1_TASKS)


@triton.jit
def _ex1_tile(union, g, items, task, rank, P):
    """The two items of task ``task``'s tile from plain item ``g`` (``task + 2 EX1_TASKS k``): below
    EX1_HEAD_ITEMS ``g`` and ``g + EX1_TASKS``; past it the paired items (:func:`_ex1_pairing`), a rank ``>= P``
    none. Each item's products and epilogue are its own in either half of a tile, so the values are the same bit
    for bit."""
    tail = g >= EX1_HEAD_ITEMS
    ia = tl.where(tail, g - task + rank, g)
    ib = tl.where(tail, ia + P, g + EX1_TASKS)
    ok = (~tail) | (rank < P)
    ea, ja = _ex1_item(union, ia, items)
    eb, jb = _ex1_item(union, ib, items)
    return tl.where(ok, ea, -1), ja, tl.where(ok, eb, -1), jb


@triton.jit
def _ex1_tile_slots(g, task, rank, P):
    """The slots of :func:`_ex1_tile`'s two items (its ``ia``, ``ib`` over NB64), without the union (for the
    slot-major h1)."""
    tail = g >= EX1_HEAD_ITEMS
    ia = tl.where(tail, g - task + rank, g)
    ib = tl.where(tail, ia + P, g + EX1_TASKS)
    return ia // NB64, ib // NB64


@triton.jit
def ex1_stage(mb, task, a, union, first, w13, w13s, stride_we, stride_se, stride_slin, stride_snb):
    """Ex1 task ``task``: items ``task``, ``task + EX1_TASKS``, .. (:func:`_ex1_item`) two at a time in one
    ``BLOCK_N`` tile, each over the whole K in four quarters (the next quarter's weights issued before this one's
    products), then their epilogue (:func:`_ex1_epilogue`) into ``h1``. ``first``: :func:`ex1_first`. With its stash
    (past 8 rows), the first tile's second quarter comes from LDS: quarter 0's products go after quarter 2's
    issue, then quarter 1's from the stash; the products and their sum order are the same."""
    KT: tl.constexpr = K_SLICE // 128
    STASH: tl.constexpr = len(first) == 7  # ex1_first's fields, with the stash's two
    items = union[3] * NB64
    ea = first[0]
    ja = first[1]
    eb = first[2]
    jb = first[3]
    nxt = first[4]
    p_smem, s_smem = a
    if not wide(schedule.rows(mb.plan)):
        tl.static_assert(not STASH, "the stash runs past 8 rows only")
        # Two-item tiles first; a last tile of one item (a lone tile: item b past ``items``, 16 count mod 512 in
        # 1 .. 256, the CTAs t < 16 count - 512 at 33-48 distinct experts) is latency-bound with one 64-column quarter
        # in flight, so it runs below with three quarters in flight in the same registers.
        for g in range(task, items - EX1_TASKS, 2 * EX1_TASKS):
            q = ()
            for k in tl.static_range(KSPLIT):
                tiles = nxt
                if k + 1 < KSPLIT:
                    nxt = _load_b2(w13, w13s, ea, ja, eb, jb, stride_we, stride_se, stride_slin, stride_snb,
                                   (k + 1) * KT, KT)
                else:
                    na, nja = _ex1_item(union, g + 2 * EX1_TASKS, items)
                    nb, njb = _ex1_item(union, g + 3 * EX1_TASKS, items)
                    nxt = _load_b2(w13, w13s, na, nja, nb, njb, stride_we, stride_se, stride_slin, stride_snb, 0, KT)
                q += (_mma_quarter(p_smem, s_smem, tiles, k), )
            _ex1_epilogue(mb, union, q, ea, ja, eb, jb)
            ea, ja, eb, jb = na, nja, nb, njb
        if ea >= 0:
            # The lone item (eb is -1): quarter 0 is in ``nxt``; quarters 1 | 3 go out as one tile now and quarter 2
            # once quarter 0's registers are free. Each quarter's products, and the epilogue's in-order sum, are the
            # ones the two-item tile computes for item a: bit for bit.
            t13 = _load_b2_k2(w13, w13s, ea, ja, stride_we, stride_se, stride_slin, stride_snb, KT, 3 * KT, KT)
            q0 = _mma_quarter(p_smem, s_smem, nxt, 0)
            t2 = _load_b2(w13, w13s, ea, ja, eb, jb, stride_we, stride_se, stride_slin, stride_snb, 2 * KT, KT)
            q1 = _mma_quarter(p_smem, s_smem, t13, 1)
            q3 = _upper_to_lower(_mma_quarter(p_smem, s_smem, t13, 3))
            q2 = _mma_quarter(p_smem, s_smem, t2, 2)
            _ex1_epilogue(mb, union, (q0, q1, q2, q3), ea, ja, eb, jb)
    else:
        # Past 8 rows lone tiles are slower: the plain loop, with the stashed first tile.
        g0 = task
        if STASH:
            ring = first[5]
            sc = first[6]
            # The A operand's poll already drained the copies (its vmcnt(0)); the barrier makes every wave's copied
            # bytes visible to the others (``L_DOT_B`` reads other threads' copies).
            tlx.async_load_wait_group(0)
            barrier()
            if task < items:
                q = ()
                tiles = nxt
                nxt = _load_b2(w13, w13s, ea, ja, eb, jb, stride_we, stride_se, stride_slin, stride_snb, 2 * KT, KT)
                q += (_mma_quarter(p_smem, s_smem, tiles, 0), )
                q += (_mma_quarter(p_smem, s_smem, _stash_tiles(ring, sc), 1), )
                tiles = nxt
                nxt = _load_b2(w13, w13s, ea, ja, eb, jb, stride_we, stride_se, stride_slin, stride_snb, 3 * KT, KT)
                q += (_mma_quarter(p_smem, s_smem, tiles, 2), )
                tiles = nxt
                na, nja = _ex1_item(union, task + 2 * EX1_TASKS, items)
                nb, njb = _ex1_item(union, task + 3 * EX1_TASKS, items)
                nxt = _load_b2(w13, w13s, na, nja, nb, njb, stride_we, stride_se, stride_slin, stride_snb, 0, KT)
                q += (_mma_quarter(p_smem, s_smem, tiles, 3), )
                _ex1_epilogue(mb, union, q, ea, ja, eb, jb, task // NB64, (task + EX1_TASKS) // NB64)
                ea, ja, eb, jb = na, nja, nb, njb
            g0 = task + 2 * EX1_TASKS
        # Paired tail tiles: a CTA runs its tail tile iff rank < P (its plain item task + 1024 may be past items), and
        # none past the head items else; unpaired, the plain order.
        rank, P = _ex1_pairing(task, items)
        end = tl.where(
            items - EX1_HEAD_ITEMS > EX1_PAIR_MAX, items,
            tl.where(rank < P, tl.maximum(items, task + EX1_HEAD_ITEMS + 1), tl.minimum(items, EX1_HEAD_ITEMS)))
        for g in range(g0, end, 2 * EX1_TASKS):
            q = ()
            for k in tl.static_range(KSPLIT):
                tiles = nxt
                if k + 1 < KSPLIT:
                    nxt = _load_b2(w13, w13s, ea, ja, eb, jb, stride_we, stride_se, stride_slin, stride_snb,
                                   (k + 1) * KT, KT)
                else:
                    na, nja, nb, njb = _ex1_tile(union, g + 2 * EX1_TASKS, items, task, rank, P)
                    nxt = _load_b2(w13, w13s, na, nja, nb, njb, stride_we, stride_se, stride_slin, stride_snb, 0, KT)
                q += (_mma_quarter(p_smem, s_smem, tiles, k), )
            sa, sb = _ex1_tile_slots(g, task, rank, P)
            _ex1_epilogue(mb, union, q, ea, ja, eb, jb, sa, sb)
            ea, ja, eb, jb = na, nja, nb, njb


# ---------------------------------------------------------------------------------------------------- ex1, K split
# Up to 2 rows (``widths.ksplit``): ex1 a lane, a column block and a K quarter a task, partial sums to p1;
# exr sums them into h1 (in ex1's h1 layout above).
@triton.jit
def ex1k_first_experts(mb, task, task2):
    """The first expert of the task's ex1 and ex2 lanes: slot ``lane`` (< LANES) of the union is row 0's pick
    ``lane``, so it is read from ``route`` without waiting for the slot table, and the first weight loads need not
    wait behind the slot-table stage."""
    i = ar(2, L_LANES)
    first = tl.where(i == 0, task // (NB1 * KSPLIT), task2 // (NB2 // EX2_BLOCKS))
    firsts = mb.poll_pinned("route", first, L_LANES)
    e1 = tl.max(tl.where(i == 0, firsts, -1), axis=0)
    e2 = tl.max(tl.where(i == 1, firsts, -1), axis=0)
    return e1, e2


@triton.jit
def ex1k_xq(mb, task):
    """The A operand of the task's K quarter (after its row groups' flags) in LDS."""
    R: tl.constexpr = schedule.rows(mb.plan)
    RP: tl.constexpr = _next_pow2(R)
    NG: tl.constexpr = RP // xq_rows(R)
    ks = task % KSPLIT
    # On the scalar path, as in :func:`ex1_xq`: the poll does not wait for the weight loads issued before it.
    # The quarter's NG flags: wave w polls flag ks * XQ_GROUPS + w mod NG (``_sflags_asm``).
    mb.poll_flags_scalar("xqf", ks * XQ_GROUPS, NG)
    tl.debug_barrier()
    PW: tl.constexpr = K_SLICE // 8
    SW: tl.constexpr = K_SLICE // 128
    PL: tl.constexpr = _words_layout(PW)
    SL: tl.constexpr = _words_layout(SW)
    pr = ar(M_DUP, _sl(1, PL))[:, None]
    pw = ar(PW, _sl(0, PL))[None, :]
    sr = ar(M_DUP, _sl(1, SL))[:, None]
    sw = ar(SW, _sl(0, SL))[None, :]
    base = ks * XQ_QUARTER_WORDS
    words = pin(mb.load_words("xq", pin(2 * mb.row_offset(pr) + base + pw, PL)), PL)
    scales = pin(mb.load_words("xq", pin(2 * mb.row_offset(sr) + base + PW + sw, SL)), SL)
    p_words, p_smem = _a_buffer(M_DUP, K_SLICE // 2)
    s_words, s_smem = _a_buffer(M_DUP, K_SLICE // 32)
    tlx.local_store(p_words, pin(tl.where(pr < RP, words, 0), PL))
    tlx.local_store(s_words, pin(tl.where(sr < RP, scales, 0), SL))
    tl.debug_barrier()
    return p_smem, s_smem


@triton.jit
def ex1k_issue(task, active, expert, w13, w13s, stride_we, stride_se, stride_slin, stride_snb):
    blk = (task // KSPLIT) % NB1
    ks = task % KSPLIT
    return _load_b(w13, w13s, expert, stride_we, stride_se, stride_slin, stride_snb, blk * BLOCK_N,
                   ks * (K_SLICE // 128), K_SLICE // 128, W13_N, active)


@triton.jit
def _ex1k_slot(mb, task, a, tiles, union, expert):
    R: tl.constexpr = schedule.rows(mb.plan)
    blk = (task // KSPLIT) % NB1
    ks = task % KSPLIT
    p_smem, s_smem = a
    acc = _mma_rows(p_smem, s_smem, tiles)
    picks = _row_picks(union, expert, R)
    # Put from one value a thread (the layout Triton's coalesce pass gives this atomic store): from the MFMA layout
    # it converted the pointers and the mask through LDS as well as the value.
    m = ar(M_DUP, _sl(1, L_P1_PUT))
    k = pin(tl.full([M_DUP], -1, tl.int32), _sl(1, L_P1_PUT))
    for r in tl.static_range(R):
        k = tl.where(m == r, picks[r], k)
    n = pin(tl.broadcast_to(ar(BLOCK_N, _sl(0, L_P1_PUT))[None, :], [M_DUP, BLOCK_N]), L_P1_PUT)
    kk = pin(tl.broadcast_to(k[:, None], [M_DUP, BLOCK_N]), L_P1_PUT)
    mm = pin(tl.broadcast_to(m[:, None], [M_DUP, BLOCK_N]), L_P1_PUT)
    at = pin(((kk * NB1 + blk) * KSPLIT + ks) * BLOCK_N + n, L_P1_PUT)
    val = cvt(acc, L_P1_PUT).to(tl.int32, bitcast=True)
    mb.put("p1", pin(mb.row_offset(mm) + at, L_P1_PUT), val, mask=pin(kk >= 0, L_P1_PUT))


@triton.jit
def ex1k_finish(mb, task, a, tiles, expert, union, w13, w13s, stride_we, stride_se, stride_slin, stride_snb):
    """The products of the task's slots (``lane``, ``lane + LANES``, ..), each slot's weights issued one slot
    ahead."""
    lane = task // (NB1 * KSPLIT)
    count = union[3]
    following = _slot_expert(union, lane + LANES)
    more = ex1k_issue(task, True, following, w13, w13s, stride_we, stride_se, stride_slin, stride_snb)
    _ex1k_slot(mb, task, a, tiles, union, expert)
    for i in range(lane + LANES, count, LANES):
        expert = following
        tiles = more
        following = _slot_expert(union, i + LANES)
        more = ex1k_issue(task, True, following, w13, w13s, stride_we, stride_se, stride_slin, stride_snb)
        _ex1k_slot(mb, task, a, tiles, union, expert)


@triton.jit
def _slot_rows(picks, RP: tl.constexpr, R: tl.constexpr):
    """``(row, pick, routed)`` ``[RP]`` of a slot's row picks: unrouted rows repeat the first routed row and its pick
    (``routed`` masks their puts). Layout left to the compiler (integers)."""
    i = tl.arange(0, RP)
    pick = tl.full([RP], -1, tl.int32)
    first = picks[0] * 0 - 1
    first_pick = picks[0] * 0 - 1
    for r in tl.static_range(R - 1, -1, -1):
        pick = tl.where(i == r, picks[r], pick)
        first = tl.where(picks[r] >= 0, r, first)
        first_pick = tl.where(picks[r] >= 0, picks[r], first_pick)
    routed = pick >= 0
    return tl.where(routed, i, first), tl.where(routed, pick, first_pick), routed


@triton.jit
def exr_stage(mb, task, union, BF16: tl.constexpr, STAGE: tl.constexpr):
    """Exr task ``task``: for its slots, the K sums of ex1's ``p1`` partial sums, SiLU(gate) * up, and its MXFP4
    quantization, put in ``h1`` of every row that picked the slot's expert: a column block's two items' 4 words
    each at ``4 item`` and their scale bytes at words ``INTER // 8 + item`` (ex1's h1 layout)."""
    R: tl.constexpr = schedule.rows(mb.plan)
    RP: tl.constexpr = _next_pow2(R)
    PARTS: tl.constexpr = schedule.stage_tasks(mb.plan, STAGE) // EXR_LANE_TASKS
    lane = task // (NB1 * PARTS)
    blk = task // PARTS % NB1
    first = lane + LANES * (task % PARTS)
    count = union[3]
    ks = ar(KSPLIT, L_PL_K)[None, :, None]
    n = ar(BLOCK_N, L_PL_N)[None, None, :]
    for i in range(first, count, LANES * PARTS):
        expert = _slot_expert(union, i)
        picks = _row_picks(union, expert, R)
        row, pick, _ = _slot_rows(picks, RP, R)
        row = cvt(row, L_PL_R)
        pick = cvt(pick, L_PL_R)
        at = ((pick[:, None, None] * NB1 + blk) * KSPLIT + ks) * BLOCK_N + n
        row_at = mb.row_offset(row[:, None, None])
        got = mb.poll_pinned("p1", row_at + at, L_PL)
        parts = pin(got.to(tl.float32, bitcast=True), L_PL)
        acc = pin(tl.zeros([RP, BLOCK_N], tl.float32), L_PL_RN)
        for k in tl.static_range(KSPLIT):
            acc = pin(acc + pin(tl.sum(pin(tl.where(ks == k, parts, 0.0), L_PL), axis=1), L_PL_RN), L_PL_RN)
        gate, up = tl.split(tl.reshape(acc, [RP, BLOCK_N // 2, 2]))
        inter = gate / (1.0 + tl.exp(-gate)) * up
        packed, scales = _quantize_tile(inter)
        words = _words(packed)
        row, pick, routed = _slot_rows(picks, RP, R)
        w = tl.arange(0, BLOCK_N // 16)[None, :]
        mb.put("h1",
               mb.row_offset(row[:, None]) + pick[:, None] * H1_WORDS + blk * (BLOCK_N // 16) + w, words,
               mask=routed[:, None] & (w >= 0))
        lo, hi = tl.split(cvt(scales.to(tl.int32), L_PAIRS2))
        at_s = mb.row_offset(row) + pick * H1_WORDS + INTER // 8 + 2 * blk
        mb.put("h1", at_s, lo, mask=routed)
        mb.put("h1", at_s + 1, hi, mask=routed)


# ---------------------------------------------------------------------------------------------------- ex2
@triton.jit
def _ex2_loads(task, active, expert, w2, w2s, stride_we, stride_se, stride_slin, stride_snb):
    TASKS_PER_LANE: tl.constexpr = NB2 // EX2_BLOCKS
    blk0 = (task % TASKS_PER_LANE) * EX2_BLOCKS
    loads = ()
    for i in tl.static_range(EX2_BLOCKS):
        loads += (_load_b(w2, w2s, expert, stride_we, stride_se, stride_slin, stride_snb, (blk0 + i) * BLOCK_N, 0,
                          INTER // 128, POOLED, active), )
    return loads


@triton.jit
def ex2_issue(mb, task, active, expert, w2, w2s, stride_we, stride_se, stride_slin, stride_snb):
    return _ex2_loads(task, active, expert, w2, w2s, stride_we, stride_se, stride_slin, stride_snb)


@triton.jit
def _ex2_gather_lane(mb, union, lane, S: tl.constexpr, KEEP_PICKS: tl.constexpr, K0: tl.constexpr = 0,
                     BY_READINESS: tl.constexpr = False, STEP=None):
    """The A operand of the lane's ``S`` slots: their ``h1`` rows polled and stored to LDS, ``M_DUP`` MFMA rows a
    slot. With ``KEEP_PICKS`` (past one row) it also returns the slots' row picks in LDS, ``int32 [S, 16]``: row ``k``
    slot ``lane + 8 (K0 + k)``, column ``r`` row ``r``'s pick of its expert or -1. ``K0``: the first slot is the
    lane's ``K0``-th (past 8 rows, the second batch's ``S``)."""
    R: tl.constexpr = schedule.rows(mb.plan)
    RP: tl.constexpr = _next_pow2(R)
    ids, owner, slot, count, table = union
    if wide(R):
        table = (tl.trans(table) >> 16) - 1  # ex2_packed_union's register copy ([rows, picks]): its pick
    L3: tl.constexpr = _l3(RP)
    PLs: tl.constexpr = _sl(0, _sl(2, L3))
    NP: tl.constexpr = table.shape[0]
    # Explicit broadcasts throughout: with one row every extent but the picks' is 1, and TLXFixup loops on the
    # implicit [1, ...] broadcasts.
    SH: tl.constexpr = [S, NP, RP]
    j = ar(S, _sl(1, _sl(2, L3)))[:, None, None]
    if BY_READINESS:
        # The lane's positions by readiness; a position without a slot polls its position 0 (always a slot).
        want = pin(tl.broadcast_to(_lane_slot(lane, K0 + j, count), SH), L3)
        want = pin(tl.where(want >= 0, want, _lane_slot(lane, 0, count)), L3)
    else:
        want = pin(tl.broadcast_to(_p2(lane, K0 + j, K0, STEP), SH), L3)
        want = pin(tl.where(want < count, want, lane), L3)
    # Owner and slot as one value, the slot of an owner pick, else -1 (``want`` >= 0 never matches it): one union
    # layout conversion less, and the hit is one compare. The same picks.
    meta = pin(tl.broadcast_to(cvt(tl.where(owner > 0, slot, -1), PLs)[None, :, None], SH), L3)
    t3 = pin(tl.broadcast_to(cvt(table, _sl(0, L3))[None, :, :], SH), L3)
    hit = pin(meta == want, L3)
    TP: tl.constexpr = _sl(1, L3)
    picks = pin(tl.max(pin(tl.where(hit, t3, -1), L3), axis=1), TP)  # [S, RP]
    if KEEP_PICKS:
        picks_smem = tlx.local_view(tlx.local_alloc((S, M_DUP), tl.int32, 1), 0)
        ks = pin(tl.broadcast_to(ar(S, _sl(1, TP))[:, None], [S, RP]), TP)
        if BY_READINESS:
            valid = pin(_lane_slot(lane, K0 + ks, count) >= 0, TP)
        else:
            valid = pin(_p2(lane, K0 + ks, K0, STEP) < count, TP)
        tlx.local_store(tlx.local_slice(picks_smem, [0, 0], [S, RP]), pin(tl.where(valid, picks, -1), TP))
        # MFMA rows past the launch's rows: no pick, in power-of-two blocks [RP, 2 RP), [2 RP, 4 RP), ..
        for k in tl.static_range(4):
            if (RP << k) < M_DUP:
                tlx.local_store(tlx.local_slice(picks_smem, [0, RP << k], [S, RP << k]),
                                pin(tl.full([S, RP << k], -1, tl.int32), L_PICKS_ROW))
    r = pin(tl.broadcast_to(ar(RP, _sl(0, TP))[None, :], [S, RP]), TP)
    routed = pin(picks >= 0, TP)
    first = pin(tl.broadcast_to(tl.min(pin(tl.where(routed, r, RP), TP), axis=1)[:, None], [S, RP]), TP)
    first_pick = pin(tl.broadcast_to(tl.max(pin(tl.where(r == first, picks, -1), TP), axis=1)[:, None], [S, RP]), TP)
    row = pin(tl.where(routed, r, first), TP)
    pick = pin(tl.where(routed, picks, first_pick), TP)
    # Poll only the S x RP rows, [slot, row, word]; then each slot's 16 MFMA rows k 16 + d RP + r (d < 16 / RP) as
    # copies of row r: a broadcast in registers, reshaped to the 2D [S 16, word] LDS tile (TLX stores no rank-3
    # tensor into a 2D buffer). Rows past RP hold copies: MFMA rows are independent and ex2 puts only rows < R.
    MS: tl.constexpr = S * M_DUP
    D: tl.constexpr = M_DUP // RP
    W4: tl.constexpr = _b([1, D, 1, 1], [1, 1, 1, 64], [8, 1, 1, 1], [3, 2, 1, 0])
    S4: tl.constexpr = _b([1, D, 1, 2], [1, 1, 16, 4], [8, 1, 1, 1], [3, 2, 1, 0])
    WL: tl.constexpr = _sl(1, W4)
    SL: tl.constexpr = _sl(1, S4)
    SH_W: tl.constexpr = [S, RP, INTER // 8]
    SH_S: tl.constexpr = [S, RP, NB64]
    v = pin(tl.broadcast_to(ar(INTER // 8, _sl(0, _sl(1, WL)))[None, None, :], SH_W), WL)
    b = pin(tl.broadcast_to(ar(NB64, _sl(0, _sl(1, SL)))[None, None, :], SH_S), SL)
    # Each position-row's poll offset (as below) and routed flag as one value, the offset of a routed row, else
    # -offset - 1, into each of the two poll layouts: two layout conversions instead of six. The same offsets and
    # masks.
    if wide(R):
        jj = pin(tl.broadcast_to(ar(S, _sl(1, TP))[:, None], [S, RP]), TP)
        sw = pin(_p2(lane, K0 + jj, K0, STEP), TP)
        sw = pin(tl.where(sw < count, sw, lane), TP)
        off = pin(_h1s_base(mb, sw) + row * H1_WORDS, TP)
    else:
        off = pin(mb.row_offset(row) + pick * H1_WORDS, TP)
    enc = pin(tl.where(routed, off, -off - 1), TP)
    enc_w = pin(tl.broadcast_to(cvt(enc, _sl(2, WL))[:, :, None], SH_W), WL)
    enc_s = pin(tl.broadcast_to(cvt(enc, _sl(2, SL))[:, :, None], SH_S), SL)
    routed_w = pin(enc_w >= 0, WL)
    routed_s = pin(enc_s >= 0, SL)
    if wide(R) and K0 > 0:
        # As below: the second batch's hint pre-poll first
        i = lanes()
        hs = _p2(lane, K0 + tl.minimum(i // NB64, S - 1), K0, STEP)
        hs = tl.where(hs < count, hs, lane + K0 * LANES)
        mb.pre_poll("h1f", mb.row_offset(hs // LANES) + (hs % LANES) * NB64 + i % NB64)
    got = mb.poll_pinned("h1", pin(tl.where(routed_w, enc_w, -enc_w - 1), WL) + v, WL)
    sc = mb.poll_pinned("h1", pin(tl.where(routed_s, enc_s, -enc_s - 1), SL) + INTER // 8 + b, SL)
    got = pin(tl.where(routed_w, got, 0), WL)
    sc = pin(tl.where(routed_s, sc, 0), SL)
    got = pin(tl.broadcast_to(tl.expand_dims(got, 1), [S, D, RP, INTER // 8]), W4)
    sc = pin(tl.broadcast_to(tl.expand_dims(sc, 1), [S, D, RP, NB64]), S4)
    if not wide(schedule.rows(mb.plan)):
        # A scale byte a word (ex1's items): bytes 2 i, 2 i + 1 into a 16-bit pair, then pairs 2 i, 2 i + 1 into a word
        b0, b1 = tl.split(pin(tl.reshape(sc, [MS, NB64 // 2, 2]), L_PAIRS3))
        lo, hi = tl.split(pin(tl.reshape(cvt(b0 | (b1 << 8), L_ACC2), [MS, NB64 // 4, 2]), L_PAIRS3))
    p_words, p_smem = _a_buffer(MS, INTER // 2)
    s_words, s_smem = _a_buffer(MS, INTER // 32)
    tlx.local_store(p_words, tl.reshape(got, [MS, INTER // 8]))
    if wide(schedule.rows(mb.plan)):
        # The scale bytes (a byte a word, ex1's items) straight into the uint8 view: byte i of row m at (m, i)
        tlx.local_store(s_smem, tl.reshape(sc, [MS, NB64]).to(tl.uint8))
    else:
        tlx.local_store(s_words, lo | (hi << 16))
    tl.debug_barrier()
    out = (p_smem, s_smem)
    if KEEP_PICKS:
        out += (picks_smem, )
    return out


@triton.constexpr_function
def direct_row_owner_puts(rows):
    """Whether ex2 puts its word pairs to the row owners straight from the MFMA accumulator's layout (``L_EP2``: a
    wave holds all 16 rows), each lane to its row's owner (per-lane peers), instead of re-laying them out through LDS
    (``L_ROW_OWNER``: two barriers a put site): at 16 rows, with :func:`row_owner_combine`. The same words to the
    same addresses."""
    return int(rows) == 16


@triton.jit
def _ex2_compute_picked(mb, task, loads, a, picks_smem, k: tl.constexpr, RANK: tl.constexpr):
    """:func:`_ex2_compute` past one row, slot ``k``'s row picks from LDS (one load instead of R cross-lane
    reductions); MFMA row ``r`` is row ``r``."""
    blk = task % NB2
    p_smem, s_smem = a
    owner = (blk * BLOCK_N) // OWNED_OUT
    acc = _mma_rows(p_smem, s_smem, loads[0], k * M_DUP)
    # The pairs in registers: the accumulator's layout carried through reshape / split, the words pinned
    # to L_EP (the same register map), put in place (put_peer_pinned) rather than re-laid out for the store.
    lo, hi = tl.split(tl.reshape(acc.to(tl.bfloat16), [M_DUP, BLOCK_N // 2, 2]))
    word = (lo.to(tl.int16, bitcast=True).to(tl.int32) & 0xFFFF) | (hi.to(tl.int16, bitcast=True).to(tl.int32) << 16)
    word = pin(word, L_EP)
    col = (blk * BLOCK_N) % OWNED_OUT
    # The words as zero-sentinel words in ``rz`` (moe_tail.RZ_ROW_WORDS): a thread's two adjacent words (L_EP's
    # register basis [0, 1]) in one dwordx2, no tag; the mask is the row's pick (rows past the launch's have none).
    even, odd = tl.split(pin(tl.reshape(word, [M_DUP, BLOCK_N // 4, 2]), L_EP3))
    # The slot's row picks loaded from LDS straight into [M_DUP, 1] of the store layout (a transposed
    # view), not loaded as a row and converted.
    if direct_row_owner_puts(schedule.rows(mb.plan)):
        _ex2_put_row_owner_direct(mb, blk, even, odd, picks_smem, k, RANK)
    elif row_owner_combine(schedule.rows(mb.plan), bf16_experts=False):
        _ex2_put_row_owner(mb, blk, even, odd, picks_smem, k, RANK)
    else:
        pick2 = local_load(tlx.local_trans(tlx.local_slice(picks_smem, [k, 0], [1, M_DUP]), (1, 0)), L_EP2)
        mm2 = ar(M_DUP, _sl(1, L_EP2))[:, None]
        p2 = ar(BLOCK_N // 4, _sl(0, L_EP2))[None, :]
        at2 = (tl.minimum(mm2,
                          schedule.rows(mb.plan) - 1) * RZ_ROW_WORDS + ((RANK * TOP_K + pick2) * OWNED_OUT + col) // 2 +
               2 * p2)
        mask2 = pin(tl.broadcast_to((pick2 >= 0) & (p2 >= 0), [M_DUP, BLOCK_N // 4]), L_EP2)
        mb.zs_put2_peer_pinned("rz", owner, pin(at2, L_EP2), pin(even, L_EP2), pin(odd, L_EP2), L_EP2, mask=mask2)


@triton.jit
def _ex2_put_row_owner_direct(mb, blk, even, odd, picks_smem, k: tl.constexpr, RANK: tl.constexpr):
    """:func:`_ex2_put_row_owner` without the re-layout: the pairs stay in L_EP2 (a wave's lanes hold all 16 rows), and
    each lane puts its one dwordx2 to its own row's owner (``zs_put2_lanes_pinned``: per-lane peers). The same words at
    the same ``rz`` addresses."""
    R: tl.constexpr = schedule.rows(mb.plan)
    RPO: tl.constexpr = R // 8
    pick = local_load(tlx.local_trans(tlx.local_slice(picks_smem, [k, 0], [1, M_DUP]), (1, 0)), L_EP2)
    mm = ar(M_DUP, _sl(1, L_EP2))[:, None]
    p = ar(BLOCK_N // 4, _sl(0, L_EP2))[None, :]
    row = tl.minimum(mm, R - 1)
    owner = pin(tl.broadcast_to(row // RPO, [M_DUP, BLOCK_N // 4]), L_EP2)
    at = pin((row % RPO) * RZ_SLOT_WORDS + ((RANK * TOP_K + pick) * POOLED + blk * BLOCK_N) // 2 + 2 * p, L_EP2)
    mask = pin(tl.broadcast_to((pick >= 0) & (p >= 0), [M_DUP, BLOCK_N // 4]), L_EP2)
    mb.zs_put2_lanes_pinned("rz", owner, at, pin(even, L_EP2), pin(odd, L_EP2), L_EP2, mask=mask)


@triton.jit
def _ex2_put_row_owner(mb, blk, even, odd, picks_smem, k: tl.constexpr, RANK: tl.constexpr):
    """Rows combined on their owner: put ex2's word pairs of slot ``k`` (``even`` / ``odd`` in L_EP2) to each row's
    owner, rank ``row // (rows / 8)``, at ``rz`` [slot row % (rows / 8)][this rank][pick][pooled column pair]:
    re-laid out to L_ROW_OWNER (an LDS round trip) so a wave's lanes share a row, then one dwordx2 a lane to the lane's
    owner."""
    R: tl.constexpr = schedule.rows(mb.plan)
    RPO: tl.constexpr = R // 8
    ev = cvt(even, L_ROW_OWNER)
    od = cvt(odd, L_ROW_OWNER)
    pick = local_load(tlx.local_trans(tlx.local_slice(picks_smem, [k, 0], [1, M_DUP]), (1, 0)), L_ROW_OWNER)
    mm = ar(M_DUP, _sl(1, L_ROW_OWNER))[:, None]
    p = ar(BLOCK_N // 4, _sl(0, L_ROW_OWNER))[None, :]
    row = tl.minimum(mm, R - 1)
    owner = pin(tl.broadcast_to(row // RPO, [M_DUP, BLOCK_N // 4]), L_ROW_OWNER)
    at = pin((row % RPO) * RZ_SLOT_WORDS + ((RANK * TOP_K + pick) * POOLED + blk * BLOCK_N) // 2 + 2 * p, L_ROW_OWNER)
    mask = pin(tl.broadcast_to((pick >= 0) & (p >= 0), [M_DUP, BLOCK_N // 4]), L_ROW_OWNER)
    mb.zs_put2_lanes_pinned("rz", owner, at, ev, od, L_ROW_OWNER, mask=mask)


@triton.jit
def _ex2_compute(mb, task, loads, a, picks, RANK: tl.constexpr, ROW0: tl.constexpr):
    """Slot products of ex2 task ``task`` (MFMA row ``r`` is row ``r``, from ex2_finish's gather), put as BF16 pairs
    into the owning rank's ``rr``, at each row's pick of the slot's expert."""
    R: tl.constexpr = schedule.rows(mb.plan)
    TASKS_PER_LANE: tl.constexpr = NB2 // EX2_BLOCKS
    blk0 = (task % TASKS_PER_LANE) * EX2_BLOCKS
    p_smem, s_smem = a
    owner = (blk0 * BLOCK_N) // OWNED_OUT
    for b in tl.static_range(EX2_BLOCKS):
        acc = _mma_rows(p_smem, s_smem, loads[b], ROW0)
        lo, hi = tl.split(pin(tl.reshape(acc.to(tl.bfloat16), [M_DUP, BLOCK_N // 2, 2]), L_PAIRS3))
        word = (lo.to(tl.int16, bitcast=True).to(tl.int32)
                & 0xFFFF) | (hi.to(tl.int16, bitcast=True).to(tl.int32) << 16)
        mm = tl.arange(0, M_DUP)[:, None]
        p = tl.arange(0, BLOCK_N // 2)[None, :]
        row_of = tl.zeros([M_DUP, 1], tl.int32)
        pick_of = tl.full([M_DUP, 1], -1, tl.int32)
        for r in tl.static_range(R):
            mine = (mm == r) & (picks[r] >= 0)
            row_of = tl.where(mine, r, row_of)
            pick_of = tl.where(mine, picks[r], pick_of)
        col = ((blk0 + b) * BLOCK_N) % OWNED_OUT
        at = ((RANK * TOP_K + pick_of) * OWNED_OUT + col) // 2 + p
        mb.put_peer("rr", owner, mb.row_offset(row_of) + at, word, mask=(pick_of >= 0) & (p >= 0))


@triton.jit
def _p2(lane, k, K0: tl.constexpr, STEP):
    """Slot of the lane's position ``k`` (``k >= K0``, the second batch's first position ``K0``): ``lane + 8 k``.
    With the second-batch rebalance's ``STEP`` (past 8 rows): ``lane + 8 K0 + (k - K0) STEP``.
    """
    if STEP is None:
        return lane + k * LANES
    else:
        return lane + K0 * LANES + (k - K0) * STEP


@triton.jit
def _ex2_tail_slots(mb, task, union, lane, count, w2, w2s, stride_we, stride_se, stride_slin, stride_snb,
                    S: tl.constexpr, N: tl.constexpr, A: tl.constexpr, RANK: tl.constexpr, first, STEP=None):
    """The lane's second-batch slots ``S .. S + N - 1``: their first ``A`` slots' weights (``first``, issued in the
    first batch) before one gather of their intermediates, each later slot's ``A`` slots ahead of its product."""
    tiles = first
    p_smem, s_smem, picks_smem = _ex2_gather_lane(mb, union, lane, N, True, S, False, STEP)
    for k in tl.static_range(N):
        i = _p2(lane, S + k, S, STEP)
        if k + A < N:
            tiles += (_ex2_loads(task, True, _slot_expert(union, _p2(lane, S + k + A, S, STEP)), w2, w2s, stride_we,
                                 stride_se, stride_slin, stride_snb), )
        if i < count:
            _ex2_compute_picked(mb, task, tiles[k], (p_smem, s_smem), picks_smem, k, RANK)


@triton.jit
def _ex2_tail_batch(mb, task, union, lane, count, w2, w2s, stride_we, stride_se, stride_slin, stride_snb,
                    S: tl.constexpr, A: tl.constexpr, RANK: tl.constexpr, first, STEP=None):
    """:func:`ex2_finish`'s second batch past 8 rows: the lane's slots ``S .. 2S - 1``. A lane with at most
    ``EX2_TAIL`` of them (a launch just past 64 distinct experts) gathers only those, a short second batch, not S;
    else the whole batch. The products are the per-slot ones either way, so the values are the same bit for bit."""
    T: tl.constexpr = EX2_TAIL
    tl.static_assert(A <= T and T < S, "ex2's short tail: fewer slots than the batch, at least as many as ahead")
    if wide(schedule.rows(mb.plan)) and count <= _p2(lane, S + 1, S, STEP):
        # Slot-major h1, one second-batch slot: gather only it (its two tiles' weights already in flight).
        _ex2_tail_slots(mb, task, union, lane, count, w2, w2s, stride_we, stride_se, stride_slin, stride_snb, S, 1, A,
                        RANK, first, STEP)
    elif count <= _p2(lane, S + T, S, STEP):
        _ex2_tail_slots(mb, task, union, lane, count, w2, w2s, stride_we, stride_se, stride_slin, stride_snb, S, T, A,
                        RANK, first, STEP)
    else:
        _ex2_tail_slots(mb, task, union, lane, count, w2, w2s, stride_we, stride_se, stride_slin, stride_snb, S, S, A,
                        RANK, first, STEP)


@triton.jit
def ex2_finish(mb, task, loads, expert, union, w2, w2s, stride_we, stride_se, stride_slin, stride_snb,
               RANK: tl.constexpr, lone_prep=None):
    R: tl.constexpr = schedule.rows(mb.plan)
    RP: tl.constexpr = _next_pow2(R)
    S: tl.constexpr = _cmin(RP, EX2_GATHER)
    tl.static_assert(S == RP or RP == 2 * S, "ex2 gathers the lane's slots in one batch, or two past 8 rows")
    # The first A = max(2, min(S, EX2_AHEAD)) slots' weights before the gather, then each slot's A slots ahead (one
    # past 8 rows). Only the slots that exist (S): the compiler would keep an unused buffer load.
    A: tl.constexpr = (1 if wide(R) else _ex2_ahead(S))
    lane = task // (NB2 // EX2_BLOCKS)
    count = union[3]
    BY_READINESS: tl.constexpr = slots_by_readiness(R)
    # The ``R > 1`` tests below are ``widths.partials_in_rz``: past one row every form puts the partials as ``rz``
    # words, at one row as ``rr`` pairs.
    tl.static_assert(partials_in_rz(R, bf16_experts=False) == (R > 1))
    tiles = (loads, )
    for k in tl.static_range(1, A):
        if BY_READINESS:
            tiles += (_ex2_loads(task, True, _slot_expert(union, _lane_slot(lane, k, count)), w2, w2s, stride_we,
                                 stride_se, stride_slin, stride_snb), )
        else:
            tiles += (_ex2_loads(task, True, _slot_expert(union, lane + k * LANES), w2, w2s, stride_we, stride_se,
                                 stride_slin, stride_snb), )
    if BY_READINESS:
        # A lone lane (two positions by readiness) gathers from its picks and h1 offsets computed early (``lone_prep``,
        # :func:`ex2_lone_prep`). Two ifs, the two-position lane's first: as one if / else the structurizer put the
        # two-position code after the S-position code's first part, and the merge's pending S-position loads made its
        # first VGPR writes wait vmcnt(0) (the w2 tiles in flight) before the h1 poll.
        two = _lane_slot(lane, 2, count) < 0
        if two:
            _ex2_ready_lane(mb, task, union, lane, count, tiles, w2, w2s, stride_we, stride_se, stride_slin, stride_snb,
                            2, A, RANK, lone_prep)
        if not two:
            _ex2_ready_lane(mb, task, union, lane, count, tiles, w2, w2s, stride_we, stride_se, stride_slin, stride_snb,
                            S, A, RANK)
    elif R > 1:
        p_smem, s_smem, picks_smem = _ex2_gather_lane(mb, union, lane, S, True)
    else:
        p_smem, s_smem = _ex2_gather_lane(mb, union, lane, S, False)
    if S < RP:
        # Slot-major h1: the second batch's position j of lane l is slot 64 + p + 8 j, p = 7 - (lane l's pair
        # position in EX1_PAIR_ORDER): the groups on the paired tail tiles (whose ex1 ends last) get the overflow
        # slots last. A permutation of the slots over the lanes, so the values are the same bit for bit.
        lane2 = (LANES - 1) - ((EX1_PAIR_ORDER >> (4 * lane)) & 15)
        step = None
        if wide(R):
            # The second-batch rebalance (the module docstring), up to 16 second-batch slots: the receivers
            # q < R = 8 - ceil(m / 4) (m = U - 64 second-batch slots) take them as r = (q + R - 1) mod R, R a position;
            # the lanes on the paired tail tiles none (a position past every slot).
            m = count - S * LANES
            on = (m > 0) & (m <= REBALANCE_MAX_SLOTS)
            rn = tl.maximum(LANES - (m + 3) // 4, 1)
            step = tl.where(on, rn, LANES)
            lane2 = tl.where(on, tl.where(lane2 >= rn, 2 * S * LANES, (lane2 + rn - 1) % rn), lane2)
        if count > lane2 + S * LANES:
            # Past 64 distinct experts, a lane with second-batch slots: the first batch's last slot also issues
            # the second batch's second slot's weights, so that batch starts with two slots' weights in flight (A 2)
            # (:func:`_ex2_tail_batch`). The products are the per-slot ones, so the values are the same bit for bit.
            # (A new name: a runtime branch may not change the type of ``tiles``.)
            wb = _ex2_first_batch(mb, task, union, lane, count, tiles, (p_smem, s_smem), picks_smem, w2, w2s, stride_we,
                                  stride_se, stride_slin, stride_snb, S, A, 2, RANK, lane2, step)
            _ex2_tail_batch(mb, task, union, lane2, count, w2, w2s, stride_we, stride_se, stride_slin, stride_snb, S, 2,
                            RANK, (wb[S], wb[S + 1]), step)
        else:
            # No second-batch slot on this lane (every lane at 64 distinct experts or fewer): the first batch's last
            # slot issues one slot's weights ahead (B 1).
            _ex2_first_batch(mb, task, union, lane, count, tiles, (p_smem, s_smem), picks_smem, w2, w2s, stride_we,
                             stride_se, stride_slin, stride_snb, S, A, 1, RANK, lane2)
    elif BY_READINESS:
        pass  # the lane ran above (_ex2_ready_lane)
    else:
        # 1 or 2 rows: every slot's weights were issued before the gather (A >= S), so nothing loads ahead here.
        tl.static_assert(A >= S)
        for k in tl.static_range(S):
            i = lane + k * LANES
            if i < count:
                if R > 1:
                    _ex2_compute_picked(mb, task, tiles[k], (p_smem, s_smem), picks_smem, k, RANK)
                else:
                    picks = _row_picks(union, _slot_expert(union, i), R)
                    _ex2_compute(mb, task, tiles[k], (p_smem, s_smem), picks, RANK, k * M_DUP)


@triton.jit
def ex2_lone_prep(mb, union, task2):
    """A lone lane's picks and h1 row offsets, computed early: at the union (before ex1's xq wait), for a lane with two
    positions by readiness (a lone lane), :func:`_ex2_gather_lane`'s picks and h1 row offsets of the two positions
    into LDS, so the picks and address math and their LDS round trips leave the path between ex1's end and the h1
    poll. ``picks_smem`` ``int32 [2, M_DUP]`` (as the gather's), ``rp_smem`` ``int32 [2, RP]`` (the unmasked picks:
    routed where >= 0) and ``off_smem`` ``int32 [2, RP]`` (``row_offset(row) + pick H1_WORDS`` of the row the gather
    polls). Other lanes store nothing. The same picks and rows, so the same values."""
    R: tl.constexpr = schedule.rows(mb.plan)
    RP: tl.constexpr = _next_pow2(R)
    S: tl.constexpr = 2
    picks_smem = tlx.local_view(tlx.local_alloc((S, M_DUP), tl.int32, 1), 0)
    rp_smem = tlx.local_view(tlx.local_alloc((S, RP), tl.int32, 1), 0)
    off_smem = tlx.local_view(tlx.local_alloc((S, RP), tl.int32, 1), 0)
    lane = task2 // (NB2 // EX2_BLOCKS)
    ids, owner, slot, count, table = union
    if _lane_slot(lane, 2, count) < 0:
        L3: tl.constexpr = _l3(RP)
        PLs: tl.constexpr = _sl(0, _sl(2, L3))
        NP: tl.constexpr = table.shape[0]
        SH: tl.constexpr = [S, NP, RP]
        j = ar(S, _sl(1, _sl(2, L3)))[:, None, None]
        want = pin(tl.broadcast_to(_lane_slot(lane, j, count), SH), L3)
        want = pin(tl.where(want >= 0, want, _lane_slot(lane, 0, count)), L3)
        own = pin(tl.broadcast_to(cvt(owner, PLs)[None, :, None], SH), L3)
        mine = pin(tl.broadcast_to(cvt(slot, PLs)[None, :, None], SH), L3)
        t3 = pin(tl.broadcast_to(cvt(table, _sl(0, L3))[None, :, :], SH), L3)
        hit = pin((own > 0) & (mine == want), L3)
        TP: tl.constexpr = _sl(1, L3)
        picks = pin(tl.max(pin(tl.where(hit, t3, -1), L3), axis=1), TP)  # [S, RP]
        ks = pin(tl.broadcast_to(ar(S, _sl(1, TP))[:, None], [S, RP]), TP)
        valid = pin(_lane_slot(lane, ks, count) >= 0, TP)
        tlx.local_store(tlx.local_slice(picks_smem, [0, 0], [S, RP]), pin(tl.where(valid, picks, -1), TP))
        for k in tl.static_range(4):
            if (RP << k) < M_DUP:
                tlx.local_store(tlx.local_slice(picks_smem, [0, RP << k], [S, RP << k]),
                                pin(tl.full([S, RP << k], -1, tl.int32), L_PICKS_ROW))
        r = pin(tl.broadcast_to(ar(RP, _sl(0, TP))[None, :], [S, RP]), TP)
        routed = pin(picks >= 0, TP)
        first = pin(tl.broadcast_to(tl.min(pin(tl.where(routed, r, RP), TP), axis=1)[:, None], [S, RP]), TP)
        first_pick = pin(tl.broadcast_to(tl.max(pin(tl.where(r == first, picks, -1), TP), axis=1)[:, None], [S, RP]),
                         TP)
        row = pin(tl.where(routed, r, first), TP)
        pick = pin(tl.where(routed, picks, first_pick), TP)
        tlx.local_store(rp_smem, picks)
        tlx.local_store(off_smem, pin(mb.row_offset(row) + pick * H1_WORDS, TP))
    return picks_smem, rp_smem, off_smem


@triton.jit
def _ex2_gather_lone(mb, S: tl.constexpr, lone_prep):
    """:func:`_ex2_gather_lane` (positions by readiness, ``S`` = 2) from :func:`ex2_lone_prep`'s offsets and picks: the
    same h1 rows polled and stored to LDS the same way."""
    R: tl.constexpr = schedule.rows(mb.plan)
    RP: tl.constexpr = _next_pow2(R)
    picks_smem, rp_smem, off_smem = lone_prep
    MS: tl.constexpr = S * M_DUP
    D: tl.constexpr = M_DUP // RP
    W4: tl.constexpr = _b([1, D, 1, 1], [1, 1, 1, 64], [8, 1, 1, 1], [3, 2, 1, 0])
    S4: tl.constexpr = _b([1, D, 1, 2], [1, 1, 16, 4], [8, 1, 1, 1], [3, 2, 1, 0])
    WL: tl.constexpr = _sl(1, W4)
    SL: tl.constexpr = _sl(1, S4)
    SH_W: tl.constexpr = [S, RP, INTER // 8]
    SH_S: tl.constexpr = [S, RP, NB64]
    v = pin(tl.broadcast_to(ar(INTER // 8, _sl(0, _sl(1, WL)))[None, None, :], SH_W), WL)
    b = pin(tl.broadcast_to(ar(NB64, _sl(0, _sl(1, SL)))[None, None, :], SH_S), SL)
    off_w = pin(tl.broadcast_to(local_load(off_smem, _sl(2, WL))[:, :, None], SH_W), WL)
    routed_w = pin(tl.broadcast_to(local_load(rp_smem, _sl(2, WL))[:, :, None], SH_W), WL) >= 0
    off_s = pin(tl.broadcast_to(local_load(off_smem, _sl(2, SL))[:, :, None], SH_S), SL)
    routed_s = pin(tl.broadcast_to(local_load(rp_smem, _sl(2, SL))[:, :, None], SH_S), SL) >= 0
    got = mb.poll_pinned("h1", off_w + v, WL)
    sc = mb.poll_pinned("h1", off_s + INTER // 8 + b, SL)
    got = pin(tl.where(routed_w, got, 0), WL)
    sc = pin(tl.where(routed_s, sc, 0), SL)
    got = pin(tl.broadcast_to(tl.expand_dims(got, 1), [S, D, RP, INTER // 8]), W4)
    sc = pin(tl.broadcast_to(tl.expand_dims(sc, 1), [S, D, RP, NB64]), S4)
    # A scale byte a word (ex1's items): bytes 2 i, 2 i + 1 into a 16-bit pair, then pairs 2 i, 2 i + 1 into a word
    b0, b1 = tl.split(pin(tl.reshape(sc, [MS, NB64 // 2, 2]), L_PAIRS3))
    lo, hi = tl.split(pin(tl.reshape(cvt(b0 | (b1 << 8), L_ACC2), [MS, NB64 // 4, 2]), L_PAIRS3))
    p_words, p_smem = _a_buffer(MS, INTER // 2)
    s_words, s_smem = _a_buffer(MS, INTER // 32)
    tlx.local_store(p_words, tl.reshape(got, [MS, INTER // 8]))
    tlx.local_store(s_words, lo | (hi << 16))
    tl.debug_barrier()
    return p_smem, s_smem


@triton.jit
def _ex2_ready_lane(mb, task, union, lane, count, tiles, w2, w2s, stride_we, stride_se, stride_slin, stride_snb,
                    S: tl.constexpr, A: tl.constexpr, RANK: tl.constexpr, lone_prep=None):
    """:func:`ex2_finish`'s lane by readiness over its first ``S`` positions: the gather of ``S`` positions, then each
    position's product (``A`` positions' weights ahead, ``tiles`` the first ``A``); a position without a slot is
    skipped. Up to 8 rows a lane with at most two positions (a lone lane: slots 32 + 2 l and 33 + 2 l) runs ``S`` = 2:
    it gathers, stores and loops over two positions instead of 8, with the same products and puts a slot. With
    ``lone_prep`` the gather polls from :func:`ex2_lone_prep`'s picks and offsets."""
    if lone_prep is None:
        p_smem, s_smem, picks_smem = _ex2_gather_lane(mb, union, lane, S, True, 0, True)
    else:
        p_smem, s_smem = _ex2_gather_lone(mb, S, lone_prep)
        picks_smem = lone_prep[0]
    for k in tl.static_range(S):
        if k + A < S:
            tiles += (_ex2_loads(task, True, _slot_expert(union, _lane_slot(lane, k + A, count)), w2, w2s, stride_we,
                                 stride_se, stride_slin, stride_snb), )
        if _lane_slot(lane, k, count) >= 0:
            _ex2_compute_picked(mb, task, tiles[k], (p_smem, s_smem), picks_smem, k, RANK)


@triton.jit
def _ex2_first_batch(mb, task, union, lane, count, tiles, a, picks_smem, w2, w2s, stride_we, stride_se, stride_slin,
                     stride_snb, S: tl.constexpr, A: tl.constexpr, B: tl.constexpr, RANK: tl.constexpr, lane2,
                     STEP=None):
    """Past 8 rows, :func:`ex2_finish`'s first batch: the lane's slots ``0 .. S - 1``, each slot's ``A`` slots ahead
    of its product; the last also issues the second batch's first ``B`` slots' weights (B 1: the second batch does
    not start cold; B 2: it starts with two slots' weights in flight). Returns the tiles, the second batch's at
    ``S ..``. Second-batch positions are ``lane2``'s (:func:`ex2_finish`)."""
    for k in tl.static_range(S):
        i = lane + k * LANES
        if k + A < S:
            tiles += (_ex2_loads(task, True, _slot_expert(union, i + A * LANES), w2, w2s, stride_we, stride_se,
                                 stride_slin, stride_snb), )
        else:
            tiles += (_ex2_loads(task, True, _slot_expert(union, _p2(lane2, k + A, S, STEP)), w2, w2s, stride_we,
                                 stride_se, stride_slin, stride_snb), )
        if k + 1 == S:
            for b in tl.static_range(1, B):
                tiles += (_ex2_loads(task, True, _slot_expert(union, _p2(lane2, k + A + b, S, STEP)), w2, w2s,
                                     stride_we, stride_se, stride_slin, stride_snb), )
        if i < count:
            _ex2_compute_picked(mb, task, tiles[k], a, picks_smem, k, RANK)
    return tiles
