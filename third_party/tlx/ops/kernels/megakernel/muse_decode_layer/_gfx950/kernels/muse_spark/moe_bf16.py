"""The BF16 experts of one rank (layers 0 and 61): slt, xb, ug, dn.

Layers 0 and 61 keep their 256 experts in BF16, where layers 1 .. 60 hold MXFP4 experts (``moe_experts``). Every rank
holds 1/8 of every BF16 expert, as column slices: rank ``r`` holds gate and up rows ``512 r ..`` of an expert's
intermediate (``w13``) and its output rows ``512 r ..``, the pooled columns it owns (``w2``). The stages before (route,
topk, pool) and after (comb, unpool, out) are the MXFP4 layers' stages; comb takes each (row, route)'s owned columns
from one source slot of this rank's ``rr`` (``moe_tail.comb_stages``) instead of summing 8 ranks' partials.

* slt, 1 task: ``moe_experts.slot_table_stage`` (the union of the launch's picked experts, a slot each, and the
  ``[pick, row]`` table).
* xb, ``moe_experts.xq_tasks``: the pooled rows' pre-expert RMS norm (as xq), rounded to BF16 into the local ``xb``
  (no MXFP4 quantization: the experts read BF16).
* ug, ``UG_TASKS``: task ``t`` runs gate|up block ``b = t % 32`` (intermediate values ``512 r + 16 b ..``) of union
  slots ``t // 32, t // 32 + UG_GROUPS, ..``, over the whole K and every row of the launch (a row that did not pick
  the slot's expert is computed and dropped: the stage is weight-bound); then SiLU(gate) * up of the BF16-rounded
  products, BF16, into every rank's ``mid`` of each (row, pick) that picked the expert, and the slot's flag of the
  block in every rank's ``midf``.
* dn, ``DN_TASKS``: the union's slots share the 256 tasks (:func:`_dn_share`). A task waits for its slot's
  ``SLOT_FLAGS`` flags (8 ranks x 32 blocks), loads the whole ``mid`` rows of the routes that picked the slot's
  expert, and runs its blocks of this rank's 32 output blocks over the whole K, BF16, into this rank's ``rr`` at the
  expert's source slot ``e // 32``.

Every rank builds the same union from the same route words, so the slots index the ``midf`` flags on every rank.

Both weight stages stream K in chunks (``UG_CHUNK`` / ``DN_CHUNK`` k-iterations): a chunk's loads go out before the
previous chunk's MFMAs, across slot (ug) and block (dn) boundaries, so the weight loads never drain and at most two
chunks (64 VGPRs a wave; at 16 rows half chunks, 32 VGPRs: :func:`chunk`) are held. The MFMA chain is ``bf16.gemv``'s:
the same MFMAs on the same accumulator, in the same order.

Weights (``bf16_experts.column_slices``): ``w13`` ``[256 * 1024, 4096]``, expert ``e``'s gate rows ``512 r ..`` then
its up rows ``512 r ..``; ``w2`` ``[256 * 512, 4096]``, expert ``e``'s output rows ``512 r ..``; both in
``weights.bf16_tiles`` order.
"""

from __future__ import annotations

import triton
import triton.language as tl
import triton.language.extra.tlx as tlx

from .. import bf16, mx, schedule
from .._tlx import barrier, next_pow2, shared
from ..glayouts import pin, sliced
from .dims import LOCAL_EXPERTS, WORLD
from .moe_experts import (K_SLICE, KSPLIT, L_CG, L_CG_G, L_CG_GJ, L_CG_J, L_CG_Q, L_LANES, OWNED_OUT, POOLED, TOP_K,
                          XQ_GROUPS, ar, ex1_poll_slt, union_of, xq_norm, xq_rows, xq_tasks, _row_picks, _slot_expert)
from .moe_pool import bf16_words, pairs_layout, split_pairs

EXPERT_INTER = tl.constexpr(4096)  # an expert's intermediate width
SLICE = tl.constexpr(512)  # a rank's column slice of an expert: gate and up rows each, and output rows
SLICE_BLOCKS = tl.constexpr(32)  # SLICE // 16: a rank's ug blocks and dn blocks of an expert
SLOT_FLAGS = tl.constexpr(int(WORLD) * int(SLICE_BLOCKS))  # a union slot's midf flags: every rank's ug blocks
UG_TASKS = tl.constexpr(256)
UG_GROUPS = tl.constexpr(int(UG_TASKS) // int(SLICE_BLOCKS))  # ug task groups: each runs every block of its slots
DN_TASKS = tl.constexpr(256)
MID_WORDS = tl.constexpr(TOP_K * EXPERT_INTER // 2)  # a row's mid: a (pick, intermediate pair) a word

# Every rank's ug puts its slice of every union expert's intermediate into every rank's ``mid`` and ``midf``.
PEERS = ("mid", "midf")


def regions(rows):
    """The mailbox regions of the BF16 expert stages, per row. The flags of ``xbf`` sit in row 0's copy. ``midf``
    holds ``TOP_K`` union slots a row (the union has at most ``TOP_K`` slots a row), ``SLOT_FLAGS`` flags each: union
    slot ``u``'s at pair ``SLOT_FLAGS (u % TOP_K)`` of row ``u // TOP_K``'s copy (:func:`_midf`)."""
    from .moe_experts import regions as mxfp4_regions
    slt = tuple(r for r in mxfp4_regions(rows) if r[0] in ("slt", "sltf", "rr"))
    return slt + (
        ("xb", int(POOLED) // 4),  # BF16 pairs, a word each: POOLED // 2 words
        ("xbf", int(KSPLIT) * int(XQ_GROUPS)),
        ("mid", int(MID_WORDS) // 2),
        ("midf", int(TOP_K) * int(SLOT_FLAGS)),
    )


def stages(bases, rows):
    """slt, xb, ug and dn, placed by ``bases``."""
    from ..plan import Stage, placement
    slt, xb, ug, dn = placement(bases, ("slt", "xb", "ug", "dn"))
    return (
        Stage("slt", 1, slt, reads=("route", ), writes=("slt", "sltf")),
        Stage("xb", xq_tasks(rows), xb, reads=("cg", ), writes=("xb", "xbf")),
        Stage("ug", int(UG_TASKS), ug, reads=("slt", "sltf", "xb", "xbf", "route"), writes=("mid", "midf")),
        Stage("dn", int(DN_TASKS), dn, reads=("route", "slt", "sltf", "mid", "midf"), writes=("rr", )),
    )


# ---------------------------------------------------------------------------------------------------- xb
@triton.jit
def xb_stage(mb, task, pre_gain):
    """xb task ``task``: K quarter ``task % KSPLIT`` of row group ``task // KSPLIT``: the RMS norm over the whole
    pooled row (as ``moe_experts.xq_stage``), times the pre-expert gain, BF16 pairs into ``xb``, then its flag."""
    R: tl.constexpr = schedule.rows(mb.plan)
    G_: tl.constexpr = xq_rows(R)
    ks = task % KSPLIT
    grp = task // KSPLIT
    gr = ar(G_, L_CG_G)[:, None, None]
    q = ar(KSPLIT, L_CG_Q)[None, :, None]
    j = ar(K_SLICE // 2, L_CG_J)
    pair = q * (K_SLICE // 2) + j[None, None, :]
    lo, hi = xq_norm(mb.poll_pinned("cg", mb.row_offset(grp * G_ + gr) + pair, L_CG), ks, pre_gain)
    word = pin(mx.pack_bf16_pairs(tl.join(lo, hi).to(tl.bfloat16)), L_CG_GJ)
    r = grp * G_ + ar(G_, sliced(1, L_CG_GJ))[:, None]
    jj = ar(K_SLICE // 2, sliced(0, L_CG_GJ))[None, :]
    at = pin(2 * mb.row_offset(r) + ks * (K_SLICE // 2) + jj, L_CG_GJ)
    mb.store_words("xb", at, word, mask=pin((r < R) & (jj >= 0), L_CG_GJ))
    mb.raise_flag("xbf", ks * XQ_GROUPS + grp)


# ---------------------------------------------------------------------------------------------------- shared
@triton.jit
def _slot_rows(union, expert, R: tl.constexpr, RP: tl.constexpr):
    """``(pick [RP], routed [RP])``: each row's pick of ``expert`` (its index among the row's ``TOP_K`` picks), and
    whether the row picked it (unrouted rows read pick 0, masked)."""
    picks = _row_picks(union, expert, R)
    i = tl.arange(0, RP)
    pick = tl.full([RP], -1, tl.int32)
    for r in tl.static_range(R):
        pick = tl.where(i == r, picks[r], pick)
    routed = pick >= 0
    return tl.where(routed, pick, 0), routed


UG_CHUNK = tl.constexpr(32)  # k-iterations a ug chunk (8 tiles of SPLIT 4: 32 VGPRs a wave); 4 chunks a slot
DN_CHUNK = tl.constexpr(64)  # k-iterations a dn chunk (8 tiles of SPLIT 8: 32 VGPRs a wave); 2 chunks a block


@triton.constexpr_function
def chunk(full, rows):
    """A stage's chunk (k-iterations) at ``rows`` rows: ``full`` up to 8 rows, half at 16 (16 rows' A tiles and
    accumulator leave no room for two full chunks in 256 VGPRs: they spill)."""
    return full if rows <= 8 else full // 2


@triton.jit
def _gemv_acc(x_smem, tiles, KIT0: tl.constexpr, acc, ROWS: tl.constexpr):
    """``bf16.gemv``'s MFMA chain over one chunk's tiles (k-iterations ``KIT0 ..``), into ``acc`` (FP32
    ``[SPLIT, 16, 16 NW]`` in the MFMA layout). Chunks chained in K order run ``bf16.gemv``'s MFMAs over the whole K
    on the same accumulator, in the same order."""
    SPLIT: tl.constexpr = tiles[0].shape[0]
    NW: tl.constexpr = tiles[0].shape[2] // 16
    RP: tl.constexpr = x_smem.type.shape[0] if ROWS > 1 else 1
    for i in tl.static_range(len(tiles)):
        a = bf16._a_tile(x_smem, KIT0 + i * SPLIT, 0, RP, SPLIT, NW)
        acc = tl.dot(a, tiles[i], acc)
    return acc


@triton.jit
def _load_xb_rows(mb, R: tl.constexpr):
    """The launch's ``xb`` rows (local words, after their flags), into LDS for :func:`bf16.gemv`, as
    ``bf16.load_global_rows`` lays them out. The pad words (``at >= POOLED // 2``) are 0 under the load's mask."""
    KS: tl.constexpr = POOLED
    tl.static_assert(KS % 32 == 0)
    KP: tl.constexpr = next_pow2(KS // 32)
    RP: tl.constexpr = next_pow2(R)
    p = tl.arange(0, RP * KP * 16)
    row = tl.minimum(p // (KP * 16), R - 1)
    at = p % (KP * 16)
    got = mb.load_words_masked("xb", 2 * mb.row_offset(row) + tl.minimum(at, KS // 2 - 1), at < KS // 2)
    words = shared([RP, KP, 16], tl.int32, mx._padded_rows([RP, KP, 16], KP * 16, 8))
    tlx.local_store(words, tl.reshape(got, [RP, KP, 16]))
    barrier()
    return tlx.local_reinterpret(words, tl.bfloat16, [RP, KP, 32], layout=mx._padded_rows([RP, KP, 32], KP * 32, 16))


@triton.jit
def _dn_share(task, n):
    """Union slot ``j`` of dn task ``task`` (of ``n`` slots, ``n`` >= 1), its first output block and the block
    stride: slot ``j`` takes tasks ``ceil(256 j / n) ..``."""
    j = (task * n) // DN_TASKS
    c0 = (j * DN_TASKS + n - 1) // n
    c1 = ((j + 1) * DN_TASKS + n - 1) // n
    return j, task - c0, c1 - c0


@triton.jit
def _mid_rows(mb, pick, R: tl.constexpr):
    """Each row's ``mid`` of its pick of the expert (``pick [RP]``), whole, into LDS for :func:`bf16.gemv`. In groups
    of up to 8 rows, each group's loads into LDS before the next group's: 16 rows in one group spill."""
    RP: tl.constexpr = next_pow2(R)
    KP: tl.constexpr = EXPERT_INTER // 32
    G: tl.constexpr = 8 if RP > 8 else RP
    words = bf16._word_rows_smem(RP, KP)
    for g in tl.static_range(RP // G):
        p = tl.arange(0, G * KP * 16)
        row = g * G + p // (KP * 16)
        at = p % (KP * 16)
        pk = tl.zeros_like(p)
        for r in tl.static_range(G):
            pk = tl.where(row == g * G + r, tl.sum(tl.where(tl.arange(0, RP) == g * G + r, pick, 0), axis=0), pk)
        got = mb.load_words("mid", 2 * mb.row_offset(tl.minimum(row, R - 1)) + pk * (EXPERT_INTER // 2) + at)
        bf16._store_word_rows(words, got, g, G, RP, KP)
    barrier()
    return bf16._bf16_rows_view(words, RP, KP)


# ---------------------------------------------------------------------------------------------------- ug
@triton.jit
def _ug_tiles(w13, e, b, KIT0: tl.constexpr, CH: tl.constexpr):
    """Chunk ``KIT0 ..`` (``CH`` k-iterations) of gate|up block ``b`` of expert ``e``'s slice: N wave 0 reads gate
    rows ``16 b ..``, wave 1 the same up rows (``SLICE`` rows later), 4 K-split waves.

    The slices of all 256 experts are 2 GiB, and a buffer load's resource covers 2 GiB - 2 bytes (its byte offset an
    i32): the expert's own base (a 64-bit scalar address) keeps the offsets within one expert's 8 MiB."""
    return bf16.load_weight_tiles(
        w13 + e.to(tl.int64) * (2 * SLICE * POOLED),
        nb0=b,
        K=POOLED,
        kit0=KIT0,
        KITS=CH,
        SPLIT=4,
        NW=2,
        GROUP=1,
        GROUP_STRIDE=SLICE_BLOCKS,
    )


@triton.jit
def _midf(mb, u):
    """Pair offset (row 0 relative) of union slot ``u``'s ``SLOT_FLAGS`` ``midf`` flags (:func:`regions`)."""
    return mb.row_offset(u // TOP_K) + (u % TOP_K) * SLOT_FLAGS


@triton.jit
def ug_stage(mb, task, w13, RANK: tl.constexpr):
    """ug task ``task``: intermediate values ``512 RANK + 16 (task % 32) ..`` of union slots ``task // 32``,
    ``+ UG_GROUPS``, .., every row."""
    R: tl.constexpr = schedule.rows(mb.plan)
    RP: tl.constexpr = next_pow2(R)
    CH: tl.constexpr = chunk(UG_CHUNK, R)
    union = union_of(ex1_poll_slt(mb))
    _, _, _, count, _ = union
    # Every (slot, block) once: block task % SLICE_BLOCKS of slots task // SLICE_BLOCKS, + UG_GROUPS, ...
    tl.static_assert(UG_GROUPS * SLICE_BLOCKS == UG_TASKS)
    b = task % SLICE_BLOCKS
    u0 = task // SLICE_BLOCKS
    tiles = _ug_tiles(w13, tl.maximum(_slot_expert(union, u0), 0), b, 0, CH)  # in flight under the xb wait
    # Every xb task's flag, then the rows (local words).
    f = pin(tl.arange(0, 64), L_LANES)
    NG: tl.constexpr = next_pow2(R) // xq_rows(R)  # xb row groups
    f = tl.minimum(f, KSPLIT * NG - 1)
    mb.poll_many_pinned(("xbf", ), (pin((f // NG) * XQ_GROUPS + f % NG, L_LANES), ), L_LANES)
    barrier()
    x_smem = _load_xb_rows(mb, R)
    NK: tl.constexpr = POOLED // 32 // CH
    for u in range(u0, count, UG_GROUPS):
        e = _slot_expert(union, u)
        nxt = tl.maximum(_slot_expert(union, u + UG_GROUPS), 0)  # past the last: expert 0's chunk, read and unused
        # The MFMA layout pinned: unpinned, these zeros keep a blocked layout and the compile fails.
        acc = tlx.require_layout(tl.zeros([4, 16, 32], tl.float32), bf16.mfma_layout(4, 2))
        # K chunks streamed: the next chunk's loads (the next slot's first after the last) go out before this
        # chunk's MFMAs, so the loads never drain between chunks or slots; 2 chunks (64 VGPRs) a wave at most.
        for k in tl.static_range(NK):
            if k + 1 < NK:
                nt = _ug_tiles(w13, e, b, (k + 1) * CH, CH)
            else:
                nt = _ug_tiles(w13, nxt, b, 0, CH)
            acc = _gemv_acc(x_smem, tiles, k * CH, acc, R)
            tiles = nt
        out = mx.gemv_result(acc, RP)  # FP32 [RP, 32]: gate 0 .. 15, up 16 .. 31
        pick, routed = _slot_rows(union, e, R, RP)
        _ug_epilogue(mb, out, b, pick, routed, u, R, RANK)


@triton.jit
def _ug_epilogue(mb, out, b, pick, routed, u, R: tl.constexpr, RANK: tl.constexpr):
    """SiLU(gate) * up of the BF16-rounded products (intermediate block ``32 RANK + b``), BF16 pairs into every
    rank's ``mid`` of each routed (row, pick), then slot ``u``'s flag of this block on every rank."""
    RP: tl.constexpr = out.shape[0]
    # Block b of rank RANK: intermediate values SLICE RANK + 16 b .. (a rank's SLICE is SLICE_BLOCKS blocks of 16, and
    # an expert's intermediate WORLD slices); its flag is SLICE_BLOCKS RANK + b of the slot's SLOT_FLAGS.
    tl.static_assert(SLICE == 16 * SLICE_BLOCKS and WORLD * SLICE == EXPERT_INTER)
    o3 = tl.reshape(out, [RP, 2, 16])
    half = tl.broadcast_to(tl.arange(0, 2)[None, :, None], [RP, 2, 16])
    gate = tl.sum(tl.where(half == 0, o3, 0.0), axis=1)
    up = tl.sum(tl.where(half == 1, o3, 0.0), axis=1)
    gate = gate.to(tl.bfloat16).to(tl.float32)
    up = up.to(tl.bfloat16).to(tl.float32)
    h = gate / (1.0 + tl.exp(-gate)) * up  # FP32 [RP, 16]
    word, row, p = bf16_words(h, 16)
    pk = tl.reshape(tl.broadcast_to(pick[:, None], [RP, 8]), [RP, 8])
    ok = tl.reshape(tl.broadcast_to(routed[:, None], [RP, 8]), [RP, 8])
    at = 2 * mb.row_offset(row) + pk * (EXPERT_INTER // 2) + (RANK * SLICE_BLOCKS + b) * 8 + p
    for q in tl.static_range(WORLD):
        mb.store_words_peer("mid", q, at, word, mask=ok & (row < R))
    mb.raise_flag_peers("midf", _midf(mb, u) + RANK * SLICE_BLOCKS + b)


# ---------------------------------------------------------------------------------------------------- dn
@triton.jit
def _dn_tiles(w2, e, block, KIT0: tl.constexpr, CH: tl.constexpr):
    """Chunk ``KIT0 ..`` (``CH`` k-iterations) of down block ``block`` (of 32) of expert ``e``'s slice, from the
    block's own base (the expert's, as :func:`_ug_tiles`, plus the block's): the buffer offsets are then the same
    constants in every block, which keeps their contiguity in the block loop (``block`` the loop's induction
    variable), so the tiles load whole."""
    return bf16.load_weight_tiles(
        w2 + e.to(tl.int64) * (SLICE * EXPERT_INTER) + block.to(tl.int64) * (EXPERT_INTER // 32 * 512),
        nb0=0,
        K=EXPERT_INTER,
        kit0=KIT0,
        KITS=CH,
        SPLIT=8,
        NW=1,
        GROUP=1,
        GROUP_STRIDE=0,
    )


@triton.jit
def dn_stage(mb, task, w2, RANK: tl.constexpr):
    """dn task ``task``: output blocks of one union slot's expert (:func:`_dn_share` over the union), of this rank's
    32 (pooled columns ``512 RANK ..``), over the whole K, into this rank's ``rr``."""
    R: tl.constexpr = schedule.rows(mb.plan)
    RP: tl.constexpr = next_pow2(R)
    union = union_of(ex1_poll_slt(mb))
    _, _, _, n, _ = union
    if n > 0:
        j, sub, step = _dn_share(task, n)
        if sub < SLICE_BLOCKS:
            e = _slot_expert(union, j)
            CH: tl.constexpr = chunk(DN_CHUNK, R)
            tiles = _dn_tiles(w2, e, sub, 0, CH)  # in flight under the midf wait
            pick, routed = _slot_rows(union, e, R, RP)
            f = pin(tl.arange(0, SLOT_FLAGS), L_LANES)
            mb.poll_many_pinned(("midf", ), (_midf(mb, j) + f, ), L_LANES)
            barrier()
            x_smem = _mid_rows(mb, pick, R)
            NK: tl.constexpr = EXPERT_INTER // 32 // CH
            for b in range(sub, SLICE_BLOCKS, step):
                nb = tl.minimum(b + step, SLICE_BLOCKS - 1)  # past the last: a block read and unused
                # The MFMA layout pinned, as ug's accumulator.
                acc = tlx.require_layout(tl.zeros([8, 16, 16], tl.float32), bf16.mfma_layout(8, 1))
                for k in tl.static_range(NK):  # streamed as ug's
                    if k + 1 < NK:
                        nt = _dn_tiles(w2, e, b, (k + 1) * CH, CH)
                    else:
                        nt = _dn_tiles(w2, e, nb, 0, CH)
                    acc = _gemv_acc(x_smem, tiles, k * CH, acc, R)
                    tiles = nt
                out = mx.gemv_result(acc, RP)  # FP32 [RP, 16]
                _dn_put(mb, out, b, pick, routed, e // LOCAL_EXPERTS, R, RANK)


@triton.jit
def _dn_put(mb, out, b, pick, routed, src, R: tl.constexpr, RANK: tl.constexpr):
    """Block ``b``'s BF16 pairs of each routed (row, pick), into this rank's own ``rr`` at source slot ``src``."""
    RP: tl.constexpr = out.shape[0]
    nw: tl.constexpr = tlx.num_warps()
    word, row, p = bf16_words(out, 16)
    pk = tl.reshape(tl.broadcast_to(pick[:, None], [RP, 8]), [RP, 8])
    ok = tl.reshape(tl.broadcast_to(routed[:, None], [RP, 8]), [RP, 8])
    at = mb.row_offset(row) + ((src * TOP_K + pk) * OWNED_OUT + b * 16) // 2 + p
    WL: tl.constexpr = split_pairs(pairs_layout(nw), RP, 16)  # the words' layout (bf16_words), for the put
    mb.put_peer_pinned("rr", RANK, at, word, WL, mask=ok & (row < R))
