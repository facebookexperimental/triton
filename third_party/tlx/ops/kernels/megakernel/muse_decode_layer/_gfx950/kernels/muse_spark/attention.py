"""Attention of one Muse Spark rank, 16 q heads, 2 KV heads.

The launch's rows are the consecutive tokens of one or more requests, ``Plan.chain`` a request: 1 in a decode step,
8 in a verify step. Row ``t`` of a request is its token at position ``L0 + t``; it attends the request's cached keys
in its window and the request's rows ``0 .. t``.

* head, 2 tasks per row: KV head ``g``: the RMS norm of k (gain 1), RoPE on sliding layers, one rounding to the
  cache's dtype; the rotated k and the raw v go to the KV cache slot of the row's token.
* attn, ``2 * SPLITS`` tasks a request: KV head ``g``, split ``s``, for every row of the request. The splits share
  the cached keys before ``L0`` in chunks of 128 with an online base-2 softmax through a 3-slot LDS ring; the last
  split also takes the launch's tokens of the request. A task publishes FP32
  ``acc / l`` as zero-sentinel words and the LSE as tagged pairs (see the end).
* merge, 16 tasks per row: the LSE merge of the splits, BF16, then the gated head norm, published in ``z``.

Verify steps (8 rows a request) add two forms:

* A full layer runs its attention on CTAs 128 .. 255 (:func:`aog_stage`), of which CTAs 128 .. 159 also hold a qkvg
  task: ``AOG_SPLITS`` splits a task, each in its own warp group. A task's first KV copies go out before its q poll
  (:func:`aog_prologue`) and, up to 8 rows, before that qkvg task.
* A sliding layer of 8 rows takes the step's own tokens as a separate part (:func:`own8_stage`), off the last split;
  merge then weighs ``SPLITS + 1`` parts.

Multi-request plans (``stages(..., multi_req=True)``, the stages' ``MULTI``): the rows are one-token requests of
their own lengths, page-table rows (``table_stride`` apart: SGLang's ``kv_indices`` on full layers, its
``swa_page_table`` on sliding ones, both by absolute position), KV slots and windows. head is as above (it is per
row already). attn runs ``2 * SPLITS`` tasks in all: each KV head's ``SPLITS`` tasks are shared out over the rows by
their keys (:func:`_row_splits`), so a launch fills the grid whatever the mix of lengths; a split of more than
``MULTI_RING_CHUNKS`` chunks takes one key group a warp (:func:`_group_keys`, merged through LDS), and P enters the
PV MFMA as two BF16 terms (``MULTI_P2``). merge reads the row's share of the splits.

Every layout is pinned: blocked layouts as exact linear layouts from :func:`_tlx.glayout`, MFMA layouts and their
operands natively. Constraints of the TLX lowering that shape the code:

* ``poll_many`` of tensors of different shapes is one round trip per shape (``mailbox._poll_many``): attn
  with more than 16 MFMA rows polls q, then k and v. Each poll passes its
  layouts' registers per thread (``_tlx.regs_per_thread``): these layouts replicate pairs across threads, and an asm
  packing fewer registers than a thread holds is emitted once per pack, one round trip each.
* The page-table loads and the RoPE loads are buffer loads: the Coalesce pass re-lays out every ``tt.load``,
  which would put an LDS layout conversion between a page load and its use.
* A BF16 page copy is ``tlx.buffer_load_to_local`` with the key bound as a mask and a zero fill, so keys past the
  bound read as zero. The offsets stay unpinned: the frontend gives ``buffer_load_to_local``'s offsets a placeholder
  layout, which a pinned ``other`` cannot match, so the fill is the scalar zero.
* The z put is ``Mailbox.put_pinned``, which stores in the layout the reduction left the values in.

attn -> merge without a flag: a split's ``part`` words are zero-sentinel words (``mailbox.zs_enc``, each its own
ready flag) in a fixed region with a copy by launch parity, and its ``lse`` values are tagged pairs. Neither needs
the stores drained first, so an attn task ends with its stores in flight (no ``vmcnt(0)``, no barrier, no flag).
merge polls the splits' ``lse`` pairs and ``part`` words in one spin with one ``vmcnt`` wait (``Mailbox.poll_with_zs``:
a late word or pair re-loads alone), and re-arms the ``part`` words it read: each has one reader, and the parity copy is
written again two launches later. The values and the merge's order are unchanged.
"""

from __future__ import annotations

import triton
import triton.experimental.gluon.language as gl  # layout specs only (glayout)
import triton.language as tl
import triton.language.extra.tlx as tlx

from .. import mx, schedule
from ..fp8 import e4m3_bits
from .._scheduling import wave_uniform_i32
from .._tlx import (barrier, glayout, next_pow2, regs_per_thread)
from ..glayouts import G as GL, pin as gpin
from ..plan import Stage, placement
from .dims import GATE_ROW, HEAD_DIM, K_ROW, KV_HEADS, Q_HEADS, QKVG, V_ROW
from .widths import MAX_ROWS

HEAD = HEAD_DIM
GROUP = tl.constexpr(8)  # q heads per KV head
PAGE = tl.constexpr(64)  # tokens a KV page
KV_STRIDE = tl.constexpr(128)  # cache elements a slot: 2 KV heads x 64
BN = tl.constexpr(128)  # keys a chunk
NBUF = tl.constexpr(3)  # chunks of K and V in LDS: two in flight while one is computed
WINDOW = 2048  # a sliding layer attends the last 2048 positions, its own included
EPS = tl.constexpr(1e-5)
Q_GAIN = tl.constexpr(5.473006248474121)  # qk_scale_factor as an FP32 norm gain
QK_SCALE = tl.constexpr(0.125 * 1.4426950408889634)  # exp2 softmax of (q . k) / sqrt(64)
HEAD_TASKS = KV_HEADS
# MULTI's P as two BF16 terms (_softmax_step P2; the single-request path takes one).
MULTI_P2 = tl.constexpr(True)
# MULTI: key groups of a split's cached keys past MULTI_RING_CHUNKS chunks (_group_keys; one a warp at 8 warps).
MULTI_GROUPS = tl.constexpr(8)
MULTI_RING_CHUNKS = tl.constexpr(2)
MERGE_TASKS = Q_HEADS
# ``part`` is a fixed region (``Plan.fixed``) of zero-sentinel words of every row a launch may serve, [row][split][KV
# head][q head of the group][column], and a peer region only for its two copies by launch parity (only this rank
# reads and writes it). merge, the one reader of each word, re-arms it.
PART_SPLITS = tl.constexpr(128)  # splits a KV head at most (layer.FULL_SPLITS, multi_splits)
PART_ROW_WORDS = tl.constexpr(int(PART_SPLITS) * int(KV_HEADS) * int(GROUP) * int(HEAD))
FIXED = ("part", )
PEERS = ("part", )


def regions(splits: int) -> tuple[tuple[str, int], ...]:
    heads, head = int(Q_HEADS), int(HEAD)
    if splits > int(PART_SPLITS):
        raise ValueError(f"{splits} splits a KV head: part holds {int(PART_SPLITS)}")
    return (("part", MAX_ROWS * int(PART_ROW_WORDS) // 2),  # zero-sentinel words (see FIXED), 2 a pair
            ("lse", splits * heads),  # FP32 tagged pairs
            ("z", heads * head // 2),  # BF16 pairs
            )


def multi_splits(rows: int, window: int) -> int:
    """A ``multi_req`` plan's attn tasks a KV head: 128 on a full layer (256 CTAs); on a sliding layer 16 a row up
    to 128 (a row's window is 16 chunks; fewer, longer tasks merge faster)."""
    return 128 if window == 0 else min(128, 16 * rows)


def stages(bases: dict[str, int], splits: int, rows: int, multi_req: bool = False, chain: int = 1,
           ag: int = 1) -> tuple[Stage, ...]:
    """Head, attn and merge of ``rows`` token rows (requests of ``chain`` tokens), placed by ``bases``.

    ``multi_req``: the rows are individual one-token requests (``chain`` 1), each with its own length, page-table
    row, KV slot and window; attn runs ``2 * splits`` tasks in all, ``splits`` per KV head shared out over the rows
    by their keys (:func:`_row_splits`); the attn and merge stages then take ``MULTI``. ``ag`` > 1: an attn task
    runs ``ag`` splits (:func:`aog_stage`)."""
    head, attn, merge = placement(bases, ("head", "attn", "merge"))
    proj = ("qkvg", )
    if multi_req:
        if chain != 1:
            raise ValueError("multi-request rows are one token a request (chain 1)")
        if splits < rows:
            raise ValueError(f"{splits} splits a KV head cannot give each of {rows} rows one")
    attn_tasks = int(KV_HEADS) * splits if multi_req else rows // chain * int(KV_HEADS) * splits
    if ag > 1:
        if multi_req or splits % ag:
            raise ValueError(f"{splits} splits a request do not form tasks of {ag}")
        attn_tasks //= ag
    return (
        Stage("head",
              int(HEAD_TASKS) * rows, head, reads=proj),
        Stage("attn", attn_tasks, attn, reads=proj, writes=("part", "lse")),
        Stage("merge",
              int(MERGE_TASKS) * rows, merge, reads=("part", "lse", "gate"), writes=("z", )),
    )


# --- layouts ----------------------------------------------------------------------------------------------------------


@triton.constexpr_function
def _pair_layout(rank, nw, shape):
    """Index layouts of polls of projection pairs, the last axis (half 0 even, half 0 odd,
    half 1 even, half 1 odd) in one thread. ``rank`` 2: ``[32 pairs, 4]``; 3: ``[heads, 32 pairs, 4]``."""
    if rank == 2:
        return glayout(gl.BlockedLayout([1, 4], [64, 1], [nw, 1], [1, 0]), shape)
    return glayout(gl.BlockedLayout([1, 1, 4], [2, 32, 1], [nw, 1, 1], [2, 1, 0]), shape)


@triton.constexpr_function
def _qm(C):
    """MFMA rows: one per (row, q head) of a request's ``C`` rows, at least 16."""
    n = int(C) * int(GROUP)  # the next power of two, inline (as _tlx.next_pow2)
    return max(16, 1 << (n - 1).bit_length())


@triton.constexpr_function
def _mfma(nw, QM, K):
    """The QK (``K`` 32) and PV (``K`` 16) MFMA layouts of ``QM`` rows: from 32 rows the warps split the rows in two
    and the keys in ``nw / 2``."""
    rw = 2 if int(QM) >= 32 else 1
    return tlx.amd_mfma_layout(version=4, instr_shape=[16, 16, K], transposed=True, warps_per_cta=[rw, nw // rw])


@triton.constexpr_function
def _copy_layout(nw, bits, shape):
    """Rows of a ``[BN, 64]`` chunk of K or V for the direct-to-LDS copies: 16 bytes a thread."""
    per = 128 // bits
    return glayout(gl.BlockedLayout([1, per], [64 // (64 // per), 64 // per], [nw, 1], [1, 0]), shape)


@triton.constexpr_function
def _mfma_g(nw, QM, K, groups=0):
    """:func:`_mfma` (``groups`` 0) or :func:`_group_layout` as a Gluon layout, for the zero-sentinel and pair
    stores' asm (which takes a linear layout): the same distribution as the native one, so pinning to it moves
    nothing."""
    if int(groups):
        g = int(groups)
        return gl.amd.AMDMFMALayout(version=4, instr_shape=[16, 16, int(K)], transposed=True,
                                    warps_per_cta=[g, int(nw) // g, 1])
    rw = 2 if int(QM) >= 32 else 1
    return gl.amd.AMDMFMALayout(version=4, instr_shape=[16, 16, int(K)], transposed=True,
                                warps_per_cta=[rw, int(nw) // rw])


@triton.constexpr_function
def _pv_g(nw, QM, groups=0):
    return GL(_mfma_g(nw, QM, 16, groups))


@triton.constexpr_function
def _lse_g(nw, QM, groups=0):
    """The lse rows' layout: the qk MFMA layout's rows (``tlx.slice_layout(qk, 1)``; with key groups
    ``tlx.slice_layout(qk3, 2)``)."""
    return GL(gl.SliceLayout(2 if int(groups) else 1, _mfma_g(nw, QM, 32, groups)))


@triton.constexpr_function
def _group_layout(nw, K, G=2):
    """``[key group, row, ...]`` MFMA layouts: ``G`` key groups of ``nw / G`` warps."""
    G = int(G)
    return tlx.amd_mfma_layout(version=4, instr_shape=[16, 16, K], transposed=True, warps_per_cta=[G, nw // G, 1])


@triton.constexpr_function
def _k_ring_layout(bits):
    """The K ring's layout: an FP8 row's 16-byte blocks XOR-swizzled by ``(key // 4) % 4``; a BF16 row plain (the
    default unswizzled shared layout)."""
    if bits == 8:
        return tlx.swizzled_shared_layout_encoding(16, 4, 4, [1, 0], [1, 1], [1, 1], [1, 1], [1, 0])
    return tlx.swizzled_shared_layout_encoding(1, 1, 1, [1, 0], [1, 1], [1, 1], [1, 1], [1, 0])


@triton.constexpr_function
def _page_copy_layout(nw):
    """A ``[PAGE, 64]`` BF16 tile of one page: 16 bytes a thread."""
    return glayout(gl.BlockedLayout([1, 8], [64 // nw, 8], [nw, 1], [1, 0]), [64, 64])


@triton.constexpr_function
def _groups_layout(nw, G, QM):
    """``[G, QM, 64]`` with the key-group axis in each thread: the groups' LDS merge (:func:`_group_keys`
    ``LDS_MERGE``) sums it in registers."""
    G, QM = int(G), int(QM)
    lanes_c = 32
    lanes_r = 64 // lanes_c
    per_c = 64 // lanes_c
    return glayout(gl.BlockedLayout([G, 1, per_c], [1, lanes_r, lanes_c], [1, nw, 1], [2, 1, 0]), [G, QM, 64])


@triton.constexpr_function
def _merge_layout(nw, shape):
    return glayout(gl.BlockedLayout([1, 1], [2, 32], [nw, 1], [1, 0]), shape)


@triton.constexpr_function
def _gate_layout(nw):
    return glayout(gl.BlockedLayout([1, 2], [64, 1], [nw, 1], [1, 0]), [64, 2])


# --- head ---------------------------------------------------------------------------------------------------------


@triton.jit
def _pair_index(pair, e, N: tl.constexpr, row0):
    """Partial-sum indices of values ``row0 + 2 pair`` and ``+ 1`` of a projection region of ``N`` rows a K half
    (``e``: the last axis)."""
    return (e // 2) * N + row0 + 2 * pair + e % 2


@triton.jit
def _pair_values(got, e, AX: tl.constexpr):
    """(even, odd) BF16-rounded values (FP32) from the polled partial sums of :func:`_pair_index`: half 0 plus half
    1."""
    x = got.to(tl.float32, bitcast=True)
    lo = tl.sum(tl.where(e % 2 == 0, x, 0.0), axis=AX)
    hi = tl.sum(tl.where(e % 2 == 1, x, 0.0), axis=AX)
    return lo.to(tl.bfloat16).to(tl.float32), hi.to(tl.bfloat16).to(tl.float32)


@triton.jit
def _norm_rope(lo, hi, gain, cos_sin, pos, j, ROPE: tl.constexpr):
    """Per-head RMS norm over the 64 values (pairs ``j``), then RoPE, in FP32."""
    inv = tl.rsqrt(tl.sum(lo * lo + hi * hi, axis=0) / HEAD + EPS)
    lo = lo * inv * gain
    hi = hi * inv * gain
    if ROPE:
        # Buffer loads: the Coalesce pass would re-lay out a tt.load.
        c = tlx.buffer_load(cos_sin, pos * HEAD + j)
        s = tlx.buffer_load(cos_sin, pos * HEAD + HEAD // 2 + j)
        lo, hi = tl.fma(lo, c, -(hi * s)), tl.fma(hi, c, lo * s)
    return lo, hi


@triton.jit
def head_stage(mb, task, seq_len, slot, k_cache, v_cache, cos_sin, ROPE: tl.constexpr, KV_PAGE: tl.constexpr = PAGE):
    """Head task ``task``: k head ``task % 2`` of row ``task // 2`` to the KV cache. The projection comes from the
    launch's qkvg tasks.

    Args:
        seq_len: int32 ``[rows]``: ``L + 1`` for the row's token at position ``L``.
        slot: int32 ``[rows]``: KV cache slot of the row's token.
        k_cache, v_cache: BF16 or FP8 e4m3 (unit scale) ``[slots, 2, 64]``.
        cos_sin: FP32 ``[positions, 64]``: ``cos`` of the 32 pairs, then ``sin`` (unused unless ``ROPE``).
    """
    row, g = schedule.row_task(task, HEAD_TASKS)
    mb = mb.row(row)
    NW: tl.constexpr = tlx.num_warps()
    pl: tl.constexpr = _pair_layout(2, NW, [HEAD // 2, 4])
    e = tl.arange(0, 4)[None, :]
    pos = tl.load(seq_len + row) - 1
    row_slot = tl.load(slot + row)
    k_at = tlx.require_layout(_pair_index(tl.arange(0, HEAD // 2)[:, None], e, GATE_ROW, K_ROW + g * HEAD), pl)
    v_at = tlx.require_layout(_pair_index(tl.arange(0, HEAD // 2)[:, None], e, GATE_ROW, V_ROW + g * HEAD), pl)
    kw, vw = mb.poll_many(("qkvg", "qkvg"), (k_at, v_at), (regs_per_thread(pl), regs_per_thread(pl)))
    kv_dtype: tl.constexpr = k_cache.dtype.element_ty
    jl: tl.constexpr = tlx.slice_layout(pl, 1)
    j = tlx.require_layout(tl.arange(0, HEAD // 2), jl)
    slot_at = row_slot.to(tl.int64) * KV_STRIDE + 2 * j
    lo, hi = _pair_values(kw, e, 1)
    lo, hi = _norm_rope(lo, hi, 1.0, cos_sin, pos, j, ROPE)
    # The cache keeps the rotated k and the raw v, each rounded once. The stored values are pinned, so the stores
    # stay in the pair layout (Coalesce honours a pinned store value).
    at = slot_at + g * HEAD
    tl.store(k_cache + at, tlx.require_layout(_to_cache(lo, kv_dtype, KV_PAGE), jl))
    tl.store(k_cache + at + 1, tlx.require_layout(_to_cache(hi, kv_dtype, KV_PAGE), jl))
    vlo, vhi = _pair_values(vw, e, 1)
    tl.store(v_cache + at, tlx.require_layout(_to_cache(vlo, kv_dtype, KV_PAGE), jl))
    tl.store(v_cache + at + 1, tlx.require_layout(_to_cache(vhi, kv_dtype, KV_PAGE), jl))


@triton.jit
def _to_cache(x, kv_dtype: tl.constexpr, KV_PAGE: tl.constexpr):
    """FP32 ``x`` as the cache holds it. A cache in 64-key pages (``KV_PAGE`` 64): one rounding to its dtype.
    SGLang's serving cache (``KV_PAGE`` 16, FP8 e4m3 at unit scale): as SGLang stores the model's BF16 k and v
    (``set_kv_buffer``: ``cache_k.to(float8_e4m3fn)``) and as a fused KV write stores them (``clamp_fp8`` then
    ``cvt_pk_fp8_f32``): the BF16 value, saturated to +-448, rounded to nearest even. That conversion is integer
    ops (``fp8.e4m3_bits``): a convert instruction would set the wave's FP16_OVFL mode bit for the rest of the
    launch."""
    if KV_PAGE == PAGE:
        y = x.to(kv_dtype)
    else:
        y = e4m3_bits(x.to(tl.bfloat16).to(tl.float32)).to(kv_dtype, bitcast=True)
    return y


# --- multi-request rows (MULTI) -----------------------------------------------------------------------------------


@triton.jit
def _row_splits(seq_len, ROWS: tl.constexpr, SPLITS: tl.constexpr, WINDOW: tl.constexpr):
    """``(r, n)``: the attn tasks of a KV head, ``SPLITS`` in all, shared out over ``ROWS`` single-token requests by
    their keys (the cached keys in the row's window plus its own): row ``r`` takes ``n[r] = 1 + (SPLITS - ROWS) *
    keys[r] // total`` and the row with the most keys (the first such) the remainder too, so ``sum(n) == SPLITS``.
    Every attn and merge task computes the same ``n`` from ``seq_len``."""
    RP: tl.constexpr = next_pow2(ROWS)
    r = tl.arange(0, RP)
    L0 = tl.load(seq_len + r, mask=r < ROWS, other=1) - 1
    if WINDOW == 0:
        first = tl.zeros_like(L0)
    else:
        first = tl.maximum(L0 - WINDOW + 1, 0)
    keys = tl.where(r < ROWS, L0 - first + 1, 0)
    total = tl.sum(keys, axis=0).to(tl.int64)
    n = tl.where(r < ROWS, 1 + ((SPLITS - ROWS) * keys.to(tl.int64) // total).to(tl.int32), 0)
    top = tl.argmax(keys, axis=0, tie_break_left=True)
    n = n + tl.where(r == top, SPLITS - tl.sum(n, axis=0), 0)
    return r, n


@triton.jit
def _multi_task(seq_len, task, ROWS: tl.constexpr, SPLITS: tl.constexpr, WINDOW: tl.constexpr):
    """``(row, g, s, n)`` of attn task ``task`` of a ``MULTI`` plan: KV head ``g = task // SPLITS``, and the
    ``k = task % SPLITS``-th task of that head: split ``s`` of the ``n`` splits of row ``row`` (rows in order)."""
    g = task // SPLITS
    k = task % SPLITS
    r, n = _row_splits(seq_len, ROWS, SPLITS, WINDOW)
    end = tl.cumsum(n, axis=0)
    # Uniform (SGPRs): the page-table row, and the copies' bounds, derive from them.
    row = wave_uniform_i32(tl.sum((end <= k).to(tl.int32), axis=0))
    start = wave_uniform_i32(tl.sum(tl.where(r < row, n, 0), axis=0))
    nr = wave_uniform_i32(tl.sum(tl.where(r == row, n, 0), axis=0))
    return row, g, k - start, nr


# --- attn ---------------------------------------------------------------------------------------------------------


@triton.jit
def _chunk_keys(c0, hi, cl: tl.constexpr):
    """Key positions of chunk ``c0 ..``, one per row of ``cl``. Positions from ``hi`` repeat the split's last key (or
    key 0): their scores are masked to -inf."""
    j = c0 + tlx.require_layout(tl.arange(0, BN), tlx.slice_layout(cl, 1))
    return tl.maximum(tl.minimum(j, hi - 1), 0)


@triton.jit
def _load_pages(table, c0, hi, cl: tl.constexpr, KV_PAGE: tl.constexpr = PAGE):
    """The pages of chunk ``c0 ..``'s keys. A plain (not volatile) load, issued before the copies of the chunk ahead
    of the one it locates (loads retire in issue order). A buffer load, so it stays in ``cl``'s rows (Coalesce would
    re-lay out a tt.load)."""
    return tlx.buffer_load(table, _chunk_keys(c0, hi, cl) // KV_PAGE)


@triton.jit
def _issue_kv(k_ring, v_ring, slot, page, k_cache, v_cache, g, c0, hi, cl: tl.constexpr, KV_PAGE: tl.constexpr = PAGE):
    """Copy chunk ``c0 ..``'s keys and values ``[BN, 64]`` at ``page`` into ring slot ``slot``, as one commit group,
    straight to LDS. A chunk past the split's end copies the split's last key again (its scores are masked)."""
    j = _chunk_keys(c0, hi, cl)
    row = (page.to(tl.int64) * KV_PAGE + j % KV_PAGE) * KV_STRIDE + g * HEAD
    at = tlx.require_layout(row[:, None] + tl.arange(0, HEAD)[None, :], cl)
    tlx.async_load(k_cache + at, tlx.local_view(k_ring, slot))
    tlx.async_load(v_cache + at, tlx.local_view(v_ring, slot))
    tlx.async_load_commit_group()


@triton.jit
def _softmax_step(q, keys, values, valid, m, l, acc, qk: tl.constexpr, pv: tl.constexpr, p_layout: tl.constexpr,
                  P2: tl.constexpr = False):
    """One chunk of the online base-2 softmax: ``keys [64, N]`` and ``values [N, 64]`` (operand layouts), where
    ``valid [QM, N]``. ``P2``: P goes to the PV MFMA as two BF16 terms (``hi = bf16(p)``, ``lo = bf16(p - hi)``), so
    its rounding error is ~2^-17 instead of ~2^-9 (the MULTI path, whose splits run more keys each)."""
    scores = tlx.require_layout(tl.zeros([q.shape[0], keys.shape[1]], tl.float32), qk)
    scores = tl.dot(q, keys, scores)
    # The condition is pinned: an unpinned helper-argument condition of a select on the MFMA result sends
    # TLX's layout reconciliation (TritonTLXFixup) into a loop.
    scores = tl.where(tlx.require_layout(valid, qk), scores * QK_SCALE, float("-inf"))
    m_new = tl.maximum(m, tl.max(scores, axis=1))
    m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
    alpha = tl.exp2(m - m_safe)
    p = tl.exp2(scores - m_safe[:, None])
    l = l * alpha + tl.sum(p, axis=1)
    pvv = tlx.require_layout(tl.zeros(acc.shape, tl.float32), pv)
    if P2:
        p_hi = p.to(tl.bfloat16)
        pvv = tl.dot(tlx.require_layout(p_hi, p_layout), values, pvv)
        pvv = tl.dot(tlx.require_layout((p - p_hi.to(tl.float32)).to(tl.bfloat16), p_layout), values, pvv)
    else:
        pvv = tl.dot(tlx.require_layout(p.to(tl.bfloat16), p_layout), values, pvv)
    acc = acc * tlx.require_layout(alpha, tlx.slice_layout(pv, 1))[:, None] + pvv
    return m_new, l, tlx.require_layout(acc, pv)


@triton.jit
def _group_softmax_step(q, keys, values, valid, m, l, acc, qk3: tl.constexpr, pv3: tl.constexpr, p_layout: tl.constexpr,
                        MASK: tl.constexpr, P2: tl.constexpr = False):
    """:func:`_softmax_step` of every key group's own keys: ``q [G, QM, 64]``, ``keys [G, 64, KW]``, ``values [G, KW,
    64]``, ``valid [G, QM, KW]`` (used only when ``MASK``)."""
    scores = tlx.require_layout(tl.zeros([q.shape[0], q.shape[1], keys.shape[2]], tl.float32), qk3)
    scores = tl.dot(q, keys, scores)
    if MASK:
        scores = tl.where(tlx.require_layout(valid, qk3), scores * QK_SCALE, float("-inf"))  # condition pinned
    else:
        scores = scores * QK_SCALE
    m_new = tl.maximum(m, tl.max(scores, axis=2))
    m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
    alpha = tl.exp2(m - m_safe)
    p = tl.exp2(scores - m_safe[:, :, None])
    l = l * alpha + tl.sum(p, axis=2)
    pvv = tlx.require_layout(tl.zeros(acc.shape, tl.float32), pv3)
    if P2:  # as _softmax_step's
        p_hi = p.to(tl.bfloat16)
        pvv = tl.dot(tlx.require_layout(p_hi, p_layout), values, pvv)
        pvv = tl.dot(tlx.require_layout((p - p_hi.to(tl.float32)).to(tl.bfloat16), p_layout), values, pvv)
    else:
        pvv = tl.dot(tlx.require_layout(p.to(tl.bfloat16), p_layout), values, pvv)
    acc = acc * tlx.require_layout(alpha, tlx.slice_layout(pv3, 2))[:, :, None] + pvv
    return m_new, l, tlx.require_layout(acc, pv3)


@triton.jit
def _group_keys(q, k_ring, v_ring, table, k_cache, v_cache, g, lo, hi, pages, cl: tl.constexpr, m, l, acc,
                qk: tl.constexpr, pv: tl.constexpr, KV_PAGE: tl.constexpr, G: tl.constexpr, P2: tl.constexpr):
    """Each warp processes its share of a decode request's key split. Merge their softmax states through LDS."""
    NW: tl.constexpr = tlx.num_warps()
    QM: tl.constexpr = q.shape[0]
    KW: tl.constexpr = BN // G
    qk3: tl.constexpr = _group_layout(NW, 32, G)
    pv3: tl.constexpr = _group_layout(NW, 16, G)
    q3l: tl.constexpr = tlx.dot_operand_layout(0, qk3, 8)
    k3: tl.constexpr = tlx.dot_operand_layout(1, qk3, 8)
    p3: tl.constexpr = tlx.dot_operand_layout(0, pv3, 4)
    v3: tl.constexpr = tlx.dot_operand_layout(1, pv3, 4)
    # Every group's copy of q: one conversion, then a broadcast in registers.
    q_w = tlx.require_layout(q, tlx.slice_layout(q3l, 0))
    q_w = tlx.require_layout(q_w[None, :, :] + tlx.require_layout(tl.zeros([G, QM, HEAD], tl.bfloat16), q3l), q3l)
    ww = tlx.require_layout(tl.arange(0, G), tlx.slice_layout(tlx.slice_layout(qk3, 2), 1))[:, None, None]
    jw = tlx.require_layout(tl.arange(0, KW), tlx.slice_layout(tlx.slice_layout(qk3, 1), 0))[None, None, :]
    m_w = tlx.require_layout(tl.full([G, QM], float("-inf"), tl.float32), tlx.slice_layout(qk3, 2))
    l_w = tlx.require_layout(tl.zeros([G, QM], tl.float32), tlx.slice_layout(qk3, 2))
    acc_w = tlx.require_layout(tl.zeros([G, QM, HEAD], tl.float32), pv3)
    pages = tlx.require_layout(pages, tlx.slice_layout(cl, 1))  # pinned, as in _ring_keys
    i = 0
    for c0 in range(lo, hi, BN):
        valid = c0 + ww * KW + jw < hi  # [G, 1, KW]: every row attends every key
        barrier()
        pages3 = _load_pages(table, c0 + 3 * BN, hi, cl, KV_PAGE)
        _issue_kv(k_ring, v_ring, (i + 2) % NBUF, pages, k_cache, v_cache, g, c0 + 2 * BN, hi, cl, KV_PAGE)
        pages = pages3
        tlx.async_load_wait_group(2)
        barrier()
        kbuf = tlx.local_reshape(tlx.local_view(k_ring, i % NBUF), [G, KW, HEAD])
        keys = tlx.local_load(tlx.local_trans(kbuf, (0, 2, 1)), layout=k3)
        values = tlx.local_load(tlx.local_reshape(tlx.local_view(v_ring, i % NBUF), [G, KW, HEAD]), layout=v3)
        keys = keys.to(tl.bfloat16)  # an FP8 cache's widen exactly
        values = values.to(tl.bfloat16)
        # Only the split's last chunk has keys past its end.
        if c0 + BN > hi:
            m_w, l_w, acc_w = _group_softmax_step(q_w, keys, values, valid, m_w, l_w, acc_w, qk3, pv3, p3, True, P2)
        else:
            m_w, l_w, acc_w = _group_softmax_step(q_w, keys, values, valid, m_w, l_w, acc_w, qk3, pv3, p3, False, P2)
        i += 1
    tlx.async_load_wait_group(0)
    l3: tl.constexpr = _groups_layout(NW, G, QM)
    l2: tl.constexpr = tlx.slice_layout(l3, 2)
    m_buf = tlx.local_view(tlx.local_alloc((G, QM), tl.float32, 1), 0)
    l_buf = tlx.local_view(tlx.local_alloc((G, QM), tl.float32, 1), 0)
    a_buf = tlx.local_view(tlx.local_alloc((G, QM, HEAD), tl.float32, 1), 0)
    tlx.local_store(m_buf, m_w)
    tlx.local_store(l_buf, l_w)
    tlx.local_store(a_buf, acc_w)
    barrier()
    m_all = tlx.local_load(m_buf, layout=l2)
    l_all = tlx.local_load(l_buf, layout=l2)
    a_all = tlx.local_load(a_buf, layout=l3)
    m_max = tl.max(m_all, axis=0)
    m_safe = tl.where(m_max == float("-inf"), 0.0, m_max)
    scale = tl.exp2(m_all - m_safe[None, :])
    l_sum = tl.sum(l_all * scale, axis=0)
    acc_sum = tl.sum(a_all * scale[:, :, None], axis=0)
    return (tlx.require_layout(m_max, tlx.slice_layout(qk, 1)), tlx.require_layout(l_sum, tlx.slice_layout(qk, 1)),
            tlx.require_layout(acc_sum, pv))


@triton.jit
def _ring_keys(q, k_ring, v_ring, table, k_cache, v_cache, g, lo, hi, pages, cl: tl.constexpr, row_first, m, l, acc,
               qk: tl.constexpr, pv: tl.constexpr, KV_PAGE: tl.constexpr = PAGE, P2: tl.constexpr = False):
    """The cached keys ``lo .. hi`` in chunks of ``BN`` through the ring (it holds chunks 0 and 1, ``pages`` locates
    chunk 2), every warp on its share of each chunk. Returns ``m``, ``l`` and ``acc`` with the keys folded in."""
    k_layout: tl.constexpr = tlx.dot_operand_layout(1, qk, 8)
    v_layout: tl.constexpr = tlx.dot_operand_layout(1, pv, 4)
    p_layout: tl.constexpr = tlx.dot_operand_layout(0, pv, 4)
    # The loop-carried arguments are pinned again here: a helper argument as a loop's initial value sends
    # TLX's layout reconciliation (TritonTLXFixup) into a loop.
    m = tlx.require_layout(m, tlx.slice_layout(qk, 1))
    l = tlx.require_layout(l, tlx.slice_layout(qk, 1))
    acc = tlx.require_layout(acc, pv)
    pages = tlx.require_layout(pages, tlx.slice_layout(cl, 1))
    i = 0
    for c0 in range(lo, hi, BN):
        js = c0 + tlx.require_layout(tl.arange(0, BN), tlx.slice_layout(qk, 0))
        valid = (js[None, :] < hi) & (js[None, :] >= row_first[:, None])
        # Every wave is done with the slot the next copy refills (chunk i - 1's); then the pages of chunk i + 3 and
        # chunk i + 2's copies (at pages loaded before chunk i + 1's) go before this chunk's math.
        barrier()
        # Chunk i + 2's copies only if the split has its keys (a one-chunk split has none: they would be clamped
        # copies the wait below then holds the chunk's math for).
        if c0 + 2 * BN < hi:
            pages3 = _load_pages(table, c0 + 3 * BN, hi, cl, KV_PAGE)
            _issue_kv(k_ring, v_ring, (i + 2) % NBUF, pages, k_cache, v_cache, g, c0 + 2 * BN, hi, cl, KV_PAGE)
            pages = pages3
            tlx.async_load_wait_group(2)
        else:
            pages = tlx.require_layout(pages, tlx.slice_layout(cl, 1))
            tlx.async_load_wait_group(0)
        barrier()
        keys = tlx.local_load(tlx.local_trans(tlx.local_view(k_ring, i % NBUF)), layout=k_layout)
        values = tlx.local_load(tlx.local_view(v_ring, i % NBUF), layout=v_layout)
        keys = keys.to(tl.bfloat16)
        values = values.to(tl.bfloat16)
        m, l, acc = _softmax_step(q, keys, values, valid, m, l, acc, qk, pv, p_layout, P2)
        i += 1
    # No copy may still write LDS when the launch moves on.
    tlx.async_load_wait_group(0)
    return m, l, acc


@triton.jit
def _put_part(mb, row, part, values, mask, LAYOUT: tl.constexpr):
    """Store FP32 ``values`` as zero-sentinel words at word ``part`` of row ``row``'s ``part`` (in ``LAYOUT``), with
    no wait: each word is its own flag. ``mb`` is the launch's mailbox (``part`` is a fixed region)."""
    at = row * PART_ROW_WORDS + part
    # A thread's words come in runs of 4 head columns of one row (the MFMA layout): one 16-byte store a run. The mask
    # selects rows only (its column term is always true), so it is one value across a run: UNIFORM.
    mb.zs_store_pinned("part", at, values, LAYOUT, mask, RUN4=True, UNIFORM=True)


@triton.jit
def attn_stage(mb, task, seq_len, table, table_stride, k_cache, v_cache, cos_sin, ROPE: tl.constexpr,
               SPLITS: tl.constexpr, WINDOW: tl.constexpr, KV_PAGE: tl.constexpr = PAGE, MULTI: tl.constexpr = False,
               OWN8: tl.constexpr = False):
    """Attn task ``task`` = (request ``task // (2 SPLITS)``, KV head, split) of every row of the request; with
    ``MULTI`` (a ``multi_req`` plan: one-token requests) (KV head, ``k``-th of its ``SPLITS`` tasks) = (row, head,
    split) by :func:`_multi_task`, the row's splits as many as its share.

    Args:
        seq_len: int32 ``[rows]``, as head_stage takes it (the request's first row's is read).
        table: int32 page tables of the requests, one row each (``PAGE`` tokens a page), ``table_stride`` apart.
        cos_sin, ROPE: As head_stage takes them.
        WINDOW: Attended positions of a sliding layer, 0 on a full layer.
        KV_PAGE: Tokens a cache page: 64, or 16 (SGLang's serving FP8 cache, see :func:`_to_cache`).
        MULTI: One-token requests with their tasks shared out by keys (see above).
        OWN8: The launch's tokens are a part of their own (:func:`own8_stage`): no split attends them.
    """
    C: tl.constexpr = schedule.chain(mb.plan)
    tl.static_assert(C <= 16, "the launch's keys of a request are one tile of 16")
    QM: tl.constexpr = _qm(C)
    KT: tl.constexpr = 16  # the launch's keys of the request, padded to an MFMA tile
    NW: tl.constexpr = tlx.num_warps()
    tl.static_assert(WINDOW > 0 or QM == 16, "a full layer's verify attention runs in aog_stage")
    if MULTI:
        tl.static_assert(C == 1, "multi-request rows are one token a request")
        req, g, s, nsplit = _multi_task(seq_len, task, schedule.rows(mb.plan), SPLITS, WINDOW)
    else:
        req = task // (KV_HEADS * SPLITS)
        g = task % (KV_HEADS * SPLITS) // SPLITS
        s = task % SPLITS
    base = req * C  # the request's first row
    table = table + req.to(tl.int64) * table_stride
    qk: tl.constexpr = _mfma(NW, QM, 32)
    pv: tl.constexpr = _mfma(NW, QM, 16)
    q_layout: tl.constexpr = tlx.dot_operand_layout(0, qk, 8)
    p_layout: tl.constexpr = tlx.dot_operand_layout(0, pv, 4)
    v_layout: tl.constexpr = tlx.dot_operand_layout(1, pv, 4)

    L0 = tl.load(seq_len + base) - 1
    # The cached keys of the splits end just before L0.
    if WINDOW == 0:
        first = 0
    else:
        first = tl.maximum(L0 - WINDOW + 1, 0)
    if MULTI:
        per = (L0 - first + nsplit - 1) // nsplit
    else:
        per = (L0 - first + SPLITS - 1) // SPLITS
    tl.static_assert(KV_PAGE == PAGE or k_cache.dtype.element_ty.primitive_bitwidth == 8,
                     "a 16-token page is SGLang's FP8 cache")
    lo = first + s * per
    hi = tl.minimum(lo + per, L0)
    # The first two chunks' copies go before the poll: they do not depend on this launch.
    kv_dtype: tl.constexpr = k_cache.dtype.element_ty
    k_ring = tlx.local_alloc((BN, HEAD), kv_dtype, NBUF, layout=_k_ring_layout(kv_dtype.primitive_bitwidth))
    v_ring = tlx.local_alloc((BN, HEAD), kv_dtype, NBUF)
    cl: tl.constexpr = _copy_layout(NW, kv_dtype.primitive_bitwidth, [BN, HEAD])
    page0 = _load_pages(table, lo, hi, cl, KV_PAGE)
    page1 = _load_pages(table, lo + BN, hi, cl, KV_PAGE)
    pages = _load_pages(table, lo + 2 * BN, hi, cl, KV_PAGE)
    _issue_kv(k_ring, v_ring, 0, page0, k_cache, v_cache, g, lo, hi, cl, KV_PAGE)
    _issue_kv(k_ring, v_ring, 1, page1, k_cache, v_cache, g, lo + BN, hi, cl, KV_PAGE)

    # q of the 8 heads of every row, and the launch's k and v. A thread holds one pair, 32 lanes a head: the norm sums
    # in head_stage's order.
    q3: tl.constexpr = _pair_layout(3, NW, [QM, HEAD // 2, 4])
    k3: tl.constexpr = _pair_layout(3, NW, [KT, HEAD // 2, 4])
    qr = tl.arange(0, QM)[:, None]
    qp = tl.arange(0, HEAD // 2)[None, :]
    eq = tl.arange(0, 4)[None, None, :]
    if C > 1:
        q_tok = tl.minimum(qr // GROUP, C - 1)  # each MFMA row's token in its request (padding rows repeat the last)
    q_head = qr % GROUP
    if C == 1:
        # Repeat the current token's key and value across the padded tile.
        k_rows = tl.zeros((KT, 1), tl.int32)
    else:
        k_tok = tl.minimum(tl.arange(0, KT)[:, None], C - 1)  # the launch's keys, the last repeated across the tile
    if ROPE:
        # The RoPE rows load before the poll: a load after a poll would start only when the poll returns. Buffer
        # loads: the Coalesce pass would re-lay out a tt.load.
        ql_q: tl.constexpr = tlx.slice_layout(q3, 2)
        ql_k: tl.constexpr = tlx.slice_layout(k3, 2)
        if C == 1:
            cq = tlx.buffer_load(cos_sin, tlx.require_layout(L0 * HEAD + qp, ql_q))
            sq = tlx.buffer_load(cos_sin, tlx.require_layout(L0 * HEAD + HEAD // 2 + qp, ql_q))
            ck = tlx.buffer_load(cos_sin, tlx.require_layout(L0 * HEAD + k_rows + qp, ql_k))
            sk = tlx.buffer_load(cos_sin, tlx.require_layout(L0 * HEAD + HEAD // 2 + k_rows + qp, ql_k))
        else:  # each row and key at its token's position
            cq = tlx.buffer_load(cos_sin, (L0 + q_tok) * HEAD + qp)
            sq = tlx.buffer_load(cos_sin, (L0 + q_tok) * HEAD + HEAD // 2 + qp)
            ck = tlx.buffer_load(cos_sin, (L0 + k_tok) * HEAD + qp)
            sk = tlx.buffer_load(cos_sin, (L0 + k_tok) * HEAD + HEAD // 2 + qp)
    q_at = _pair_index(qp[:, :, None], eq, GATE_ROW, ((g * GROUP + q_head) * HEAD)[:, :, None])
    if C == 1:
        k_at = _pair_index(qp[:, :, None], eq, GATE_ROW, K_ROW + g * HEAD) + k_rows[:, :, None]
        v_at = _pair_index(qp[:, :, None], eq, GATE_ROW, V_ROW + g * HEAD) + k_rows[:, :, None]
    else:
        k_at = _pair_index(qp[:, :, None], eq, GATE_ROW, K_ROW + g * HEAD)
        v_at = _pair_index(qp[:, :, None], eq, GATE_ROW, V_ROW + g * HEAD)
    # Only the last split attends the launch's tokens (below), so only it polls and prepares their k and v.
    if MULTI:
        last_kv = s == nsplit - 1
    else:
        last_kv = (s == SPLITS - 1) & (not OWN8)  # with OWN8, own8_stage takes the launch's tokens
    got_k = tlx.require_layout(tl.zeros([KT, HEAD // 2, 4], tl.int32), k3)
    got_v = got_k
    k_row = mb.row_offset(req) if C == 1 else mb.row_offset(base + k_tok)[:, :, None]
    k_idx = tlx.require_layout(k_row + k_at, k3)
    v_idx = tlx.require_layout(k_row + v_at, k3)
    # q's rows: the request's row (one token a request), else each MFMA row's token's row.
    if last_kv:
        q_row = mb.row_offset(req) if C == 1 else mb.row_offset(base + q_tok)[:, :, None]
        got_q, got_k, got_v = mb.poll_many(
            ("qkvg", "qkvg", "qkvg"),
            (
                tlx.require_layout(q_row + q_at, q3),
                k_idx,
                v_idx,
            ),
            (regs_per_thread(q3), regs_per_thread(k3), regs_per_thread(k3)),
        )
    else:
        q_row = mb.row_offset(req) if C == 1 else mb.row_offset(base + q_tok)[:, :, None]
        (got_q, ) = mb.poll_many(("qkvg", ), (tlx.require_layout(q_row + q_at, q3), ), (regs_per_thread(q3), ))
    q_lo, q_hi = _pair_values(got_q, eq, 2)
    inv_q = tl.rsqrt(tl.sum(q_lo * q_lo + q_hi * q_hi, axis=1) / HEAD + EPS)[:, None]
    q_lo = q_lo * inv_q * Q_GAIN
    q_hi = q_hi * inv_q * Q_GAIN
    if ROPE:
        q_lo, q_hi = tl.fma(q_lo, cq, -(q_hi * sq)), tl.fma(q_hi, cq, q_lo * sq)
    q = tl.reshape(tl.join(q_lo, q_hi), [QM, HEAD])
    q = tl.where(tl.arange(0, QM)[:, None] < C * GROUP, q, 0.0)
    q = tlx.require_layout(q.to(tl.bfloat16), q_layout)
    # The launch's k and v as the cache holds them: rounded once to its dtype (the last split's only).
    cur_k = tlx.local_view(tlx.local_alloc((KT, HEAD), tl.bfloat16, 1), 0)
    cur_v = tlx.local_view(tlx.local_alloc((KT, HEAD), tl.bfloat16, 1), 0)
    if last_kv:
        k_lo, k_hi = _pair_values(got_k, eq, 2)
        inv_k = tl.rsqrt(tl.sum(k_lo * k_lo + k_hi * k_hi, axis=1) / HEAD + EPS)[:, None]
        k_lo = k_lo * inv_k * 1.0
        k_hi = k_hi * inv_k * 1.0
        if ROPE:
            k_lo, k_hi = tl.fma(k_lo, ck, -(k_hi * sk)), tl.fma(k_hi, ck, k_lo * sk)
        v_lo, v_hi = _pair_values(got_v, eq, 2)
        tlx.local_store(cur_k,
                        _to_cache(tl.reshape(tl.join(k_lo, k_hi), [KT, HEAD]), kv_dtype, KV_PAGE).to(tl.bfloat16))
        tlx.local_store(cur_v,
                        _to_cache(tl.reshape(tl.join(v_lo, v_hi), [KT, HEAD]), kv_dtype, KV_PAGE).to(tl.bfloat16))

    # Row t's first attended key (a sliding layer's window).
    qi = tlx.require_layout(tl.arange(0, QM), tlx.slice_layout(qk, 1))
    if C > 1:
        qi_tok = tl.minimum(qi // GROUP, C - 1)
    if WINDOW == 0:
        row_first = tl.zeros_like(qi)
    elif C == 1:
        row_first = tl.zeros_like(qi) + L0 - WINDOW + 1
    else:
        row_first = L0 + qi_tok - WINDOW + 1
    m = tlx.require_layout(tl.full([QM], float("-inf"), tl.float32), tlx.slice_layout(qk, 1))
    l = tlx.require_layout(tl.zeros([QM], tl.float32), tlx.slice_layout(qk, 1))
    acc = tlx.require_layout(tl.zeros([QM, HEAD], tl.float32), pv)
    if MULTI:
        # A split of more than MULTI_RING_CHUNKS chunks: one key group a warp (no cross-warp step a chunk; the task's
        # rows are one token, so no window mask), merged once through LDS; a shorter one: the ring, whose fixed cost
        # is lower.
        grouped = wave_uniform_i32(((hi - lo) > MULTI_RING_CHUNKS * BN).to(tl.int32)) != 0
        if grouped:
            m, l, acc = _group_keys(q, k_ring, v_ring, table, k_cache, v_cache, g, lo, hi, pages, cl, m, l, acc, qk, pv,
                                    KV_PAGE, MULTI_GROUPS, MULTI_P2)
        else:
            m, l, acc = _ring_keys(q, k_ring, v_ring, table, k_cache, v_cache, g, lo, hi, pages, cl, row_first, m, l,
                                   acc, qk, pv, KV_PAGE, MULTI_P2)
    else:
        m, l, acc = _ring_keys(q, k_ring, v_ring, table, k_cache, v_cache, g, lo, hi, pages, cl, row_first, m, l, acc,
                               qk, pv, KV_PAGE)
    # The launch's tokens: token u is the key at L0 + u; row t attends u <= t. Only the last split attends them: on
    # the others every score of the step would be masked, so the step is the identity (alpha = 1, p = 0) and is
    # skipped (a scalar branch).
    barrier()
    u = tlx.require_layout(tl.arange(0, KT), tlx.slice_layout(qk, 0))
    if MULTI:
        last = s == nsplit - 1
    else:
        last = (s == SPLITS - 1) & (not OWN8)
    if last:
        if C == 1:
            own = (u[None, :] == 0) & (qi[:, None] >= 0)
        else:
            own = (u[None, :] <= qi_tok[:, None]) & (u[None, :] < C)
        if MULTI:
            m, l, acc = _softmax_step(q, tlx.local_load(tlx.local_trans(cur_k), layout=tlx.dot_operand_layout(1, qk,
                                                                                                              8)),
                                      tlx.local_load(cur_v, layout=v_layout), own, m, l, acc, qk, pv, p_layout,
                                      MULTI_P2)
        else:
            m, l, acc = _softmax_step(q, tlx.local_load(tlx.local_trans(cur_k), layout=tlx.dot_operand_layout(1, qk,
                                                                                                              8)),
                                      tlx.local_load(cur_v, layout=v_layout), own, m, l, acc, qk, pv, p_layout)
    l_acc = tlx.require_layout(l, tlx.slice_layout(pv, 1))
    out = acc / tl.where(l_acc > 0, l_acc, 1.0)[:, None]
    lse = tl.where(l > 0, m + tl.log2(tl.where(l > 0, l, 1.0)), float("-inf"))
    r = tlx.require_layout(tl.arange(0, QM), tlx.slice_layout(pv, 1))
    c = tlx.require_layout(tl.arange(0, HEAD), tlx.slice_layout(pv, 0))
    part = ((s * KV_HEADS + g) * GROUP + r[:, None] % GROUP) * HEAD + c[None, :]
    # Zero-sentinel part words, then the lse pairs: no wait, no flag.
    pg: tl.constexpr = _pv_g(NW, QM)
    if C == 1:
        part_row = req
    else:
        part_row = base + r[:, None] // GROUP  # each MFMA row's token's row
    _put_part(mb, part_row, gpin(part, pg), gpin(out, pg), gpin((r < C * GROUP)[:, None] & (c >= 0)[None, :], pg), pg)
    lg: tl.constexpr = _lse_g(NW, QM)
    if C == 1:
        lse_row = mb.row_offset(req)
    else:
        lse_row = mb.row_offset(base + qi // GROUP)
    mb.put_pinned("lse", gpin(lse_row + s * Q_HEADS + g * GROUP + qi % GROUP, lg), gpin(lse, lg), lg,
                  mask=gpin(qi < C * GROUP, lg))


# --- a full layer's verify attention: AOG_SPLITS splits a task ---------------------------------------------------
#
# A full layer's verify attention runs as AOG_SPLITS of attn_stage's splits a task, on CTAs 128 .. 255 (CTAs 128 .. 159
# also hold a qkvg task): warp group w (NW / AOG_SPLITS warps) runs split ``s0 + w`` with its own softmax state (the
# ``[AOG_SPLITS, QM, ...]`` key-group layouts of :func:`_group_layout`, so a step needs no cross-warp reduction), and
# publishes that split's ``part`` and ``lse`` words as attn_stage does: merge is unchanged. The task's page-table
# entries and its first ``AOG_NBUF`` steps' copies go out before the q poll (:func:`aog_prologue`): up to 8 rows also
# before the CTA's qkvg task, at 16 rows after it, and on CTAs 192 .. 255 after the code warm. A step is AOG_KW keys of
# every group's split.

AOG_SPLITS = tl.constexpr(2)
AOG_KW = tl.constexpr(64)
AOG_NBUF = tl.constexpr(2)


@triton.jit
def _key_quarters(x):
    """``x [G, QM, 64]`` as its four ``[G, QM, 16]`` key quarters, in key order. A quarter is one K step of the PV
    MFMA; the 4 quarters sit in each thread's registers."""
    G: tl.constexpr = x.shape[0]
    QM: tl.constexpr = x.shape[1]
    y = tl.reshape(tl.permute(tl.reshape(x, [G, QM, 4, 16]), [0, 1, 3, 2]), [G, QM, 16, 2, 2])
    even, odd = tl.split(y)  # quarter % 2
    q0, q2 = tl.split(even)  # quarter // 2
    q1, q3 = tl.split(odd)
    return q0, q1, q2, q3


@triton.jit
def _group_softmax(scores, valid, m, l, MASK: tl.constexpr):
    """The online softmax of every key group's own keys from their QK products ``scores [G, QM, KW]`` (``valid [G,
    QM, KW]`` used only when ``MASK``): the new running max and sum, the probabilities ``p`` and the running output's
    scale ``alpha``. :func:`_group_pv` finishes the step."""
    if MASK:
        scores = tl.where(valid, scores * QK_SCALE, float("-inf"))
    else:
        scores = scores * QK_SCALE
    m_new = tl.maximum(m, tl.max(scores, axis=2))
    m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
    alpha = tl.exp2(m - m_safe)
    p = tl.exp2(scores - m_safe[:, :, None])
    l = l * alpha + tl.sum(p, axis=2)
    return m_new, l, p, alpha


@triton.jit
def _group_pv(p, alpha, v_slot, acc, pv3: tl.constexpr, p_layout: tl.constexpr):
    """``acc alpha + p V`` for the values in LDS ``v_slot [G, KW, 64]`` (the cache's dtype): the values load a K
    step (16 keys) at a time, each right before its MFMA, instead of the whole chunk at once. The 4 MFMAs accumulate
    in key order, as one K = 64 MFMA does."""
    G: tl.constexpr = acc.shape[0]
    v3: tl.constexpr = tlx.dot_operand_layout(1, pv3, 4)
    # The accumulator and the MFMA operands are pinned: without any one of them, lowering fails.
    pvv = tlx.require_layout(tl.zeros(acc.shape, tl.float32), pv3)
    quarters = _key_quarters(p.to(tl.bfloat16))
    for t in tl.static_range(4):
        values = tlx.local_load(tlx.local_slice(v_slot, [0, 16 * t, 0], [G, 16, HEAD]), layout=v3)
        values = values.to(tl.bfloat16)  # an FP8 cache's widen exactly
        pvv = tl.dot(tlx.require_layout(quarters[t], p_layout), values, pvv)
    return acc * alpha[:, :, None] + pvv


@triton.jit
def aog_ring(k_cache, NBUF: tl.constexpr = AOG_NBUF):
    """The ring of :func:`aog_stage`: ``NBUF`` slots of ``[AOG_SPLITS * AOG_KW, 64]`` keys and values in the cache's
    dtype."""
    kv_dtype: tl.constexpr = k_cache.dtype.element_ty
    # Laid out as attn_stage's K ring: without the layout, the key copies and reads compile to other code.
    k_ring = tlx.local_alloc((AOG_SPLITS * AOG_KW, HEAD), kv_dtype, NBUF,
                             layout=_k_ring_layout(kv_dtype.primitive_bitwidth))
    v_ring = tlx.local_alloc((AOG_SPLITS * AOG_KW, HEAD), kv_dtype, NBUF)
    return k_ring, v_ring


@triton.jit
def _aog_bounds(mb, task, seq_len, table, table_stride, SPLITS: tl.constexpr):
    """``(base, g, s0, L0, per, lo0, steps, table)`` of task ``task``: KV head ``g`` of the request whose first row is
    ``base``, splits ``s0 .. s0 + AOG_SPLITS``; a split's ``per`` keys as attn_stage cuts them on a full layer, the
    task's first key ``lo0``, and its steps of AOG_KW keys."""
    C: tl.constexpr = schedule.chain(mb.plan)
    NT: tl.constexpr = SPLITS // AOG_SPLITS
    req = task // (KV_HEADS * NT)
    g = task % (KV_HEADS * NT) // NT
    s0 = task % NT * AOG_SPLITS
    base = req * C
    table = table + req.to(tl.int64) * table_stride
    L0 = tl.load(seq_len + base) - 1
    per = wave_uniform_i32((L0 + SPLITS - 1) // SPLITS)
    lo0 = wave_uniform_i32(s0 * per)
    steps = wave_uniform_i32((per + AOG_KW - 1) // AOG_KW)
    return base, g, s0, L0, per, lo0, steps, table


@triton.jit
def _aog_issue(k_ring, v_ring, slot, k_cache, v_cache, table, g, lo0, per, L0, c, KV_PAGE: tl.constexpr):
    """Step ``c``'s keys and values of every group's split into ring slot ``slot``, one commit group: slot row
    ``w AOG_KW + j`` is key ``lo0 + w per + c AOG_KW + j``, clamped to its split's last key (its score is masked)."""
    r = tl.arange(0, AOG_SPLITS * AOG_KW)
    lo_w = lo0 + r // AOG_KW * per
    hi_w = tl.minimum(lo_w + per, L0)
    j = tl.maximum(tl.minimum(lo_w + c * AOG_KW + r % AOG_KW, hi_w - 1), 0)
    page = tlx.buffer_load(table, j // KV_PAGE)
    row = (page.to(tl.int64) * KV_PAGE + j % KV_PAGE) * KV_STRIDE + g * HEAD
    at = row[:, None] + tl.arange(0, HEAD)[None, :]
    tlx.async_load(k_cache + at, tlx.local_view(k_ring, slot))
    tlx.async_load(v_cache + at, tlx.local_view(v_ring, slot))
    tlx.async_load_commit_group()


@triton.jit
def aog_prologue(mb, task, seq_len, table, table_stride, k_cache, v_cache, k_ring, v_ring, SPLITS: tl.constexpr,
                 KV_PAGE: tl.constexpr = PAGE, NBUF: tl.constexpr = AOG_NBUF):
    """Task ``task``'s first ``NBUF`` steps (those it has) into the ring. They do not depend on the launch, so they go
    out before the q poll and, up to 8 rows, before the CTA's qkvg task (``layer``)."""
    tl.static_assert(NBUF == 2, "a 2-slot ring")
    base, g, s0, L0, per, lo0, steps, table = _aog_bounds(mb, task, seq_len, table, table_stride, SPLITS)
    _aog_issue(k_ring, v_ring, 0, k_cache, v_cache, table, g, lo0, per, L0, 0, KV_PAGE)
    if steps > 1:
        _aog_issue(k_ring, v_ring, 1, k_cache, v_cache, table, g, lo0, per, L0, 1, KV_PAGE)


@triton.jit
def aog_stage(mb, task, seq_len, table, table_stride, k_cache, v_cache, k_ring, v_ring, SPLITS: tl.constexpr,
              KV_PAGE: tl.constexpr = PAGE, NBUF: tl.constexpr = AOG_NBUF):
    """Task ``task`` of a full layer's verify attention (:func:`aog_prologue` issued its first steps): q of every row
    (and, on the task that holds the request's last split, the launch's k and v) from the qkvg partials, then the
    ``AOG_SPLITS`` splits, each warp group its own, then their words as attn_stage publishes a split's."""
    C: tl.constexpr = schedule.chain(mb.plan)
    QM: tl.constexpr = _qm(C)
    NW: tl.constexpr = tlx.num_warps()
    G: tl.constexpr = AOG_SPLITS
    KW: tl.constexpr = AOG_KW
    tl.static_assert(QM == 16 * (NW // 2) and NW % G == 0, "64 MFMA rows, NW / G warps a split")
    KT: tl.constexpr = 16
    kv_dtype: tl.constexpr = k_cache.dtype.element_ty
    qk3: tl.constexpr = _group_layout(NW, 32, G)
    pv3: tl.constexpr = _group_layout(NW, 16, G)
    q3l: tl.constexpr = tlx.dot_operand_layout(0, qk3, 8)
    k3l: tl.constexpr = tlx.dot_operand_layout(1, qk3, 8)
    p3l: tl.constexpr = tlx.dot_operand_layout(0, pv3, 4)
    v3l: tl.constexpr = tlx.dot_operand_layout(1, pv3, 4)
    base, g, s0, L0, per, lo0, steps, table = _aog_bounds(mb, task, seq_len, table, table_stride, SPLITS)

    # q of the 8 heads of every row (and the launch's k and v on the request's last split), as attn_stage polls and
    # prepares them (a full layer: no RoPE).
    q3: tl.constexpr = _pair_layout(3, NW, [QM, HEAD // 2, 4])
    k3: tl.constexpr = _pair_layout(3, NW, [KT, HEAD // 2, 4])
    qr = tl.arange(0, QM)[:, None]
    qp = tl.arange(0, HEAD // 2)[None, :]
    eq = tl.arange(0, 4)[None, None, :]
    q_tok = tl.minimum(qr // GROUP, C - 1)
    q_head = qr % GROUP
    kr = tl.arange(0, KT)[:, None]
    k_tok = tl.minimum(kr, C - 1)
    q_at = _pair_index(qp[:, :, None], eq, GATE_ROW, ((g * GROUP + q_head) * HEAD)[:, :, None])
    k_at = _pair_index(qp[:, :, None], eq, GATE_ROW, K_ROW + g * HEAD)
    v_at = _pair_index(qp[:, :, None], eq, GATE_ROW, V_ROW + g * HEAD)
    last = s0 + G == SPLITS
    got_k = tl.zeros([KT, HEAD // 2, 4], tl.int32)
    got_v = got_k
    # q's indices are pinned: unpinned, their index math takes 80 to 90 more instructions. k's are pinned and v's
    # (the same rows) follow them: with both unpinned, the code differs.
    if last:
        got_q, got_k, got_v = mb.poll_many(
            ("qkvg", "qkvg", "qkvg"),
            (
                tlx.require_layout(mb.row_offset(base + q_tok)[:, :, None] + q_at, q3),
                tlx.require_layout(mb.row_offset(base + k_tok)[:, :, None] + k_at, k3),
                mb.row_offset(base + k_tok)[:, :, None] + v_at,
            ),
            (regs_per_thread(q3), regs_per_thread(k3), regs_per_thread(k3)),
        )
    else:
        (got_q, ) = mb.poll_many(("qkvg", ), (tlx.require_layout(mb.row_offset(base + q_tok)[:, :, None] + q_at, q3), ),
                                 (regs_per_thread(q3), ))
    q_lo, q_hi = _pair_values(got_q, eq, 2)
    inv_q = tl.rsqrt(tl.sum(q_lo * q_lo + q_hi * q_hi, axis=1) / HEAD + EPS)[:, None]
    q_lo = q_lo * inv_q * Q_GAIN
    q_hi = q_hi * inv_q * Q_GAIN
    q = tl.reshape(tl.join(q_lo, q_hi), [QM, HEAD])
    q = tl.where(tl.arange(0, QM)[:, None] < C * GROUP, q, 0.0)
    # A slice of q3l: q[None, :, :] needs a slice-layout operand (without the pin, the compile fails).
    q = tlx.require_layout(q.to(tl.bfloat16), tlx.slice_layout(q3l, 0))
    # Every group's copy of q: one conversion, then a broadcast in registers.
    q_w = q[None, :, :] + tl.zeros([G, QM, HEAD], tl.bfloat16)
    # The launch's k and v as the cache holds them, in every group's slice (only the last group's keys are
    # unmasked; the others' copies keep their masked products finite).
    cur_k = tlx.local_view(tlx.local_alloc((G * KT, HEAD), tl.bfloat16, 1), 0)
    cur_v = tlx.local_view(tlx.local_alloc((G * KT, HEAD), tl.bfloat16, 1), 0)
    if last:
        k_lo, k_hi = _pair_values(got_k, eq, 2)
        inv_k = tl.rsqrt(tl.sum(k_lo * k_lo + k_hi * k_hi, axis=1) / HEAD + EPS)[:, None]
        k_lo = k_lo * inv_k * 1.0
        k_hi = k_hi * inv_k * 1.0
        v_lo, v_hi = _pair_values(got_v, eq, 2)
        kk = _to_cache(tl.reshape(tl.join(k_lo, k_hi), [KT, HEAD]), kv_dtype, KV_PAGE).to(tl.bfloat16)
        vv = _to_cache(tl.reshape(tl.join(v_lo, v_hi), [KT, HEAD]), kv_dtype, KV_PAGE).to(tl.bfloat16)
        for w in tl.static_range(G):
            tlx.local_store(tlx.local_slice(cur_k, [w * KT, 0], [KT, HEAD]), kk)
            tlx.local_store(tlx.local_slice(cur_v, [w * KT, 0], [KT, HEAD]), vv)

    # The steps: every group its own split's keys lo_w .. hi_w.
    ww = tl.arange(0, G)[:, None, None]
    jw = tl.arange(0, KW)[None, None, :]
    lo_w = lo0 + ww * per
    hi_w = tl.minimum(lo_w + per, L0)
    # The running state is pinned where it starts: unpinned, layout reconciliation exceeds its iteration limit.
    m = tlx.require_layout(tl.full([G, QM], float("-inf"), tl.float32), tlx.slice_layout(qk3, 2))
    l = tlx.require_layout(tl.zeros([G, QM], tl.float32), tlx.slice_layout(qk3, 2))
    acc = tlx.require_layout(tl.zeros([G, QM, HEAD], tl.float32), pv3)
    for c in range(0, steps):
        slot = c % NBUF
        # Outstanding: this step's group and, if the task has it, the next one's.
        if c + 1 < steps:
            tlx.async_load_wait_group(1)
        else:
            tlx.async_load_wait_group(0)
        barrier()
        kbuf = tlx.local_reshape(tlx.local_view(k_ring, slot), [G, KW, HEAD])
        # The keys and the scores' accumulator are pinned: without either, lowering fails.
        keys = tlx.local_load(tlx.local_trans(kbuf, (0, 2, 1)), layout=k3l)
        keys = keys.to(tl.bfloat16)  # an FP8 cache's widen exactly
        scores = tlx.require_layout(tl.zeros([G, QM, KW], tl.float32), qk3)
        scores = tl.dot(q_w, keys, scores)
        valid = lo_w + c * KW + jw < hi_w  # [G, 1, KW]
        m, l, p, alpha = _group_softmax(scores, valid, m, l, True)
        acc = _group_pv(p, alpha, tlx.local_reshape(tlx.local_view(v_ring, slot), [G, KW, HEAD]), acc, pv3, p3l)
        if c + NBUF < steps:
            # Every wave is done with the slot; step c + NBUF's copies refill it.
            barrier()
            _aog_issue(k_ring, v_ring, slot, k_cache, v_cache, table, g, lo0, per, L0, c + NBUF, KV_PAGE)
    tlx.async_load_wait_group(0)

    # The launch's tokens (the request's last split only): token u is the key at L0 + u; row t attends u <= t.
    barrier()
    if last:
        # u and qi are pinned: with them and the part's indices below all unpinned, the code differs.
        u = tlx.require_layout(tl.arange(0, KT), tlx.slice_layout(tlx.slice_layout(qk3, 1), 0))[None, None, :]
        qi = tlx.require_layout(tl.arange(0, QM), tlx.slice_layout(tlx.slice_layout(qk3, 2), 0))[None, :, None]
        qi_tok = tl.minimum(qi // GROUP, C - 1)
        own = (ww == G - 1) & (u <= qi_tok) & (u < C)
        # The keys and values are pinned: without either, lowering fails.
        keys = tlx.local_load(tlx.local_trans(tlx.local_reshape(cur_k, [G, KT, HEAD]), (0, 2, 1)), layout=k3l)
        values = tlx.local_load(tlx.local_reshape(cur_v, [G, KT, HEAD]), layout=v3l)
        m, l, acc = _group_softmax_step(q_w, keys, values, own, m, l, acc, qk3, pv3, p3l, True)

    # Each group's split: FP32 acc / l as zero-sentinel part words, then its LSE as pairs: no wait, no flag.
    out = acc / tl.where(l > 0, l, 1.0)[:, :, None]
    lse = tl.where(l > 0, m + tl.log2(tl.where(l > 0, l, 1.0)), float("-inf"))
    w3 = tl.arange(0, G)[:, None, None]
    r3 = tl.arange(0, QM)[None, :, None]
    c3 = tl.arange(0, HEAD)[None, None, :]
    part = (((s0 + w3) * KV_HEADS + g) * GROUP + r3 % GROUP) * HEAD + c3
    pg3: tl.constexpr = _pv_g(NW, QM, G)
    _put_part(mb, base + r3 // GROUP, part, out, (r3 < C * GROUP) & (c3 >= 0) & (w3 >= 0), pg3)
    w2 = tl.arange(0, G)[:, None]
    q2 = tl.arange(0, QM)[None, :]
    lg3: tl.constexpr = _lse_g(NW, QM, G)
    mb.put_pinned("lse",
                  mb.row_offset(base + q2 // GROUP) + (s0 + w2) * Q_HEADS + g * GROUP + q2 % GROUP, lse, lg3,
                  mask=(q2 < C * GROUP) & (w2 >= 0))


# --- the step's own tokens as a separate part ----------------------------------------------------------------------


@triton.jit
def own8_stage(mb, task, seq_len, cos_sin, k_cache, ROPE: tl.constexpr, KV_PAGE: tl.constexpr, SPLITS: tl.constexpr):
    """Task ``task`` = (request ``task // 2``, KV head): the launch's tokens of the request as a part of their own
    (slot ``SPLITS``), off the request's last split (attn_stage ``OWN8``): q, k and v polled and prepared as the last
    split prepares them, then the one softmax step over the launch's keys (row t attends u <= t) from an empty state,
    published as a split's part and lse. merge (``PARTS = SPLITS + 1``) weighs it as a split."""
    C: tl.constexpr = schedule.chain(mb.plan)
    QM: tl.constexpr = _qm(C)
    KT: tl.constexpr = 16
    NW: tl.constexpr = tlx.num_warps()
    qk: tl.constexpr = _mfma(NW, QM, 32)
    pv: tl.constexpr = _mfma(NW, QM, 16)
    q_layout: tl.constexpr = tlx.dot_operand_layout(0, qk, 8)
    p_layout: tl.constexpr = tlx.dot_operand_layout(0, pv, 4)
    v_layout: tl.constexpr = tlx.dot_operand_layout(1, pv, 4)
    kv_dtype: tl.constexpr = k_cache.dtype.element_ty
    req = task // KV_HEADS
    g = task % KV_HEADS
    base = req * C
    L0 = tl.load(seq_len + base) - 1
    q3: tl.constexpr = _pair_layout(3, NW, [QM, HEAD // 2, 4])
    k3: tl.constexpr = _pair_layout(3, NW, [KT, HEAD // 2, 4])
    qr = tl.arange(0, QM)[:, None]
    qp = tl.arange(0, HEAD // 2)[None, :]
    eq = tl.arange(0, 4)[None, None, :]
    q_tok = tl.minimum(qr // GROUP, C - 1)
    q_head = qr % GROUP
    kr = tl.arange(0, KT)[:, None]
    k_tok = tl.minimum(kr, C - 1)
    if ROPE:
        # Before the poll, as attn_stage loads them.
        cq = tlx.buffer_load(cos_sin, (L0 + q_tok) * HEAD + qp)
        sq = tlx.buffer_load(cos_sin, (L0 + q_tok) * HEAD + HEAD // 2 + qp)
        ck = tlx.buffer_load(cos_sin, (L0 + k_tok) * HEAD + qp)
        sk = tlx.buffer_load(cos_sin, (L0 + k_tok) * HEAD + HEAD // 2 + qp)
    q_at = _pair_index(qp[:, :, None], eq, GATE_ROW, ((g * GROUP + q_head) * HEAD)[:, :, None])
    k_at = _pair_index(qp[:, :, None], eq, GATE_ROW, K_ROW + g * HEAD)
    v_at = _pair_index(qp[:, :, None], eq, GATE_ROW, V_ROW + g * HEAD)
    # q's indices are pinned: unpinned, their index math takes 140 more instructions. k's are pinned and v's (the
    # same rows) follow them: with both unpinned, the code differs.
    got_q, got_k, got_v = mb.poll_many(
        ("qkvg", "qkvg", "qkvg"),
        (
            tlx.require_layout(mb.row_offset(base + q_tok)[:, :, None] + q_at, q3),
            tlx.require_layout(mb.row_offset(base + k_tok)[:, :, None] + k_at, k3),
            mb.row_offset(base + k_tok)[:, :, None] + v_at,
        ),
        (regs_per_thread(q3), regs_per_thread(k3), regs_per_thread(k3)),
    )
    q_lo, q_hi = _pair_values(got_q, eq, 2)
    inv_q = tl.rsqrt(tl.sum(q_lo * q_lo + q_hi * q_hi, axis=1) / HEAD + EPS)[:, None]
    q_lo = q_lo * inv_q * Q_GAIN
    q_hi = q_hi * inv_q * Q_GAIN
    if ROPE:
        q_lo, q_hi = tl.fma(q_lo, cq, -(q_hi * sq)), tl.fma(q_hi, cq, q_lo * sq)
    q = tl.reshape(tl.join(q_lo, q_hi), [QM, HEAD])
    q = tl.where(tl.arange(0, QM)[:, None] < C * GROUP, q, 0.0)
    # The QK MFMA's operand, pinned: without the pin, lowering fails.
    q = tlx.require_layout(q.to(tl.bfloat16), q_layout)
    cur_k = tlx.local_view(tlx.local_alloc((KT, HEAD), tl.bfloat16, 1), 0)
    cur_v = tlx.local_view(tlx.local_alloc((KT, HEAD), tl.bfloat16, 1), 0)
    k_lo, k_hi = _pair_values(got_k, eq, 2)
    inv_k = tl.rsqrt(tl.sum(k_lo * k_lo + k_hi * k_hi, axis=1) / HEAD + EPS)[:, None]
    k_lo = k_lo * inv_k * 1.0
    k_hi = k_hi * inv_k * 1.0
    if ROPE:
        k_lo, k_hi = tl.fma(k_lo, ck, -(k_hi * sk)), tl.fma(k_hi, ck, k_lo * sk)
    v_lo, v_hi = _pair_values(got_v, eq, 2)
    tlx.local_store(cur_k, _to_cache(tl.reshape(tl.join(k_lo, k_hi), [KT, HEAD]), kv_dtype, KV_PAGE).to(tl.bfloat16))
    tlx.local_store(cur_v, _to_cache(tl.reshape(tl.join(v_lo, v_hi), [KT, HEAD]), kv_dtype, KV_PAGE).to(tl.bfloat16))
    qi = tl.arange(0, QM)
    qi_tok = tl.minimum(qi // GROUP, C - 1)
    barrier()
    # u is pinned to the scores' columns: unpinned, the code differs.
    u = tlx.require_layout(tl.arange(0, KT), tlx.slice_layout(qk, 0))
    own = (u[None, :] <= qi_tok[:, None]) & (u[None, :] < C)
    # The one softmax step, from the empty state (m = -inf, l = 0, acc = 0): alpha = exp2(m - m_new) = 0, so the step
    # needs no rescale, and it is written without one: m = the row max, l = sum(p), acc = p V. Every row attends key
    # 0, so m is finite. Written as _softmax_step's `acc * alpha[:, None] + p V` outside a loop, the step also fails
    # TLX's layout reconciliation (the failure #6535 fixes). The MFMA operands, the accumulators and the condition
    # are pinned: without any one of them, the compile fails.
    keys = tlx.local_load(tlx.local_trans(cur_k), layout=tlx.dot_operand_layout(1, qk, 8))
    scores = tlx.require_layout(tl.zeros([QM, KT], tl.float32), qk)
    scores = tl.dot(q, keys, scores)
    scores = tl.where(tlx.require_layout(own, qk), scores * QK_SCALE, float("-inf"))  # condition pinned
    m = tl.max(scores, axis=1)
    p = tl.exp2(scores - m[:, None])
    l = tl.sum(p, axis=1)
    acc = tlx.require_layout(tl.zeros([QM, HEAD], tl.float32), pv)
    acc = tl.dot(tlx.require_layout(p.to(tl.bfloat16), p_layout), tlx.local_load(cur_v, layout=v_layout), acc)
    s = SPLITS
    out = acc / tl.where(l > 0, l, 1.0)[:, None]
    lse = tl.where(l > 0, m + tl.log2(tl.where(l > 0, l, 1.0)), float("-inf"))
    r = tl.arange(0, QM)
    c = tl.arange(0, HEAD)
    part = ((s * KV_HEADS + g) * GROUP + r[:, None] % GROUP) * HEAD + c[None, :]
    pg: tl.constexpr = _pv_g(NW, QM)
    _put_part(mb, base + r[:, None] // GROUP, part, out, (r < C * GROUP)[:, None] & (c >= 0)[None, :], pg)
    lg: tl.constexpr = _lse_g(NW, QM)
    mb.put_pinned("lse",
                  mb.row_offset(base + qi // GROUP) + s * Q_HEADS + g * GROUP + qi % GROUP, lse, lg, mask=qi
                  < C * GROUP)


# --- merge --------------------------------------------------------------------------------------------------------


@triton.jit
def _keep_first(a, b):
    return a


@triton.jit
def merge_stage(mb, task, SPLITS: tl.constexpr, seq_len=None, WINDOW: tl.constexpr = 0, MULTI: tl.constexpr = False,
                PARTS: tl.constexpr = 0):
    """Merge task ``task`` = q head ``h = task % 16`` of row ``task // 16``: the LSE merge, then the gated head norm of
    the regular path's output projection. ``MULTI``: the row's splits are its share of :func:`_row_splits` (from
    ``seq_len`` and ``WINDOW``, as attn_stage takes them); the slots past them weigh 0. ``PARTS`` > 0: the first
    ``PARTS`` of the ``SPLITS`` slots hold parts (attn's splits, then :func:`own8_stage`'s), the rest weigh 0."""
    row, h = schedule.row_task(task, MERGE_TASKS)
    launch_mb = mb  # part is a fixed region: its indices include the row
    mb = mb.row(row)
    g = h // GROUP
    hh = h % GROUP
    NW: tl.constexpr = tlx.num_warps()
    ml: tl.constexpr = _merge_layout(NW, [SPLITS, HEAD])
    sl: tl.constexpr = tlx.slice_layout(ml, 1)
    cl: tl.constexpr = tlx.slice_layout(ml, 0)
    s = tlx.require_layout(tl.arange(0, SPLITS), sl)
    CL: tl.constexpr = MULTI or PARTS > 0
    if PARTS > 0:
        nr = PARTS
    elif MULTI:
        _, n = _row_splits(seq_len, schedule.rows(mb.plan), SPLITS, WINDOW)
        nr = tl.sum(tl.where(tl.arange(0, n.shape[0]) == row, n, 0), axis=0)
    if CL:
        # Slots past the row's splits poll its last split's lse pair and part words again, and weigh 0.
        sa = tl.minimum(tl.arange(0, SPLITS), nr - 1)
        live = tlx.require_layout((tl.arange(0, SPLITS) < nr)[:, None] & (tl.arange(0, HEAD) >= 0)[None, :], ml)
    else:
        sa = tl.arange(0, SPLITS)
    part = tlx.require_layout(((sa[:, None] * KV_HEADS + g) * GROUP + hh) * HEAD + tl.arange(0, HEAD)[None, :], ml)
    gl2: tl.constexpr = _gate_layout(NW)
    gate_at = tlx.require_layout(
        tl.arange(0, 2)[None, :] * (QKVG - GATE_ROW) + h * HEAD + tl.arange(0, HEAD)[:, None], gl2)
    # The gate (long published) polls first, so the lse poll, which waits for the attn tasks anyway, is the one left
    # to wait on.
    (got_g, ) = mb.poll_many(("gate", ), (gate_at, ), (regs_per_thread(gl2), ))
    # The splits' lse pairs and part words in one spin, one round trip once the last split's land: a thread polls its
    # split's pair (its tagged pair carries the lse value as its payload, the word ``load_words`` read) and its part
    # words. The pair index is constant along the head axis: it loads once a thread.
    lse_at = tlx.require_layout((sa * Q_HEADS + h)[:, None] + tl.zeros([SPLITS, HEAD], tl.int32), ml)
    part_at = launch_mb.words("part") + (row * PART_ROW_WORDS + part)
    got_p, got_l2 = mb.poll_with_zs("lse", lse_at, part_at, ml, 1)
    # The lse payloads to the splits' layout: every head column of a split holds the same word, so a reduction that
    # keeps its first operand takes it with no cross-lane traffic.
    got_l = tlx.require_layout(tl.reduce(got_l2, 1, _keep_first), sl)
    if CL:
        got_p = tl.where(live, got_p, 0)
    lse = got_l.to(tl.float32, bitcast=True)
    if CL:
        lse = tl.where(s < nr, lse, float("-inf"))
    top = tl.max(lse, axis=0)
    w = tl.where(lse == float("-inf"), 0.0, tl.exp2(lse - top))
    p = got_p.to(tl.float32, bitcast=True)
    out = tl.sum(p * w[:, None], axis=0) / tl.sum(w, axis=0)
    a = out.to(tl.bfloat16).to(tl.float32)
    inv = tl.rsqrt(tl.sum(a * a, axis=0) / HEAD + EPS)
    gate = tl.sum(got_g.to(tl.float32, bitcast=True), axis=1)
    gate = tlx.require_layout(gate.to(tl.bfloat16).to(tl.float32), cl)
    z = a * inv * mx.sigmoid(gate)
    mx.put_bf16(mb, "z", h * (HEAD // 2), z)
    # Re-arm the part words this task read (their one reader), once every wave has read them.
    barrier()
    launch_mb.zs_rearm_pinned("part", row * PART_ROW_WORDS + part, ml)
