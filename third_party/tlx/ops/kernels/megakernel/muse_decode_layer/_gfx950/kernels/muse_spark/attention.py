"""Attention of one Muse Spark rank, 16 q heads, 2 KV heads.

Each launch row holds the newest token of one request, at position ``L0``.

* head, 2 tasks per row: KV head ``g``: the RMS norm of k (gain 1), RoPE on sliding layers, one rounding to the
  cache's dtype; the rotated k and the raw v go to the KV cache slot of the row's token.
* attn, ``2 * SPLITS`` tasks a request: KV head ``g``, split ``s``. The splits share
  the cached keys before ``L0`` in chunks of 128 with an online base-2 softmax through a 3-slot LDS ring; the last
  split also takes the request's new token. A task publishes FP32
  ``acc / l`` as zero-sentinel words and the LSE as tagged pairs (see the end).
* merge, 16 tasks per row: the LSE merge of the splits, BF16, then the gated head norm, published in ``z``.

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


def stages(bases: dict[str, int], splits: int, rows: int, multi_req: bool = False) -> tuple[Stage, ...]:
    """Head, attn and merge of ``rows`` one-token requests, placed by ``bases``.

    ``multi_req``: the rows are individual requests, each with its own length, page-table
    row, KV slot and window; attn runs ``2 * splits`` tasks in all, ``splits`` per KV head shared out over the rows
    by their keys (:func:`_row_splits`); the attn and merge stages then take ``MULTI``."""
    head, attn, merge = placement(bases, ("head", "attn", "merge"))
    proj = ("qkvg", )
    if multi_req and splits < rows:
        raise ValueError(f"{splits} splits a KV head cannot give each of {rows} rows one")
    attn_tasks = int(KV_HEADS) * splits if multi_req else rows * int(KV_HEADS) * splits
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
def _mfma(nw, K):
    """The QK and PV MFMA layouts for one token of query heads."""
    return tlx.amd_mfma_layout(version=4, instr_shape=[16, 16, K], transposed=True, warps_per_cta=[1, nw])


@triton.constexpr_function
def _copy_layout(nw, bits, shape):
    """Rows of a ``[BN, 64]`` chunk of K or V for the direct-to-LDS copies: 16 bytes a thread."""
    per = 128 // bits
    return glayout(gl.BlockedLayout([1, per], [64 // (64 // per), 64 // per], [nw, 1], [1, 0]), shape)


@triton.constexpr_function
def _mfma_g(nw, K):
    """:func:`_mfma` as a Gluon layout, for the zero-sentinel and pair stores' asm (which takes a linear layout):
    the same distribution as the native one, so pinning to it moves nothing."""
    return gl.amd.AMDMFMALayout(version=4, instr_shape=[16, 16, int(K)], transposed=True, warps_per_cta=[1, int(nw)])


@triton.constexpr_function
def _pv_g(nw):
    return GL(_mfma_g(nw, 16))


@triton.constexpr_function
def _lse_g(nw):
    """The lse rows' layout: the qk MFMA layout's rows (``tlx.slice_layout(qk, 1)``)."""
    return GL(gl.SliceLayout(1, _mfma_g(nw, 32)))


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
               SPLITS: tl.constexpr, WINDOW: tl.constexpr, KV_PAGE: tl.constexpr = PAGE, MULTI: tl.constexpr = False):
    """Attn task ``task`` = (request ``task // (2 SPLITS)``, KV head, split); with
    ``MULTI`` (a ``multi_req`` plan: one-token requests) (KV head, ``k``-th of its ``SPLITS`` tasks) = (row, head,
    split) by :func:`_multi_task`, the row's splits as many as its share.

    Args:
        seq_len: int32 ``[rows]``, as head_stage takes it.
        table: int32 page tables of the requests, one row each (``PAGE`` tokens a page), ``table_stride`` apart.
        cos_sin, ROPE: As head_stage takes them.
        WINDOW: Attended positions of a sliding layer, 0 on a full layer.
        KV_PAGE: Tokens a cache page: 64, or 16 (SGLang's serving FP8 cache, see :func:`_to_cache`).
        MULTI: One-token requests with their tasks shared out by keys (see above).
    """
    QM: tl.constexpr = 16  # one token's query heads, padded to an MFMA tile
    KT: tl.constexpr = 16  # the new key, padded to an MFMA tile
    if MULTI:
        req, g, s, nsplit = _multi_task(seq_len, task, schedule.rows(mb.plan), SPLITS, WINDOW)
    else:
        req = task // (KV_HEADS * SPLITS)
        g = task % (KV_HEADS * SPLITS) // SPLITS
        s = task % SPLITS
    table = table + req.to(tl.int64) * table_stride
    NW: tl.constexpr = tlx.num_warps()
    qk: tl.constexpr = _mfma(NW, 32)
    pv: tl.constexpr = _mfma(NW, 16)
    q_layout: tl.constexpr = tlx.dot_operand_layout(0, qk, 8)
    p_layout: tl.constexpr = tlx.dot_operand_layout(0, pv, 4)
    v_layout: tl.constexpr = tlx.dot_operand_layout(1, pv, 4)

    L0 = tl.load(seq_len + req) - 1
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

    # Query heads and the new token's K and V. A thread holds one pair, 32 lanes a head: the norm sums
    # in head_stage's order.
    q3: tl.constexpr = _pair_layout(3, NW, [QM, HEAD // 2, 4])
    k3: tl.constexpr = _pair_layout(3, NW, [KT, HEAD // 2, 4])
    qr = tl.arange(0, QM)[:, None]
    qp = tl.arange(0, HEAD // 2)[None, :]
    eq = tl.arange(0, 4)[None, None, :]
    q_head = qr % GROUP
    # Repeat the current token's key and value across the padded tile.
    k_rows = tl.zeros((KT, 1), tl.int32)
    if ROPE:
        # The RoPE rows load before the poll: a load after a poll would start only when the poll returns. Buffer
        # loads: the Coalesce pass would re-lay out a tt.load.
        ql_q: tl.constexpr = tlx.slice_layout(q3, 2)
        ql_k: tl.constexpr = tlx.slice_layout(k3, 2)
        cq = tlx.buffer_load(cos_sin, tlx.require_layout(L0 * HEAD + qp, ql_q))
        sq = tlx.buffer_load(cos_sin, tlx.require_layout(L0 * HEAD + HEAD // 2 + qp, ql_q))
        ck = tlx.buffer_load(cos_sin, tlx.require_layout(L0 * HEAD + k_rows + qp, ql_k))
        sk = tlx.buffer_load(cos_sin, tlx.require_layout(L0 * HEAD + HEAD // 2 + k_rows + qp, ql_k))
    q_at = _pair_index(qp[:, :, None], eq, GATE_ROW, ((g * GROUP + q_head) * HEAD)[:, :, None])
    k_at = _pair_index(qp[:, :, None], eq, GATE_ROW, K_ROW + g * HEAD) + k_rows[:, :, None]
    v_at = _pair_index(qp[:, :, None], eq, GATE_ROW, V_ROW + g * HEAD) + k_rows[:, :, None]
    # Only the last split attends the new key (below), so only it polls and prepares the new k and v.
    if MULTI:
        last_kv = s == nsplit - 1
    else:
        last_kv = s == SPLITS - 1
    got_k = tlx.require_layout(tl.zeros([KT, HEAD // 2, 4], tl.int32), k3)
    got_v = got_k
    k_idx = tlx.require_layout(mb.row_offset(req) + k_at, k3)
    v_idx = tlx.require_layout(mb.row_offset(req) + v_at, k3)
    if last_kv:
        got_q, got_k, got_v = mb.poll_many(
            ("qkvg", "qkvg", "qkvg"),
            (
                tlx.require_layout(mb.row_offset(req) + q_at, q3),
                k_idx,
                v_idx,
            ),
            (regs_per_thread(q3), regs_per_thread(k3), regs_per_thread(k3)),
        )
    else:
        (got_q, ) = mb.poll_many(("qkvg", ), (tlx.require_layout(mb.row_offset(req) + q_at, q3), ),
                                 (regs_per_thread(q3), ))
    q_lo, q_hi = _pair_values(got_q, eq, 2)
    inv_q = tl.rsqrt(tl.sum(q_lo * q_lo + q_hi * q_hi, axis=1) / HEAD + EPS)[:, None]
    q_lo = q_lo * inv_q * Q_GAIN
    q_hi = q_hi * inv_q * Q_GAIN
    if ROPE:
        q_lo, q_hi = tl.fma(q_lo, cq, -(q_hi * sq)), tl.fma(q_hi, cq, q_lo * sq)
    q = tl.reshape(tl.join(q_lo, q_hi), [QM, HEAD])
    q = tl.where(tl.arange(0, QM)[:, None] < GROUP, q, 0.0)
    q = tlx.require_layout(q.to(tl.bfloat16), q_layout)
    # The new k and v as the cache holds them: rounded once to its dtype (the last split's only).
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

    # The request's first attended key (a sliding layer's window).
    qi = tlx.require_layout(tl.arange(0, QM), tlx.slice_layout(qk, 1))
    if WINDOW == 0:
        row_first = tl.zeros_like(qi)
    else:
        row_first = tl.zeros_like(qi) + L0 - WINDOW + 1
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
    # The last split also attends to the request's new key. On the other splits every score of that step would be
    # masked, so the step is the identity (alpha = 1, p = 0) and is skipped (a scalar branch).
    barrier()
    u = tlx.require_layout(tl.arange(0, KT), tlx.slice_layout(qk, 0))
    if MULTI:
        last = s == nsplit - 1
    else:
        last = s == SPLITS - 1
    if last:
        own = (u[None, :] == 0) & (qi[:, None] >= 0)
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
    pg: tl.constexpr = _pv_g(NW)
    _put_part(mb, req, gpin(part, pg), gpin(out, pg), gpin((r < GROUP)[:, None] & (c >= 0)[None, :], pg), pg)
    lg: tl.constexpr = _lse_g(NW)
    mb.put_pinned("lse", gpin(mb.row_offset(req) + s * Q_HEADS + g * GROUP + qi % GROUP, lg), gpin(lse, lg), lg,
                  mask=gpin(qi < GROUP, lg))


# --- merge --------------------------------------------------------------------------------------------------------


@triton.jit
def _keep_first(a, b):
    return a


@triton.jit
def merge_stage(mb, task, SPLITS: tl.constexpr, seq_len=None, WINDOW: tl.constexpr = 0, MULTI: tl.constexpr = False):
    """Merge task ``task`` = q head ``h = task % 16`` of row ``task // 16``: the LSE merge, then the gated head norm of
    the regular path's output projection. ``MULTI``: the row's splits are its share of :func:`_row_splits` (from
    ``seq_len`` and ``WINDOW``, as attn_stage takes them); the slots past them weigh 0."""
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
    if MULTI:
        _, n = _row_splits(seq_len, schedule.rows(mb.plan), SPLITS, WINDOW)
        nr = tl.sum(tl.where(tl.arange(0, n.shape[0]) == row, n, 0), axis=0)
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
    if MULTI:
        got_p = tl.where(live, got_p, 0)
    lse = got_l.to(tl.float32, bitcast=True)
    if MULTI:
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
