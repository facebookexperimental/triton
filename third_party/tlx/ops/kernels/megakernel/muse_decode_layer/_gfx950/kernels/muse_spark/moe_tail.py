"""Combine, post-expert projection and layer boundary of one Muse Spark rank.

Rank ``r`` owns pooled columns ``512 r ..`` of the expert outputs and hidden columns ``1024 r ..`` of the residual.

* comb1, comb2, 8 tasks of 64 owned pooled columns per row (same CTAs); at 8 and 16 rows the row's owner rank
  combines all 4096 pooled columns of its rows instead (``row_owner_combine``): the rank-order sum of the 8 ranks'
  BF16 route partials (on the BF16 experts, each route's one source slot: ``moe_bf16``), rounded to BF16, times the
  post-expert gain; then each route's RMS norm over all 4096 columns (one exchange of partial sums of squares per
  route, local on the owner), and the weighted sum of the 8 routes, rounded to BF16, put into every rank's ``cmb`` at
  one row, and from 2 rows into every rank's ``cz`` as zero-sentinel words (``comb_in_cz``). The BF16 experts take
  neither form: owned columns and ``cmb`` at every width.
* unpool, 64 tasks of 16 owned hidden columns (two row groups at 8 or 16 rows): the post-expert projection (BF16
  ``[1024, 4096]``) of every whole combined row, rounded to BF16 (``p``), and ``y = p`` times the post-FFN gain. For
  each row a task puts ``p`` (two BF16 a word) and four partial sums into every rank's ``ffz``, as zero-sentinel
  words, in one store per rank. tail2 puts ``alpha h'`` there (:func:`ah_put`).
* out, 16 tasks of 512 hidden columns per row: the post-FFN norm and the next layer's input norm from every rank's
  ``ffz`` sums, the residual gate ``h'' = beta y inv + alpha h'``, and the next attention input, BF16. In the model's
  last layer, the final norm of the BF16-rounded ``h''`` instead (``out_stage``).

Notes:

* every layout is pinned (``glayouts``), including the replicated ones (comb's ``[source, route, pair]`` layout
  repeats the pairs over 2 waves; unpool's ``[row, kind, pair]`` layout repeats rows over waves below 8 rows); their
  polls and puts are pinned (``poll_pinned`` / ``put_peer_pinned``), each thread polling / storing the pairs its
  registers hold;
* a ``where`` on a broadcast condition (``src == p``, ``j2 == 0``, ``k == 0``, ...) takes the condition broadcast to
  the full shape and pinned first (TLXFixup loops on a broadcast pinned condition);
* a poll of index tensors of one layout is one asm and one round trip (``Mailbox.poll_group``); comb2 polls ``ss3``
  and ``route`` in two layouts, so two polls, both at system scope (``ss3`` is a peer region), the route weights
  first.
"""

from __future__ import annotations

import triton
import triton.language as tl
import triton.language.extra.tlx as tlx

from .. import bf16, schedule
from .._tlx import asm_void, barrier, next_pow2
from ..glayouts import blocked, convert, pin, sliced
from ..plan import Stage, placement
from .attn_tail import OWNED, TAIL_COLS, TAIL_TASKS
from .dims import HIDDEN, LOCAL_EXPERTS, WORLD
from .moe_pool import POOLED, pairs_layout
from .widths import MAX_ROWS, comb_in_cz, partials_in_rz, row_owner_combine


@triton.constexpr_function
def _early_terms(rows):
    """Whether unpool computes the epilogue terms that need no combined row (alpha h' of the task's pairs and each row's
    sum of their squares) right after the hp poll, before the combined rows' poll: their layout conversions (LDS round
    trips, barriers) then run in the wait for the rows instead of after the GEMV. From 2 rows."""
    return int(rows) > 1


# As muse_spark/moe_experts.py.
TOP_K = tl.constexpr(8)
OWNED_OUT = tl.constexpr(512)  # output columns a rank reduces: POOLED / WORLD

COMB_TASKS = tl.constexpr(8)
COMB_COLS = tl.constexpr(64)
UNPOOL_TASKS = tl.constexpr(64)
UNPOOL_COLS = tl.constexpr(16)
OUT_TASKS = tl.constexpr(16)  # out tasks a row: 512 hidden columns each
SUMS = tl.constexpr(4)
POST_EPS = tl.constexpr(1e-8)
PRE_EPS = tl.constexpr(1e-5)
AH_AT = tl.constexpr(int(HIDDEN) // 2)  # where ``alpha h'`` starts in a row of ``ffz``
SUMS_WORDS = tl.constexpr(int(WORLD) * int(UNPOOL_TASKS) * int(SUMS))  # a row's sums: [rank][task][sum]
SUMS_AT = tl.constexpr(int(HIDDEN) // 2 + int(HIDDEN))  # where the sums start in a row of ``ffz``
# ``ffz`` is a fixed region (``Plan.fixed``): zero-sentinel words of every row a launch may serve, [row][p: BF16 pairs,
# then FP32 alpha h' a column, then the FP32 sums]. p and alpha h' have one reader (an out task), which re-arms them.
# alpha h' is put by tail2 (``ah_put``); unpool puts p and the sums only.
# The sums have every out task of the row as readers, so other tasks re-arm them: without the row-owner combine (up to
# 4 rows, and on the BF16 experts at every width) the row's comb tasks, before their cmb or cz puts (``_rearm_sums``);
# with it (the MXFP4 experts at 8 and 16 rows) topk, before the row's route puts (``rearm_row_sums``). Either way no
# unpool put of the launch lands before; an out task polls them only after its p words (whose unpool read the combined
# rows), so it never reads an earlier launch's sums.
FFZ_ROW_WORDS = tl.constexpr(int(HIDDEN) // 2 + int(HIDDEN) + int(SUMS_WORDS))
# ``rz``: ex2's route partials (as ``rr``, [row][source rank][route][owned column pair]) in zero-sentinel words
# of every row a launch may serve, past one row on the MXFP4 experts: half rr's bytes (no tag). One reader a word (the
# comb task of its columns), which re-arms it after its cz puts; the next store to it comes two launches later.
RZ_ROW_WORDS = tl.constexpr(int(WORLD) * int(TOP_K) * int(OWNED_OUT) // 2)
# With the row-owner combine (``widths.row_owner_combine``), ``rz`` is [slot][source rank][route][pooled column pair],
# a slot per row its owner combines (rows / 8 slots, rank ``row // (rows / 8)`` owns row ``row``): at most 2 slots, the
# words of MAX_ROWS rows.
RZ_SLOT_WORDS = tl.constexpr(int(WORLD) * int(TOP_K) * int(POOLED) // 2)
# ``cz``: comb2's combined rows (as ``cmb``, BF16 pairs of the 4096 pooled columns) as zero-sentinel words of every row
# a launch may serve (``widths.comb_in_cz``): half cmb's bytes. Every unpool task of a row group reads every word of
# its rows, so no reader re-arms them: the owning rank's xq tasks do, in the launch that writes them
# (``widths.comb_in_cz``).
CZ_ROW_WORDS = tl.constexpr(int(POOLED) // 2)
FIXED = ("ffz", "rz")
# cz is a tail region (``Plan.tail``): after every other region of every plan, so no other region moves.
TAIL = ("cz", )

PEERS = ("ss3", "cmb", "ffz", "rz", "cz")
# ``fnsum``: the final norm's parts (``out_stage``, ``WHOLE_ROWS == 2``), [row][out task] for every row a launch may
# serve, a pair each. An out task can put and poll them after its rank's last part of the launch that the other ranks
# wait for, when another rank may already run its next launch on another plan: so a tail region (``Plan.tail``), which
# no region of another plan overlays. In every BF16 expert plan, after cz, so that the final norm runs on the plan of
# the layer's other launches and cz keeps its offset; in no MXFP4 plan.
FINAL_NORM_REGIONS = (("fnsum", MAX_ROWS * int(OUT_TASKS)), )
FINAL_NORM_TAIL = ("fnsum", )


def regions() -> tuple[tuple[str, int], ...]:
    world, k = int(WORLD), int(TOP_K)
    return (("ss3", world * int(COMB_TASKS) * k),  # FP32 [rank][task][route]
            ("cmb", int(POOLED) // 2),  # BF16 pairs of the combined row
            ("ffz", MAX_ROWS * int(FFZ_ROW_WORDS) // 2),  # zero-sentinel words (see FIXED), 2 a pair
            ("rz", MAX_ROWS * int(RZ_ROW_WORDS) // 2),  # zero-sentinel words (see RZ_ROW_WORDS), 2 a pair
            ("cz", MAX_ROWS * int(CZ_ROW_WORDS) // 2),  # zero-sentinel words (see TAIL), 2 a pair
            )


def stages(bases: dict[str, int], rows: int, bf16_experts: bool) -> tuple[Stage, ...]:
    """Comb1, comb2, unpool and out of ``rows`` token rows, placed by ``bases``. ``bf16_experts``: after the BF16
    experts (``moe_bf16``)."""
    comb, unpool, out = placement(bases, ("comb", "unpool", "out"))
    c, u, o = int(COMB_TASKS) * rows, int(UNPOOL_TASKS) * unpool_halves(rows), int(OUT_TASKS) * rows
    combined = cz_or_cmb(rows, bf16_experts)
    return (
        Stage("comb1", c, comb, reads=(rz_or_rr(rows, bf16_experts), "route"), writes=("ss3", )),
        Stage("comb2", c, comb, reads=("ss3", ), writes=(combined, )),
        Stage("unpool", u, unpool, reads=(combined, "hp"), writes=("ffz", )),
        Stage("out", o, out, reads=("ffz", ), writes=()),
    )


def cz_or_cmb(rows: int, bf16_experts: bool) -> str:
    """The region comb2 puts the combined rows in: ``cz`` where ``widths.comb_in_cz``, else ``cmb``."""
    return "cz" if comb_in_cz(rows, bf16_experts) else "cmb"


def rz_or_rr(rows: int, bf16_experts: bool) -> str:
    """The region comb reads the experts' partials from: ``rz`` where ``widths.partials_in_rz``, else ``rr``."""
    return "rz" if partials_in_rz(rows, bf16_experts) else "rr"


@triton.constexpr_function
def _comb_layout(num_warps):
    """Comb's ``[source, route, pair]`` layout: the 8 source ranks in a thread's registers, the routes over 2 lanes and
    4 waves, the pairs over 32 lanes (2 waves repeat them)."""
    assert num_warps == 8, "comb lays out 8 waves"
    return blocked([8, 1, 1], [1, 2, 32], [1, 4, 2], [2, 1, 0])


@triton.jit
def comb_stages(mb, task, pen_gain, RANK: tl.constexpr, BF16_EXPERTS: tl.constexpr):
    """Comb1 and comb2 task ``task``: pooled columns ``512 RANK + 64 (task % 8) ..`` of row ``task // 8``; with the
    row-owner combine (the MXFP4 experts at 8 and 16 rows), pooled columns ``64 (task % 64) ..`` of row
    ``RANK rows / 8 + task // 64``.

    Args:
        pen_gain: FP32 ``bf16(w + 1)`` of the post-expert norm, all 4096 pooled columns.
        BF16_EXPERTS: after the BF16 experts (``moe_bf16``): each route's owned columns are whole in one source slot of
            this rank's ``rr``, the slot of the rank that stores the route's expert, so comb polls that slot only.
    """
    ROW_OWNER_COMBINE: tl.constexpr = row_owner_combine(schedule.rows(mb.plan), BF16_EXPERTS)
    if ROW_OWNER_COMBINE:
        # This rank's rows: slot task // 64 of rows / 8, chunk task % 64 (pooled columns 64 chunk ..). The
        # chunk is the column-owned path's rank * 8 + task, so ss3 and the sums keep their order (bit-exact).
        RPO: tl.constexpr = schedule.rows(mb.plan) // WORLD
        slot = task // (WORLD * COMB_TASKS)
        task = task % (WORLD * COMB_TASKS)
        row = RANK * RPO + slot
    else:
        row, task = schedule.row_task(task, COMB_TASKS)
    launch_mb = mb
    mb = mb.row(row)
    nw: tl.constexpr = tlx.num_warps()
    L3: tl.constexpr = _comb_layout(nw)
    L2: tl.constexpr = sliced(0, L3)
    SHAPE: tl.constexpr = [WORLD, TOP_K, COMB_COLS // 2]
    src = pin(tl.arange(0, WORLD), sliced(1, sliced(2, L3)))[:, None, None]
    k = pin(tl.arange(0, TOP_K), sliced(0, sliced(2, L3)))[None, :, None]
    j = pin(tl.arange(0, COMB_COLS // 2), sliced(0, sliced(1, L3)))[None, None, :]
    # The gains load before the poll: a load after a poll would start only when the poll returns.
    jj = pin(tl.arange(0, COMB_COLS // 2), sliced(0, L2))
    c = task * COMB_COLS + 2 * jj
    if not ROW_OWNER_COMBINE:
        c += RANK * OWNED_OUT  # pen_gain holds all pooled columns
    gain_lo = tl.load(pen_gain + c)
    gain_hi = tl.load(pen_gain + c + 1)
    if not ROW_OWNER_COMBINE:
        # Where the row's owner combines it, topk re-arms the row's sums instead (moe_route.topk_stage): a rank no
        # longer combines every row.
        _rearm_sums(launch_mb, row, task)
    if BF16_EXPERTS:
        RK: tl.constexpr = sliced(1, L2)
        k2 = pin(tl.arange(0, TOP_K), RK)
        source = pin(mb.poll_pinned("route", k2, RK), RK) // LOCAL_EXPERTS  # each route's expert -> its source slot
        j2 = pin(tl.arange(0, COMB_COLS // 2), sliced(0, L2))[None, :]
        at = pin(((source[:, None] * TOP_K + k2[:, None]) * OWNED_OUT + task * COMB_COLS) // 2 + j2, L2)
        got = mb.poll_pinned("rr", at, L2)
        lo = pin((got << 16).to(tl.float32, bitcast=True), L2)
        hi = pin((got & -65536).to(tl.float32, bitcast=True), L2)
    else:
        RZ: tl.constexpr = partials_in_rz(schedule.rows(mb.plan), BF16_EXPERTS)
        if ROW_OWNER_COMBINE:
            got = launch_mb.zs_poll_pinned("rz", _rz_index_row_owner(slot, task, L3), L3)
        elif RZ:
            # Zero-sentinel words (ex2's ``rz`` puts): the same words, no tag, re-armed after the cz puts.
            got = launch_mb.zs_poll_pinned("rz", _rz_index(row, task, L3), L3)
        else:
            got = mb.poll_pinned("rr", pin(((src * TOP_K + k) * OWNED_OUT + task * COMB_COLS) // 2 + j, L3), L3)
        lo_all = (got << 16).to(tl.float32, bitcast=True)
        hi_all = (got & -65536).to(tl.float32, bitcast=True)
        # The rank order of the regular path's reduction: 0, then 1, ...
        lo = pin(tl.zeros([TOP_K, COMB_COLS // 2], tl.float32), L2)
        hi = pin(tl.zeros([TOP_K, COMB_COLS // 2], tl.float32), L2)
        sel = pin(tl.broadcast_to(src, SHAPE), L3)  # the condition at the full shape (TLXFixup)
        for p in tl.static_range(WORLD):
            lo += tl.sum(tl.where(sel == p, lo_all, 0.0), axis=0)
            hi += tl.sum(tl.where(sel == p, hi_all, 0.0), axis=0)
    # Without the row-owner combine (up to 4 rows, and on the BF16 experts at every width) the sums' re-arm stores land
    # before this task's puts; with it (the MXFP4 experts at 8 and 16 rows) this task stores nothing before them (topk
    # re-arms the sums; the rz re-arm follows the cz puts). Either way the poll waited on vmcnt too.
    asm_void("s_waitcnt vmcnt(0)")
    lo = lo.to(tl.bfloat16).to(tl.float32) * gain_lo[None, :]
    hi = hi.to(tl.bfloat16).to(tl.float32) * gain_hi[None, :]
    ssq = tl.sum(lo * lo + hi * hi, axis=1)  # [8 routes]
    RL: tl.constexpr = sliced(1, L2)
    kk = pin(tl.arange(0, TOP_K), RL)
    word = pin(ssq, RL).to(tl.int32, bitcast=True)
    if ROW_OWNER_COMBINE:
        # The row's 64 chunks are all on this rank: ss3 is a local exchange between its comb CTAs.
        mb.put_pinned("ss3", task * TOP_K + kk, word, RL)
    else:
        for p in tl.static_range(WORLD):
            mb.put_peer_pinned("ss3", p, (RANK * COMB_TASKS + task) * TOP_K + kk, word, RL)

    tl_: tl.constexpr = blocked([1, 1], [8, 8], [nw, 1], [1, 0])
    rt = pin(tl.arange(0, WORLD * COMB_TASKS), sliced(1, tl_))[:, None]
    kt = pin(tl.arange(0, TOP_K), sliced(0, tl_))[None, :]
    LANES: tl.constexpr = blocked([1], [64], [nw], [0])
    # Two polls at system scope (``ss3`` is a peer region; their layouts differ). The route weights (published
    # before the launch's MoE stages) go first, so the second round trip is not after the wait for the peers' sums.
    got_w = mb.poll_scoped("route", pin(TOP_K + tl.arange(0, TOP_K), LANES), "system", LANES)
    got_s = mb.poll_scoped("ss3", pin(rt * TOP_K + kt, tl_), "system", tl_)
    total = tl.sum(got_s.to(tl.float32, bitcast=True), axis=0)  # [8 routes]
    inv = tl.rsqrt(total / POOLED + POST_EPS)
    scale = convert(inv, RL) * convert(got_w.to(tl.float32, bitcast=True), RL)
    out_lo = tl.sum(lo * scale[:, None], axis=0)
    out_hi = tl.sum(hi * scale[:, None], axis=0)
    CL: tl.constexpr = sliced(0, L2)
    word = pin(bf16.pair_word(out_lo, out_hi), CL)
    COMB_IN_CZ: tl.constexpr = comb_in_cz(schedule.rows(mb.plan), BF16_EXPERTS)
    if ROW_OWNER_COMBINE:
        # Zero-sentinel words of the row (``cz``, as at every width past 1); their owner re-armed them (xq).
        tl.static_assert(COMB_IN_CZ)
        cz_at = pin(row * CZ_ROW_WORDS + (task * COMB_COLS) // 2 + jj, CL)
        for p in tl.static_range(WORLD):
            launch_mb.zs_put_peer_pinned("cz", p, cz_at, word, CL)
        barrier()
        launch_mb.zs_rearm_pinned("rz", _rz_index_row_owner(slot, task, L3), L3)
    else:
        if COMB_IN_CZ:
            # As above, the column-owned path's words.
            cz_at = pin(row * CZ_ROW_WORDS + (RANK * OWNED_OUT + task * COMB_COLS) // 2 + jj, CL)
            for p in tl.static_range(WORLD):
                launch_mb.zs_put_peer_pinned("cz", p, cz_at, word, CL)
        else:
            for p in tl.static_range(WORLD):
                mb.put_peer_pinned("cmb", p, (RANK * OWNED_OUT + task * COMB_COLS) // 2 + jj, word, CL)
        if partials_in_rz(schedule.rows(mb.plan), BF16_EXPERTS):
            # Every wave's rz poll is behind the ssq reduction's barrier; this one keeps that explicit. The
            # re-arm follows the cz puts, off the comb's path; the next store to these words comes two launches later.
            barrier()
            launch_mb.zs_rearm_pinned("rz", _rz_index(row, task, L3), L3)


@triton.jit
def _rz_index(row, task, L3: tl.constexpr):
    """The ``rz`` word index of comb task ``task``'s words of row ``row`` in comb's ``[source, route, pair]`` layout."""
    src = pin(tl.arange(0, WORLD), sliced(1, sliced(2, L3)))[:, None, None]
    k = pin(tl.arange(0, TOP_K), sliced(0, sliced(2, L3)))[None, :, None]
    j = pin(tl.arange(0, COMB_COLS // 2), sliced(0, sliced(1, L3)))[None, None, :]
    return pin(row * RZ_ROW_WORDS + ((src * TOP_K + k) * OWNED_OUT + task * COMB_COLS) // 2 + j, L3)


@triton.jit
def _rz_index_row_owner(slot, chunk, L3: tl.constexpr):
    """The ``rz`` word index of chunk ``chunk``'s words (pooled columns ``64 chunk ..``) of the owned row in slot
    ``slot``, in comb's ``[source, route, pair]`` layout."""
    src = pin(tl.arange(0, WORLD), sliced(1, sliced(2, L3)))[:, None, None]
    k = pin(tl.arange(0, TOP_K), sliced(0, sliced(2, L3)))[None, :, None]
    j = pin(tl.arange(0, COMB_COLS // 2), sliced(0, sliced(1, L3)))[None, None, :]
    return pin(slot * RZ_SLOT_WORDS + ((src * TOP_K + k) * POOLED + chunk * COMB_COLS) // 2 + j, L3)


@triton.jit
def rearm_row_sums(launch_mb, row):
    """Re-arm all of row ``row``'s sums in ``ffz`` (topk, before the row's route; ``_rearm_sums`` is comb's
    share of them on the column-owned path)."""
    nw: tl.constexpr = tlx.num_warps()
    RL: tl.constexpr = blocked([SUMS_WORDS // (64 * nw)], [64], [nw], [0])
    at = pin(row * FFZ_ROW_WORDS + SUMS_AT + tl.arange(0, SUMS_WORDS), RL)
    launch_mb.zs_rearm_pinned("ffz", at, RL)


@triton.jit
def ah_put(launch_mb, task, ah_lo, ah_hi, RANK: tl.constexpr):
    """Tail task ``task``'s ``alpha2 h'`` (``attn_tail.tail_stages``' return, owned columns ``128 (task % 8)
    ..`` of row ``task // 8``) into every rank's ``ffz`` row, as zero-sentinel words: the words out reads, which unpool
    no longer puts. A thread's lo / hi pair is one dwordx2, so a wave stores whole runs."""
    row, task = schedule.row_task(task, TAIL_TASKS)
    cl: tl.constexpr = sliced(0, blocked([1, 1], [1, 64], [1, tlx.num_warps()], [1, 0]))  # tail_stages' layout
    j = pin(tl.arange(0, TAIL_COLS // 2), cl)
    at = pin(row * FFZ_ROW_WORDS + AH_AT + RANK * OWNED + task * TAIL_COLS + 2 * j, cl)
    lo = pin(ah_lo, cl).to(tl.int32, bitcast=True)
    hi = pin(ah_hi, cl).to(tl.int32, bitcast=True)
    for p in tl.static_range(WORLD):
        launch_mb.zs_put2_peer_pinned("ffz", p, at, lo, hi, cl)


@triton.jit
def _rearm_sums(launch_mb, row, task):
    """Comb task ``task`` of row ``row``: re-arm its share (a ``COMB_TASKS``-th) of the row's sums in ``ffz``."""
    nw: tl.constexpr = tlx.num_warps()
    N: tl.constexpr = SUMS_WORDS // COMB_TASKS
    # A lane a word; past N (256 words, 512 lanes) the lanes repeat the last word (one more 0 store)
    M: tl.constexpr = N if N > 64 * nw else 64 * nw
    tl.static_assert(M % (64 * nw) == 0)
    RL: tl.constexpr = blocked([M // (64 * nw)], [64], [nw], [0])
    at = pin(row * FFZ_ROW_WORDS + SUMS_AT + task * N + tl.minimum(tl.arange(0, M), N - 1), RL)
    launch_mb.zs_rearm_pinned("ffz", at, RL)


@triton.constexpr_function
def _sums_layout(num_warps):
    return blocked([1, SUMS], [64, 1], [num_warps, 1], [1, 0])


@triton.jit
def _ffn_norms(launch_mb, row):
    """The inverse RMS of the post-FFN norm and of the next layer's input norm of row ``row``, from every rank's
    sums in ``ffz`` (zero-sentinel words; the comb re-arms them without the row-owner combine (``_rearm_sums``), topk
    with it (``rearm_row_sums``))."""
    sl: tl.constexpr = _sums_layout(tlx.num_warps())
    got = launch_mb.zs_poll_pinned("ffz", _ffn_sums_index(row), sl)
    return _ffn_scales(got)


@triton.jit
def _ffn_sums_index(row):
    """The ``ffz`` word index of row ``row``'s sums, every rank's and task's 4."""
    sl: tl.constexpr = _sums_layout(tlx.num_warps())
    rt = pin(tl.arange(0, WORLD * UNPOOL_TASKS), sliced(1, sl))[:, None]
    qt = pin(tl.arange(0, SUMS), sliced(0, sl))[None, :]
    return pin(row * FFZ_ROW_WORDS + SUMS_AT + rt * SUMS + qt, sl)


@triton.jit
def _ffn_scales(got):
    """:func:`_ffn_norms` from the polled sums (:func:`_ffn_sums_index`)."""
    qt = pin(tl.arange(0, SUMS), sliced(0, _sums_layout(tlx.num_warps())))
    total = tl.sum(got.to(tl.float32, bitcast=True), axis=0)  # [4 sums]
    ss_y = tl.sum(tl.where(qt == 0, total, 0.0), axis=0)
    ss_by = tl.sum(tl.where(qt == 1, total, 0.0), axis=0)
    ss_x = tl.sum(tl.where(qt == 2, total, 0.0), axis=0)
    ss_ah = tl.sum(tl.where(qt == 3, total, 0.0), axis=0)
    inv = tl.rsqrt(ss_y / HIDDEN + POST_EPS)
    # The sum of h''^2 over all columns: inv^2 ss_by + 2 inv ss_x + ss_ah.
    ss_h = tl.maximum(inv * inv * ss_by + 2.0 * inv * ss_x + ss_ah, 0.0)
    return inv, tl.rsqrt(ss_h / HIDDEN + PRE_EPS)


@triton.constexpr_function
def unpool_halves(rows):
    """Row groups of unpool: past 4 rows (8 or 16), two tasks of each column block take half the rows each."""
    rows = int(rows)
    return 2 if rows in (8, 16) else 1


@triton.constexpr_function
def _unpool_layout(num_warps):
    """Unpool's ``[row, kind, pair]`` layout: a wave per row, the kinds and the pairs over 8 x 8 lanes."""
    return blocked([1, 1, 1], [1, 8, 8], [num_warps, 1, 1], [2, 1, 0])


@triton.jit
def unpool_stages(mb, task, w, post_gain, alpha, beta, RANK: tl.constexpr, BF16_EXPERTS: tl.constexpr):
    """Unpool task ``task``: owned hidden columns ``16 (task % 64) ..`` of row group ``task // 64``.

    Args:
        w: This rank's post-expert projection rows, BF16 ``[1024, 4096]`` (``weights.bf16_tiles``).
        post_gain: FP32 ``bf16(w + 1)`` of the post-FFN norm, all 8192 columns.
        alpha: FP32 residual-gate coefficient of the FFN, owned columns.
        beta: FP32 residual-gate coefficient of the FFN, all 8192 columns.
        BF16_EXPERTS: after the BF16 experts: the rows come in ``cmb`` (``widths.comb_in_cz``).
    """
    H: tl.constexpr = unpool_halves(schedule.rows(mb.plan))
    R: tl.constexpr = schedule.rows(mb.plan) // H
    EARLY_TERMS: tl.constexpr = _early_terms(schedule.rows(mb.plan))
    nw: tl.constexpr = tlx.num_warps()
    # The task's row group: the mailbox view of its first row.
    launch_mb = mb
    row0 = (task // UNPOOL_TASKS) * R
    mb = mb.row(row0)
    task = task % UNPOOL_TASKS
    tiles = bf16.load_weight_tiles(
        w,
        nb0=task,
        K=POOLED,
        kit0=0,
        KITS=POOLED // 32,
        SPLIT=8,
        NW=1,
        GROUP=1,
        GROUP_STRIDE=0,
    )
    # The parameters load before the polls: a load after a poll would start only when the poll returns.
    LANES: tl.constexpr = blocked([1], [64], [nw], [0])
    j = pin(tl.arange(0, UNPOOL_COLS // 2), LANES)
    c = task * UNPOOL_COLS + 2 * j
    post_lo = tl.load(post_gain + RANK * OWNED + c)
    post_hi = tl.load(post_gain + RANK * OWNED + c + 1)
    b_lo = tl.load(beta + RANK * OWNED + c)
    b_hi = tl.load(beta + RANK * OWNED + c + 1)
    a_lo = tl.load(alpha + c)
    a_hi = tl.load(alpha + c + 1)
    # Every row's h' of the task's pairs, in the epilogue's [row, pair] layout. Polled before the combined rows: h'
    # landed long before, so the poll costs no round trip after theirs; its vmcnt wait covers the weight tiles and
    # parameters issued above, which the GEMV needs before the combined rows anyway.
    RPP: tl.constexpr = next_pow2(R)
    L3: tl.constexpr = _unpool_layout(nw)
    P2: tl.constexpr = sliced(1, L3)
    hr = pin(tl.arange(0, RPP), sliced(1, P2))[:, None]
    hc = task * UNPOOL_COLS + 2 * pin(tl.arange(0, UNPOOL_COLS // 2), sliced(0, P2))
    hat = pin(mb.row_offset(hr) + hc[None, :], P2)
    hp_lo_w, hp_hi_w = mb.poll_group(("hp", "hp"), (hat, hat + 1), P2)
    if EARLY_TERMS:
        # alpha h' and its row sums now, in the wait for the combined rows (the same ops as the epilogue's, below; see
        # _early_terms).
        CPH: tl.constexpr = sliced(0, P2)
        SHH: tl.constexpr = [RPP, UNPOOL_COLS // 2]
        hp_lo = hp_lo_w.to(tl.float32, bitcast=True)
        hp_hi = hp_hi_w.to(tl.float32, bitcast=True)
        a2_lo = pin(convert(a_lo, CPH)[None, :], P2)
        a2_hi = pin(convert(a_hi, CPH)[None, :], P2)
        ah_lo = a2_lo * hp_lo
        ah_hi = a2_hi * hp_hi
        s_ah = pin(tl.broadcast_to(tl.sum(tl.fma(ah_lo, ah_lo, ah_hi * ah_hi), axis=1)[:, None], SHH), P2)
    if comb_in_cz(schedule.rows(launch_mb.plan), BF16_EXPERTS):
        # The rows as zero-sentinel words (``cz``): one wave spins on hints of the group's last row first (past
        # one row every wave of many CTAs polls several whole rows), then every word is polled.
        launch_mb.zs_pre_poll_spread("cz", (row0 + R - 1) * CZ_ROW_WORDS, POOLED // 2)
        x_smem = bf16.load_rows_zs(launch_mb, "cz", row0 * CZ_ROW_WORDS, CZ_ROW_WORDS, POOLED, R)
    else:
        if R > 1:
            # Past one row (the BF16 experts) every wave of many CTAs polls several whole rows: one wave spins on
            # hints of the group's last row first.
            mb.row(R - 1).pre_poll_spread("cmb", POOLED // 2)
        x_smem = bf16.load_rows(mb, "cmb", 0, POOLED, R, ONE_POLL=True)
    out = bf16.gemv(x_smem, tiles, FIRST=0, ROWS=R)  # [RP, 16]
    RP: tl.constexpr = out.shape[0]
    # split needs a pair's two values in one thread.
    lo, hi = tl.split(tl.reshape(convert(out, pairs_layout(nw)), [RP, UNPOOL_COLS // 2, 2]))
    # Every row at once: [row, kind, pair], a wave per row. Kinds 0 .. 2 are p (both columns), (alpha h')_lo,
    # (alpha h')_hi of the 8 pairs; kind 3 holds the row's 4 sums. One put per peer serves every row.
    SH2: tl.constexpr = [RP, UNPOOL_COLS // 2]
    j2 = pin(tl.broadcast_to(pin(tl.arange(0, UNPOOL_COLS // 2), sliced(0, P2))[None, :], SH2), P2)
    if not EARLY_TERMS:
        hp_lo = hp_lo_w.to(tl.float32, bitcast=True)
        hp_hi = hp_hi_w.to(tl.float32, bitcast=True)
    p_lo = convert(lo, P2).to(tl.bfloat16).to(tl.float32)
    p_hi = convert(hi, P2).to(tl.bfloat16).to(tl.float32)
    p_word = bf16.pair_word(p_lo, p_hi).to(tl.float32, bitcast=True)
    CP: tl.constexpr = sliced(0, P2)
    # Each [None, :] of a converted vector is pinned to the parent layout before it meets a [row, pair] tensor:
    # unpinned, TLXFixup's layout reconciliation loops.
    y_lo = p_lo * pin(convert(post_lo, CP)[None, :], P2)
    y_hi = p_hi * pin(convert(post_hi, CP)[None, :], P2)
    if not EARLY_TERMS:
        a2_lo = pin(convert(a_lo, CP)[None, :], P2)
        a2_hi = pin(convert(a_hi, CP)[None, :], P2)
    b2_lo = pin(convert(b_lo, CP)[None, :], P2)
    b2_hi = pin(convert(b_hi, CP)[None, :], P2)
    if not EARLY_TERMS:
        ah_lo = a2_lo * hp_lo
        ah_hi = a2_hi * hp_hi
    by_lo = b2_lo * y_lo
    by_hi = b2_hi * y_hi
    if EARLY_TERMS:
        # With the early terms every row sum (s_ah above, s_y, s_by, s_x) is written as explicit FMAs,
        # fma(lo, lo', hi * hi'): only hi * hi' rounds before the add. Without them (one row) the sums are
        # lo * lo' + hi * hi', which an unfused compile (the default) rounds as two products and a sum, so from 2 rows
        # the sums can differ from that form in the last bit.
        s_y = pin(tl.broadcast_to(tl.sum(tl.fma(y_lo, y_lo, y_hi * y_hi), axis=1)[:, None], SH2), P2)
        s_by = pin(tl.broadcast_to(tl.sum(tl.fma(by_lo, by_lo, by_hi * by_hi), axis=1)[:, None], SH2), P2)
        s_x = pin(tl.broadcast_to(tl.sum(tl.fma(ah_lo, by_lo, ah_hi * by_hi), axis=1)[:, None], SH2), P2)
    else:
        s_y = pin(tl.broadcast_to(tl.sum(y_lo * y_lo + y_hi * y_hi, axis=1)[:, None], SH2), P2)
        s_by = pin(tl.broadcast_to(tl.sum(by_lo * by_lo + by_hi * by_hi, axis=1)[:, None], SH2), P2)
        s_x = pin(tl.broadcast_to(tl.sum(ah_lo * by_lo + ah_hi * by_hi, axis=1)[:, None], SH2), P2)
        s_ah = pin(tl.broadcast_to(tl.sum(ah_lo * ah_lo + ah_hi * ah_hi, axis=1)[:, None], SH2), P2)
    sr = tl.where(j2 == 0, s_y, tl.where(j2 == 1, s_by, tl.where(j2 == 2, s_x, s_ah)))
    SH3: tl.constexpr = [RP, 8, UNPOOL_COLS // 2]
    k = pin(tl.broadcast_to(pin(tl.arange(0, 8), sliced(0, sliced(2, L3)))[None, :, None], SH3), L3)
    j3 = pin(tl.broadcast_to(j2[:, None, :], SH3), L3)
    r3 = pin(tl.broadcast_to(pin(tl.arange(0, RP), sliced(1, P2))[:, None][:, None, :], SH3), L3)
    vals = tl.where(
        k == 0,
        pin(tl.broadcast_to(p_word[:, None, :], SH3), L3),
        tl.where(
            k == 1,
            pin(tl.broadcast_to(ah_lo[:, None, :], SH3), L3),
            tl.where(k == 2, pin(tl.broadcast_to(ah_hi[:, None, :], SH3), L3),
                     pin(tl.broadcast_to(sr[:, None, :], SH3), L3)),
        ),
    )
    col = RANK * OWNED + task * UNPOOL_COLS + 2 * j3
    # p, alpha h' and the sums as zero-sentinel words (``ffz``), one store per peer.
    sums_at = SUMS_AT + (RANK * UNPOOL_TASKS + task) * SUMS + j3
    zat = tl.where(k == 0, col // 2, tl.where(k < 3, AH_AT + col + k - 1, sums_at))
    zidx = pin((row0 + tl.minimum(r3, R - 1)) * FFZ_ROW_WORDS + zat, L3)
    word = pin(vals.to(tl.int32, bitcast=True), L3)
    # Kinds 1 and 2 (alpha h') went out from tail2 (``ah_put``): p and the sums only.
    zput = pin(((k == 0) | ((k == 3) & (j3 < SUMS))) & (r3 < R), L3)
    for p in tl.static_range(WORLD):
        launch_mb.zs_put_peer_pinned("ffz", p, zidx, word, L3, mask=zput)


@triton.jit
def out_stage(
    mb,
    task,
    post_gain,
    beta,
    in_gain,
    a_out,
    h_next,
    tap,
    tap_col,
    tap_row,
    RANK: tl.constexpr,
    TAP: tl.constexpr,
    WHOLE_ROWS: tl.constexpr,
):
    """Out task ``task``: next attention input values ``512 (task % 16) ..`` of row ``task // 16`` to ``a_out`` (BF16
    ``[rows, 8192]``), from every rank's ``ffz``.

    Args:
        post_gain, beta, in_gain: FP32 post-FFN norm gain, FFN residual-gate coefficient and next layer's input norm
            gain, all 8192 columns.
        h_next: FP32 residual out: whole rows ``[rows, 8192]`` (``WHOLE_ROWS``), else the rank's owned columns
            ``[rows, 1024]``.
        tap, tap_col, tap_row: With ``TAP``, every task also stores its columns of ``bf16(h'')`` at ``tap + row *
            tap_row + tap_col``.
        WHOLE_ROWS: 0: the rank's owned columns of the residual; 1: whole rows; 2: whole rows, and ``a_out`` is the
            model's final norm of the BF16-rounded residual (the last layer, a BF16 expert plan: ``fnsum``).
    """
    row, task = schedule.row_task(task, OUT_TASKS)
    launch_mb = mb
    mb = mb.row(row)
    a_out = a_out + row * HIDDEN
    LANES: tl.constexpr = blocked([1], [64], [tlx.num_warps()], [0])
    WORDS: tl.constexpr = HIDDEN // 2 // OUT_TASKS
    i = pin(task * WORDS + tl.arange(0, WORDS), LANES)
    c = 2 * i
    post_lo = tl.load(post_gain + c)
    post_hi = tl.load(post_gain + c + 1)
    b_lo = tl.load(beta + c)
    b_hi = tl.load(beta + c + 1)
    in_lo = tl.load(in_gain + c)
    in_hi = tl.load(in_gain + c + 1)
    # This task's p and alpha h' words (``ffz``), in one round trip: [word, kind] with the 4 kinds (p, lo, hi, p
    # again) in each thread's registers. First: once they are this launch's, so are the row's sums words (their
    # re-arm came before the combined rows the unpool task read), so the sums' poll never reads an earlier launch's.
    QL: tl.constexpr = blocked([1, 4], [64, 1], [tlx.num_warps(), 1], [1, 0])
    qi = pin(task * WORDS + tl.arange(0, WORDS), sliced(1, QL))[:, None]
    qk = pin(tl.arange(0, 4), sliced(0, QL))[None, :]
    q_at = pin(row * FFZ_ROW_WORDS + tl.where(qk == 1, AH_AT + 2 * qi, tl.where(qk == 2, AH_AT + 2 * qi + 1, qi)), QL)
    got = launch_mb.zs_poll_pinned("ffz", q_at, QL)
    # Each unpool task puts its columns and its sums in one store, so the sums' poll after the columns' barely waits.
    inv, inv2 = _ffn_norms(launch_mb, row)
    pw = convert(tl.sum(tl.where(qk == 0, got, 0), axis=1), LANES)
    ah_lo = convert(tl.sum(tl.where(qk == 1, got, 0), axis=1), LANES)
    ah_hi = convert(tl.sum(tl.where(qk == 2, got, 0), axis=1), LANES)
    # y as unpool computed it: the BF16 projection times the gain.
    y_lo = (pw << 16).to(tl.float32, bitcast=True) * post_lo
    y_hi = (pw & -65536).to(tl.float32, bitcast=True) * post_hi
    h_lo = tl.fma(b_lo, y_lo * inv, ah_lo.to(tl.float32, bitcast=True))
    h_hi = tl.fma(b_hi, y_hi * inv, ah_hi.to(tl.float32, bitcast=True))
    if WHOLE_ROWS == 2:
        # The model's final norm (the last layer): ``a_out`` is the norm of bf16(h''), not the inner layers' norm of
        # the FP32 h''. Its sum of squares spans the row's 16 out tasks, one a CTA: each puts its part in the row's
        # ``fnsum`` pair ``task``, then polls the row's 16 pairs and sums them in one order (every task the same). An
        # exchange within the stage: out runs in one round (``schedule.stage_task``), so every task of the row is
        # resident and puts its part before it polls. ``fnsum`` is a tail region: the launch's mailbox addresses it.
        hb_lo = h_lo.to(tl.bfloat16).to(tl.float32)
        hb_hi = h_hi.to(tl.bfloat16).to(tl.float32)
        part = tl.sum(hb_lo * hb_lo + hb_hi * hb_hi, axis=0)
        # The row's 16 pairs in every wave (a replicated layout: one put, and each wave sums them alone).
        k = pin(tl.arange(0, OUT_TASKS), LANES)
        first = row * OUT_TASKS  # the row's pairs
        launch_mb.put_pinned("fnsum", k * 0 + first + task, pin(tl.full(k.shape, 0.0, tl.float32) + part, LANES), LANES,
                             mask=k == 0)
        got = launch_mb.poll_many_pinned(("fnsum", ), (first + k, ), LANES)[0]
        inv_f = tl.rsqrt(tl.sum(got.to(tl.float32, bitcast=True), axis=0) / HIDDEN + PRE_EPS)
        word = bf16.pair_word(hb_lo * inv_f * in_lo, hb_hi * inv_f * in_hi)
    else:
        word = bf16.pair_word(h_lo * inv2 * in_lo, h_hi * inv2 * in_hi)
    tl.store(a_out.to(tl.pointer_type(tl.int32), bitcast=True) + i, word)
    if WHOLE_ROWS:
        at = h_next + row * HIDDEN + c
        tl.store(at, h_lo)
        tl.store(at + 1, h_hi)
    if not WHOLE_ROWS and task // (OUT_TASKS // WORLD) == RANK:
        # The owned columns of the residual output.
        at = h_next + row * OWNED + c - RANK * OWNED
        tl.store(at, h_lo)
        tl.store(at + 1, h_hi)
    if TAP:
        # Every task stores its columns of bf16(h'') to its own rank's tap (each rank computes the
        # whole row the same way), written through: the draft reads the tap past the caches.
        t_at = tap + row.to(tl.int64) * tap_row + tap_col
        tl.store(t_at.to(tl.pointer_type(tl.int32), bitcast=True) + i, bf16.pair_word(h_lo, h_hi), cache_modifier=".wt")
    # Every thread's ffz words were read: re-arm them.
    barrier()
    launch_mb.zs_rearm_pinned("ffz", q_at, QL)
