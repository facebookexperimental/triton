"""Output projection and attention tail of one Muse Spark rank.

Rank ``r`` owns hidden columns ``1024 r .. 1024 r + 1023``: it reduces only those columns of the output projection
(a reduce-scatter). Past 8 rows it keeps only that slice of the FP32 residual; up to 8 rows every rank keeps whole
rows (``widths.mirrors_residual``).

* oproj, 128 tasks of 64 output columns: the rank's ``o_proj`` partial (BF16 ``[8192, 1024]``, 128 KiB a task) of
  the gated head-norm output ``z``, rounded to BF16 like the regular path's partial. A task puts its columns of every
  row into the owner rank's ``red`` slot of this rank, as zero-sentinel words (``Mailbox.zs_put_peer_pinned``: 4
  bytes a pair of columns, not a tagged 8-byte pair). tail1 and the router read them; once topk has waited on both
  (``ss1``, ``lg``), the row's rearm task (up to 8 rows, ``moe_route.rearm_stage``) or topk itself (past 8 rows)
  re-arms its row's words.
* tail1, tail2, 8 tasks of 128 owned columns per row on the same CTAs (each task keeps its values in registers from
  one stage to the next):

  - tail1 sums the 8 ranks' partials in rank order and rounds to BF16 (``b``). It puts four partial sums of its
    columns into every rank's ``ss1``: of ``b^2``, ``(beta b)^2``, ``(alpha h)(beta b)`` and ``(alpha h)^2``.
  - tail2, after one exchange: ``inv = rsqrt(mean(b^2) + 1e-8)``, the residual gate ``h' = beta b inv + alpha h``
    (published in ``hp``), and ``u = h' rsqrt(mean(h'^2) + 1e-5) bf16(w + 1)`` (the pre-FFN norm), whose sum of
    squares is the expansion of ``(beta b inv + alpha h)^2`` in the four sums (:func:`norm_scales`). Past 8 rows
    ``u`` goes as BF16 into every rank's ``xin`` as plain words, then one flag per rank in ``xflag``. Up to 8 rows
    (a mirrored residual) tail1 also puts its columns of ``b`` into every rank's ``bx``, and each rank forms ``u`` of
    all 8192 columns itself, into its own ``xin`` (see :func:`h_row`).

Every layout is pinned (``glayouts``). The puts of values that a reduction leaves replicated over lanes or warps
store in place (``put_pinned`` / ``put_peer_pinned``: the Coalesce pass would otherwise re-lay out the atomic store);
the polls of replicated index tensors pack the layout's registers per thread (``poll_pinned``).
"""

from __future__ import annotations

import triton
import triton.language as tl
import triton.language.extra.tlx as tlx

from .. import bf16, mx, schedule
from .._tlx import linear_layout
from ..glayouts import as_linear, blocked, convert, pin, sliced
from ..plan import Stage, placement
from .dims import HIDDEN, Q, WORLD
from .widths import MAX_ROWS, mirrors_residual

OWNED = tl.constexpr(1024)  # hidden columns a rank owns: HIDDEN / WORLD
OPROJ_TASKS = tl.constexpr(128)
OPROJ_COLS = tl.constexpr(64)
TAIL_TASKS = tl.constexpr(8)
TAIL_COLS = tl.constexpr(128)
SUMS = tl.constexpr(4)  # partial sums a tail task puts (see tail_stages)
POST_EPS = tl.constexpr(1e-8)
PRE_EPS = tl.constexpr(1e-5)


# A mirrored residual (``widths.mirrors_residual``: up to 8 rows): every rank holds the residual's whole rows between
# launches (every launch writes them, ``WHOLE_ROWS``), and tail1 also puts its 128 columns of b (BF16 pairs) into
# every rank's ``bx`` in the ss1 round, so tail2 task ``t`` of every rank forms u for source rank ``t``'s 1024 columns
# itself (tail2's expressions, :func:`_gate` and :func:`_norm`: bit-exact) into the rank's own ``xin`` and raises its
# 8 local ``xflag``s. The cross-rank xin round goes; ss1 stays. Past 8 rows the formation costs more than the round it
# saves: there every plan, region and stage is as without the mirror, so the 16-row forms compile to the same code.
@triton.constexpr_function
def h_row(rows):
    """The residual's row stride in a launch of ``rows`` rows: whole rows when the launch mirrors the residual (the
    rank's columns at ``RANK * OWNED``), else the rank's owned columns."""
    return int(HIDDEN) if mirrors_residual(rows) else int(OWNED)


def peers(rows: int) -> tuple[str, ...]:
    """The tail's peer regions in a launch of ``rows`` rows: with whole rows ``bx``, else ``xin`` and ``xflag``."""
    return ("red", "ss1", "bx") if mirrors_residual(rows) else ("red", "ss1", "xin", "xflag")


# ``red`` is a fixed region (``Plan.fixed``): zero-sentinel words of every row a launch may serve, [row][source
# rank][owned column pair], whatever the plan's rows.
FIXED = ("red", )
RED_ROW_WORDS = tl.constexpr(WORLD * OWNED // 2)


def regions(rows: int) -> tuple[tuple[str, int], ...]:
    world, owned, tasks = int(WORLD), int(OWNED), int(TAIL_TASKS)
    return (
        ("red", MAX_ROWS * world * owned // 4),  # zero-sentinel words of BF16 pairs, 2 a pair (see FIXED)
        ("ss1", world * tasks * int(SUMS)),  # FP32 partial sums [rank][task][sum]
        ("hp", owned),  # FP32 owned slice of the residual after attention (h')
        # Words of BF16 pairs of the whole MoE input, rank-major (2 words a pair of the region), and a flag per tail
        # task: [rank][task].
        ("xin", world * owned // 4),
        ("xflag", world * tasks),
    ) + ((("bx", world * owned // 2), ) if mirrors_residual(rows) else ())  # whole rows: b's BF16 pairs, rank-major


def stages(bases: dict[str, int], rows: int) -> tuple[Stage, ...]:
    """Oproj, tail1 and tail2 of ``rows`` token rows, placed by ``bases``."""
    oproj, tail = placement(bases, ("oproj", "tail"))
    tasks = int(TAIL_TASKS) * rows
    return (
        Stage("oproj", int(OPROJ_TASKS), oproj, reads=("z", ), writes=("red", )),
        Stage("tail1", tasks, tail, reads=("red", ), writes=("ss1", "bx") if mirrors_residual(rows) else ("ss1", )),
        Stage("tail2", tasks, tail, reads=("ss1", "bx") if mirrors_residual(rows) else ("ss1", ),
              writes=("hp", "xin", "xflag", "ffz")),
    )


@triton.constexpr_function
def _pairs_layout(num_warps):
    """``BlockedLayout([1, 2], [1, 64], [num_warps, 1], [1, 0])`` of oproj's BF16 result ``[RP, 64]``."""
    return blocked([1, 2], [1, 64], [num_warps, 1], [1, 0])


@triton.constexpr_function
def _word_layout(num_warps, RP):
    """The layout of oproj's ``[RP, 32]`` words (the pairs layout reshaped to ``[RP, 32, 2]`` and split on the last
    dim): lane ``l`` holds word ``l % 32``, warp ``w`` row ``w % RP``, one register."""
    return _split_pairs(_pairs_layout(num_warps), RP)


@triton.constexpr_function
def _split_pairs(L, RP):
    """``L`` over ``[RP, 64]`` with column ``c`` taken as (word ``c // 2``, half ``c % 2``), the half dropped."""
    lin = as_linear(L, [RP, 64])
    # Register 0 is the pair's half (split off); past 8 rows (8 waves), rows 8.. take a register too.
    assert lin.reg_bases[:1] == [[0, 1]] and all(b[1] == 0 for b in lin.reg_bases[1:]), lin.reg_bases
    return linear_layout([[b[0], 0] for b in lin.reg_bases[1:]], [[b[0], b[1] // 2] for b in lin.lane_bases],
                         [[b[0], b[1] // 2] for b in lin.warp_bases], [RP, 32])


@triton.jit
def oproj_stage(mb, task, w, RANK: tl.constexpr):
    """Oproj task ``task``: output columns ``64 task ..`` of every row.

    Args:
        w: The rank's ``o_proj``, BF16 ``[8192, 1024]`` (``weights.bf16_tiles``).
    """
    R: tl.constexpr = schedule.rows(mb.plan)
    NW: tl.constexpr = OPROJ_COLS // 16
    tiles = bf16.load_weight_tiles(
        w,
        nb0=task * NW,
        K=Q,
        kit0=0,
        KITS=Q // 32,
        SPLIT=tlx.num_warps() // NW,
        NW=NW,
        GROUP=NW,
        GROUP_STRIDE=0,
    )
    x_smem = bf16.load_rows(mb, "z", 0, Q, R)
    out = bf16.gemv(x_smem, tiles, FIRST=0, ROWS=R)  # FP32 [RP, 64]
    RP: tl.constexpr = out.shape[0]
    values = convert(out.to(tl.bfloat16), _pairs_layout(tlx.num_warps()))
    WL: tl.constexpr = _word_layout(tlx.num_warps(), RP)
    word = pin(tl.reshape(mx.pack_bf16_pairs(tl.reshape(values, [RP, OPROJ_COLS // 2, 2])), [RP, OPROJ_COLS // 2]), WL)
    r = pin(tl.arange(0, RP)[:, None] + tl.zeros([RP, OPROJ_COLS // 2], tl.int32), WL)
    p = pin(tl.arange(0, OPROJ_COLS // 2)[None, :] + tl.zeros([RP, OPROJ_COLS // 2], tl.int32), WL)
    cols_per_rank: tl.constexpr = OWNED // OPROJ_COLS
    owner = task // cols_per_rank
    at = RANK * (OWNED // 2) + (task % cols_per_rank) * (OPROJ_COLS // 2) + p
    # One put serves every row: the rows are a power of two, so there are no padding rows.
    tl.static_assert(R == RP)
    mb.zs_put_peer_pinned("red", owner, r * RED_ROW_WORDS + at, word, WL)


@triton.constexpr_function
def sums_layout(num_warps):
    """Layout of the ``[WORLD * TAIL_TASKS, SUMS]`` partial sums in ``ss1``."""
    return blocked([1, SUMS], [64, 1], [num_warps, 1], [1, 0])


@triton.jit
def sums_index(num_warps: tl.constexpr):
    """The ``ss1`` pair index of every partial sum, in :func:`sums_layout`."""
    sl: tl.constexpr = sums_layout(num_warps)
    rt = pin(tl.arange(0, WORLD * TAIL_TASKS), sliced(1, sl))[:, None]
    q = pin(tl.arange(0, SUMS), sliced(0, sl))[None, :]
    return pin(rt * SUMS + q, sl)


@triton.jit
def norm_scales(got):
    """The post-attention and pre-FFN norm scales ``(inv, inv2)`` from the polled ``ss1`` pairs
    (:func:`sums_index`)."""
    total = tl.sum(got.to(tl.float32, bitcast=True), axis=0)  # [SUMS]
    q = pin(tl.arange(0, SUMS), sliced(0, sums_layout(tlx.num_warps())))
    ss_b = tl.sum(tl.where(q == 0, total, 0.0), axis=0)
    ss_bb = tl.sum(tl.where(q == 1, total, 0.0), axis=0)
    ss_x = tl.sum(tl.where(q == 2, total, 0.0), axis=0)
    ss_ah = tl.sum(tl.where(q == 3, total, 0.0), axis=0)
    inv = tl.rsqrt(ss_b / HIDDEN + POST_EPS)
    # The sum of h'^2 over all columns: inv^2 ss_bb + 2 inv ss_x + ss_ah.
    ss_h = tl.maximum(inv * inv * ss_bb + 2.0 * inv * ss_x + ss_ah, 0.0)
    return inv, tl.rsqrt(ss_h / HIDDEN + PRE_EPS)


@triton.jit
def _gate(beta, b, inv, ah):
    """tail2's residual gate ``h' = beta b inv + alpha h``: one FMA."""
    return tl.fma(beta, b * inv, ah)


@triton.jit
def _norm(hp, inv2, gain):
    """tail2's MoE input ``u = h' inv2 bf16(w + 1)``."""
    return hp * inv2 * gain


@triton.jit
def tail_stages(mb, task, h, alpha, beta, pre_gain, alpha2, RANK: tl.constexpr, h_w=None, alpha_w=None, beta_w=None,
                gain_w=None):
    """Tail tasks ``task`` of tail1 and tail2: owned columns ``128 (task % 8) ..`` (of the rank's 1024) of row ``task
    // 8``.

    Args:
        h: The rank's FP32 residual slice ``[rows, 1024]`` (the previous launch's).
        alpha, beta: FP32 residual-gate coefficients of the owned columns.
        pre_gain: FP32 ``bf16(w + 1)`` of the pre-FFN norm, owned columns.
        alpha2: FP32 residual-gate coefficients of the FFN (the MoE tail's), owned columns.
        h_w, alpha_w, beta_w, gain_w: with a mirrored residual (``widths.mirrors_residual``), the residual's whole rows
            and all 8192 columns of alpha, beta and pre_gain (``h``, ``alpha``, ``beta``, ``pre_gain`` are then views at
            the rank's columns).

    Returns:
        ``alpha2 h'`` of the task's columns (lo, hi), the words the MoE tail's out reads (``moe_tail.ah_put``).
    """
    row, task = schedule.row_task(task, TAIL_TASKS)
    launch_mb = mb  # red's words are addressed from the launch's mailbox (a fixed region)
    mb = mb.row(row)
    MIRROR: tl.constexpr = mirrors_residual(schedule.rows(mb.plan))
    h = h + row * h_row(schedule.rows(mb.plan))
    nw: tl.constexpr = tlx.num_warps()
    rl: tl.constexpr = blocked([1, 1], [1, 64], [1, nw], [1, 0])
    cl: tl.constexpr = sliced(0, rl)
    src = pin(tl.arange(0, WORLD), sliced(1, rl))
    j = pin(tl.arange(0, TAIL_COLS // 2), cl)
    # The parameters load before the first poll: a load after a poll would start only when the poll returns.
    c = task * TAIL_COLS + 2 * j
    beta_lo = tl.load(beta + c)
    beta_hi = tl.load(beta + c + 1)
    ah_lo = tl.load(alpha + c) * tl.load(h + c)
    ah_hi = tl.load(alpha + c + 1) * tl.load(h + c + 1)
    gain_lo = tl.load(pre_gain + c)
    gain_hi = tl.load(pre_gain + c + 1)
    a2_lo = tl.load(alpha2 + c)
    a2_hi = tl.load(alpha2 + c + 1)
    red_at = pin(row * RED_ROW_WORDS + src[:, None] * (OWNED // 2) + task * (TAIL_COLS // 2) + j[None, :], rl)
    got = launch_mb.zs_poll_pinned("red", red_at, rl)
    lo_all = (got << 16).to(tl.float32, bitcast=True)
    hi_all = (got & -65536).to(tl.float32, bitcast=True)
    # The rank order of the regular path's reduction: 0, then 1, ...
    lo = pin(tl.zeros([TAIL_COLS // 2], tl.float32), cl)
    hi = pin(tl.zeros([TAIL_COLS // 2], tl.float32), cl)
    # The source rank of every pair, broadcast to the full shape before the select: a select whose condition is a
    # broadcast of a pinned [WORLD, 1] tensor makes TLXFixup's layout reconciliation loop.
    sel = pin(tl.broadcast_to(src[:, None], [WORLD, TAIL_COLS // 2]), rl)
    for p in tl.static_range(WORLD):
        lo += tl.sum(tl.where(sel == p, lo_all, 0.0), axis=0)
        hi += tl.sum(tl.where(sel == p, hi_all, 0.0), axis=0)
    lo = lo.to(tl.bfloat16).to(tl.float32)
    hi = hi.to(tl.bfloat16).to(tl.float32)
    bb_lo = beta_lo * lo
    bb_hi = beta_hi * hi
    lanes: tl.constexpr = blocked([1], [64], [nw], [0])
    q = pin(tl.arange(0, SUMS), lanes)
    sums = tl.where(
        q == 0,
        tl.sum(lo * lo + hi * hi, axis=0),
        tl.where(
            q == 1,
            tl.sum(bb_lo * bb_lo + bb_hi * bb_hi, axis=0),
            tl.where(
                q == 2,
                tl.sum(ah_lo * bb_lo + ah_hi * bb_hi, axis=0),
                tl.sum(ah_lo * ah_lo + ah_hi * ah_hi, axis=0),
            ),
        ),
    )
    word = pin(sums, lanes).to(tl.int32, bitcast=True)
    if MIRROR:
        # b's BF16 pairs of the task's columns into every rank's bx, ahead of the sums (the same round).
        bw = bf16.pair_word(lo, hi)
        for p in tl.static_range(WORLD):
            mb.put_peer_pinned("bx", p, RANK * (OWNED // 2) + c // 2, bw, cl)
    for p in tl.static_range(WORLD):
        mb.put_peer_pinned("ss1", p, (RANK * TAIL_TASKS + task) * SUMS + q, word, lanes)
    if MIRROR:
        # Source rank ``task``'s 1024 columns, a pair a thread: the formation's operands, after the red poll
        # (the loads queue behind no earlier poll) and before the ss1 poll, whose round they overlap.
        WL: tl.constexpr = blocked([1], [64], [nw], [0])
        w = pin(tl.arange(0, OWNED // 2), WL)
        gc = task * OWNED + 2 * w
        hw = h_w + row * HIDDEN
        fb_lo = tl.load(beta_w + gc)
        fb_hi = tl.load(beta_w + gc + 1)
        fah_lo = tl.load(alpha_w + gc) * tl.load(hw + gc)
        fah_hi = tl.load(alpha_w + gc + 1) * tl.load(hw + gc + 1)
        fg_lo = tl.load(gain_w + gc)
        fg_hi = tl.load(gain_w + gc + 1)

    got = mb.poll_pinned("ss1", sums_index(nw), sums_layout(nw))
    inv, inv2 = norm_scales(got)
    hp_lo = _gate(beta_lo, lo, inv, ah_lo)
    hp_hi = _gate(beta_hi, hi, inv, ah_hi)
    # The MoE tail reads h' on other CTAs: through the mailbox, not memory.
    mb.put_pinned("hp", c, hp_lo.to(tl.int32, bitcast=True), cl)
    mb.put_pinned("hp", c + 1, hp_hi.to(tl.int32, bitcast=True), cl)
    u_lo = _norm(hp_lo, inv2, gain_lo)
    u_hi = _norm(hp_hi, inv2, gain_hi)
    if MIRROR:
        # Source rank ``task``'s b (its 8 tail tasks' bx words), u with tail2's expressions (:func:`_gate`,
        # :func:`_norm`), into this rank's own xin; flags ``8 task ..`` stand for that rank's 8 tail tasks (the pool
        # polls all 64 as before).
        fw = mb.poll_pinned("bx", task * (OWNED // 2) + w, WL)
        flo = (fw << 16).to(tl.float32, bitcast=True)
        fhi = (fw & -65536).to(tl.float32, bitcast=True)
        fhp_lo = _gate(fb_lo, flo, inv, fah_lo)
        fhp_hi = _gate(fb_hi, fhi, inv, fah_hi)
        fu_lo = _norm(fhp_lo, inv2, fg_lo)
        fu_hi = _norm(fhp_hi, inv2, fg_hi)
        fword = bf16.pair_word(fu_lo, fu_hi)
        mb.store_words("xin", task * (OWNED // 2) + w, fword)
        mb.raise_flags("xflag", task * TAIL_TASKS, TAIL_TASKS)
    else:
        word = bf16.pair_word(u_lo, u_hi)
        for p in tl.static_range(WORLD):
            mb.store_words_peer("xin", p, RANK * (OWNED // 2) + c // 2, word)
        mb.raise_flag_peers("xflag", RANK * TAIL_TASKS + task)
    # Unpool's product (``ah = a2 * hp``), formed here: its puts leave the MoE tail's boundary exchange.
    return a2_lo * hp_lo, a2_hi * hp_hi
