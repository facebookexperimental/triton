"""The fused q | k | v | output-gate projection of one Muse Spark rank.

The rank's BF16 weight is ``[2304, 8192]``: 144 blocks of 16 rows. A task takes one block and one half of K
(128 KiB): one CU cannot stream 256 KiB as fast as the memory can, so the q | k | v blocks spread over 160 CTAs.

* qkvg, 160 tasks: the q | k | v blocks (rows 0 .. 1279).
* gate, 128 tasks: the output-gate blocks (rows 1280 .. 2303).

A task issues its weight loads first, then reads its K half of the attention input rows that the previous launch
wrote, and publishes its 16 FP32 partial sums per row. A consumer adds the two halves and rounds the sum to BF16
(:func:`rows`), as the regular path rounds its FP32 sums.
"""

from __future__ import annotations

import triton
import triton.experimental.gluon.language as gl  # layout specs only (glayout)
import triton.language as tl
import triton.language.extra.tlx as tlx

from .. import bf16, mailbox, schedule
from .._tlx import glayout
from ..plan import Stage, placement
from .dims import GATE_ROW, HIDDEN, QKVG

KSPLIT = tl.constexpr(2)
QKV_BLOCKS = tl.constexpr(GATE_ROW // 16)  # 80
GATE_BLOCKS = tl.constexpr((QKVG - GATE_ROW) // 16)  # 64

# FP32 partial sums [K half][row]: of q | k | v, and of the gate.
REGIONS = (
    ("qkvg", int(KSPLIT) * int(GATE_ROW)),
    ("gate", int(KSPLIT) * (int(QKVG) - int(GATE_ROW))),
)


def stages(bases: dict[str, int]) -> tuple[Stage, ...]:
    """QKVG and gate, placed by ``bases``: a task a 16-row block and K half."""
    qkv, gate = placement(bases, ("qkvg", "gate"))
    return (Stage("qkvg", int(KSPLIT * QKV_BLOCKS), qkv,
                  writes=("qkvg", )), Stage("gate", int(KSPLIT * GATE_BLOCKS), gate, writes=("gate", )))


@triton.jit
def _block_stage(mb, task, w, a, a_stride, FIRST: tl.constexpr, N: tl.constexpr, region: tl.constexpr):
    """Task ``task`` of a stage of ``N`` rows from block ``FIRST``: block ``FIRST + task // 2``, K half
    ``task % 2``."""
    R: tl.constexpr = schedule.rows(mb.plan)
    blk = task // KSPLIT
    half = task % KSPLIT
    KITS: tl.constexpr = HIDDEN // 32 // KSPLIT
    tiles = bf16.load_weight_tiles(
        w,
        nb0=FIRST + blk,
        K=HIDDEN,
        kit0=half * KITS,
        KITS=KITS,
        SPLIT=8,
        NW=1,
        GROUP=1,
        GROUP_STRIDE=0,
    )
    x_smem = bf16.load_global_rows(a, a_stride, half * (HIDDEN // KSPLIT), HIDDEN // KSPLIT, R)
    out = bf16.gemv(x_smem, tiles, FIRST=0, ROWS=R)  # FP32 [RP, 16]
    return out, half * N + blk * 16


@triton.constexpr_function
def _rows_put_layout(nw, RP):
    """``BlockedLayout([1, 1], [4, 16], [nw, 1], [1, 0])`` of ``[RP, 16]``: each value in few lanes (the GEMV result layout repeats each value across many lanes, and every copy would be a store)."""
    return glayout(gl.BlockedLayout([1, 1], [4, 16], [nw, 1], [1, 0]), [RP, 16])


@triton.jit
def _put_rows(mb, region: tl.constexpr, out, at):
    """Put the 16 partial sums of every row of ``out`` (FP32 ``[RP, 16]``) at ``at`` of each row's copy of
    ``region``, in one put."""
    R: tl.constexpr = schedule.rows(mb.plan)
    RP: tl.constexpr = out.shape[0]
    cl: tl.constexpr = _rows_put_layout(tlx.num_warps(), RP)
    # + 0.0 maps -0.0 to +0.0, as a sum that starts from zero does.
    v = tlx.require_layout(out + 0.0, cl)
    r = tl.arange(0, RP)[:, None]
    i = tl.arange(0, 16)[None, :]
    # The padding rows repeat the last row; the mask skips their stores. (i >= 0) is always true: it broadcasts the
    # row mask to the tile's shape.
    mb.put_pinned(region, tlx.require_layout(mb.row_offset(r) + at + i, cl), v.to(tl.int32, bitcast=True), cl,
                  mask=tlx.require_layout((r < R) & (i >= 0), cl))


@triton.jit
def qkvg_stage(mb, task, w, a, a_stride):
    """Qkvg task ``task`` (half ``task % 2`` of K of rows ``16 (task // 2) ..``) on a CTA that runs an earlier task:
    :func:`qkvg_stage_entry`'s work after the CTA loaded the peers' bases and the launch tag."""
    out, at = _block_stage(mb, task, w, a, a_stride, 0, GATE_ROW, "qkvg")
    _put_rows(mb, "qkvg", out, at)


@triton.jit
def qkvg_stage_entry(scratch, step, layer, bases, w, a, a_stride, PLAN: tl.constexpr, RANK: tl.constexpr,
                     WORLD: tl.constexpr, task, GATE: tl.constexpr = False, gate_active=False):
    """Qkvg task ``task`` (half ``task % 2`` of K of rows ``16 (task // 2) ..``) as a CTA's first task: its x and
    weight loads go out first; the peers' bases and the launch tag load after x lands (scalar loads: their wait
    would otherwise hold back the stream at entry). With ``GATE`` (the gate stage starts on the same CTAs, so the
    CTA's gate task is ``task`` too), the gate task follows where ``gate_active``, on the x rows already in LDS
    instead of loading them again. Returns the peers' deltas and the tag (``mailbox.load_peers``,
    ``mailbox.launch_tag``) for the CTA's later tasks."""
    R: tl.constexpr = schedule.rows(PLAN)
    blk = task // KSPLIT
    half = task % KSPLIT
    KITS: tl.constexpr = HIDDEN // 32 // KSPLIT
    tiles = bf16.load_weight_tiles(
        w,
        nb0=blk,
        K=HIDDEN,
        kit0=half * KITS,
        KITS=KITS,
        SPLIT=8,
        NW=1,
        GROUP=1,
        GROUP_STRIDE=0,
    )
    x_smem = bf16.load_global_rows(a, a_stride, half * (HIDDEN // KSPLIT), HIDDEN // KSPLIT, R)
    # After x's barrier: ahead of it, the scheduler hoists these scalar loads above the stream's first loads, and the
    # descriptors' lgkmcnt(0) then waits for them.
    deltas = mailbox.load_peers(bases, RANK, layer & 1, WORLD).deltas
    tag = mailbox.launch_tag(step, layer)
    out = bf16.gemv(x_smem, tiles, FIRST=0, ROWS=R)  # FP32 [RP, 16]
    mb = mailbox.Mailbox(scratch, tag, PLAN, mailbox.Peers(deltas, RANK, layer & 1))
    _put_rows(mb, "qkvg", out, half * GATE_ROW + blk * 16)
    if GATE:
        if gate_active:
            g_tiles = bf16.load_weight_tiles(
                w,
                nb0=QKV_BLOCKS + blk,
                K=HIDDEN,
                kit0=half * KITS,
                KITS=KITS,
                SPLIT=8,
                NW=1,
                GROUP=1,
                GROUP_STRIDE=0,
            )
            g_out = bf16.gemv(x_smem, g_tiles, FIRST=0, ROWS=R)  # FP32 [RP, 16]
            _put_rows(mb, "gate", g_out, half * (QKVG - GATE_ROW) + blk * 16)
    return deltas, tag


@triton.jit
def gate_stage(mb, task, w, a, a_stride):
    """Gate task ``task``: half ``task % 2`` of K of gate rows ``16 (task // 2) ..`` (rows ``1280 + 16 (task // 2)
    ..`` of ``w``), as :func:`qkvg_stage_entry`."""
    out, at = _block_stage(mb, task, w, a, a_stride, QKV_BLOCKS, QKVG - GATE_ROW, "gate")
    _put_rows(mb, "gate", out, at)


@triton.jit
def rows(got, AXIS: tl.constexpr):
    """The BF16-rounded projection values (FP32) from the polled partial sums ``got``, whose ``AXIS`` holds (half 0,
    half 1)."""
    halves = got.to(tl.float32, bitcast=True)
    return tl.sum(halves, axis=AXIS).to(tl.bfloat16).to(tl.float32)
