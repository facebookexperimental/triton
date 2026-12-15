"""Cluster Launch Control (CLC) tile scheduler for core Triton.

CLC is a Blackwell (SM100+) hardware feature for dynamic persistent kernels: a
block that finishes early cancels a pending (not-yet-launched) cluster and takes
over its tile. This module exposes a minimal, opaque scheduler:

    sched = tl.clc_tile_scheduler()      # initialize
    while sched.is_valid():              # more work to steal?
        pid = sched.tile_id[0]           # current tile coord (x); [1]/[2] for y/z
        ... compute ...
        sched = sched.advance()          # fetch the next tile

The scheduler carries the *decoded* tile: an ``is_valid`` predicate and the
(x, y, z) program-id coordinates. The initial tile is simply this CTA's
``program_id`` (with ``is_valid = True``); every later tile comes from a single
high-level ``ttng.clc_advance`` op. The response buffer, mbarrier, phase, and the
issue/wait overlap are ALL handled by a later compiler lowering pass -- the kernel
author writes none of that plumbing. The API is standalone (it does not require
warp specialization).

``ClcTileScheduler`` now lives in ``triton.language.schedule`` as one of the
unified tile schedulers (all share the ``is_valid`` / ``tile_id`` / ``advance``
API); it is re-exported here, and ``clc_tile_scheduler`` remains as the
convenience factory.
"""
import triton.language.core as tl
from triton.language.core import builtin
from triton.language.schedule import ClcTileScheduler

__all__ = ["clc_tile_scheduler", "ClcTileScheduler", "AUTOWS_SES_REVISION"]

# Revision of AutoWS support for separate_epilogue_store (SES), for frameworks
# that turn SES on by default. Revision 1: a register value that feeds
# consumers in different partitions falls back to non-WS instead of computing
# a wrong result (#5176); consecutive device-side TMA descriptor creates share
# one release fence, so SES kernels' producer partitions do not spill (#5694);
# and under a CLC persistent tile loop InterleaveTMem sinks the SES epilogue's
# TMEM loads past store-staging waits, so the epilogue does not spill. A
# backport must carry all three.
AUTOWS_SES_REVISION = 1


@builtin
def clc_tile_scheduler(_semantic=None):
    """Create a CLC tile scheduler for a dynamic persistent kernel (Blackwell).

    Seeds the scheduler with this CTA's own statically-launched tile
    (``program_id`` with ``is_valid = True``); subsequent tiles are fetched via
    CLC work-stealing in ``advance``.
    """
    b = _semantic.builder
    return ClcTileScheduler(
        tl.tensor(b.get_int1(True), tl.int1),
        tl.tensor(b.create_get_program_id(0), tl.int32),
        tl.tensor(b.create_get_program_id(1), tl.int32),
        tl.tensor(b.create_get_program_id(2), tl.int32),
    )
