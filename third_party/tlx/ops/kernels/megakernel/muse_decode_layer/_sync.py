"""Synchronization helpers of the ``muse_decode_layer`` kernel: flag publish / wait, deadlines and the error word.

Every wait is block-uniform: its loop conditions are reductions over the polled tensor or scalar atomics (executed by
one thread and broadcast), never values that differ between threads.

Deadlines. A flag wait (``wait``, ``wait1``) polls with ``tl.atomic_poll`` (one per wait site) in slices of at most
``FLAG_SLICE_NS`` on the GPU global timer: a flag that arrives within the first slice costs only that poll; after a
slice expires the wait reads the error word and gives up once it is set or the slices add up to ``TMO`` ns. A spin on
data words (cross-rank receives, sum-of-squares exchanges, the expert handoff) records each thread's global time when
it starts (``start``, no reduction) and polls until the words arrive, the error word becomes non-zero, or ``TMO`` ns
have passed; it reads the error word and the time only every ``CHECK_POLLS`` polls (``check`` reduces the threads'
elapsed times over the CTA, so the decision is block-uniform), which keeps the poll loop as short as an unbounded spin.
The mbarrier waits of the kernel (TMA loads and MMAs of the CTA's own weight ring, attention stages and accumulators)
have no deadline: each waits for asynchronous copies or MMAs that the same CTA issued earlier, which complete without
any other CTA or rank.

Error word. ``ERR`` points at the poison word of this rank's push plane. A wait that gives up ORs its bit (``ERR_*``)
into it; a cross-rank receive that gives up also ORs ``ERR_PEER`` into the word of every rank (``fail_all``), because
the other ranks' waits may depend on this rank's pushes. Every other wait of every rank then stops at its next check (a
flag wait: when its current slice expires) instead of running into its own deadline, so a launch returns about one
deadline after the first wait gives up, also when a producer never publishes (for example a CTA that is not resident).
A rank whose flag wait, sum-of-squares exchange or expert handoff gave up keeps going and pushes partials built from
undefined data, so the other ranks' outputs are undefined too: the host side reports every rank's error word on every
rank (``Workspace.error``). Once a word is non-zero the outputs of the launch (and of later launches until the
workspace is reset) are undefined, and every launch still completes.
"""

import triton
import triton.language as tl

from ._layout import POISON_OFF
from ._plan import DIMS

ERR_RECV = tl.constexpr(1 << 1)  # this rank: a cross-rank receive gave up
ERR_FLAG = tl.constexpr(1 << 2)  # this rank: a flag wait gave up
ERR_SS = tl.constexpr(1 << 3)  # this rank: a sum-of-squares exchange between the CTAs of a row gave up
ERR_H1 = tl.constexpr(1 << 4)  # this rank: an expert down group gave up on its gate/up values
ERR_PEER = tl.constexpr(1 << 8)  # some rank's cross-rank receive gave up (set on every rank)
CHECK_POLLS = tl.constexpr(64)
FLAG_SLICE_NS = tl.constexpr(100_000)
WORLD = tl.constexpr(DIMS.world)


@triton.jit
def nanosleep(ns):
    tl.inline_asm_elementwise("nanosleep.u32 $1; mov.u32 $0, 0;", "=r,r", [tl.full([], ns, tl.int32)], dtype=tl.int32,
                              is_pure=False, pack=1)


@triton.jit
def start():
    """This thread's global time in ns (one element per thread of the CTA; reduced only in ``check``)."""
    return tl.inline_asm_elementwise("mov.u64 $0, %globaltimer;", "=l,r", [tl.zeros([256], tl.int32)], dtype=tl.int64,
                                     is_pure=False, pack=1)


@triton.jit
def check(ERR, t0, TMO: tl.constexpr):
    """1 when a spin that began at ``t0`` (``start``) must stop: this rank's error word is set or ``TMO`` ns have
    passed (the largest of the threads' elapsed times, so the decision is block-uniform); else 0."""
    return aborted(ERR) | (tl.max(start() - t0, 0) > TMO).to(tl.int32)


@triton.jit
def aborted(ERR):
    """1 when this rank's error word is set (a wait of this launch, or of any rank, gave up), else 0."""
    return (tl.atomic_add(ERR, 0, sem="relaxed", scope="sys") != 0).to(tl.int32)


@triton.jit(noinline=True)
def fail_all(PEERS, ERR, bit):
    """Set ``bit`` in this rank's error word and ``ERR_PEER`` in every rank's. Not inlined: it runs only when a receive
    gives up, and the receives are inlined at many sites."""
    tl.atomic_or(ERR, bit, sem="relaxed", scope="sys")
    for p in tl.static_range(WORLD):
        tl.atomic_or(
            tl.load(PEERS + p).to(tl.pointer_type(tl.int32)) + POISON_OFF, ERR_PEER, sem="relaxed", scope="sys")


@triton.jit
def publish(FLAGS, idx, tag):
    """Release flag ``idx`` for this launch after every thread's stores (one scalar release store)."""
    tl.debug_barrier()
    tl.atomic_xchg(FLAGS + idx, tag, sem="release", scope="gpu")


@triton.jit
def wait(FLAGS, idx, tag, ERR, TMO: tl.constexpr):
    """Block-uniform acquire wait until every flag in ``idx`` (a tensor of indices) holds this launch's tag: one
    ``atomic_poll`` per slice (see the module docstring); gives up when the error word is set after a slice or after
    ``TMO`` ns. Returns 1 if every flag arrived, 0 if it gave up."""
    SL: tl.constexpr = FLAG_SLICE_NS if FLAG_SLICE_NS < TMO else TMO
    NSL: tl.constexpr = (TMO + SL - 1) // SL
    ok = 0
    stop = 0
    n = 0
    while (ok == 0) & (stop == 0):
        ok = tl.min(tl.atomic_poll(FLAGS + idx, tag, sem="acquire", scope="gpu", timeout_ns=SL).to(tl.int32), 0)
        if ok == 0:
            n += 1
            stop = aborted(ERR) | (n >= NSL).to(tl.int32)
    if ok == 0:
        tl.atomic_or(ERR, ERR_FLAG, sem="relaxed", scope="sys")
    tl.debug_barrier()
    return ok


@triton.jit
def wait1(FLAGS, idx, tag, ERR, TMO: tl.constexpr):
    """``wait`` of one flag (a scalar index)."""
    SL: tl.constexpr = FLAG_SLICE_NS if FLAG_SLICE_NS < TMO else TMO
    NSL: tl.constexpr = (TMO + SL - 1) // SL
    ok = 0
    stop = 0
    n = 0
    while (ok == 0) & (stop == 0):
        ok = tl.atomic_poll(FLAGS + idx, tag, sem="acquire", scope="gpu", timeout_ns=SL).to(tl.int32)
        if ok == 0:
            n += 1
            stop = aborted(ERR) | (n >= NSL).to(tl.int32)
    if ok == 0:
        tl.atomic_or(ERR, ERR_FLAG, sem="relaxed", scope="sys")
    tl.debug_barrier()
    return ok
