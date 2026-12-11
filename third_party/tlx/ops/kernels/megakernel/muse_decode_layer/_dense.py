"""Dense GEMM tasks of the ``muse_decode_layer`` kernel: weight tiles streamed by TMA through the CTA's ring (issued
before the task waits for its activations), tcgen05 MMAs for the BF16 projections and FP32 CUDA-core FMAs for the
router."""

import triton
import triton.language as tl
import triton.language.extra.tlx as tlx

from ._layout import WEIGHT_EVICT, NUM_STAGES


@triton.jit
def _issue_d(desc, a_tiles, full, mma_bar, g, row, kb):
    """TMA load of one 256-byte-wide [128 rows] weight tile at column ``kb`` (descriptor elements)."""
    buf = g % NUM_STAGES
    if g >= NUM_STAGES:
        tlx.barrier_wait(mma_bar[buf], ((g // NUM_STAGES) - 1) & 1)
    tlx.barrier_expect_bytes(full[buf], 128 * 256)
    tlx.async_descriptor_load(desc, a_tiles[buf], [row, kb], full[buf], eviction_policy=WEIGHT_EVICT)


@triton.jit
def _dense_pre(desc, a_bf, full, mma_bar, kc, row, k0, NSTEP: tl.constexpr):
    """Issue the first ring loads of a dense task (static weights: before waiting for its activations)."""
    for i in tl.static_range(NUM_STAGES):
        if i < NSTEP:
            _issue_d(desc, a_bf, full, mma_bar, kc + i, row, k0 + i * 128)


@triton.jit
def _dense_pre_part(desc, a_bf, full, mma_bar, kc, row, k0, I0: tl.constexpr, I1: tl.constexpr):
    """Steps [I0, I1) of ``_dense_pre`` (a task whose NSTEP >= I1)."""
    for i in tl.static_range(I0, I1):
        _issue_d(desc, a_bf, full, mma_bar, kc + i, row, k0 + i * 128)


@triton.jit
def _dense_run(desc, a_bf, xb, accd, full, mma_bar, acc_bar, kc, ac, row, k0, NSTEP: tl.constexpr, X, ldx,
               T: tl.constexpr):
    t = tl.arange(0, 16)
    c = tl.arange(0, 128)
    xm = t[:, None] < T
    # The activation slice of step i + 1 is loaded before step i waits for its weight tile, so its global-load
    # latency leaves the per-tile critical path.
    x = tl.load(X + t[:, None] * ldx + k0 + c[None, :], mask=xm, other=0.0)
    # Two steps of activation look-ahead (with one, the activation slice's L2 latency bounds each step).
    x1 = tl.load(X + t[:, None] * ldx + k0 + 128 + c[None, :], mask=xm & (1 < NSTEP), other=0.0)
    for i in range(NSTEP):
        g = kc + i
        buf = g % NUM_STAGES
        tlx.local_store(xb[buf], x.to(tl.bfloat16))
        tlx.fence_async_shared()
        x = x1
        x1 = tl.load(X + t[:, None] * ldx + k0 + (i + 2) * 128 + c[None, :], mask=xm & (i + 2 < NSTEP), other=0.0)
        tlx.barrier_wait(full[buf], (g // NUM_STAGES) & 1)
        tlx.async_dot(a_bf[buf], tlx.local_trans(xb[buf]), accd[0], use_acc=i > 0, mBarriers=[mma_bar[buf]])
        # Refill the previous step's buffer (its MMA has had a step to finish), not this one's.
        if (i >= 1) & (i - 1 + NUM_STAGES < NSTEP):
            _issue_d(desc, a_bf, full, mma_bar, g - 1 + NUM_STAGES, row, k0 + (i - 1 + NUM_STAGES) * 128)
    tlx.tcgen05_commit(acc_bar[0])
    tlx.barrier_wait(acc_bar[0], ac & 1)
    return tl.trans(tlx.local_load(accd[0])), kc + NSTEP, ac + 1


@triton.jit
def _router_pre(desc, a_f32, full, mma_bar, kc, row, k0, NSTEP: tl.constexpr):
    for i in tl.static_range(NUM_STAGES):
        if i < NSTEP:
            _issue_d(desc, a_f32, full, mma_bar, kc + i, row, k0 + i * 64)


@triton.jit
def _router_run(desc, a_f32, full, mma_bar, kc, row, k0, NSTEP: tl.constexpr, X, ldx, T: tl.constexpr):
    """``[16, 128]`` FP32 = X[:T, k0:k0 + 64 NSTEP] @ Wr[row:row + 128, same]^T, FP32 FMAs on the CUDA cores. The
    task's NSTEP <= NUM_STAGES tiles all sit in the ring at once; each row accumulates elementwise over them
    ([128, 64] per thread block, one reduction at the end), so the work per row stays in registers."""
    tl.static_assert(NSTEP <= NUM_STAGES)
    t = tl.arange(0, 16)
    c = tl.arange(0, 64)
    for i in tl.static_range(NSTEP):
        g = kc + i
        tlx.barrier_wait(full[g % NUM_STAGES], (g // NUM_STAGES) & 1)
    acc = tl.zeros([16, 128], tl.float32)
    # The k-step loop is unrolled, so the activation slices of all steps are loaded together.
    if T >= 2:
        # Two rows per pass over the ring tiles: each weight tile is read from shared memory once per row PAIR (the
        # per-row FMA order is that of one row at a time).
        for r in range(0, T, 2):
            acc2 = tl.zeros([128, 64], tl.float32)
            acc3 = tl.zeros([128, 64], tl.float32)
            for q in tl.static_range(NSTEP):
                w = tlx.local_load(a_f32[(kc + q) % NUM_STAGES])
                x = tl.load(X + r * ldx + k0 + q * 64 + c)
                x3 = tl.load(X + (r + 1) * ldx + k0 + q * 64 + c)
                acc2 = tl.fma(w, x[None, :], acc2)
                acc3 = tl.fma(w, x3[None, :], acc3)
            acc = tl.where(t[:, None] == r, tl.sum(acc2, 1)[None, :], acc)
            acc = tl.where(t[:, None] == r + 1, tl.sum(acc3, 1)[None, :], acc)
    else:
        for r in range(T):
            acc2 = tl.zeros([128, 64], tl.float32)
            for q in tl.static_range(NSTEP):
                w = tlx.local_load(a_f32[(kc + q) % NUM_STAGES])
                x = tl.load(X + r * ldx + k0 + q * 64 + c)
                acc2 = tl.fma(w, x[None, :], acc2)
            acc = tl.where(t[:, None] == r, tl.sum(acc2, 1)[None, :], acc)
    for u in tl.static_range(NSTEP):
        tlx.barrier_arrive(mma_bar[(kc + u) % NUM_STAGES])
    return acc, kc + NSTEP
