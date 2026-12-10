"""A multi-stream residual boundary on Rubin: write a normed branch into S streams, pool them, and RMSNorm the pool.

Each row needs three reductions over all D columns (the branch's sum of squares, the pool's absolute maximum, the
scaled pool's sum of squares), so a row runs on a cluster whose CTAs own column slices and exchange their partials
through distributed shared memory: every CTA stores its partials into the shared memory of every CTA of the cluster,
itself included (``async_remote_shmem_store`` on an mbarrier expecting all the bytes), and adds or maxes them in rank
order, so every CTA gets the same values. A CTA waits for all its peers' stores of every exchange, so none can still
write into a CTA that has left. The streams are read once and written once.

- The persistent kernel (when D splits evenly over 8 CTAs and S is a power of two): clusters of 8 CTAs loop over
  rows, R warp-specialized replicas of 4 warps a CTA, replica r of cluster c taking rows r * clusters + c, + R *
  clusters, ... (a remainder of rows spread over the clusters), so one replica's exchanges overlap the others' work.
  The gains are bulk-copied into shared memory once and the pool weights stored there stream-major (pre-scaled); each
  row's stream slices are bulk-copied into the replica's ring of slots one or two rows ahead, and its branch slice on
  its own barrier (a slot freed once the branch is in registers, so its sum of squares need not wait for the
  streams); a thread holds 4 consecutive columns of each 512-column chunk (16-byte loads and stores), and a row's
  branch and pool stay in registers. Each warp exchanges its own partial (no barrier inside the CTA). The
  (replicas, ring depth) plan is RING_PLANS' for the row count when it fits (the driver's occupancy query, cached).
- The tile kernel (shapes the persistent kernel does not take): a tile of BM rows on a cluster of C CTAs, CTA c
  owning columns [c * BLOCK_N, (c + 1) * BLOCK_N), each exchange shared by the tile's rows; the tile's reads are all
  issued before its first write, and the pool stays in registers.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
import triton.language.extra.tlx as tlx


@triton.jit
def _cluster_reduce(v, rank, barrier, IS_MAX: tl.constexpr, BM: tl.constexpr, C: tl.constexpr):
    """(BM, 1) ``v`` summed (or maxed) over the cluster's C CTAs, in rank order. Every CTA, the executing one too,
    gets ``v`` by st.async: no generic store into the slots, so no proxy fence and no branch per peer."""
    buf = tlx.local_alloc((BM, 1), tl.float32, C)
    mine = buf[rank]
    for i in tl.static_range(C):
        tlx.async_remote_shmem_store(dst=mine, src=v, remote_cta_rank=i, barrier=barrier)
    tlx.barrier_wait(barrier, phase=0)
    total = tlx.local_load(tlx.local_view(buf, 0))
    for i in tl.static_range(1, C):
        part = tlx.local_load(tlx.local_view(buf, i))
        if IS_MAX:
            total = tl.maximum(total, part)
        else:
            total = total + part
    return total


@triton.jit
def _multi_stream_norm_kernel(STREAMS, BRANCH, WRITE_GAIN, POOL_WEIGHT, GAIN_A, GAIN_B, NEW_STREAMS, OUT_A, OUT_B, T,
                              pool_scale, write_eps, sqrt_eps, D: tl.constexpr, S: tl.constexpr, SP: tl.constexpr,
                              BM: tl.constexpr, BLOCK_N: tl.constexpr, C: tl.constexpr):
    rank = tlx.cluster_cta_rank()
    bars = tlx.alloc_barriers(num_barriers=3)
    nbytes: tl.constexpr = BM * 4 * C
    for i in tl.static_range(3):
        tlx.barrier_expect_bytes(bars[i], size=nbytes)
    pool_scale = pool_scale.to(tl.float32)
    write_eps = write_eps.to(tl.float32)
    sqrt_eps = sqrt_eps.to(tl.float32)

    # (rows, streams, columns) tiles.
    rows = tl.program_id(0).to(tl.int64) * BM + tl.arange(0, BM)[:, None, None]
    cols = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)[None, None, :]
    s_idx = tl.arange(0, SP)[None, :, None]
    rlive = rows < T
    clive = cols < D
    slive = (s_idx < S) & clive
    # The constants first (no launch in flight writes them), all of a tile's reads before its first write.
    wg = tl.load(WRITE_GAIN + s_idx * D + cols, mask=slive, other=0.0)
    s_last = tl.permute(s_idx, (0, 2, 1))
    pw_cols = tl.load(POOL_WEIGHT + tl.permute(cols, (0, 2, 1)) * S + s_last,
                      mask=tl.permute(clive, (0, 2, 1)) & (s_last < S), other=0.0)
    pw = tl.permute(pw_cols, (0, 2, 1)) * pool_scale
    ga = tl.load(GAIN_A + cols, mask=clive, other=0.0)
    gb = tl.load(GAIN_B + cols, mask=clive, other=0.0)
    tl.extra.cuda.gdc_wait()
    a = tl.load(BRANCH + rows * D + cols, mask=rlive & clive, other=0.0).to(tl.float32)
    st = tl.load(STREAMS + rows * (S * D) + s_idx * D + cols, mask=rlive & slive, other=0.0)
    tl.extra.cuda.gdc_launch_dependents()

    ss = _cluster_reduce(tl.sum(a * a, axis=2), rank, bars[0], False, BM, C)
    y = a * tl.rsqrt(tl.math.div_rn(ss, D) + write_eps)[:, :, None]
    new = tl.fma(y, wg, st)
    tl.store(NEW_STREAMS + rows * (S * D) + s_idx * D + cols, new, mask=rlive & slive)
    mixed = new * pw
    # Summed in stream order: each step adds one stream's term (the other streams' are zeros).
    p = tl.zeros((BM, 1, BLOCK_N), dtype=tl.float32)
    for s in tl.static_range(S):
        p = p + tl.sum(tl.where(s_idx == s, mixed, 0.0), axis=1, keep_dims=True)

    m = _cluster_reduce(tl.max(tl.abs(p), axis=2), rank, bars[1], True, BM, C)
    scale = tl.maximum(m, sqrt_eps)[:, :, None]
    x = tl.math.div_rn(p, scale)
    sq = _cluster_reduce(tl.sum(x * x, axis=2), rank, bars[2], False, BM, C)
    tiny = tl.math.div_rn(sqrt_eps, scale)
    rstd = tl.rsqrt(tl.math.div_rn(sq[:, :, None], D) + tiny * tiny)
    xn = x * rstd
    tl.store(OUT_A + rows * D + cols, xn * ga, mask=rlive & clive)
    tl.store(OUT_B + rows * D + cols, (xn * gb).to(tl.bfloat16), mask=rlive & clive)


@triton.jit
def _columns(x, N: tl.constexpr, S: tl.constexpr):
    """The S columns of an (N, S) tile held a row a thread, as a tuple of (N,) tensors (in-register for S = 4)."""
    if S == 4:
        even, odd = tl.split(tl.reshape(x, (N, 2, 2)))
        c0, c2 = tl.split(even)
        c1, c3 = tl.split(odd)
        return c0, c1, c2, c3
    else:
        cols = ()
        for s in tl.static_range(S):
            cols = cols + (tl.sum(tl.where(tl.arange(0, S)[None, :] == s, x, 0.0), axis=1), )
        return cols


@triton.jit
def _exchange_warps(v, mine, buf, idx, rank, barrier, phase, IS_MAX: tl.constexpr, C: tl.constexpr, NW: tl.constexpr):
    """The (128 * NW,) ``v`` summed (or maxed) over the cluster: each warp reduces its part and stores it into its slot
    ``mine`` (slot rank * NW + warp of buffer idx, a view made once so the stores to the C CTAs need no barrier between
    them) of every CTA (st.async); a lane then reads one of the C * NW = 32 slots and the warp reduces them, with no
    barrier inside the CTA. The buffer and barrier are reused per row: re-armed once this row's values are in (a
    peer's next value can only come after this CTA's later exchanges)."""
    if IS_MAX:
        w = tl.max(tl.reshape(v, (NW, 128)), axis=1)
    else:
        w = tl.sum(tl.reshape(v, (NW, 128)), axis=1)
    for i in tl.static_range(C):
        tlx.async_remote_shmem_store(dst=mine, src=w, remote_cta_rank=i, barrier=barrier)
    tlx.barrier_wait(barrier, phase=phase)
    tlx.barrier_expect_bytes(barrier, size=4 * NW * C)
    parts = tlx.local_load(tlx.local_view(buf, idx), layout=tlx.layout(shape=((32, NW), (1, )), stride=((1, 0), (1, ))))
    if IS_MAX:
        total = tl.max(parts, axis=0, keep_dims=True)
    else:
        total = tl.sum(parts, axis=0, keep_dims=True)
    return total


@triton.jit
def _fetch_streams(STREAMS, st_buf, bar, row, col0, slot, nbytes_st, D: tl.constexpr, S: tl.constexpr, L: tl.constexpr,
                   K: tl.constexpr):
    tlx.barrier_expect_bytes(bar, size=S * L * 4)
    r64 = row.to(tl.int64)
    for s in tl.static_range(S):
        tlx.async_load(STREAMS + r64 * (S * D) + s * D + col0, tlx.local_view(st_buf, (slot * S + s) * K), bulk=True,
                       bulk_size=nbytes_st, barrier=bar)


@triton.jit
def _fetch_branch(BRANCH, br_buf, bar, row, col0, slot, nbytes_br, D: tl.constexpr, L: tl.constexpr, K: tl.constexpr):
    tlx.barrier_expect_bytes(bar, size=L * 2)
    tlx.async_load(BRANCH + row.to(tl.int64) * D + col0, tlx.local_view(br_buf, slot * K), bulk=True,
                   bulk_size=nbytes_br, barrier=bar)


@triton.jit
def _fetch_first(STREAMS, BRANCH, st_buf, br_buf, ring, bring, cid, ncl, col0, nb_st, nb_br, T, R: tl.constexpr,
                 D: tl.constexpr, S: tl.constexpr, L: tl.constexpr, RING: tl.constexpr, NW: tl.constexpr):
    """Requests every replica's first rows: the branch slots first (each replica's first need), then the stream
    slots."""
    CH: tl.constexpr = 128 * NW
    K: tl.constexpr = (L + CH - 1) // CH
    RB: tl.constexpr = RING + 1 if RING == 1 and R == 2 else RING
    step = ncl * R
    for s in tl.static_range(RB):
        for rep in tl.static_range(R):
            if rep * ncl + cid + s * step < T:
                _fetch_branch(BRANCH, br_buf, bring[rep * RB + s], rep * ncl + cid + s * step, col0, rep * RB + s,
                              nb_br, D, L, K)
    for s in tl.static_range(RING):
        for rep in tl.static_range(R):
            if rep * ncl + cid + s * step < T:
                _fetch_streams(STREAMS, st_buf, ring[rep * RING + s], rep * ncl + cid + s * step, col0, rep * RING + s,
                               nb_st, D, S, L, K)


@triton.jit
def _ld(buf, idx, NW: tl.constexpr):
    """Chunk buffer idx, a thread 4 consecutive columns (one vector load)."""
    return tlx.local_load(tlx.local_view(buf, idx), layout=tlx.layout(shape=((32, NW), (4, )),
                                                                      stride=((4, 128), (1, ))))


@triton.jit
def _ring_rows(STREAMS, BRANCH, NEW_STREAMS, OUT_A, OUT_B, T, write_eps, sqrt_eps, pool_scale, st_buf, br_buf, wg_buf,
               mix_buf, ga_buf, gb_buf, xbuf, ring, bring, xb, cbar, rank, cid, ncl, col0, nb_st, nb_br, rep,
               R: tl.constexpr, D: tl.constexpr, S: tl.constexpr, L: tl.constexpr, C: tl.constexpr, RING: tl.constexpr,
               NW: tl.constexpr, FETCH_WARP: tl.constexpr):
    """Replica rep's rows cid * R + rep, + clusters * R, ...: its own ring slots and exchange slots. A chunk is CH
    columns, 4 consecutive a thread, the last one masked past L."""
    CH: tl.constexpr = 128 * NW
    K: tl.constexpr = (L + CH - 1) // CH
    step = ncl * R
    first = rep * ncl + cid
    mine0 = tlx.local_slice(tlx.local_view(xbuf, rep * 3 + 0), [rank * NW], [NW])
    mine1 = tlx.local_slice(tlx.local_view(xbuf, rep * 3 + 1), [rank * NW], [NW])
    mine2 = tlx.local_slice(tlx.local_view(xbuf, rep * 3 + 2), [rank * NW], [NW])
    RB: tl.constexpr = RING + 1 if RING == 1 and R == 2 else RING
    if FETCH_WARP:
        # The split came before the wait for the previous launch, and the fetch warp requests the first rows, so the
        # replicas start their rows together.
        tl.extra.cuda.gdc_wait()
        if rep == 0:
            tl.extra.cuda.gdc_launch_dependents()
        tlx.barrier_wait(tlx.local_view(cbar, 0), phase=0)
    else:
        # Replica 0's first row was requested before the split. One replica (no split) requests its own here, after
        # the exchange views: a branch before them would leave them out of the kernel's entry block, and Membar then
        # puts a CTA barrier between the remote stores of every exchange.
        for s in tl.static_range(RB):
            if first + s * step < T and (rep > 0 or s > 0 or R == 1):
                _fetch_branch(BRANCH, br_buf, bring[rep * RB + s], first + s * step, col0, rep * RB + s, nb_br, D, L, K)
        for s in tl.static_range(RING):
            if first + s * step < T and (rep > 0 or s > 0 or R == 1):
                _fetch_streams(STREAMS, st_buf, ring[rep * RING + s], first + s * step, col0, rep * RING + s, nb_st, D,
                               S, L, K)
        if R == 1:
            tlx.barrier_wait(tlx.local_view(cbar, 0), phase=0)
    i = 0
    for row in range(first, T, step):
        slot = rep * RING + i % RING
        bslot = rep * RB + i % RB
        phase = i & 1
        tlx.barrier_wait(tlx.local_view(bring, bslot), (i // RB) & 1)
        r64 = row.to(tl.int64)
        # The row's branch and pool stay in registers, a chunk a tuple entry.
        acc = tl.zeros((CH, ), dtype=tl.float32)
        br = ()
        for k in tl.static_range(K):
            a = _ld(br_buf, bslot * K + k, NW).to(tl.float32)
            if (k + 1) * CH > L:
                a = tl.where(k * CH + tl.arange(0, CH) < L, a, 0.0)
            br = br + (a, )
            acc = acc + a * a
        # The branch slot is read: its row RB rows on.
        if row + RB * step < T:
            tlx.fence("async_shared")
            _fetch_branch(BRANCH, br_buf, tlx.local_view(bring, bslot), row + RB * step, col0, bslot, nb_br, D, L, K)
        ss = _exchange_warps(acc, mine0, xbuf, rep * 3 + 0, rank, xb[rep * 3 + 0], phase, False, C, NW)
        ys = tl.rsqrt(tl.math.div_rn(ss, D) + write_eps)
        tlx.barrier_wait(tlx.local_view(ring, slot), (i // RING) & 1)
        m = tl.zeros((CH, ), dtype=tl.float32)
        pool = ()
        for k in tl.static_range(K):
            cols = k * CH + tl.arange(0, CH)
            y = br[k] * ys
            p = tl.zeros((CH, ), dtype=tl.float32)
            for s in tl.static_range(S):
                new = tl.fma(y, _ld(wg_buf, s * K + k, NW), _ld(st_buf, (slot * S + s) * K + k, NW))
                dst = NEW_STREAMS + r64 * (S * D) + s * D + col0 + cols
                if (k + 1) * CH > L:
                    tl.store(dst, new, mask=cols < L)
                else:
                    tl.store(dst, new)
                p = p + new * _ld(mix_buf, s * K + k, NW)
            if (k + 1) * CH > L:
                p = tl.where(cols < L, p, 0.0)
            pool = pool + (p, )
            m = tl.maximum(m, tl.abs(p))
        # The slot is read: its row RING rows on.
        if row + RING * step < T:
            tlx.fence("async_shared")
            _fetch_streams(STREAMS, st_buf, tlx.local_view(ring, slot), row + RING * step, col0, slot, nb_st, D, S, L,
                           K)
        mx = _exchange_warps(m, mine1, xbuf, rep * 3 + 1, rank, xb[rep * 3 + 1], phase, True, C, NW)
        scale = tl.maximum(mx, sqrt_eps)
        inv = tl.math.div_rn(1.0, scale)
        sq = tl.zeros((CH, ), dtype=tl.float32)
        for k in tl.static_range(K):
            x = pool[k] * inv
            sq = sq + x * x
        sqs = _exchange_warps(sq, mine2, xbuf, rep * 3 + 2, rank, xb[rep * 3 + 2], phase, False, C, NW)
        tiny = tl.math.div_rn(sqrt_eps, scale)
        rstd = tl.rsqrt(tl.math.div_rn(sqs, D) + tiny * tiny)
        for k in tl.static_range(K):
            cols = k * CH + tl.arange(0, CH)
            xn = pool[k] * inv * rstd
            o = r64 * D + col0 + cols
            if (k + 1) * CH > L:
                tl.store(OUT_A + o, xn * _ld(ga_buf, k, NW), mask=cols < L)
                tl.store(OUT_B + o, (xn * _ld(gb_buf, k, NW)).to(tl.bfloat16), mask=cols < L)
            else:
                tl.store(OUT_A + o, xn * _ld(ga_buf, k, NW))
                tl.store(OUT_B + o, (xn * _ld(gb_buf, k, NW)).to(tl.bfloat16))
        i += 1


@triton.jit
def _multi_stream_norm_ring_kernel(STREAMS, BRANCH, WRITE_GAIN, POOL_WEIGHT, GAIN_A, GAIN_B, NEW_STREAMS, OUT_A, OUT_B,
                                   T, pool_scale, write_eps, sqrt_eps, D: tl.constexpr, S: tl.constexpr,
                                   L: tl.constexpr, C: tl.constexpr, RING: tl.constexpr, NW: tl.constexpr,
                                   R: tl.constexpr):
    """Rows on a persistent cluster of C CTAs, CTA c owning columns [c * L, (c + 1) * L) as K chunks of CH (4
    consecutive columns a thread, the last chunk masked past L), R warp-specialized replicas of NW warps each taking
    every R-th row (their exchanges overlap). The gains are bulk-copied into shared memory once and the pool weights
    stored there stream-major; each row's stream and branch slices are bulk-copied RING rows ahead; a row's branch and
    pool stay in registers between the exchanges."""
    CH: tl.constexpr = 128 * NW
    K: tl.constexpr = (L + CH - 1) // CH
    rank = tlx.cluster_cta_rank()
    cid = tl.program_id(0) // C
    ncl = tl.num_programs(0) // C
    col0 = rank * L
    st_buf = tlx.local_alloc((CH, ), tl.float32, R * RING * S * K)
    RB: tl.constexpr = RING + 1 if RING == 1 and R == 2 else RING
    br_buf = tlx.local_alloc((CH, ), tl.bfloat16, R * RB * K)
    wg_buf = tlx.local_alloc((CH, ), tl.float32, S * K)
    mix_buf = tlx.local_alloc((CH, ), tl.float32, S * K)
    ga_buf = tlx.local_alloc((CH, ), tl.float32, K)
    gb_buf = tlx.local_alloc((CH, ), tl.float32, K)
    xbuf = tlx.local_alloc((C * NW, ), tl.float32, R * 3)
    ring = tlx.alloc_barriers(num_barriers=R * RING)
    bring = tlx.alloc_barriers(num_barriers=R * RB)
    cbar = tlx.alloc_barriers(num_barriers=1)
    xb = tlx.alloc_barriers(num_barriers=R * 3)
    for i in tl.static_range(R * 3):
        tlx.barrier_expect_bytes(xb[i], size=4 * NW * C)
    pool_scale = pool_scale.to(tl.float32)
    write_eps = write_eps.to(tl.float32)
    sqrt_eps = sqrt_eps.to(tl.float32)
    # Sizes as runtime values: each copy spans several chunk buffers.
    nb_l = cid * 0 + L * 4
    nb_br = cid * 0 + L * 2
    # The constants, once (no launch in flight writes them): the gains by bulk copy, the pool weights (column-major
    # in memory) through registers, stored stream-major and scaled, so a thread reads its 4 columns' weights of a
    # stream with one vector load.
    tlx.barrier_expect_bytes(cbar[0], size=(S + 2) * L * 4)
    for s in tl.static_range(S):
        tlx.async_load(WRITE_GAIN + s * D + col0, tlx.local_view(wg_buf, s * K), bulk=True, bulk_size=nb_l,
                       barrier=cbar[0])
    tlx.async_load(GAIN_A + col0, tlx.local_view(ga_buf, 0), bulk=True, bulk_size=nb_l, barrier=cbar[0])
    tlx.async_load(GAIN_B + col0, tlx.local_view(gb_buf, 0), bulk=True, bulk_size=nb_l, barrier=cbar[0])
    for k in tl.static_range(K):
        c = k * CH + tl.arange(0, CH)
        pw = tl.load(POOL_WEIGHT +
                     (col0 + c)[:, None] * S + tl.arange(0, S)[None, :], mask=(c < L)[:, None], other=0.0) * pool_scale
        pws = _columns(pw, CH, S)
        for s in tl.static_range(S):
            tlx.local_store(tlx.local_view(mix_buf, s * K + k), pws[s])
    # Two replicas: a fetch warp requests the first rows once the previous launch is done, and the replicas wait for
    # it themselves, so the split (and its dispatch) overlaps the previous launch. More replicas keep the warps' plain
    # split: replica 0's first row is requested here, before the split, so its round trip overlaps it (the other
    # replicas request theirs in parallel once split).
    FETCH_WARP: tl.constexpr = R == 2
    if not FETCH_WARP:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
        if R > 1:
            if cid < T:
                _fetch_branch(BRANCH, br_buf, bring[0], cid, col0, 0, nb_br, D, L, K)
                _fetch_streams(STREAMS, st_buf, ring[0], cid, col0, 0, nb_l, D, S, L, K)
            tlx.barrier_wait(cbar[0], phase=0)
    if R == 1:
        _ring_rows(STREAMS, BRANCH, NEW_STREAMS, OUT_A, OUT_B, T, write_eps, sqrt_eps, pool_scale, st_buf, br_buf,
                   wg_buf, mix_buf, ga_buf, gb_buf, xbuf, ring, bring, xb, cbar, rank, cid, ncl, col0, nb_l, nb_br, 0,
                   R, D, S, L, C, RING, NW, FETCH_WARP)
    elif FETCH_WARP:
        with tlx.async_tasks():
            with tlx.async_task("default"):
                _ring_rows(STREAMS, BRANCH, NEW_STREAMS, OUT_A, OUT_B, T, write_eps, sqrt_eps, pool_scale, st_buf,
                           br_buf, wg_buf, mix_buf, ga_buf, gb_buf, xbuf, ring, bring, xb, cbar, rank, cid, ncl, col0,
                           nb_l, nb_br, 0, R, D, S, L, C, RING, NW, FETCH_WARP)
            with tlx.async_task(num_warps=NW, replicate=R - 1):
                _ring_rows(STREAMS, BRANCH, NEW_STREAMS, OUT_A, OUT_B, T, write_eps, sqrt_eps, pool_scale, st_buf,
                           br_buf, wg_buf, mix_buf, ga_buf, gb_buf, xbuf, ring, bring, xb, cbar, rank, cid, ncl, col0,
                           nb_l, nb_br, 1 + tlx.async_task_replica_id(), R, D, S, L, C, RING, NW, FETCH_WARP)
            with tlx.async_task(num_warps=1):
                tl.extra.cuda.gdc_wait()
                _fetch_first(STREAMS, BRANCH, st_buf, br_buf, ring, bring, cid, ncl, col0, nb_l, nb_br, T, R, D, S, L,
                             RING, NW)
    else:
        with tlx.async_tasks():
            with tlx.async_task("default"):
                _ring_rows(STREAMS, BRANCH, NEW_STREAMS, OUT_A, OUT_B, T, write_eps, sqrt_eps, pool_scale, st_buf,
                           br_buf, wg_buf, mix_buf, ga_buf, gb_buf, xbuf, ring, bring, xb, cbar, rank, cid, ncl, col0,
                           nb_l, nb_br, 0, R, D, S, L, C, RING, NW, FETCH_WARP)
            with tlx.async_task(num_warps=NW, replicate=R - 1, share_code=True):
                _ring_rows(STREAMS, BRANCH, NEW_STREAMS, OUT_A, OUT_B, T, write_eps, sqrt_eps, pool_scale, st_buf,
                           br_buf, wg_buf, mix_buf, ga_buf, gb_buf, xbuf, ring, bring, xb, cbar, rank, cid, ncl, col0,
                           nb_l, nb_br, 1 + tlx.async_task_replica_id(), R, D, S, L, C, RING, NW, FETCH_WARP)


# The persistent kernel's clusters of RING_CTAS CTAs of RING_WARPS warps a replica and its (replicas, ring depth) plans.
# Tuned on VR200 at 4 streams of an 11k-wide hidden.
RING_CTAS = 8
RING_WARPS = 4
# (up to rows, replicas, ring depth), measured fastest from 1 to 2048 rows: one replica (no warp specialization) a
# row for 2 to 8 rows, two replicas (two CTAs an SM, with the fetch warp) up to 44, three replicas a row each while
# their clusters fit, four replicas once rows need more.
RING_PLANS = ((1, 2, 1), (8, 1, 1), (44, 2, 1), (66, 3, 1), (88, 4, 1), (132, 3, 2), (None, 4, 1))
_RING_FITS = {}


def _ring_fits(streams, branch, write_gain, pool_weight, gain_a, gain_b, new_streams, out_a, out_b, T, D, S):
    """{(replicas, ring depth): co-resident clusters} of the persistent kernel at (D, S) for the RING_PLANS whose shared
    memory fits; empty when none fits or the shape does not divide (cached; compiles the kernel on first use)."""
    if (D % (RING_CTAS * 8) or S & (S - 1) or branch.stride(0) != D or streams.stride(0) != S * D
            or new_streams.stride(0) != S * D):
        return {}
    fits = _RING_FITS.setdefault((streams.device.index, D, S), {})
    for _, replicas, depth in RING_PLANS:
        if (replicas, depth) not in fits:
            fits[(replicas, depth)] = 0
            try:
                kernel = _multi_stream_norm_ring_kernel.warmup(streams, branch, write_gain, pool_weight, gain_a, gain_b,
                                                               new_streams, out_a, out_b, T, 1.0, 1.0, 1.0, D, S,
                                                               D // RING_CTAS, RING_CTAS, depth, RING_WARPS, replicas,
                                                               num_warps=RING_WARPS, ctas_per_cga=(RING_CTAS, 1,
                                                                                                   1), launch_pdl=True,
                                                               enable_fp_fusion=False, grid=(RING_CTAS, ))
                kernel._init_handles()
                fits[(replicas, depth)] = triton.runtime.driver.active.utils.cuOccupancyMaxActiveClusters(
                    kernel.function, kernel.metadata.shared, RING_CTAS)
            except (triton.runtime.errors.OutOfResources, RuntimeError):  # shared memory past the device's
                pass
    return {(replicas, depth): fits[(replicas, depth)] for _, replicas, depth in RING_PLANS if fits[(replicas, depth)]}


def _ring_plan(fits, T):
    """(replicas, ring depth, clusters) for T rows: RING_PLANS' entry if it fits, else the fitting plan with the most
    rows in flight; None when none fits."""
    for max_rows, replicas, depth in RING_PLANS:
        if max_rows is None or T <= max_rows:
            if (replicas, depth) in fits:
                return replicas, depth, fits[(replicas, depth)]
            break
    if not fits:
        return None
    (replicas, depth), clusters = max(fits.items(), key=lambda f: f[0][0] * f[0][1] * f[1])
    return replicas, depth, clusters


def _clusters(D):
    """(C, BLOCK_N): the widest cluster of at most 8 CTAs whose power-of-two column blocks cover D with every CTA
    holding columns."""
    for c in (8, 6, 4, 2, 1):
        bn = triton.next_power_of_2(triton.cdiv(D, c))
        if triton.cdiv(D, bn) == c:
            return c, bn
    raise AssertionError("unreachable")


def _config(T, D):
    """(rows a tile, CTAs per cluster, BLOCK_N, num_warps), tuned on Rubin at 4 streams of 8k to 12k columns: a row a
    tile for decode batches, else tiles of 4 rows (their three exchanges shared) unless 2-row tiles fit in one wave
    where 4-row ones take two."""
    c, bn = _clusters(D)
    if T <= 16:
        bm, num_warps = 1, 16
    elif T <= 48 or (triton.cdiv(T, 4) > 24 and T < 192):
        bm, num_warps = 2, 8
    else:
        bm, num_warps = 4, 16
    return bm, c, bn, max(4, min(num_warps, bm * bn // 128))


def multi_stream_boundary_norm(streams, branch, write_gain, pool_weight, gain_a, gain_b, pool_scale, write_eps, eps,
                               out):
    T, D = branch.shape
    S = write_gain.shape[0]
    if out is None:
        out = (torch.empty_like(streams), torch.empty(T, D, device=branch.device, dtype=torch.float32),
               torch.empty(T, D, device=branch.device, dtype=torch.bfloat16))
    if T == 0:
        return out
    new_streams, out_a, out_b = out
    plan = _ring_plan(
        _ring_fits(streams, branch, write_gain, pool_weight, gain_a, gain_b, new_streams, out_a, out_b, T, D, S), T)
    if plan is not None:
        replicas, depth, clusters = plan
        _multi_stream_norm_ring_kernel[(min(triton.cdiv(T, replicas), clusters) * RING_CTAS, )](
            streams, branch, write_gain, pool_weight, gain_a, gain_b, new_streams, out_a, out_b, T, float(pool_scale),
            float(write_eps), float(eps)**0.5, D, S, D // RING_CTAS, RING_CTAS, depth, RING_WARPS, replicas,
            num_warps=RING_WARPS, ctas_per_cga=(RING_CTAS, 1, 1), launch_pdl=True, enable_fp_fusion=False)
        return out
    bm, c, bn, num_warps = _config(T, D)
    _multi_stream_norm_kernel[(triton.cdiv(T, bm), c)](streams, branch, write_gain,
                                                       pool_weight, gain_a, gain_b, new_streams, out_a, out_b, T,
                                                       float(pool_scale), float(write_eps), float(eps)**0.5, D, S,
                                                       triton.next_power_of_2(S), bm, bn, c, num_warps=num_warps,
                                                       ctas_per_cga=(1, c, 1), launch_pdl=True, enable_fp_fusion=False)
    return out
