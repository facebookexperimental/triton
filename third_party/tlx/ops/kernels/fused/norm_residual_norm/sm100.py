"""Post-RMSNorm, gated residual add and pre-RMSNorm of one residual-stream boundary, on sm100.

The one-CTA kernels hold a row in registers in one TLX layout, ``H // 512`` warps with two runs of 8 contiguous
elements per thread, so a BF16 run is one 128-bit access and an FP32 run one 256-bit access (128-bit when an FP32
tensor is not 32-byte aligned). Four kernels cover the token range, measured on GB300 (152 SMs) at H = 8192:

- Up to one row per SM at H = 8192, a cluster of C CTAs takes each row (8 CTAs of 4 warps while all the rows'
  clusters run at once, then 4): a one-CTA program reads its row and the weights through one SM, which kept a 1-row
  call at 3.4 us. Each
  CTA loads its contiguous H / C chunk and the matching weights, and the CTAs exchange their two partial sums through
  distributed shared memory: lane j of CTA s stores into slot j of CTA s ^ j, one ``st.async`` per lane.
- Up to one row per SM at other H, one program per row issues every load (branch, stream, gate, weights) before the
  first reduction, so the call waits for one DRAM round trip.
- Past one row per SM at H = 8192 (up to four rows per SM), at 16384, and past 12 rows per SM at H = 8192, one program
  per row loads the gate and the pre-norm weight after the first row sum (their latency hides behind the second
  one), within 64 registers per thread so that two programs share an SM at H = 8192. At H = 4096 the early kernel
  runs at every row count.
- Past four and up to 12 rows per SM at H = 8192, one persistent program per SM keeps the weights and gate in
  registers and streams the branch and stream rows of its next two rows into shared memory with ``cp.async.bulk``
  while it computes the current one. The pre-norm sum of a row and the post-norm sum of the next row are reduced
  together, so a row costs one block reduction.

Every row sum is ``tl.sum(..., reduction_ordering=INNER_TREE)``: the balanced binary tree over the row's elements,
whatever the layout, the number of warps or the CTA that holds them. A cluster CTA's chunk sum is a subtree of that
tree and the tree over the C chunk sums is its top (slot k of CTA i holds the sum of CTA i ^ k; XOR only swaps
siblings, and a + b == b + a). The one-CTA row kernel sums each warp's 256 elements per run with shuffles and then
the 2 * NW warp partials with one warp's shuffle tree, which is the same tree. The kernels are compiled without
floating-point contraction, so a square is rounded before it is added in every kernel. All kernels therefore give
the same bits, and a row's result does not depend on the batch it runs in.

With ``router_out`` every kernel also stores the FP32 pre-norm output before its rounding to BF16 (``out`` is
``router_out`` rounded), in the same pass.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
import triton.language.extra.tlx as tlx

# Element offsets at or past this need 64-bit row offsets.
INT32_OFFSETS = 1 << 31
# Rows in flight per persistent program, besides the one it computes.
RING_SLOTS = 2
# Every row sum is a balanced binary tree over the row's elements, whatever the layout or the CTA split.
TREE = tl.ReductionOrdering.INNER_TREE
# (device, CTAs, warps, flags) -> clusters of the cluster kernel the GPU runs at once.
_MAX_ACTIVE_CLUSTERS = {}


def num_warps(H: int) -> int:
    return H // 512


def cluster_config(rows: int, H: int, max_active) -> tuple[int, int]:
    """(CTAs per row, warps per CTA) of the cluster kernel: eight CTAs per row while every row's cluster runs at once
    (``max_active(C, warps)``: how many such clusters the GPU runs at once; a cluster has to fit in one GPC, so 148
    of 8 x 4 warps on a 152-SM GB300), then four. Measured on GB300 at H = 8192: 8 x 4 warps is 1-10% faster than
    4 x 4 up to 148 rows and 25% slower at 152 (two waves). A CTA holds at least 256 elements, at most 4 warps."""
    for C in (8, 4):
        nwc = max(1, min(4, H // C // 256))
        if C == 4 or rows <= max_active(C, nwc):
            return C, nwc


def pick_kernel(rows: int, H: int, num_sms: int) -> str:
    # At H = 8192 one row per cluster of 4-8 CTAs up to one row per SM: a one-CTA program reads its row (and the
    # weights) through one SM, which caps a 1-row call at about 3.4 us on GB300; spread over 8 SMs it takes 2.9 us.
    if H == 8192 and rows <= num_sms:
        return "cluster"
    # At H = 4096 (8 warps) the early kernel already runs three programs per SM and was the fastest at every row
    # count measured on B200, 4-30% ahead of the late kernel from 149 to 600 rows.
    if rows <= num_sms or H == 4096:
        return "early"
    # Past two waves of late programs (two per SM at 64 registers per thread). The persistent kernel has one row in
    # flight per SM, about 2.3 us per row when the data is in L2, so up to four rows per SM the late kernel is up to
    # 15% faster hot and within -4..+3% flushed (GB300). At H = 16384 the persistent kernel's weights do not fit in
    # registers. From six waves of late programs on, the late kernel's last wave costs little and it beats the
    # persistent one (GB300: tie at 1824 rows, 1-3% ahead flushed and 1-9% hot from 2128).
    if H == 8192 and 4 * num_sms < rows <= 12 * num_sms:
        return "persistent"
    return "late"


@triton.jit
def _layout(H: tl.constexpr):
    NW: tl.constexpr = H // 512
    return tlx.layout(shape=((32, NW), (8, 2)), stride=((8, 256), (1, 256 * NW)))


@triton.jit
def _load(ptr, offs, L: tl.constexpr, ALIGN32: tl.constexpr, VIEW3: tl.constexpr = False):
    p = ptr + offs
    if ALIGN32 and ptr.dtype.element_ty == tl.float32:
        if VIEW3:
            p = tl.multiple_of(p, [1, 1, 32])
        else:
            p = tl.multiple_of(p, 32)
    return tlx.require_layout(tl.load(tlx.require_layout(p, L)), L)


@triton.jit
def _store(ptr, offs, value, L: tl.constexpr, ALIGN32: tl.constexpr, VIEW3: tl.constexpr = False):
    p = ptr + offs
    if ALIGN32 and ptr.dtype.element_ty == tl.float32:
        if VIEW3:
            p = tl.multiple_of(p, [1, 1, 32])
        else:
            p = tl.multiple_of(p, 32)
    tl.store(tlx.require_layout(p, L), tlx.require_layout(value, L))


@triton.jit
def _sum_pair(a, b, ORDER: tl.constexpr):
    return tl.split(tl.sum(tl.join(a, b), 0, reduction_ordering=ORDER))


@triton.jit
def _post_input(branch, post_weight, POST_INPUT_SCALE: tl.constexpr, HAS_POST_WEIGHT: tl.constexpr):
    x = branch.to(tl.float32)
    if HAS_POST_WEIGHT and POST_INPUT_SCALE:
        x = (x * post_weight).to(tl.bfloat16).to(tl.float32)
    return x


@triton.jit
def _new_stream(x, rstd, stream, post_weight, alpha, beta, ALPHA, BETA, POST_INPUT_SCALE: tl.constexpr,
                HAS_POST_WEIGHT: tl.constexpr, GATE: tl.constexpr, GATE_PER_CHANNEL: tl.constexpr):
    normed_branch = x * rstd
    if HAS_POST_WEIGHT and not POST_INPUT_SCALE:
        normed_branch = normed_branch * post_weight
    normed_branch = normed_branch.to(tl.bfloat16).to(tl.float32)
    if GATE:
        if not GATE_PER_CHANNEL:
            alpha = tl.load(ALPHA)
            beta = tl.load(BETA)
        return alpha * stream + beta * normed_branch
    return stream + normed_branch


@triton.jit
def _pre_input(new_stream, PRE_NORM_BF16: tl.constexpr):
    if PRE_NORM_BF16:
        return new_stream.to(tl.bfloat16).to(tl.float32)
    return new_stream


@triton.jit
def _store_output(OUTPUT, ROUTER_OUT, offs, q, rstd, pre_weight, L: tl.constexpr, ALIGN32: tl.constexpr,
                  HAS_PRE_WEIGHT: tl.constexpr, ROUTER: tl.constexpr, VIEW3: tl.constexpr = False):
    """The BF16 pre-norm output and, with ROUTER, the FP32 value it is rounded from."""
    normed = q * rstd
    if HAS_PRE_WEIGHT:
        normed = normed * pre_weight
    _store(OUTPUT, offs, normed.to(tl.bfloat16), L, ALIGN32, VIEW3)
    if ROUTER:
        _store(ROUTER_OUT, offs, normed, L, ALIGN32, VIEW3)


@triton.jit
def _row_layout(H: tl.constexpr):
    """[2, NW, 256] (run, warp, lane x 8) view of a row, with the element offsets of ``_layout``."""
    NW: tl.constexpr = H // 512
    return tlx.layout(shape=((32, NW), (8, 2)), stride=((8, 256), (1, H // 2)))


@triton.jit
def _cta_sum(v, buf, NW: tl.constexpr, ORDER: tl.constexpr):
    """Tree sum of a [2, NW, 256] row. Each warp sums its 256 elements of each run with shuffles, then every warp
    reads the 2 * NW partials one per lane (run-major) and sums them with the count-up shuffle tree: the row's
    balanced tree, with one CTA barrier. ``buf`` is used by this sum only, so no barrier guards its reuse."""
    tlx.local_store(buf, tl.sum(v, 2, reduction_ordering=ORDER))
    LANES: tl.constexpr = tlx.layout(shape=((NW, 2, 16 // NW, NW), (1, )), stride=((1, NW, 0, 0), (0, )))
    p = tlx.local_load(buf, layout=LANES)
    return tl.sum(tl.sum(p, 1, reduction_ordering=ORDER), 0, reduction_ordering=ORDER)


@triton.jit
def _row_kernel(BRANCH, STREAM, OUTPUT, NEW_STREAM, ROUTER_OUT, POST_WEIGHT, PRE_WEIGHT, ALPHA, BETA, post_eps, pre_eps,
                H: tl.constexpr, POST_INPUT_SCALE: tl.constexpr, HAS_POST_WEIGHT: tl.constexpr,
                HAS_PRE_WEIGHT: tl.constexpr, GATE: tl.constexpr, GATE_PER_CHANNEL: tl.constexpr,
                PRE_NORM_BF16: tl.constexpr, ROUTER: tl.constexpr, EARLY: tl.constexpr, ROW64: tl.constexpr,
                ALIGN32: tl.constexpr, ORDER: tl.constexpr):
    # Up to 16 warps the 2 * NW warp partials fit in one warp's lanes, and the kernel does its own CTA sum.
    NW: tl.constexpr = H // 512
    OWN_SUM: tl.constexpr = 2 * NW <= 32
    row = tl.program_id(0).to(tl.int64) if ROW64 else tl.program_id(0)
    if OWN_SUM:
        L: tl.constexpr = _row_layout(H)
        offs = tlx.require_layout(
            tl.arange(0, 2)[:, None, None] * (H // 2) + tl.arange(0, NW)[None, :, None] * 256 +
            tl.arange(0, 256)[None, None, :], L)
        red_x = tlx.local_alloc((2, NW), tl.float32, 1)
        red_q = tlx.local_alloc((2, NW), tl.float32, 1)
    else:
        L: tl.constexpr = _layout(H)
        offs = tlx.require_layout(tl.arange(0, H), L)
    branch = _load(BRANCH + row * H, offs, L, ALIGN32, OWN_SUM)
    stream = _load(STREAM + row * H, offs, L, ALIGN32, OWN_SUM)
    post_weight = 1.0
    alpha = 1.0
    beta = 1.0
    pre_weight = 1.0
    if HAS_POST_WEIGHT:
        post_weight = _load(POST_WEIGHT, offs, L, ALIGN32, OWN_SUM).to(tl.float32)
    if EARLY:
        if GATE_PER_CHANNEL:
            alpha = _load(ALPHA, offs, L, ALIGN32, OWN_SUM)
            beta = _load(BETA, offs, L, ALIGN32, OWN_SUM)
        if HAS_PRE_WEIGHT:
            pre_weight = _load(PRE_WEIGHT, offs, L, ALIGN32, OWN_SUM).to(tl.float32)
    x = _post_input(branch, post_weight, POST_INPUT_SCALE, HAS_POST_WEIGHT)
    if OWN_SUM:
        sum_x = _cta_sum(x * x, tlx.local_view(red_x, 0), NW, ORDER)
    else:
        sum_x = tl.sum(x * x, 0, reduction_ordering=ORDER)
    if GATE_PER_CHANNEL and not EARLY:
        alpha = _load(ALPHA, offs, L, ALIGN32, OWN_SUM)
        beta = _load(BETA, offs, L, ALIGN32, OWN_SUM)
    # Loaded here rather than after the second sum (still no spill at 64 registers): 1% faster at 4096-8356 rows.
    if HAS_PRE_WEIGHT and not EARLY:
        pre_weight = _load(PRE_WEIGHT, offs, L, ALIGN32, OWN_SUM).to(tl.float32)
    new_stream = _new_stream(x, tl.rsqrt(sum_x / H + post_eps), stream, post_weight, alpha, beta, ALPHA, BETA,
                             POST_INPUT_SCALE, HAS_POST_WEIGHT, GATE, GATE_PER_CHANNEL)
    _store(NEW_STREAM + row * H, offs, new_stream, L, ALIGN32, OWN_SUM)
    q = _pre_input(new_stream, PRE_NORM_BF16)
    if OWN_SUM:
        sum_q = _cta_sum(q * q, tlx.local_view(red_q, 0), NW, ORDER)
    else:
        sum_q = tl.sum(q * q, 0, reduction_ordering=ORDER)
    _store_output(OUTPUT + row * H, ROUTER_OUT + row * H, offs, q, tl.rsqrt(sum_q / H + pre_eps), pre_weight, L,
                  ALIGN32, HAS_PRE_WEIGHT, ROUTER, OWN_SUM)


@triton.jit
def _issue(BRANCH, STREAM, branch_buf, stream_buf, bar, row, H: tl.constexpr):
    tlx.barrier_expect_bytes(bar, 6 * H)
    tlx.async_load(BRANCH + row * H, branch_buf, bulk=True, barrier=bar)
    tlx.async_load(STREAM + row * H, stream_buf, bulk=True, barrier=bar)


@triton.jit
def _fetch(k, n_rows, pid, programs, BRANCH, STREAM, branch_bufs, stream_bufs, full, post_weight, H: tl.constexpr,
           NS: tl.constexpr, POST_INPUT_SCALE: tl.constexpr, HAS_POST_WEIGHT: tl.constexpr):
    """The k-th row's post-norm input and stream, from its ring slot, which then takes row k + NS."""
    L: tl.constexpr = _layout(H)
    s = k % NS
    tlx.barrier_wait(full[s], (k // NS) & 1)
    # require_layout on a plain local_load: local_load(layout=L) mixed with pinned global loads makes the TLX layout
    # verifier loop.
    branch = tlx.require_layout(tlx.local_load(branch_bufs[s]), L)
    stream = tlx.require_layout(tlx.local_load(stream_bufs[s]), L)
    # Every warp holds the row in registers before the slot is refilled.
    tl.debug_barrier()
    if k + NS < n_rows:
        _issue(BRANCH, STREAM, branch_bufs[s], stream_bufs[s], full[s], (pid + (k + NS) * programs).to(tl.int64), H)
    return _post_input(branch, post_weight, POST_INPUT_SCALE, HAS_POST_WEIGHT), stream


@triton.jit
def _persistent_kernel(BRANCH, STREAM, OUTPUT, NEW_STREAM, ROUTER_OUT, POST_WEIGHT, PRE_WEIGHT, ALPHA, BETA, rows,
                       post_eps, pre_eps, H: tl.constexpr, POST_INPUT_SCALE: tl.constexpr,
                       HAS_POST_WEIGHT: tl.constexpr, HAS_PRE_WEIGHT: tl.constexpr, GATE: tl.constexpr,
                       GATE_PER_CHANNEL: tl.constexpr, PRE_NORM_BF16: tl.constexpr, ROUTER: tl.constexpr,
                       NS: tl.constexpr, ALIGN32: tl.constexpr, ORDER: tl.constexpr):
    L: tl.constexpr = _layout(H)
    pid = tl.program_id(0)
    programs = tl.num_programs(0)
    n_rows = (rows - pid + programs - 1) // programs
    offs = tlx.require_layout(tl.arange(0, H), L)
    # NS slots of 6 * H bytes (48 KiB each at H = 8192).
    branch_bufs = tlx.local_alloc((H, ), tl.bfloat16, NS)
    stream_bufs = tlx.local_alloc((H, ), tl.float32, NS)
    full = tlx.alloc_barriers(NS, arrive_count=1)
    for i in tl.static_range(NS):
        if i < n_rows:
            _issue(BRANCH, STREAM, branch_bufs[i], stream_bufs[i], full[i], (pid + i * programs).to(tl.int64), H)
    post_weight = 1.0
    alpha = 1.0
    beta = 1.0
    pre_weight = 1.0
    if HAS_POST_WEIGHT:
        post_weight = _load(POST_WEIGHT, offs, L, ALIGN32).to(tl.float32)
    if GATE_PER_CHANNEL:
        alpha = _load(ALPHA, offs, L, ALIGN32)
        beta = _load(BETA, offs, L, ALIGN32)
    if HAS_PRE_WEIGHT:
        pre_weight = _load(PRE_WEIGHT, offs, L, ALIGN32).to(tl.float32)
    x, stream = _fetch(0, n_rows, pid, programs, BRANCH, STREAM, branch_bufs, stream_bufs, full, post_weight, H, NS,
                       POST_INPUT_SCALE, HAS_POST_WEIGHT)
    sum_x, _ = _sum_pair(x * x, x * x, ORDER)
    for k in range(0, n_rows):
        base = (pid + k * programs).to(tl.int64) * H
        new_stream = _new_stream(x, tl.rsqrt(sum_x / H + post_eps), stream, post_weight, alpha, beta, ALPHA, BETA,
                                 POST_INPUT_SCALE, HAS_POST_WEIGHT, GATE, GATE_PER_CHANNEL)
        _store(NEW_STREAM + base, offs, new_stream, L, ALIGN32)
        q = _pre_input(new_stream, PRE_NORM_BF16)
        if k + 1 < n_rows:
            x, stream = _fetch(k + 1, n_rows, pid, programs, BRANCH, STREAM, branch_bufs, stream_bufs, full,
                               post_weight, H, NS, POST_INPUT_SCALE, HAS_POST_WEIGHT)
        sum_q, sum_x = _sum_pair(q * q, x * x, ORDER)
        _store_output(OUTPUT + base, ROUTER_OUT + base, offs, q, tl.rsqrt(sum_q / H + pre_eps), pre_weight, L, ALIGN32,
                      HAS_PRE_WEIGHT, ROUTER)


@triton.jit
def _chunk_layout(S: tl.constexpr, NW: tl.constexpr):
    R: tl.constexpr = S // (256 * NW)
    return tlx.layout(shape=((32, NW), (8, R)), stride=((8, 256), (1, 256 * NW)))


@triton.jit
def _lane_layout(C: tl.constexpr, NW: tl.constexpr):
    # Element j of a [C] tensor in lane j of every warp (lanes >= C and the other warps hold copies).
    return tlx.layout(shape=((C, 32 // C, NW), (1, )), stride=((1, 0, 0), (0, )))


@triton.jit
def _lane_id():
    return tl.inline_asm_elementwise("mov.u32 $0, %laneid;", "=r,r", [tl.zeros((1, ), tl.int32)], dtype=tl.int32,
                                     is_pure=True, pack=1)


@triton.jit
def _cluster_sum(partial, parts, bar, rank, C: tl.constexpr, NW: tl.constexpr, ORDER: tl.constexpr):
    """The row sum from the C chunk sums. Lane j of CTA s writes the CTA's sum into slot j of CTA s ^ j (itself for
    j = 0): one store per lane, issued in parallel. Slot k of CTA i then holds the sum of CTA i ^ k. XOR with i only
    swaps siblings of the balanced tree, and a + b == b + a, so the tree over slots equals the tree over ranks."""
    LL: tl.constexpr = _lane_layout(C, NW)
    v = tlx.require_layout(tl.zeros((C, ), tl.float32) + partial, LL)
    # The peer differs per lane: the store's rank operand is a per-thread value (lane j -> CTA rank ^ j).
    peer = rank ^ tl.sum(_lane_id(), 0)
    tlx.async_remote_shmem_store(dst=parts, src=v, remote_cta_rank=peer, barrier=bar)
    tlx.barrier_wait(bar, 0)
    # Every thread reads all C slots and sums them in registers.
    ALL: tl.constexpr = tlx.layout(shape=((32, NW), (C, )), stride=((0, 0), (1, )))
    return tl.sum(tlx.local_load(parts, layout=ALL), 0, reduction_ordering=ORDER)


@triton.jit
def _cluster_kernel(BRANCH, STREAM, OUTPUT, NEW_STREAM, ROUTER_OUT, POST_WEIGHT, PRE_WEIGHT, ALPHA, BETA, post_eps,
                    pre_eps, H: tl.constexpr, C: tl.constexpr, NWC: tl.constexpr, POST_INPUT_SCALE: tl.constexpr,
                    HAS_POST_WEIGHT: tl.constexpr, HAS_PRE_WEIGHT: tl.constexpr, GATE: tl.constexpr,
                    GATE_PER_CHANNEL: tl.constexpr, PRE_NORM_BF16: tl.constexpr, ROUTER: tl.constexpr,
                    ALIGN32: tl.constexpr, ROW64: tl.constexpr, ORDER: tl.constexpr):
    """One row per cluster of C CTAs, each holding a contiguous H / C chunk. A chunk sum is a subtree of the row's
    tree, so the tree sum of the C chunk sums gives the same bits as the one-CTA kernels."""
    S: tl.constexpr = H // C
    L: tl.constexpr = _chunk_layout(S, NWC)
    bars = tlx.alloc_barriers(2, arrive_count=1)
    parts_x = tlx.local_alloc((C, ), tl.float32, 1)
    parts_q = tlx.local_alloc((C, ), tl.float32, 1)
    rank = tlx.cluster_cta_rank()
    # The barriers take remote stores, so the compiler fences their inits and adds a cluster barrier right after them.
    tlx.barrier_expect_bytes(bars[0], C * 4)
    tlx.barrier_expect_bytes(bars[1], C * 4)
    row = tl.program_id(0) // C
    if ROW64:
        row = row.to(tl.int64)
    offs = tlx.require_layout(tl.arange(0, S), L)
    chunk = rank * S
    branch = _load(BRANCH + row * H + chunk, offs, L, ALIGN32)
    stream = _load(STREAM + row * H + chunk, offs, L, ALIGN32)
    post_weight = 1.0
    alpha = 1.0
    beta = 1.0
    pre_weight = 1.0
    if HAS_POST_WEIGHT:
        post_weight = _load(POST_WEIGHT + chunk, offs, L, ALIGN32).to(tl.float32)
    if GATE_PER_CHANNEL:
        alpha = _load(ALPHA + chunk, offs, L, ALIGN32)
        beta = _load(BETA + chunk, offs, L, ALIGN32)
    if HAS_PRE_WEIGHT:
        pre_weight = _load(PRE_WEIGHT + chunk, offs, L, ALIGN32).to(tl.float32)
    x = _post_input(branch, post_weight, POST_INPUT_SCALE, HAS_POST_WEIGHT)
    sum_x = _cluster_sum(tl.sum(x * x, 0, reduction_ordering=ORDER), tlx.local_view(parts_x, 0), bars[0], rank, C, NWC,
                         ORDER)
    new_stream = _new_stream(x, tl.rsqrt(sum_x / H + post_eps), stream, post_weight, alpha, beta, ALPHA, BETA,
                             POST_INPUT_SCALE, HAS_POST_WEIGHT, GATE, GATE_PER_CHANNEL)
    _store(NEW_STREAM + row * H + chunk, offs, new_stream, L, ALIGN32)
    q = _pre_input(new_stream, PRE_NORM_BF16)
    sum_q = _cluster_sum(tl.sum(q * q, 0, reduction_ordering=ORDER), tlx.local_view(parts_q, 0), bars[1], rank, C, NWC,
                         ORDER)
    _store_output(OUTPUT + row * H + chunk, ROUTER_OUT + row * H + chunk, offs, q, tl.rsqrt(sum_q / H + pre_eps),
                  pre_weight, L, ALIGN32, HAS_PRE_WEIGHT, ROUTER)


def _max_active_clusters(args, flags, C, nwc):
    """How many clusters of C CTAs of nwc warps of the cluster kernel compiled for ``args``/``flags`` the current
    device runs at once (cached; compiles the kernel on first use)."""
    # The driver's query assumes 128-thread CTAs: exact for the 4-warp CTAs of H = 8192, the only width that
    # pick_kernel sends to this kernel.
    key = (torch.cuda.current_device(), C, nwc, *sorted(flags.items()))
    if key not in _MAX_ACTIVE_CLUSTERS:
        kernel = _cluster_kernel.warmup(*args, **flags, C=C, NWC=nwc, num_warps=nwc, ctas_per_cga=(C, 1, 1), grid=(C, ))
        kernel._init_handles()
        _MAX_ACTIVE_CLUSTERS[key] = triton.runtime.driver.active.utils.cuOccupancyMaxActiveClusters(
            kernel.function, kernel.metadata.shared, C)
    return _MAX_ACTIVE_CLUSTERS[key]


def norm_residual_norm(stream, branch, post_weight, post_norm_input_scale, pre_weight, alpha, beta, post_eps, pre_eps,
                       pre_norm_bf16, out, new_stream, router_out=None):
    M, H = branch.shape
    if out is None:
        out = torch.empty(M, H, device=branch.device, dtype=torch.bfloat16)
    if new_stream is None:
        new_stream = torch.empty(M, H, device=branch.device, dtype=torch.float32)
    if M == 0:
        return out, new_stream
    gate_per_channel = alpha is not None and alpha.numel() == H
    fp32 = [t for t in (stream, new_stream, router_out) if t is not None] + ([alpha, beta] if gate_per_channel else [])
    args = (
        branch,
        stream,
        out,
        new_stream,
        router_out if router_out is not None else new_stream,
        post_weight if post_weight is not None else branch,
        pre_weight if pre_weight is not None else branch,
        alpha if alpha is not None else stream,
        beta if beta is not None else stream,
    )
    flags = dict(
        H=H,
        POST_INPUT_SCALE=post_norm_input_scale,
        HAS_POST_WEIGHT=post_weight is not None,
        HAS_PRE_WEIGHT=pre_weight is not None,
        GATE=alpha is not None,
        GATE_PER_CHANNEL=gate_per_channel,
        PRE_NORM_BF16=pre_norm_bf16,
        ROUTER=router_out is not None,
        ALIGN32=all(t.data_ptr() % 32 == 0 for t in fp32),
        ORDER=TREE,
    )
    num_sms = torch.cuda.get_device_properties(branch.device).multi_processor_count
    kind = pick_kernel(M, H, num_sms)
    # cp.async.bulk copies rows from 16-byte-aligned addresses; the late kernel gives the same bits.
    if kind == "persistent" and (branch.data_ptr() % 16 or stream.data_ptr() % 16):
        kind = "late"
    row64 = M * H >= INT32_OFFSETS
    if kind == "cluster":
        args = (*args, float(post_eps), float(pre_eps))
        flags.update(ROW64=row64, num_stages=1, enable_fp_fusion=False)
        C, nwc = cluster_config(M, H, lambda C, nwc: _max_active_clusters(args, flags, C, nwc))
        _cluster_kernel[(M * C, )](*args, **flags, C=C, NWC=nwc, num_warps=nwc, ctas_per_cga=(C, 1, 1))
    elif kind == "persistent":
        # Every program owns at least one row: the kernel fetches its first row before the loop.
        _persistent_kernel[(min(M, num_sms), )](*args, M, float(post_eps), float(pre_eps), **flags, NS=RING_SLOTS,
                                                num_warps=num_warps(H), num_stages=1, enable_fp_fusion=False)
    else:
        # The late kernel runs two programs per SM at H <= 8192 only within 64 registers per thread.
        extra = dict(maxnreg=64) if kind == "late" and H <= 8192 else {}
        _row_kernel[(M, )](*args, float(post_eps), float(pre_eps), **flags, EARLY=kind == "early", ROW64=row64,
                           num_warps=num_warps(H), num_stages=1, enable_fp_fusion=False, **extra)
    return out, new_stream
