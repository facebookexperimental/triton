"""M-grouped GEMM over row offsets for sm90 (H100), BF16, with an optional SwiGLU epilogue.

    out[rows of group g] = a[rows of group g] @ b[g]

Group ``g`` owns rows ``[offs[g - 1], offs[g])`` of ``a`` (``offs[-1]`` read as 0). Each group's rows are cut into
128-row tiles (the last one partial: its rows past the group belong to the next group and are not stored), times
column blocks. One persistent CTA per SM takes tiles round-robin (tile ``pid``, ``pid + num_programs``, ...). The
kernel is bound by memory bandwidth at the production shapes: ``b`` holds a weight matrix per group, so each call moves
every active group's weights besides ``a`` and the output.

A producer warp group decodes each tile (the groups' tile prefix sums, formed once per CTA), hands (rows, group, column
block) to the consumers and TMA-loads ``[64, 64]`` row chunks of ``a`` and the matching chunk of ``b[g]`` into a ring;
two consumer warp groups own 64 rows each and accumulate in FP32 over K in order, as torch's grouped GEMM does, so the
output is bitwise ``torch._grouped_mm``'s.

The SwiGLU epilogue takes the up columns ``[0, F)`` and the gate columns ``[F, 2F)`` of ``b`` as two accumulators per
tile and stores both halves of the product and ``bf16(bf16(silu(gate)) * up)``, with ``silu(x) = x / (1 + exp(-x))``
in FP32 and a correctly rounded division.
"""

import torch
import triton
import triton.language as tl
import triton.language.extra.tlx as tlx
from torch._library.triton import wrap_triton
from torch._subclasses.fake_tensor import FakeTensor
from triton.language.extra.cuda import libdevice
from triton.tools.tensor_descriptor import TensorDescriptor

BM = 128  # rows per tile, two consumers of 64
BK = 64  # K per ring slot
BN = 256  # widest output tile (the SwiGLU epilogue: 128 up and 128 gate columns); see `_config`
STAGES = 4  # ring depth at the widest tile
EPI_PLAIN = 0
EPI_SWIGLU = 1


@triton.jit
def _producer(a_desc, b_desc, a_buf, b_buf, bg_buf, full, empty, tile_buf, tile_full, tile_empty, OFFS, E: tl.constexpr,
              EP: tl.constexpr, K: tl.constexpr, N: tl.constexpr, F: tl.constexpr, BN: tl.constexpr, NS: tl.constexpr,
              TS: tl.constexpr, TRANS_B: tl.constexpr, EPI: tl.constexpr):
    # Column blocks per tile row: the SwiGLU tile covers BN // 2 up and BN // 2 gate columns.
    CB: tl.constexpr = BN // 2 if EPI == 1 else BN
    NT: tl.constexpr = (F if EPI == 1 else N) // CB
    re = tl.arange(0, EP)
    ends = tl.load(OFFS + re, mask=re < E, other=0)
    starts = tl.load(OFFS + re - 1, mask=(re > 0) & (re < E), other=0)
    mtc = (ends - starts + 127) // 128  # 128-row tiles per group
    cum = tl.cumsum(mtc, 0)
    excl = cum - mtc
    ntiles = tl.sum(mtc) * NT
    cnt = 0
    tc = 0
    ri = tl.arange(0, 4)
    t = tl.program_id(0)
    while t < ntiles:
        m_lin = t // NT
        nt = t % NT
        g = tl.sum((cum <= m_lin).to(tl.int32))
        row0 = tl.sum(tl.where(re == g, starts, 0)) + 128 * (m_lin - tl.sum(tl.where(re == g, excl, 0)))
        row1 = tl.sum(tl.where(re == g, ends, 0))
        ts = tc % TS
        tlx.barrier_wait(tile_empty[ts], ((tc // TS) & 1) ^ 1)
        info = tl.where(ri == 0, row0, tl.where(ri == 1, row1, tl.where(ri == 2, g, nt)))
        tlx.local_store(tile_buf[ts], info)
        tlx.barrier_arrive(tile_full[ts], 1)
        for k in tl.range(0, K, 64):
            slot = cnt % NS
            tlx.barrier_wait(empty[slot], ((cnt // NS) & 1) ^ 1)
            tlx.barrier_expect_bytes(full[slot], (2 * 64 * 64 + 64 * BN) * 2)
            tlx.async_descriptor_load(a_desc, a_buf[2 * slot], [row0, k], full[slot])
            tlx.async_descriptor_load(a_desc, a_buf[2 * slot + 1], [row0 + 64, k], full[slot])
            if EPI == 1:
                tlx.async_descriptor_load(b_desc, b_buf[slot], [g * K + k, nt * CB], full[slot])
                tlx.async_descriptor_load(b_desc, bg_buf[slot], [g * K + k, F + nt * CB], full[slot])
            elif TRANS_B:
                tlx.async_descriptor_load(b_desc, b_buf[slot], [g * N + nt * BN, k], full[slot])
            else:
                tlx.async_descriptor_load(b_desc, b_buf[slot], [g * K + k, nt * BN], full[slot])
            cnt += 1
        tc += 1
        t += tl.num_programs(0)
    ts = tc % TS  # the end marker
    tlx.barrier_wait(tile_empty[ts], ((tc // TS) & 1) ^ 1)
    tlx.local_store(tile_buf[ts], tl.full([4], -1, tl.int32))
    tlx.barrier_arrive(tile_full[ts], 1)


@triton.jit
def _next_tile(tile_buf, tile_full, tile_empty, tc, TS: tl.constexpr):
    """The next tile's (first row, its group's end row, column block); row0 < 0 marks the end."""
    ts = tc % TS
    tlx.barrier_wait(tile_full[ts], (tc // TS) & 1)
    info = tlx.local_load(tile_buf[ts])
    tlx.barrier_arrive(tile_empty[ts], 1)
    ri = tl.arange(0, 4)
    row0 = tl.sum(tl.where(ri == 0, info, 0))
    row1 = tl.sum(tl.where(ri == 1, info, 0))
    nt = tl.sum(tl.where(ri == 3, info, 0))
    return row0, row1, nt


@triton.jit
def _halves(acc, W: tl.constexpr):
    """[64, 2W] -> its column halves."""
    return tl.split(tl.permute(tl.reshape(acc, (64, 2, W)), (0, 2, 1)))


@triton.jit
def _swiglu_store(u, g, C, ACT, off_h, off_a, m, F: tl.constexpr):
    ub = u.to(tl.bfloat16)
    gb = g.to(tl.bfloat16)
    tl.store(C + off_h, ub, mask=m)
    tl.store(C + off_h + F, gb, mask=m)
    up = ub.to(tl.float32)
    gate = gb.to(tl.float32)
    s = tl.math.div_rn(gate, 1.0 + libdevice.exp(-gate)).to(tl.bfloat16)
    tl.store(ACT + off_a, (s.to(tl.float32) * up).to(tl.bfloat16), mask=m)


@triton.jit
def _consumer(a_buf, b_buf, bg_buf, full, empty, tile_buf, tile_full, tile_empty, C, ACT, CID: tl.constexpr,
              K: tl.constexpr, N: tl.constexpr, F: tl.constexpr, BN: tl.constexpr, NS: tl.constexpr, TS: tl.constexpr,
              TRANS_B: tl.constexpr, EPI: tl.constexpr):
    CB: tl.constexpr = BN // 2 if EPI == 1 else BN
    cnt = 0
    tc = 0
    row0, row1, nt = _next_tile(tile_buf, tile_full, tile_empty, tc, TS)
    while row0 >= 0:
        acc = tl.zeros([64, CB], tl.float32)
        acc_g = tl.zeros([64, CB], tl.float32)
        prev = 0
        for k in tl.range(0, K, 64):
            slot = cnt % NS
            tlx.barrier_wait(full[slot], (cnt // NS) & 1)
            a_t = a_buf[2 * slot + CID]
            if EPI == 1:
                acc = tlx.async_dot(a_t, b_buf[slot], acc)
                acc_g = tlx.async_dot(a_t, bg_buf[slot], acc_g)
                acc = tlx.async_dot_wait(2, acc)
                acc_g = tlx.async_dot_wait(2, acc_g)
            else:
                if TRANS_B:
                    acc = tlx.async_dot(a_t, tlx.local_trans(b_buf[slot]), acc)
                else:
                    acc = tlx.async_dot(a_t, b_buf[slot], acc)
                acc = tlx.async_dot_wait(1, acc)
            if k > 0:
                tlx.barrier_arrive(empty[prev], 1)
            prev = slot
            cnt += 1
        acc = tlx.async_dot_wait(0, acc)
        if EPI == 1:
            acc_g = tlx.async_dot_wait(0, acc_g)
        tlx.barrier_arrive(empty[prev], 1)
        r0 = row0 + CID * 64
        r1 = row1
        c0 = nt * CB
        tc += 1
        # The next tile's id before the epilogue, whose stores drain under the next mainloop.
        n_row0, n_row1, n_nt = _next_tile(tile_buf, tile_full, tile_empty, tc, TS)
        rr = r0 + tl.arange(0, 64)
        m = (rr < r1)[:, None]
        if EPI == 0:
            rc = c0 + tl.arange(0, BN)
            tl.store(C + rr.to(tl.int64)[:, None] * N + rc[None, :], acc.to(tl.bfloat16), mask=m)
        else:
            u0, u1 = _halves(acc, CB // 2)
            g0, g1 = _halves(acc_g, CB // 2)
            rc = c0 + tl.arange(0, CB // 2)
            off_h = rr.to(tl.int64)[:, None] * (2 * F) + rc[None, :]
            off_a = rr.to(tl.int64)[:, None] * F + rc[None, :]
            _swiglu_store(u0, g0, C, ACT, off_h, off_a, m, F)
            _swiglu_store(u1, g1, C, ACT, off_h + CB // 2, off_a + CB // 2, m, F)
        row0, row1, nt = n_row0, n_row1, n_nt


@triton.jit
def _grouped_mm_kernel(a_desc, b_desc, OFFS, C, ACT, E: tl.constexpr, EP: tl.constexpr, K: tl.constexpr,
                       N: tl.constexpr, F: tl.constexpr, BN: tl.constexpr, NS: tl.constexpr, TRANS_B: tl.constexpr,
                       EPI: tl.constexpr):
    TS: tl.constexpr = 2
    CB: tl.constexpr = BN // 2 if EPI == 1 else BN
    a_buf = tlx.local_alloc((64, 64), tl.bfloat16, 2 * NS)
    if TRANS_B:
        b_buf = tlx.local_alloc((BN, 64), tl.bfloat16, NS)
    else:
        b_buf = tlx.local_alloc((64, CB), tl.bfloat16, NS)
    if EPI == 1:
        bg_buf = tlx.local_alloc((64, CB), tl.bfloat16, NS)
    else:
        bg_buf = b_buf
    full = tlx.alloc_barriers(num_barriers=NS, arrive_count=1)
    empty = tlx.alloc_barriers(num_barriers=NS, arrive_count=2)
    tile_buf = tlx.local_alloc((4, ), tl.int32, TS)
    tile_full = tlx.alloc_barriers(num_barriers=TS, arrive_count=1)
    tile_empty = tlx.alloc_barriers(num_barriers=TS, arrive_count=2)
    with tlx.async_tasks():
        with tlx.async_task("default", num_regs=40):
            _producer(a_desc, b_desc, a_buf, b_buf, bg_buf, full, empty, tile_buf, tile_full, tile_empty, OFFS, E, EP,
                      K, N, F, BN, NS, TS, TRANS_B, EPI)
        with tlx.async_task(num_warps=4, num_regs=232):
            _consumer(a_buf, b_buf, bg_buf, full, empty, tile_buf, tile_full, tile_empty, C, ACT, 0, K, N, F, BN, NS,
                      TS, TRANS_B, EPI)
        with tlx.async_task(num_warps=4, num_regs=232):
            _consumer(a_buf, b_buf, bg_buf, full, empty, tile_buf, tile_full, tile_empty, C, ACT, 1, K, N, F, BN, NS,
                      TS, TRANS_B, EPI)


def _config(n, epi):
    """(BN, stages): 256-wide tiles where the width allows and is under 1024, else 128-wide tiles with a deeper ring
    (both fill the same ~192 KB of shared memory)."""
    width = n // 2 if epi == EPI_SWIGLU else n
    if width % (BN // 2 if epi == EPI_SWIGLU else BN) == 0 and n < 1024:
        return BN, STAGES
    return BN // 2, 6


def _launch(a, b_mem, offs, out, act, *, n, f, trans_b, epi):
    """``b_mem`` is ``b``'s memory as a contiguous tensor: ``[E, K, N]``, or ``[E, N, K]`` when ``trans_b``."""
    k = a.shape[1]
    groups = b_mem.shape[0]
    bn, stages = _config(n, epi)
    cb = bn // 2 if epi == EPI_SWIGLU else bn
    # Descriptors over 2-D views, as `wrap_triton` traces only `from_tensor` descriptors of their own base tensor.
    a_desc = TensorDescriptor.from_tensor(a, [64, BK])
    if trans_b:
        b_desc = TensorDescriptor.from_tensor(b_mem.view(groups * n, k), [bn, BK])
    else:
        b_desc = TensorDescriptor.from_tensor(b_mem.view(groups * k, b_mem.shape[2]), [BK, cb])
    num_ctas = torch.cuda.get_device_properties(a.device).multi_processor_count
    wrap_triton(_grouped_mm_kernel)[(num_ctas, )](a_desc, b_desc, offs, out, act, E=groups,
                                                  EP=triton.next_power_of_2(groups), K=k, N=n, F=f, BN=bn, NS=stages,
                                                  TRANS_B=trans_b, EPI=epi, num_warps=4)


def grouped_mm(a, b, offs):
    """Launch the plain GEMM; inputs are validated by ``tlx.ops.grouped_mm``."""
    rows, n = a.shape[0], b.shape[2]
    out = torch.empty(rows, n, device=a.device, dtype=a.dtype)
    if isinstance(a, FakeTensor) or rows == 0:
        return out
    trans_b = not b.is_contiguous()
    b_mem = b.transpose(-2, -1) if trans_b else b
    _launch(a, b_mem, offs, out, out, n=n, f=n, trans_b=trans_b, epi=EPI_PLAIN)
    return out
