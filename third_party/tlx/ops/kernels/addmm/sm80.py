"""Ampere (sm80) ``tlx.ops.addmm`` implementation.

``input + a @ b`` for row-major BF16 ``a`` (M, K) and ``b`` (K, N) and a bias ``input`` of shape (N,), with FP32
accumulation and the bias added in FP32 before the single rounding to BF16. The schedule targets GEMMs with enough
output tiles for persistent CTAs to hide each tile's pipeline fill and epilogue behind another tile's work.

* Persistent CTAs, two per SM (128x128 tiles, 4 warps, 64x64 per warp, 64KB of operand ring per CTA), so one CTA's
  epilogue overlaps the other's main loop. Each CTA takes its next tile from a global atomic counter, which keeps
  the tiles in flight consecutive in GROUP_M order: every row block of ``a`` is read from DRAM once. A static
  persistent schedule drifts and re-reads ``a``; a plain 2-D grid launched in x order reads it twice.
* The operand ring is TLX shared memory filled with cp.async two k-steps ahead. Two slots suffice because a slot is
  refilled as soon as its k-step is in registers. The producer crosses tile boundaries: the last two k-steps of a
  tile refill their slots with the next tile's first two, so the next tile's loads are in flight during this tile's
  epilogue and no tile pays a pipeline fill.
* The current slot views are loop-carried, so Triton's prefetch pass splits each k-step's dot into k16 slices and
  loads the next k-step's first slice before the loop back-edge.
* Row and column offsets are loop-invariant 32-bit tensors and each k-step adds a scalar base. The last row block is
  shifted back to end at M, so loads are never masked and only stores are.

The full-residual form (a two-dimensional ``input``) is not offered.
"""

import functools

import torch

import triton
import triton.language as tl
import triton.language.extra.tlx as tlx

from ..._catalog import InvalidInput

BLOCK_M, BLOCK_N, GROUP_M, CTAS_PER_SM = 128, 128, 8, 2


@triton.constexpr_function
def _swizzle(contig):
    # CuTe Swizzle<B, 3, S> for a shared tile whose contiguous extent is `contig` BF16 elements: conflict-free
    # cp.async stores and ldmatrix reads.
    bits = contig.bit_length() - 4
    return tlx.swizzled_layout(min(3, bits), 3, max(3, bits))


@triton.jit
def _tile_coords(tile, num_pid_m, num_pid_n, GROUP_M: tl.constexpr):
    num_pid_in_group = GROUP_M * num_pid_n
    first_pid_m = (tile // num_pid_in_group) * GROUP_M
    group_size_m = tl.minimum(num_pid_m - first_pid_m, GROUP_M)
    return first_pid_m + (tile % group_size_m), (tile % num_pid_in_group) // group_size_m


@triton.jit
def _bases(tile, num_tiles, a_ptr, b_ptr, M, num_pid_m, num_pid_n, stride_am, BM: tl.constexpr, BN: tl.constexpr,
           GROUP_M: tl.constexpr):
    # Tiles past the end alias the last tile: their loads land in slots nothing reads.
    pid_m, pid_n = _tile_coords(tl.minimum(tile, num_tiles - 1), num_pid_m, num_pid_n, GROUP_M)
    m0 = tl.minimum(pid_m * BM, M - BM)
    return a_ptr + m0.to(tl.int64) * stride_am, b_ptr + pid_n * BN


@triton.jit
def _issue(a_base, b_base, kk, a_off, b_off, a_view, b_view, stride_bk, BK: tl.constexpr):
    tlx.async_load(a_base + kk * BK + a_off, a_view)
    tlx.async_load(b_base + (kk * BK) * stride_bk + b_off, b_view)
    tlx.async_load_commit_group()


@triton.jit
def _addmm_kernel(a_ptr, b_ptr, bias_ptr, c_ptr, ctr_ptr, M, N, stride_am, stride_bk, stride_cm, K: tl.constexpr,
                  BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, GROUP_M: tl.constexpr, NPROG):
    K_TILES: tl.constexpr = K // BK
    tl.static_assert(K_TILES >= 2)
    num_pid_m = tl.cdiv(M, BM)
    num_pid_n = tl.cdiv(N, BN)
    num_tiles = num_pid_m * num_pid_n

    dt: tl.constexpr = a_ptr.dtype.element_ty
    a_buf = tlx.local_alloc((BM, BK), dt, 2, layout=_swizzle(BK))
    b_buf = tlx.local_alloc((BK, BN), dt, 2, layout=_swizzle(BN))
    a_off = tl.arange(0, BM)[:, None] * stride_am + tl.arange(0, BK)[None, :]
    b_off = tl.arange(0, BK)[:, None] * stride_bk + tl.arange(0, BN)[None, :]

    cur = tl.program_id(0)
    a_cur, b_cur = _bases(cur, num_tiles, a_ptr, b_ptr, M, num_pid_m, num_pid_n, stride_am, BM, BN, GROUP_M)
    _issue(a_cur, b_cur, 0, a_off, b_off, tlx.local_view(a_buf, 0), tlx.local_view(b_buf, 0), stride_bk, BK)
    _issue(a_cur, b_cur, 1, a_off, b_off, tlx.local_view(a_buf, 1), tlx.local_view(b_buf, 1), stride_bk, BK)
    tlx.async_load_wait_group(1)
    g = 0
    while cur < num_tiles:
        # Tiles below NPROG are static (one per CTA); the counter hands out the rest in completion order.
        nxt = tl.atomic_add(ctr_ptr, 1, sem="relaxed") + NPROG
        a_nxt, b_nxt = _bases(nxt, num_tiles, a_ptr, b_ptr, M, num_pid_m, num_pid_n, stride_am, BM, BN, GROUP_M)
        pid_m, pid_n = _tile_coords(cur, num_pid_m, num_pid_n, GROUP_M)
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        av = tlx.local_view(a_buf, g % 2)
        bv = tlx.local_view(b_buf, g % 2)
        for kk in range(K_TILES):
            acc = tl.dot(tlx.local_load(av), tlx.local_load(bv), acc)
            # Refill the slot just read with k-step kk + 2, which belongs to the next tile for the last two.
            pk = kk + 2
            wrap = pk >= K_TILES
            pk = tl.where(wrap, pk - K_TILES, pk)
            _issue(tl.where(wrap, a_nxt, a_cur), tl.where(wrap, b_nxt, b_cur), pk, a_off, b_off,
                   tlx.local_view(a_buf, g % 2), tlx.local_view(b_buf, g % 2), stride_bk, BK)
            g += 1
            # k-step g is the older of the two groups in flight.
            tlx.async_load_wait_group(1)
            av = tlx.local_view(a_buf, g % 2)
            bv = tlx.local_view(b_buf, g % 2)
        m0 = tl.minimum(pid_m * BM, M - BM)
        offs_m = m0 + tl.arange(0, BM)
        offs_n = pid_n * BN + tl.arange(0, BN)
        acc = acc + tl.load(bias_ptr + offs_n)[None, :].to(tl.float32)
        # Rows below pid_m * BM belong to the previous row block (only the shifted last block has any).
        tl.store(c_ptr + offs_m.to(tl.int64)[:, None] * stride_cm + offs_n[None, :], acc.to(c_ptr.dtype.element_ty),
                 mask=offs_m[:, None] >= pid_m * BM)
        cur = nxt
        a_cur = a_nxt
        b_cur = b_nxt
    tlx.async_load_wait_group(0)


@functools.lru_cache(maxsize=None)
def _num_sms(device):
    return torch.cuda.get_device_properties(device).multi_processor_count


def block_k(K):
    """The k-step: 32 for K = 256 (8 k-steps measure faster than 4) and when 64 does not divide K, else 64."""
    return 32 if K == 256 or K % 64 else 64


def _check(bias, a, b, out):
    if not all(isinstance(t, torch.Tensor) for t in (bias, a, b)):
        raise InvalidInput("sm80 addmm expects tensor input, a and b")
    if a.ndim != 2 or b.ndim != 2 or bias.ndim != 1:
        raise InvalidInput(f"sm80 addmm expects a (M, K), b (K, N) and an (N,) input; got {tuple(a.shape)}, "
                           f"{tuple(b.shape)} and {tuple(bias.shape)}")
    M, K = a.shape
    N = b.shape[1]
    if b.shape[0] != K or bias.shape[0] != N:
        raise InvalidInput(f"sm80 addmm shape mismatch: a {tuple(a.shape)}, b {tuple(b.shape)}, input "
                           f"{tuple(bias.shape)}")
    if b.dtype != a.dtype or bias.dtype != a.dtype or b.device != a.device or bias.device != a.device:
        raise InvalidInput("sm80 addmm expects input, a and b with one dtype on one device")
    if a.dtype != torch.bfloat16:
        raise InvalidInput(f"sm80 addmm expects bfloat16, got {a.dtype}")
    if a.stride(1) != 1 or b.stride(1) != 1 or bias.stride(0) != 1:
        raise InvalidInput("sm80 addmm expects row-major a and b and a contiguous input")
    if M < BLOCK_M or N % BLOCK_N or K % 32 or K // block_k(K) < 2:
        raise InvalidInput(f"sm80 addmm needs M >= {BLOCK_M}, N a multiple of {BLOCK_N}, and K a multiple of 32 "
                           f"that splits into at least two k-steps; got M={M}, N={N}, K={K}")
    # The loop-invariant offsets are 32-bit.
    if BLOCK_M * a.stride(0) >= 2**31 or K * b.stride(0) >= 2**31:
        raise InvalidInput("sm80 addmm needs a row stride below 2**24 for a and K * row stride below 2**31 for b")
    if out is not None:
        if (not isinstance(out, torch.Tensor) or out.shape != (M, N) or out.dtype != a.dtype or out.device != a.device
                or out.stride(1) != 1):
            raise InvalidInput(f"sm80 addmm out must be a row-major {a.dtype} tensor of shape ({M}, {N}) on "
                               f"{a.device}")
        if any(torch._C._overlaps(out, t) for t in (bias, a, b)):
            raise InvalidInput("sm80 addmm out must not alias input, a or b")
    return M, N, K


def addmm(input, a, b, *, out=None, space="heuristic"):
    """Fused ``input + a @ b`` on Ampere: BF16, row-major ``a`` and ``b``, an ``(N,)`` bias, M >= 128, N a multiple
    of 128, and K a multiple of 32 that splits into at least two k-steps. Other inputs raise ``InvalidInput``.

    Forward only. Deterministic and batch invariant: each output tile is computed by one CTA over the same k-step
    order, whatever the tile schedule. The kernel has one measured configuration per K, so "heuristic" and "full"
    are the same space.
    """
    if space not in ("heuristic", "full"):
        raise InvalidInput(f"sm80 addmm does not provide space={space!r}; it offers 'heuristic' and 'full'")
    M, N, K = _check(input, a, b, out)
    c = out if out is not None else torch.empty((M, N), device=a.device, dtype=a.dtype)
    num_tiles = triton.cdiv(M, BLOCK_M) * (N // BLOCK_N)
    nprog = min(_num_sms(a.device) * CTAS_PER_SM, num_tiles)
    with torch.cuda.device(a.device):
        ctr = torch.zeros((1, ), device=a.device, dtype=torch.int32)
        _addmm_kernel[(nprog, )](a, b, input, c, ctr, M, N, a.stride(0), b.stride(0), c.stride(0), K=K, BM=BLOCK_M,
                                 BN=BLOCK_N, BK=block_k(K), GROUP_M=GROUP_M, NPROG=nprog, num_warps=4, num_stages=1)
    return c
