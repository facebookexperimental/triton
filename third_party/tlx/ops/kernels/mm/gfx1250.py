"""BF16 dense GEMM on gfx1250 using the persistent grouped TDM core.

A is canonical row-major [M, K], B canonical column-major [K, N], and
C canonical row-major [M, N]. K must be a positive multiple of 256;
M/N tails are supported. The two measured schedules use four waves,
two TDM stages, and no clustering. Pointer metadata is initialized on
the GPU so fresh outputs and updated operands work during graph replay.
Measured shapes use Stream-K to complete an underfilled work round, with
FP32 partials and a separate reduction kernel.
"""

import torch
import triton
import triton.language as tl

from ..._catalog import InvalidInput
from ..grouped_gemm.gfx1250 import grouped_gemm_tdm_list_kernel
from .gfx1250_streamk import launch_stream_k, stream_k_plan

_SMALL_TILE_SHAPES = frozenset({
    (512, 6144, 6144),
    (512, 6144, 18432),
    (512, 6144, 15360),
    (3600, 128, 6144),
})

# Repeatable Stream-K wins measured on the 256-WGP device.
_STREAM_K_SHAPES = frozenset({
    (4112, 55296, 6144),
    (4112, 6144, 24576),
    (3600, 6144, 6144),
    (3600, 6144, 18432),
    (512, 6144, 6144),
    (512, 6144, 18432),
    (512, 36864, 6144),
    (512, 6144, 15360),
    (3600, 128, 6144),
})


def _tail_reduces_rounds(m, n, block_m, processors):
    """A small remainder is eligible only if padding adds a persistent round.

    This is a geometry gate, not a performance guarantee on unmeasured shapes.
    Use the selected main tile, not the smaller tail tile, to count work.
    """
    if m <= block_m or not 0 < m % block_m <= 16:
        return False
    workers = min(256, processors)
    n_tiles = triton.cdiv(n, 256)
    padded_tiles = triton.cdiv(m, block_m) * n_tiles
    aligned_tiles = (m // block_m) * n_tiles
    return triton.cdiv(aligned_tiles, workers) < triton.cdiv(padded_tiles, workers)


@triton.jit
def _small_tail_kernel(A, B, C, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr, BLOCK_N: tl.constexpr,
                       BLOCK_K: tl.constexpr):
    """One 16-row output tile per program, with an unsplit FP32 K reduction.

    Regular loads let the compiler manage the operand pipeline. This tail has
    no cluster synchronization, manual async ring, or intermediate rounding.
    A/B/C already point at the tail and retain their canonical strides.
    """
    rows = tl.arange(0, 16)
    cols = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    ks = tl.arange(0, BLOCK_K)
    acc = tl.full((16, BLOCK_N), 0, tl.float32)
    for start in range(tl.cdiv(K, BLOCK_K)):
        offsets_k = start * BLOCK_K + ks
        a = tl.load(A + rows[:, None] * K + offsets_k[None, :], mask=(rows[:, None] < M) & (offsets_k[None, :] < K),
                    other=0)
        b = tl.load(B + offsets_k[:, None] + cols[None, :] * K, mask=(offsets_k[:, None] < K) & (cols[None, :] < N),
                    other=0)
        acc = tl.dot(a, b, acc)
    tl.store(C + rows[:, None] * N + cols[None, :], acc.to(tl.bfloat16), mask=(rows[:, None] < M) & (cols[None, :] < N))


@triton.jit
def _initialize_metadata(storage, a, b, c, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr):
    # Each table starts at a 16-byte-aligned offset in one 128-byte allocation.
    tl.store(storage, a.to(tl.int64))
    tl.store(storage + 2, b.to(tl.int64))
    tl.store(storage + 4, c.to(tl.int64))
    sizes = (storage + 8).to(tl.pointer_type(tl.int32))
    strides = (storage + 10).to(tl.pointer_type(tl.int32))
    tl.store(sizes, M)
    tl.store(sizes + 1, N)
    tl.store(sizes + 2, K)
    tl.store(strides, K)
    tl.store(strides + 1, K)
    tl.store(strides + 2, N)


def _mm(a, b, *, out=None, space="heuristic", invariance=None, b_static=False, split_tail=False, tail_block_n=128,
        tail_block_k=128, tail_num_stages=3, stream_k=False):
    """Run ``a @ b`` with the measured hybrid schedule; no input repacking.

    Only the heuristic space is supported. ``b_static`` is accepted without
    changing synchronization: all launches use the current stream.
    """
    if space != "heuristic":
        raise InvalidInput(f"gfx1250 mm does not provide space={space!r}")
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[0]:
        raise InvalidInput("gfx1250 mm requires compatible rank-2 operands")
    m, k = a.shape
    n = b.shape[1]
    if a.dtype != torch.bfloat16 or b.dtype != a.dtype:
        raise InvalidInput("gfx1250 mm requires BF16 operands")
    if a.device.type != "cuda" or a.device != b.device:
        raise InvalidInput("gfx1250 mm operands must share an AMD GPU")
    if min(m, n, k) <= 0 or k % 256:
        raise InvalidInput("gfx1250 mm requires positive M/N and K divisible by 256")
    if max(m, n, k) >= 1 << 31:
        raise InvalidInput("gfx1250 mm dimensions must fit in int32")
    if a.stride() != (k, 1) or b.stride() != (1, k):
        raise InvalidInput("gfx1250 mm requires canonical row-major A and column-major B")
    if any(t.data_ptr() % 16 for t in (a, b)):
        raise InvalidInput("gfx1250 mm operand base pointers must be 16-byte aligned")
    if out is not None:
        if (not isinstance(out, torch.Tensor) or out.shape != (m, n) or out.dtype != a.dtype or out.device != a.device
                or out.stride() != (n, 1) or out.data_ptr() % 16):
            raise InvalidInput("gfx1250 mm out must be an aligned canonical BF16 [M, N] tensor on the input GPU")
        if any(out.untyped_storage().data_ptr() == t.untyped_storage().data_ptr() for t in (a, b)):
            raise InvalidInput("gfx1250 mm out must not share storage with an input")

    block_m = 128 if (m, n, k) in _SMALL_TILE_SHAPES else 256
    processors = torch.cuda.get_device_properties(a.device).multi_processor_count
    if stream_k == "heuristic":
        stream_k = processors == 256 and (m, n, k) in _STREAM_K_SHAPES
    if split_tail == "round_reduction":
        split_tail = _tail_reduces_rounds(m, n, block_m, processors)
    tail_rows = m % block_m if split_tail and m > block_m and 0 < m % block_m <= 16 else 0
    main_rows = m - tail_rows
    tile_count = triton.cdiv(main_rows, block_m) * triton.cdiv(n, 256)
    workers = min(256, processors)
    full_tiles, stream_tiles, stream_workers = stream_k_plan(tile_count, k, workers) if stream_k else (tile_count, 0, 0)
    num_programs = min(workers, full_tiles)
    if tile_count + num_programs >= 1 << 31:
        raise InvalidInput("gfx1250 mm tile count plus program count must fit in int32")
    with torch.cuda.device(a.device):
        if out is None:
            out = torch.empty((m, n), device=a.device, dtype=a.dtype)
        if full_tiles:
            storage = torch.empty(16, device=a.device, dtype=torch.int64)
            ints = storage.view(torch.int32)
            _initialize_metadata[(1, )](storage, a, b, out, main_rows, n, k, num_warps=4)
            grouped_gemm_tdm_list_kernel[(num_programs, )](
                storage[:1], storage[2:3], storage[4:5], ints[16:19], ints[20:23],
                tl.constexpr(1) if block_m == 256 else 1, K=k, NUM_PROGRAMS=num_programs, BLOCK_M=block_m, BLOCK_N=256,
                BLOCK_K=128, GROUP_M=4, NUM_BUFFERS=2, L2_PREFETCH_DISTANCE=0,
                C_STAGING_MODE=0 if block_m == 256 else 1, CROSS_TILE_PREFETCH=True, XCD_REMAP_MODE=2, NUM_XCDS=8,
                XCD_CHUNK=2, CLUSTER_SIZE=1, CLUSTER_MULTICAST=False, ALLOW_MN_TAILS=bool(main_rows % block_m
                                                                                          or n % 256),
                TABLE_DTYPE=tl.bfloat16, TILE_LIMIT=full_tiles if stream_tiles else 0, num_warps=4, waves_per_eu=1,
                enable_wmma_queuing=block_m == 256, ctas_per_cga=(1, 1, 1))
        if stream_tiles:
            launch_stream_k(a, b, out, main_rows, n, k, block_m, full_tiles, stream_tiles, stream_workers)
        if tail_rows:
            _small_tail_kernel[(triton.cdiv(n, tail_block_n), )](a[main_rows:], b, out[main_rows:], tail_rows, n, k,
                                                                 BLOCK_N=tail_block_n, BLOCK_K=tail_block_k,
                                                                 num_warps=4, num_stages=tail_num_stages)
    return out


def mm(a, b, *, out=None, space="heuristic", invariance=None, b_static=False):
    """Run BF16 GEMM with measured Stream-K and small-row-tail selection."""
    return _mm(a, b, out=out, space=space, invariance=invariance, b_static=b_static, split_tail="round_reduction",
               stream_k="heuristic")
