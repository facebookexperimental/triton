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
import triton.language.extra.tlx as tlx

from ..._catalog import InvalidInput
from ..grouped_gemm.gfx1250 import (
    grouped_gemm_tdm_list_kernel,
    _grouped_tile_offsets,
    _remap_grouped_program_id,
    _tdm_accumulate_subtiles,
    _tdm_c_store_chunk,
    _tdm_issue_loads,
    _tdm_issue_loads_unpredicated,
    _tdm_load_subtile,
    _tdm_wait_and_finish_k_block,
)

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


# Stream-K partitions the incomplete work round into K256 units. Each worker
# writes at most two FP32 tile fragments; a separate kernel reduces them in
# worker order. The compute pipeline reuses the grouped TDM/WMMA helpers.
def stream_k_plan(tile_count, k, workers):
    """Return complete-round tiles, remaining tiles and Stream-K workers."""
    stream_tiles = tile_count % workers
    if stream_tiles == 0 or k < 512:
        return tile_count, 0, 0
    full_tiles = tile_count - stream_tiles
    stream_workers = min(workers, stream_tiles * (k // 256))
    return full_tiles, stream_tiles, stream_workers


@triton.jit
def _streamk_accumulate(a_desc, b_desc, a_buf, b_buf, k_panels, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    # K256 partitioning guarantees at least two K128 panels per fragment.
    for stage in tl.static_range(2):
        _tdm_issue_loads_unpredicated(a_desc, b_desc, a_buf, b_buf, stage, 0, 0, 128, 2)
    tlx.async_amd_descriptor_wait(1)
    acc = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
    a0, b0 = _tdm_load_subtile(a_buf, b_buf, 0, 0, 2, BLOCK_M, BLOCK_N, 32)
    for consumer in range(k_panels):
        producer = consumer + 2
        acc, a3, b3 = _tdm_accumulate_subtiles(acc, a0, b0, a_desc, b_desc, a_buf, b_buf, consumer, producer, 0, 128, 2,
                                               BLOCK_M, BLOCK_N, 32, True)
        _tdm_issue_loads(a_desc, b_desc, a_buf, b_buf, producer, 0, 0, producer < k_panels, 128, 2)
        acc, a0, b0 = _tdm_wait_and_finish_k_block(acc, a3, b3, a_buf, b_buf, consumer + 1, 2, BLOCK_M, BLOCK_N, 32,
                                                   True)
    # Complete the input ring before a following fragment reuses its storage.
    tlx.async_amd_descriptor_wait(0)
    return acc


@triton.jit
def _streamk_output_chunk(acc, part: tl.constexpr):
    if acc.shape[0] == 256:
        return _tdm_c_store_chunk(acc, part)
    else:
        tl.static_assert(acc.shape[0] == 128)
        width: tl.constexpr = acc.shape[1]
        lo, hi = tl.split(tl.reshape(acc, (2, 64, width)).permute(1, 2, 0))
        half = lo if part < 2 else hi
        first, second = tl.split(tl.reshape(half, (2, 32, width)).permute(1, 2, 0))
        return first if part % 2 == 0 else second


@triton.jit
def _streamk_partials(A, B, Partials, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr, FULL_TILES: tl.constexpr,
                      STREAM_TILES: tl.constexpr, NUM_WORKERS: tl.constexpr, BLOCK_M: tl.constexpr,
                      BLOCK_N: tl.constexpr = 256):
    K_UNITS: tl.constexpr = K // 256
    TOTAL_UNITS: tl.constexpr = STREAM_TILES * K_UNITS
    tl.static_assert(K % 256 == 0)
    tl.static_assert(STREAM_TILES <= NUM_WORKERS <= TOTAL_UNITS)
    worker = _remap_grouped_program_id(tl.program_id(0), NUM_WORKERS, 2, 8, 2)
    begin = (worker.to(tl.int64) * TOTAL_UNITS // NUM_WORKERS).to(tl.int32)
    end = ((worker.to(tl.int64) + 1) * TOTAL_UNITS // NUM_WORKERS).to(tl.int32)
    a_base = tl.make_tensor_descriptor(A, shape=[M, K], strides=[K, 1], block_shape=[BLOCK_M, 128])
    b_base = tl.make_tensor_descriptor(B, shape=[N, K], strides=[K, 1], block_shape=[BLOCK_N, 128])
    a_buf = tlx.local_alloc((BLOCK_M, 128), tl.bfloat16, 2)
    b_buf = tlx.local_alloc((BLOCK_N, 128), tl.bfloat16, 2)
    # The existing 32-row accumulator slice avoids a cross-wave conversion.
    # One FP32 slot fits alongside the input rings within the WGP LDS budget.
    c_buf = tlx.local_alloc((32, BLOCK_N), tl.float32, 1)
    c_base = tl.make_tensor_descriptor(Partials, shape=[NUM_WORKERS * 2 * BLOCK_M, BLOCK_N], strides=[BLOCK_N, 1],
                                       block_shape=[32, BLOCK_N])
    slot = 0
    while begin < end:
        tile = begin // K_UNITS
        fragment_end = tl.minimum(end, (tile + 1) * K_UNITS)
        off_m, off_n = _grouped_tile_offsets(FULL_TILES + tile, 0, tl.cdiv(M, BLOCK_M), tl.cdiv(N, BLOCK_N), 4, BLOCK_M,
                                             BLOCK_N)
        k_start = (begin % K_UNITS) * 256
        a_desc = tlx.update_tensor_descriptor(a_base, add_offsets=[off_m, k_start], clamp_bounds=True)
        b_desc = tlx.update_tensor_descriptor(b_base, add_offsets=[off_n, k_start], clamp_bounds=True)
        acc = _streamk_accumulate(a_desc, b_desc, a_buf, b_buf, (fragment_end - begin) * 2, BLOCK_M, BLOCK_N)
        tlx.amd_sched_barrier()
        for part in tl.static_range(BLOCK_M // 32):
            if part > 0:
                tlx.async_amd_descriptor_wait(0)
            chunk = _streamk_output_chunk(acc, part)
            c_desc = tlx.update_tensor_descriptor(c_base, add_offsets=[(worker * 2 + slot) * BLOCK_M + part * 32, 0])
            tlx.local_store(c_buf[0], chunk)
            tlx.async_amd_descriptor_store(c_desc, c_buf[0], [0, 0], clamp_bounds=False)
        begin = fragment_end
        slot += 1


@triton.jit
def _streamk_reduce(Partials, C, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr, FULL_TILES: tl.constexpr,
                    STREAM_TILES: tl.constexpr, NUM_WORKERS: tl.constexpr, BLOCK_M: tl.constexpr,
                    BLOCK_N: tl.constexpr = 256, BLOCK_ELEMENTS: tl.constexpr = 1024):
    tile = tl.program_id(0)
    elements = tl.program_id(1) * BLOCK_ELEMENTS + tl.arange(0, BLOCK_ELEMENTS)
    K_UNITS: tl.constexpr = K // 256
    TOTAL_UNITS: tl.constexpr = STREAM_TILES * K_UNITS
    tile_begin = tile.to(tl.int64) * K_UNITS
    # Invert floor(worker * TOTAL_UNITS / NUM_WORKERS). The half-open
    # interval endpoints ensure every read refers to a fragment that was written.
    first_worker = ((tile_begin + 1) * NUM_WORKERS - 1) // TOTAL_UNITS
    last_worker = ((tile_begin + K_UNITS) * NUM_WORKERS - 1) // TOTAL_UNITS
    values = tl.full((BLOCK_ELEMENTS, ), 0, tl.float32)
    for worker in range(first_worker, last_worker + 1):
        worker_begin = worker * TOTAL_UNITS // NUM_WORKERS
        slot = tl.where(worker_begin // K_UNITS == tile, 0, 1)
        offsets = (worker * 2 + slot) * (BLOCK_M * BLOCK_N) + elements
        values += tl.load(Partials + offsets)
    off_m, off_n = _grouped_tile_offsets(FULL_TILES + tile, 0, tl.cdiv(M, BLOCK_M), tl.cdiv(N, BLOCK_N), 4, BLOCK_M,
                                         BLOCK_N)
    rows = off_m + elements // BLOCK_N
    cols = off_n + elements % BLOCK_N
    tl.store(C + rows.to(tl.int64) * N + cols, values.to(tl.bfloat16), mask=(rows < M) & (cols < N))


def launch_stream_k(a, b, out, m, n, k, block_m, full_tiles, stream_tiles, workers):
    partials = torch.empty((workers, 2, block_m, 256), device=a.device, dtype=torch.float32)
    _streamk_partials[(workers, )](a, b, partials, m, n, k, full_tiles, stream_tiles, workers, block_m, num_warps=4,
                                   waves_per_eu=1, enable_wmma_queuing=block_m == 256)
    _streamk_reduce[(stream_tiles, triton.cdiv(block_m * 256, 1024))](partials, out, m, n, k, full_tiles, stream_tiles,
                                                                      workers, block_m, num_warps=4)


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
