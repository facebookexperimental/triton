"""Stream-K completion of an incomplete gfx1250 GEMM work round.

Each worker owns a contiguous interval of K256 units and at most two output
tile fragments. The existing TDM/WMMA helpers compute FP32 partials into
disjoint slots. A following kernel reduces each output tile in worker order.
"""

import torch
import triton
import triton.language as tl
import triton.language.extra.tlx as tlx

from ..grouped_gemm.gfx1250 import (
    _grouped_tile_offsets,
    _remap_grouped_program_id,
    _tdm_accumulate_subtiles,
    _tdm_c_store_chunk,
    _tdm_issue_loads,
    _tdm_issue_loads_unpredicated,
    _tdm_load_subtile,
    _tdm_wait_and_finish_k_block,
)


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
