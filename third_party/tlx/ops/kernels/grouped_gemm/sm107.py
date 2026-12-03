"""Rubin (sm107) grouped GEMM for ``tlx.ops.grouped_gemm``.

Copied from the Blackwell ``sm100.py`` for Rubin bring-up, with the operand
dtype taken from the inputs so BF16 is supported as well as FP16.

The public op supplies row-major A and column-major B tensors. B is described
through its zero-copy row-major transpose view and transposed back in shared
memory before MMA.
"""

import functools
import math
import os
from typing import Optional

import torch
import triton
import triton.language as tl
import triton.language.extra.tlx as tlx
from triton.language.extra.tlx.warp_spec import get_bufidx_phase
from triton.tools.tensor_descriptor import TensorDescriptor

_MAX_SMEM_BYTES = 232448
_SMEM_SAFETY_MARGIN_BYTES = 1024
_MAX_TMEM_BYTES = 256 * 1024


def _make_config(block_n, block_k, num_smem_buffers, epilogue_subtile, num_ctas, num_mma_groups=1, num_tmem_buffers=2,
                 a_evict="", b_evict="", n_first=False, num_c_stages=0, dynamic=False):
    return {
        # Each CTA computes NUM_MMA_GROUPS stacked 128-row sub-tiles that share one B tile.
        "BLOCK_SIZE_M": 128 * num_mma_groups,
        "BLOCK_SIZE_N": block_n,
        "BLOCK_SIZE_K": block_k,
        "NUM_SMEM_BUFFERS": num_smem_buffers,
        "NUM_TMEM_BUFFERS": num_tmem_buffers,
        "NUM_MMA_GROUPS": num_mma_groups,
        # TMA L2 eviction hints for the A (activation) and B (weight) loads.
        "A_EVICT": a_evict,
        "B_EVICT": b_evict,
        # Walk N tiles before M tiles within a group (2-CTA pairs stay on one N tile).
        "N_FIRST": n_first,
        # 0: synchronous per-subtile store. >0: that many SMEM staging buffers with
        # async TMA stores, releasing TMEM per subtile.
        "NUM_C_STAGES": num_c_stages,
        # Claim tiles from a global atomic counter instead of a static stride.
        "DYNAMIC": dynamic,
        "EPILOGUE_SUBTILE": epilogue_subtile,
        "NUM_CTAS": num_ctas,
        "num_warps": 4,
    }


# The original promotion config remains the fallback and benchmark baseline.
_CONFIG = _make_config(block_n=128, block_k=64, num_smem_buffers=2, epilogue_subtile=4, num_ctas=2)

# Named configs. ``grouped_gemm`` autotunes over ``_AUTOTUNE_CONFIGS`` (see
# ``_select_config``) and falls back to ``_pick_config`` when autotuning is off.
_CONFIGS = {
    "fallback":
    _CONFIG,
    "n128_1cta":
    _make_config(block_n=128, block_k=128, num_smem_buffers=3, epilogue_subtile=1, num_ctas=1),
    "n128_2cta":
    _make_config(block_n=128, block_k=128, num_smem_buffers=4, epilogue_subtile=1, num_ctas=2),
    "n256_1cta_3stage":
    _make_config(block_n=256, block_k=64, num_smem_buffers=3, epilogue_subtile=4, num_ctas=1),
    "n256_1cta_4stage":
    _make_config(block_n=256, block_k=64, num_smem_buffers=4, epilogue_subtile=4, num_ctas=1),
    "n256_2cta":
    _make_config(block_n=256, block_k=128, num_smem_buffers=3, epilogue_subtile=4, num_ctas=2),
    # A 2-CTA cluster of two 256x256 CTA tiles (two MMAs per CTA share each B
    # tile): the best config on Rubin once groups have more than 256 rows.
    "g2_n256_2cta":
    _make_config(block_n=256, block_k=64, num_smem_buffers=4, epilogue_subtile=4, num_ctas=2, num_mma_groups=2,
                 num_tmem_buffers=1),
}


def _cfg(block_n, block_k, stages, subtile, num_ctas, groups=1, tmem=2, a_evict="", b_evict="", n_first=False,
         c_stages=0, dynamic=False):
    return _make_config(block_n, block_k, stages, subtile, num_ctas, groups, tmem, a_evict, b_evict, n_first, c_stages,
                        dynamic)


# Every config that won at least one Avocado/Watermelon expert GEMM shape on
# Rubin (bf16, 16-256 experts, 128-2048 rows per expert).
_AUTOTUNE_CONFIGS = {
    # 1-CTA 128x256 tiles.
    "n256_1cta_4stage":
    _CONFIGS["n256_1cta_4stage"],
    "c1_bfirst":
    _cfg(256, 64, 4, 4, 1, b_evict="evict_first"),
    "c1_alast_bfirst":
    _cfg(256, 64, 4, 4, 1, a_evict="evict_last", b_evict="evict_first"),
    "c1_s3_alast_bfirst":
    _cfg(256, 64, 3, 4, 1, a_evict="evict_last", b_evict="evict_first"),
    "c1_e2_alast_bfirst":
    _cfg(256, 64, 4, 2, 1, a_evict="evict_last", b_evict="evict_first"),
    "c1_s4_c2_bfirst":
    _cfg(256, 64, 4, 4, 1, b_evict="evict_first", c_stages=2),
    # 1-CTA 256x256 tiles (two MMAs per CTA).
    "g21_s3":
    _cfg(256, 64, 3, 4, 1, groups=2, tmem=1),
    "g21_s3_c2":
    _cfg(256, 64, 3, 4, 1, groups=2, tmem=1, c_stages=2),
    "g21_s3_c2_nfirst":
    _cfg(256, 64, 3, 4, 1, groups=2, tmem=1, n_first=True, c_stages=2),
    "g21_s3_c2_alast_bfirst":
    _cfg(256, 64, 3, 4, 1, groups=2, tmem=1, a_evict="evict_last", b_evict="evict_first", c_stages=2),
    # 2-CTA 256x256 tiles and 2-CTA x 2-MMA 512x256 cluster tiles.
    "n2c_s4":
    _cfg(256, 64, 4, 4, 2),
    "g22":
    _CONFIGS["g2_n256_2cta"],
    "g22_nfirst":
    _cfg(256, 64, 4, 4, 2, groups=2, tmem=1, n_first=True),
    "g22_alast_bfirst":
    _cfg(256, 64, 4, 4, 2, groups=2, tmem=1, a_evict="evict_last", b_evict="evict_first"),
    "g22_c2":
    _cfg(256, 64, 4, 4, 2, groups=2, tmem=1, c_stages=2),
    "g22_c2_nfirst":
    _cfg(256, 64, 4, 4, 2, groups=2, tmem=1, n_first=True, c_stages=2),
    "g22_c2_alast_bfirst":
    _cfg(256, 64, 4, 4, 2, groups=2, tmem=1, a_evict="evict_last", b_evict="evict_first", c_stages=2),
    # Dynamic (atomic-counter) tile scheduling, 1-CTA only.
    "d_n256_1cta_4stage":
    _cfg(256, 64, 4, 4, 1, dynamic=True),
    "d_c1_bfirst":
    _cfg(256, 64, 4, 4, 1, b_evict="evict_first", dynamic=True),
    "d_c1_alast_bfirst":
    _cfg(256, 64, 4, 4, 1, a_evict="evict_last", b_evict="evict_first", dynamic=True),
    "d_c1_e2":
    _cfg(256, 64, 4, 2, 1, dynamic=True),
    "d_c1_s4_c2":
    _cfg(256, 64, 4, 4, 1, c_stages=2, dynamic=True),
    "d_g21_s3_c2":
    _cfg(256, 64, 3, 4, 1, groups=2, tmem=1, c_stages=2, dynamic=True),
}


def _estimate_smem_bytes(config):
    block_m = config["BLOCK_SIZE_M"]
    block_n = config["BLOCK_SIZE_N"]
    block_k = config["BLOCK_SIZE_K"]
    num_ctas = config["NUM_CTAS"]
    num_smem_buffers = config["NUM_SMEM_BUFFERS"]
    num_tmem_buffers = config["NUM_TMEM_BUFFERS"]
    epilogue_subtile = config["EPILOGUE_SUBTILE"]

    operand_bytes = num_smem_buffers * 2 * block_k * (block_m + block_n // num_ctas)
    # local_load lowers through a shared staging tile before the descriptor store.
    epilogue_bytes = 128 * (block_n // epilogue_subtile) * 2 * max(1, config["NUM_C_STAGES"])
    barrier_count = 2 * num_smem_buffers + 2 * num_tmem_buffers * config["NUM_MMA_GROUPS"]
    if num_ctas == 2:
        barrier_count += num_smem_buffers
    return operand_bytes + epilogue_bytes + barrier_count * 8


def _estimate_tmem_bytes(config):
    return (config["BLOCK_SIZE_M"] * config["BLOCK_SIZE_N"] * 4 * config["NUM_TMEM_BUFFERS"])


def _config_error(config, num_sms=None):
    block_m = config["BLOCK_SIZE_M"]
    block_n = config["BLOCK_SIZE_N"]
    block_k = config["BLOCK_SIZE_K"]
    num_ctas = config["NUM_CTAS"]
    epilogue_subtile = config["EPILOGUE_SUBTILE"]

    if block_m != 128 * config["NUM_MMA_GROUPS"] or config["NUM_MMA_GROUPS"] not in (1, 2):
        return "BLOCK_SIZE_M must be 128 * NUM_MMA_GROUPS with NUM_MMA_GROUPS in (1, 2)"
    if block_n not in (128, 256):
        return "BLOCK_SIZE_N must be 128 or 256"
    if block_k not in (64, 128):
        return "BLOCK_SIZE_K must be 64 or 128"
    if num_ctas not in (1, 2):
        return "NUM_CTAS must be 1 or 2"
    if num_sms is not None and num_sms < num_ctas:
        return f"needs at least {num_ctas} SMs"
    if block_n % num_ctas:
        return "BLOCK_SIZE_N must be divisible by NUM_CTAS"
    if epilogue_subtile not in (1, 2, 4) or block_n % epilogue_subtile:
        return "EPILOGUE_SUBTILE must divide BLOCK_SIZE_N"
    if config["NUM_SMEM_BUFFERS"] not in (2, 3, 4, 5, 6):
        return "NUM_SMEM_BUFFERS must be in [2, 6]"
    if config["NUM_TMEM_BUFFERS"] not in (1, 2):
        return "NUM_TMEM_BUFFERS must be 1 or 2"
    if config["num_warps"] != 4:
        return "num_warps must be 4"
    if _estimate_smem_bytes(config) + _SMEM_SAFETY_MARGIN_BYTES > _MAX_SMEM_BYTES:
        return "configuration exceeds the shared-memory budget"
    if _estimate_tmem_bytes(config) > _MAX_TMEM_BYTES:
        return "configuration exceeds the tensor-memory budget"
    return None


for _config_name, _candidate_config in {**_CONFIGS, **_AUTOTUNE_CONFIGS}.items():
    if error := _config_error(_candidate_config):
        raise RuntimeError(f"invalid sm107 grouped GEMM config {_config_name!r}: {error}")


def _cdiv(x, y):
    return (x + y - 1) // y


def _group_tile_stats(shapes, block_n, num_ctas, num_sms):
    real_tiles = 0
    scheduled_tiles = 0
    for m, n, _ in shapes:
        m_tiles = _cdiv(m, 128)
        n_tiles = _cdiv(n, block_n)
        real_tiles += m_tiles * n_tiles
        if num_ctas == 2:
            m_tiles = (m_tiles + 1) & ~1
        scheduled_tiles += m_tiles * n_tiles

    grid = num_sms - num_sms % num_ctas
    waves = _cdiv(scheduled_tiles, grid) if grid and scheduled_tiles else 0
    return {
        "real_tiles": real_tiles,
        "scheduled_tiles": scheduled_tiles,
        "virtual_tiles": scheduled_tiles - real_tiles,
        "grid": grid,
        "waves": waves,
    }


def _pick_config(shapes, num_sms):
    if not shapes:
        raise ValueError("grouped GEMM needs at least one shape")

    narrow_n = max(n for _, n, _ in shapes) <= 128
    block_n = 128 if narrow_n else 256
    paired = _group_tile_stats(shapes, block_n=block_n, num_ctas=2, num_sms=num_sms)
    excessive_pair_padding = paired["virtual_tiles"] * 20 >= paired["real_tiles"]

    if narrow_n:
        name = "n128_1cta" if num_sms < 2 or excessive_pair_padding else "n128_2cta"
        return _CONFIGS[name]

    # Measured on Rubin over Avocado/Watermelon expert GEMMs: groups of at most
    # 256 rows favor a 128x256 1-CTA tile; larger groups favor the 2-CTA x
    # 2-MMA (512x256 per cluster) tile, unless its 512-row tiles mostly pad.
    total_rows = sum(m for m, _, _ in shapes)
    padded_rows = sum(_cdiv(m, 512) * 512 for m, _, _ in shapes)
    if num_sms < 2 or total_rows <= 256 * len(shapes) or (padded_rows - total_rows) * 4 > total_rows:
        return _AUTOTUNE_CONFIGS["c1_s4_c2_bfirst"]
    return _AUTOTUNE_CONFIGS["g22_c2"]


def _alloc_tma_descriptor_buffer(size: int, _alignment: int, _stream: Optional[int]):
    device = torch.device("cuda", torch.cuda.current_device())
    return torch.empty(size, device=device, dtype=torch.int8)


@functools.lru_cache(maxsize=None)
def _get_num_sms(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


_NUM_TILE_BUFFERS = 3


@triton.jit
def _read_tile_idx(accum_cnt, NUM_BUFFERS: tl.constexpr, full_bars, tile_id_smem, NUM_CTAS: tl.constexpr, cta_rank):
    """Wait for the next claimed cluster tile and return this CTA's tile index."""
    buf, phase = get_bufidx_phase(accum_cnt, NUM_BUFFERS)
    tlx.barrier_wait(full_bars[buf], phase)
    if NUM_CTAS == 2:
        # Acquire the peer CTA's remote store.
        tlx.fence("gpu")
    cluster_tile = tl.sum(tl.reshape(tlx.local_load(tile_id_smem[buf]), (1, )))
    return cluster_tile * NUM_CTAS + cta_rank


@triton.jit
def _publish_tile_idx(accum_cnt, NUM_BUFFERS: tl.constexpr, full_bars, empty_bars, tile_id_smem, cluster_tile,
                      NUM_CTAS: tl.constexpr):
    """Write a claimed cluster tile into every CTA's ring (run by CTA 0's load task)."""
    buf, phase = get_bufidx_phase(accum_cnt, NUM_BUFFERS)
    if accum_cnt >= NUM_BUFFERS:
        tlx.barrier_wait(empty_bars[buf], phase ^ 1)
    value = tl.full((1, ), cluster_tile, tl.int32)
    tlx.local_store(tile_id_smem[buf], value)
    if NUM_CTAS == 2:
        tlx.remote_shmem_store(tile_id_smem[buf], value, 1)
        # mbarrier.arrive releases at CTA scope; order the remote store first.
        tlx.fence("gpu")
        tlx.barrier_arrive(full_bars[buf], 1, remote_cta_rank=1)
    tlx.barrier_arrive(full_bars[buf], 1)


@triton.jit
def _claim_cluster_tile(counter_ptr, LOCALITY: tl.constexpr, die0_tiles, total_tiles):
    """Claim the next cluster tile. With LOCALITY, a CTA first claims tiles of the groups whose
    operands live on its own locality domain: [0, die0_tiles) on domain 0, the rest on domain 1.
    Once those run out it claims the other domain's, so every tile is computed even if no CTA runs
    on one domain (few SMs, or a green context holding one domain's SMs)."""
    if LOCALITY:
        domain = tlx.locality_domain_id()
        first = tl.where(domain == 0, 0, die0_tiles)
        end = tl.where(domain == 0, die0_tiles, total_tiles)
        tile = first + tl.atomic_add(counter_ptr + domain, 1, sem="relaxed")
        if tile >= end:
            other_first = tl.where(domain == 0, die0_tiles, 0)
            other_end = tl.where(domain == 0, total_tiles, die0_tiles)
            tile = other_first + tl.atomic_add(counter_ptr + 1 - domain, 1, sem="relaxed")
            # A claim past both ranges ends every task's loop.
            tile = tl.where(tile < other_end, tile, total_tiles)
        return tile
    else:
        return tl.atomic_add(counter_ptr, 1, sem="relaxed")


@triton.jit
def _static_locality_slot(counter_ptr, die0_tiles, total_tiles, clusters_per_die):
    """Return (first tile, end tile, slot) of this cluster under static locality scheduling.

    A cluster takes the next slot on its domain from a per-domain counter (one atomic per
    cluster) and then walks tiles first + slot, first + slot + clusters_per_die, ... The grid
    has exactly 2 * clusters_per_die clusters, so if domain d gets e clusters too many, the other
    domain gets e too few: the one with slot clusters_per_die + k takes the other domain's slot
    clusters_per_die - 1 - k, which no cluster there can hold. Every slot is covered for any
    placement; only the moved clusters lose locality.
    """
    domain = tlx.locality_domain_id()
    slot = tl.atomic_add(counter_ptr + 2 + domain, 1, sem="relaxed")
    moved = slot >= clusters_per_die
    domain = tl.where(moved, 1 - domain, domain)
    slot = tl.where(moved, 2 * clusters_per_die - 1 - slot, slot)
    first = tl.where(domain == 0, 0, die0_tiles)
    end = tl.where(domain == 0, die0_tiles, total_tiles)
    return first, end, slot


@triton.jit
def _group_walk_start(tile_idx, NUM_CTAS: tl.constexpr, LOCALITY: tl.constexpr, die0_tiles, die0_groups, die0_rows,
                      group_size):
    """Return (first group, end group, tiles before the first group, rows before the first group).
    With locality the tasks walk only the groups of the tile's domain, and walk again from the other
    domain's first group when a tile of that domain arrives."""
    if LOCALITY:
        on_die1 = tile_idx // NUM_CTAS >= die0_tiles
        g_start = tl.where(on_die1, die0_groups, 0)
        g_end = tl.where(on_die1, group_size, die0_groups)
        tiles_before = tl.where(on_die1, die0_tiles * NUM_CTAS, 0)
        rows_before = tl.where(on_die1, die0_rows, 0)
    else:
        g_start = 0
        g_end = group_size
        tiles_before = 0
        rows_before = 0
    return g_start, g_end, tiles_before, rows_before


@triton.jit
def _next_tile(tile_idx, NUM_SM: tl.constexpr, NUM_CTAS: tl.constexpr, RING_FREE_LOCALITY: tl.constexpr, loc_end,
               clusters_per_die, total_tiles):
    """Advance a static schedule. Ring-free locality strides through the cluster's domain and
    returns a tile past every group once the domain's range is done."""
    if RING_FREE_LOCALITY:
        nxt = tile_idx + clusters_per_die * NUM_CTAS
        nxt = tl.where(nxt // NUM_CTAS < loc_end, nxt, total_tiles * NUM_CTAS)
    else:
        nxt = tile_idx + NUM_SM
    return nxt


@triton.jit
def _static_locality_tile(k, first, end, slot, clusters_per_die, total_tiles):
    tile = first + slot + k * clusters_per_die
    return tl.where(tile < end, tile, total_tiles)


@triton.jit
def grouped_gemm_kernel(
    group_a_ptrs,
    group_b_ptrs,
    group_c_ptrs,
    group_gemm_sizes,
    group_lds,
    group_size,
    counter_ptr,
    a_full_desc,
    b_full_desc,
    c_full_desc,
    die0_tiles,
    total_tiles,
    clusters_per_die,
    die0_groups,
    die0_rows,
    NUM_SM: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    NUM_SMEM_BUFFERS: tl.constexpr,
    NUM_TMEM_BUFFERS: tl.constexpr,
    NUM_MMA_GROUPS: tl.constexpr,
    EPILOGUE_SUBTILE: tl.constexpr,
    NUM_CTAS: tl.constexpr,
    DTYPE: tl.constexpr,
    A_EVICT: tl.constexpr,
    B_EVICT: tl.constexpr,
    N_FIRST: tl.constexpr,
    NUM_C_STAGES: tl.constexpr,
    DYNAMIC: tl.constexpr,
    NUM_TILE_BUFFERS: tl.constexpr,
    FUSED: tl.constexpr,
    LOCALITY: tl.constexpr,
    STATIC_LOCALITY: tl.constexpr,
):
    dtype = DTYPE
    # Each CTA tile stacks NUM_MMA_GROUPS sub-tiles of BLOCK_M_SPLIT rows that
    # reuse one B tile; each sub-tile has its own TMEM accumulator and barriers.
    BLOCK_M_SPLIT: tl.constexpr = BLOCK_SIZE_M // NUM_MMA_GROUPS

    if NUM_CTAS == 2:
        cluster_cta_rank = tlx.cluster_cta_rank()
        pred_cta0 = cluster_cta_rank == 0
        cta_bars = tlx.alloc_barriers(num_barriers=NUM_SMEM_BUFFERS, arrive_count=2)
    else:
        cluster_cta_rank = 0

    buffers_a = tlx.local_alloc((BLOCK_M_SPLIT, BLOCK_SIZE_K), dtype, NUM_SMEM_BUFFERS * NUM_MMA_GROUPS)
    # The public B is column-major [K, N]. Load its row-major [N, K]
    # transpose view and recover [K, N] with local_trans before MMA.
    buffers_b = tlx.local_alloc((BLOCK_SIZE_N // NUM_CTAS, BLOCK_SIZE_K), dtype, NUM_SMEM_BUFFERS)
    tmem_buffers = tlx.local_alloc(
        (BLOCK_M_SPLIT, BLOCK_SIZE_N),
        tl.float32,
        NUM_TMEM_BUFFERS * NUM_MMA_GROUPS,
        tlx.storage_kind.tmem,
    )

    smem_empty_bars = tlx.alloc_barriers(num_barriers=NUM_SMEM_BUFFERS, arrive_count=1)
    smem_full_bars = tlx.alloc_barriers(num_barriers=NUM_SMEM_BUFFERS, arrive_count=1)
    tmem_full_bars = tlx.alloc_barriers(num_barriers=NUM_TMEM_BUFFERS * NUM_MMA_GROUPS, arrive_count=1)
    # The leader CTA's 2-CTA MMA writes both CTAs' accumulators, so each CTA's
    # epilogue releases on the leader's barrier.
    # The async epilogue releases each subtile separately.
    TMEM_RELEASES: tl.constexpr = EPILOGUE_SUBTILE if NUM_C_STAGES > 0 else 1
    tmem_empty_bars = tlx.alloc_barriers(num_barriers=NUM_TMEM_BUFFERS * NUM_MMA_GROUPS,
                                         arrive_count=NUM_CTAS * TMEM_RELEASES)
    if NUM_C_STAGES > 0:
        c_smem_buffers = tlx.local_alloc((BLOCK_M_SPLIT, BLOCK_SIZE_N // EPILOGUE_SUBTILE), dtype, NUM_C_STAGES)

    # Ring-free static locality: the claiming CTA takes the cluster's slot and publishes only its
    # first tile through the tile ring; every task then strides through the domain on its own.
    RING_FREE_LOCALITY: tl.constexpr = STATIC_LOCALITY and not DYNAMIC

    if DYNAMIC or RING_FREE_LOCALITY:
        # CTA 0's load task claims cluster tiles from a global counter, one tile
        # ahead, and publishes them to every task of every CTA in the cluster
        # through this ring. All epilogues release a slot on CTA 0's barrier.
        tile_id_smem = tlx.local_alloc((1, ), tl.int32, NUM_TILE_BUFFERS)
        tile_full_bars = tlx.alloc_barriers(num_barriers=NUM_TILE_BUFFERS, arrive_count=1)
        tile_empty_bars = tlx.alloc_barriers(num_barriers=NUM_TILE_BUFFERS, arrive_count=NUM_CTAS)

    with tlx.async_tasks():
        with tlx.async_task("default"):
            accum_cnt_tile = 0
            if DYNAMIC or RING_FREE_LOCALITY:
                tile_idx = _read_tile_idx(accum_cnt_tile, NUM_TILE_BUFFERS, tile_full_bars, tile_id_smem, NUM_CTAS,
                                          cluster_cta_rank)
            else:
                tile_idx = tl.program_id(0)
            # Ring-free locality: the end of the domain this cluster strides through.
            stride_end = tl.where(tile_idx // NUM_CTAS < die0_tiles, die0_tiles, total_tiles)
            accum_cnt_tmem = 0
            c_store_cnt = 0
            walking = tile_idx >= 0
            while walking:
                g_start, g_end, last_problem_end, row_base = _group_walk_start(tile_idx, NUM_CTAS, LOCALITY, die0_tiles,
                                                                               die0_groups, die0_rows, group_size)
                for g in range(g_start, g_end):
                    gm = tl.load(group_gemm_sizes + g * 3)
                    gn = tl.load(group_gemm_sizes + g * 3 + 1)
                    num_m_tiles = tl.cdiv(gm, BLOCK_SIZE_M)
                    if NUM_CTAS == 2:
                        num_m_tiles = (num_m_tiles + 1) & ~1
                    num_n_tiles = tl.cdiv(gn, BLOCK_SIZE_N)
                    num_tiles = num_m_tiles * num_n_tiles

                    if tile_idx >= last_problem_end and tile_idx < last_problem_end + num_tiles:
                        if FUSED:
                            # One host descriptor over all groups' rows.
                            c_desc = c_full_desc
                            c_row_base = row_base
                        else:
                            if NUM_C_STAGES > 0:
                                # In-flight stores still read the previous group's descriptor.
                                tlx.async_descriptor_store_wait(0)
                            ldc = tl.load(group_lds + g * 3 + 2)
                            c_ptr = tl.load(group_c_ptrs + g).to(tl.pointer_type(dtype))
                            c_desc = tl.make_tensor_descriptor(
                                c_ptr,
                                shape=[gm, gn],
                                strides=[ldc, 1],
                                block_shape=[BLOCK_M_SPLIT, BLOCK_SIZE_N // EPILOGUE_SUBTILE],
                            )
                            c_row_base = 0

                        while tile_idx >= last_problem_end and tile_idx < last_problem_end + num_tiles:
                            tile_idx_in_gemm = tile_idx - last_problem_end
                            if N_FIRST:
                                pair_idx = tile_idx_in_gemm // NUM_CTAS
                                tile_n_idx = pair_idx % num_n_tiles
                                tile_m_idx = (pair_idx // num_n_tiles) * NUM_CTAS + tile_idx_in_gemm % NUM_CTAS
                            else:
                                tile_m_idx = tile_idx_in_gemm % num_m_tiles
                                tile_n_idx = tile_idx_in_gemm // num_m_tiles

                            tmem_buf, tmem_phase = get_bufidx_phase(accum_cnt_tmem, NUM_TMEM_BUFFERS)
                            offs_cn = tile_n_idx * BLOCK_SIZE_N
                            slice_size: tl.constexpr = BLOCK_SIZE_N // EPILOGUE_SUBTILE
                            for group_id in tl.static_range(NUM_MMA_GROUPS):
                                acc_buf = group_id * NUM_TMEM_BUFFERS + tmem_buf
                                tlx.barrier_wait(tmem_full_bars[acc_buf], tmem_phase)
                                local_m = tile_m_idx * BLOCK_SIZE_M + group_id * BLOCK_M_SPLIT
                                offs_cm = c_row_base + local_m
                                # Group rows are 128-aligned in the fused layout, so a sub-tile is
                                # either inside the group or wholly past it (the next group's rows).
                                if FUSED:
                                    store_rows = local_m < gm
                                else:
                                    store_rows = True
                                for slice_id in tl.static_range(EPILOGUE_SUBTILE):
                                    acc_slice = tlx.local_slice(
                                        tmem_buffers[acc_buf],
                                        [0, slice_id * slice_size],
                                        [BLOCK_M_SPLIT, slice_size],
                                    )
                                    if NUM_C_STAGES > 0:
                                        result = tlx.local_load(acc_slice)
                                        if NUM_CTAS == 2:
                                            tlx.barrier_arrive(tmem_empty_bars[acc_buf], 1, remote_cta_rank=0)
                                        else:
                                            tlx.barrier_arrive(tmem_empty_bars[acc_buf], 1)
                                        if store_rows:
                                            c_smem = c_smem_buffers[c_store_cnt % NUM_C_STAGES]
                                            tlx.async_descriptor_store_wait(NUM_C_STAGES - 1)
                                            tlx.local_store(c_smem, result.to(dtype))
                                            tlx.async_descriptor_store(c_desc, c_smem,
                                                                       [offs_cm, offs_cn + slice_id * slice_size])
                                            c_store_cnt += 1
                                    else:
                                        result = tlx.local_load(acc_slice).to(dtype)
                                        if store_rows:
                                            c_desc.store([offs_cm, offs_cn + slice_id * slice_size], result)
                                if NUM_C_STAGES == 0:
                                    # Free this sub-tile's accumulator so the next tile's MMAs
                                    # can start while later sub-tiles drain.
                                    if NUM_CTAS == 2:
                                        tlx.barrier_arrive(tmem_empty_bars[acc_buf], 1, remote_cta_rank=0)
                                    else:
                                        tlx.barrier_arrive(tmem_empty_bars[acc_buf], 1)

                            accum_cnt_tmem += 1
                            if DYNAMIC:
                                tile_buf, _ = get_bufidx_phase(accum_cnt_tile, NUM_TILE_BUFFERS)
                                if NUM_CTAS == 2:
                                    tlx.barrier_arrive(tile_empty_bars[tile_buf], 1, remote_cta_rank=0)
                                else:
                                    tlx.barrier_arrive(tile_empty_bars[tile_buf], 1)
                                accum_cnt_tile += 1
                                tile_idx = _read_tile_idx(accum_cnt_tile, NUM_TILE_BUFFERS, tile_full_bars,
                                                          tile_id_smem, NUM_CTAS, cluster_cta_rank)
                            else:
                                tile_idx = _next_tile(tile_idx, NUM_SM, NUM_CTAS, RING_FREE_LOCALITY, stride_end,
                                                      clusters_per_die, total_tiles)

                    last_problem_end += num_tiles
                    row_base += gm
                # A locality CTA that ran out of its own domain's tiles continues with the other domain's.
                if LOCALITY:
                    walking = tile_idx // NUM_CTAS < total_tiles
                else:
                    walking = tile_idx < 0
            if NUM_C_STAGES > 0:
                tlx.async_descriptor_store_wait(0)

        with tlx.async_task(num_warps=1, num_regs=48):
            accum_cnt_tile = 0
            if DYNAMIC or RING_FREE_LOCALITY:
                tile_idx = _read_tile_idx(accum_cnt_tile, NUM_TILE_BUFFERS, tile_full_bars, tile_id_smem, NUM_CTAS,
                                          cluster_cta_rank)
            else:
                tile_idx = tl.program_id(0)
            # Ring-free locality: the end of the domain this cluster strides through.
            stride_end = tl.where(tile_idx // NUM_CTAS < die0_tiles, die0_tiles, total_tiles)
            accum_cnt_smem = 0
            accum_cnt_tmem = 0
            walking = tile_idx >= 0
            while walking:
                g_start, g_end, last_problem_end, _ = _group_walk_start(tile_idx, NUM_CTAS, LOCALITY, die0_tiles,
                                                                        die0_groups, die0_rows, group_size)
                for g in range(g_start, g_end):
                    gm = tl.load(group_gemm_sizes + g * 3)
                    gn = tl.load(group_gemm_sizes + g * 3 + 1)
                    gk = tl.load(group_gemm_sizes + g * 3 + 2)
                    num_m_tiles = tl.cdiv(gm, BLOCK_SIZE_M)
                    if NUM_CTAS == 2:
                        num_m_tiles = (num_m_tiles + 1) & ~1
                    num_n_tiles = tl.cdiv(gn, BLOCK_SIZE_N)
                    num_tiles = num_m_tiles * num_n_tiles

                    if tile_idx >= last_problem_end and tile_idx < last_problem_end + num_tiles:
                        while tile_idx >= last_problem_end and tile_idx < last_problem_end + num_tiles:
                            tmem_buf, tmem_phase = get_bufidx_phase(accum_cnt_tmem, NUM_TMEM_BUFFERS)

                            for kk in range(0, tl.cdiv(gk, BLOCK_SIZE_K)):
                                smem_buf, smem_phase = get_bufidx_phase(accum_cnt_smem, NUM_SMEM_BUFFERS)
                                tlx.barrier_wait(smem_full_bars[smem_buf], smem_phase)
                                if NUM_CTAS == 2:
                                    tlx.barrier_arrive(cta_bars[smem_buf], 1, remote_cta_rank=0)
                                    tlx.barrier_wait(cta_bars[smem_buf], phase=smem_phase, pred=pred_cta0)

                                for group_id in tl.static_range(NUM_MMA_GROUPS):
                                    acc_buf = group_id * NUM_TMEM_BUFFERS + tmem_buf
                                    if kk == 0:
                                        if NUM_CTAS == 2:
                                            tlx.barrier_wait(tmem_empty_bars[acc_buf], tmem_phase ^ 1, pred=pred_cta0)
                                        else:
                                            tlx.barrier_wait(tmem_empty_bars[acc_buf], tmem_phase ^ 1)
                                    if group_id == NUM_MMA_GROUPS - 1:
                                        # tcgen05.commit covers every earlier MMA of this
                                        # thread, so the last group releases the stage.
                                        tlx.async_dot(
                                            buffers_a[group_id * NUM_SMEM_BUFFERS + smem_buf],
                                            tlx.local_trans(buffers_b[smem_buf]),
                                            tmem_buffers[acc_buf],
                                            use_acc=kk > 0,
                                            mBarriers=[smem_empty_bars[smem_buf]],
                                            two_ctas=NUM_CTAS == 2,
                                            out_dtype=tl.float32,
                                        )
                                    else:
                                        tlx.async_dot(
                                            buffers_a[group_id * NUM_SMEM_BUFFERS + smem_buf],
                                            tlx.local_trans(buffers_b[smem_buf]),
                                            tmem_buffers[acc_buf],
                                            use_acc=kk > 0,
                                            two_ctas=NUM_CTAS == 2,
                                            force_async=True,
                                            out_dtype=tl.float32,
                                        )
                                accum_cnt_smem += 1

                            for group_id in tl.static_range(NUM_MMA_GROUPS):
                                tlx.tcgen05_commit(
                                    tmem_full_bars[group_id * NUM_TMEM_BUFFERS + tmem_buf],
                                    two_ctas=NUM_CTAS == 2,
                                )
                            accum_cnt_tmem += 1
                            if DYNAMIC:
                                accum_cnt_tile += 1
                                tile_idx = _read_tile_idx(accum_cnt_tile, NUM_TILE_BUFFERS, tile_full_bars,
                                                          tile_id_smem, NUM_CTAS, cluster_cta_rank)
                            else:
                                tile_idx = _next_tile(tile_idx, NUM_SM, NUM_CTAS, RING_FREE_LOCALITY, stride_end,
                                                      clusters_per_die, total_tiles)

                    last_problem_end += num_tiles
                # A locality CTA that ran out of its own domain's tiles continues with the other domain's.
                if LOCALITY:
                    walking = tile_idx // NUM_CTAS < total_tiles
                else:
                    walking = tile_idx < 0

        with tlx.async_task(num_warps=1, num_regs=48):
            accum_cnt_tile = 0
            accum_cnt_pub = 1
            is_claimer = cluster_cta_rank == 0
            if DYNAMIC:
                loc_first = 0
                loc_end = 0
                loc_slot = 0
                if is_claimer:
                    if STATIC_LOCALITY:
                        # Only the claiming CTA takes a slot, once per cluster.
                        loc_first, loc_end, loc_slot = _static_locality_slot(counter_ptr, die0_tiles, total_tiles,
                                                                             clusters_per_die)
                        first_tile = _static_locality_tile(0, loc_first, loc_end, loc_slot, clusters_per_die,
                                                           total_tiles)
                    else:
                        first_tile = _claim_cluster_tile(counter_ptr, LOCALITY, die0_tiles, total_tiles)
                    _publish_tile_idx(0, NUM_TILE_BUFFERS, tile_full_bars, tile_empty_bars, tile_id_smem, first_tile,
                                      NUM_CTAS)
                tile_idx = _read_tile_idx(accum_cnt_tile, NUM_TILE_BUFFERS, tile_full_bars, tile_id_smem, NUM_CTAS,
                                          cluster_cta_rank)
            elif RING_FREE_LOCALITY:
                if is_claimer:
                    loc_first, loc_end_c, loc_slot = _static_locality_slot(counter_ptr, die0_tiles, total_tiles,
                                                                           clusters_per_die)
                    _publish_tile_idx(
                        0, NUM_TILE_BUFFERS, tile_full_bars, tile_empty_bars, tile_id_smem,
                        _static_locality_tile(0, loc_first, loc_end_c, loc_slot, clusters_per_die, total_tiles),
                        NUM_CTAS)
                tile_idx = _read_tile_idx(accum_cnt_tile, NUM_TILE_BUFFERS, tile_full_bars, tile_id_smem, NUM_CTAS,
                                          cluster_cta_rank)
            else:
                tile_idx = tl.program_id(0)
            # Ring-free locality: the end of the domain this cluster strides through.
            stride_end = tl.where(tile_idx // NUM_CTAS < die0_tiles, die0_tiles, total_tiles)
            accum_cnt = 0
            accum_cnt_outer = 0
            if not FUSED:
                desc_a_ptrs = tlx.allocate_tensor_descriptor(num=NUM_SMEM_BUFFERS + 1)
                desc_b_ptrs = tlx.allocate_tensor_descriptor(num=NUM_SMEM_BUFFERS + 1)

            walking = tile_idx >= 0
            while walking:
                g_start, g_end, last_problem_end, row_base = _group_walk_start(tile_idx, NUM_CTAS, LOCALITY, die0_tiles,
                                                                               die0_groups, die0_rows, group_size)
                for g in range(g_start, g_end):
                    gm = tl.load(group_gemm_sizes + g * 3)
                    gn = tl.load(group_gemm_sizes + g * 3 + 1)
                    gk = tl.load(group_gemm_sizes + g * 3 + 2)
                    num_m_tiles = tl.cdiv(gm, BLOCK_SIZE_M)
                    if NUM_CTAS == 2:
                        num_m_tiles = (num_m_tiles + 1) & ~1
                    num_n_tiles = tl.cdiv(gn, BLOCK_SIZE_N)
                    num_k_tiles = tl.cdiv(gk, BLOCK_SIZE_K)
                    num_tiles = num_m_tiles * num_n_tiles

                    if tile_idx >= last_problem_end and tile_idx < last_problem_end + num_tiles:
                        if FUSED:
                            # Host descriptors span all groups: A is [sum(M), K], B is [G * N, K].
                            a_row_base = row_base
                            b_row_base = g * gn
                        else:
                            lda = tl.load(group_lds + g * 3)
                            ldb = tl.load(group_lds + g * 3 + 1)
                            a_ptr = tl.load(group_a_ptrs + g).to(tl.pointer_type(dtype))
                            b_ptr = tl.load(group_b_ptrs + g).to(tl.pointer_type(dtype))
                            desc_buf, _ = get_bufidx_phase(accum_cnt_outer, NUM_SMEM_BUFFERS + 1)

                            tlx.make_tensor_descriptor(
                                desc_ptr=desc_a_ptrs[desc_buf],
                                base=a_ptr,
                                shape=[gm, gk],
                                strides=[lda, 1],
                                block_shape=[BLOCK_M_SPLIT, BLOCK_SIZE_K],
                            )
                            tlx.make_tensor_descriptor(
                                desc_ptr=desc_b_ptrs[desc_buf],
                                base=b_ptr,
                                shape=[gn, gk],
                                strides=[ldb, 1],
                                block_shape=[BLOCK_SIZE_N // NUM_CTAS, BLOCK_SIZE_K],
                            )
                            a_row_base = 0
                            b_row_base = 0

                        while tile_idx >= last_problem_end and tile_idx < last_problem_end + num_tiles:
                            if DYNAMIC:
                                # Claim the next tile now so the atomic overlaps this tile's loads. The
                                # claim past the last tile ends every task's loop.
                                if is_claimer:
                                    if STATIC_LOCALITY:
                                        next_tile = _static_locality_tile(accum_cnt_pub, loc_first, loc_end, loc_slot,
                                                                          clusters_per_die, total_tiles)
                                    else:
                                        next_tile = _claim_cluster_tile(counter_ptr, LOCALITY, die0_tiles, total_tiles)
                                    _publish_tile_idx(accum_cnt_pub, NUM_TILE_BUFFERS, tile_full_bars, tile_empty_bars,
                                                      tile_id_smem, next_tile, NUM_CTAS)
                                accum_cnt_pub += 1
                            tile_idx_in_gemm = tile_idx - last_problem_end
                            if N_FIRST:
                                pair_idx = tile_idx_in_gemm // NUM_CTAS
                                tile_n_idx = pair_idx % num_n_tiles
                                tile_m_idx = (pair_idx // num_n_tiles) * NUM_CTAS + tile_idx_in_gemm % NUM_CTAS
                            else:
                                tile_m_idx = tile_idx_in_gemm % num_m_tiles
                                tile_n_idx = tile_idx_in_gemm // num_m_tiles

                            if FUSED:
                                a_desc = a_full_desc
                                b_desc = b_full_desc
                            else:
                                a_desc = tlx.reinterpret_tensor_descriptor(
                                    desc_ptr=desc_a_ptrs[desc_buf],
                                    block_shape=[BLOCK_M_SPLIT, BLOCK_SIZE_K],
                                    dtype=dtype,
                                )
                                b_desc = tlx.reinterpret_tensor_descriptor(
                                    desc_ptr=desc_b_ptrs[desc_buf],
                                    block_shape=[BLOCK_SIZE_N // NUM_CTAS, BLOCK_SIZE_K],
                                    dtype=dtype,
                                )

                            offs_am = a_row_base + tile_m_idx * BLOCK_SIZE_M
                            offs_bn = b_row_base + tile_n_idx * BLOCK_SIZE_N
                            if NUM_CTAS == 2:
                                offs_bn += cluster_cta_rank * (BLOCK_SIZE_N // 2)

                            for kk in range(0, num_k_tiles):
                                buf, phase = get_bufidx_phase(accum_cnt, NUM_SMEM_BUFFERS)
                                tlx.barrier_wait(smem_empty_bars[buf], phase ^ 1)
                                tlx.barrier_expect_bytes(
                                    smem_full_bars[buf],
                                    tlx.size_of(dtype) * (BLOCK_SIZE_M + BLOCK_SIZE_N // NUM_CTAS) * BLOCK_SIZE_K,
                                )
                                for group_id in tl.static_range(NUM_MMA_GROUPS):
                                    tlx.async_descriptor_load(
                                        a_desc,
                                        buffers_a[group_id * NUM_SMEM_BUFFERS + buf],
                                        [offs_am + group_id * BLOCK_M_SPLIT, kk * BLOCK_SIZE_K],
                                        smem_full_bars[buf],
                                        eviction_policy=A_EVICT,
                                    )
                                tlx.async_descriptor_load(
                                    b_desc,
                                    buffers_b[buf],
                                    [offs_bn, kk * BLOCK_SIZE_K],
                                    smem_full_bars[buf],
                                    eviction_policy=B_EVICT,
                                )
                                accum_cnt += 1

                            if DYNAMIC:
                                accum_cnt_tile += 1
                                tile_idx = _read_tile_idx(accum_cnt_tile, NUM_TILE_BUFFERS, tile_full_bars,
                                                          tile_id_smem, NUM_CTAS, cluster_cta_rank)
                            else:
                                tile_idx = _next_tile(tile_idx, NUM_SM, NUM_CTAS, RING_FREE_LOCALITY, stride_end,
                                                      clusters_per_die, total_tiles)

                        accum_cnt_outer += 1
                    last_problem_end += num_tiles
                    row_base += gm
                # A locality CTA that ran out of its own domain's tiles continues with the other domain's.
                if LOCALITY:
                    walking = tile_idx // NUM_CTAS < total_tiles
                else:
                    walking = tile_idx < 0


def _fused_layout(group_a, group_b):
    """Return (A [sum(M), K], B [G * N, K]) views when every group can share one
    descriptor per operand, else None.

    Requires equal N and K, A groups that are consecutive row slices of one
    buffer, B groups that are the [K, N] transposed views of one contiguous
    [G, N, K] weight, and 128-row-aligned groups (so an epilogue sub-tile never
    straddles two groups).
    """
    a0, b0 = group_a[0], group_b[0]
    k, n = b0.shape
    lda = a0.stride(0)
    elem = a0.element_size()
    rows = 0
    for g, (a, b) in enumerate(zip(group_a, group_b)):
        m = a.shape[0]
        if (a.shape[1] != k or b.shape != (k, n) or a.stride() != (lda, 1) or b.stride() != (1, k) or m % 128
                or a.data_ptr() != a0.data_ptr() + rows * lda * elem
                or b.data_ptr() != b0.data_ptr() + g * n * k * elem):
            return None
        rows += m
    a_full = a0.as_strided((rows, k), (lda, 1))
    b_full = b0.as_strided((len(group_b) * n, k), (k, 1))
    return a_full, b_full


def _make_grouped_gemm_args(group_a, group_b):
    device = group_a[0].device
    a_addrs, b_addrs, c_addrs = [], [], []
    group_sizes, group_lds = [], []
    outputs = []
    fused = _fused_layout(group_a, group_b)
    if fused is not None:
        c_full = torch.empty((fused[0].shape[0], group_b[0].shape[1]), device=device, dtype=group_a[0].dtype)
        row = 0

    with torch.cuda.device(device):
        for a, b in zip(group_a, group_b):
            m, k = a.shape
            kb, n = b.shape
            assert k == kb
            if fused is not None:
                c = c_full[row:row + m]
                row += m
            else:
                c = torch.empty((m, n), device=device, dtype=a.dtype)
            outputs.append(c)
            a_addrs.append(a.data_ptr())
            b_addrs.append(b.data_ptr())
            c_addrs.append(c.data_ptr())
            group_sizes += [m, n, k]
            group_lds += [a.stride(0), b.stride(1), c.stride(0)]

        d_a_ptrs = torch.tensor(a_addrs, dtype=torch.int64, device=device)
        d_b_ptrs = torch.tensor(b_addrs, dtype=torch.int64, device=device)
        d_c_ptrs = torch.tensor(c_addrs, dtype=torch.int64, device=device)
        d_group_sizes = torch.tensor(group_sizes, dtype=torch.int32, device=device)
        d_group_lds = torch.tensor(group_lds, dtype=torch.int32, device=device)

    if fused is not None:
        desc_sources = (fused[0], fused[1], c_full)
    else:
        # Unused by the kernel; any well-formed descriptors keep the signature fixed.
        desc_sources = (group_a[0], group_b[0].T, outputs[0])
    return d_a_ptrs, d_b_ptrs, d_c_ptrs, d_group_sizes, d_group_lds, len(
        group_a), outputs, desc_sources, fused is not None


_TL_DTYPES = {torch.float16: tl.float16, torch.bfloat16: tl.bfloat16}


def _locality_split(shapes, config, die0_groups):
    """(cluster tiles of the first ``die0_groups`` groups, cluster tiles of all groups, ``die0_groups``,
    rows of the first ``die0_groups`` groups), with tiles numbered as the kernel numbers them."""
    tiles = []
    for m, n, _ in shapes:
        m_tiles = _cdiv(m, config["BLOCK_SIZE_M"])
        if config["NUM_CTAS"] == 2:
            m_tiles = (m_tiles + 1) & ~1
        tiles.append(m_tiles * _cdiv(n, config["BLOCK_SIZE_N"]) // config["NUM_CTAS"])
    return sum(tiles[:die0_groups]), sum(tiles), die0_groups, sum(m for m, _, _ in shapes[:die0_groups])


def _launch_grouped_gemm(d_a_ptrs, d_b_ptrs, d_c_ptrs, group_sizes, group_lds, group_size, config, dtype, desc_sources,
                         fused, num_sms=None, locality_split=None, static_locality=False):
    """``locality_split=(die0_tiles, total_tiles)`` from ``_locality_split`` makes each CTA claim the
    tiles of groups on its own locality domain first: the first groups on domain 0, the rest on domain 1.
    ``static_locality`` assigns each cluster a fixed stride through its domain's tiles instead of
    claiming every tile from a per-domain counter."""
    dynamic = config["DYNAMIC"]
    if locality_split is not None and not dynamic and not static_locality:
        raise ValueError("dynamic locality scheduling needs a DYNAMIC config")
    die0_tiles, total_tiles, die0_groups, die0_rows = locality_split or (0, 0, 0, 0)
    if static_locality and (num_sms or _get_num_sms(d_a_ptrs.device.index)) // config["NUM_CTAS"] % 2:
        raise ValueError("static locality scheduling needs an even number of clusters")
    block_m_split = config["BLOCK_SIZE_M"] // config["NUM_MMA_GROUPS"]
    a_src, b_src, c_src = desc_sources
    a_full_desc = TensorDescriptor.from_tensor(a_src, [block_m_split, config["BLOCK_SIZE_K"]])
    b_full_desc = TensorDescriptor.from_tensor(b_src,
                                               [config["BLOCK_SIZE_N"] // config["NUM_CTAS"], config["BLOCK_SIZE_K"]])
    c_full_desc = TensorDescriptor.from_tensor(c_src,
                                               [block_m_split, config["BLOCK_SIZE_N"] // config["EPILOGUE_SUBTILE"]])
    device = d_a_ptrs.device
    num_ctas = config["NUM_CTAS"]
    with torch.cuda.device(device):
        triton.set_allocator(_alloc_tma_descriptor_buffer)
        device_index = torch.cuda.current_device()
        if num_sms is None:
            num_sms = _get_num_sms(device_index)
        num_sms -= num_sms % num_ctas
        if num_sms == 0:
            raise RuntimeError(f"sm107 grouped GEMM needs at least {num_ctas} SMs")

        if dynamic or locality_split is not None:
            # Zeroed on the launch stream, so graph replays restart from tile 0.
            # [dynamic claim counter per domain, static slot counter per domain]
            counter = torch.zeros(4 if locality_split else 1, dtype=torch.int32, device=device)
        else:
            counter = group_sizes
        grouped_gemm_kernel[(num_sms, )](
            d_a_ptrs,
            d_b_ptrs,
            d_c_ptrs,
            group_sizes,
            group_lds,
            group_size,
            counter,
            a_full_desc,
            b_full_desc,
            c_full_desc,
            die0_tiles,
            total_tiles,
            num_sms // num_ctas // 2,
            die0_groups,
            die0_rows,
            NUM_SM=num_sms,
            BLOCK_SIZE_M=config["BLOCK_SIZE_M"],
            BLOCK_SIZE_N=config["BLOCK_SIZE_N"],
            BLOCK_SIZE_K=config["BLOCK_SIZE_K"],
            NUM_SMEM_BUFFERS=config["NUM_SMEM_BUFFERS"],
            NUM_TMEM_BUFFERS=config["NUM_TMEM_BUFFERS"],
            NUM_MMA_GROUPS=config["NUM_MMA_GROUPS"],
            EPILOGUE_SUBTILE=config["EPILOGUE_SUBTILE"],
            NUM_CTAS=num_ctas,
            DTYPE=_TL_DTYPES[dtype],
            A_EVICT=config["A_EVICT"],
            B_EVICT=config["B_EVICT"],
            N_FIRST=config["N_FIRST"],
            NUM_C_STAGES=config["NUM_C_STAGES"],
            DYNAMIC=dynamic,
            NUM_TILE_BUFFERS=_NUM_TILE_BUFFERS,
            FUSED=fused,
            LOCALITY=locality_split is not None,
            STATIC_LOCALITY=static_locality and locality_split is not None,
            num_warps=config["num_warps"],
            num_stages=1,
            ctas_per_cga=(num_ctas, 1, 1) if num_ctas > 1 else None,
        )


_TUNED_CONFIGS = {}


def _autotune_enabled():
    return os.environ.get("TLX_GROUPED_GEMM_AUTOTUNE", "1") != "0"


def _tune_key(shapes, dtype, device_index, fused):
    rows = max(1, _cdiv(sum(m for m, _, _ in shapes), len(shapes)))
    return (device_index, dtype, fused, len(shapes), 1 << math.ceil(math.log2(rows)), max(n for _, n, _ in shapes),
            max(k for _, _, k in shapes))


def _autotune_candidates(shapes, num_sms):
    rows = sum(m for m, _, _ in shapes) / len(shapes)
    names = list(_AUTOTUNE_CONFIGS)
    if rows <= 128 or num_sms < 2:
        # Larger tiles would be mostly padding.
        names = [
            n for n in names if _AUTOTUNE_CONFIGS[n]["BLOCK_SIZE_M"] == 128 and _AUTOTUNE_CONFIGS[n]["NUM_CTAS"] == 1
        ]
    return names


def _select_config(shapes, num_sms, dtype, device_index, fused, launch):
    """Return the cached autotuned config for this shape class, tuning on first use."""
    if not _autotune_enabled():
        return _pick_config(shapes, num_sms)
    key = _tune_key(shapes, dtype, device_index, fused)
    if key in _TUNED_CONFIGS:
        return _TUNED_CONFIGS[key]
    if torch.cuda.is_current_stream_capturing():
        return _pick_config(shapes, num_sms)
    timings = {}
    for name in _autotune_candidates(shapes, num_sms):
        config = _AUTOTUNE_CONFIGS[name]
        try:
            timings[name] = triton.testing.do_bench(lambda: launch(config), warmup=25, rep=100, return_mode="median")
        except triton.runtime.errors.OutOfResources:
            continue
    best = _AUTOTUNE_CONFIGS[min(timings, key=timings.get)] if timings else _pick_config(shapes, num_sms)
    _TUNED_CONFIGS[key] = best
    return best


def grouped_gemm(group_a, group_b):
    """Run a ragged group of FP16 or BF16 matrix multiplications on Rubin."""
    device = group_a[0].device
    dtype = group_a[0].dtype
    shapes = tuple((a.shape[0], b.shape[1], a.shape[1]) for a, b in zip(group_a, group_b))
    with torch.cuda.device(device):
        device_index = torch.cuda.current_device()
        num_sms = _get_num_sms(device_index)

    args = _make_grouped_gemm_args(group_a, group_b)
    d_a_ptrs, d_b_ptrs, d_c_ptrs, group_sizes, group_lds, group_size, outputs, desc_sources, fused = args

    def launch(config):
        _launch_grouped_gemm(d_a_ptrs, d_b_ptrs, d_c_ptrs, group_sizes, group_lds, group_size, config, dtype,
                             desc_sources, fused)

    launch(_select_config(shapes, num_sms, dtype, device_index, fused, launch))
    return outputs


__all__ = ["grouped_gemm"]
