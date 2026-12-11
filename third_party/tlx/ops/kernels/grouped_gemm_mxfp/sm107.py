"""Rubin A8W4 grouped GEMM: MXFP8 activations times MXFP4 weights.

Copied from the Blackwell ``grouped_gemm_mxfp8`` kernel for Rubin bring-up. It
is a forward-only, persistent SM107 kernel for E4M3 activations, packed E2M1
weights, E8M0 microscales over 32 values, and BF16 output. The 1CTA specialization uses a graph-safe dynamic
scheduler; the 2CTA specialization follows a static cluster-stride schedule.
"""

from __future__ import annotations

import functools
import weakref

import torch
import triton
import triton.language as tl
import triton.language.extra.tlx as tlx
from triton.backends.nvidia.compiler import get_ptxas, ptx_get_version
from triton.tlx.ops.kernels.grouped_gemm_mxfp._scales import _swizzle_scale_to_5d, prepare_scales, VEC_SIZE
from triton.tools.tensor_descriptor import TensorDescriptor

_BLOCK_SIZE_M = 128
_BLOCK_SIZE_N = 256
_BLOCK_SIZE_K = 128
_VEC_SIZE = 32
_NUM_DATA_BUFFERS = 4
_NUM_SCALE_BUFFERS = 4
_NUM_TMEM_BUFFERS = 1
# Two accumulator slots that share one epilogue subtile of TMEM columns. The
# epilogue drains the shared subtile first and releases the accumulator, so the
# next tile's MMA overlaps the remaining epilogue subtiles.
_OVERLAP_ACC = True
_NUM_TILE_BUFFERS = 3
_EPILOGUE_SUBTILE = 4
_NUM_WARPS = 4
_NUM_STAGES = 1
_TILE_SENTINEL = 0x7FFFFFFF - 1

_SM100_SMEM_BYTES = 232448
_SM100_TMEM_COLUMNS = 512
_SMEM_SAFETY_MARGIN_BYTES = 1024
_MBARRIER_BYTES = 8
_FP8_BYTES = 1
_BF16_BYTES = 2
_INT32_BYTES = 4

_CONFIG_SPEC = {
    "BLOCK_SIZE_M": _BLOCK_SIZE_M,
    "BLOCK_SIZE_N": _BLOCK_SIZE_N,
    "BLOCK_SIZE_K": _BLOCK_SIZE_K,
    "NUM_DATA_BUFFERS": _NUM_DATA_BUFFERS,
    "NUM_SCALE_BUFFERS": _NUM_SCALE_BUFFERS,
    "NUM_TMEM_BUFFERS": _NUM_TMEM_BUFFERS,
    "NUM_TILE_BUFFERS": _NUM_TILE_BUFFERS,
    "EPILOGUE_SUBTILE": _EPILOGUE_SUBTILE,
    "OVERLAP_ACC": _OVERLAP_ACC,
    "NUM_CTAS": 1,
    "SWAP_AB": False,
    "CLUSTER_DYNAMIC": False,
}
# Packed E2M1 leaves room for 8 stages; 8 measured fastest for K >= 2048 and 7 below that.
_CONFIG_2CTA_SPEC = dict(
    _CONFIG_SPEC,
    NUM_DATA_BUFFERS=8,
    NUM_SCALE_BUFFERS=8,
    NUM_CTAS=2,
)
# Tiles over K >= 8192 run long enough that claiming each one from a global counter (dynamic)
# beats the static stride by 1-4%; with shorter tiles the per-tile claim costs up to 20%.
_CONFIG_2CTA_LONG_K_SPEC = dict(_CONFIG_2CTA_SPEC, CLUSTER_DYNAMIC=True)
_CONFIG_2CTA_SHORT_K_SPEC = dict(
    _CONFIG_2CTA_SPEC,
    NUM_DATA_BUFFERS=7,
    NUM_SCALE_BUFFERS=7,
)
# Groups under 256 rows: weights as MMA operand A in a 256 x 128 2-CTA tile
# (128 weight rows per CTA, 128 tokens), with two separate accumulators and 12 stages.
_CONFIG_2CTA_SWAP_SPEC = dict(
    _CONFIG_2CTA_SPEC,
    BLOCK_SIZE_N=128,
    NUM_DATA_BUFFERS=12,
    NUM_SCALE_BUFFERS=12,
    NUM_TMEM_BUFFERS=2,
    EPILOGUE_SUBTILE=4,
    OVERLAP_ACC=False,
    SWAP_AB=True,
)
# Other SM10x devices read the E2M1 operand padded, one byte per value, so fewer stages fit there.
_PADDED_CONFIGS = {
    id(spec): dict(spec, NUM_DATA_BUFFERS=stages, NUM_SCALE_BUFFERS=stages)
    for spec, stages in ((_CONFIG_2CTA_SPEC, 5), (_CONFIG_2CTA_LONG_K_SPEC, 5), (_CONFIG_2CTA_SHORT_K_SPEC, 6),
                         (_CONFIG_2CTA_SWAP_SPEC, 8))
}


def _cdiv(value: int, divisor: int) -> int:
    return (value + divisor - 1) // divisor


def _device_config(spec: dict, packed_fp4: bool) -> dict:
    """``spec`` with the stage count that fits when E2M1 is packed (Rubin) or padded."""
    return spec if packed_fp4 else _PADDED_CONFIGS.get(id(spec), spec)


def _select_config(*, gm: int, g: int, n: int, k: int, launch_sms: int, packed_fp4: bool) -> dict:
    """2-CTA wins on Rubin at every N and K measured (down to 2304 and 1408). A
    2-CTA tile covers 256 rows of one group, so groups under 256 rows swap A and B
    and spread the 256 rows over weights instead."""
    if launch_sms < 2 or launch_sms % 2 != 0:
        return _CONFIG_SPEC
    num_clusters = launch_sms // 2
    if gm < 256 * g:
        config = _CONFIG_2CTA_SWAP_SPEC
        min_logical_tiles = g * _cdiv(n, 2 * config["BLOCK_SIZE_M"])
    else:
        if k >= 8192:
            config = _CONFIG_2CTA_LONG_K_SPEC
        elif k >= 2048:
            config = _CONFIG_2CTA_SPEC
        else:
            config = _CONFIG_2CTA_SHORT_K_SPEC
        min_logical_tiles = _cdiv(gm, 2 * config["BLOCK_SIZE_M"]) * _cdiv(n, config["BLOCK_SIZE_N"])
    return _device_config(config, packed_fp4) if min_logical_tiles >= num_clusters else _CONFIG_SPEC


# Rubin's mixed-precision tcgen05 MMA reads the K-major E2M1 operand packed, two values per byte;
# other SM10x devices read it padded to one byte per value.
def _estimate_operand_smem_bytes(config: dict[str, int], packed_fp4: bool) -> int:
    rows_a, rows_b = config["BLOCK_SIZE_M"], config["BLOCK_SIZE_N"] // config["NUM_CTAS"]
    fp4_rows, fp8_rows = (rows_a, rows_b) if config["SWAP_AB"] else (rows_b, rows_a)
    fp4_bytes = fp4_rows // 2 if packed_fp4 else fp4_rows
    return config["NUM_DATA_BUFFERS"] * config["BLOCK_SIZE_K"] * (fp8_rows * _FP8_BYTES + fp4_bytes)


def _estimate_scale_smem_bytes(config: dict[str, int]) -> int:
    rep_m = config["BLOCK_SIZE_M"] // 128
    rep_n = config["BLOCK_SIZE_N"] // 128
    rep_k = _cdiv(config["BLOCK_SIZE_K"] // _VEC_SIZE, 4)
    return config["NUM_SCALE_BUFFERS"] * (rep_m + rep_n) * rep_k * 2 * 256


def _estimate_epilogue_smem_bytes(config: dict[str, int]) -> int:
    return (config["BLOCK_SIZE_M"] * (config["BLOCK_SIZE_N"] // config["EPILOGUE_SUBTILE"]) * _BF16_BYTES)


def _estimate_tile_id_smem_bytes(config: dict[str, int]) -> int:
    if config["NUM_CTAS"] == 2 and not config["CLUSTER_DYNAMIC"]:
        return 0
    return config["NUM_TILE_BUFFERS"] * _INT32_BYTES


def _estimate_barrier_smem_bytes(config: dict[str, int]) -> int:
    barrier_count = 2 * config["NUM_DATA_BUFFERS"] + 2 * config["NUM_TMEM_BUFFERS"]
    if config["NUM_CTAS"] == 1 or config["CLUSTER_DYNAMIC"]:
        barrier_count += 2 * config["NUM_TILE_BUFFERS"]
    return barrier_count * _MBARRIER_BYTES


def _estimate_smem_bytes(config: dict[str, int], packed_fp4: bool) -> int:
    return (_estimate_operand_smem_bytes(config, packed_fp4) + _estimate_scale_smem_bytes(config) +
            _estimate_epilogue_smem_bytes(config) + _estimate_tile_id_smem_bytes(config) +
            _estimate_barrier_smem_bytes(config))


def _accumulator_tmem_columns(config: dict[str, int]) -> int:
    if config["OVERLAP_ACC"]:
        slice_n = config["BLOCK_SIZE_N"] // config["EPILOGUE_SUBTILE"]
        return 2 * config["BLOCK_SIZE_N"] - slice_n
    return config["BLOCK_SIZE_N"] * config["NUM_TMEM_BUFFERS"]


def _estimate_tmem_columns(config: dict[str, int]) -> int:
    if config["OVERLAP_ACC"]:
        # The TMEM storage alias spans 2N columns: both overlapped accumulator
        # slots plus the explicitly staged block scales past them.
        return 2 * config["BLOCK_SIZE_N"]
    return config["BLOCK_SIZE_N"] * config["NUM_TMEM_BUFFERS"]


def _config_error(config: dict[str, int], packed_fp4: bool) -> str | None:
    if config.get("SWAP_AB"):
        expected = {
            "BLOCK_SIZE_M": 128,
            "BLOCK_SIZE_N": 128,
            "NUM_TMEM_BUFFERS": 2,
            "NUM_TILE_BUFFERS": 3,
            "EPILOGUE_SUBTILE": 4,
            "OVERLAP_ACC": False,
            "NUM_CTAS": 2,
        }
    else:
        expected = {
            "BLOCK_SIZE_M": 128,
            "BLOCK_SIZE_N": 256,
            "NUM_TMEM_BUFFERS": 1,
            "NUM_TILE_BUFFERS": 3,
            "EPILOGUE_SUBTILE": 4,
            "OVERLAP_ACC": True,
        }
    for name, value in expected.items():
        if config.get(name) != value:
            return f"{name} must be {value}"
    num_ctas = config.get("NUM_CTAS")
    if num_ctas not in (1, 2):
        return "NUM_CTAS must be 1 or 2"
    if config.get("BLOCK_SIZE_K") != 128:
        return "BLOCK_SIZE_K must be 128"
    if config.get("NUM_DATA_BUFFERS", 0) < 2 or config.get("NUM_SCALE_BUFFERS") != config.get("NUM_DATA_BUFFERS"):
        return "NUM_DATA_BUFFERS and NUM_SCALE_BUFFERS must be equal and at least 2"
    if _estimate_smem_bytes(config, packed_fp4) + _SMEM_SAFETY_MARGIN_BYTES > _SM100_SMEM_BYTES:
        return "configuration exceeds the SM100 shared-memory budget"
    if _estimate_tmem_columns(config) > _SM100_TMEM_COLUMNS:
        return "configuration exceeds the SM100 tensor-memory budget"
    return None


for _CONFIG_NAME, _CANDIDATE_CONFIG in (
    ("1cta", _CONFIG_SPEC),
    ("2cta", _CONFIG_2CTA_SPEC),
    ("2cta_short_k", _CONFIG_2CTA_SHORT_K_SPEC),
    ("2cta_long_k", _CONFIG_2CTA_LONG_K_SPEC),
    ("2cta_swap", _CONFIG_2CTA_SWAP_SPEC),
):
    for _PACKED_FP4 in (True, False):
        if _CONFIG_ERROR := _config_error(_device_config(_CANDIDATE_CONFIG, _PACKED_FP4), _PACKED_FP4):
            raise RuntimeError(f"invalid SM107 A8W4 grouped GEMM {_CONFIG_NAME} config "
                               f"(packed_fp4={_PACKED_FP4}): {_CONFIG_ERROR}")


@triton.jit
def _get_bufidx_phase(accum_cnt, NUM_BUFFERS: tl.constexpr):
    buf_idx = accum_cnt % NUM_BUFFERS
    phase = (accum_cnt // NUM_BUFFERS) & 1
    return buf_idx, phase


@triton.jit
def _device_trap_if(condition):
    """Trap lanes where condition is true without requiring Triton debug mode."""
    tl.inline_asm_elementwise(
        """
        {
            .reg .pred failed;
            setp.ne.u32 failed, $1, 0;
            @failed trap;
            mov.u32 $0, 0;
        }
        """,
        "=r,r",
        [condition.to(tl.int32)],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _load_split_sizes(split_sizes_ptr, G: tl.constexpr, G_PAD: tl.constexpr):
    """All group sizes in registers, for a one-warp task to index without a global load per group."""
    offs = tl.arange(0, G_PAD)
    return tl.load(split_sizes_ptr + offs, mask=offs < G, other=0).to(tl.int32)


@triton.jit
def _pick(values, group_idx, G_PAD: tl.constexpr):
    return tl.sum(tl.where(tl.arange(0, G_PAD) == group_idx, values, 0))


@triton.jit
def _validate_split_sizes(split_sizes, G: tl.constexpr, G_PAD: tl.constexpr, total_m):
    """Trap unless group sizes are non-negative, every group starts on a 128-row boundary and the
    sizes sum to M."""
    row_starts = tl.cumsum(split_sizes, 0) - split_sizes
    bad = (split_sizes < 0) | ((row_starts % 128 != 0) & (tl.arange(0, G_PAD) < G))
    _device_trap_if((tl.max(bad.to(tl.int32), 0) != 0) | (tl.sum(split_sizes, 0) != total_m))


@triton.jit
def _group_tile_counts(split_sizes, G: tl.constexpr, G_PAD: tl.constexpr, N: tl.constexpr, BLOCK_SIZE_M: tl.constexpr,
                       BLOCK_SIZE_N: tl.constexpr, NUM_CTAS: tl.constexpr, SWAP_AB: tl.constexpr):
    num_m_tiles, num_n_tiles = _group_tile_grid(split_sizes, N, BLOCK_SIZE_M, BLOCK_SIZE_N, NUM_CTAS, SWAP_AB)
    return tl.where(tl.arange(0, G_PAD) < G, num_m_tiles * num_n_tiles, 0)


@triton.jit
def _preread_tile_idx(accum_cnt, NUM_BUFFERS: tl.constexpr, bars, tile_id_smem):
    buf, phase = _get_bufidx_phase(accum_cnt, NUM_BUFFERS)
    tlx.barrier_wait(bars[buf], phase)
    tile_idx = tl.reshape(tlx.local_load(tile_id_smem[buf]), (1, ))
    return tl.sum(tile_idx)


@triton.jit
def _producer_fetch_tile_idx_1cta(counter_ptr):
    return tl.atomic_add(counter_ptr, 1, sem="relaxed")


@triton.jit
def _producer_wait_tile_empty(
    tile_id_producer_bars,
    accum_cnt,
    NUM_TILE_BUFFERS: tl.constexpr,
):
    if accum_cnt >= NUM_TILE_BUFFERS:
        buf, phase = _get_bufidx_phase(accum_cnt, NUM_TILE_BUFFERS)
        tlx.barrier_wait(tile_id_producer_bars[buf], phase ^ 1)


@triton.jit
def _producer_signal_tile_ready(
    tile_id_smem,
    tile_id_consumer_bars,
    tile_buf,
    tile_idx,
):
    tlx.local_store(tile_id_smem[tile_buf], tl.full((1, ), tile_idx, tl.int32))
    tlx.barrier_arrive(tile_id_consumer_bars[tile_buf], 1)


@triton.jit
def _epilogue_signal_tile_done(tile_id_producer_bars, tile_buf):
    tlx.barrier_arrive(tile_id_producer_bars[tile_buf], 1)


@triton.jit
def _group_tile_grid(m_size, N: tl.constexpr, BLOCK_SIZE_M: tl.constexpr, BLOCK_SIZE_N: tl.constexpr,
                     NUM_CTAS: tl.constexpr, SWAP_AB: tl.constexpr):
    """Return (M-dim tiles, N-dim tiles) of one group. The MMA M dim covers tokens,
    or weight rows with SWAP_AB; a 2-CTA M tile spans both CTAs."""
    if SWAP_AB:
        m_rows = N
        n_rows = m_size
    else:
        m_rows = m_size
        n_rows = N
    return tl.cdiv(m_rows, BLOCK_SIZE_M * NUM_CTAS), tl.cdiv(n_rows, BLOCK_SIZE_N)


@triton.jit
def _tile_coords(cur_tile_idx, num_m_tiles, num_n_tiles, m_size, N: tl.constexpr, SWAP_AB: tl.constexpr):
    """Walk the dimension with fewer rows fastest."""
    if SWAP_AB:
        m_fastest = N < m_size
    else:
        m_fastest = m_size < N
    tile_m_idx = tl.where(m_fastest, cur_tile_idx % num_m_tiles, cur_tile_idx // num_n_tiles)
    tile_n_idx = tl.where(m_fastest, cur_tile_idx // num_m_tiles, cur_tile_idx % num_n_tiles)
    return tile_m_idx, tile_n_idx


@triton.jit
def _release_acc(tmem_empty_bar, NUM_CTAS: tl.constexpr):
    if NUM_CTAS == 2:
        tlx.barrier_arrive(tmem_empty_bar, 1, remote_cta_rank=0)
    else:
        tlx.barrier_arrive(tmem_empty_bar, 1)


@triton.jit
def _read_cluster_tile(accum_cnt, NUM_BUFFERS: tl.constexpr, full_bars, tile_id_smem):
    """Wait for the next cluster tile claimed by CTA 0's load task."""
    buf, phase = _get_bufidx_phase(accum_cnt, NUM_BUFFERS)
    tlx.barrier_wait(full_bars[buf], phase)
    # Acquire CTA 0's remote store.
    tlx.fence("gpu")
    return tl.sum(tl.reshape(tlx.local_load(tile_id_smem[buf]), (1, )))


@triton.jit
def _publish_cluster_tile(accum_cnt, NUM_BUFFERS: tl.constexpr, full_bars, empty_bars, tile_id_smem, tile):
    """Write a claimed cluster tile into both CTAs' rings (run by CTA 0's load task)."""
    buf, phase = _get_bufidx_phase(accum_cnt, NUM_BUFFERS)
    if accum_cnt >= NUM_BUFFERS:
        tlx.barrier_wait(empty_bars[buf], phase ^ 1)
    value = tl.full((1, ), tile, tl.int32)
    tlx.local_store(tile_id_smem[buf], value)
    tlx.remote_shmem_store(tile_id_smem[buf], value, 1)
    # mbarrier.arrive releases at CTA scope; order the remote store first.
    tlx.fence("gpu")
    tlx.barrier_arrive(full_bars[buf], 1, remote_cta_rank=1)
    tlx.barrier_arrive(full_bars[buf], 1)


@triton.jit
def _claim_tile(counter_ptr, LOCALITY: tl.constexpr, die0_tiles, total_tiles):
    """Claim the next cluster tile. With LOCALITY a cluster first claims tiles of the groups on its own
    locality domain ([0, die0_tiles) on domain 0, the rest on domain 1), then the other domain's, so
    every tile is computed even if no cluster runs on one domain."""
    if LOCALITY:
        domain = tlx.locality_domain_id()
        first = tl.where(domain == 0, 0, die0_tiles)
        end = tl.where(domain == 0, die0_tiles, total_tiles)
        tile = first + tl.atomic_add(counter_ptr + domain, 1, sem="relaxed")
        if tile >= end:
            other_first = tl.where(domain == 0, die0_tiles, 0)
            other_end = tl.where(domain == 0, total_tiles, die0_tiles)
            tile = other_first + tl.atomic_add(counter_ptr + 1 - domain, 1, sem="relaxed")
            tile = tl.where(tile < other_end, tile, total_tiles)
    else:
        tile = tl.atomic_add(counter_ptr, 1, sem="relaxed")
    return tile


@triton.jit
def _locality_first_tile(counter_ptr, die0_tiles, total_tiles, CLUSTERS_PER_DIE: tl.constexpr):
    """First tile of this cluster under static locality: the next slot on its domain from a per-domain
    counter, then tiles first + slot, first + slot + CLUSTERS_PER_DIE, ... If domain d gets e clusters
    too many, the other gets e too few, so the cluster with slot CLUSTERS_PER_DIE + k takes the other
    domain's slot CLUSTERS_PER_DIE - 1 - k: every slot is covered for any placement."""
    domain = tlx.locality_domain_id()
    slot = tl.atomic_add(counter_ptr + 2 + domain, 1, sem="relaxed")
    moved = slot >= CLUSTERS_PER_DIE
    domain = tl.where(moved, 1 - domain, domain)
    slot = tl.where(moved, 2 * CLUSTERS_PER_DIE - 1 - slot, slot)
    first = tl.where(domain == 0, 0, die0_tiles)
    end = tl.where(domain == 0, die0_tiles, total_tiles)
    return tl.where(first + slot < end, first + slot, total_tiles)


@triton.jit
def _locality_split(tile_ends, total_tiles, G: tl.constexpr, G_PAD: tl.constexpr, CLUSTER_DYNAMIC: tl.constexpr):
    """First tile of domain 1's range; the caller placed groups [0, G / 2) on domain 0 and the rest
    on domain 1. Dynamic claims move on to the other domain's range once their own is done, so the
    split is where domain 1's groups start. Static walks never leave their range, so they split at
    the middle: with balanced halves that is the same tile, and with skewed routing the busier
    domain's excess tiles go to the other domain's clusters instead of leaving them idle."""
    if CLUSTER_DYNAMIC:
        return _pick(tile_ends, G // 2 - 1, G_PAD)
    return total_tiles - total_tiles // 2


@triton.jit
def _locality_next_tile(tile_idx, die0_tiles, total_tiles, CLUSTERS_PER_DIE: tl.constexpr):
    end = tl.where(tile_idx < die0_tiles, die0_tiles, total_tiles)
    next_tile = tile_idx + CLUSTERS_PER_DIE
    return tl.where(next_tile < end, next_tile, total_tiles)


@triton.jit
def _a8w4_grouped_gemm_kernel(  # noqa: C901
    x_desc,
    w_desc,
    x_scale_desc,
    w_scale_desc,
    c_desc,
    scale_n_chunks,
    split_sizes_ptr,
    counter_ptr,
    G: tl.constexpr,
    G_PAD: tl.constexpr,
    M,
    N: tl.constexpr,
    K,
    SENTINEL: tl.constexpr,
    NUM_SM: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    NUM_DATA_BUFFERS: tl.constexpr,
    NUM_SCALE_BUFFERS: tl.constexpr,
    NUM_TMEM_BUFFERS: tl.constexpr,
    NUM_TILE_BUFFERS: tl.constexpr,
    EPILOGUE_SUBTILE: tl.constexpr,
    OVERLAP_ACC: tl.constexpr,
    NUM_CTAS: tl.constexpr,
    SWAP_AB: tl.constexpr,
    CLUSTER_DYNAMIC: tl.constexpr,
    LOCALITY: tl.constexpr,
):
    """Persistent E4M3 x packed-E2M1 grouped GEMM with E8M0 microscaling.

    MMA operand A is the activations and B the weights, so the accumulator is
    [tokens, weight rows]. With SWAP_AB, A is the weights and B the tokens: the
    accumulator is [weight rows, tokens] and the epilogue stores its transpose.
    A 128-token group then fills a 256 x 128 2-CTA tile without padding.
    """
    VEC_SIZE: tl.constexpr = 32
    REP_M: tl.constexpr = BLOCK_SIZE_M // 128
    REP_N: tl.constexpr = BLOCK_SIZE_N // 128
    REP_K: tl.constexpr = triton.cdiv(BLOCK_SIZE_K // VEC_SIZE, 4)
    BLOCK_N_PER_CTA: tl.constexpr = BLOCK_SIZE_N // NUM_CTAS
    NUM_SMEM_BUFFERS: tl.constexpr = NUM_DATA_BUFFERS
    tl.static_assert(NUM_DATA_BUFFERS == NUM_SCALE_BUFFERS)

    if NUM_CTAS == 2:
        cluster_cta_rank = tlx.cluster_cta_rank()
        pred_cta0 = cluster_cta_rank == 0
    else:
        cluster_cta_rank = 0
        pred_cta0 = True

    # Packed E2M1 weights hold two values per byte along K.
    if SWAP_AB:
        buffers_a = tlx.local_alloc((BLOCK_SIZE_M, BLOCK_SIZE_K // 2), tl.uint8, NUM_SMEM_BUFFERS)
        buffers_b = tlx.local_alloc((BLOCK_N_PER_CTA, BLOCK_SIZE_K), tl.float8e4nv, NUM_SMEM_BUFFERS)
    else:
        buffers_a = tlx.local_alloc((BLOCK_SIZE_M, BLOCK_SIZE_K), tl.float8e4nv, NUM_SMEM_BUFFERS)
        buffers_b = tlx.local_alloc((BLOCK_N_PER_CTA, BLOCK_SIZE_K // 2), tl.uint8, NUM_SMEM_BUFFERS)
    buffers_a_scale = tlx.local_alloc(
        (1, REP_M, REP_K, 2, 256),
        tl.uint8,
        NUM_SMEM_BUFFERS,
    )
    buffers_b_scale = tlx.local_alloc(
        (1, REP_N, REP_K, 2, 256),
        tl.uint8,
        NUM_SMEM_BUFFERS,
    )
    if OVERLAP_ACC:
        # Overlapping-accumulator layout. Slot 0 owns columns [0, N)
        # and slot 1 owns [N - N / SUBTILE, 2N - N / SUBTILE); only the last
        # subtile of slot 0 aliases the first subtile of slot 1, and the
        # epilogue drains that subtile first. The block scales are placed
        # explicitly in the columns past 2N - N / SUBTILE so the whole layout
        # fits in the 512 TMEM columns.
        tl.static_assert(NUM_TMEM_BUFFERS == 1 and not SWAP_AB)
        tl.static_assert(BLOCK_SIZE_N == 256 and EPILOGUE_SUBTILE == 4)
        ACC_SHIFT: tl.constexpr = BLOCK_SIZE_N - BLOCK_SIZE_N // EPILOGUE_SUBTILE
        # Scale TMEM shapes match the compiler's SMEM->TMEM scale lowering:
        # rows are the per-CTA MMA M / N, columns hold the remaining bytes.
        A_SCALE_TMEM_COLS: tl.constexpr = REP_M * REP_K * 2 * 256 // BLOCK_SIZE_M
        B_SCALE_TMEM_COLS: tl.constexpr = REP_N * REP_K * 2 * 256 // BLOCK_N_PER_CTA
        acc_alias = tlx.storage_alias_spec(storage=tlx.storage_kind.tmem)
        acc_full = tlx.local_alloc(
            (BLOCK_SIZE_M, 2 * BLOCK_SIZE_N),
            tl.float32,
            1,
            tlx.storage_kind.tmem,
            reuse=acc_alias,
        )
        # Placeholders that push the scales past column 2N - N / SUBTILE;
        # distinct children are aligned to their own column width.
        acc_pad_n = tlx.local_alloc(
            (BLOCK_SIZE_M, BLOCK_SIZE_N),
            tl.float32,
            1,
            tlx.storage_kind.tmem,
            reuse=acc_alias,
        )
        acc_pad_half = tlx.local_alloc(
            (BLOCK_SIZE_M, BLOCK_SIZE_N // 2),
            tl.float32,
            1,
            tlx.storage_kind.tmem,
            reuse=acc_alias,
        )
        acc_pad_quarter = tlx.local_alloc(
            (BLOCK_SIZE_M, BLOCK_SIZE_N // 4),
            tl.float32,
            1,
            tlx.storage_kind.tmem,
            reuse=acc_alias,
        )
        a_scale_tmem = tlx.local_alloc(
            (BLOCK_SIZE_M, A_SCALE_TMEM_COLS),
            tl.uint8,
            1,
            tlx.storage_kind.tmem,
            reuse=acc_alias,
        )
        b_scale_tmem = tlx.local_alloc(
            (BLOCK_N_PER_CTA, B_SCALE_TMEM_COLS),
            tl.uint8,
            1,
            tlx.storage_kind.tmem,
            reuse=acc_alias,
        )
        acc_alias.set_buffer_overlap(
            tlx.reuse_group(
                acc_full,
                tlx.reuse_group(
                    acc_pad_n,
                    acc_pad_half,
                    acc_pad_quarter,
                    a_scale_tmem,
                    b_scale_tmem,
                    group_type=tlx.reuse_group_type.distinct,
                ),
                group_type=tlx.reuse_group_type.shared,
            ))
        ACC_RELEASE_ARRIVES: tl.constexpr = 1
    else:
        ACC_SHIFT: tl.constexpr = 0
        buffers_c = tlx.local_alloc(
            (BLOCK_SIZE_M, BLOCK_SIZE_N),
            tl.float32,
            NUM_TMEM_BUFFERS,
            tlx.storage_kind.tmem,
        )
        ACC_RELEASE_ARRIVES: tl.constexpr = EPILOGUE_SUBTILE
    SLICE_N: tl.constexpr = BLOCK_SIZE_N // EPILOGUE_SUBTILE
    if NUM_CTAS == 1:
        tile_id_smem = tlx.local_alloc((1, ), tl.int32, NUM_TILE_BUFFERS)
    if CLUSTER_DYNAMIC or LOCALITY:
        # CTA 0's load task claims cluster tiles (dynamic: one ahead; static locality: only the first)
        # and publishes them to both CTAs; both epilogues release a slot on CTA 0's barrier.
        tl.static_assert(NUM_CTAS == 2)
        tile_id_smem = tlx.local_alloc((1, ), tl.int32, NUM_TILE_BUFFERS)
        cluster_tile_full_bars = tlx.alloc_barriers(NUM_TILE_BUFFERS, arrive_count=1)
        cluster_tile_empty_bars = tlx.alloc_barriers(NUM_TILE_BUFFERS, arrive_count=NUM_CTAS)

    smem_empty_bars = tlx.alloc_barriers(NUM_SMEM_BUFFERS, arrive_count=1)
    smem_full_bars = tlx.alloc_barriers(NUM_SMEM_BUFFERS, arrive_count=1)
    tmem_full_bars = tlx.alloc_barriers(NUM_TMEM_BUFFERS, arrive_count=1)
    # With OVERLAP_ACC one tmem_full/tmem_empty pair coordinates both slots.
    # The MMA and epilogue tasks walk the same tile sequence, so the barrier
    # phase (tile parity) also selects the slot:
    #   MMA:      wait tmem_empty(phase ^ 1) -> MMAs into slot[phase] ->
    #             tcgen05_commit(tmem_full)
    #   epilogue: wait tmem_full(phase) -> load the shared subtile ->
    #             arrive tmem_empty once -> drain the other subtiles while the
    #             next tile's MMA writes the other slot
    # The MMA task runs at most one tile ahead: reusing tile t's slot for
    # tile t + 2 needs the release of tile t + 1, which the in-order epilogue
    # issues only after draining all of tile t, so the parity cannot alias.
    # In 2CTA mode the leader issues the MMA, tcgen05_commit signals both
    # CTAs, and both epilogues arrive on the leader's tmem_empty.
    tmem_empty_bars = tlx.alloc_barriers(
        NUM_TMEM_BUFFERS,
        arrive_count=ACC_RELEASE_ARRIVES * NUM_CTAS,
    )
    if NUM_CTAS == 1:
        tile_id_consumer_bars = tlx.alloc_barriers(
            NUM_TILE_BUFFERS,
            arrive_count=1,
        )
        tile_id_producer_bars = tlx.alloc_barriers(
            NUM_TILE_BUFFERS,
            arrive_count=1,
        )
    else:
        tl.static_assert(NUM_SM % NUM_CTAS == 0)
        tlx.fence_mbarrier_init_cluster()

    with tlx.async_tasks(
            exclusive=True,
            mbarrier_try_wait_suspend_ns=50000,
    ):
        with tlx.async_task("default"):
            accum_cnt_tmem = 0
            # Each task looks up a tile's group from these tables instead of walking the groups: with
            # small groups consecutive tiles of a CTA lie many groups apart.
            split_sizes = _load_split_sizes(split_sizes_ptr, G, G_PAD)
            _validate_split_sizes(split_sizes, G, G_PAD, M)
            group_tiles = _group_tile_counts(split_sizes, G, G_PAD, N, BLOCK_SIZE_M, BLOCK_SIZE_N, NUM_CTAS, SWAP_AB)
            tile_ends = tl.cumsum(group_tiles, 0)
            row_starts = tl.cumsum(split_sizes, 0) - split_sizes
            total_tiles = tl.sum(group_tiles, 0)
            if LOCALITY:
                die0_tiles = _locality_split(tile_ends, total_tiles, G, G_PAD, CLUSTER_DYNAMIC)
            else:
                die0_tiles = 0

            if NUM_CTAS == 2:
                tile_stride: tl.constexpr = NUM_SM // NUM_CTAS
                if CLUSTER_DYNAMIC or LOCALITY:
                    accum_cnt_tile = 0
                    tile_idx = _read_cluster_tile(accum_cnt_tile, NUM_TILE_BUFFERS, cluster_tile_full_bars,
                                                  tile_id_smem)
                else:
                    tile_idx = tl.program_id(0) // NUM_CTAS
            else:
                accum_cnt_tile = 0
                tile_idx = _preread_tile_idx(
                    accum_cnt_tile,
                    NUM_TILE_BUFFERS,
                    tile_id_consumer_bars,
                    tile_id_smem,
                )

            while tile_idx < total_tiles:
                g = tl.sum((tile_ends <= tile_idx).to(tl.int32))
                m_size = _pick(split_sizes, g, G_PAD)
                tile_start = _pick(tile_ends - group_tiles, g, G_PAD)
                row_start = _pick(row_starts, g, G_PAD)
                num_m_tiles, num_n_tiles = _group_tile_grid(m_size, N, BLOCK_SIZE_M, BLOCK_SIZE_N, NUM_CTAS, SWAP_AB)
                cur_tile_idx = tile_idx - tile_start
                tile_m_idx, tile_n_idx = _tile_coords(cur_tile_idx, num_m_tiles, num_n_tiles, m_size, N, SWAP_AB)

                tmem_buf, tmem_phase = _get_bufidx_phase(
                    accum_cnt_tmem,
                    NUM_TMEM_BUFFERS,
                )
                tlx.barrier_wait(tmem_full_bars[tmem_buf], tmem_phase)
                offs_cm = (tile_m_idx * BLOCK_SIZE_M * NUM_CTAS + cluster_cta_rank * BLOCK_SIZE_M)
                offs_cn = tile_n_idx * BLOCK_SIZE_N

                for i in tl.static_range(EPILOGUE_SUBTILE):
                    if OVERLAP_ACC:
                        # Even tiles use slot 0 drained in reverse and
                        # odd tiles use slot 1 drained forward, so the
                        # first subtile is always the shared columns.
                        if tmem_phase == 0:
                            result = tlx.local_load(
                                tlx.subslice(
                                    acc_full[0],
                                    (EPILOGUE_SUBTILE - 1 - i) * SLICE_N,
                                    SLICE_N,
                                ))
                            out_n = offs_cn + (EPILOGUE_SUBTILE - 1 - i) * SLICE_N
                        else:
                            result = tlx.local_load(tlx.subslice(
                                acc_full[0],
                                ACC_SHIFT + i * SLICE_N,
                                SLICE_N,
                            ))
                            out_n = offs_cn + i * SLICE_N
                        if i == 0:
                            # The shared columns are in registers, so
                            # the next tile's MMA may overwrite them.
                            # The non-per-thread arrive synchronizes
                            # the warp group after the TMEM load.
                            _release_acc(tmem_empty_bars[0], NUM_CTAS)
                    else:
                        result = tlx.local_load(
                            tlx.local_slice(
                                buffers_c[tmem_buf],
                                [0, i * SLICE_N],
                                [BLOCK_SIZE_M, SLICE_N],
                            ))
                        out_n = offs_cn + i * SLICE_N
                    if SWAP_AB:
                        # offs_cm indexes weight rows and out_n tokens here;
                        # a 128-token tile never crosses a group boundary.
                        c_desc.store([row_start + out_n, offs_cm], tl.trans(result.to(tl.bfloat16)))
                    elif offs_cm < m_size:
                        c_desc.store([row_start + offs_cm, out_n], result.to(tl.bfloat16))
                    if not OVERLAP_ACC:
                        _release_acc(tmem_empty_bars[tmem_buf], NUM_CTAS)

                accum_cnt_tmem += 1
                if NUM_CTAS == 2:
                    if CLUSTER_DYNAMIC:
                        tile_buf, _ = _get_bufidx_phase(accum_cnt_tile, NUM_TILE_BUFFERS)
                        tlx.barrier_arrive(cluster_tile_empty_bars[tile_buf], 1, remote_cta_rank=0)
                        accum_cnt_tile += 1
                        tile_idx = _read_cluster_tile(accum_cnt_tile, NUM_TILE_BUFFERS, cluster_tile_full_bars,
                                                      tile_id_smem)
                    elif LOCALITY:
                        tile_idx = _locality_next_tile(tile_idx, die0_tiles, total_tiles, NUM_SM // NUM_CTAS // 2)
                    else:
                        tile_idx += tile_stride
                else:
                    tile_buf, _ = _get_bufidx_phase(
                        accum_cnt_tile,
                        NUM_TILE_BUFFERS,
                    )
                    _epilogue_signal_tile_done(
                        tile_id_producer_bars,
                        tile_buf,
                    )
                    accum_cnt_tile += 1
                    tile_idx = _preread_tile_idx(
                        accum_cnt_tile,
                        NUM_TILE_BUFFERS,
                        tile_id_consumer_bars,
                        tile_id_smem,
                    )

        with tlx.async_task(num_warps=1, num_regs=48):
            accum_cnt_smem = 0
            accum_cnt_tmem = 0
            # Each task looks up a tile's group from these tables instead of walking the groups: with
            # small groups consecutive tiles of a CTA lie many groups apart.
            split_sizes = _load_split_sizes(split_sizes_ptr, G, G_PAD)
            _validate_split_sizes(split_sizes, G, G_PAD, M)
            group_tiles = _group_tile_counts(split_sizes, G, G_PAD, N, BLOCK_SIZE_M, BLOCK_SIZE_N, NUM_CTAS, SWAP_AB)
            tile_ends = tl.cumsum(group_tiles, 0)
            row_starts = tl.cumsum(split_sizes, 0) - split_sizes
            total_tiles = tl.sum(group_tiles, 0)
            if LOCALITY:
                die0_tiles = _locality_split(tile_ends, total_tiles, G, G_PAD, CLUSTER_DYNAMIC)
            else:
                die0_tiles = 0

            if NUM_CTAS == 2:
                tile_stride: tl.constexpr = NUM_SM // NUM_CTAS
                if CLUSTER_DYNAMIC or LOCALITY:
                    accum_cnt_tile = 0
                    tile_idx = 0
                    if cluster_cta_rank == 0:
                        tile_idx = _read_cluster_tile(accum_cnt_tile, NUM_TILE_BUFFERS, cluster_tile_full_bars,
                                                      tile_id_smem)
                else:
                    tile_idx = tl.program_id(0) // NUM_CTAS
            else:
                accum_cnt_tile = 0
                tile_idx = _preread_tile_idx(
                    accum_cnt_tile,
                    NUM_TILE_BUFFERS,
                    tile_id_consumer_bars,
                    tile_id_smem,
                )

            if NUM_CTAS == 2:
                # CTA 0 issues the MMAs of both CTAs, so CTA 1's MMA task skips the loop. It must not
                # read the cluster tile ring either: the ring's empty barriers count only the
                # epilogues, so a reader they do not wait for could fall a full ring behind.
                if cluster_cta_rank == 1:
                    tile_idx = total_tiles
            while tile_idx < total_tiles:
                g = tl.sum((tile_ends <= tile_idx).to(tl.int32))
                m_size = _pick(split_sizes, g, G_PAD)
                tile_start = _pick(tile_ends - group_tiles, g, G_PAD)
                row_start = _pick(row_starts, g, G_PAD)
                num_m_tiles, num_n_tiles = _group_tile_grid(m_size, N, BLOCK_SIZE_M, BLOCK_SIZE_N, NUM_CTAS, SWAP_AB)
                num_k_tiles = tl.cdiv(K, BLOCK_SIZE_K)
                if (NUM_CTAS == 1) or (cluster_cta_rank == 0):
                    tmem_buf, tmem_phase = _get_bufidx_phase(
                        accum_cnt_tmem,
                        NUM_TMEM_BUFFERS,
                    )
                    tlx.barrier_wait(
                        tmem_empty_bars[tmem_buf],
                        tmem_phase ^ 1,
                    )

                    for kk in range(0, num_k_tiles):
                        smem_buf, smem_phase = _get_bufidx_phase(
                            accum_cnt_smem,
                            NUM_SMEM_BUFFERS,
                        )
                        tlx.barrier_wait(
                            smem_full_bars[smem_buf],
                            smem_phase,
                        )
                        if OVERLAP_ACC:
                            # Stage this k-block's scales into one TMEM
                            # slot; tcgen05.cp and tcgen05.mma issue in
                            # order from this thread.
                            tlx.tmem_copy(
                                buffers_a_scale[smem_buf],
                                a_scale_tmem[0],
                            )
                            tlx.tmem_copy(
                                buffers_b_scale[smem_buf],
                                b_scale_tmem[0],
                            )
                            if tmem_phase == 0:
                                tlx.async_dot_scaled(
                                    buffers_a[smem_buf],
                                    tlx.local_trans(buffers_b[smem_buf]),
                                    tlx.subslice(acc_full[0], 0, BLOCK_SIZE_N),
                                    a_scale_tmem[0],
                                    "e4m3",
                                    b_scale_tmem[0],
                                    "e2m1",
                                    use_acc=kk > 0,
                                    mBarriers=[smem_empty_bars[smem_buf]],
                                    two_ctas=NUM_CTAS == 2,
                                )
                            else:
                                tlx.async_dot_scaled(
                                    buffers_a[smem_buf],
                                    tlx.local_trans(buffers_b[smem_buf]),
                                    tlx.subslice(
                                        acc_full[0],
                                        ACC_SHIFT,
                                        BLOCK_SIZE_N,
                                    ),
                                    a_scale_tmem[0],
                                    "e4m3",
                                    b_scale_tmem[0],
                                    "e2m1",
                                    use_acc=kk > 0,
                                    mBarriers=[smem_empty_bars[smem_buf]],
                                    two_ctas=NUM_CTAS == 2,
                                )
                        else:
                            tlx.async_dot_scaled(
                                buffers_a[smem_buf],
                                tlx.local_trans(buffers_b[smem_buf]),
                                buffers_c[tmem_buf],
                                buffers_a_scale[smem_buf],
                                "e2m1" if SWAP_AB else "e4m3",
                                buffers_b_scale[smem_buf],
                                "e4m3" if SWAP_AB else "e2m1",
                                use_acc=kk > 0,
                                mBarriers=[smem_empty_bars[smem_buf]],
                                two_ctas=NUM_CTAS == 2,
                            )
                        accum_cnt_smem += 1

                    tlx.tcgen05_commit(
                        tmem_full_bars[tmem_buf],
                        two_ctas=NUM_CTAS == 2,
                    )
                else:
                    accum_cnt_smem += num_k_tiles
                accum_cnt_tmem += 1
                if NUM_CTAS == 2:
                    if CLUSTER_DYNAMIC:
                        accum_cnt_tile += 1
                        tile_idx = _read_cluster_tile(accum_cnt_tile, NUM_TILE_BUFFERS, cluster_tile_full_bars,
                                                      tile_id_smem)
                    elif LOCALITY:
                        tile_idx = _locality_next_tile(tile_idx, die0_tiles, total_tiles, NUM_SM // NUM_CTAS // 2)
                    else:
                        tile_idx += tile_stride
                else:
                    accum_cnt_tile += 1
                    tile_idx = _preread_tile_idx(
                        accum_cnt_tile,
                        NUM_TILE_BUFFERS,
                        tile_id_consumer_bars,
                        tile_id_smem,
                    )

        with tlx.async_task(num_warps=1, num_regs=48):
            accum_cnt_smem = 0
            if SWAP_AB:
                data_bytes: tl.constexpr = (BLOCK_SIZE_M // 2 + BLOCK_N_PER_CTA) * BLOCK_SIZE_K
            else:
                data_bytes: tl.constexpr = (BLOCK_SIZE_M + BLOCK_N_PER_CTA // 2) * BLOCK_SIZE_K
            a_scale_bytes: tl.constexpr = REP_M * REP_K * 2 * 256
            b_scale_bytes: tl.constexpr = REP_N * REP_K * 2 * 256
            smem_bytes: tl.constexpr = data_bytes + a_scale_bytes + b_scale_bytes
            # Multicast completion counts bytes once per destination CTA.
            cooperative_smem_bytes: tl.constexpr = smem_bytes * NUM_CTAS
            # Each task looks up a tile's group from these tables instead of walking the groups: with
            # small groups consecutive tiles of a CTA lie many groups apart.
            split_sizes = _load_split_sizes(split_sizes_ptr, G, G_PAD)
            _validate_split_sizes(split_sizes, G, G_PAD, M)
            group_tiles = _group_tile_counts(split_sizes, G, G_PAD, N, BLOCK_SIZE_M, BLOCK_SIZE_N, NUM_CTAS, SWAP_AB)
            tile_ends = tl.cumsum(group_tiles, 0)
            row_starts = tl.cumsum(split_sizes, 0) - split_sizes
            total_tiles = tl.sum(group_tiles, 0)
            if LOCALITY:
                die0_tiles = _locality_split(tile_ends, total_tiles, G, G_PAD, CLUSTER_DYNAMIC)
            else:
                die0_tiles = 0

            if NUM_CTAS == 2:
                tile_stride: tl.constexpr = NUM_SM // NUM_CTAS
                if CLUSTER_DYNAMIC or LOCALITY:
                    accum_cnt_tile = 0
                    accum_cnt_pub = 1
                    if cluster_cta_rank == 0:
                        if CLUSTER_DYNAMIC:
                            first_tile = _claim_tile(counter_ptr, LOCALITY, die0_tiles, total_tiles)
                        else:
                            first_tile = _locality_first_tile(counter_ptr, die0_tiles, total_tiles,
                                                              NUM_SM // NUM_CTAS // 2)
                        _publish_cluster_tile(0, NUM_TILE_BUFFERS, cluster_tile_full_bars, cluster_tile_empty_bars,
                                              tile_id_smem, first_tile)
                    tile_idx = _read_cluster_tile(accum_cnt_tile, NUM_TILE_BUFFERS, cluster_tile_full_bars,
                                                  tile_id_smem)
                else:
                    tile_idx = tl.program_id(0) // NUM_CTAS
            else:
                accum_cnt_out = 0
                tile_idx = _producer_fetch_tile_idx_1cta(counter_ptr)

            # Full-domain load descriptors are built once per worker instead of
            # once per group; groups are addressed through coordinate offsets.
            # Rows or columns past a group's end read neighboring data that only
            # feeds output rows/columns clipped by the per-group C store.
            # x and its scales feed MMA operand A and w and its scales operand B;
            # SWAP_AB exchanges the operands. The host builds every descriptor.
            # Swapped tiles stream every weight once, so L2 needs no priority hints there.
            LOAD_EVICTION: tl.constexpr = "evict_last" if NUM_CTAS == 2 and not SWAP_AB else ""
            if SWAP_AB:
                a_desc, b_desc, a_scale_desc, b_scale_desc = w_desc, x_desc, w_scale_desc, x_scale_desc
                A_K_DIV: tl.constexpr = 2
                B_K_DIV: tl.constexpr = 1
            else:
                a_desc, b_desc, a_scale_desc, b_scale_desc = x_desc, w_desc, x_scale_desc, w_scale_desc
                A_K_DIV: tl.constexpr = 1
                B_K_DIV: tl.constexpr = 2

            while tile_idx < total_tiles:
                g = tl.sum((tile_ends <= tile_idx).to(tl.int32))
                m_size = _pick(split_sizes, g, G_PAD)
                tile_start = _pick(tile_ends - group_tiles, g, G_PAD)
                row_start = _pick(row_starts, g, G_PAD)
                num_m_tiles, num_n_tiles = _group_tile_grid(m_size, N, BLOCK_SIZE_M, BLOCK_SIZE_N, NUM_CTAS, SWAP_AB)
                num_k_tiles = tl.cdiv(K, BLOCK_SIZE_K)
                if CLUSTER_DYNAMIC:
                    if cluster_cta_rank == 0:
                        # Claim the next tile now so the atomic overlaps this tile's loads; a claim
                        # past the last tile ends every task's loop.
                        _publish_cluster_tile(accum_cnt_pub, NUM_TILE_BUFFERS, cluster_tile_full_bars,
                                              cluster_tile_empty_bars, tile_id_smem,
                                              _claim_tile(counter_ptr, LOCALITY, die0_tiles, total_tiles))
                    accum_cnt_pub += 1
                # Global blocked x scales pack 128-row atoms. The running
                # group prefix is validated before this truncating divide.
                if SWAP_AB:
                    a_row_base = g * N
                    b_row_base = row_start
                    a_scale_row_base = g * scale_n_chunks
                    b_scale_row_base = row_start // 128
                else:
                    a_row_base = row_start
                    b_row_base = g * N
                    a_scale_row_base = row_start // 128
                    b_scale_row_base = g * scale_n_chunks

                if NUM_CTAS == 1:
                    tile_buf = accum_cnt_out % NUM_TILE_BUFFERS
                    _producer_signal_tile_ready(
                        tile_id_smem,
                        tile_id_consumer_bars,
                        tile_buf,
                        tile_idx,
                    )
                cur_tile_idx = tile_idx - tile_start
                tile_m_idx, tile_n_idx = _tile_coords(cur_tile_idx, num_m_tiles, num_n_tiles, m_size, N, SWAP_AB)

                offs_am = (tile_m_idx * BLOCK_SIZE_M * NUM_CTAS + cluster_cta_rank * BLOCK_SIZE_M)
                offs_bn = (tile_n_idx * BLOCK_SIZE_N + cluster_cta_rank * BLOCK_N_PER_CTA)
                scale_m_idx = (tile_m_idx * REP_M * NUM_CTAS + cluster_cta_rank * REP_M)
                scale_n_idx = tile_n_idx * REP_N

                for kk in range(0, num_k_tiles):
                    smem_buf, smem_phase = _get_bufidx_phase(
                        accum_cnt_smem,
                        NUM_SMEM_BUFFERS,
                    )
                    tlx.barrier_wait(
                        smem_empty_bars[smem_buf],
                        smem_phase ^ 1,
                    )
                    if NUM_CTAS == 2:
                        tlx.barrier_expect_bytes(
                            smem_full_bars[smem_buf],
                            cooperative_smem_bytes,
                            pred=pred_cta0,
                        )
                    else:
                        tlx.barrier_expect_bytes(
                            smem_full_bars[smem_buf],
                            smem_bytes,
                        )
                    tlx.async_descriptor_load(
                        a_desc,
                        buffers_a[smem_buf],
                        [a_row_base + offs_am, kk * (BLOCK_SIZE_K // A_K_DIV)],
                        smem_full_bars[smem_buf],
                        eviction_policy=LOAD_EVICTION,
                        two_ctas=NUM_CTAS == 2,
                    )
                    tlx.async_descriptor_load(
                        b_desc,
                        buffers_b[smem_buf],
                        [b_row_base + offs_bn, kk * (BLOCK_SIZE_K // B_K_DIV)],
                        smem_full_bars[smem_buf],
                        eviction_policy=LOAD_EVICTION,
                        two_ctas=NUM_CTAS == 2,
                    )

                    scale_k_idx = kk * REP_K
                    tlx.async_descriptor_load(
                        a_scale_desc,
                        buffers_a_scale[smem_buf],
                        [
                            0,
                            a_scale_row_base + scale_m_idx,
                            scale_k_idx,
                            0,
                            0,
                        ],
                        smem_full_bars[smem_buf],
                        eviction_policy=LOAD_EVICTION,
                        two_ctas=NUM_CTAS == 2,
                    )
                    if NUM_CTAS == 2:
                        tlx.async_descriptor_load(
                            b_scale_desc,
                            buffers_b_scale[smem_buf],
                            [
                                0,
                                b_scale_row_base + scale_n_idx,
                                scale_k_idx,
                                0,
                                0,
                            ],
                            smem_full_bars[smem_buf],
                            pred=pred_cta0,
                            eviction_policy=LOAD_EVICTION,
                            multicast_targets=[0, 1],
                            two_ctas=True,
                        )
                    else:
                        tlx.async_descriptor_load(
                            b_scale_desc,
                            buffers_b_scale[smem_buf],
                            [
                                0,
                                b_scale_row_base + scale_n_idx,
                                scale_k_idx,
                                0,
                                0,
                            ],
                            smem_full_bars[smem_buf],
                        )
                    accum_cnt_smem += 1

                if NUM_CTAS == 2:
                    if CLUSTER_DYNAMIC:
                        accum_cnt_tile += 1
                        tile_idx = _read_cluster_tile(accum_cnt_tile, NUM_TILE_BUFFERS, cluster_tile_full_bars,
                                                      tile_id_smem)
                    elif LOCALITY:
                        tile_idx = _locality_next_tile(tile_idx, die0_tiles, total_tiles, NUM_SM // NUM_CTAS // 2)
                    else:
                        tile_idx += tile_stride
                else:
                    accum_cnt_out += 1
                    _producer_wait_tile_empty(
                        tile_id_producer_bars,
                        accum_cnt_out,
                        NUM_TILE_BUFFERS,
                    )
                    tile_idx = _producer_fetch_tile_idx_1cta(counter_ptr)
                if not SWAP_AB:
                    # Waiting for a group's last load before the next group's measured 1-3% faster
                    # with 512-row groups; swapped tiles change group every tile and run faster without it.
                    if (tile_idx >= tile_start + num_m_tiles * num_n_tiles) and ((NUM_CTAS == 1) or
                                                                                 (cluster_cta_rank == 0)):
                        smem_buf, smem_phase = _get_bufidx_phase(accum_cnt_smem - 1, NUM_SMEM_BUFFERS)
                        tlx.barrier_wait(smem_full_bars[smem_buf], smem_phase)
            if NUM_CTAS == 1:
                tile_buf = accum_cnt_out % NUM_TILE_BUFFERS
                _producer_wait_tile_empty(
                    tile_id_producer_bars,
                    accum_cnt_out,
                    NUM_TILE_BUFFERS,
                )
                _producer_signal_tile_ready(
                    tile_id_smem,
                    tile_id_consumer_bars,
                    tile_buf,
                    SENTINEL,
                )


# Natural weight scales swizzled to the blocked layout, keyed by id(w_scale):
# (weakref(w_scale), (version, data_ptr, g, n, k), w_scale_5d, event after the swizzle).
# Weights are reused across calls while activation scales change every call, so only the
# weight side is cached. An entry is dropped when its weight-scale tensor is freed. The
# key sees in-place updates through tensor ops; writes through ``.data`` or raw pointers do
# not bump the version, and inference tensors have no version, so callers that refit weight
# scales that way call ``clear_weight_scale_cache()``.
_W_SCALE_CACHE: dict[int, tuple] = {}

# Swizzled weight scales read by a captured CUDA graph. The graph keeps their addresses, so they
# stay alive even after their cache entry is replaced or cleared.
_GRAPH_W_SCALES: dict[int, torch.Tensor] = {}


def clear_weight_scale_cache():
    """Drop every cached weight-scale swizzle, e.g. after writing weight scales in place
    through ``.data`` or a raw pointer, or after updating an inference tensor."""
    _W_SCALE_CACHE.clear()


@triton.jit
def _swizzle_x_scale_kernel(src_ptr, dst_ptr, src_ld, k_chunks, WORDS: tl.constexpr):
    """Natural [GM, K / 32] E8M0 scales to the cuBLAS 128x4 blocked layout, in 32-bit words: the 4
    scales of natural (row, 4-column chunk c) form word (row % 32) * 4 + row % 128 // 32 of 128-word
    atom (row // 128, c). Rows are indexed by destination word, so the stores are contiguous."""
    src_ptr = src_ptr.to(tl.pointer_type(tl.int32))
    dst_ptr = dst_ptr.to(tl.pointer_type(tl.int32))
    d = tl.arange(0, 128)
    row = tl.program_id(0) * 128 + (d % 4) * 32 + d // 4
    c = tl.program_id(1) * WORDS + tl.arange(0, WORDS)
    mask = (c < k_chunks)[None, :]
    vals = tl.load(src_ptr + row[:, None].to(tl.int64) * src_ld + c[None, :], mask=mask)
    atom = (tl.program_id(0) * k_chunks + c).to(tl.int64)
    tl.store(dst_ptr + atom[None, :] * 128 + d[:, None], vals, mask=mask)


def _swizzle_x_scale(x_scale, gm, k):
    """``_swizzle_scale_to_5d`` for activation scales, as one pass instead of a torch permute that
    moves 4 bytes at a time (16 MB of scales took 70 us). GM and K are multiples of 128, so no
    padding is needed."""
    k_groups = k // VEC_SIZE
    if x_scale.ndim != 2 or x_scale.shape[0] < gm or x_scale.shape[1] < k_groups or x_scale.stride(1) != 1:
        raise ValueError("natural x_scale must be a row-major 2D tensor covering [GM, K // 32]")
    src = x_scale.view(torch.uint8)
    if src.stride(0) % 4 or src.data_ptr() % 4:
        src = src[:gm, :k_groups].contiguous()
    k_chunks = k_groups // 4
    dst = torch.empty((1, gm // 128, k_chunks, 2, 256), dtype=torch.uint8, device=x_scale.device)
    words = 32 if gm * k_chunks >= 1 << 21 else 16
    _swizzle_x_scale_kernel[(gm // 128, _cdiv(k_chunks, words))](src, dst, src.stride(0) // 4, k_chunks, WORDS=words)
    return dst


def _swizzle_w_scale(w_scale, g, n, k):
    """``prepare_scales`` for natural weight scales alone."""
    k_groups = k // VEC_SIZE
    if w_scale.numel() != g * n * k_groups:
        raise ValueError("natural w_scale must contain exactly G * N * (K // 32) scales")
    return _swizzle_scale_to_5d(w_scale, batch=g, rows=n, outer_chunks=_cdiv(n, 128), k_groups=k_groups,
                                k_chunks=_cdiv(k_groups, 4))


def _prepare_scales_cached(x_scale, w_scale, *, gm, g, n, k, sf_layout):
    """``prepare_scales``, swizzling natural weight scales once per tensor version.

    Under CUDA graph capture, a weight-scale swizzle cached by an eager call before capture is
    reused. Otherwise the swizzle is captured and runs on every replay.
    """
    if sf_layout != "natural":
        return prepare_scales(x_scale, w_scale, gm=gm, g=g, n=n, k=k, sf_layout=sf_layout)
    x_scale_5d = _swizzle_x_scale(x_scale, gm, k)
    # Inference tensors track no version; see the cache comment above.
    key = (None if w_scale.is_inference() else w_scale._version, w_scale.data_ptr(), g, n, k)
    cached = _W_SCALE_CACHE.get(id(w_scale))
    hit = cached is not None and cached[0]() is w_scale and cached[1] == key
    if torch.cuda.is_current_stream_capturing():
        # A captured stream can neither wait on nor query an event recorded outside the
        # capture; ``torch.cuda.graph`` synchronizes the device before capturing, so the
        # pre-capture swizzle has finished.
        if hit:
            _GRAPH_W_SCALES[id(cached[2])] = cached[2]
            return x_scale_5d, cached[2]
        return x_scale_5d, _swizzle_w_scale(w_scale, g, n, k)
    if hit:
        w_scale_5d, ready = cached[2], cached[3]
        # The swizzle may have run on another stream: order this stream after it, and keep the
        # allocator from reusing the buffer while this stream may still read it.
        stream = torch.cuda.current_stream()
        stream.wait_event(ready)
        w_scale_5d.record_stream(stream)
        return x_scale_5d, w_scale_5d
    w_scale_5d = _swizzle_w_scale(w_scale, g, n, k)
    ready = torch.cuda.Event()
    ready.record()
    if id(w_scale) not in _W_SCALE_CACHE:
        weakref.finalize(w_scale, _W_SCALE_CACHE.pop, id(w_scale), None)
    _W_SCALE_CACHE[id(w_scale)] = (weakref.ref(w_scale), key, w_scale_5d, ready)
    return x_scale_5d, w_scale_5d


@functools.cache
def _check_locality_ptxas(device: torch.device) -> None:
    major, minor = torch.cuda.get_device_capability(device)
    ptxas = get_ptxas(major * 10 + minor)
    if ptx_get_version(ptxas.version) < 95:
        raise ValueError(f"locality=True reads %locality_domain_id, which needs a PTX 9.5 ptxas (CUDA 13.5); "
                         f"{ptxas.path} supports PTX {ptx_get_version(ptxas.version) / 10}. Point "
                         "TRITON_PTXAS_PATH at a newer ptxas or pass locality=False.")


def _host_descriptors(x, w_2d, x_scale_5d, w_scale_5d, out, config, g):
    """TMA descriptors for x, w, their blocked scales and C, with the block shapes of the
    operands they feed under ``config`` (SWAP_AB exchanges MMA operands A and B). Building them
    on the host spares every CTA a tensormap write and fence at start."""
    block_n_per_cta = config["BLOCK_SIZE_N"] // config["NUM_CTAS"]
    rep_m = config["BLOCK_SIZE_M"] // 128
    rep_n = config["BLOCK_SIZE_N"] // 128
    rep_k = _cdiv(config["BLOCK_SIZE_K"] // _VEC_SIZE, 4)
    slice_n = config["BLOCK_SIZE_N"] // config["EPILOGUE_SUBTILE"]
    m_rows, n_rows = (block_n_per_cta, config["BLOCK_SIZE_M"]) if config["SWAP_AB"] else (config["BLOCK_SIZE_M"],
                                                                                          block_n_per_cta)
    m_rep, n_rep = (rep_n, rep_m) if config["SWAP_AB"] else (rep_m, rep_n)
    c_block = [slice_n, config["BLOCK_SIZE_M"]] if config["SWAP_AB"] else [config["BLOCK_SIZE_M"], slice_n]
    # The full-domain weight-scale descriptor views all groups' blocked scales as one tensor.
    w_scale_all = w_scale_5d.reshape(1, g * w_scale_5d.shape[1], *w_scale_5d.shape[2:])
    return (
        TensorDescriptor.from_tensor(x, [m_rows, config["BLOCK_SIZE_K"]]),
        TensorDescriptor.from_tensor(w_2d, [n_rows, config["BLOCK_SIZE_K"] // 2]),
        TensorDescriptor.from_tensor(x_scale_5d, [1, m_rep, rep_k, 2, 256]),
        TensorDescriptor.from_tensor(w_scale_all, [1, n_rep, rep_k, 2, 256]),
        TensorDescriptor.from_tensor(out, c_block),
    )


def grouped_gemm_a8w4(
    x: torch.Tensor,
    x_scale: torch.Tensor,
    w: torch.Tensor,
    w_scale: torch.Tensor,
    split_sizes: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
    num_sms: int | None = None,
    sf_layout: str = "natural",
    locality: bool = False,
) -> torch.Tensor:
    """Launch the forward-only SM107 grouped GEMM: E4M3 ``x`` times packed-E2M1 ``w``.

    ``w`` is ``[G, N, K // 2]`` or ``[G * N, K // 2]`` uint8, two E2M1 values per
    byte along K (low nibble first, as ``triton.tools.mxfp.MXFP4Tensor`` packs).
    Scales are E8M0 over 32 logical K values for both operands.

    Every ``split_sizes`` entry must be a non-negative multiple of 128 summing to
    ``GM``: callers pad each group's routed tokens. The sizes stay on the device,
    so the kernel checks them and a violation traps, which leaves the process's
    CUDA context unusable.

    With natural ``w_scale``, the swizzled weight scales are cached per tensor; see
    ``clear_weight_scale_cache``. To capture a CUDA graph, run one eager call first
    so that the capture reuses the cached swizzle instead of re-running it on every
    replay.

    ``locality=True`` states that groups ``[0, G // 2)`` of ``x``, ``w`` and ``out`` live on locality
    domain 0 and the rest on domain 1 (Rubin's two dies): 2-CTA clusters then compute the tiles of
    their own domain's groups first. With skewed routing the busier domain's excess tiles still go to
    the other domain's clusters. It needs a PTX 9.5 ptxas for ``%locality_domain_id`` (``ValueError``
    otherwise) and, except on the dynamic long-K path, an even cluster count; 1-CTA configs ignore it.
    """
    if x.ndim != 2 or w.ndim not in (2, 3) or split_sizes.ndim != 1:
        raise ValueError("expected rank-2 x, rank-2/rank-3 w, and rank-1 split_sizes")
    if x.dtype != torch.float8_e4m3fn or w.dtype != torch.uint8:
        raise ValueError("SM107 A8W4 grouped GEMM expects E4M3 x and packed-E2M1 uint8 w")
    if (x_scale.dtype != torch.float8_e8m0fnu or w_scale.dtype != torch.float8_e8m0fnu):
        raise ValueError("SM107 A8W4 grouped GEMM requires E8M0 scales")
    if split_sizes.dtype != torch.int32:
        raise ValueError("split_sizes must have dtype torch.int32")

    gm, k = x.shape
    g = split_sizes.shape[0]
    if w.ndim == 3:
        weight_groups, n, packed_k = w.shape
        if weight_groups != g:
            raise ValueError("w group count must match split_sizes")
        w_2d = w.view(weight_groups * n, packed_k)
    else:
        grouped_n, packed_k = w.shape
        if g == 0 or grouped_n % g != 0:
            raise ValueError("rank-2 w rows must be divisible by the group count")
        n = grouped_n // g
        w_2d = w.view(grouped_n, packed_k)

    if min(gm, g, n, k) <= 0 or 2 * packed_k != k:
        raise ValueError("grouped GEMM dimensions must be positive and K must match")
    if gm % 128 or k % 128:
        raise ValueError("GM and K must be divisible by 128")
    if n % 8:
        raise ValueError("N must be divisible by 8 for BF16 TMA output")

    tensors = (x, x_scale, w, w_scale, split_sizes)
    if not all(tensor.is_contiguous() for tensor in tensors):
        raise ValueError("x, scales, w, and split_sizes must be contiguous")
    if x.device.type != "cuda" or any(tensor.device != x.device for tensor in tensors[1:]):
        raise ValueError("all inputs must be on x's CUDA device")

    device = x.device
    with torch.cuda.device(device):
        if torch.cuda.get_device_capability(device)[0] != 10:
            raise ValueError("SM107 A8W4 grouped GEMM requires an SM10x device")
        if out is None:
            out = torch.empty((gm, n), device=device, dtype=torch.bfloat16)
        elif (out.shape != (gm, n) or out.dtype != torch.bfloat16 or out.device != device or not out.is_contiguous()):
            raise ValueError("out must be contiguous BF16 [GM, N] on x's device")

        x_scale_5d, w_scale_5d = _prepare_scales_cached(
            x_scale,
            w_scale,
            gm=gm,
            g=g,
            n=n,
            k=k,
            sf_layout=sf_layout,
        )
        launch_sms = (torch.cuda.get_device_properties(device).multi_processor_count if num_sms is None else num_sms)
        if launch_sms <= 0:
            raise ValueError("num_sms must be positive")

        # The MMA lowering packs E2M1 only on Rubin.
        packed_fp4 = torch.cuda.get_device_capability(device) == (10, 7)
        config = _select_config(gm=gm, g=g, n=n, k=k, launch_sms=launch_sms, packed_fp4=packed_fp4)
        num_ctas = config["NUM_CTAS"]
        locality = locality and num_ctas == 2 and g >= 2
        if locality:
            _check_locality_ptxas(device)
            # Static locality gives each domain half of the clusters; dynamic claims cover every tile.
            if not config["CLUSTER_DYNAMIC"] and launch_sms // 2 % 2:
                raise ValueError("static locality scheduling needs an even number of clusters")
        # The full-domain B-scale descriptor views all groups as one blocked
        # tensor, which requires the per-group scale blocks to be contiguous.
        if w_scale_5d.stride(0) != w_scale_5d[0].numel():
            raise ValueError("w_scale blocks must be contiguous across groups")

        if num_ctas == 1 or config["CLUSTER_DYNAMIC"] or locality:
            # The explicit zero is captured and replayed with the kernel, so every
            # CUDA graph replay starts dynamic dispatch from tile zero. With locality:
            # [claim counter per domain, static slot counter per domain].
            counter = torch.empty(4 if locality else 1, dtype=torch.int32, device=device)
            counter.zero_()
        else:
            # The static 2CTA specialization compiles out every counter access.
            counter = split_sizes

        x_desc, w_desc, x_scale_desc, w_scale_desc, c_desc = _host_descriptors(x, w_2d, x_scale_5d, w_scale_5d, out,
                                                                               config, g)
        _a8w4_grouped_gemm_kernel[(launch_sms, )](
            x_desc=x_desc,
            w_desc=w_desc,
            x_scale_desc=x_scale_desc,
            w_scale_desc=w_scale_desc,
            c_desc=c_desc,
            scale_n_chunks=w_scale_5d.shape[1],
            split_sizes_ptr=split_sizes,
            counter_ptr=counter,
            G=g,
            G_PAD=triton.next_power_of_2(g),
            M=gm,
            N=n,
            K=k,
            SENTINEL=_TILE_SENTINEL,
            NUM_SM=launch_sms,
            BLOCK_SIZE_M=config["BLOCK_SIZE_M"],
            BLOCK_SIZE_N=config["BLOCK_SIZE_N"],
            BLOCK_SIZE_K=config["BLOCK_SIZE_K"],
            NUM_DATA_BUFFERS=config["NUM_DATA_BUFFERS"],
            NUM_SCALE_BUFFERS=config["NUM_SCALE_BUFFERS"],
            NUM_TMEM_BUFFERS=config["NUM_TMEM_BUFFERS"],
            NUM_TILE_BUFFERS=config["NUM_TILE_BUFFERS"],
            EPILOGUE_SUBTILE=config["EPILOGUE_SUBTILE"],
            OVERLAP_ACC=config["OVERLAP_ACC"],
            NUM_CTAS=num_ctas,
            SWAP_AB=config["SWAP_AB"],
            CLUSTER_DYNAMIC=config["CLUSTER_DYNAMIC"],
            LOCALITY=locality,
            num_warps=_NUM_WARPS,
            num_stages=_NUM_STAGES,
            ctas_per_cga=(num_ctas, 1, 1) if num_ctas == 2 else None,
        )
    return out


__all__ = ["grouped_gemm_a8w4"]
