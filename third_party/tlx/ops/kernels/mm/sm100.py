"""Blackwell (sm100) GEMM -- the `tlx.ops.mm` implementation.

Promoted from `tutorials/blackwell_gemm_ws.py`, which is now frozen.

Autotune is applied lazily (`_tuned`) rather than as a module-scope decorator,
so the search space can vary per caller. The tutorial's explicit-config launch
branch is gone: its shape heuristic survives as a one-config space
(`heuristic_config`), so every caller goes through one launch body.
"""
import functools
import math

import torch
import triton
import triton.language as tl
import triton.language.extra.tlx as tlx
from triton.tools.tensor_descriptor import TensorDescriptor

from ..._autotune import refining_autotune, with_kwargs
from ..._invariance import BitwiseInvarianceSpec, gemm_fixed_split_k
from . import _sm100_core as _core
from . import sm100_gemv as _gemv
from . import sm100_skinny as _skinny

_FIXED_SPEC = BitwiseInvarianceSpec.dims("K")


# Cached SM count — never changes during program lifetime.
# Calling torch.cuda.get_device_properties() on every matmul() call
# adds measurable overhead that degrades benchmark throughput on fast kernels.
@functools.lru_cache(maxsize=1)
def _get_num_sms():
    return torch.cuda.get_device_properties("cuda").multi_processor_count


# The SPLIT_K values of the full autotune space.
_SPLIT_K_CHOICES = (1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 19, 24)


def wave_fill_split_k(mn_tiles, k_tiles, num_sms, min_split):
    """SPLIT_K >= min_split that best fills the last wave, keeping >= 4 K tiles per split.

    A larger split must fill >3% more of its last wave than the current pick.
    """
    best, best_fill = min_split, 0.0
    for sk in _SPLIT_K_CHOICES:
        if sk < min_split:
            continue
        if k_tiles // sk < 4:
            break
        # An empty last split deadlocks the kernel.
        if math.ceil(k_tiles / sk) * (sk - 1) >= k_tiles:
            continue
        ctas = mn_tiles * sk
        fill = ctas / (math.ceil(ctas / num_sms) * num_sms)
        if fill > best_fill * 1.03:
            best, best_fill = sk, fill
    return best


def get_heuristic_config(M, N, K, num_sms=148, *, invariance=None):
    """
    Select optimal GEMM config based on problem shape characteristics.

    The selection uses shape-characteristic rules (not exact shape matching):
    1. M/N ratio determines tile shape preference
    2. MN tiles vs SM count determines parallelization strategy (Split-K vs data-parallel)
    3. Arithmetic intensity determines pipeline depth

    Args:
        M, N, K: GEMM dimensions (A is MxK, B is KxN, C is MxN)
        num_sms: Number of SMs on the GPU (default 148 for B200)
        invariance: resolved BitwiseInvarianceSpec; a fixed schedule disables
            the M/N-dependent split-K branches so the reduction stays uniform.

    Returns:
        dict: Configuration parameters for the TLX GEMM kernel
    """
    fixed = gemm_fixed_split_k(invariance)
    MAX_SMEM = 232 * 1024  # 232KB shared memory limit
    MAX_TMEM = 256 * 1024  # 256KB tensor memory limit per SM

    # ==========================================================================
    # Shape-characteristic analysis
    # ==========================================================================
    mn_ratio = M / max(N, 1)
    is_tall_m = mn_ratio > 4  # M much larger than N
    is_tall_n = mn_ratio < 0.25  # N much larger than M

    # Estimate MN tiles with representative tile sizes
    # Use 256x128 for tall-M, 128x256 for tall-N, 256x256 for balanced
    if is_tall_m:
        ref_bm, ref_bn = 256, 128
    elif is_tall_n:
        ref_bm, ref_bn = 128, 256
    else:
        ref_bm, ref_bn = 256, 256

    num_tiles_m = math.ceil(M / ref_bm)
    num_tiles_n = math.ceil(N / ref_bn)
    num_mn_tiles = num_tiles_m * num_tiles_n

    is_gpu_saturated = num_mn_tiles >= num_sms
    is_undersaturated = num_mn_tiles < num_sms

    # ==========================================================================
    # Shape-characteristic config selection
    # ==========================================================================

    # Characteristic 1: Tall-M shapes benefit from 2-CTA B-tile sharing
    # When M >> N, adjacent M-tiles can share B via 2-CTA clusters
    # Use arithmetic intensity to select tile shape, and K size to select BLOCK_K
    if is_tall_m and is_gpu_saturated:
        arithmetic_intensity = K / max(min(M, N), 1)
        # For low arithmetic intensity (memory-bound), use narrower tiles with larger BLOCK_K
        if arithmetic_intensity <= 1.5:
            # Short K, N <= 768: 256-wide N tiles read A at most 3 times; take them when N pads with <= 25% waste.
            if 256 <= N <= 768 and K <= 512 and math.ceil(N / 256) * 256 <= 1.25 * N:
                return {
                    "BLOCK_SIZE_M": 256,
                    "BLOCK_SIZE_N": 256,
                    "BLOCK_SIZE_K": 64,
                    "GROUP_SIZE_M": select_group_size_m(M, N, 256, num_ctas=2),
                    "NUM_SMEM_BUFFERS": 4,
                    "NUM_TMEM_BUFFERS": 1,
                    "NUM_MMA_GROUPS": 2,
                    "EPILOGUE_SUBTILE": 4,
                    "NUM_CTAS": 2,
                    "SPLIT_K": 1,
                    "INTERLEAVE_EPILOGUE": 0,
                    "ctas_per_cga": (2, 1, 1),
                    "pre_hook": matmul_tma_set_block_size_hook,
                }
            return {
                "BLOCK_SIZE_M": 256,
                "BLOCK_SIZE_N": 128,
                "BLOCK_SIZE_K": 128,
                "GROUP_SIZE_M": select_group_size_m(M, N, 256, num_ctas=2),
                "NUM_SMEM_BUFFERS": 2,
                "NUM_TMEM_BUFFERS": 2,
                "NUM_MMA_GROUPS": 2,
                "EPILOGUE_SUBTILE": 1,
                "NUM_CTAS": 2,
                "SPLIT_K": 1,
                "INTERLEAVE_EPILOGUE": 1,
                "ctas_per_cga": (2, 1, 1),
                "pre_hook": matmul_tma_set_block_size_hook,
            }
        else:
            # High arithmetic intensity: use wider tiles
            # For large K, use BLOCK_K=128 to reduce K-iterations
            # For smaller K, use BLOCK_K=64 with more SMEM buffers
            if K > N * 2:
                return {
                    "BLOCK_SIZE_M": 256,
                    "BLOCK_SIZE_N": 256,
                    "BLOCK_SIZE_K": 128,
                    "GROUP_SIZE_M": select_group_size_m(M, N, 256, num_ctas=2),
                    "NUM_SMEM_BUFFERS": 2,
                    "NUM_TMEM_BUFFERS": 1,
                    "NUM_MMA_GROUPS": 2,
                    "EPILOGUE_SUBTILE": 4,
                    "NUM_CTAS": 2,
                    "SPLIT_K": 1,
                    "INTERLEAVE_EPILOGUE": 0,
                    "ctas_per_cga": (2, 1, 1),
                    "pre_hook": matmul_tma_set_block_size_hook,
                }
            else:
                return {
                    "BLOCK_SIZE_M": 256,
                    "BLOCK_SIZE_N": 256,
                    "BLOCK_SIZE_K": 64,
                    "GROUP_SIZE_M": select_group_size_m(M, N, 256, num_ctas=2),
                    "NUM_SMEM_BUFFERS": 4,
                    "NUM_TMEM_BUFFERS": 1,
                    "NUM_MMA_GROUPS": 2,
                    "EPILOGUE_SUBTILE": 4,
                    "NUM_CTAS": 2,
                    "SPLIT_K": 1,
                    "INTERLEAVE_EPILOGUE": 1,
                    "ctas_per_cga": (2, 1, 1),
                    "pre_hook": matmul_tma_set_block_size_hook,
                }

    split_k_fills_no_sms = False

    # Characteristic 2: Undersaturated GPU needs Split-K for parallelism
    if is_undersaturated and fixed is None:
        # Use MN product to determine tile size - larger MN benefits from wider tiles
        mn_product = M * N
        is_large_output = mn_product >= 1_000_000  # ~1M elements in output

        is_small_m = not is_large_output and M <= 96
        if is_large_output:
            block_m, block_n, block_k = 256, 128, 64
        elif is_small_m:
            block_m, block_n, block_k = 64, 64, 128
        else:
            block_m, block_n, block_k = 128, 64, 128
        k_tiles = math.ceil(K / block_k)

        split_k = 1
        # Prefer lower Split-K values that still provide enough parallelism
        for sk in [4, 2, 8]:
            if k_tiles >= sk and k_tiles // sk >= 4:
                split_k = sk
                break
        if not is_large_output and split_k > 1:
            # A small output leaves most SMs idle at SPLIT_K <= 8; split K until the CTAs fill the last wave.
            split_k = wave_fill_split_k(math.ceil(M / block_m) * math.ceil(N / block_n), k_tiles, num_sms, split_k)
        # 256x128 tiles can fill the GPU where 256x256 tiles do not. Splitting K
        # then adds a pass over fp32 partials without occupying idle SMs.
        split_k_fills_no_sms = (split_k > 1 and is_large_output
                                and math.ceil(M / block_m) * math.ceil(N / block_n) >= num_sms)
        if split_k > 1 and not split_k_fills_no_sms:
            if is_large_output:
                # Larger output: wider tiles, more epilogue subtiling, fewer TMEM buffers
                return {
                    "BLOCK_SIZE_M": block_m,
                    "BLOCK_SIZE_N": block_n,
                    "BLOCK_SIZE_K": block_k,
                    "GROUP_SIZE_M": select_group_size_m(M, N, block_m),
                    "NUM_SMEM_BUFFERS": 4,
                    "NUM_TMEM_BUFFERS": 2,
                    "NUM_MMA_GROUPS": 2,
                    "EPILOGUE_SUBTILE": 8,
                    "NUM_CTAS": 1,
                    "SPLIT_K": split_k,
                    "INTERLEAVE_EPILOGUE": 1,
                    "ctas_per_cga": None,
                    "pre_hook": matmul_tma_set_block_size_hook,
                }
            else:
                # Smaller output: narrower tiles
                return {
                    "BLOCK_SIZE_M": block_m,
                    "BLOCK_SIZE_N": block_n,
                    "BLOCK_SIZE_K": block_k,
                    "GROUP_SIZE_M": select_group_size_m(M, N, block_m),
                    "NUM_SMEM_BUFFERS": 6 if is_small_m else 4,
                    "NUM_TMEM_BUFFERS": 3,
                    "NUM_MMA_GROUPS": 1 if is_small_m else 2,
                    "EPILOGUE_SUBTILE": 1,
                    "NUM_CTAS": 1,
                    "SPLIT_K": split_k,
                    "INTERLEAVE_EPILOGUE": 0 if is_small_m else 1,
                    "ctas_per_cga": None,
                    "pre_hook": matmul_tma_set_block_size_hook,
                }

    # Characteristic 3: GPU-saturated shapes use wide tiles for data reuse
    if is_gpu_saturated or split_k_fills_no_sms:
        return {
            "BLOCK_SIZE_M": 256,
            "BLOCK_SIZE_N": 256,
            "BLOCK_SIZE_K": 64,
            "GROUP_SIZE_M": select_group_size_m(M, N, 256),
            "NUM_SMEM_BUFFERS": 3,
            "NUM_TMEM_BUFFERS": 1,
            "NUM_MMA_GROUPS": 2,
            "EPILOGUE_SUBTILE": 4,
            "NUM_CTAS": 1,
            "SPLIT_K": 1,
            "INTERLEAVE_EPILOGUE": 1,
            "ctas_per_cga": None,
            "pre_hook": matmul_tma_set_block_size_hook,
        }

    # ==========================================================================
    # Fallback: General wave efficiency heuristic for remaining shapes
    # ==========================================================================

    # Candidate configs: (BLOCK_M, BLOCK_N, BLOCK_K, NUM_CTAS, NUM_SMEM_BUFFERS, NUM_TMEM_BUFFERS, NUM_MMA_GROUPS, EPILOGUE_SUBTILE)
    # Based on autotuning results - best configs use BLOCK_K=128, 2-CTA clusters, and balanced buffers
    candidates = [
        # Best config for tall-M shapes (3159809, 384, 384) - prioritize before square config
        (256, 128, 128, 2, 2, 2, 2, 1),  # Best for (3159809, 384, 384)
        # Best config for large square matrices (8192x8192x8192)
        (256, 256, 64, 1, 3, 1, 2, 4),  # Best for 8192x8192x8192
        # Best config for large-K shapes (1024, 256, 16384) - needs Split-K
        (128, 64, 128, 1, 4, 3, 2, 1),  # Best for (1024, 256, 16384) with Split-K
        # 2-CTA configs with BLOCK_K=128 (best performing from autotuning)
        (256, 128, 64, 2, 5, 2, 2, 4),  # Best for (1152, 1024, 213120)
        (128, 256, 64, 2, 4, 2, 1, 2),  # Good general config
        (256, 64, 128, 2, 5, 2, 2, 4),  # Best for skinny-N shapes
        (128, 64, 128, 2, 5, 2, 2, 1),  # Best for (1152, 1024, 12800)
        # 1-CTA configs
        (256, 64, 128, 1, 5, 2, 2, 8),  # Good for skinny-N
        (128, 256, 64, 1, 3, 2, 1, 2),  # Wide tiles
        (128, 128, 64, 1, 4, 2, 1, 2),  # Square tiles
        (256, 128, 64, 1, 3, 1, 2, 2),  # Tall tiles
        (128, 64, 64, 1, 5, 2, 1, 1),  # Small tiles for small problems
        (64, 128, 64, 1, 5, 2, 1, 1),  # Small tiles, wide
        (64, 64, 64, 1, 6, 2, 1, 1),  # Smallest tiles
    ]

    def estimate_smem(bm, bn, bk, num_ctas, num_smem_buffers, num_mma_groups, epilogue_subtile, split_k=1):
        """Estimate shared memory usage for a config."""
        smem_a = bm * bk * 2 * num_smem_buffers
        smem_b = bk * (bn // num_ctas) * 2 * num_smem_buffers
        epilogue_elem_bytes = 4 if split_k > 1 else 2
        num_epilogue_buffers = max(num_mma_groups, 2)
        block_m_split = bm // num_mma_groups
        smem_epilog = (block_m_split * (bn // epilogue_subtile) * epilogue_elem_bytes * num_epilogue_buffers)
        smem_barriers = num_smem_buffers * num_mma_groups * 8 * (2 if num_ctas == 2 else 1)
        return smem_a + smem_b + smem_epilog + smem_barriers

    def estimate_tmem(bm, bn, num_tmem_buffers):
        """Estimate tensor memory usage for a config."""
        # TMEM stores accumulator: BLOCK_M * BLOCK_N * sizeof(float) * num_buffers
        return bm * bn * 4 * num_tmem_buffers

    def compute_wave_score(bm, bn, num_ctas, split_k=1):
        """
        Compute wave efficiency score (lower is better).
        Score = fraction of SMs idle in the last wave.
        """
        ctas_m = (M + bm - 1) // bm
        ctas_n = (N + bn - 1) // bn
        # Round up ctas_m to multiple of num_ctas for cluster alignment
        ctas_m = ((ctas_m + num_ctas - 1) // num_ctas) * num_ctas
        total_ctas = ctas_m * ctas_n * split_k

        if total_ctas == 0:
            return float("inf"), 0, 0

        waves = (total_ctas + num_sms - 1) // num_sms
        fractional_waves = total_ctas / num_sms
        score = waves - fractional_waves  # 0 = perfect, 1 = worst
        return score, total_ctas, waves

    best_config = None
    best_score = float("inf")
    best_waves = float("inf")

    for bm, bn, bk, num_ctas, num_smem_buffers, num_tmem_buffers, num_mma_groups, epilogue_subtile in candidates:
        # Skip if SMEM exceeds limit
        smem = estimate_smem(bm, bn, bk, num_ctas, num_smem_buffers, num_mma_groups, epilogue_subtile)
        if smem > MAX_SMEM:
            continue

        # Skip if TMEM exceeds limit
        tmem = estimate_tmem(bm, bn, num_tmem_buffers)
        if tmem > MAX_TMEM:
            continue

        # Skip if MMA group size is invalid (must be <= 128 for hardware)
        if bm // num_mma_groups > 128:
            continue

        # Skip if tiles are larger than the problem
        if bm > M * 2 or bn > N * 2:
            continue

        # Compute wave efficiency
        score, total_ctas, waves = compute_wave_score(bm, bn, num_ctas)

        # Consider split-K only when MN tiles don't saturate GPU
        # Logic adapted from preprocess_configs
        split_k = 1
        num_tiles_m = math.ceil(M / bm)
        num_tiles_n = math.ceil(N / bn)
        num_mn_tiles = num_tiles_m * num_tiles_n

        if num_mn_tiles < num_sms and fixed is None:
            k_tiles = math.ceil(K / bk)
            # Try split-K values (higher first), each split must have enough K tiles
            for sk in [8, 4, 2]:
                if k_tiles >= sk and k_tiles // sk >= 4:
                    sk_score, sk_ctas, sk_waves = compute_wave_score(bm, bn, num_ctas, sk)
                    if sk_score < score or (sk_score == score and sk_ctas > total_ctas):
                        score, total_ctas, waves, split_k = sk_score, sk_ctas, sk_waves, sk
                    break  # Use the first valid split-K

        if split_k > 1:
            smem = estimate_smem(
                bm,
                bn,
                bk,
                num_ctas,
                num_smem_buffers,
                num_mma_groups,
                epilogue_subtile,
                split_k,
            )
            if smem > MAX_SMEM:
                split_k = 1
                score, total_ctas, waves = compute_wave_score(bm, bn, num_ctas)

        # Selection criteria:
        # 1. Prefer lower wave inefficiency score
        # 2. With same score, prefer fewer waves (less overhead)
        # 3. With same waves, prefer larger tiles (less total overhead)
        # 4. Prefer multi-CTA configs for better B-tile sharing
        score_slack = 0.1
        adjusted_score = score

        if (adjusted_score < best_score - score_slack
                or (adjusted_score < best_score + score_slack and waves < best_waves)
                or (adjusted_score < best_score + score_slack and waves == best_waves and num_ctas > 1)):
            best_score = adjusted_score
            best_waves = waves
            best_config = {
                "BLOCK_SIZE_M": bm,
                "BLOCK_SIZE_N": bn,
                "BLOCK_SIZE_K": bk,
                "GROUP_SIZE_M": select_group_size_m(M, N, bm, num_ctas),
                "NUM_SMEM_BUFFERS": num_smem_buffers,
                "NUM_TMEM_BUFFERS": num_tmem_buffers,
                "NUM_MMA_GROUPS": num_mma_groups,
                "EPILOGUE_SUBTILE": epilogue_subtile,
                "NUM_CTAS": num_ctas,
                "SPLIT_K": split_k,
                "INTERLEAVE_EPILOGUE": 0,
                "ctas_per_cga": (num_ctas, 1, 1) if num_ctas > 1 else None,
                "pre_hook": matmul_tma_set_block_size_hook,
            }

    return best_config


def select_group_size_m(M, N, block_m, num_ctas=1):
    """
    Select GROUP_SIZE_M based on the golden rule for tile scheduling.

    GROUP_SIZE_M controls how tiles are traversed:
    - GROUP_SIZE_M = 1: Column-major (sweep M first), reuses B tiles
    - GROUP_SIZE_M = large: Row-major (sweep N first), reuses A tiles

    Golden rule:
    - When M >> N: Use small GROUP_SIZE_M to reuse B (smaller dimension)
    - When N >> M: Use large GROUP_SIZE_M to reuse A (smaller dimension)
    - When M ~ N: Use moderate GROUP_SIZE_M for L2 locality
    """
    num_m_tiles = (M + block_m - 1) // block_m
    # The scheduler pads M tiles to whole clusters, so this is the effective
    # grid size that GROUP_SIZE_M must not exceed.
    num_m_tiles = (num_m_tiles + num_ctas - 1) // num_ctas * num_ctas
    ratio = M / max(N, 1)

    if ratio > 10:
        # M >> N: sweep M, reuse B. A cluster must stay inside one group.
        group_size = 1
    elif ratio < 0.1:
        # N >> M: sweep N, reuse A
        group_size = min(64, num_m_tiles)
    else:
        # Balanced: moderate group size for L2 locality
        group_size = min(8, num_m_tiles)
    return max(num_ctas, math.ceil(group_size / num_ctas) * num_ctas)


def get_cuda_autotune_config():
    return [
        triton.Config(
            {
                "BLOCK_SIZE_M": BM,
                "BLOCK_SIZE_N": BN,
                "BLOCK_SIZE_K": BK,
                "GROUP_SIZE_M": g,
                "NUM_SMEM_BUFFERS": s,
                "NUM_TMEM_BUFFERS": t,
                "NUM_MMA_GROUPS": m,
                "EPILOGUE_SUBTILE": subtile,
                "NUM_CTAS": num_ctas,
                "SPLIT_K": split_k,
                "INTERLEAVE_EPILOGUE": interleave,
                "USE_WARP_BARRIER": uwb,
            },
            num_warps=4,
            num_stages=1,
            pre_hook=matmul_tma_set_block_size_hook,
            ctas_per_cga=(num_ctas, 1, 1) if num_ctas > 1 else None,
        )
        for BM in [64, 128, 256]
        # A non-power-of-two BN is split into power-of-two MMAs (see _n_piece);
        # pruning keeps it only where it cuts N padding.
        for BN in [64, 96, 128, 160, 192, 208, 224, 256]
        for BK in [64, 128]
        for s in [2, 3, 4, 5, 6, 7, 8]
        for t in [1, 2, 3]
        for m in [1, 2]
        for subtile in [1, 2, 4, 8]
        for num_ctas in [1, 2]
        for split_k in [1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 19, 24]  # pruning selects one optimal SPLIT_K per tile group
        for interleave in [0, 1]
        for g in [1, 2, 4, 8, 16, 64]
        for uwb in [False, True]
        if BN & (BN - 1) == 0 or not interleave
    ]


@triton.constexpr_function
def _drains_tmem(num_tmem_buffers, interleave_epilogue, block_m_split, block_n_tile, out_bytes):
    """Whether the epilogue reads a whole MMA group into registers before releasing its TMEM. With a single TMEM
    buffer the next tile's MMAs wait for that release; the converted group must fit in 128 registers per thread of the
    4-warp epilogue."""
    return num_tmem_buffers == 1 and not interleave_epilogue and block_m_split * block_n_tile * out_bytes <= 65536


@triton.constexpr_function
def _store_split(drains_tmem, block_m_split, slice_n, elem_bytes):
    """Row blocks per epilogue TMA store. Once the epilogue releases TMEM early, the MMAs run back to back and a
    16 KB store holds the TMA unit long enough to delay the producer's next loads behind it, so stores are split into
    blocks of at most 4 KB (or 32 rows)."""
    split = 1
    if drains_tmem:
        while block_m_split // split > 32 and block_m_split * slice_n * elem_bytes // split > 4096:
            split *= 2
    return split


@triton.constexpr_function
def _n_piece(n, i):
    """i-th power-of-two piece of a tile N, largest first (0 past the last).

    TLX buffers and MMAs need power-of-two N, so a tile of any N is split
    into its binary pieces, e.g. 208 -> 128, 64, 16.
    """
    pieces = []
    while n:
        pieces.append(1 << (n.bit_length() - 1))
        n -= pieces[-1]
    return pieces[i] if i < len(pieces) else 0


def _padded_num_pid_m(M, BLOCK_SIZE_M, NUM_CTAS):
    return -((-M) // BLOCK_SIZE_M // NUM_CTAS) * NUM_CTAS


def _workspace_rows_per_split(M, BLOCK_SIZE_M, NUM_CTAS):
    return _padded_num_pid_m(M, BLOCK_SIZE_M, NUM_CTAS) * BLOCK_SIZE_M


def matmul_tma_set_block_size_hook(nargs):
    BLOCK_M = nargs["BLOCK_SIZE_M"]
    BLOCK_N = nargs["BLOCK_SIZE_N"]
    BLOCK_K = nargs["BLOCK_SIZE_K"]
    NUM_MMA_GROUPS = nargs.get("NUM_MMA_GROUPS", 1)
    BLOCK_M_SPLIT = BLOCK_M // NUM_MMA_GROUPS
    NUM_CTAS = nargs.get("NUM_CTAS", 1)
    N0, N1, N2 = (_n_piece(BLOCK_N, i) for i in range(3))
    # For column-major inputs, TMA descriptor block shape matches the transposed view
    if nargs.get("A_ROW_MAJOR", True):
        nargs["a_desc"].block_shape = [BLOCK_M_SPLIT, BLOCK_K]
    else:
        nargs["a_desc"].block_shape = [BLOCK_K, BLOCK_M_SPLIT]
    # One B descriptor per power-of-two N piece, NUM_CTAS-split; an unused
    # piece's descriptor is never read, so give it the main piece's box.
    for piece, desc_name in ((N0, "b_desc"), (N1, "b_tail_desc"), (N2, "b_tail2_desc")):
        if nargs.get(desc_name) is None:
            continue
        per_cta = (piece or N0) // NUM_CTAS
        if nargs.get("B_ROW_MAJOR", True):
            nargs[desc_name].block_shape = [BLOCK_K, per_cta]
        else:
            nargs[desc_name].block_shape = [per_cta, BLOCK_K]
    EPILOGUE_SUBTILE = nargs.get("EPILOGUE_SUBTILE", 1)
    slice_n = N0 // EPILOGUE_SUBTILE
    num_tmem_buffers = nargs.get("NUM_TMEM_BUFFERS", 1)
    interleave = nargs.get("INTERLEAVE_EPILOGUE", 0)
    c_bytes = nargs["c_desc"].base.element_size()
    c_split = _store_split(_drains_tmem(num_tmem_buffers, interleave, BLOCK_M_SPLIT, BLOCK_N, c_bytes), BLOCK_M_SPLIT,
                           slice_n, c_bytes)
    nargs["c_desc"].block_shape = [BLOCK_M_SPLIT // c_split, slice_n]
    SPLIT_K = nargs.get("SPLIT_K", 1)
    if SPLIT_K > 1:
        M = nargs["M"]
        N = nargs["N"]
        rows = SPLIT_K * _workspace_rows_per_split(M, BLOCK_M, NUM_CTAS)
        # Keep split partials in fp32 and cast only after reduction. Rounding
        # every partial to the output dtype amplifies cancellation error.
        workspace = torch.empty((rows, N), device=nargs["c_desc"].base.device, dtype=torch.float32)
        nargs["workspace_desc"].base = workspace
        nargs["workspace_desc"].shape = list(workspace.shape)
    else:
        nargs["workspace_desc"].base = nargs["c_desc"].base
        nargs["workspace_desc"].shape = list(nargs["c_desc"].base.shape)
    ws_bytes = nargs["workspace_desc"].base.element_size()
    ws_split = _store_split(_drains_tmem(num_tmem_buffers, interleave, BLOCK_M_SPLIT, BLOCK_N, ws_bytes), BLOCK_M_SPLIT,
                            slice_n, ws_bytes)
    nargs["workspace_desc"].block_shape = [BLOCK_M_SPLIT // ws_split, slice_n]


def preprocess_configs(configs, named_args, **kwargs):
    # Blackwell B200A resource limits
    NUM_SMS = _get_num_sms()
    MAX_SHARED_MEMORY = 232 * 1024  # bytes (232KB)
    MAX_TENSOR_MEMORY = 256 * 1024  # bytes (256KB TMEM per SM)

    MBARRIER_SIZE = 8  # bytes

    M = named_args["M"]
    N = named_args["N"]
    K = named_args["K"]

    pruned_configs = []
    for conf in configs:
        BLOCK_M = conf.kwargs["BLOCK_SIZE_M"]
        BLOCK_N = conf.kwargs["BLOCK_SIZE_N"]
        BLOCK_K = conf.kwargs["BLOCK_SIZE_K"]
        NUM_SMEM_BUFFERS = conf.kwargs["NUM_SMEM_BUFFERS"]
        NUM_TMEM_BUFFERS = conf.kwargs["NUM_TMEM_BUFFERS"]
        NUM_CTAS = conf.kwargs["NUM_CTAS"]
        NUM_MMA_GROUPS = conf.kwargs["NUM_MMA_GROUPS"]
        SPLIT_K = conf.kwargs.get("SPLIT_K", 1)
        EPILOGUE_SUBTILE = conf.kwargs["EPILOGUE_SUBTILE"]
        INTERLEAVE_EPILOGUE = conf.kwargs.get("INTERLEAVE_EPILOGUE", 0)
        GROUP_SIZE_M = conf.kwargs["GROUP_SIZE_M"]
        # A non-power-of-two BLOCK_N runs as power-of-two pieces (_n_piece).
        N0 = _n_piece(BLOCK_N, 0)
        if BLOCK_N != N0:
            pieces = [_n_piece(BLOCK_N, i) for i in range(4)]
            # At most three pieces, each splitting evenly over the CTA pair
            # into multiples of 8 rows, stored in whole epilogue slices; the
            # interleaved epilogue is power-of-two only.
            if (pieces[3] or pieces[2] and pieces[2] < 8 * NUM_CTAS or pieces[1] < 8 * NUM_CTAS or INTERLEAVE_EPILOGUE
                    or any(p % (N0 // EPILOGUE_SUBTILE) for p in pieces)):
                continue
            # Only keep a non-power-of-two N when it cuts N padding.
            if math.ceil(N / BLOCK_N) * BLOCK_N >= math.ceil(N / N0) * N0:
                continue

        # Filter out invalid config that causes wrong hardware MMA
        if BLOCK_M // NUM_MMA_GROUPS > 128:
            continue
        # Pair-CTA MMA doesn't work with M=64 per MMA group
        if NUM_CTAS == 2 and BLOCK_M // NUM_MMA_GROUPS == 64:
            continue
        # GROUP_SIZE_M must be a multiple of NUM_CTAS so that consecutive
        # tile_ids (assigned to paired CTAs in a cluster) always map to the
        # same pid_n. Otherwise, at group boundaries a CTA pair can straddle
        # two different pid_n values, breaking 2-CTA B-tile sharing.
        if GROUP_SIZE_M % NUM_CTAS != 0:
            continue

        # EPILOGUE_SUBTILE must evenly divide the main N piece
        if N0 % EPILOGUE_SUBTILE != 0:
            continue

        # Interleaved epilogue requires NUM_MMA_GROUPS == 2
        if INTERLEAVE_EPILOGUE and NUM_MMA_GROUPS != 2:
            continue

        # Blackwell MMA requires BLOCK_M_SPLIT >= 64
        if BLOCK_M // NUM_MMA_GROUPS < 64:
            continue

        num_tiles_m = math.ceil(M / BLOCK_M)
        num_tiles_n = math.ceil(N / BLOCK_N)
        num_mn_tiles = num_tiles_m * num_tiles_n

        # BM=64 tiles help unsaturated shapes by providing more spatial tiles.
        # Skip them when the shape is already GPU-saturated with 128-tiles.
        if BLOCK_M == 64 and math.ceil(M / 128) * math.ceil(N / 128) >= NUM_SMS:
            continue

        # --- Split-K gating: only allow SPLIT_K > 1 for small shapes ---
        # Split-K helps when MN tiles are too few to saturate the GPU.
        # For large shapes with plenty of MN tiles, SPLIT_K=1 is better
        # since it avoids the atomic reduction overhead.
        if SPLIT_K > 1:
            if num_mn_tiles >= NUM_SMS:
                continue
            k_tiles = math.ceil(K / BLOCK_K)
            if k_tiles < SPLIT_K:
                continue
            # Reject SK values where cdiv overallocation leaves the last split empty
            # (causes deadlock: producer loop is empty but MMA consumer waits on barrier)
            k_tiles_per_split = math.ceil(k_tiles / SPLIT_K)
            if k_tiles_per_split * (SPLIT_K - 1) >= k_tiles:
                continue
            # Each split must have enough K tiles to be worthwhile
            if k_tiles // SPLIT_K < 4:
                continue

        # --- Shared Memory estimation ---
        smem_a = BLOCK_M * BLOCK_K * 2 * NUM_SMEM_BUFFERS
        smem_b_size = BLOCK_N // NUM_CTAS
        smem_b = BLOCK_K * smem_b_size * 2 * NUM_SMEM_BUFFERS
        epilogue_elem_bytes = 4 if SPLIT_K > 1 else 2
        num_epilogue_buffers = max(NUM_MMA_GROUPS, 2)
        block_m_split = BLOCK_M // NUM_MMA_GROUPS
        smem_epilog = (block_m_split * (N0 // EPILOGUE_SUBTILE) * epilogue_elem_bytes * num_epilogue_buffers)
        smem_barriers = NUM_SMEM_BUFFERS * NUM_MMA_GROUPS * MBARRIER_SIZE
        if NUM_CTAS == 2:
            smem_barriers += NUM_SMEM_BUFFERS * NUM_MMA_GROUPS * MBARRIER_SIZE
        smem_barriers += NUM_TMEM_BUFFERS

        total_smem = smem_a + smem_b + smem_epilog + smem_barriers
        if total_smem > MAX_SHARED_MEMORY:
            continue

        # --- Tensor Memory (TMEM) estimation ---
        total_tmem = BLOCK_M * BLOCK_N * 4 * NUM_TMEM_BUFFERS
        if total_tmem > MAX_TENSOR_MEMORY:
            continue

        pruned_configs.append(conf)

    # Two-level SPLIT_K filter (per tile-size group):
    #   1. Minimize wave count (fewer waves = less wall-clock time).
    #   2. Within the same wave count, maximize SPLIT_K (more K-parallelism
    #      across SMs). E.g. with 148 SMs and 40 base tiles: SPLIT_K=3
    #      gives 120 tiles (120 SMs active, each does K/3 work) vs SPLIT_K=1
    #      giving 40 tiles (40 SMs active, each does K/1 work) — both 1 wave,
    #      but SPLIT_K=3 is faster because work is spread across more SMs.
    # Applied per (BM, BN, BK) group because different tile sizes have
    # vastly different compute characteristics.
    # Note: for saturated shapes, SPLIT_K>1 configs are already pruned by
    # the base_tiles >= NUM_SMS gate above, so only SPLIT_K=1 survives.
    if pruned_configs:

        def _total_tiles(c):
            return (math.ceil(M / c.kwargs["BLOCK_SIZE_M"]) * math.ceil(N / c.kwargs["BLOCK_SIZE_N"]) *
                    c.kwargs.get("SPLIT_K", 1))

        def _num_waves(c):
            return math.ceil(_total_tiles(c) / NUM_SMS)

        def _tile_key(c):
            return (c.kwargs["BLOCK_SIZE_M"], c.kwargs["BLOCK_SIZE_N"], c.kwargs["BLOCK_SIZE_K"])

        # Group by tile size
        tile_groups = {}
        for c in pruned_configs:
            tile_groups.setdefault(_tile_key(c), []).append(c)

        result = []
        for group_configs in tile_groups.values():
            min_waves = min(_num_waves(c) for c in group_configs)
            best = [c for c in group_configs if _num_waves(c) == min_waves]
            max_sk = max(c.kwargs.get("SPLIT_K", 1) for c in best)
            best = [c for c in best if c.kwargs.get("SPLIT_K", 1) == max_sk]
            result.extend(best)

        pruned_configs = result

    # --- Golden Rule: sweep the large dimension, fix the small one ---
    # A[M,K] changes with M; B[K,N] changes with N.
    # GROUP_SIZE_M controls how many M-tiles are grouped before advancing N.
    #   GROUP_SIZE_M = 1  → sweep M first (column-major), B (small-N side) reused
    #   GROUP_SIZE_M = large → sweep N first (row-major), A (small-M side) reused
    # When M >> N: prefer small GROUP_SIZE_M (sweep M, fix B for reuse)
    # When N >> M: prefer large GROUP_SIZE_M (sweep N, fix A for reuse)
    if pruned_configs:
        IMBALANCE_THRESHOLD = 10  # ratio at which we enforce the rule
        if M > N * IMBALANCE_THRESHOLD:
            # M >> N: keep the smallest GROUP_SIZE_M to sweep M. 2-CTA requires
            # GROUP_SIZE_M to be a multiple of NUM_CTAS (see the pairing gate
            # above), so its smallest valid value is NUM_CTAS (2), not 1 —
            # forcing 1 here would silently prune every 2-CTA config.
            pruned_configs = [c for c in pruned_configs if c.kwargs["GROUP_SIZE_M"] == c.kwargs["NUM_CTAS"]]
        elif N > M * IMBALANCE_THRESHOLD:
            # N >> M: keep only large GROUP_SIZE_M to sweep N
            pruned_configs = [c for c in pruned_configs if c.kwargs["GROUP_SIZE_M"] >= 32]
        else:
            # Balanced M ≈ N: keep moderate GROUP_SIZE_M for L2 locality; which
            # one wins depends on the shape (8192 x 2048 x 8354 prefers 4,
            # 8192 x 4096 x 8354 prefers 16).
            pruned_configs = [c for c in pruned_configs if c.kwargs["GROUP_SIZE_M"] in (4, 8, 16)]

    # Pareto-optimal filtering on (NUM_SMEM_BUFFERS, NUM_TMEM_BUFFERS,
    # NUM_MMA_GROUPS): these are independent resource dimensions where more
    # buffers / groups generally means better pipelining, but no single
    # dimension dominates the others.  Keep a config unless another config
    # in the same (BM, BN, BK, SUBTILE, NUM_CTAS, SPLIT_K) group dominates
    # it (>= in all dimensions, > in at least one).
    if pruned_configs:

        def _group_key(c):
            return (
                c.kwargs["BLOCK_SIZE_M"],
                c.kwargs["BLOCK_SIZE_N"],
                c.kwargs["BLOCK_SIZE_K"],
                c.kwargs["EPILOGUE_SUBTILE"],
                c.kwargs["NUM_CTAS"],
                c.kwargs.get("SPLIT_K", 1),
                c.kwargs.get("INTERLEAVE_EPILOGUE", 0),
            )

        def _val(c):
            return (
                c.kwargs["NUM_SMEM_BUFFERS"],
                c.kwargs["NUM_TMEM_BUFFERS"],
                c.kwargs["NUM_MMA_GROUPS"],
            )

        def _dominates(a, b):
            """Return True if a dominates b (>= in all, > in at least one)."""
            va, vb = _val(a), _val(b)
            return all(x >= y for x, y in zip(va, vb)) and any(x > y for x, y in zip(va, vb))

        groups = {}
        for c in pruned_configs:
            groups.setdefault(_group_key(c), []).append(c)

        pruned_configs = []
        for members in groups.values():
            for c in members:
                if not any(_dominates(other, c) for other in members if other is not c):
                    pruned_configs.append(c)

    return pruned_configs


@triton.jit
def _tma_store(out_desc, c_smem, row, col, ROWS: tl.constexpr, SLICE: tl.constexpr, STORE_SPLIT: tl.constexpr,
               C_EVICT: tl.constexpr = "evict_first"):
    """TMA-store one staged slice as STORE_SPLIT row blocks (see _store_split); each block is its own bulk group."""
    for r in tl.static_range(STORE_SPLIT):
        tlx.async_descriptor_store(
            out_desc, tlx.local_slice(c_smem, [r * (ROWS // STORE_SPLIT), 0], [ROWS // STORE_SPLIT, SLICE]),
            [row + r * (ROWS // STORE_SPLIT), col], eviction_policy=C_EVICT)


@triton.jit
def _store_acc_slices(acc_tmem, tmem_empty_bar, out_desc, c_smem_buffers, row, col0, slot0, NUM_SLICES: tl.constexpr,
                      SLICE: tl.constexpr, BLOCK_M_SPLIT: tl.constexpr, NUM_CTAS: tl.constexpr,
                      STORE_SPLIT: tl.constexpr, C_EVICT: tl.constexpr = "evict_first"):
    """Store NUM_SLICES SLICE-wide column slices of an accumulator through the
    two alternating epilogue SMEM buffers; ``slot0`` keeps the alternation
    continuous with the slices stored before."""
    for j in tl.static_range(NUM_SLICES):
        result = tlx.local_load(tlx.local_slice(acc_tmem, [0, j * SLICE], [BLOCK_M_SPLIT, SLICE]))
        if NUM_CTAS == 2:
            tlx.barrier_arrive(tmem_empty_bar, 1, remote_cta_rank=0)
        else:
            tlx.barrier_arrive(tmem_empty_bar, 1)
        c_smem = c_smem_buffers[(slot0 + j) % 2]
        tlx.async_descriptor_store_wait(STORE_SPLIT)
        tlx.local_store(c_smem, result.to(tlx.dtype_of(out_desc)))
        _tma_store(out_desc, c_smem, row, col0 + j * SLICE, BLOCK_M_SPLIT, SLICE, STORE_SPLIT, C_EVICT=C_EVICT)


@triton.jit
def _to_out_dtype(x, out_dtype: tl.constexpr):
    """Convert an fp32 accumulator slice to the output dtype, two elements per instruction for 16-bit outputs.

    The explicit packed conversion keeps converted values in 32-bit registers when they stay live across later code;
    a plain cast can be split into one conversion and one 16-bit register per element there.
    """
    # TODO: Use x.to(out_dtype) here once codegen keeps long-lived fp16/bf16 pairs packed without spills.
    if out_dtype == tl.bfloat16:
        return tl.inline_asm_elementwise("cvt.rn.bf16x2.f32 $0, $2, $1;", "=r,r,r", [x], dtype=tl.bfloat16,
                                         is_pure=True, pack=2)
    elif out_dtype == tl.float16:
        return tl.inline_asm_elementwise("cvt.rn.f16x2.f32 $0, $2, $1;", "=r,r,r", [x], dtype=tl.float16, is_pure=True,
                                         pack=2)
    else:
        return x.to(out_dtype)


@triton.jit
def _load_acc_slices(acc_tmem, out_desc, NUM_SLICES: tl.constexpr, SLICE: tl.constexpr, BLOCK_M_SPLIT: tl.constexpr):
    """Load NUM_SLICES SLICE-wide column slices of an accumulator from TMEM,
    converted to the output dtype, as a tuple of register tensors."""
    slices = ()
    for j in tl.static_range(NUM_SLICES):
        slices += (_to_out_dtype(tlx.local_load(tlx.local_slice(acc_tmem, [0, j * SLICE], [BLOCK_M_SPLIT, SLICE])),
                                 tlx.dtype_of(out_desc)), )
    return slices


@triton.jit
def _store_slices(slices, out_desc, c_smem_buffers, row, col0, slot0, NUM_SLICES: tl.constexpr, SLICE: tl.constexpr,
                  BLOCK_M_SPLIT: tl.constexpr, STORE_SPLIT: tl.constexpr, C_EVICT: tl.constexpr = "evict_first"):
    """Store register slices through the two alternating epilogue SMEM buffers."""
    for j in tl.static_range(NUM_SLICES):
        c_smem = c_smem_buffers[(slot0 + j) % 2]
        tlx.async_descriptor_store_wait(STORE_SPLIT)
        tlx.local_store(c_smem, slices[j])
        _tma_store(out_desc, c_smem, row, col0 + j * SLICE, BLOCK_M_SPLIT, SLICE, STORE_SPLIT, C_EVICT=C_EVICT)


@triton.jit
def _store_acc_slices_unpaced(acc_tmem, out_desc, c_smem_last, row, col0, slot0, NUM_SLICES: tl.constexpr,
                              SLICE: tl.constexpr, BLOCK_M_SPLIT: tl.constexpr, LOAD_ALL: tl.constexpr,
                              STORE_SPLIT: tl.constexpr, C_EVICT: tl.constexpr = "evict_first"):
    """Store NUM_SLICES column slices of an accumulator through their own staging buffers, without waiting for
    earlier stores. Used for a CTA's last tile, whose TMEM needs no release. With ``LOAD_ALL`` every slice is read
    before any is staged, so the TMEM loads overlap and one barrier covers all the stores."""
    if LOAD_ALL:
        slices = _load_acc_slices(acc_tmem, out_desc, NUM_SLICES, SLICE, BLOCK_M_SPLIT)
        for j in tl.static_range(NUM_SLICES):
            tlx.local_store(c_smem_last[slot0 + j], slices[j])
        for j in tl.static_range(NUM_SLICES):
            _tma_store(out_desc, c_smem_last[slot0 + j], row, col0 + j * SLICE, BLOCK_M_SPLIT, SLICE, STORE_SPLIT,
                       C_EVICT=C_EVICT)
    else:
        for j in tl.static_range(NUM_SLICES):
            c_smem = c_smem_last[slot0 + j]
            result = tlx.local_load(tlx.local_slice(acc_tmem, [0, j * SLICE], [BLOCK_M_SPLIT, SLICE]))
            tlx.local_store(c_smem, result.to(tlx.dtype_of(out_desc)))
            _tma_store(out_desc, c_smem, row, col0 + j * SLICE, BLOCK_M_SPLIT, SLICE, STORE_SPLIT, C_EVICT=C_EVICT)


@triton.jit
def _release_tmem(tmem_empty_bar, ARRIVALS: tl.constexpr, NUM_CTAS: tl.constexpr):
    if NUM_CTAS == 2:
        tlx.barrier_arrive(tmem_empty_bar, ARRIVALS, remote_cta_rank=0)
    else:
        tlx.barrier_arrive(tmem_empty_bar, ARRIVALS)


@triton.jit
def _store_remaining_two_groups(g0, g1, out_desc, c_smem_buffers, row_0, row_1, col0, SLICES: tl.constexpr,
                                SLICE: tl.constexpr, BLOCK_M_SPLIT: tl.constexpr, STORE_SPLIT: tl.constexpr,
                                C_EVICT: tl.constexpr = "evict_first"):
    """Store group 0's slices after the first two, then group 1's, through the two alternating store buffers."""
    for j in tl.static_range(2, SLICES):
        c_smem = c_smem_buffers[j % 2]
        tlx.async_descriptor_store_wait(STORE_SPLIT)
        tlx.local_store(c_smem, g0[j])
        _tma_store(out_desc, c_smem, row_0, col0 + j * SLICE, BLOCK_M_SPLIT, SLICE, STORE_SPLIT, C_EVICT=C_EVICT)
    for j in tl.static_range(SLICES):
        c_smem = c_smem_buffers[(SLICES + j) % 2]
        tlx.async_descriptor_store_wait(STORE_SPLIT)
        tlx.local_store(c_smem, g1[j])
        _tma_store(out_desc, c_smem, row_1, col0 + j * SLICE, BLOCK_M_SPLIT, SLICE, STORE_SPLIT, C_EVICT=C_EVICT)


@triton.jit
def _epilogue_two_groups_drained(tmem_buffers, tmem_full_bars, tmem_empty_bars, buf_idx_0, buf_idx_1, tmem_read_phase,
                                 out_desc, c_smem_buffers, c_smem_last, is_last_tile, row_0, row_1, col0,
                                 SLICES: tl.constexpr, SLICE: tl.constexpr, BLOCK_M_SPLIT: tl.constexpr,
                                 NUM_CTAS: tl.constexpr, LAST_TILE_STAGING: tl.constexpr, STORE_SPLIT: tl.constexpr,
                                 C_EVICT: tl.constexpr = "evict_first"):
    """Epilogue for two MMA groups that releases both groups' TMEM before most stores.

    Group 0 is read into registers and released, its first two slices are staged in the (idle) store buffers, and
    group 1 is read and released before any store is issued, so the next tile's group 1 MMAs wait for one TMEM read
    instead of a group's worth of stores. A CTA's last tile then stages the remaining slices in the idle A operand
    buffers and issues every store at once.
    """
    tlx.barrier_wait(tmem_full_bars[buf_idx_0], tmem_read_phase)
    g0 = _load_acc_slices(tmem_buffers[buf_idx_0], out_desc, SLICES, SLICE, BLOCK_M_SPLIT)
    _release_tmem(tmem_empty_bars[buf_idx_0], SLICES, NUM_CTAS)
    # The previous tile's epilogue waited for all of its stores, so both store buffers are free.
    tlx.local_store(c_smem_buffers[0], g0[0])
    tlx.local_store(c_smem_buffers[1], g0[1])
    tlx.barrier_wait(tmem_full_bars[buf_idx_1], tmem_read_phase)
    g1 = _load_acc_slices(tmem_buffers[buf_idx_1], out_desc, SLICES, SLICE, BLOCK_M_SPLIT)
    _release_tmem(tmem_empty_bars[buf_idx_1], SLICES, NUM_CTAS)
    _tma_store(out_desc, c_smem_buffers[0], row_0, col0, BLOCK_M_SPLIT, SLICE, STORE_SPLIT, C_EVICT=C_EVICT)
    _tma_store(out_desc, c_smem_buffers[1], row_0, col0 + SLICE, BLOCK_M_SPLIT, SLICE, STORE_SPLIT, C_EVICT=C_EVICT)
    if LAST_TILE_STAGING and is_last_tile:
        # Every MMA of the tile has completed, so all A buffers are free.
        for j in tl.static_range(2, SLICES):
            tlx.local_store(c_smem_last[j], g0[j])
        for j in tl.static_range(SLICES):
            tlx.local_store(c_smem_last[SLICES + j], g1[j])
        for j in tl.static_range(2, SLICES):
            _tma_store(out_desc, c_smem_last[j], row_0, col0 + j * SLICE, BLOCK_M_SPLIT, SLICE, STORE_SPLIT,
                       C_EVICT=C_EVICT)
        for j in tl.static_range(SLICES):
            _tma_store(out_desc, c_smem_last[SLICES + j], row_1, col0 + j * SLICE, BLOCK_M_SPLIT, SLICE, STORE_SPLIT,
                       C_EVICT=C_EVICT)
    else:
        _store_remaining_two_groups(g0, g1, out_desc, c_smem_buffers, row_0, row_1, col0, SLICES, SLICE, BLOCK_M_SPLIT,
                                    STORE_SPLIT, C_EVICT=C_EVICT)


@triton.jit
def _process_tile_epilogue_inner(
    tile_id,
    num_pid_in_group,
    num_pid_m,
    num_mn_tiles,
    GROUP_SIZE_M,
    BLOCK_SIZE_M,
    BLOCK_SIZE_N,
    EPILOGUE_SUBTILE,
    NUM_MMA_GROUPS,
    NUM_TMEM_BUFFERS,
    SPLIT_K,
    INTERLEAVE_EPILOGUE,
    c_desc,
    workspace_desc,
    c_smem_buffers,
    tmem_buffers,
    tmem_full_bars,
    tmem_empty_bars,
    cur_tmem_buf,
    tmem_read_phase,
    NUM_CTAS: tl.constexpr,
    N_TAIL: tl.constexpr = 0,
    tmem_buffers_tail=None,
    N_TAIL2: tl.constexpr = 0,
    tmem_buffers_tail2=None,
    DRAIN_TMEM: tl.constexpr = False,
    is_last_tile=False,
    c_smem_last=None,
    TWO_GROUP_DRAIN: tl.constexpr = False,
    LAST_TILE_STAGING: tl.constexpr = False,
    STORE_SPLIT: tl.constexpr = 1,
    C_EVICT: tl.constexpr = "evict_first",
):
    """Process epilogue for a single tile.

    ``BLOCK_SIZE_N`` is the main power-of-two N piece; the ``N_TAIL`` and
    ``N_TAIL2`` pieces are stored after it in slices of the same width through
    the same descriptor and SMEM buffers.
    """
    mn_tile_id = tile_id if SPLIT_K == 1 else tile_id % num_mn_tiles
    pid_m, pid_n = _core._compute_pid(mn_tile_id, num_pid_in_group, num_pid_m, GROUP_SIZE_M)
    offs_bn = pid_n * (BLOCK_SIZE_N + N_TAIL + N_TAIL2)
    BLOCK_M_SPLIT: tl.constexpr = BLOCK_SIZE_M // NUM_MMA_GROUPS

    slice_size: tl.constexpr = BLOCK_SIZE_N // EPILOGUE_SUBTILE
    SLICES_PER_GROUP: tl.constexpr = (BLOCK_SIZE_N + N_TAIL + N_TAIL2) // slice_size
    if SPLIT_K > 1:
        split_id = tile_id // num_mn_tiles
        out_desc = workspace_desc
        # Tile-grid stride, not M; mirrors _workspace_rows_per_split.
        row_base = split_id * num_pid_m * BLOCK_SIZE_M
    else:
        out_desc = c_desc
        row_base = 0

    if INTERLEAVE_EPILOGUE:
        # Interleaved TMA stores across two groups to improve memory throughput.
        # Pattern: wait g0, store g0s0, wait g1, store g1s0,
        #          then alternate g0/g1 for slices 1-3.
        buf_idx_0 = 0 * NUM_TMEM_BUFFERS + cur_tmem_buf
        buf_idx_1 = 1 * NUM_TMEM_BUFFERS + cur_tmem_buf
        acc_tmem_0 = tmem_buffers[buf_idx_0]
        acc_tmem_1 = tmem_buffers[buf_idx_1]
        offs_am_0 = pid_m * BLOCK_SIZE_M + 0 * BLOCK_M_SPLIT
        offs_am_1 = pid_m * BLOCK_SIZE_M + 1 * BLOCK_M_SPLIT

        # --- Wait for group 0, store group 0 slice 0 ---
        tlx.barrier_wait(tmem_full_bars[buf_idx_0], tmem_read_phase)
        acc_sub = tlx.local_slice(acc_tmem_0, [0, 0 * slice_size], [BLOCK_M_SPLIT, slice_size])
        result = tlx.local_load(acc_sub)
        if NUM_CTAS == 2:
            tlx.barrier_arrive(tmem_empty_bars[buf_idx_0], 1, remote_cta_rank=0)
        else:
            tlx.barrier_arrive(tmem_empty_bars[buf_idx_0], 1)
        c = result.to(tlx.dtype_of(out_desc))
        c_smem = c_smem_buffers[0]
        tlx.local_store(c_smem, c)
        _tma_store(out_desc, c_smem, row_base + offs_am_0, offs_bn + 0 * slice_size, BLOCK_M_SPLIT, slice_size,
                   STORE_SPLIT, C_EVICT=C_EVICT)

        # --- Wait for group 1, store group 1 slice 0 ---
        tlx.barrier_wait(tmem_full_bars[buf_idx_1], tmem_read_phase)
        acc_sub = tlx.local_slice(acc_tmem_1, [0, 0 * slice_size], [BLOCK_M_SPLIT, slice_size])
        result = tlx.local_load(acc_sub)
        if NUM_CTAS == 2:
            tlx.barrier_arrive(tmem_empty_bars[buf_idx_1], 1, remote_cta_rank=0)
        else:
            tlx.barrier_arrive(tmem_empty_bars[buf_idx_1], 1)
        c = result.to(tlx.dtype_of(out_desc))
        c_smem = c_smem_buffers[1]
        tlx.local_store(c_smem, c)
        _tma_store(out_desc, c_smem, row_base + offs_am_1, offs_bn + 0 * slice_size, BLOCK_M_SPLIT, slice_size,
                   STORE_SPLIT, C_EVICT=C_EVICT)

        # --- Slices 1-3: alternate group 0, group 1 ---
        for slice_id in tl.static_range(1, EPILOGUE_SUBTILE):
            # Group 0
            acc_sub = tlx.local_slice(acc_tmem_0, [0, slice_id * slice_size], [BLOCK_M_SPLIT, slice_size])
            result = tlx.local_load(acc_sub)
            if NUM_CTAS == 2:
                tlx.barrier_arrive(tmem_empty_bars[buf_idx_0], 1, remote_cta_rank=0)
            else:
                tlx.barrier_arrive(tmem_empty_bars[buf_idx_0], 1)
            c = result.to(tlx.dtype_of(out_desc))
            c_smem = c_smem_buffers[0]
            tlx.async_descriptor_store_wait(STORE_SPLIT)
            tlx.local_store(c_smem, c)
            _tma_store(out_desc, c_smem, row_base + offs_am_0, offs_bn + slice_id * slice_size, BLOCK_M_SPLIT,
                       slice_size, STORE_SPLIT, C_EVICT=C_EVICT)

            # Group 1
            acc_sub = tlx.local_slice(acc_tmem_1, [0, slice_id * slice_size], [BLOCK_M_SPLIT, slice_size])
            result = tlx.local_load(acc_sub)
            if NUM_CTAS == 2:
                tlx.barrier_arrive(tmem_empty_bars[buf_idx_1], 1, remote_cta_rank=0)
            else:
                tlx.barrier_arrive(tmem_empty_bars[buf_idx_1], 1)
            c = result.to(tlx.dtype_of(out_desc))
            c_smem = c_smem_buffers[1]
            tlx.async_descriptor_store_wait(STORE_SPLIT)
            tlx.local_store(c_smem, c)
            _tma_store(out_desc, c_smem, row_base + offs_am_1, offs_bn + slice_id * slice_size, BLOCK_M_SPLIT,
                       slice_size, STORE_SPLIT, C_EVICT=C_EVICT)
    elif TWO_GROUP_DRAIN:
        _epilogue_two_groups_drained(tmem_buffers, tmem_full_bars, tmem_empty_bars, cur_tmem_buf,
                                     NUM_TMEM_BUFFERS + cur_tmem_buf, tmem_read_phase, out_desc, c_smem_buffers,
                                     c_smem_last, is_last_tile, row_base + pid_m * BLOCK_SIZE_M,
                                     row_base + pid_m * BLOCK_SIZE_M + BLOCK_M_SPLIT, offs_bn, EPILOGUE_SUBTILE,
                                     slice_size, BLOCK_M_SPLIT, NUM_CTAS, LAST_TILE_STAGING, STORE_SPLIT,
                                     C_EVICT=C_EVICT)
    elif LAST_TILE_STAGING and is_last_tile:
        # On the last tile no producer refills A. C slices pack into the A allocation: group g can overlap A groups
        # 0..g, never a later group (each C group fits in one A group). Waiting for tmem_full[g] covers their MMAs.
        for group_id in tl.static_range(NUM_MMA_GROUPS):
            buf_idx = group_id * NUM_TMEM_BUFFERS + cur_tmem_buf
            tlx.barrier_wait(tmem_full_bars[buf_idx], tmem_read_phase)
            offs_am = pid_m * BLOCK_SIZE_M + group_id * BLOCK_M_SPLIT
            _store_acc_slices_unpaced(tmem_buffers[buf_idx], out_desc, c_smem_last, row_base + offs_am, offs_bn,
                                      group_id * SLICES_PER_GROUP, EPILOGUE_SUBTILE, slice_size, BLOCK_M_SPLIT,
                                      DRAIN_TMEM, STORE_SPLIT, C_EVICT=C_EVICT)
            if N_TAIL > 0:
                _store_acc_slices_unpaced(tmem_buffers_tail[buf_idx], out_desc, c_smem_last, row_base + offs_am,
                                          offs_bn + BLOCK_SIZE_N, group_id * SLICES_PER_GROUP + EPILOGUE_SUBTILE,
                                          N_TAIL // slice_size, slice_size, BLOCK_M_SPLIT, DRAIN_TMEM, STORE_SPLIT,
                                          C_EVICT=C_EVICT)
            if N_TAIL2 > 0:
                _store_acc_slices_unpaced(tmem_buffers_tail2[buf_idx], out_desc, c_smem_last, row_base + offs_am,
                                          offs_bn + BLOCK_SIZE_N + N_TAIL,
                                          group_id * SLICES_PER_GROUP + EPILOGUE_SUBTILE + N_TAIL // slice_size,
                                          N_TAIL2 // slice_size, slice_size, BLOCK_M_SPLIT, DRAIN_TMEM, STORE_SPLIT,
                                          C_EVICT=C_EVICT)
    else:
        for group_id in tl.static_range(NUM_MMA_GROUPS):
            # Wait for TMEM to be filled
            buf_idx = group_id * NUM_TMEM_BUFFERS + cur_tmem_buf

            tlx.barrier_wait(tmem_full_bars[buf_idx], tmem_read_phase)

            # load the result from TMEM to registers
            acc_tmem = tmem_buffers[buf_idx]
            offs_am = pid_m * BLOCK_SIZE_M + group_id * BLOCK_M_SPLIT
            if DRAIN_TMEM:
                # Read the whole group, release its TMEM with one arrive, then
                # store. Releasing per slice would hold TMEM until the last
                # slice, which waits behind the earlier slices' store waits.
                slices = _load_acc_slices(acc_tmem, out_desc, EPILOGUE_SUBTILE, slice_size, BLOCK_M_SPLIT)
                if N_TAIL > 0:
                    slices_tail = _load_acc_slices(tmem_buffers_tail[buf_idx], out_desc, N_TAIL // slice_size,
                                                   slice_size, BLOCK_M_SPLIT)
                if N_TAIL2 > 0:
                    slices_tail2 = _load_acc_slices(tmem_buffers_tail2[buf_idx], out_desc, N_TAIL2 // slice_size,
                                                    slice_size, BLOCK_M_SPLIT)
                if NUM_CTAS == 2:
                    tlx.barrier_arrive(tmem_empty_bars[buf_idx], SLICES_PER_GROUP, remote_cta_rank=0)
                else:
                    tlx.barrier_arrive(tmem_empty_bars[buf_idx], SLICES_PER_GROUP)
                _store_slices(slices, out_desc, c_smem_buffers, row_base + offs_am, offs_bn,
                              group_id * SLICES_PER_GROUP, EPILOGUE_SUBTILE, slice_size, BLOCK_M_SPLIT, STORE_SPLIT,
                              C_EVICT=C_EVICT)
                if N_TAIL > 0:
                    _store_slices(slices_tail, out_desc, c_smem_buffers, row_base + offs_am, offs_bn + BLOCK_SIZE_N,
                                  group_id * SLICES_PER_GROUP + EPILOGUE_SUBTILE, N_TAIL // slice_size, slice_size,
                                  BLOCK_M_SPLIT, STORE_SPLIT, C_EVICT=C_EVICT)
                if N_TAIL2 > 0:
                    _store_slices(slices_tail2, out_desc, c_smem_buffers, row_base + offs_am,
                                  offs_bn + BLOCK_SIZE_N + N_TAIL,
                                  group_id * SLICES_PER_GROUP + EPILOGUE_SUBTILE + N_TAIL // slice_size,
                                  N_TAIL2 // slice_size, slice_size, BLOCK_M_SPLIT, STORE_SPLIT, C_EVICT=C_EVICT)
            else:
                for slice_id in tl.static_range(EPILOGUE_SUBTILE):
                    acc_tmem_subslice = tlx.local_slice(
                        acc_tmem,
                        [0, slice_id * slice_size],
                        [BLOCK_M_SPLIT, slice_size],
                    )
                    result = tlx.local_load(acc_tmem_subslice)
                    if NUM_CTAS == 2:
                        tlx.barrier_arrive(tmem_empty_bars[buf_idx], 1, remote_cta_rank=0)
                    else:
                        tlx.barrier_arrive(tmem_empty_bars[buf_idx], 1)
                    c = result.to(tlx.dtype_of(out_desc))
                    c_smem = c_smem_buffers[(group_id * SLICES_PER_GROUP + slice_id) % 2]
                    tlx.async_descriptor_store_wait(STORE_SPLIT)
                    tlx.local_store(c_smem, c)
                    _tma_store(out_desc, c_smem, row_base + offs_am, offs_bn + slice_id * slice_size, BLOCK_M_SPLIT,
                               slice_size, STORE_SPLIT, C_EVICT=C_EVICT)
                if N_TAIL > 0:
                    _store_acc_slices(tmem_buffers_tail[buf_idx], tmem_empty_bars[buf_idx], out_desc, c_smem_buffers,
                                      row_base + offs_am, offs_bn + BLOCK_SIZE_N,
                                      group_id * SLICES_PER_GROUP + EPILOGUE_SUBTILE, N_TAIL // slice_size, slice_size,
                                      BLOCK_M_SPLIT, NUM_CTAS, STORE_SPLIT, C_EVICT=C_EVICT)
                if N_TAIL2 > 0:
                    _store_acc_slices(tmem_buffers_tail2[buf_idx], tmem_empty_bars[buf_idx], out_desc, c_smem_buffers,
                                      row_base + offs_am, offs_bn + BLOCK_SIZE_N + N_TAIL,
                                      group_id * SLICES_PER_GROUP + EPILOGUE_SUBTILE + N_TAIL // slice_size,
                                      N_TAIL2 // slice_size, slice_size, BLOCK_M_SPLIT, NUM_CTAS, STORE_SPLIT,
                                      C_EVICT=C_EVICT)

    # Wait for all TMA stores to complete
    tlx.async_descriptor_store_wait(0)


TORCH_DTYPE_TO_TRITON = {
    torch.float16: tl.float16,
    torch.bfloat16: tl.bfloat16,
    torch.float32: tl.float32,
}


@triton.jit
def _reduce_k_kernel(
    workspace_ptr,
    c_ptr,
    M,
    N,
    ROWS_PER_SPLIT,
    SPLIT_K: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    OUTPUT_DTYPE: tl.constexpr,
):
    # Row stride between splits: padded tile-grid height, not M. Callers derive
    # it from the allocation.
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    base_offs = offs_m[:, None] * N + offs_n[None, :]

    acc = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    for s in range(SPLIT_K):
        ws_offs = base_offs + s * ROWS_PER_SPLIT * N
        partial = tl.load(workspace_ptr + ws_offs, mask=mask, other=0.0)
        acc += partial.to(tl.float32)

    tl.store(c_ptr + base_offs, acc.to(OUTPUT_DTYPE), mask=mask)


_l2_flush_buf = {}


def _flush_l2_cache(device):
    """Evict L2 cache by writing a buffer larger than L2 (64 MB for B200)."""
    if device not in _l2_flush_buf:
        _l2_flush_buf[device] = torch.empty(64 * 1024 * 1024, dtype=torch.int8, device=device)
    _l2_flush_buf[device].zero_()


def reduce_post_hook(nargs, exception=None):
    if exception is not None:
        return
    split_k = nargs.get("SPLIT_K", 1)
    if split_k > 1:
        M = nargs["M"]
        N = nargs["N"]
        workspace = nargs["workspace_desc"].base
        c = nargs["c_desc"].base
        reduce_grid = (triton.cdiv(M, 32), triton.cdiv(N, 32))
        # num_warps=4 is the default; passing it as a meta-kwarg forces the C
        # dispatch proxy to fall back to the slow launch path (specialize.cc
        # bails on non-param kwargs). Param kwargs below are merged in C and stay
        # fast, so keep them but drop the redundant num_warps.
        _reduce_k_kernel[reduce_grid](
            workspace,
            c,
            M,
            N,
            workspace.shape[0] // split_k,
            SPLIT_K=split_k,
            BLOCK_SIZE_M=32,
            BLOCK_SIZE_N=32,
            OUTPUT_DTYPE=TORCH_DTYPE_TO_TRITON[c.dtype],
        )


@triton.jit
def matmul_kernel_tma_ws_blackwell(
    a_desc,
    b_desc,
    c_desc,
    workspace_desc,
    M,
    N,
    K,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    NUM_SMEM_BUFFERS: tl.constexpr,
    NUM_TMEM_BUFFERS: tl.constexpr,
    NUM_MMA_GROUPS: tl.constexpr,
    EPILOGUE_SUBTILE: tl.constexpr,
    NUM_CTAS: tl.constexpr,
    SPLIT_K: tl.constexpr,
    INTERLEAVE_EPILOGUE: tl.constexpr,
    NUM_SMS: tl.constexpr,
    NUM_CLC_STAGES: tl.constexpr = 1,
    A_ROW_MAJOR: tl.constexpr = True,
    B_ROW_MAJOR: tl.constexpr = True,
    USE_WARP_BARRIER: tl.constexpr = False,
    C_EVICT_LAST: tl.constexpr = False,
    b_tail_desc=None,
    b_tail2_desc=None,
):
    # The tile's N, BLOCK_SIZE_N, need not be a power of two: it runs as up to
    # three power-of-two pieces (e.g. 208 = 128 + 64 + 16), each with its own
    # B and accumulator buffers and its own MMA per K step.
    BLOCK_N_TILE: tl.constexpr = BLOCK_SIZE_N
    BLOCK_N0: tl.constexpr = _n_piece(BLOCK_SIZE_N, 0)
    N_TAIL: tl.constexpr = _n_piece(BLOCK_SIZE_N, 1)
    N_TAIL2: tl.constexpr = _n_piece(BLOCK_SIZE_N, 2)
    tl.static_assert(_n_piece(BLOCK_SIZE_N, 3) == 0)
    tl.static_assert(N_TAIL == 0 or not INTERLEAVE_EPILOGUE)
    slice_size: tl.constexpr = BLOCK_N0 // EPILOGUE_SUBTILE

    # Allocate all barriers before any TMEM allocation. With NUM_CTAS == 2 (paired MMA), entry-block barrier inits
    # must precede the first TMEM alloc so a cluster sync fits between them; the compiler hoists them and errors if
    # it cannot. Not required for NUM_CTAS == 1.
    # Each subtile needs its own barriers: NUM_SMEM_BUFFERS barriers per subtile.
    A_smem_full_bars = tlx.alloc_barriers(num_barriers=NUM_SMEM_BUFFERS * NUM_MMA_GROUPS, arrive_count=1)
    A_smem_empty_bars = tlx.alloc_barriers(num_barriers=NUM_SMEM_BUFFERS * NUM_MMA_GROUPS, arrive_count=1)
    if NUM_MMA_GROUPS == 1:
        # A and B TMA loads share the same transaction-byte-counted barrier.
        B_smem_full_bars = A_smem_full_bars
    else:
        B_smem_full_bars = tlx.alloc_barriers(num_barriers=NUM_SMEM_BUFFERS, arrive_count=1)
    tmem_full_bars = tlx.alloc_barriers(num_barriers=NUM_TMEM_BUFFERS * NUM_MMA_GROUPS, arrive_count=1)
    # NUM_TMEM_BUFFERS (overlaps MMA and epilogue)
    # One arrival per stored slice, the N tail pieces' slices included.
    tmem_empty_arrivals: tl.constexpr = BLOCK_SIZE_N // slice_size * NUM_CTAS
    if USE_WARP_BARRIER:
        tmem_empty_bars = tlx.alloc_warp_barrier(num_barriers=NUM_TMEM_BUFFERS * NUM_MMA_GROUPS, num_warps=4,
                                                 num_arrivals=tmem_empty_arrivals)
    else:
        tmem_empty_bars = tlx.alloc_barriers(num_barriers=NUM_TMEM_BUFFERS * NUM_MMA_GROUPS,
                                             arrive_count=tmem_empty_arrivals)

    # Each of the three async tasks consumes CLC responses on both cluster CTAs.
    clc_context = tlx.clc_create_context(num_consumers=3 * NUM_CTAS, num_stages=NUM_CLC_STAGES)

    # allocate NUM_SMEM_BUFFERS buffers
    BLOCK_M_SPLIT: tl.constexpr = BLOCK_SIZE_M // NUM_MMA_GROUPS
    # With a single TMEM buffer the next tile's MMAs wait for the epilogue to release TMEM, so the epilogue reads a
    # whole MMA group into registers before releasing it, when the converted group takes at most 128 registers per
    # thread of the 4-warp epilogue.
    OUT_BYTES: tl.constexpr = tlx.size_of(tlx.dtype_of(workspace_desc))
    DRAIN_TMEM: tl.constexpr = _drains_tmem(NUM_TMEM_BUFFERS, INTERLEAVE_EPILOGUE, BLOCK_M_SPLIT, BLOCK_N_TILE,
                                            OUT_BYTES)
    STORE_SPLIT: tl.constexpr = _store_split(DRAIN_TMEM, BLOCK_M_SPLIT, slice_size, OUT_BYTES)
    if not A_ROW_MAJOR:
        buffers_A = tlx.local_alloc(
            (BLOCK_SIZE_K, BLOCK_M_SPLIT),
            tlx.dtype_of(a_desc),
            NUM_SMEM_BUFFERS * NUM_MMA_GROUPS,
        )
    else:
        buffers_A = tlx.local_alloc(
            (BLOCK_M_SPLIT, BLOCK_SIZE_K),
            tlx.dtype_of(a_desc),
            NUM_SMEM_BUFFERS * NUM_MMA_GROUPS,
        )
    # In 2-CTA mode, each CTA only needs to load BLOCK_N // NUM_CTAS of B.
    if not B_ROW_MAJOR:
        buffers_B = tlx.local_alloc((BLOCK_N0 // NUM_CTAS, BLOCK_SIZE_K), tlx.dtype_of(b_desc), NUM_SMEM_BUFFERS)
    else:
        buffers_B = tlx.local_alloc((BLOCK_SIZE_K, BLOCK_N0 // NUM_CTAS), tlx.dtype_of(b_desc), NUM_SMEM_BUFFERS)
    # NUM_TMEM_BUFFERS (overlaps MMA and epilogue)
    # Each buffer holds one subtile: BLOCK_M_SPLIT x BLOCK_N0
    # Total buffers: NUM_TMEM_BUFFERS * NUM_MMA_GROUPS
    tmem_buffers = tlx.local_alloc(
        (BLOCK_M_SPLIT, BLOCK_N0),
        tl.float32,
        NUM_TMEM_BUFFERS * NUM_MMA_GROUPS,
        tlx.storage_kind.tmem,
    )
    if N_TAIL > 0:
        if not B_ROW_MAJOR:
            buffers_B_tail = tlx.local_alloc((N_TAIL // NUM_CTAS, BLOCK_SIZE_K), tlx.dtype_of(b_desc), NUM_SMEM_BUFFERS)
        else:
            buffers_B_tail = tlx.local_alloc((BLOCK_SIZE_K, N_TAIL // NUM_CTAS), tlx.dtype_of(b_desc), NUM_SMEM_BUFFERS)
        tmem_buffers_tail = tlx.local_alloc(
            (BLOCK_M_SPLIT, N_TAIL),
            tl.float32,
            NUM_TMEM_BUFFERS * NUM_MMA_GROUPS,
            tlx.storage_kind.tmem,
        )
    else:
        buffers_B_tail = None
        tmem_buffers_tail = None
    if N_TAIL2 > 0:
        if not B_ROW_MAJOR:
            buffers_B_tail2 = tlx.local_alloc((N_TAIL2 // NUM_CTAS, BLOCK_SIZE_K), tlx.dtype_of(b_desc),
                                              NUM_SMEM_BUFFERS)
        else:
            buffers_B_tail2 = tlx.local_alloc((BLOCK_SIZE_K, N_TAIL2 // NUM_CTAS), tlx.dtype_of(b_desc),
                                              NUM_SMEM_BUFFERS)
        tmem_buffers_tail2 = tlx.local_alloc(
            (BLOCK_M_SPLIT, N_TAIL2),
            tl.float32,
            NUM_TMEM_BUFFERS * NUM_MMA_GROUPS,
            tlx.storage_kind.tmem,
        )
    else:
        buffers_B_tail2 = None
        tmem_buffers_tail2 = None

    # Allocate SMEM buffers for epilogue TMA store (at least 2 for multi-buffering).
    # workspace_desc is fp32 for split-K and aliases c_desc otherwise.
    NUM_EPILOGUE_SMEM_BUFFERS: tl.constexpr = NUM_MMA_GROUPS if NUM_MMA_GROUPS > 2 else 2
    c_smem_buffers = tlx.local_alloc(
        (BLOCK_M_SPLIT, slice_size),
        tlx.dtype_of(workspace_desc),
        NUM_EPILOGUE_SMEM_BUFFERS,
    )
    # A CTA's last tile stages its output in the A operand buffers when one MMA group's output fits in that group's
    # share of them (see _process_tile_epilogue_inner); the epilogue then learns the next tile before processing the
    # current one.
    IN_BYTES: tl.constexpr = tlx.size_of(tlx.dtype_of(a_desc))
    LAST_TILE_STAGING: tl.constexpr = ((INTERLEAVE_EPILOGUE == 0)
                                       and (BLOCK_N_TILE * OUT_BYTES <= NUM_SMEM_BUFFERS * BLOCK_SIZE_K * IN_BYTES))
    if LAST_TILE_STAGING:
        c_smem_last = tlx.local_alloc(
            (BLOCK_M_SPLIT, slice_size),
            tlx.dtype_of(workspace_desc),
            NUM_MMA_GROUPS * (BLOCK_N_TILE // slice_size),
            reuse=buffers_A,
        )
    else:
        c_smem_last = None
    # With E slices per group, staging the first two leaves 2 * (group_bytes * (E - 1) / E) live in registers.
    # Cap that payload at 96 KiB (192 registers/thread across four warps), hence the 48 KiB limit on half of it.
    # At 256x256 in bf16, E=4 fits and E=8 does not. Tiles with N tails (e.g. 160=128+32) drain group by group.
    # Keep the last-tile gate: without that specialization ptxas has spilled on 256-wide tiles with few A stages.
    TWO_GROUP_DRAIN: tl.constexpr = (DRAIN_TMEM and LAST_TILE_STAGING and NUM_MMA_GROUPS == 2 and N_TAIL == 0
                                     and EPILOGUE_SUBTILE >= 2 and BLOCK_M_SPLIT * BLOCK_N_TILE * OUT_BYTES *
                                     (EPILOGUE_SUBTILE - 1) // EPILOGUE_SUBTILE <= 49152)

    # CTA pairs are placed along M dim
    if NUM_CTAS == 2:
        cluster_cta_rank = tlx.cluster_cta_rank()
    else:
        cluster_cta_rank = 0

    # Setup above can overlap the previous kernel; A, B and C are not accessed until after this wait.
    tl.extra.cuda.gdc_wait()
    tl.extra.cuda.gdc_launch_dependents()
    with tlx.async_tasks(
            exclusive=True,
            mbarrier_try_wait_suspend_ns=50000,
    ):
        with tlx.async_task("default"):  # epilogue consumer
            (
                start_pid,
                num_pid_m,
                num_pid_n,
                num_pid_in_group,
                num_mn_tiles,
                num_tiles,
                k_tiles_total,
            ) = _core._compute_grid_info(
                M,
                N,
                K,
                BLOCK_SIZE_M,
                BLOCK_N_TILE,
                BLOCK_SIZE_K,
                GROUP_SIZE_M,
                SPLIT_K,
                NUM_CTAS,
            )

            tmem_accum_cnt = 0
            tile_id = start_pid
            clc_phase_producer = 1
            clc_phase_consumer = 0

            while tile_id != -1:
                # Prefetch the next dynamically claimed tile while processing
                # the current tile to cover the persistent-loop boundary.
                tlx.clc_producer(clc_context, clc_phase_producer, multi_ctas=NUM_CTAS == 2)
                clc_phase_producer ^= 1
                if LAST_TILE_STAGING:
                    # The response arrives long before this tile's accumulator.
                    next_tile_id = tlx.clc_consumer(clc_context, clc_phase_consumer, multi_ctas=NUM_CTAS == 2)
                    clc_phase_consumer ^= 1
                    is_last_tile = next_tile_id == -1
                else:
                    is_last_tile = False
                k_tile_start, k_tile_end = _core._compute_k_tile_range(tile_id, num_mn_tiles, k_tiles_total, SPLIT_K)
                if SPLIT_K == 1 or k_tile_end > k_tile_start:
                    cur_tmem_buf, tmem_read_phase = _core.get_bufidx_phase(tmem_accum_cnt, NUM_TMEM_BUFFERS)
                    _process_tile_epilogue_inner(
                        tile_id=tile_id,
                        num_pid_in_group=num_pid_in_group,
                        num_pid_m=num_pid_m,
                        num_mn_tiles=num_mn_tiles,
                        GROUP_SIZE_M=GROUP_SIZE_M,
                        BLOCK_SIZE_M=BLOCK_SIZE_M,
                        BLOCK_SIZE_N=BLOCK_N0,
                        EPILOGUE_SUBTILE=EPILOGUE_SUBTILE,
                        NUM_MMA_GROUPS=NUM_MMA_GROUPS,
                        NUM_TMEM_BUFFERS=NUM_TMEM_BUFFERS,
                        SPLIT_K=SPLIT_K,
                        INTERLEAVE_EPILOGUE=INTERLEAVE_EPILOGUE,
                        c_desc=c_desc,
                        workspace_desc=workspace_desc,
                        c_smem_buffers=c_smem_buffers,
                        tmem_buffers=tmem_buffers,
                        tmem_full_bars=tmem_full_bars,
                        tmem_empty_bars=tmem_empty_bars,
                        cur_tmem_buf=cur_tmem_buf,
                        tmem_read_phase=tmem_read_phase,
                        NUM_CTAS=NUM_CTAS,
                        N_TAIL=N_TAIL,
                        tmem_buffers_tail=tmem_buffers_tail,
                        N_TAIL2=N_TAIL2,
                        tmem_buffers_tail2=tmem_buffers_tail2,
                        DRAIN_TMEM=DRAIN_TMEM,
                        is_last_tile=is_last_tile,
                        c_smem_last=c_smem_last,
                        TWO_GROUP_DRAIN=TWO_GROUP_DRAIN,
                        LAST_TILE_STAGING=LAST_TILE_STAGING,
                        STORE_SPLIT=STORE_SPLIT,
                        C_EVICT="evict_last" if C_EVICT_LAST else "evict_first",
                    )
                    tmem_accum_cnt += 1
                if LAST_TILE_STAGING:
                    tile_id = next_tile_id
                else:
                    tile_id = tlx.clc_consumer(clc_context, clc_phase_consumer, multi_ctas=NUM_CTAS == 2)
                    clc_phase_consumer ^= 1

        with tlx.async_task(num_warps=1, num_regs=24):  # MMA consumer
            (
                start_pid,
                num_pid_m,
                num_pid_n,
                num_pid_in_group,
                num_mn_tiles,
                num_tiles,
                k_tiles_total,
            ) = _core._compute_grid_info(
                M,
                N,
                K,
                BLOCK_SIZE_M,
                BLOCK_N_TILE,
                BLOCK_SIZE_K,
                GROUP_SIZE_M,
                SPLIT_K,
                NUM_CTAS,
            )

            tmem_accum_cnt = 0
            smem_accum_cnt = 0
            tile_id = start_pid
            clc_phase_consumer = 0

            while tile_id != -1:
                k_tile_start, k_tile_end = _core._compute_k_tile_range(tile_id, num_mn_tiles, k_tiles_total, SPLIT_K)

                # Skip tiles whose split has zero K-tiles
                if SPLIT_K == 1 or k_tile_end > k_tile_start:
                    # In 2-CTA mode, only CTA0 issues the collaborative MMA. CTA1's
                    # producer still loads its local operand slice, and cta_group::2
                    # TMA completion routes readiness to CTA0's barriers. Skipping
                    # the inner MMA loop on CTA1 avoids duplicating its address,
                    # predicate, and wait bookkeeping.
                    if NUM_CTAS == 1 or cluster_cta_rank == 0:
                        cur_tmem_buf, tmem_write_phase = _core.get_bufidx_phase(tmem_accum_cnt, NUM_TMEM_BUFFERS)
                        smem_accum_cnt = _core._process_tile_mma_inner(
                            k_tile_start=k_tile_start,
                            k_tile_end=k_tile_end,
                            NUM_SMEM_BUFFERS=NUM_SMEM_BUFFERS,
                            NUM_MMA_GROUPS=NUM_MMA_GROUPS,
                            NUM_TMEM_BUFFERS=NUM_TMEM_BUFFERS,
                            buffers_A=buffers_A,
                            buffers_B=buffers_B,
                            tmem_buffers=tmem_buffers,
                            A_smem_full_bars=A_smem_full_bars,
                            B_smem_full_bars=B_smem_full_bars,
                            A_smem_empty_bars=A_smem_empty_bars,
                            tmem_full_bars=tmem_full_bars,
                            cur_tmem_buf=cur_tmem_buf,
                            tmem_empty_bars=tmem_empty_bars,
                            tmem_write_phase=tmem_write_phase,
                            smem_accum_cnt=smem_accum_cnt,
                            NUM_CTAS=NUM_CTAS,
                            A_ROW_MAJOR=A_ROW_MAJOR,
                            B_ROW_MAJOR=B_ROW_MAJOR,
                            buffers_B_tail=buffers_B_tail,
                            tmem_buffers_tail=tmem_buffers_tail,
                            N_TAIL=N_TAIL,
                            buffers_B_tail2=buffers_B_tail2,
                            tmem_buffers_tail2=tmem_buffers_tail2,
                            N_TAIL2=N_TAIL2,
                        )
                    else:
                        # Keep CTA1's ring-buffer position aligned with CTA0 so
                        # subsequent producer/CLC iterations derive identical
                        # buffer indices and phases, without executing MMA work.
                        smem_accum_cnt += k_tile_end - k_tile_start
                    # Both CTAs advance the logical TMEM tile counter because
                    # their epilogue and CLC tasks consume the same tile stream.
                    tmem_accum_cnt += 1
                tile_id = tlx.clc_consumer(clc_context, clc_phase_consumer, multi_ctas=NUM_CTAS == 2)
                clc_phase_consumer ^= 1

        with tlx.async_task(num_warps=1, num_regs=24):  # producer, TMA load
            (
                start_pid,
                num_pid_m,
                num_pid_n,
                num_pid_in_group,
                num_mn_tiles,
                num_tiles,
                k_tiles_total,
            ) = _core._compute_grid_info(
                M,
                N,
                K,
                BLOCK_SIZE_M,
                BLOCK_N_TILE,
                BLOCK_SIZE_K,
                GROUP_SIZE_M,
                SPLIT_K,
                NUM_CTAS,
            )

            smem_accum_cnt = 0
            tile_id = start_pid
            clc_phase_consumer = 0

            while tile_id != -1:
                k_tile_start, k_tile_end = _core._compute_k_tile_range(tile_id, num_mn_tiles, k_tiles_total, SPLIT_K)

                # Skip tiles whose split has zero K-tiles
                if SPLIT_K == 1 or k_tile_end > k_tile_start:
                    smem_accum_cnt = _core._process_tile_producer_inner(
                        tile_id=tile_id,
                        num_pid_in_group=num_pid_in_group,
                        num_pid_m=num_pid_m,
                        num_mn_tiles=num_mn_tiles,
                        GROUP_SIZE_M=GROUP_SIZE_M,
                        BLOCK_SIZE_M=BLOCK_SIZE_M,
                        BLOCK_SIZE_N=BLOCK_N0,
                        BLOCK_SIZE_K=BLOCK_SIZE_K,
                        NUM_MMA_GROUPS=NUM_MMA_GROUPS,
                        k_tile_start=k_tile_start,
                        k_tile_end=k_tile_end,
                        NUM_SMEM_BUFFERS=NUM_SMEM_BUFFERS,
                        a_desc=a_desc,
                        b_desc=b_desc,
                        buffers_A=buffers_A,
                        buffers_B=buffers_B,
                        A_smem_full_bars=A_smem_full_bars,
                        B_smem_full_bars=B_smem_full_bars,
                        A_smem_empty_bars=A_smem_empty_bars,
                        smem_accum_cnt=smem_accum_cnt,
                        NUM_CTAS=NUM_CTAS,
                        cluster_cta_rank=cluster_cta_rank,
                        SPLIT_K=SPLIT_K,
                        A_ROW_MAJOR=A_ROW_MAJOR,
                        B_ROW_MAJOR=B_ROW_MAJOR,
                        b_tail_desc=b_tail_desc,
                        buffers_B_tail=buffers_B_tail,
                        N_TAIL=N_TAIL,
                        b_tail2_desc=b_tail2_desc,
                        buffers_B_tail2=buffers_B_tail2,
                        N_TAIL2=N_TAIL2,
                    )
                tile_id = tlx.clc_consumer(clc_context, clc_phase_consumer, multi_ctas=NUM_CTAS == 2)
                clc_phase_consumer ^= 1

            if NUM_CTAS == 2:
                _core._producer_tail(A_smem_empty_bars, smem_accum_cnt, NUM_SMEM_BUFFERS, NUM_MMA_GROUPS)


#: Full autotune search space. Used by the perf caller (``space="full"``).
CONFIGS = get_cuda_autotune_config


def _smoke_configs():
    """One config per distinct lowering path, for shapes the heuristic declines."""
    base = dict(
        BLOCK_SIZE_M=128,
        BLOCK_SIZE_N=128,
        BLOCK_SIZE_K=64,
        GROUP_SIZE_M=8,
        NUM_SMEM_BUFFERS=3,
        NUM_TMEM_BUFFERS=2,
        NUM_MMA_GROUPS=1,
        EPILOGUE_SUBTILE=1,
        NUM_CTAS=1,
        SPLIT_K=1,
        INTERLEAVE_EPILOGUE=0,
        USE_WARP_BARRIER=False,
    )
    variations = [
        {},
        {"EPILOGUE_SUBTILE": 2},
        {"NUM_MMA_GROUPS": 2, "BLOCK_SIZE_M": 256},
        {"SPLIT_K": 2},
        {"NUM_CTAS": 2},
        {"INTERLEAVE_EPILOGUE": 1, "USE_WARP_BARRIER": True},
    ]
    out = []
    for delta in variations:
        kwargs = {**base, **delta}
        num_ctas = kwargs["NUM_CTAS"]
        out.append(
            triton.Config(
                kwargs,
                num_warps=4,
                num_stages=1,
                pre_hook=matmul_tma_set_block_size_hook,
                ctas_per_cga=(num_ctas, 1, 1) if num_ctas > 1 else None,
            ))
    return out


SMOKE_CONFIGS = _smoke_configs


def heuristic_config(M, N, K, *, invariance=None):
    """The shape-picked config as a one-element space, or None if it declines."""
    cfg = get_heuristic_config(M, N, K, _get_num_sms(), invariance=invariance)
    if cfg is None:
        return None
    cfg = dict(cfg)
    ctas_per_cga = cfg.pop("ctas_per_cga", None)
    pre_hook = cfg.pop("pre_hook", None) or matmul_tma_set_block_size_hook
    return [triton.Config(cfg, num_warps=4, num_stages=1, pre_hook=pre_hook, ctas_per_cga=ctas_per_cga)]


def _widen_on_empty(prune, full_space):
    """Fall back to the full space when pruning empties a reduced one.

    `preprocess_configs` is shape-dependent, so no fixed subset is guaranteed to
    survive it; without this the failure is an opaque "No valid autotuner
    configs after pruning".
    """

    def pruned(configs, named_args, **kwargs):
        out = prune(configs, named_args, **kwargs)
        if not out:
            out = prune(full_space(), named_args, **kwargs)
        return out

    return pruned


def _eligible_configs(configs, fixed):
    """Keep the single fixed SPLIT_K; the autotuner and its hooks are unchanged."""
    return [c for c in configs if c.kwargs.get("SPLIT_K", 1) == fixed]


def _filtered_full_space(fixed):
    """Full space pruned to the fixed schedule (widen fallback under invariance)."""
    return _eligible_configs(CONFIGS(), fixed)


def _tuned(space, shape=None, *, invariance=None):
    """Autotuned kernel per search space; `shape` keys only the heuristic one.

    Specs are keyed by their effective fixed schedule: every non-empty spec
    currently maps to the same `SPLIT_K`, so `dims("M")`, `dims("K")` and
    `all()` share one autotuner instead of retuning identical schedules.
    """
    return _tuned_for_fixed(space, shape, gemm_fixed_split_k(invariance))


def _evict_last_variant(config):
    # Keeping the output in L2 helps some shapes by 1-2% and costs others
    # about 0.5%, so each finalist is re-timed with it rather than doubling
    # the full space.
    return [] if config.kwargs.get("C_EVICT_LAST") else [with_kwargs(config, C_EVICT_LAST=True)]


@functools.lru_cache(maxsize=None)
def _tuned_for_fixed(space, shape, fixed):
    if space == "heuristic":
        configs = heuristic_config(*shape, invariance=None if fixed is None else _FIXED_SPEC) or SMOKE_CONFIGS()
    else:
        configs = {"full": CONFIGS, "smoke": SMOKE_CONFIGS}[space]()
    widen_space = CONFIGS
    if fixed is not None:
        configs = _eligible_configs(configs, fixed)
        widen_space = functools.partial(_filtered_full_space, fixed)
        if not configs:
            # A reduced space may hold no fixed-schedule candidate; widen now
            # rather than handing an empty space to the autotuner.
            configs = widen_space()
    return refining_autotune(
        matmul_kernel_tma_ws_blackwell,
        configs,
        key=["M", "N", "K"],
        prune_configs_by={"early_config_prune": _widen_on_empty(preprocess_configs, widen_space)},
        post_hook=reduce_post_hook,
        extra_finalists=_evict_last_variant,
    )


_tuned.cache_clear = _tuned_for_fixed.cache_clear


def mm(a, b, *, out=None, space="full", invariance=None, b_static=False):
    """Matrix multiply ``a @ b`` on Blackwell.

    `space` selects the search space -- "full" for perf, "heuristic" (one
    config) for correctness, "smoke" for path coverage. Not exposed on
    `tlx.ops.mm`. `invariance` is the resolved spec; a fixed schedule prunes
    split-K candidates from every space so the K reduction stays uniform.
    `b_static` promises that no kernel that may still be running writes B; the
    one-row GEMV then starts reading B before waiting on earlier kernels.
    """
    assert a.shape[1] == b.shape[0], "Incompatible dimensions"
    M, K = a.shape
    K, N = b.shape
    if out is not None:
        if out.shape != (M, N) or out.device != a.device or out.dtype != a.dtype or not out.is_contiguous():
            raise ValueError(f"out must be a contiguous {a.dtype} tensor with shape ({M}, {N}) on A's device")
        c = out
    else:
        c = torch.empty((M, N), device=a.device, dtype=a.dtype)

    # Decode-sized M only streams B, which the M-tiled schedule below cannot do at
    # the HBM rate. Its split-K order varies with the shape, so it is not used
    # under a fixed-schedule invariance spec.
    if gemm_fixed_split_k(invariance) is None and _gemv.eligible(a, b, out):
        return _gemv.mm(a, b, c, b_static=b_static)
    if gemm_fixed_split_k(invariance) is None and _skinny.eligible(a, b, out):
        return _skinny.mm(a, b, c, space=space)

    # A column-major operand's .T is a row-major view of the same memory, so the
    # descriptor flips and the MMA operand is recovered by a metadata-only
    # transpose. No copy.
    a_row_major = a.is_contiguous()
    b_row_major = b.is_contiguous()

    dummy_block = [1, 1]
    a_src = a if a_row_major else a.T
    b_src = b if b_row_major else b.T
    a_desc = TensorDescriptor(a_src, a_src.shape, a_src.stride(), dummy_block)
    b_desc = TensorDescriptor(b_src, b_src.shape, b_src.stride(), dummy_block)
    c_desc = TensorDescriptor(c, c.shape, c.stride(), dummy_block)

    # Dummy workspace; the pre_hook sizes a real one once SPLIT_K is known.
    workspace_desc = TensorDescriptor(c, c.shape, c.stride(), dummy_block)
    # B descriptors for the N tail pieces (narrower boxes); set by the pre_hook.
    b_tail_desc = TensorDescriptor(b_src, b_src.shape, b_src.stride(), dummy_block)
    b_tail2_desc = TensorDescriptor(b_src, b_src.shape, b_src.stride(), dummy_block)

    def grid(META):
        num_pid_m = _padded_num_pid_m(M, META["BLOCK_SIZE_M"], META["NUM_CTAS"])
        num_pid_n = triton.cdiv(N, META["BLOCK_SIZE_N"])
        return (num_pid_m * num_pid_n * META["SPLIT_K"], )

    kernel = _tuned(space, (M, N, K) if space == "heuristic" else None, invariance=invariance)
    kernel[grid](
        a_desc,
        b_desc,
        c_desc,
        workspace_desc,
        M,
        N,
        K,
        b_tail_desc=b_tail_desc,
        b_tail2_desc=b_tail2_desc,
        A_ROW_MAJOR=a_row_major,
        B_ROW_MAJOR=b_row_major,
        NUM_SMS=_get_num_sms(),
        launch_pdl=True,
    )

    # post_hook only fires while benchmarking, so reduce here for the real launch.
    split_k = kernel.best_config.kwargs.get("SPLIT_K", 1)
    if split_k > 1:
        reduce_grid = (triton.cdiv(M, 32), triton.cdiv(N, 32))
        _reduce_k_kernel[reduce_grid](
            workspace_desc.base,
            c,
            M,
            N,
            workspace_desc.base.shape[0] // split_k,
            SPLIT_K=split_k,
            BLOCK_SIZE_M=32,
            BLOCK_SIZE_N=32,
            OUTPUT_DTYPE=TORCH_DTYPE_TO_TRITON[a.dtype],
        )
    return c
