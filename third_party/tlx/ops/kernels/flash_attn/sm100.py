import copy
import functools

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
import triton.language.extra.tlx as tlx
from triton.language.extra.tlx.warp_spec import get_bufidx_phase
from triton.language.extra.cuda.inline_ptx_lib import _mul_f32x2, _fma_f32x2
from triton.language.extra.subtile_ops import _split_n_2D
from triton.language.target_info import current_target
from triton.runtime.jit import constexpr_function
from triton.tools.tensor_descriptor import TensorDescriptor

DEVICE = triton.runtime.driver.active.get_active_torch_device()


def _host_descriptor_pre_hook(nargs):
    BLOCK_M = nargs["BLOCK_M"]
    BLOCK_N = nargs["BLOCK_N"]
    HEAD_DIM = nargs["HEAD_DIM"]
    if not isinstance(nargs["desc_q"], TensorDescriptor):
        return
    NUM_MMA_GROUPS = nargs["NUM_MMA_GROUPS"]
    NUM_CTAS = nargs.get("NUM_CTAS", 1)
    BLOCK_M_SPLIT = BLOCK_M // NUM_MMA_GROUPS
    # In 2-CTA mode Q/O stay per-CTA (own M rows, full head-dim). K/V are the
    # collective-MMA B operands, split along their FREE dim and HW-reassembled:
    #   QK (contraction=HEAD_DIM): K split along BLOCK_N rows.
    #   PV (contraction=BLOCK_N):  V split along HEAD_DIM cols.
    nargs["desc_q"].block_shape = [BLOCK_M_SPLIT, HEAD_DIM]
    nargs["desc_k"].block_shape = [BLOCK_N // NUM_CTAS, HEAD_DIM]
    nargs["desc_v"].block_shape = [BLOCK_N, HEAD_DIM // NUM_CTAS]
    nargs["desc_o"].block_shape = [BLOCK_M_SPLIT, HEAD_DIM]


configs = [
    triton.Config(
        {
            "BLOCK_M": 256,
            "BLOCK_N": 128,
            "NUM_BUFFERS_Q": 1,
            "NUM_BUFFERS_KV": kv,
            "NUM_BUFFERS_QK": 1,
            "NUM_MMA_GROUPS": 2,
            "NUM_MMA_SLICES": 2,
            "GROUP_SIZE_N": grp_n,
            "RESCALE_OPT": rescale_opt,
            "USE_WHERE": where,  # used when RESCALE_OPT is True
            "USE_WARP_BARRIER": uwb,
        },
        num_stages=1,
        num_warps=4,
        pre_hook=_host_descriptor_pre_hook,
    )
    for kv in [3, 6]
    for grp_n in [1, 4]
    for (rescale_opt, where) in [(False, False), (True, False), (True, True)]
    for uwb in [False, True]
] + [
    triton.Config(
        {
            "BLOCK_M": 256,
            "BLOCK_N": 128,
            "NUM_BUFFERS_Q": 1,
            "NUM_BUFFERS_KV": kv,
            "NUM_BUFFERS_QK": 1,
            "NUM_MMA_GROUPS": 2,
            "NUM_MMA_SLICES": 2,
            "GROUP_SIZE_N": 1,
            "RESCALE_OPT": rescale_opt,
            "USE_WHERE": where,
            "USE_WARP_BARRIER": False,
            "NUM_CTAS": 2,
        },
        num_stages=1,
        num_warps=4,
        pre_hook=_host_descriptor_pre_hook,
        ctas_per_cga=(2, 1, 1),
    ) for kv in [3, 4, 5, 6, 7, 8, 9] for (rescale_opt, where) in [(False, False), (True, False), (True, True)]
]


def _bounded_hd256_descriptor(tensor, rows=1, cols=1):
    _, heads, length, width = tensor.shape
    return TensorDescriptor(tensor, tensor.shape, [heads * length * width, length * width, width, 1],
                            [1, 1, rows, cols])


def _host_descriptor_pre_hook_hd256(nargs):
    if not isinstance(nargs["desc_q"], TensorDescriptor):
        return
    block_m, block_n, head_dim = nargs["BLOCK_M"], nargs["BLOCK_N"], nargs["HEAD_DIM"]
    if nargs.get("BATCH_DESCRIPTORS", False):
        value_dim = nargs["desc_v"].shape[-1]
        nargs["desc_q"].block_shape = [1, 1, block_m, head_dim]
        nargs["desc_k"].block_shape = [1, 1, block_n // 2, head_dim]
        nargs["desc_v"].block_shape = [1, 1, block_n, value_dim // 2]
        nargs["desc_o"].block_shape = [1, 1, block_m, value_dim]
        return
    nargs["desc_q"].block_shape = [block_m, head_dim]
    nargs["desc_k"].block_shape = [block_n // 2, head_dim]
    nargs["desc_v"].block_shape = [block_n, head_dim // 2]
    nargs["desc_o"].block_shape = [block_m, head_dim]


# HEAD_DIM=256: 2-CTA, one 128-row MMA group per CTA (see _attn_fwd_ws_hd256_kernel).
configs_hd256 = [
    triton.Config(
        {
            "BLOCK_M": 128,
            "BLOCK_N": 128,
            "NUM_BUFFERS_KV": 2,
            "NUM_MMA_SLICES": slices,
            "GROUP_SIZE_N": 1,
            "RESCALE_OPT": rescale_opt,
            "NUM_CTAS": 2,
        },
        num_stages=1,
        num_warps=4,
        pre_hook=_host_descriptor_pre_hook_hd256,
        ctas_per_cga=(2, 1, 1),
    ) for slices in [2] for rescale_opt in [True, False]
]


def _causal_1cta_group_size_n(num_heads, n_ctx, block_m, head_dim):
    # Causal tiles are handed out heaviest start_m first within each group of heads, so a larger group gives a
    # shorter tail, while a group whose K/V outgrows L2 loses reuse. Measured on GB300 (Z*H 16-384, N_CTX
    # 512-1536), the best group holds about 384 tiles; multiples of 16 heads avoid a ragged last group. Long
    # sequences cap the group's K and V at 64 MB, half of L2: at N_CTX 16384 (B4 H48 D128 on GB200), 16 heads run
    # 1.3% slower than 8.
    num_pid_m = triton.cdiv(n_ctx, block_m)
    group = max(16, 384 // num_pid_m // 16 * 16)
    kv_bytes_per_head = 2 * n_ctx * head_dim * 2
    group = min(group, max(4, (64 << 20) // kv_bytes_per_head))
    return min(num_heads, group)


def prune_configs_by_hdim(configs, named_args, **kwargs):
    HEAD_DIM = kwargs["HEAD_DIM"]
    STAGE = kwargs["STAGE"]
    target_kv_buffers = 6 if HEAD_DIM == 64 else 3
    target_group_size_n = 4 if STAGE == 3 else 1
    pruned = []
    for conf in configs:
        kv = conf.kwargs.get("NUM_BUFFERS_KV", 0)
        grp_n = conf.kwargs.get("GROUP_SIZE_N", 0)
        is_2cta = conf.kwargs.get("NUM_CTAS", 1) > 1
        if is_2cta:
            # Causal runs on 1-CTA only, as in FA4: 1-CTA is faster at every shape measured (B1-4, H1-48, N_CTX
            # 1024-16384, D128 bf16 on GB200), and the kernel has no causal 2-CTA path.
            if STAGE == 3 or kv not in (3, 4, 5, 6, 7):
                continue
        else:
            if grp_n != target_group_size_n or kv != target_kv_buffers:
                continue
            if STAGE == 3 and HEAD_DIM == 128:
                g = _causal_1cta_group_size_n(named_args["Z"] * named_args["H"], kwargs["N_CTX"],
                                              conf.kwargs["BLOCK_M"], HEAD_DIM)
                conf = copy.copy(conf)
                # A 4th KV buffer (with one O staging buffer, see ONE_O) is 0.5% faster on average from N_CTX 512 to
                # 16384.
                conf.kwargs = {**conf.kwargs, "GROUP_SIZE_N": g, "NUM_BUFFERS_KV": 4}
        pruned.append(conf)
    return pruned


@triton.jit
def _rescale_acc_slices(acc_tile, alpha_1, HEAD_DIM: tl.constexpr, NUM_SLICES: tl.constexpr):
    # Scale each row of the O accumulator in TMEM by its alpha, one column slice at a time.
    for slice_id in tl.static_range(0, NUM_SLICES):
        subslice = tlx.subslice(acc_tile, HEAD_DIM * slice_id // NUM_SLICES, HEAD_DIM // NUM_SLICES)
        acc = tlx.local_load(subslice)
        tlx.local_store(subslice, _mul_f32x2(acc, alpha_1))


@triton.jit
def _get_unfused_loop_bounds(start_m, N_CTX, BLOCK_M, STAGE: tl.constexpr):
    if STAGE == 1:
        # First part of STAGE == 3 in _get_fused_loop_bounds
        lo, hi = 0, start_m * BLOCK_M
    elif STAGE == 4:
        # Causal 1-CTA: all of the tile's KV blocks in one loop; the softmax masks only each group's last block
        lo, hi = 0, (start_m + 1) * BLOCK_M
    elif STAGE == 2:
        # Second part of STAGE == 3 in _get_fused_loop_bounds
        lo, hi = start_m * BLOCK_M, (start_m + 1) * BLOCK_M
    else:
        tl.static_assert(STAGE == 3)
        # Maps to STAGE=1 in _get_fused_loop_bounds
        lo, hi = 0, N_CTX
    return lo, hi


@triton.jit
def _get_start_m_bwd(start_n, BLOCK_N1, STAGE: tl.constexpr):
    if STAGE == 1:
        return 0
    else:
        tl.static_assert(STAGE == 3)
        return start_n * BLOCK_N1


@triton.jit
def _get_unfused_bwd_loop_bounds(start_n, N_CTX, BLOCK_N1, STAGE: tl.constexpr):
    if STAGE == 1:
        # First part of STAGE == 3
        lo, hi = start_n * BLOCK_N1, (start_n + 1) * BLOCK_N1
    elif STAGE == 2:
        # Second part of STAGE == 3 in this function
        lo, hi = (start_n + 1) * BLOCK_N1, N_CTX
    else:
        tl.static_assert(STAGE == 3)
        lo, hi = 0, N_CTX
    return lo, hi


@triton.jit
def _get_fused_loop_bounds(start_m, N_CTX, BLOCK_M, STAGE: tl.constexpr):
    if STAGE == 1:
        return 0, N_CTX
    else:
        tl.static_assert(STAGE == 3)
        return 0, (start_m + 1) * BLOCK_M


@triton.jit
def _compute_offsets(
    tile_idx,
    H,
    num_pid_n,
    num_pid_in_group,
    N_CTX,
    BLOCK_M: tl.constexpr,
    STAGE: tl.constexpr,
    GROUP_SIZE_N: tl.constexpr,
):
    group_id = tile_idx // num_pid_in_group
    first_pid_n = group_id * GROUP_SIZE_N
    group_size_n = min(num_pid_n - first_pid_n, GROUP_SIZE_N)
    start_m = (tile_idx % num_pid_in_group) // group_size_n
    if STAGE == 3:
        # Causal tiles get more work as start_m grows; schedule the heaviest first so the tail is short.
        start_m = num_pid_in_group // GROUP_SIZE_N - 1 - start_m
    off_hz = first_pid_n + (tile_idx % group_size_n)
    off_z = off_hz // H
    off_h = off_hz % H
    offset_y = off_z * (N_CTX * H) + off_h * N_CTX
    qo_offset_y = offset_y + start_m * BLOCK_M
    lo, hi = _get_fused_loop_bounds(start_m, N_CTX, BLOCK_M, STAGE)
    kv_offset_y = offset_y + lo
    return start_m, off_hz, lo, hi, qo_offset_y, kv_offset_y


@triton.jit
def _mask_scalar(qk, col_limit, s, i, keep_ge: tl.constexpr):
    # Bitmask for a block of 16 elements: bit i is set iff column (s + i) >= col_limit.
    cur = max(col_limit - s, 0)
    bit = (-1 << cur) & (1 << i)
    # keep_ge=True keeps columns >= col_limit (left limit); keep_ge=False keeps
    # columns < col_limit (right limit).
    keep = (bit != 0) if keep_ge else (bit == 0)
    return tl.where(keep, qk, -float("inf"))


@triton.jit
def _mask_scalar_right(qk, col_limit, s, i):
    return _mask_scalar(qk, col_limit, s, i, False)


@triton.jit
def _mask_scalar_left(qk, col_limit, s, i):
    return _mask_scalar(qk, col_limit, s, i, True)


@triton.jit
def _apply_causal_mask(qk, col_limit, BLOCK: tl.constexpr, keep_ge: tl.constexpr = False):
    # Apply causal mask via a bitmask calculated for each block of 16 elements.
    # This allows the efficient R2P (register to predicate) instruction to be used at the SASS level.
    # Credit to Tri Dao,
    # https://github.com/Dao-AILab/flash-attention/commit/bac1001e4f6caa09d70537495d6746a685a2fa78
    #
    # NOTE: We use map_elementwise here in order to generate an interleaved sequence of instructions
    # that processes one element of qk at a time. This improves ptxas's resulting SASS.
    #
    # keep_ge=False: qk is [..., N], keep keys < col_limit (forward, right limit).
    # keep_ge=True: qk is transposed [..., M], keep queries >= col_limit
    # (backward, left limit).
    offs = tl.arange(0, BLOCK)[None, :]
    s = offs & ~0xF
    i = offs & 0xF
    if keep_ge:
        return tl.map_elementwise(_mask_scalar_left, qk, col_limit, s, i)
    return tl.map_elementwise(_mask_scalar_right, qk, col_limit, s, i)


@triton.jit
def _add_f32x2(a, b):
    return tl.inline_asm_elementwise(
        """
        {
            .reg .b64 ra, rb, rc;
            mov.b64 ra, { $2, $3 };
            mov.b64 rb, { $4, $5 };
            add.f32x2 rc, ra, rb;
            mov.b64 { $0, $1 }, rc;
        }
        """,
        "=r,=r,r,r,r,r",
        [a, b],
        dtype=tl.float32,
        is_pure=True,
        pack=2,
    )


@triton.jit
def _ex2_emu_f32x2(x):
    # FA4's exp2 emulation (flash_attn/cute/utils.py ex2_emulation_2) on the FMA pipe: split x into
    # floor + fraction with a round-down add, evaluate a degree-3 polynomial for 2^frac, and add the
    # floor into the exponent bits. After rounding to bf16 it nearly always matches MUFU ex2.
    return tl.inline_asm_elementwise(
        """
        {
            .reg .b64 l1, l2, l7, l8, l9, l10, c3, c2, c1, c0;
            .reg .f32 f1, f2;
            .reg .s32 r1, r2, r3, r4;
            max.f32 f1, $2, 0fC2FE0000;
            max.f32 f2, $3, 0fC2FE0000;
            mov.b64 l1, { f1, f2 };
            mov.b64 l2, { 0f4B400000, 0f4B400000 };
            add.rm.f32x2 l7, l1, l2;
            sub.rn.f32x2 l8, l7, l2;
            sub.rn.f32x2 l9, l1, l8;
            mov.b64 c3, { 0f3D9DF09D, 0f3D9DF09D };
            mov.b64 c2, { 0f3E6906A4, 0f3E6906A4 };
            mov.b64 c1, { 0f3F31F519, 0f3F31F519 };
            mov.b64 c0, { 0f3F800000, 0f3F800000 };
            fma.rn.f32x2 l10, l9, c3, c2;
            fma.rn.f32x2 l10, l10, l9, c1;
            fma.rn.f32x2 l10, l10, l9, c0;
            mov.b64 { r1, r2 }, l7;
            mov.b64 { r3, r4 }, l10;
            shl.b32 r1, r1, 23;
            add.s32 $0, r1, r3;
            shl.b32 r2, r2, 23;
            add.s32 $1, r2, r4;
        }
        """,
        "=r,=r,r,r",
        [x],
        dtype=tl.float32,
        is_pure=True,
        pack=2,
    )


@constexpr_function
def _fwd_has_tmem_ld_red():
    # tcgen05.ld.red: sm_103 and newer, except sm_12x (TargetFeatures::supportLdRed). With it, FuseTMemLoadReduce
    # folds a row max that directly reduces a TMEM load into the load itself.
    target = current_target()
    return target is not None and target.backend == "cuda" and target.arch >= 103 and target.arch // 10 != 12


@constexpr_function
def _fwd_p_arrives_per_warp():
    # The softmax's per-warp P arrives (#5120) were tuned on sm_100. On sm_103 the leader arrive measures 0.2%
    # faster (B4 H48 S8192 D128 bf16, config 25).
    target = current_target()
    return target is not None and target.backend == "cuda" and target.arch == 100


@constexpr_function
def _fwd_ex2_emu_freq(two_cta_hd128):
    # The softmax's ex2 emulation split, as FA4 chooses it (flash_attn/cute/config.py, select_ex2_emu and
    # SM100_TUNING), so that the forward is as accurate as FA4: 10 for 2-CTA head dim 128 (FA4's non-causal 2-CTA),
    # 16 for everything else (FA4's causal 1-CTA, and its default), and hardware exp2 throughout on the sm_103 family.
    # 16 emulates fewer exp2s than 10: on the 1-CTA forward it is no slower non-causal and is 1-3% slower causal.
    target = current_target()
    if target is not None and target.backend == "cuda" and target.arch // 10 == 10 and target.arch % 10 >= 3:
        return 0
    return 10 if two_cta_hd128 else 16


@triton.jit
def _softmax_inner_loop(
    qk_fulls,
    qk_tiles,
    p_fulls,
    acc_fulls,
    p_tiles,
    alpha_empties,
    alpha_smem,
    cid,
    accum_cnt_qk,
    tile_count,
    qk_scale,
    offs_m,
    m_i,
    l_i,
    start_m,
    N_CTX,
    out_dtype,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    NUM_MMA_SLICES: tl.constexpr,
    STAGE: tl.constexpr,
    RESCALE_OPT: tl.constexpr,
    ALPHA_BAR_ID: tl.constexpr,
    USE_2CTA: tl.constexpr = False,
    USE_WARP_BARRIER: tl.constexpr = False,
    EX2_EMU_FREQ: tl.constexpr = 0,
    EX2_EMU_START_FRG: tl.constexpr = 1,
):
    # STAGE 3 is the non-causal forward, STAGE 4 the causal one.
    tl.static_assert((STAGE == 3) or (STAGE == 4))
    lo, hi = _get_unfused_loop_bounds(start_m, N_CTX, BLOCK_M, STAGE)
    if STAGE == 4:
        # Each group of BLOCK_M // 2 rows is one KV block tall, so the tile's last KV block lies wholly above the
        # diagonal for group 0's rows: group 0 skips it (FA4 computes it), and each group's diagonal block is its last
        # one.
        tl.static_assert(BLOCK_M == 2 * BLOCK_N)
        if cid == 0:
            hi -= BLOCK_N

    for start_n in tl.range(lo, hi, BLOCK_N):
        qk_buf = cid
        qk_buf_phase = accum_cnt_qk & 1
        if STAGE == 4:
            # A tile's first block hands no alpha to the correction (alpha is 0 there and O is overwritten), so the
            # alpha slot has had one use per earlier iteration (alpha, or l at the end of a tile).
            alpha_phase = (accum_cnt_qk + 1) & 1
        else:
            # alpha_empties also completes once per tile for l, so its phase counts the tiles too.
            alpha_phase = (accum_cnt_qk + tile_count) & 1
        tlx.barrier_wait(tlx.local_view(qk_fulls, qk_buf), qk_buf_phase)
        qk = tlx.local_load(tlx.local_view(qk_tiles, qk_buf))

        if STAGE == 4:
            if start_n + BLOCK_N >= hi:
                col_limit_right = (offs_m - start_n + 1)[:, None]
                qk = _apply_causal_mask(qk, col_limit_right, BLOCK_N)

        # compute m_i, p in registers
        # update_row_max: row_max_new = _compute_row_max(qk, row_max[0])
        # -> FA4 handles one row per thread (32 threads per warp * 4)
        # -> use fmax_reduce(one row of qk, m_i[0])
        # -> m_i|m_ij = row_max[0] * scale
        # Without tcgen05.ld.red, reduce each row in 2 independent chains, like FA4's fmax_reduce (which uses 4): a
        # single chain over the row is 64 dependent 3-input maxes, and the exp2s, alpha and the first P chunk all wait
        # for it. 2 chains measured faster than 4 or 8 on sm_100. With tcgen05.ld.red (sm_103), a plain row max is
        # folded into the TMEM load of S (see _fwd_has_tmem_ld_red) and costs no instructions; the reshape for 2 chains
        # would block that, and measured 4.9% slower there. Max is exact, so the result does not change.
        if _fwd_has_tmem_ld_red():
            row_max = tl.max(qk, 1)
        else:
            row_max = tl.max(tl.max(tl.reshape(qk, [qk.shape[0], BLOCK_N // 2, 2]), 1), 1)
        if RESCALE_OPT:
            m_ij = tl.maximum(m_i, row_max)
        else:
            m_ij = tl.maximum(m_i, row_max * qk_scale)

        # -- compute correction factor
        # update_row_max: acc_scale_ = (row_max[0] - row_max_new) * scale
        # -> acc_scale = exp2(acc_scale_)
        # -> if (acc_scale_ >= -8.0):
        # ->   row_max_new = row_max[0]; acc_scale = 1.0
        # -> row_max[0] = row_max_new
        if RESCALE_OPT:
            alpha_ = (m_i - m_ij) * qk_scale  # alpha_ is 1D distributed over the warp group
            alpha = tl.math.exp2(alpha_)
            rescale_mask = alpha_ >= -8.0
            alpha = tl.where(rescale_mask, 1.0, alpha)
            m_ij = tl.where(rescale_mask, m_i, m_ij)
        else:
            alpha = tl.math.exp2(m_i - m_ij)
        # As in FA4 (sScale), hand alpha to the correction warps through SMEM and a named barrier shared by this
        # group's 128 threads and the correction's 128. The previous iteration waited for alpha_empties, so the
        # buffer is free.
        if (STAGE != 4) or (start_n != lo):
            tlx.local_store(tlx.local_view(alpha_smem, cid), alpha[:, None])
            tlx.named_barrier_arrive(ALPHA_BAR_ID + cid, 256)

        # scale_subtract_rowmax:
        # -> row_max_scaled = row_max_new * scale
        # -> s[i], s[i+1] = fma_packed_f32x2((s[i], s[i+1]), (scale, scale), (-row_max_scaled, -row_max_scaled))
        if RESCALE_OPT:
            m_scaled = m_ij * qk_scale
            qk = _fma_f32x2(qk, qk_scale, -m_scaled[:, None])
        else:
            qk = _fma_f32x2(qk, qk_scale, -m_ij[:, None])
        # Publish P in chunks of 1/2, 1/4 and 1/4 so the MMA warp starts the PV on the first half and only the last
        # quarter's MMAs trail the last exp2. P is computed and stored a quarter at a time, the first chunk as two
        # stores: ptxas keeps the alpha named-barrier arrive above in front of the first P store, so a 32-column first
        # store hands alpha to the correction after a quarter's exp2s rather than half of them. With the cross-stage
        # alpha release (see the correction), the softmax waits on that hand-off.
        tl.static_assert(NUM_MMA_SLICES == 2)
        qk_lo, qk_hi = _split_n_2D(qk, 2)
        qk_q0, qk_q1 = _split_n_2D(qk_lo, 2)
        qk_q2, qk_q3 = _split_n_2D(qk_hi, 2)
        qks = (qk_q0, qk_q1, qk_q2, qk_q3)
        p_slices = ()
        for k in tl.static_range(0, 4):
            if EX2_EMU_FREQ != 0:
                # FA4's apply_exp2_convert split: in 32-column fragments, the first EX2_EMU_START_FRG
                # and the last fragment stay on MUFU; the rest emulate the last 4 of every
                # EX2_EMU_FREQ columns. Each register's column is a compile-time constant, so the
                # select folds away.
                cols = BLOCK_N // 4 * k + tl.arange(0, BLOCK_N // 4)
                frg = cols // 32
                emu = (frg >= EX2_EMU_START_FRG) & (frg < BLOCK_N // 32 - 1) & (cols % 32 % EX2_EMU_FREQ
                                                                                >= EX2_EMU_FREQ - 4)
                p_i = tl.where(emu[None, :], _ex2_emu_f32x2(qks[k]), tl.math.exp2(qks[k]))
            else:
                p_i = tl.math.exp2(qks[k])
            # Quarters 0 and 1 fill p_tiles[2 * qk_buf] and then signal acc_fulls; quarters 2 and 3 fill the halves of
            # p_tiles[2 * qk_buf + 1] and signal p_fulls[3 * qk_buf + 1] and p_fulls[3 * qk_buf + 2]. The causal
            # forward (STAGE 4) signals acc_fulls after quarter 2 instead, so P goes out as 3/4 and 1/4 like FA4's
            # split_P_arrive (0.5-1% faster).
            tlx.local_store(
                tlx.subslice(tlx.local_view(p_tiles, qk_buf * NUM_MMA_SLICES + k // 2), BLOCK_N // 4 * (k % 2),
                             BLOCK_N // 4), p_i.to(out_dtype))
            if k >= (2 if STAGE == 4 else 1):
                if k == 1:
                    p_bar = tlx.local_view(acc_fulls, qk_buf)
                else:
                    if (STAGE == 4) and (k == 2):
                        tlx.barrier_arrive(tlx.local_view(acc_fulls, qk_buf), per_warp=(not USE_WARP_BARRIER)
                                           and _fwd_p_arrives_per_warp())
                    p_bar = tlx.local_view(p_fulls, qk_buf * 3 + k - 1)
                # On sm_100, as in FA4, each warp publishes its rows of P as soon as it has stored them, without
                # waiting for the other softmax warps (see _fwd_p_arrives_per_warp). A warp barrier already has every
                # thread arrive.
                if USE_2CTA:
                    # The TMEM store completes before this readiness token; it does
                    # not publish ordinary SMEM to the peer CTA.
                    tlx.barrier_arrive(p_bar, 1, remote_cta_rank=0, per_warp=(not USE_WARP_BARRIER)
                                       and _fwd_p_arrives_per_warp())
                else:
                    tlx.barrier_arrive(p_bar, per_warp=(not USE_WARP_BARRIER) and _fwd_p_arrives_per_warp())
            p_slices = p_slices + (p_i, )

        # As in FA4, acquire the alpha buffer for the next iteration here, off the S -> P path,
        # and do the row sum behind the wait. With the cross-stage release, S is usually ready by the time the sum
        # ends, so its latency counts: sum in FA4's fadd_reduce order, column pair g into accumulator g % 4, which
        # gives four 16-deep chains instead of one 64-deep chain.
        tlx.barrier_wait(tlx.local_view(alpha_empties, cid), alpha_phase)
        l_0 = tl.zeros([l_i.shape[0], 2], tl.float32)
        l_1 = tl.zeros([l_i.shape[0], 2], tl.float32)
        l_2 = tl.zeros([l_i.shape[0], 2], tl.float32)
        l_3 = tl.zeros([l_i.shape[0], 2], tl.float32)
        tl.static_assert(BLOCK_N % 32 == 0)
        for k in tl.static_range(0, 4):
            pairs = _split_n_2D(p_slices[k], BLOCK_N // 8)
            for g in tl.static_range(0, BLOCK_N // 8, 4):
                l_0 = _add_f32x2(l_0, pairs[g])
                l_1 = _add_f32x2(l_1, pairs[g + 1])
                l_2 = _add_f32x2(l_2, pairs[g + 2])
                l_3 = _add_f32x2(l_3, pairs[g + 3])
        # One explicit FMA after the row sum, since implicit FP fusion is off by default.
        l_i = tl.fma(l_i, alpha, tl.sum(_add_f32x2(_add_f32x2(l_0, l_1), _add_f32x2(l_2, l_3)), 1))
        m_i = m_ij
        accum_cnt_qk += 1

    return m_i, l_i, accum_cnt_qk


@triton.jit
def _softmax_inner_loop_d256(
    qk_fulls,
    qk_tiles,
    p_fulls,
    p_tiles,
    alpha_empties,
    alpha_fulls,
    alpha_tiles,
    cid,
    accum_cnt_qk,
    raw_qk_scale,
    offs_m,
    m_i,
    l_i,
    start_m,
    N_CTX,
    VALID_N_CTX: tl.constexpr,
    out_dtype,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    NUM_MMA_SLICES: tl.constexpr,
    STAGE: tl.constexpr,
    RESCALE_OPT: tl.constexpr,
    SCALAR_N: tl.constexpr,
    HAS_TAIL: tl.constexpr,
    SCALE_POSITIVE: tl.constexpr,
    USE_2CTA: tl.constexpr = False,
    S_DOUBLE_BUF: tl.constexpr = False,
):
    # D256-only clone of _softmax_inner_loop with the S double-buffer protocol:
    # one MMA group whose S tile alternates between two TMEM buffers per KV step.
    # Nonpositive scales require maxima in the scaled domain before masking.
    qk_scale = raw_qk_scale if SCALE_POSITIVE else 1.0
    # The legacy helper lacks this protocol; its barrier semantics are unchanged.
    lo, hi = _get_unfused_loop_bounds(start_m, N_CTX, BLOCK_M, STAGE)

    for start_n in tl.range(lo, hi, BLOCK_N):
        if S_DOUBLE_BUF:
            # One MMA group whose S tile alternates between two TMEM buffers per KV step.
            qk_buf = accum_cnt_qk & 1
            qk_buf_phase = (accum_cnt_qk >> 1) & 1
        else:
            qk_buf = cid
            qk_buf_phase = accum_cnt_qk & 1
        alpha_phase = qk_buf_phase
        tlx.barrier_wait(tlx.local_view(qk_fulls, qk_buf), qk_buf_phase)
        qk = tlx.local_load(tlx.local_view(qk_tiles, qk_buf))
        if not SCALE_POSITIVE:
            qk = _mul_f32x2(qk, raw_qk_scale)

        if STAGE == 2:
            col_limit_right = (offs_m - start_n + 1)[:, None]
            qk = _apply_causal_mask(qk, col_limit_right, BLOCK_N)

        if HAS_TAIL:
            # Mask invalid KV columns before row maxima and LSE. Dummy query rows
            # keep their valid-KV scores (finite softmax, cropped later); masking
            # them to -inf would produce NaNs.
            offs_n = start_n + tl.arange(0, BLOCK_N)
            qk = tl.where(offs_n[None, :] < VALID_N_CTX, qk, float("-inf"))

        # compute m_i, p in registers
        # update_row_max: row_max_new = _compute_row_max(qk, row_max[0])
        # -> FA4 handles one row per thread (32 threads per warp * 4)
        # -> use fmax_reduce(one row of qk, m_i[0])
        # -> m_i|m_ij = row_max[0] * scale
        if RESCALE_OPT:
            m_ij = tl.maximum(m_i, tl.max(qk, 1))
        else:
            m_ij = tl.maximum(m_i, tl.max(qk, 1) * qk_scale)

        # -- compute correction factor
        # update_row_max: acc_scale_ = (row_max[0] - row_max_new) * scale
        # -> acc_scale = exp2(acc_scale_)
        # -> if (acc_scale_ >= -8.0):
        # ->   row_max_new = row_max[0]; acc_scale = 1.0
        # -> row_max[0] = row_max_new
        if RESCALE_OPT:
            alpha_ = (m_i - m_ij) * qk_scale  # alpha_ is 1D distributed over the warp group
            alpha = tl.math.exp2(alpha_)
            rescale_mask = alpha_ >= -8.0
            alpha = tl.where(rescale_mask, 1.0, alpha)
            m_ij = tl.where(rescale_mask, m_i, m_ij)
        else:
            alpha = tl.math.exp2(m_i - m_ij)
        tlx.barrier_wait(tlx.local_view(alpha_empties, qk_buf), alpha_phase ^ 1)
        tlx.local_store(tlx.local_view(alpha_tiles, qk_buf), tl.join(alpha, alpha) if SCALAR_N == 2 else alpha[:, None])
        tlx.barrier_arrive(tlx.local_view(alpha_fulls, qk_buf))

        # scale_subtract_rowmax:
        # -> row_max_scaled = row_max_new * scale
        # -> s[i], s[i+1] = fma_packed_f32x2((s[i], s[i+1]), (scale, scale), (-row_max_scaled, -row_max_scaled))
        if RESCALE_OPT:
            m_scaled = m_ij * qk_scale
            qk = _fma_f32x2(qk, qk_scale, -m_scaled[:, None])
        else:
            qk = _fma_f32x2(qk, qk_scale, -m_ij[:, None])
        # apply_epx2_convert in FA4:
        # 128 elements per row is divided into 4 fragments, first fragment covers [0] to [31]
        # for last fragment, always use SFU, for first 3 fragments, elements 0 to 11 use SFU,
        # elements 12 to 15 use emulation, elements 16 to 27 use SFU, elements 28 to 31 use emulation
        # the loop is unrolled twice likely for vectorization
        qks = _split_n_2D(qk, NUM_MMA_SLICES)
        l_ij = tl.zeros_like(l_i)
        for slice_id in tl.static_range(0, NUM_MMA_SLICES):
            # prepare p for the v dot
            p_bufIdx = qk_buf * NUM_MMA_SLICES + slice_id
            p_i = tl.math.exp2(qks[slice_id])
            tlx.local_store(tlx.local_view(p_tiles, p_bufIdx), p_i.to(out_dtype))
            if USE_2CTA:
                # The TMEM store completes before this readiness token; it does
                # not publish ordinary SMEM to the peer CTA.
                tlx.barrier_arrive(
                    tlx.local_view(p_fulls, p_bufIdx),
                    1,
                    remote_cta_rank=0,
                )
            else:
                tlx.barrier_arrive(tlx.local_view(p_fulls, p_bufIdx))
            l_ij += tl.sum(p_i, 1)

        # One explicit FMA after the row sum, since implicit FP fusion is off by default.
        l_i = tl.fma(l_i, alpha, l_ij)
        m_i = m_ij
        accum_cnt_qk += 1

    return m_i, l_i, accum_cnt_qk


@triton.jit
def _fwd_load_1cta(
    tile_count,
    accum_cnt_kv,
    lo,
    hi,
    qo_offset_y,
    kv_offset_y,
    desc_q,
    desc_k,
    desc_v,
    q_tiles,
    kv_tiles,
    q_fulls,
    q_empties,
    kv_fulls,
    kv_empties,
    Q_BYTES_PER_ELEM: tl.constexpr,
    K_BYTES_PER_ELEM: tl.constexpr,
    V_BYTES_PER_ELEM: tl.constexpr,
    BLOCK_M_SPLIT: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    NUM_BUFFERS_Q: tl.constexpr,
    NUM_BUFFERS_KV: tl.constexpr,
):
    # load q0
    q_bufIdx, q_phase = get_bufidx_phase(tile_count, NUM_BUFFERS_Q)
    tlx.barrier_wait(q_empties[q_bufIdx], q_phase ^ 1)
    tlx.barrier_expect_bytes(q_fulls[q_bufIdx], Q_BYTES_PER_ELEM * BLOCK_M_SPLIT * HEAD_DIM)
    qo_offset_y_split = qo_offset_y
    tlx.async_descriptor_load(desc_q, q_tiles[q_bufIdx], [qo_offset_y_split, 0], q_fulls[q_bufIdx])

    # loop over loading k, v
    k_bufIdx, k_phase = get_bufidx_phase(accum_cnt_kv, NUM_BUFFERS_KV)
    k_empty = tlx.local_view(kv_empties, k_bufIdx)
    tlx.barrier_wait(k_empty, k_phase ^ 1)

    # load K
    k_full = tlx.local_view(kv_fulls, k_bufIdx)
    k_tile = tlx.local_view(kv_tiles, k_bufIdx)
    tlx.barrier_expect_bytes(k_full, K_BYTES_PER_ELEM * BLOCK_N * HEAD_DIM)
    tlx.async_descriptor_load(desc_k, k_tile, [kv_offset_y, 0], k_full)

    # load q1
    q_bufIdx += NUM_BUFFERS_Q
    tlx.barrier_wait(q_empties[q_bufIdx], q_phase ^ 1)
    tlx.barrier_expect_bytes(q_fulls[q_bufIdx], Q_BYTES_PER_ELEM * BLOCK_M_SPLIT * HEAD_DIM)
    qo_offset_y_split = qo_offset_y + BLOCK_M_SPLIT
    tlx.async_descriptor_load(desc_q, q_tiles[q_bufIdx], [qo_offset_y_split, 0], q_fulls[q_bufIdx])

    v_bufIdx, v_phase = get_bufidx_phase(accum_cnt_kv + 1, NUM_BUFFERS_KV)
    v_empty = tlx.local_view(kv_empties, v_bufIdx)
    tlx.barrier_wait(v_empty, v_phase ^ 1)
    # load V
    v_full = tlx.local_view(kv_fulls, v_bufIdx)
    v_tile = tlx.local_view(kv_tiles, v_bufIdx)
    tlx.barrier_expect_bytes(v_full, V_BYTES_PER_ELEM * BLOCK_N * HEAD_DIM)
    tlx.async_descriptor_load(desc_v, v_tile, [kv_offset_y, 0], v_full)

    kv_offset_y += BLOCK_N
    accum_cnt_kv += 2

    for _ in tl.range(lo + BLOCK_N, hi, BLOCK_N):
        k_bufIdx, k_phase = get_bufidx_phase(accum_cnt_kv, NUM_BUFFERS_KV)
        k_empty = tlx.local_view(kv_empties, k_bufIdx)
        tlx.barrier_wait(k_empty, k_phase ^ 1)
        # load K
        k_full = tlx.local_view(kv_fulls, k_bufIdx)
        k_tile = tlx.local_view(kv_tiles, k_bufIdx)
        tlx.barrier_expect_bytes(k_full, K_BYTES_PER_ELEM * BLOCK_N * HEAD_DIM)
        tlx.async_descriptor_load(desc_k, k_tile, [kv_offset_y, 0], k_full)

        v_bufIdx, v_phase = get_bufidx_phase(accum_cnt_kv + 1, NUM_BUFFERS_KV)
        v_empty = tlx.local_view(kv_empties, v_bufIdx)
        tlx.barrier_wait(v_empty, v_phase ^ 1)
        # load V
        v_full = tlx.local_view(kv_fulls, v_bufIdx)
        v_tile = tlx.local_view(kv_tiles, v_bufIdx)
        tlx.barrier_expect_bytes(v_full, V_BYTES_PER_ELEM * BLOCK_N * HEAD_DIM)
        tlx.async_descriptor_load(desc_v, v_tile, [kv_offset_y, 0], v_full)

        kv_offset_y += BLOCK_N
        accum_cnt_kv += 2

    return accum_cnt_kv


@triton.jit
def _fwd_mma_1cta_causal(
    tile_id,
    clc_context,
    H,
    num_pid_n,
    num_pid_in_group,
    N_CTX,
    q_tiles,
    kv_tiles,
    qk_tiles,
    p_tiles,
    acc_tiles,
    q_fulls,
    q_empties,
    kv_fulls,
    kv_empties,
    qk_fulls,
    p_fulls,
    acc_fulls,
    acc_empties,
    BLOCK_M: tl.constexpr,
    STAGE: tl.constexpr,
    GROUP_SIZE_N: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM_KV: tl.constexpr,
    NUM_BUFFERS_KV: tl.constexpr,
    NUM_MMA_SLICES: tl.constexpr,
):
    # The whole persistent MMA loop of the 1-CTA causal forward. It differs from _fwd_mma_dots_1cta in two ways.
    # Group 0 skips the tile's last KV block, which is fully masked for its rows (see _softmax_inner_loop, STAGE 4), so
    # the groups run different numbers of blocks and each keeps its own barrier phase. And the next tile's first QK0 is
    # issued right after this tile's last QK1, ahead of the last PV1, so that group 0's first softmax of the next tile
    # overlaps group 1's last softmax of this one instead of following it. Q0 is released right after the tile's last
    # QK0 so that the next Q0 has landed by then.
    tl.static_assert(BLOCK_M == 2 * BLOCK_N)
    tile_count = 0
    accum_cnt_kv = 0
    pv_cnt0 = 0
    pv_cnt1 = 0
    clc_phase_consumer = 0
    # -- q0 @ k of the first tile ----
    _, _, lo, hi, _, _ = _compute_offsets(tile_id, H, num_pid_n, num_pid_in_group, N_CTX, BLOCK_M, STAGE, GROUP_SIZE_N)
    k_bufIdx, k_phase = get_bufidx_phase(accum_cnt_kv, NUM_BUFFERS_KV)
    tlx.barrier_wait(kv_fulls[k_bufIdx], k_phase)
    tlx.barrier_wait(q_fulls[0], 0)
    tlx.async_dot(q_tiles[0], tlx.local_trans(kv_tiles[k_bufIdx]), qk_tiles[0], use_acc=False, mBarriers=[qk_fulls[0]])
    if lo + 2 * BLOCK_N >= hi:
        # A 2-block tile: that was group 0's only QK.
        tlx.tcgen05_commit(q_empties[0])
    while tile_id != -1:
        # The tile's q0 @ k is already issued.
        q_phase = tile_count & 1
        k_bufIdx, k_phase = get_bufidx_phase(accum_cnt_kv, NUM_BUFFERS_KV)
        tlx.barrier_wait(q_fulls[1], q_phase)
        tlx.async_dot(q_tiles[1], tlx.local_trans(kv_tiles[k_bufIdx]), qk_tiles[1], use_acc=False,
                      mBarriers=[qk_fulls[1], kv_empties[k_bufIdx]])
        ph0 = pv_cnt0 & 1
        ph1 = pv_cnt1 & 1
        acc_init = False
        for i in tl.range(lo + BLOCK_N, hi, BLOCK_N):
            v_bufIdx, v_phase = get_bufidx_phase(accum_cnt_kv + 1, NUM_BUFFERS_KV)
            k_bufIdx, k_phase = get_bufidx_phase(accum_cnt_kv + 2, NUM_BUFFERS_KV)
            k_tile = tlx.local_trans(kv_tiles[k_bufIdx])

            # -- p0 @ v of the previous block, then q0 @ k unless this is the tile's last block ----
            tlx.barrier_wait(kv_fulls[v_bufIdx], v_phase)
            tlx.barrier_wait(acc_fulls[0], ph0)
            tlx.async_dot(p_tiles[0], tlx.local_slice(kv_tiles[v_bufIdx], [0, 0], [BLOCK_N // 2, HEAD_DIM_KV]),
                          acc_tiles[0], use_acc=acc_init, force_async=True)
            tlx.barrier_wait(p_fulls[1], ph0)
            tlx.async_dot(tlx.subslice(p_tiles[1], 0, BLOCK_N // 4),
                          tlx.local_slice(kv_tiles[v_bufIdx], [BLOCK_N // 2, 0], [BLOCK_N // 4, HEAD_DIM_KV]),
                          acc_tiles[0], use_acc=True, force_async=True)
            # K(i) is first needed by QK0 below. Waiting for it before P[0]'s last quarter, so that PV0's last chunk and
            # QK0 issue back to back, is 0.7-1.4% faster with the cross-stage alpha release (neutral without it).
            tlx.barrier_wait(kv_fulls[k_bufIdx], k_phase)
            tlx.barrier_wait(p_fulls[2], ph0)
            tlx.async_dot(tlx.subslice(p_tiles[1], BLOCK_N // 4, BLOCK_N // 4),
                          tlx.local_slice(kv_tiles[v_bufIdx], [BLOCK_N * 3 // 4, 0], [BLOCK_N // 4, HEAD_DIM_KV]),
                          acc_tiles[0], use_acc=True, mBarriers=[], force_async=True)
            if i + BLOCK_N < hi:
                tlx.async_dot(q_tiles[0], k_tile, qk_tiles[0], use_acc=False, mBarriers=[qk_fulls[0]])
                if i + 2 * BLOCK_N >= hi:
                    # The last QK0 of this tile: free Q0 now so that the next tile's Q0 lands before it is needed.
                    tlx.tcgen05_commit(q_empties[0])
            else:
                # That was group 0's last PV: O[0] is ready for the epilogue.
                tlx.tcgen05_commit(acc_empties[0])

            # -- p1 @ v of the previous block, then q1 @ k ----
            tlx.barrier_wait(acc_fulls[1], ph1)
            tlx.async_dot(p_tiles[NUM_MMA_SLICES],
                          tlx.local_slice(kv_tiles[v_bufIdx], [0, 0], [BLOCK_N // 2, HEAD_DIM_KV]), acc_tiles[1],
                          use_acc=acc_init, force_async=True)
            tlx.barrier_wait(p_fulls[4], ph1)
            tlx.async_dot(tlx.subslice(p_tiles[NUM_MMA_SLICES + 1], 0, BLOCK_N // 4),
                          tlx.local_slice(kv_tiles[v_bufIdx], [BLOCK_N // 2, 0], [BLOCK_N // 4, HEAD_DIM_KV]),
                          acc_tiles[1], use_acc=True, force_async=True)
            tlx.barrier_wait(p_fulls[5], ph1)
            tlx.async_dot(tlx.subslice(p_tiles[NUM_MMA_SLICES + 1], BLOCK_N // 4, BLOCK_N // 4),
                          tlx.local_slice(kv_tiles[v_bufIdx], [BLOCK_N * 3 // 4, 0], [BLOCK_N // 4, HEAD_DIM_KV]),
                          acc_tiles[1], use_acc=True, mBarriers=[kv_empties[v_bufIdx]], force_async=True)
            tlx.async_dot(q_tiles[1], k_tile, qk_tiles[1], use_acc=False, mBarriers=[qk_fulls[1], kv_empties[k_bufIdx]])
            acc_init = True
            ph0 = ph0 ^ 1
            ph1 = ph1 ^ 1
            pv_cnt0 += 1
            pv_cnt1 += 1
            accum_cnt_kv += 2
        tlx.tcgen05_commit(q_empties[1])

        next_tile_id = tlx.clc_consumer(clc_context, clc_phase_consumer, multi_ctas=False)
        clc_phase_consumer ^= 1
        v_bufIdx, v_phase = get_bufidx_phase(accum_cnt_kv + 1, NUM_BUFFERS_KV)
        if next_tile_id != -1:
            # -- q0 @ k of the next tile: S[0] is free, since the PV that read P[0] was issued before ----
            _, _, lo, hi, _, _ = _compute_offsets(next_tile_id, H, num_pid_n, num_pid_in_group, N_CTX, BLOCK_M, STAGE,
                                                  GROUP_SIZE_N)
            nk_bufIdx, nk_phase = get_bufidx_phase(accum_cnt_kv + 2, NUM_BUFFERS_KV)
            tlx.barrier_wait(kv_fulls[nk_bufIdx], nk_phase)
            tlx.barrier_wait(q_fulls[0], q_phase ^ 1)
            tlx.async_dot(q_tiles[0], tlx.local_trans(kv_tiles[nk_bufIdx]), qk_tiles[0], use_acc=False,
                          mBarriers=[qk_fulls[0]])
            if lo + 2 * BLOCK_N >= hi:
                tlx.tcgen05_commit(q_empties[0])

        # -- p1 @ v of this tile's last block ----
        tlx.barrier_wait(kv_fulls[v_bufIdx], v_phase)
        tlx.barrier_wait(acc_fulls[1], ph1)
        tlx.async_dot(p_tiles[NUM_MMA_SLICES], tlx.local_slice(kv_tiles[v_bufIdx], [0, 0], [BLOCK_N // 2, HEAD_DIM_KV]),
                      acc_tiles[1], use_acc=acc_init, force_async=True)
        tlx.barrier_wait(p_fulls[4], ph1)
        tlx.async_dot(tlx.subslice(p_tiles[NUM_MMA_SLICES + 1], 0, BLOCK_N // 4),
                      tlx.local_slice(kv_tiles[v_bufIdx], [BLOCK_N // 2, 0], [BLOCK_N // 4, HEAD_DIM_KV]), acc_tiles[1],
                      use_acc=True, force_async=True)
        tlx.barrier_wait(p_fulls[5], ph1)
        tlx.async_dot(tlx.subslice(p_tiles[NUM_MMA_SLICES + 1], BLOCK_N // 4, BLOCK_N // 4),
                      tlx.local_slice(kv_tiles[v_bufIdx], [BLOCK_N * 3 // 4, 0], [BLOCK_N // 4, HEAD_DIM_KV]),
                      acc_tiles[1], use_acc=True, mBarriers=[acc_empties[1], kv_empties[v_bufIdx]], force_async=True)
        pv_cnt1 += 1
        accum_cnt_kv += 2
        tile_count += 1
        tile_id = next_tile_id


@triton.jit
def _fwd_mma_dots_1cta(
    tile_count,
    accum_cnt_kv,
    accum_cnt_qk,
    lo,
    hi,
    q_tiles,
    kv_tiles,
    qk_tiles,
    p_tiles,
    acc_tiles,
    q_fulls,
    q_empties,
    kv_fulls,
    kv_empties,
    qk_fulls,
    p_fulls,
    acc_fulls,
    acc_empties,
    BLOCK_N: tl.constexpr,
    HEAD_DIM_KV: tl.constexpr,
    NUM_BUFFERS_Q: tl.constexpr,
    NUM_BUFFERS_KV: tl.constexpr,
    NUM_MMA_SLICES: tl.constexpr,
):
    q_bufIdx, q_phase = get_bufidx_phase(tile_count, NUM_BUFFERS_Q)
    k_bufIdx, k_phase = get_bufidx_phase(accum_cnt_kv, NUM_BUFFERS_KV)

    # wait for the K and Q buffers to be populated by the producer
    tlx.barrier_wait(kv_fulls[k_bufIdx], k_phase)
    tlx.barrier_wait(q_fulls[q_bufIdx], q_phase)

    # -- compute q0 @ k and q1 @ k ----
    k_tile = tlx.local_trans(kv_tiles[k_bufIdx])
    tlx.async_dot(q_tiles[0], k_tile, qk_tiles[0], use_acc=False, mBarriers=[qk_fulls[0]])
    tlx.barrier_wait(q_fulls[q_bufIdx + NUM_BUFFERS_Q], q_phase)
    tlx.async_dot(q_tiles[1], k_tile, qk_tiles[1], use_acc=False, mBarriers=[qk_fulls[1], kv_empties[k_bufIdx]])

    _, qk_phase = get_bufidx_phase(accum_cnt_qk, 1)
    acc_init = False
    # Rotated as in FA4: each group's next QK directly follows its PV, so the loop back edge is not between the last
    # P chunk and the next S. The QK needs no wait on the softmax: it is issued after the PV that read P, which the
    # softmax wrote after loading S.
    for i in tl.range(lo + BLOCK_N, hi, BLOCK_N):
        v_bufIdx, v_phase = get_bufidx_phase(accum_cnt_kv + 1, NUM_BUFFERS_KV)
        k_bufIdx, k_phase = get_bufidx_phase(accum_cnt_kv + 2, NUM_BUFFERS_KV)
        tlx.barrier_wait(kv_fulls[k_bufIdx], k_phase)
        k_tile = tlx.local_trans(kv_tiles[k_bufIdx])

        # -- p0 @ v of the previous block, then q0 @ k ----
        tlx.barrier_wait(kv_fulls[v_bufIdx], v_phase)
        tlx.barrier_wait(acc_fulls[0], qk_phase)
        tlx.async_dot(p_tiles[0], tlx.local_slice(kv_tiles[v_bufIdx], [0, 0], [BLOCK_N // 2, HEAD_DIM_KV]),
                      acc_tiles[0], use_acc=acc_init, force_async=True)
        tlx.barrier_wait(p_fulls[1], qk_phase)
        tlx.async_dot(tlx.subslice(p_tiles[1], 0, BLOCK_N // 4),
                      tlx.local_slice(kv_tiles[v_bufIdx], [BLOCK_N // 2, 0], [BLOCK_N // 4, HEAD_DIM_KV]), acc_tiles[0],
                      use_acc=True, force_async=True)
        tlx.barrier_wait(p_fulls[2], qk_phase)
        tlx.async_dot(tlx.subslice(p_tiles[1], BLOCK_N // 4, BLOCK_N // 4),
                      tlx.local_slice(kv_tiles[v_bufIdx], [BLOCK_N * 3 // 4, 0], [BLOCK_N // 4, HEAD_DIM_KV]),
                      acc_tiles[0], use_acc=True, mBarriers=[], force_async=True)
        tlx.async_dot(q_tiles[0], k_tile, qk_tiles[0], use_acc=False, mBarriers=[qk_fulls[0]])

        # -- p1 @ v of the previous block, then q1 @ k ----
        tlx.barrier_wait(acc_fulls[1], qk_phase)
        tlx.async_dot(p_tiles[NUM_MMA_SLICES], tlx.local_slice(kv_tiles[v_bufIdx], [0, 0], [BLOCK_N // 2, HEAD_DIM_KV]),
                      acc_tiles[1], use_acc=acc_init, force_async=True)
        tlx.barrier_wait(p_fulls[4], qk_phase)
        tlx.async_dot(tlx.subslice(p_tiles[NUM_MMA_SLICES + 1], 0, BLOCK_N // 4),
                      tlx.local_slice(kv_tiles[v_bufIdx], [BLOCK_N // 2, 0], [BLOCK_N // 4, HEAD_DIM_KV]), acc_tiles[1],
                      use_acc=True, force_async=True)
        tlx.barrier_wait(p_fulls[5], qk_phase)
        tlx.async_dot(tlx.subslice(p_tiles[NUM_MMA_SLICES + 1], BLOCK_N // 4, BLOCK_N // 4),
                      tlx.local_slice(kv_tiles[v_bufIdx], [BLOCK_N * 3 // 4, 0], [BLOCK_N // 4, HEAD_DIM_KV]),
                      acc_tiles[1], use_acc=True, mBarriers=[kv_empties[v_bufIdx]], force_async=True)
        tlx.async_dot(q_tiles[1], k_tile, qk_tiles[1], use_acc=False, mBarriers=[qk_fulls[1], kv_empties[k_bufIdx]])

        acc_init = True
        qk_phase = qk_phase ^ 1
        accum_cnt_qk += 1
        accum_cnt_kv += 2

    tlx.tcgen05_commit(q_empties[q_bufIdx])
    tlx.tcgen05_commit(q_empties[q_bufIdx + NUM_BUFFERS_Q])

    # -- p0 @ v and p1 @ v of the last block ----
    v_bufIdx, v_phase = get_bufidx_phase(accum_cnt_kv + 1, NUM_BUFFERS_KV)
    tlx.barrier_wait(kv_fulls[v_bufIdx], v_phase)
    tlx.barrier_wait(acc_fulls[0], qk_phase)
    tlx.async_dot(p_tiles[0], tlx.local_slice(kv_tiles[v_bufIdx], [0, 0], [BLOCK_N // 2, HEAD_DIM_KV]), acc_tiles[0],
                  use_acc=acc_init, force_async=True)
    tlx.barrier_wait(p_fulls[1], qk_phase)
    tlx.async_dot(tlx.subslice(p_tiles[1], 0, BLOCK_N // 4),
                  tlx.local_slice(kv_tiles[v_bufIdx], [BLOCK_N // 2, 0], [BLOCK_N // 4, HEAD_DIM_KV]), acc_tiles[0],
                  use_acc=True, force_async=True)
    tlx.barrier_wait(p_fulls[2], qk_phase)
    tlx.async_dot(tlx.subslice(p_tiles[1], BLOCK_N // 4, BLOCK_N // 4),
                  tlx.local_slice(kv_tiles[v_bufIdx], [BLOCK_N * 3 // 4, 0], [BLOCK_N // 4, HEAD_DIM_KV]), acc_tiles[0],
                  use_acc=True, mBarriers=[], force_async=True)
    tlx.tcgen05_commit(acc_empties[0])
    tlx.barrier_wait(acc_fulls[1], qk_phase)
    tlx.async_dot(p_tiles[NUM_MMA_SLICES], tlx.local_slice(kv_tiles[v_bufIdx], [0, 0], [BLOCK_N // 2, HEAD_DIM_KV]),
                  acc_tiles[1], use_acc=acc_init, force_async=True)
    tlx.barrier_wait(p_fulls[4], qk_phase)
    tlx.async_dot(tlx.subslice(p_tiles[NUM_MMA_SLICES + 1], 0, BLOCK_N // 4),
                  tlx.local_slice(kv_tiles[v_bufIdx], [BLOCK_N // 2, 0], [BLOCK_N // 4, HEAD_DIM_KV]), acc_tiles[1],
                  use_acc=True, force_async=True)
    tlx.barrier_wait(p_fulls[5], qk_phase)
    tlx.async_dot(tlx.subslice(p_tiles[NUM_MMA_SLICES + 1], BLOCK_N // 4, BLOCK_N // 4),
                  tlx.local_slice(kv_tiles[v_bufIdx], [BLOCK_N * 3 // 4, 0], [BLOCK_N // 4, HEAD_DIM_KV]), acc_tiles[1],
                  use_acc=True, mBarriers=[acc_empties[1], kv_empties[v_bufIdx]], force_async=True)

    accum_cnt_qk += 1
    accum_cnt_kv += 2
    return accum_cnt_kv, accum_cnt_qk


@triton.jit
def _issue_hd256_qk(q_tile, k_tile, scores, score_ready, key_empty, mixed_qk_192: tl.constexpr):
    if mixed_qk_192:
        q_lo = tlx.local_slice(q_tile, [0, 0], [q_tile.shape[0], 128])
        k_lo = tlx.local_slice(k_tile, [0, 0], [k_tile.shape[0], 128])
        tlx.async_dot(q_lo, tlx.local_trans(k_lo), scores, use_acc=False, force_async=True, two_ctas=True)
        q_tile = tlx.local_slice(q_tile, [0, 128], [q_tile.shape[0], 64])
        k_tile = tlx.local_slice(k_tile, [0, 128], [k_tile.shape[0], 64])
    tlx.async_dot(q_tile, tlx.local_trans(k_tile), scores, use_acc=mixed_qk_192, force_async=mixed_qk_192,
                  mBarriers=[score_ready, key_empty], two_ctas=True)


@triton.jit
def _attn_fwd_ws_hd256_kernel(
    sm_scale,
    M,  #
    Z,
    H,
    desc_q,
    desc_k,
    desc_v,
    desc_o,
    N_CTX,
    VALID_N_CTX: tl.constexpr,  #
    HEAD_DIM: tl.constexpr,  #
    BLOCK_M: tl.constexpr,  #
    BLOCK_N: tl.constexpr,  #
    STAGE: tl.constexpr,  #
    NUM_BUFFERS_KV: tl.constexpr,  #
    NUM_MMA_SLICES: tl.constexpr,  #
    GROUP_SIZE_N: tl.constexpr,  #
    RESCALE_OPT: tl.constexpr,  #
    NUM_CTAS: tl.constexpr,  #
    HAS_TAIL: tl.constexpr,  #
    SCALE_POSITIVE: tl.constexpr,  #
    BATCH_DESCRIPTORS: tl.constexpr = False,
    VALUE_DIM: tl.constexpr = 256,
):
    # Two Q groups of 128 rows would need 2 * (BLOCK_N + HEAD_DIM) TMEM columns. Instead each
    # CTA runs one group and double-buffers S across KV steps: 2 * BLOCK_N + HEAD_DIM = 512.
    tl.static_assert(NUM_CTAS == 2)
    tl.static_assert(BLOCK_M == 128)
    tl.static_assert(2 * BLOCK_N + VALUE_DIM <= 512)
    NUM_S_BUFS: tl.constexpr = 2
    O_SLICES: tl.constexpr = VALUE_DIM // 64
    cluster_cta_rank = tlx.cluster_cta_rank()
    is_leader = cluster_cta_rank % 2 == 0
    HEAD_DIM_KV: tl.constexpr = VALUE_DIM // NUM_CTAS
    BLOCK_N_KV: tl.constexpr = BLOCK_N // NUM_CTAS
    EFFECTIVE_BLOCK_M: tl.constexpr = BLOCK_M * NUM_CTAS

    Q_BYTES_PER_ELEM: tl.constexpr = tlx.size_of(tlx.dtype_of(desc_q))
    K_BYTES_PER_ELEM: tl.constexpr = tlx.size_of(tlx.dtype_of(desc_k))
    V_BYTES_PER_ELEM: tl.constexpr = tlx.size_of(tlx.dtype_of(desc_v))

    start_pid = tl.program_id(0)
    num_pid_m = tl.cdiv(N_CTX, EFFECTIVE_BLOCK_M)
    num_pid_n = Z * H
    num_pid_in_group = num_pid_m * GROUP_SIZE_N

    # Q and O share one SMEM tile: Q is dead once the tile's last MMA completes.
    qo_storage = tlx.storage_alias_spec(storage=tlx.storage_kind.smem)
    qo_tiles = tlx.local_alloc((BLOCK_M, HEAD_DIM), tlx.dtype_of(desc_q), 1, reuse=qo_storage)
    o_tiles = tlx.local_alloc((BLOCK_M, VALUE_DIM), tlx.dtype_of(desc_o), 1, reuse=qo_storage)
    qo_storage.set_buffer_overlap(tlx.reuse_group(qo_tiles, o_tiles, group_type=tlx.reuse_group_type.shared))
    k_tiles = tlx.local_alloc((BLOCK_N_KV, HEAD_DIM), tlx.dtype_of(desc_k), NUM_BUFFERS_KV)
    v_tiles = tlx.local_alloc((BLOCK_N, HEAD_DIM_KV), tlx.dtype_of(desc_v), NUM_BUFFERS_KV)

    q_fulls = tlx.alloc_barriers(num_barriers=1)
    q_empties = tlx.alloc_barriers(num_barriers=1)
    k_fulls = tlx.alloc_barriers(num_barriers=NUM_BUFFERS_KV)
    k_empties = tlx.alloc_barriers(num_barriers=NUM_BUFFERS_KV)
    v_fulls = tlx.alloc_barriers(num_barriers=NUM_BUFFERS_KV)
    v_empties = tlx.alloc_barriers(num_barriers=NUM_BUFFERS_KV)
    o_empties = tlx.alloc_barriers(num_barriers=1)

    qk_storage_alias = tlx.storage_alias_spec(storage=tlx.storage_kind.tmem)
    qk_tiles = tlx.local_alloc((BLOCK_M, BLOCK_N), tl.float32, NUM_S_BUFS, tlx.storage_kind.tmem,
                               reuse=qk_storage_alias)
    p_tiles = tlx.local_alloc((BLOCK_M, BLOCK_N // NUM_MMA_SLICES), tlx.dtype_of(desc_v), NUM_S_BUFS * NUM_MMA_SLICES,
                              tlx.storage_kind.tmem, reuse=qk_storage_alias)
    alpha_tiles = tlx.local_alloc((BLOCK_M, 1), tl.float32, NUM_S_BUFS, tlx.storage_kind.tmem, reuse=qk_storage_alias)
    l_tiles = tlx.local_alloc((BLOCK_M, 1), tl.float32, NUM_S_BUFS, tlx.storage_kind.tmem, reuse=qk_storage_alias)
    m_tiles = tlx.local_alloc((BLOCK_M, 1), tl.float32, NUM_S_BUFS, tlx.storage_kind.tmem, reuse=qk_storage_alias)
    qk_storage_alias.set_buffer_overlap(
        tlx.reuse_group(
            qk_tiles,
            tlx.reuse_group(
                tlx.reuse_group(p_tiles, group_size=NUM_MMA_SLICES),
                alpha_tiles,
                l_tiles,
                m_tiles,
                group_type=tlx.reuse_group_type.distinct,
            ),
            group_type=tlx.reuse_group_type.shared,
        ))
    acc_tiles = tlx.local_alloc((BLOCK_M, VALUE_DIM), tl.float32, 1, tlx.storage_kind.tmem)

    qk_fulls = tlx.alloc_barriers(num_barriers=NUM_S_BUFS)
    # QK(j + 1) is issued before PV(j), so a QK completion no longer implies the previous PV
    # has finished writing O. pv_done tracks PV completion for the correction group.
    pv_done = tlx.alloc_barriers(num_barriers=1)
    # Committed after a tile's last PV. The epilogue cannot use pv_done for this: pv_done may then be zero, one or
    # two phases behind, which a parity wait cannot tell apart.
    o_ready = tlx.alloc_barriers(num_barriers=1)
    p_fulls = tlx.alloc_barriers(num_barriers=NUM_S_BUFS * NUM_MMA_SLICES, arrive_count=NUM_CTAS)
    # Two buffers, one per step parity. One would also do: the correction group arrives for step j + 1 only after
    # PV(j) completed, and the MMA group issues PV(j) only after waiting for step j.
    acc_fulls = tlx.alloc_barriers(num_barriers=2, arrive_count=NUM_CTAS)
    alpha_fulls = tlx.alloc_warp_barrier(num_barriers=NUM_S_BUFS, num_warps=4)
    alpha_empties = tlx.alloc_warp_barrier(num_barriers=NUM_S_BUFS, num_warps=4)
    l_fulls = tlx.alloc_warp_barrier(num_barriers=1, num_warps=4)
    o_fulls = tlx.alloc_warp_barrier(num_barriers=1, num_warps=4)

    # CLC consumers per CTA: correction, softmax, mma, load, epilog.
    # USE_CLC=False (S200-only diagnostic control): each CTA processes only its
    # own start_pid tile; producer/consume calls are compiled out. The context
    # is still created so no name is undefined in inactive constexpr branches.
    clc_context = tlx.clc_create_context(num_consumers=5 * NUM_CTAS)
    tlx.fence_mbarrier_init_cluster()

    with tlx.async_tasks():
        # correction group
        with tlx.async_task("default"):
            accum_cnt = 0
            tile_count = 0
            tile_id = start_pid
            clc_phase_producer = 1
            clc_phase_consumer = 0
            while tile_id != -1:
                tlx.clc_producer(clc_context, clc_phase_producer, multi_ctas=True)
                clc_phase_producer ^= 1
                start_m, off_hz, lo, hi, qo_offset_y, kv_offset_y = _compute_offsets(
                    tile_id // NUM_CTAS, H, num_pid_n, num_pid_in_group, N_CTX, EFFECTIVE_BLOCK_M, STAGE, GROUP_SIZE_N)
                tile_first_cnt = accum_cnt
                for _ in tl.range(lo, hi, BLOCK_N):
                    s_buf = accum_cnt & 1
                    s_phase = (accum_cnt >> 1) & 1
                    tlx.barrier_wait(alpha_fulls[s_buf], s_phase)
                    alpha_1 = tlx.local_load(alpha_tiles[s_buf])
                    tlx.barrier_arrive(alpha_empties[s_buf])
                    # The tile's first PV overwrites O (use_acc=False), so it needs no rescale. Each warp decides
                    # for its own 32 rows, as FA4 does: rescale only if some row's alpha dropped below 1. The warps
                    # need not agree.
                    if RESCALE_OPT:
                        do_rescale = (accum_cnt != tile_first_cnt) & tlx.warp_any(alpha_1 < 1.0)
                    else:
                        do_rescale = accum_cnt != tile_first_cnt
                    # Every warp waits for PV(j - 1), even one that skips the rescale, and the warps then meet at a
                    # CTA barrier. Membar puts a CTA barrier between an mbarrier wait and the next write that might
                    # signal another partition, here the rescale's first TMEM store. If only the rescaling warps
                    # waited, that barrier would sit on their path alone, which the other warps never reach. The
                    # explicit barrier also keeps it out of the predicated region below, which rejects it. Measured
                    # with ncu on the D256 shapes, this is 0.5-3.0% faster than making the warps agree on the rescale
                    # again through a cross-warp reduction.
                    # QK(j) completing implies PV(j - 2) completed, so only PV(j - 1) can still be in flight and this
                    # parity wait is unambiguous. On a tile's first step the epilogue has already waited for the
                    # previous tile's last PV through o_ready, and on the very first step parity 1 passes on the
                    # fresh barrier.
                    tlx.barrier_wait(pv_done[0], (accum_cnt - 1) & 1)
                    tl.debug_barrier()
                    # The warps may disagree on do_rescale, so the rescale runs in a per-warp predicated region,
                    # where the compiler rejects any CTA barrier.
                    tlx.warp_predicate(do_rescale, (), _rescale_acc_slices,
                                       args=(acc_tiles[0], alpha_1, VALUE_DIM, O_SLICES), wave_uniform=True)
                    tlx.barrier_arrive(acc_fulls[accum_cnt & 1], 1, remote_cta_rank=0)
                    accum_cnt += 1

                # epilogue
                _, phase = get_bufidx_phase(tile_count, 1)
                last_buf = (accum_cnt - 1) & 1
                tlx.barrier_wait(l_fulls[0], phase)
                l = tlx.local_load(l_tiles[last_buf])
                m = tlx.local_load(m_tiles[last_buf])
                if RESCALE_OPT and SCALE_POSITIVE:
                    m = tl.fma(m * sm_scale, 1.44269504, tl.math.log2(l))
                else:
                    m += tl.math.log2(l)
                offs_m = start_m * EFFECTIVE_BLOCK_M + cluster_cta_rank * BLOCK_M + tl.arange(0, BLOCK_M)
                tl.store(M + off_hz * N_CTX + offs_m, tl.reshape(m, [BLOCK_M]), mask=offs_m < N_CTX)

                tlx.barrier_wait(o_ready[0], phase)
                tlx.barrier_wait(o_empties[0], phase ^ 1)
                scale = 1 / l
                for slice_id in tl.static_range(0, O_SLICES):
                    subslice = tlx.subslice(acc_tiles[0], VALUE_DIM * slice_id // O_SLICES, VALUE_DIM // O_SLICES)
                    acc = _mul_f32x2(tlx.local_load(subslice), scale)
                    subslice_o = tlx.local_slice(o_tiles[0], [0, VALUE_DIM * slice_id // O_SLICES],
                                                 [BLOCK_M, VALUE_DIM // O_SLICES])
                    tlx.local_store(subslice_o, acc.to(tlx.dtype_of(desc_o)))
                tlx.barrier_arrive(o_fulls[0])

                tile_count += 1
                tile_id = tlx.clc_consumer(clc_context, clc_phase_consumer, multi_ctas=True)
                clc_phase_consumer ^= 1

        # softmax group
        with tlx.async_task(num_warps=4, registers=256):
            accum_cnt_qk = 0
            tile_id = start_pid
            clc_phase_consumer = 0
            while tile_id != -1:
                start_m, off_hz, lo, hi, qo_offset_y, kv_offset_y = _compute_offsets(
                    tile_id // NUM_CTAS, H, num_pid_n, num_pid_in_group, N_CTX, EFFECTIVE_BLOCK_M, STAGE, GROUP_SIZE_N)
                m_i = tl.zeros([BLOCK_M], dtype=tl.float32) - float("inf")
                l_i = tl.zeros([BLOCK_M], dtype=tl.float32) + 1.0
                qk_scale = sm_scale
                qk_scale *= 1.44269504  # 1/log(2)
                p_dtype = tlx.dtype_of(desc_v)
                offs_m = start_m * EFFECTIVE_BLOCK_M + cluster_cta_rank * BLOCK_M + tl.arange(0, BLOCK_M)
                if STAGE & 1:
                    m_i, l_i, accum_cnt_qk = _softmax_inner_loop_d256(
                        qk_fulls, qk_tiles, p_fulls, p_tiles, alpha_empties, alpha_fulls, alpha_tiles, 0, accum_cnt_qk,
                        qk_scale, offs_m, m_i, l_i, start_m, N_CTX, VALID_N_CTX, p_dtype, EFFECTIVE_BLOCK_M, BLOCK_N,
                        NUM_MMA_SLICES, STAGE=4 - STAGE, RESCALE_OPT=RESCALE_OPT, SCALAR_N=1, HAS_TAIL=HAS_TAIL,
                        SCALE_POSITIVE=SCALE_POSITIVE, USE_2CTA=True, S_DOUBLE_BUF=True)
                if STAGE & 2:
                    m_i, l_i, accum_cnt_qk = _softmax_inner_loop_d256(
                        qk_fulls, qk_tiles, p_fulls, p_tiles, alpha_empties, alpha_fulls, alpha_tiles, 0, accum_cnt_qk,
                        qk_scale, offs_m, m_i, l_i, start_m, N_CTX, VALID_N_CTX, p_dtype, EFFECTIVE_BLOCK_M, BLOCK_N,
                        NUM_MMA_SLICES, STAGE=2, RESCALE_OPT=RESCALE_OPT, SCALAR_N=1, HAS_TAIL=HAS_TAIL,
                        SCALE_POSITIVE=SCALE_POSITIVE, USE_2CTA=True, S_DOUBLE_BUF=True)
                # l/m sit beside P in the last S buffer. The next QK into that buffer waits for this
                # tile's O store (Q and O share SMEM), which follows the correction group's read.
                last_buf = (accum_cnt_qk - 1) & 1
                tlx.local_store(l_tiles[last_buf], l_i[:, None])
                tlx.local_store(m_tiles[last_buf], m_i[:, None])
                tlx.barrier_arrive(l_fulls[0])
                tile_id = tlx.clc_consumer(clc_context, clc_phase_consumer, multi_ctas=True)
                clc_phase_consumer ^= 1

        # mma group
        with tlx.async_task(num_warps=1, registers=24):
            accum_cnt_kv = 0
            accum_cnt_qk = 0
            tile_count = 0
            tile_id = start_pid
            clc_phase_consumer = 0
            while tile_id != -1:
                if is_leader:
                    _, _, lo, hi, _, _ = _compute_offsets(tile_id // NUM_CTAS, H, num_pid_n, num_pid_in_group, N_CTX,
                                                          EFFECTIVE_BLOCK_M, STAGE, GROUP_SIZE_N)
                    _, q_phase = get_bufidx_phase(tile_count, 1)
                    tlx.barrier_wait(q_fulls[0], q_phase)

                    k_buf, k_phase = get_bufidx_phase(accum_cnt_kv, NUM_BUFFERS_KV)
                    tlx.barrier_wait(k_fulls[k_buf], k_phase)
                    s_buf = accum_cnt_qk & 1
                    _issue_hd256_qk(qo_tiles[0], k_tiles[k_buf], qk_tiles[s_buf], qk_fulls[s_buf], k_empties[k_buf],
                                    VALUE_DIM != HEAD_DIM)
                    pv_kv = accum_cnt_kv
                    pv_cnt = accum_cnt_qk
                    accum_cnt_kv += 1
                    accum_cnt_qk += 1
                    acc_init = False

                    for _ in tl.range(lo + BLOCK_N, hi, BLOCK_N):
                        k_buf, k_phase = get_bufidx_phase(accum_cnt_kv, NUM_BUFFERS_KV)
                        tlx.barrier_wait(k_fulls[k_buf], k_phase)
                        s_buf = accum_cnt_qk & 1
                        _issue_hd256_qk(qo_tiles[0], k_tiles[k_buf], qk_tiles[s_buf], qk_fulls[s_buf], k_empties[k_buf],
                                        VALUE_DIM != HEAD_DIM)

                        # -- PV for the previous KV step --
                        v_buf, v_phase = get_bufidx_phase(pv_kv, NUM_BUFFERS_KV)
                        p_buf = pv_cnt & 1
                        p_phase = (pv_cnt >> 1) & 1
                        tlx.barrier_wait(v_fulls[v_buf], v_phase)
                        tlx.barrier_wait(acc_fulls[pv_cnt & 1], (pv_cnt >> 1) & 1)
                        for slice_id in tl.static_range(0, NUM_MMA_SLICES):
                            tlx.barrier_wait(p_fulls[p_buf * NUM_MMA_SLICES + slice_id], p_phase)
                            v_slice = tlx.local_slice(v_tiles[v_buf], [BLOCK_N * slice_id // NUM_MMA_SLICES, 0],
                                                      [BLOCK_N // NUM_MMA_SLICES, HEAD_DIM_KV])
                            use_acc = acc_init if slice_id == 0 else True
                            mBarriers = [v_empties[v_buf], pv_done[0]] if slice_id == NUM_MMA_SLICES - 1 else []
                            tlx.async_dot(p_tiles[p_buf * NUM_MMA_SLICES + slice_id], v_slice, acc_tiles[0],
                                          use_acc=use_acc, mBarriers=mBarriers, force_async=True, two_ctas=True)
                        acc_init = True
                        pv_kv = accum_cnt_kv
                        pv_cnt = accum_cnt_qk
                        accum_cnt_kv += 1
                        accum_cnt_qk += 1

                    tlx.tcgen05_commit(q_empties[0], two_ctas=True)

                    v_buf, v_phase = get_bufidx_phase(pv_kv, NUM_BUFFERS_KV)
                    p_buf = pv_cnt & 1
                    p_phase = (pv_cnt >> 1) & 1
                    tlx.barrier_wait(v_fulls[v_buf], v_phase)
                    tlx.barrier_wait(acc_fulls[pv_cnt & 1], (pv_cnt >> 1) & 1)
                    for slice_id in tl.static_range(0, NUM_MMA_SLICES):
                        tlx.barrier_wait(p_fulls[p_buf * NUM_MMA_SLICES + slice_id], p_phase)
                        v_slice = tlx.local_slice(v_tiles[v_buf], [BLOCK_N * slice_id // NUM_MMA_SLICES, 0],
                                                  [BLOCK_N // NUM_MMA_SLICES, HEAD_DIM_KV])
                        use_acc = acc_init if slice_id == 0 else True
                        mBarriers = [v_empties[v_buf], pv_done[0]] if slice_id == NUM_MMA_SLICES - 1 else []
                        tlx.async_dot(p_tiles[p_buf * NUM_MMA_SLICES + slice_id], v_slice, acc_tiles[0],
                                      use_acc=use_acc, mBarriers=mBarriers, force_async=True, two_ctas=True)
                    tlx.tcgen05_commit(o_ready[0], two_ctas=True)
                tile_count += 1
                tile_id = tlx.clc_consumer(clc_context, clc_phase_consumer, multi_ctas=True)
                clc_phase_consumer ^= 1

        # load
        with tlx.async_task(num_warps=1, registers=24):
            accum_cnt_kv = 0
            tile_count = 0
            tile_id = start_pid
            clc_phase_consumer = 0
            while tile_id != -1:
                start_m, off_hz, lo, hi, qo_offset_y, kv_offset_y = _compute_offsets(
                    tile_id // NUM_CTAS, H, num_pid_n, num_pid_in_group, N_CTX, EFFECTIVE_BLOCK_M, STAGE, GROUP_SIZE_N)
                if BATCH_DESCRIPTORS:
                    off_z = off_hz // H
                    off_h = off_hz % H
                _, phase = get_bufidx_phase(tile_count, 1)
                tlx.barrier_wait(o_empties[0], phase ^ 1)
                tlx.barrier_wait(q_empties[0], phase ^ 1)
                if is_leader:
                    tlx.barrier_expect_bytes(q_fulls[0], Q_BYTES_PER_ELEM * BLOCK_M * HEAD_DIM * NUM_CTAS)
                if BATCH_DESCRIPTORS:
                    q_row = start_m * EFFECTIVE_BLOCK_M + cluster_cta_rank * BLOCK_M
                    tlx.async_descriptor_load(desc_q, qo_tiles[0], [off_z, off_h, q_row, 0], q_fulls[0],
                                              two_ctas=tl.constexpr(True))
                else:
                    tlx.async_descriptor_load(desc_q, qo_tiles[0], [qo_offset_y + cluster_cta_rank * BLOCK_M, 0],
                                              q_fulls[0], two_ctas=tl.constexpr(True))
                kv_row = lo
                for _ in tl.range(lo, hi, BLOCK_N):
                    kv_buf, kv_phase = get_bufidx_phase(accum_cnt_kv, NUM_BUFFERS_KV)
                    tlx.barrier_wait(k_empties[kv_buf], kv_phase ^ 1)
                    if is_leader:
                        tlx.barrier_expect_bytes(k_fulls[kv_buf], K_BYTES_PER_ELEM * BLOCK_N_KV * HEAD_DIM * NUM_CTAS)
                    if BATCH_DESCRIPTORS:
                        tlx.async_descriptor_load(desc_k, k_tiles[kv_buf],
                                                  [off_z, off_h, kv_row + cluster_cta_rank * BLOCK_N_KV, 0],
                                                  k_fulls[kv_buf], two_ctas=tl.constexpr(True))
                    else:
                        tlx.async_descriptor_load(desc_k, k_tiles[kv_buf],
                                                  [kv_offset_y + cluster_cta_rank * BLOCK_N_KV, 0], k_fulls[kv_buf],
                                                  two_ctas=tl.constexpr(True))
                    tlx.barrier_wait(v_empties[kv_buf], kv_phase ^ 1)
                    if is_leader:
                        tlx.barrier_expect_bytes(v_fulls[kv_buf], V_BYTES_PER_ELEM * BLOCK_N * VALUE_DIM)
                    if BATCH_DESCRIPTORS:
                        tlx.async_descriptor_load(desc_v, v_tiles[kv_buf],
                                                  [off_z, off_h, kv_row, cluster_cta_rank * HEAD_DIM_KV],
                                                  v_fulls[kv_buf], two_ctas=tl.constexpr(True))
                    else:
                        tlx.async_descriptor_load(desc_v, v_tiles[kv_buf],
                                                  [kv_offset_y, cluster_cta_rank * HEAD_DIM_KV], v_fulls[kv_buf],
                                                  two_ctas=tl.constexpr(True))
                    kv_row += BLOCK_N
                    kv_offset_y += BLOCK_N
                    accum_cnt_kv += 1
                tile_count += 1
                tile_id = tlx.clc_consumer(clc_context, clc_phase_consumer, multi_ctas=True)
                clc_phase_consumer ^= 1

        # epilog group
        with tlx.async_task(num_warps=1, registers=24):
            tile_count = 0
            tile_id = start_pid
            clc_phase_consumer = 0
            while tile_id != -1:
                start_m, off_hz, _, _, qo_offset_y, _ = _compute_offsets(tile_id // NUM_CTAS, H, num_pid_n,
                                                                         num_pid_in_group, N_CTX, EFFECTIVE_BLOCK_M,
                                                                         STAGE, GROUP_SIZE_N)
                if BATCH_DESCRIPTORS:
                    off_z = off_hz // H
                    off_h = off_hz % H
                # Consume the next tile id before storing O: the CLC producer waits for every consumer,
                # so consuming after the store would hold the next tile's correction behind it.
                next_tile_id = tlx.clc_consumer(clc_context, clc_phase_consumer, multi_ctas=True)
                clc_phase_consumer ^= 1
                _, phase = get_bufidx_phase(tile_count, 1)
                tlx.barrier_wait(o_fulls[0], phase)
                if start_m * EFFECTIVE_BLOCK_M + cluster_cta_rank * BLOCK_M < N_CTX:
                    if BATCH_DESCRIPTORS:
                        o_row = start_m * EFFECTIVE_BLOCK_M + cluster_cta_rank * BLOCK_M
                        tlx.async_descriptor_store(desc_o, o_tiles[0], [off_z, off_h, o_row, 0])
                    else:
                        tlx.async_descriptor_store(desc_o, o_tiles[0], [qo_offset_y + cluster_cta_rank * BLOCK_M, 0])
                    tlx.async_descriptor_store_wait(0)
                tlx.barrier_arrive(o_empties[0])
                tile_count += 1
                tile_id = next_tile_id


@triton.jit
def _attn_fwd_ws(sm_scale, M,  #
                 Z, H, desc_q, desc_k, desc_v, desc_o, N_CTX,  #
                 HEAD_DIM: tl.constexpr,  #
                 BLOCK_M: tl.constexpr,  #
                 BLOCK_N: tl.constexpr,  #
                 STAGE: tl.constexpr,  #
                 NUM_BUFFERS_Q: tl.constexpr,  #
                 NUM_BUFFERS_KV: tl.constexpr,  #
                 NUM_BUFFERS_QK: tl.constexpr,  #
                 NUM_MMA_GROUPS: tl.constexpr,  #
                 NUM_MMA_SLICES: tl.constexpr,  #
                 GROUP_SIZE_N: tl.constexpr,  #
                 RESCALE_OPT: tl.constexpr,  #
                 USE_WHERE: tl.constexpr,  #
                 USE_WARP_BARRIER: tl.constexpr,  #
                 NUM_CTAS: tl.constexpr = 1,  #
                 ):
    _attn_fwd_ws_kernel(sm_scale, M, Z, H, desc_q, desc_k, desc_v, desc_o, N_CTX, HEAD_DIM, BLOCK_M, BLOCK_N, STAGE,
                        NUM_BUFFERS_Q, NUM_BUFFERS_KV, NUM_BUFFERS_QK, NUM_MMA_GROUPS, NUM_MMA_SLICES, GROUP_SIZE_N,
                        RESCALE_OPT, USE_WHERE, USE_WARP_BARRIER, NUM_CTAS)


@triton.jit
def _attn_fwd_ws_kernel(sm_scale, M,  #
                        Z, H, desc_q, desc_k, desc_v, desc_o, N_CTX,  #
                        HEAD_DIM: tl.constexpr,  #
                        BLOCK_M: tl.constexpr,  #
                        BLOCK_N: tl.constexpr,  #
                        STAGE: tl.constexpr,  #
                        NUM_BUFFERS_Q: tl.constexpr,  #
                        NUM_BUFFERS_KV: tl.constexpr,  #
                        NUM_BUFFERS_QK: tl.constexpr,  #
                        NUM_MMA_GROUPS: tl.constexpr,  #
                        NUM_MMA_SLICES: tl.constexpr,  #
                        GROUP_SIZE_N: tl.constexpr,  #
                        RESCALE_OPT: tl.constexpr,  #
                        USE_WHERE: tl.constexpr,  #
                        USE_WARP_BARRIER: tl.constexpr,  #
                        NUM_CTAS: tl.constexpr = 1,  #
                        ):
    tl.static_assert(NUM_MMA_GROUPS == 2)
    tl.static_assert(NUM_BUFFERS_QK == 1)
    tl.static_assert(NUM_BUFFERS_Q == 1)

    USE_2CTA: tl.constexpr = NUM_CTAS == 2
    # The causal forward runs on 1-CTA only (see prune_configs_by_hdim). It has its own MMA loop
    # (_fwd_mma_1cta_causal) and one softmax loop over all of a tile's blocks (STAGE 4), in which group 0 skips the
    # block that is fully masked for its rows, and its epilogue frees O for the next tile's first PV.
    CAUSAL: tl.constexpr = STAGE == 3
    tl.static_assert(not (CAUSAL and USE_2CTA))
    cluster_cta_rank = tlx.cluster_cta_rank() if USE_2CTA else 0
    is_leader = (not USE_2CTA) or (cluster_cta_rank % 2 == 0)

    BLOCK_M_SPLIT: tl.constexpr = BLOCK_M // 2
    tl.static_assert(NUM_MMA_GROUPS == 2)
    NUM_GROUPS_PER_CTA: tl.constexpr = NUM_MMA_GROUPS
    # Per-CTA head-dim of the multicast K/V (B) operands: the collective 2-CTA
    # MMA reassembles the full HEAD_DIM contraction from both CTAs' halves.
    HEAD_DIM_KV: tl.constexpr = HEAD_DIM // NUM_CTAS
    # Effective M-block: 2-CTA covers BLOCK_M * NUM_CTAS total Q rows per work tile.
    EFFECTIVE_BLOCK_M: tl.constexpr = BLOCK_M * NUM_CTAS

    # Compute bytes per element for each tensor type
    Q_BYTES_PER_ELEM: tl.constexpr = tlx.size_of(tlx.dtype_of(desc_q))
    K_BYTES_PER_ELEM: tl.constexpr = tlx.size_of(tlx.dtype_of(desc_k))
    V_BYTES_PER_ELEM: tl.constexpr = tlx.size_of(tlx.dtype_of(desc_v))
    qk_dtype = tl.float32

    # original grid
    #   triton.cdiv(q.shape[2], META["BLOCK_M"]),
    #   q.shape[0] * q.shape[1],
    start_pid = tl.program_id(0)
    num_pid_m = tl.cdiv(N_CTX, EFFECTIVE_BLOCK_M)
    num_pid_n = Z * H
    num_pid_in_group = num_pid_m * GROUP_SIZE_N

    # allocate SMEM buffers and barriers
    NUM_Q_BUFS: tl.constexpr = NUM_GROUPS_PER_CTA * NUM_BUFFERS_Q
    # With more than 3 KV buffers, 2-CTA SMEM only fits if the epilogue output tile
    # shares Q's backing. That serializes the next tile's Q load behind this tile's
    # O store, so O gets its own buffer whenever it fits.
    QO_ALIAS: tl.constexpr = USE_2CTA and NUM_BUFFERS_KV > 3
    # Causal with 4 KV buffers: the two groups take turns in one O staging buffer, which makes room for the 4th.
    ONE_O: tl.constexpr = CAUSAL and (NUM_BUFFERS_KV == 4)
    BLOCK_N_KV: tl.constexpr = BLOCK_N // NUM_CTAS
    if QO_ALIAS:
        qo_smem_alias = tlx.storage_alias_spec(storage=tlx.storage_kind.smem)
        q_tiles = tlx.local_alloc((BLOCK_M_SPLIT, HEAD_DIM), tlx.dtype_of(desc_q), NUM_Q_BUFS, reuse=qo_smem_alias)
        o_tiles = tlx.local_alloc((BLOCK_M_SPLIT, HEAD_DIM), tlx.dtype_of(desc_o), NUM_GROUPS_PER_CTA,
                                  reuse=qo_smem_alias)
        qo_smem_alias.set_buffer_overlap(tlx.reuse_group(q_tiles, o_tiles, group_type=tlx.reuse_group_type.shared))
    else:
        q_tiles = tlx.local_alloc((BLOCK_M_SPLIT, HEAD_DIM), tlx.dtype_of(desc_q), NUM_Q_BUFS)
        o_tiles = tlx.local_alloc((BLOCK_M_SPLIT, HEAD_DIM), tlx.dtype_of(desc_o), 1 if ONE_O else NUM_GROUPS_PER_CTA)
    if USE_2CTA:
        # Separate k_tiles and v_tiles. K loaded as (N/2, D), local_trans to (D, N/2).
        # V loaded as (N, D/2).
        k_tiles = tlx.local_alloc((BLOCK_N_KV, HEAD_DIM), tlx.dtype_of(desc_k), NUM_BUFFERS_KV)
        v_tiles = tlx.local_alloc((BLOCK_N, HEAD_DIM_KV), tlx.dtype_of(desc_v), NUM_BUFFERS_KV)
    else:
        kv_tiles = tlx.local_alloc((BLOCK_N, HEAD_DIM), tlx.dtype_of(desc_k), NUM_BUFFERS_KV)

    q_fulls = tlx.alloc_barriers(num_barriers=NUM_Q_BUFS)
    q_empties = tlx.alloc_barriers(num_barriers=NUM_Q_BUFS)
    if USE_2CTA:
        k_fulls = tlx.alloc_barriers(num_barriers=NUM_BUFFERS_KV)
        k_empties = tlx.alloc_barriers(num_barriers=NUM_BUFFERS_KV)
        v_fulls = tlx.alloc_barriers(num_barriers=NUM_BUFFERS_KV)
        v_empties = tlx.alloc_barriers(num_barriers=NUM_BUFFERS_KV)
    else:
        kv_fulls = tlx.alloc_barriers(num_barriers=NUM_BUFFERS_KV)
        kv_empties = tlx.alloc_barriers(num_barriers=NUM_BUFFERS_KV)
    o_empties = tlx.alloc_barriers(num_barriers=NUM_GROUPS_PER_CTA)

    # Define the buffer for sharing. Offsets are currently manually specified
    # via buffer count.
    qk_storage_alias = tlx.storage_alias_spec(storage=tlx.storage_kind.tmem)
    qk_tiles = tlx.local_alloc((BLOCK_M_SPLIT, BLOCK_N), qk_dtype, NUM_MMA_GROUPS, tlx.storage_kind.tmem,
                               reuse=qk_storage_alias)
    p_tiles = tlx.local_alloc(
        (BLOCK_M_SPLIT, BLOCK_N // NUM_MMA_SLICES),
        tlx.dtype_of(desc_v),
        NUM_MMA_GROUPS * NUM_MMA_SLICES,
        tlx.storage_kind.tmem,
        reuse=qk_storage_alias,
    )
    # P overwrites QK in place:
    #   QK : |                                                   BLK_M/2 * BLOCK_N * fp32                         |
    #   P:   |  BLK_M/(2*SLICES) * fp16| BLK_M/(2*SLICES) * fp16|...
    qk_storage_alias.set_buffer_overlap(
        tlx.reuse_group(
            qk_tiles,
            tlx.reuse_group(p_tiles, group_size=NUM_MMA_SLICES),
            group_type=tlx.reuse_group_type.shared,
        ))

    acc_tiles = tlx.local_alloc((BLOCK_M_SPLIT, HEAD_DIM), tl.float32, NUM_MMA_GROUPS, tlx.storage_kind.tmem)

    qk_fulls = tlx.alloc_barriers(num_barriers=NUM_MMA_GROUPS)
    acc_empties = tlx.alloc_barriers(num_barriers=NUM_MMA_GROUPS)

    # Cross-CTA barriers: must use mbarriers for 2-CTA, whose counts scale with NUM_CTAS.
    # As in FA4, the softmax publishes P in chunks of 1/2, 1/4 and 1/4 of BLOCK_N. The first chunk shares acc_fulls with
    # the correction's "O rescaled" (FA4's P_full_O_rescaled); p_fulls[3 * g + 1] and p_fulls[3 * g + 2] signal the
    # other two.
    if USE_WARP_BARRIER:
        p_fulls = tlx.alloc_warp_barrier(num_barriers=NUM_MMA_GROUPS * 3, num_warps=4)
        acc_fulls = tlx.alloc_warp_barrier(num_barriers=NUM_MMA_GROUPS, num_warps=8)
    else:
        # The softmax arrives on P once per warp (4 per CTA) on sm_100 and once per CTA elsewhere; see
        # _fwd_p_arrives_per_warp. acc_fulls also takes the correction's leader arrive.
        P_ARRIVES: tl.constexpr = 4 if _fwd_p_arrives_per_warp() else 1
        p_fulls = tlx.alloc_barriers(num_barriers=NUM_MMA_GROUPS * 3, arrive_count=P_ARRIVES * NUM_CTAS)
        acc_fulls = tlx.alloc_barriers(num_barriers=NUM_MMA_GROUPS, arrive_count=(P_ARRIVES + 1) * NUM_CTAS)
    # Intra-CTA barriers: always use fast warp barriers (no cross-CTA traffic).
    # The softmax statistics go through SMEM, as in FA4 (sScale). Each iteration the softmax stores alpha and arrives
    # on named barrier ALPHA_BAR_ID + cid, and the correction arrives on alpha_empties after reading it. At the end
    # of a tile the softmax stores l in the same slot and m in its own buffer, with the same handshake.
    ALPHA_BAR_ID: tl.constexpr = 12
    alpha_smem = tlx.local_alloc((BLOCK_M_SPLIT, 1), tl.float32, NUM_MMA_GROUPS)
    m_smem = tlx.local_alloc((BLOCK_M_SPLIT, 1), tl.float32, NUM_MMA_GROUPS)
    alpha_empties = tlx.alloc_warp_barrier(num_barriers=NUM_MMA_GROUPS, num_warps=4)
    o_fulls = tlx.alloc_warp_barrier(num_barriers=NUM_MMA_GROUPS, num_warps=4)

    # CLC consumers per CTA: correction(1) + softmax(NUM_GROUPS_PER_CTA) + mma(1) + load(1) + epilog(1).
    clc_context = tlx.clc_create_context(num_consumers=(4 + NUM_GROUPS_PER_CTA) * NUM_CTAS)

    # In 2-CTA mode, cross-CTA barrier_arrive (to the leader's mbarriers) requires
    # the mbarrier.init to be visible cluster-wide before any remote arrive.
    # Must be AFTER all barrier allocations (including CLC context barriers).
    if USE_2CTA:
        tlx.fence_mbarrier_init_cluster()

    # On causal, 32 registers for the 1-warp MMA, load and epilogue tasks keep the MMA warp from spilling: with 24 it
    # reloads a few values per tile (1.2% slower at N_CTX 1024). The non-causal kernels do not spill with 24.
    with tlx.async_tasks(exclusive=True):
        # correction group
        with tlx.async_task("default"):
            phase = 0
            tile_id = start_pid
            if CAUSAL:
                # On causal the epilogue frees O for the next tile's first PV (below), so that PV need not wait
                # for the next tile's first correction step. The first tile has no previous O.
                for cid in tl.static_range(0, NUM_GROUPS_PER_CTA):
                    tlx.barrier_arrive(acc_fulls[cid])
            clc_phase_producer = 1
            clc_phase_consumer = 0
            while tile_id != -1:
                # CLC producer: announce work to all consumer tasks (on causal the load task claims late)
                if not CAUSAL:
                    tlx.clc_producer(clc_context, clc_phase_producer, multi_ctas=USE_2CTA)
                    clc_phase_producer ^= 1

                # initialize offsets
                start_m, off_hz, lo, hi, qo_offset_y, kv_offset_y = _compute_offsets(
                    tile_id // NUM_CTAS,
                    H,
                    num_pid_n,
                    num_pid_in_group,
                    N_CTX,
                    EFFECTIVE_BLOCK_M,
                    STAGE,
                    GROUP_SIZE_N,
                )
                # On causal a tile's first block hands over no alpha (nothing to rescale), so the loop starts at the
                # second block, and group 0 skips the tile's last block, which is fully masked for its rows.
                for start_n in tl.range(lo + BLOCK_N if CAUSAL else lo, hi, BLOCK_N):
                    for cid in tl.static_range(0, NUM_GROUPS_PER_CTA):
                        if (not CAUSAL) or (cid != 0) or (start_n + BLOCK_N < hi):
                            # -- update output accumulator --
                            tlx.named_barrier_wait(ALPHA_BAR_ID + cid, 256)
                            alpha_1 = tlx.local_load(alpha_smem[cid])
                            # As in FA4's cross-stage stats release (NOTE [softmax stats release order]), the
                            # alpha slot of group 1 - cid is freed after O[cid] is rescaled below, not each slot right
                            # after it is read. Each softmax group's end-of-iteration alpha_empties wait then follows
                            # the other group, which keeps the two groups about half an iteration apart, so their exp2
                            # bursts alternate on the MUFU they share. The first iteration has nothing to rescale and
                            # frees slot 0 here; the loop below frees slot 1's last alpha.
                            if cid == 0:
                                if start_n == lo:
                                    tlx.barrier_arrive(alpha_empties[0])
                            # The first PV of a tile overwrites O (use_acc=False), so there is nothing to rescale.
                            if start_n != lo:
                                # Each warp decides for its own 32 rows, as FA4 does: rescale only if some row's alpha
                                # dropped below 1. The warps need not agree.
                                if RESCALE_OPT:
                                    should_rescale = tlx.warp_any(alpha_1 < 1.0)

                                if USE_WHERE:
                                    for slice_id in tl.static_range(0, NUM_MMA_SLICES):
                                        subslice = tlx.subslice(
                                            acc_tiles[cid],
                                            HEAD_DIM * slice_id // NUM_MMA_SLICES,
                                            HEAD_DIM // NUM_MMA_SLICES,
                                        )
                                        acc = tlx.local_load(subslice)
                                        # Use tl.where to conditionally apply rescaling
                                        # acc = acc * alpha_1 where should_rescale, else acc unchanged
                                        if RESCALE_OPT:
                                            scaled_acc = _mul_f32x2(acc, alpha_1)
                                            acc = tl.where(should_rescale, scaled_acc, acc)
                                        else:
                                            acc = _mul_f32x2(acc, alpha_1)
                                        tlx.local_store(subslice, acc)
                                else:
                                    # option 2: branch per warp. Each warp only loads and stores its own O lanes, so
                                    # the branch needs no CTA barrier. The warps may disagree on should_rescale, so the
                                    # branch is a per-warp predicated region, where the compiler rejects any CTA
                                    # barrier.
                                    if RESCALE_OPT:
                                        tlx.warp_predicate(should_rescale, (), _rescale_acc_slices,
                                                           args=(acc_tiles[cid], alpha_1, HEAD_DIM, NUM_MMA_SLICES),
                                                           wave_uniform=True)
                                    else:
                                        _rescale_acc_slices(acc_tiles[cid], alpha_1, HEAD_DIM, NUM_MMA_SLICES)
                            if USE_2CTA:
                                # This token reports completion of the TMEM update;
                                # it does not publish ordinary SMEM to the peer CTA.
                                tlx.barrier_arrive(
                                    acc_fulls[cid],
                                    1,
                                    remote_cta_rank=0,
                                )
                            else:
                                tlx.barrier_arrive(acc_fulls[cid])
                            if not CAUSAL:
                                if start_n != lo:
                                    tlx.barrier_arrive(alpha_empties[1 - cid])
                        if CAUSAL:
                            # As above, once the slot holds an alpha: group 1's from the tile's second block on, group
                            # 0's up to its second-to-last block. Group 0 still frees group 1's previous alpha at the
                            # block it skips. Freeing each slot as soon as it is read instead (FA4's choice for causal
                            # hd128 on sm_100) is about 4% slower.
                            if cid == 0:
                                if start_n >= lo + 2 * BLOCK_N:
                                    tlx.barrier_arrive(alpha_empties[1])
                            else:
                                if start_n + BLOCK_N < hi:
                                    tlx.barrier_arrive(alpha_empties[0])
                tlx.barrier_arrive(alpha_empties[1])

                for cid in tl.static_range(0, NUM_GROUPS_PER_CTA):
                    group_id = cid * NUM_CTAS + cluster_cta_rank
                    # epilogue
                    tlx.named_barrier_wait(ALPHA_BAR_ID + cid, 256)
                    l = tlx.local_load(alpha_smem[cid])
                    m = tlx.local_load(m_smem[cid])
                    tlx.barrier_arrive(alpha_empties[cid])
                    if RESCALE_OPT:
                        # RESCALE_OPT stores unscaled row-max in m_smem.
                        # The bwd kernel expects scaled values (m * qk_scale),
                        # so we scale here before storing M.
                        m = tl.fma(m * sm_scale, 1.44269504, tl.math.log2(l))
                    else:
                        m += tl.math.log2(l)
                    offs_m = start_m * EFFECTIVE_BLOCK_M + group_id * BLOCK_M_SPLIT + tl.arange(0, BLOCK_M_SPLIT)
                    m_ptrs = M + off_hz * N_CTX + offs_m
                    # The last M-block can run past N_CTX; its rows would land in the next head.
                    tl.store(m_ptrs, tl.reshape(m, [BLOCK_M_SPLIT]), mask=offs_m < N_CTX)

                    tlx.barrier_wait(acc_empties[cid], phase)
                    if ONE_O:
                        # Two stores per tile go through o_empties[0], so group cid's turn has parity cid.
                        tlx.barrier_wait(o_empties[0], cid ^ 1)
                    else:
                        tlx.barrier_wait(o_empties[cid], phase ^ 1)
                    scale = 1 / l
                    for slice_id in tl.static_range(0, NUM_MMA_SLICES):
                        subslice = tlx.subslice(
                            acc_tiles[cid],
                            HEAD_DIM * slice_id // NUM_MMA_SLICES,
                            HEAD_DIM // NUM_MMA_SLICES,
                        )
                        acc = tlx.local_load(subslice)
                        acc = _mul_f32x2(acc, scale)
                        acc = acc.to(tlx.dtype_of(desc_o))
                        subslice_o = tlx.local_slice(
                            o_tiles[0 if ONE_O else cid],
                            [0, HEAD_DIM * slice_id // NUM_MMA_SLICES],
                            [BLOCK_M_SPLIT, HEAD_DIM // NUM_MMA_SLICES],
                        )
                        tlx.local_store(subslice_o, acc)
                    if CAUSAL:
                        # O[cid] has been read: the next tile's first PV may overwrite it. (Elsewhere the next tile's
                        # first correction step frees it.)
                        tlx.barrier_arrive(acc_fulls[cid])
                    tlx.barrier_arrive(o_fulls[cid])

                phase ^= 1
                tile_id = tlx.clc_consumer(clc_context, clc_phase_consumer, multi_ctas=USE_2CTA)
                clc_phase_consumer ^= 1

        # softmax groups. The causal forward takes FA4's 192 registers (1% faster at N_CTX 8192).
        with tlx.async_task(num_warps=4, registers=256 if (USE_2CTA and HEAD_DIM >= 256) else (192 if CAUSAL else 184),
                            replicate=NUM_GROUPS_PER_CTA):
            accum_cnt_qk = 0
            tile_count = 0
            tile_id = start_pid
            clc_phase_consumer = 0
            while tile_id != -1:
                # initialize offsets
                start_m, off_hz, lo, hi, qo_offset_y, kv_offset_y = _compute_offsets(
                    tile_id // NUM_CTAS,
                    H,
                    num_pid_n,
                    num_pid_in_group,
                    N_CTX,
                    EFFECTIVE_BLOCK_M,
                    STAGE,
                    GROUP_SIZE_N,
                )
                # initialize pointer to m and l
                m_i = tl.zeros([BLOCK_M_SPLIT], dtype=tl.float32) - float("inf")
                # FA4 update_row_sum has init_val being None for the first iteration, here
                # we use initial value of 1.0
                l_i = tl.zeros([BLOCK_M_SPLIT], dtype=tl.float32) + 1.0
                acc = tl.zeros([BLOCK_M_SPLIT, HEAD_DIM], dtype=tl.float32)
                qk_scale = sm_scale
                qk_scale *= 1.44269504  # 1/log(2)
                p_dtype = tlx.dtype_of(desc_v)

                if USE_2CTA:
                    cid = tlx.async_task_replica_id()
                    group_id = cid * NUM_CTAS + cluster_cta_rank
                else:
                    cid = tlx.async_task_replica_id()
                    group_id = cid
                offs_m = (start_m * EFFECTIVE_BLOCK_M) + ((group_id * BLOCK_M_SPLIT) + tl.arange(0, BLOCK_M_SPLIT))
                # The first alpha store of this tile reuses the slot that held the previous tile's l. On causal that
                # store comes one iteration later, and the softmax loop waits for the slot itself.
                if not CAUSAL:
                    tlx.barrier_wait(alpha_empties[cid], (accum_cnt_qk + tile_count + 1) & 1)
                    m_i, l_i, accum_cnt_qk = _softmax_inner_loop(
                        qk_fulls,
                        qk_tiles,
                        p_fulls,
                        acc_fulls,
                        p_tiles,
                        alpha_empties,
                        alpha_smem,
                        cid,
                        accum_cnt_qk,
                        tile_count,
                        qk_scale,
                        offs_m,
                        m_i,
                        l_i,
                        start_m,
                        N_CTX,
                        p_dtype,
                        EFFECTIVE_BLOCK_M,
                        BLOCK_N,
                        NUM_MMA_SLICES,
                        STAGE=3,
                        RESCALE_OPT=RESCALE_OPT,
                        ALPHA_BAR_ID=ALPHA_BAR_ID,
                        USE_2CTA=USE_2CTA,
                        USE_WARP_BARRIER=USE_WARP_BARRIER,
                        EX2_EMU_FREQ=_fwd_ex2_emu_freq(USE_2CTA and HEAD_DIM == 128),
                    )
                if CAUSAL:
                    # One loop over all of the tile's blocks (STAGE 4), with ex2 emulation throughout.
                    m_i, l_i, accum_cnt_qk = _softmax_inner_loop(
                        qk_fulls,
                        qk_tiles,
                        p_fulls,
                        acc_fulls,
                        p_tiles,
                        alpha_empties,
                        alpha_smem,
                        cid,
                        accum_cnt_qk,
                        tile_count,
                        qk_scale,
                        offs_m,
                        m_i,
                        l_i,
                        start_m,
                        N_CTX,
                        p_dtype,
                        EFFECTIVE_BLOCK_M,
                        BLOCK_N,
                        NUM_MMA_SLICES,
                        STAGE=4,
                        RESCALE_OPT=RESCALE_OPT,
                        ALPHA_BAR_ID=ALPHA_BAR_ID,
                        USE_2CTA=USE_2CTA,
                        USE_WARP_BARRIER=USE_WARP_BARRIER,
                        EX2_EMU_FREQ=_fwd_ex2_emu_freq(False),
                    )

                # prepare l_i for the epilog
                # The last iteration waited for alpha_empties, so the alpha slot is free for l.
                tlx.local_store(alpha_smem[cid], l_i[:, None])
                tlx.local_store(m_smem[cid], m_i[:, None])
                if CAUSAL:
                    # One sync per tile here, so that Membar needs none before every in-loop alpha store (l and
                    # alpha share a slot through different stores).
                    tl.debug_barrier()
                tlx.named_barrier_arrive(ALPHA_BAR_ID + cid, 256)
                tile_count += 1
                tile_id = tlx.clc_consumer(clc_context, clc_phase_consumer, multi_ctas=USE_2CTA)
                clc_phase_consumer ^= 1

        # mma group
        with tlx.async_task(num_warps=1, registers=32 if CAUSAL else 24):
            if CAUSAL:
                _fwd_mma_1cta_causal(start_pid, clc_context, H, num_pid_n, num_pid_in_group, N_CTX, q_tiles, kv_tiles,
                                     qk_tiles, p_tiles, acc_tiles, q_fulls, q_empties, kv_fulls, kv_empties, qk_fulls,
                                     p_fulls, acc_fulls, acc_empties, BLOCK_M, STAGE, GROUP_SIZE_N, BLOCK_N,
                                     HEAD_DIM_KV, NUM_BUFFERS_KV, NUM_MMA_SLICES)
            else:
                accum_cnt_kv = 0
                accum_cnt_qk = 0

                tile_count = 0
                tile_id = start_pid
                clc_phase_consumer = 0
                while tile_id != -1:
                    next_tile_id = tile_id
                    if USE_2CTA:
                        if is_leader:
                            _, _, lo2, hi2, _, _ = _compute_offsets(tile_id // NUM_CTAS, H, num_pid_n, num_pid_in_group,
                                                                    N_CTX, EFFECTIVE_BLOCK_M, STAGE, GROUP_SIZE_N)
                            q_bufIdx, q_phase = get_bufidx_phase(tile_count, NUM_BUFFERS_Q)
                            k_bufIdx, k_phase = get_bufidx_phase(accum_cnt_kv, NUM_BUFFERS_KV)

                            tlx.barrier_wait(k_fulls[k_bufIdx], k_phase)
                            tlx.barrier_wait(q_fulls[q_bufIdx], q_phase)

                            k_tile = tlx.local_trans(k_tiles[k_bufIdx])
                            tlx.async_dot(q_tiles[0], k_tile, qk_tiles[0], use_acc=False, mBarriers=[qk_fulls[0]],
                                          two_ctas=True)
                            if lo2 + BLOCK_N >= hi2:
                                tlx.tcgen05_commit(q_empties[q_bufIdx], two_ctas=True)

                            tlx.barrier_wait(q_fulls[q_bufIdx + NUM_BUFFERS_Q], q_phase)
                            tlx.async_dot(q_tiles[1], k_tile, qk_tiles[1], use_acc=False,
                                          mBarriers=[qk_fulls[1], k_empties[k_bufIdx]], two_ctas=True)
                            if lo2 + BLOCK_N >= hi2:
                                tlx.tcgen05_commit(q_empties[q_bufIdx + NUM_BUFFERS_Q], two_ctas=True)

                            _, qk_phase = get_bufidx_phase(accum_cnt_qk, 1)
                            # Fetch the next tile id mid-tile so the tile boundary does not wait on CLC.
                            next_tile_id = tlx.clc_consumer(clc_context, clc_phase_consumer, multi_ctas=USE_2CTA)
                            clc_phase_consumer ^= 1

                            acc_init = False
                            # Rotated as in FA4: each group's next QK directly follows its PV, so the loop back edge is
                            # not between the last P chunk and the next S. The QK needs no wait on the softmax: it is
                            # issued after the PV that read P, which the softmax wrote after loading S.
                            for i in tl.range(lo2 + BLOCK_N, hi2, BLOCK_N):
                                v_bufIdx = k_bufIdx
                                v_phase = k_phase
                                kv_wrap = k_bufIdx == NUM_BUFFERS_KV - 1
                                k_bufIdx = 0 if kv_wrap else k_bufIdx + 1
                                k_phase = k_phase ^ 1 if kv_wrap else k_phase
                                tlx.barrier_wait(k_fulls[k_bufIdx], k_phase)
                                k_tile = tlx.local_trans(k_tiles[k_bufIdx])

                                tlx.barrier_wait(v_fulls[v_bufIdx], v_phase)
                                tlx.barrier_wait(acc_fulls[0], qk_phase)
                                tlx.async_dot(p_tiles[0],
                                              tlx.local_slice(v_tiles[v_bufIdx], [0, 0], [BLOCK_N // 2, HEAD_DIM_KV]),
                                              acc_tiles[0], use_acc=acc_init, force_async=True, two_ctas=True)
                                tlx.barrier_wait(p_fulls[1], qk_phase)
                                tlx.async_dot(
                                    tlx.subslice(p_tiles[1], 0, BLOCK_N // 4),
                                    tlx.local_slice(v_tiles[v_bufIdx], [BLOCK_N // 2, 0], [BLOCK_N // 4, HEAD_DIM_KV]),
                                    acc_tiles[0], use_acc=True, force_async=True, two_ctas=True)
                                tlx.barrier_wait(p_fulls[2], qk_phase)
                                tlx.async_dot(
                                    tlx.subslice(p_tiles[1], BLOCK_N // 4, BLOCK_N // 4),
                                    tlx.local_slice(v_tiles[v_bufIdx], [BLOCK_N * 3 // 4, 0],
                                                    [BLOCK_N // 4, HEAD_DIM_KV]), acc_tiles[0], use_acc=True,
                                    mBarriers=[], force_async=True, two_ctas=True)

                                tlx.async_dot(q_tiles[0], k_tile, qk_tiles[0], use_acc=False, mBarriers=[qk_fulls[0]],
                                              two_ctas=True)
                                if i + BLOCK_N >= hi2:
                                    tlx.tcgen05_commit(q_empties[q_bufIdx], two_ctas=True)

                                tlx.barrier_wait(acc_fulls[1], qk_phase)
                                tlx.async_dot(p_tiles[NUM_MMA_SLICES],
                                              tlx.local_slice(v_tiles[v_bufIdx], [0, 0], [BLOCK_N // 2, HEAD_DIM_KV]),
                                              acc_tiles[1], use_acc=acc_init, force_async=True, two_ctas=True)
                                tlx.barrier_wait(p_fulls[4], qk_phase)
                                tlx.async_dot(
                                    tlx.subslice(p_tiles[NUM_MMA_SLICES + 1], 0, BLOCK_N // 4),
                                    tlx.local_slice(v_tiles[v_bufIdx], [BLOCK_N // 2, 0], [BLOCK_N // 4, HEAD_DIM_KV]),
                                    acc_tiles[1], use_acc=True, force_async=True, two_ctas=True)
                                tlx.barrier_wait(p_fulls[5], qk_phase)
                                tlx.async_dot(
                                    tlx.subslice(p_tiles[NUM_MMA_SLICES + 1], BLOCK_N // 4, BLOCK_N // 4),
                                    tlx.local_slice(v_tiles[v_bufIdx], [BLOCK_N * 3 // 4, 0],
                                                    [BLOCK_N // 4, HEAD_DIM_KV]), acc_tiles[1], use_acc=True,
                                    mBarriers=[v_empties[v_bufIdx]], force_async=True, two_ctas=True)

                                tlx.async_dot(q_tiles[1], k_tile, qk_tiles[1], use_acc=False,
                                              mBarriers=[qk_fulls[1], k_empties[k_bufIdx]], two_ctas=True)
                                if i + BLOCK_N >= hi2:
                                    tlx.tcgen05_commit(q_empties[q_bufIdx + NUM_BUFFERS_Q], two_ctas=True)
                                acc_init = True
                                qk_phase = qk_phase ^ 1
                                accum_cnt_qk += 1
                                accum_cnt_kv += 1

                            v_bufIdx = k_bufIdx
                            v_phase = k_phase
                            tlx.barrier_wait(v_fulls[v_bufIdx], v_phase)
                            tlx.barrier_wait(acc_fulls[0], qk_phase)
                            tlx.async_dot(p_tiles[0],
                                          tlx.local_slice(v_tiles[v_bufIdx], [0, 0], [BLOCK_N // 2, HEAD_DIM_KV]),
                                          acc_tiles[0], use_acc=acc_init, force_async=True, two_ctas=True)
                            tlx.barrier_wait(p_fulls[1], qk_phase)
                            tlx.async_dot(
                                tlx.subslice(p_tiles[1], 0, BLOCK_N // 4),
                                tlx.local_slice(v_tiles[v_bufIdx], [BLOCK_N // 2, 0], [BLOCK_N // 4, HEAD_DIM_KV]),
                                acc_tiles[0], use_acc=True, force_async=True, two_ctas=True)
                            tlx.barrier_wait(p_fulls[2], qk_phase)
                            tlx.async_dot(
                                tlx.subslice(p_tiles[1], BLOCK_N // 4, BLOCK_N // 4),
                                tlx.local_slice(v_tiles[v_bufIdx], [BLOCK_N * 3 // 4, 0], [BLOCK_N // 4, HEAD_DIM_KV]),
                                acc_tiles[0], use_acc=True, mBarriers=[], force_async=True, two_ctas=True)

                            tlx.tcgen05_commit(acc_empties[0], two_ctas=True)
                            tlx.barrier_wait(acc_fulls[1], qk_phase)
                            tlx.async_dot(p_tiles[NUM_MMA_SLICES],
                                          tlx.local_slice(v_tiles[v_bufIdx], [0, 0], [BLOCK_N // 2, HEAD_DIM_KV]),
                                          acc_tiles[1], use_acc=acc_init, force_async=True, two_ctas=True)
                            tlx.barrier_wait(p_fulls[4], qk_phase)
                            tlx.async_dot(
                                tlx.subslice(p_tiles[NUM_MMA_SLICES + 1], 0, BLOCK_N // 4),
                                tlx.local_slice(v_tiles[v_bufIdx], [BLOCK_N // 2, 0], [BLOCK_N // 4, HEAD_DIM_KV]),
                                acc_tiles[1], use_acc=True, force_async=True, two_ctas=True)
                            tlx.barrier_wait(p_fulls[5], qk_phase)
                            tlx.async_dot(
                                tlx.subslice(p_tiles[NUM_MMA_SLICES + 1], BLOCK_N // 4, BLOCK_N // 4),
                                tlx.local_slice(v_tiles[v_bufIdx], [BLOCK_N * 3 // 4, 0],
                                                [BLOCK_N // 4, HEAD_DIM_KV]), acc_tiles[1], use_acc=True,
                                mBarriers=[acc_empties[1], v_empties[v_bufIdx]], force_async=True, two_ctas=True)

                            accum_cnt_qk += 1
                            accum_cnt_kv += 1
                    else:
                        _, _, lo, hi, _, _ = _compute_offsets(tile_id, H, num_pid_n, num_pid_in_group, N_CTX, BLOCK_M,
                                                              STAGE, GROUP_SIZE_N)
                        accum_cnt_kv, accum_cnt_qk = _fwd_mma_dots_1cta(tile_count, accum_cnt_kv, accum_cnt_qk, lo, hi,
                                                                        q_tiles, kv_tiles, qk_tiles, p_tiles, acc_tiles,
                                                                        q_fulls, q_empties, kv_fulls, kv_empties,
                                                                        qk_fulls, p_fulls, acc_fulls, acc_empties,
                                                                        BLOCK_N, HEAD_DIM_KV, NUM_BUFFERS_Q,
                                                                        NUM_BUFFERS_KV, NUM_MMA_SLICES)
                    tile_count += 1
                    if USE_2CTA:
                        if is_leader:
                            tile_id = next_tile_id
                        else:
                            tile_id = tlx.clc_consumer(clc_context, clc_phase_consumer, multi_ctas=USE_2CTA)
                            clc_phase_consumer ^= 1
                    else:
                        tile_id = tlx.clc_consumer(clc_context, clc_phase_consumer, multi_ctas=USE_2CTA)
                        clc_phase_consumer ^= 1

        # load
        with tlx.async_task(num_warps=1, registers=32 if CAUSAL else 24):
            accum_cnt_kv = 0
            tile_count = 0
            tile_id = start_pid
            clc_phase_consumer = 0
            clc_phase_producer = 1
            while tile_id != -1:
                if USE_2CTA:
                    _, off_hz2, lo2, hi2, qo2, kv2 = _compute_offsets(tile_id // NUM_CTAS, H, num_pid_n,
                                                                      num_pid_in_group, N_CTX, EFFECTIVE_BLOCK_M, STAGE,
                                                                      GROUP_SIZE_N)

                    q_bufIdx, q_phase = get_bufidx_phase(tile_count, NUM_BUFFERS_Q)
                    if QO_ALIAS:
                        # Wait for the previous tile's O store before overwriting the shared buffer.
                        _, o_phase = get_bufidx_phase(tile_count, 1)
                        for cid in tl.static_range(0, NUM_GROUPS_PER_CTA):
                            tlx.barrier_wait(o_empties[cid], o_phase ^ 1)
                    # load Q0
                    tlx.barrier_wait(q_empties[q_bufIdx], q_phase ^ 1)
                    if is_leader:
                        tlx.barrier_expect_bytes(q_fulls[q_bufIdx],
                                                 Q_BYTES_PER_ELEM * BLOCK_M_SPLIT * HEAD_DIM * NUM_CTAS)
                    tlx.async_descriptor_load(desc_q, q_tiles[q_bufIdx], [qo2 + cluster_cta_rank * BLOCK_M_SPLIT, 0],
                                              q_fulls[q_bufIdx], two_ctas=tl.constexpr(True))
                    kv_offset_y = kv2
                    # Issue K0 before Q1: the first QK needs only Q0 and K0.
                    k_bufIdx, k_phase = get_bufidx_phase(accum_cnt_kv, NUM_BUFFERS_KV)
                    tlx.barrier_wait(k_empties[k_bufIdx], k_phase ^ 1)
                    if is_leader:
                        tlx.barrier_expect_bytes(k_fulls[k_bufIdx], K_BYTES_PER_ELEM * BLOCK_N_KV * HEAD_DIM * NUM_CTAS)
                    tlx.async_descriptor_load(desc_k, k_tiles[k_bufIdx],
                                              [kv_offset_y + cluster_cta_rank * BLOCK_N_KV, 0], k_fulls[k_bufIdx],
                                              two_ctas=tl.constexpr(True))
                    # load Q1
                    q_bufIdx1 = q_bufIdx + NUM_BUFFERS_Q
                    tlx.barrier_wait(q_empties[q_bufIdx1], q_phase ^ 1)
                    if is_leader:
                        tlx.barrier_expect_bytes(q_fulls[q_bufIdx1],
                                                 Q_BYTES_PER_ELEM * BLOCK_M_SPLIT * HEAD_DIM * NUM_CTAS)
                    tlx.async_descriptor_load(desc_q, q_tiles[q_bufIdx1],
                                              [qo2 + (NUM_CTAS + cluster_cta_rank) * BLOCK_M_SPLIT, 0],
                                              q_fulls[q_bufIdx1], two_ctas=tl.constexpr(True))

                    v_bufIdx, v_phase = get_bufidx_phase(accum_cnt_kv, NUM_BUFFERS_KV)
                    tlx.barrier_wait(v_empties[v_bufIdx], v_phase ^ 1)
                    if is_leader:
                        tlx.barrier_expect_bytes(v_fulls[v_bufIdx], V_BYTES_PER_ELEM * BLOCK_N * HEAD_DIM)
                    tlx.async_descriptor_load(desc_v, v_tiles[v_bufIdx], [kv_offset_y, cluster_cta_rank * HEAD_DIM_KV],
                                              v_fulls[v_bufIdx], two_ctas=tl.constexpr(True))

                    kv_offset_y += BLOCK_N
                    accum_cnt_kv += 1

                    for _ in tl.range(lo2 + BLOCK_N, hi2, BLOCK_N):
                        k_bufIdx, k_phase = get_bufidx_phase(accum_cnt_kv, NUM_BUFFERS_KV)
                        tlx.barrier_wait(k_empties[k_bufIdx], k_phase ^ 1)
                        if is_leader:
                            tlx.barrier_expect_bytes(k_fulls[k_bufIdx],
                                                     K_BYTES_PER_ELEM * BLOCK_N_KV * HEAD_DIM * NUM_CTAS)
                        tlx.async_descriptor_load(desc_k, k_tiles[k_bufIdx],
                                                  [kv_offset_y + cluster_cta_rank * BLOCK_N_KV, 0], k_fulls[k_bufIdx],
                                                  two_ctas=tl.constexpr(True))

                        v_bufIdx, v_phase = get_bufidx_phase(accum_cnt_kv, NUM_BUFFERS_KV)
                        tlx.barrier_wait(v_empties[v_bufIdx], v_phase ^ 1)
                        if is_leader:
                            tlx.barrier_expect_bytes(v_fulls[v_bufIdx], V_BYTES_PER_ELEM * BLOCK_N * HEAD_DIM)
                        tlx.async_descriptor_load(desc_v, v_tiles[v_bufIdx],
                                                  [kv_offset_y, cluster_cta_rank * HEAD_DIM_KV], v_fulls[v_bufIdx],
                                                  two_ctas=tl.constexpr(True))

                        kv_offset_y += BLOCK_N
                        accum_cnt_kv += 1
                else:
                    _, _, lo, hi, qo_offset_y, kv_offset_y = _compute_offsets(tile_id, H, num_pid_n, num_pid_in_group,
                                                                              N_CTX, BLOCK_M, STAGE, GROUP_SIZE_N)
                    accum_cnt_kv = _fwd_load_1cta(tile_count, accum_cnt_kv, lo, hi, qo_offset_y, kv_offset_y, desc_q,
                                                  desc_k, desc_v, q_tiles, kv_tiles, q_fulls, q_empties, kv_fulls,
                                                  kv_empties, Q_BYTES_PER_ELEM, K_BYTES_PER_ELEM, V_BYTES_PER_ELEM,
                                                  BLOCK_M_SPLIT, BLOCK_N, HEAD_DIM, NUM_BUFFERS_Q, NUM_BUFFERS_KV)
                    if CAUSAL:
                        # As FA4's clc_late_claim: claim the next tile only after this tile's loads are issued, so
                        # that a long causal tile does not hold the next tile while other CTAs idle. (Elsewhere the
                        # correction claims it at the start of the tile.)
                        tlx.clc_producer(clc_context, clc_phase_producer, multi_ctas=USE_2CTA)
                        clc_phase_producer ^= 1

                tile_count += 1
                tile_id = tlx.clc_consumer(clc_context, clc_phase_consumer, multi_ctas=USE_2CTA)
                clc_phase_consumer ^= 1

        # epilog group
        with tlx.async_task(num_warps=1, registers=32 if CAUSAL else 24):
            # initialize offsets
            tile_count = 0
            tile_id = start_pid
            clc_phase_consumer = 0
            while tile_id != -1:
                # initialize offsets
                start_m, _, _, _, qo_offset_y, _ = _compute_offsets(
                    tile_id // NUM_CTAS,
                    H,
                    num_pid_n,
                    num_pid_in_group,
                    N_CTX,
                    EFFECTIVE_BLOCK_M,
                    STAGE,
                    GROUP_SIZE_N,
                )
                # Consume the next tile id before storing O: the CLC producer waits for every consumer,
                # so consuming after the store would hold the next tile's correction behind it.
                next_tile_id = tlx.clc_consumer(clc_context, clc_phase_consumer, multi_ctas=USE_2CTA)
                clc_phase_consumer ^= 1
                _, phase = get_bufidx_phase(tile_count, 1)
                for cid in tl.static_range(0, NUM_GROUPS_PER_CTA):
                    group_id = cid * NUM_CTAS + cluster_cta_rank
                    tlx.barrier_wait(o_fulls[cid], phase)
                    # desc_o flattens (Z, H, N_CTX), so a group past N_CTX would overwrite the next
                    # head's rows. N_CTX % BLOCK_M_SPLIT == 0, so a group is either fully in or fully out.
                    if start_m * EFFECTIVE_BLOCK_M + group_id * BLOCK_M_SPLIT < N_CTX:
                        qo_offset_y_split = qo_offset_y + group_id * BLOCK_M_SPLIT
                        tlx.async_descriptor_store(desc_o, o_tiles[0 if ONE_O else cid], [qo_offset_y_split, 0])
                        tlx.async_descriptor_store_wait(0)
                    tlx.barrier_arrive(o_empties[0 if ONE_O else cid])

                tile_count += 1
                tile_id = next_tile_id


@triton.jit
def _attn_bwd_preprocess(O, DO,  #
                         Delta,  #
                         DQ_ACCUM,  #
                         N_CTX,  #
                         BLOCK_M: tl.constexpr, HEAD_DIM: tl.constexpr,  #
                         ZERO_DQ: tl.constexpr = True):
    off_m = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    off_hz = tl.program_id(1)
    rows = off_hz * HEAD_DIM * N_CTX + off_m[:, None] * HEAD_DIM
    # Sum o * dO with explicit FMAs, since implicit FP fusion is off by default. Each chunk
    # covers 128 bytes of every row, one full cache line: narrower chunks read only part of
    # each 32-byte sector, and this memory-bound kernel then moves up to twice the L2 traffic.
    CHUNK: tl.constexpr = 1024 // O.dtype.element_ty.primitive_bitwidth
    tl.static_assert(HEAD_DIM % CHUNK == 0)
    acc = tl.zeros([BLOCK_M, CHUNK], tl.float32)
    for c in tl.static_range(0, HEAD_DIM, CHUNK):
        cols = c + tl.arange(0, CHUNK)[None, :]
        o = tl.load(O + rows + cols).to(tl.float32)
        do = tl.load(DO + rows + cols).to(tl.float32)
        acc = tl.fma(o, do, acc)
    delta = tl.sum(acc, axis=1)
    # write-back
    tl.store(Delta + off_hz * N_CTX + off_m, delta)
    # The packed dQ layout permutes rows only within BLOCK_M-aligned tiles, so
    # this block's region of the accumulator is the same contiguous range.
    if ZERO_DQ:
        tl.store(DQ_ACCUM + rows + tl.arange(0, HEAD_DIM)[None, :], tl.zeros([BLOCK_M, HEAD_DIM], tl.float32))


@triton.jit
def _attn_bwd_dq_postprocess(DQ_ACCUM, DQ_OUT,  #
                             N_CTX,  #
                             BLK: tl.constexpr, HALF_HD: tl.constexpr,  #
                             BLOCK_M: tl.constexpr, HEAD_DIM: tl.constexpr,  #
                             DQ_CHUNK_N: tl.constexpr = 0,  #
                             ):
    off_m = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    off_hz = tl.program_id(1)
    if DQ_CHUNK_N > 0:
        # Bulk-reduce layout: each BLK-query tile is a [2 * BLK, HALF_HD] region
        # stored as HALF_HD // DQ_CHUNK_N column chunks. Inside a chunk, elements
        # are ordered [col / 4][row][col % 4] so the dQ warps' 16-byte SMEM stores
        # are bank-conflict free. Each tile is one contiguous range, so read it in
        # memory order and transpose in registers rather than gather 16-byte
        # pieces from global. One tile at a time keeps the transpose's SMEM
        # scratch small enough for full occupancy.
        NUM_TILES: tl.constexpr = BLOCK_M // BLK
        NUM_CHUNKS: tl.constexpr = HALF_HD // DQ_CHUNK_N
        for t in tl.static_range(NUM_TILES):
            src = DQ_ACCUM + off_hz * N_CTX * HEAD_DIM + (tl.program_id(0) * BLOCK_M + t * BLK) * HEAD_DIM
            val = tl.load(src + tl.arange(0, BLK * HEAD_DIM)).to(DQ_OUT.dtype.element_ty)
            # [chunk, col / 4, half, row, col % 4] -> [row, half, chunk, col / 4, col % 4]
            val = val.reshape([NUM_CHUNKS, DQ_CHUNK_N // 4, 2, BLK, 4]).permute(3, 2, 0, 1, 4)
            val = val.reshape([BLK, HEAD_DIM])
            rows = tl.program_id(0) * BLOCK_M + t * BLK + tl.arange(0, BLK)
            dst = DQ_OUT + off_hz * N_CTX * HEAD_DIM + rows[:, None] * HEAD_DIM + tl.arange(0, HEAD_DIM)[None, :]
            tl.store(dst, val)
    else:
        off_h = tl.arange(0, HALF_HD)
        q = off_m[:, None]
        tile_base = (q // BLK) * BLK
        local = q % BLK
        for half in tl.range(0, 2, loop_unroll_factor=1):
            h = off_h[None, :] + half * HALF_HD
            packed_row = 2 * tile_base + local + BLK * half
            src = DQ_ACCUM + off_hz * N_CTX * HEAD_DIM + packed_row * HALF_HD + off_h[None, :]
            val = tl.load(src)
            dst = DQ_OUT + off_hz * N_CTX * HEAD_DIM + q * HEAD_DIM + h
            tl.store(dst, val.to(DQ_OUT.dtype.element_ty))


@triton.jit
def bwd_calculate_offsets(
    tile_idx,
    n_tile_num,
    num_pid_m,
    H,
    N_CTX,  #
    BLOCK_M1: tl.constexpr,
    BLOCK_N1: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    STAGE: tl.constexpr,
):
    bhid = tile_idx // n_tile_num
    pid = tile_idx % n_tile_num
    pid, bhid = tl.swizzle2d(pid, bhid, n_tile_num, num_pid_m, GROUP_SIZE_M)
    batch = bhid // H
    head = bhid % H
    off_chz = (bhid * N_CTX).to(tl.int64)
    start_n = pid
    start_m = _get_start_m_bwd(start_n, BLOCK_N1, STAGE)
    num_steps = (N_CTX - start_m) // BLOCK_M1
    return off_chz, batch, head, start_m, start_n, num_steps


_bwd_selected_meta = {}


def _bwd_host_descriptor_pre_hook_tlx(nargs):
    BLOCK_M1 = nargs["BLOCK_M1"]
    BLOCK_N1 = nargs["BLOCK_N1"]
    HEAD_DIM = nargs["HEAD_DIM"]
    NUM_CTAS = nargs.get("NUM_CTAS", 1)

    _bwd_selected_meta["BLOCK_M1"] = BLOCK_M1
    _bwd_selected_meta["NUM_CTAS"] = NUM_CTAS
    _bwd_selected_meta["DQ_BULK_NCOL"] = nargs.get("DQ_BULK_NCOL", 0)

    nargs["desc_q"].block_shape = [1, 1, BLOCK_M1, HEAD_DIM // NUM_CTAS]
    nargs["desc_do"].block_shape = [1, 1, BLOCK_M1, HEAD_DIM // NUM_CTAS]
    nargs["desc_v"].block_shape = [1, 1, BLOCK_N1, HEAD_DIM]
    nargs["desc_k"].block_shape = [1, 1, BLOCK_N1, HEAD_DIM]
    if NUM_CTAS > 1:
        EPILOGUE_SUBTILE = nargs["EPILOGUE_SUBTILE"]
        DQ_SLICE_N = HEAD_DIM // EPILOGUE_SUBTILE
        nargs["desc_dq"].block_shape = [1, 1, BLOCK_M1, DQ_SLICE_N]
    else:
        DQ_REDUCE_NCOL = nargs["DQ_REDUCE_NCOL"]
        nargs["desc_dq"].block_shape = [1, 1, BLOCK_M1, DQ_REDUCE_NCOL]
    DKV_STORE_NCOL = nargs["DKV_STORE_NCOL"]
    nargs["desc_dv"].block_shape = [1, 1, BLOCK_N1, DKV_STORE_NCOL]
    nargs["desc_dk"].block_shape = [1, 1, BLOCK_N1, DKV_STORE_NCOL]
    nargs["desc_m"].block_shape = [BLOCK_M1]
    nargs["desc_delta"].block_shape = [BLOCK_M1]
    # 2-CTA: separate B-operand descriptors for the transposed views.
    if "desc_kt" in nargs and "desc_qt" in nargs:
        nargs["desc_kt"].block_shape = [1, 1, BLOCK_N1 * NUM_CTAS, HEAD_DIM // NUM_CTAS]
        nargs["desc_qt"].block_shape = [1, 1, BLOCK_M1 // NUM_CTAS, HEAD_DIM]
        nargs["desc_dot"].block_shape = [1, 1, BLOCK_M1 // NUM_CTAS, HEAD_DIM]


configs_bwd_1cta = [
    triton.Config(
        {
            "BLOCK_M1": bm1,
            "BLOCK_N1": 128,
            "NUM_BUFFERS_KV": 1,
            "NUM_BUFFERS_Q": 2,
            "NUM_BUFFERS_DO": 1,
            "NUM_BUFFERS_DS": 1,
            "NUM_BUFFERS_TMEM": 1,
            "DKV_STORE_NCOL": 64,
            "NUM_COMPUTE_SLICES": 2,
            "DQ_REDUCE_STAGES": 2,
            "DQ_REDUCE_NCOL": 32,
            "EPILOGUE_SUBTILE": 4,
            "GROUP_SIZE_M": 1,
            "USE_WARP_BARRIER": uwb,
            "NUM_CTAS": 1,
        },
        num_warps=8,
        num_stages=1,
        pre_hook=_bwd_host_descriptor_pre_hook_tlx,
    ) for bm1 in [64] for uwb in [False, True]
]

configs_bwd_2cta = [
    # 2-CTA config
    triton.Config(
        {
            "BLOCK_M1": 128,
            "BLOCK_N1": 128,
            "NUM_BUFFERS_KV": 1,
            "NUM_BUFFERS_Q": 1,
            "NUM_BUFFERS_DO": 1,
            "NUM_BUFFERS_DS": 1,
            "NUM_BUFFERS_TMEM": 1,
            "DKV_STORE_NCOL": 64,
            "NUM_COMPUTE_SLICES": 2,
            "DQ_REDUCE_STAGES": 2,
            "DQ_REDUCE_NCOL": 32,
            "EPILOGUE_SUBTILE": 8,
            "DQ_BULK_NCOL": 16,
            "DQ_BULK_STAGES": 2,
            "GROUP_SIZE_M": 1,
            "USE_WARP_BARRIER": False,
            "NUM_CTAS": 2,
        },
        num_warps=8,
        num_stages=1,
        pre_hook=_bwd_host_descriptor_pre_hook_tlx,
        ctas_per_cga=(2, 1, 1),
    ),
]

configs_bwd_tlx = configs_bwd_1cta + configs_bwd_2cta


@triton.jit
def _bwd_mma_dots_1cta(
    blk_idx,
    num_steps,
    kv_buf_id,
    kv_phase,
    k_tiles,
    v_tiles,
    q_tiles,
    do_tiles,
    qk_tiles,
    qk_fulls,
    qk_empties,
    p_tiles,
    p_fulls,
    dp_tiles,
    dp_fulls,
    dp_empties,
    dv_tiles,
    dv_fulls,
    dv_empties,
    dk_tiles,
    dk_fulls,
    dk_empties,
    dq_tiles,
    dq_fulls,
    dq_empties,
    ds_tiles,
    ds_fulls,
    dsT_tmem_tiles,
    dsT_tmem_fulls,
    do_fulls,
    do_empties,
    q_fulls,
    q_empties,
    k_mma_done,
    NUM_BUFFERS_Q: tl.constexpr,
    NUM_BUFFERS_DO: tl.constexpr,
    NUM_BUFFERS_TMEM: tl.constexpr,
    NUM_BUFFERS_DS: tl.constexpr,
    BLOCK_M1: tl.constexpr,
    BLOCK_N1: tl.constexpr,
):
    """1-CTA MMA dot sequence: prolog + main loop + epilog.

    This is the original base code, untouched.
    """
    tl.static_assert(BLOCK_N1 % BLOCK_M1 == 0)

    # -----------------------------------------------------------
    # Prolog
    #
    # 1. qkT = tl.dot(k, qT)
    # 2. dpT = tl.dot(v, tl.trans(do))
    # 3. dv += tl.dot(ppT, do)
    # -----------------------------------------------------------

    q_buf_id, q_phase = get_bufidx_phase(blk_idx, NUM_BUFFERS_Q)
    do_buf_id, do_phase = get_bufidx_phase(blk_idx, NUM_BUFFERS_DO)
    tmem_buf_id, tmem_phase = get_bufidx_phase(blk_idx, NUM_BUFFERS_TMEM)

    # Compute qkT = tl.dot(k, qT)
    tlx.barrier_wait(q_fulls[q_buf_id], q_phase)
    tlx.barrier_wait(qk_empties[tmem_buf_id], tmem_phase ^ 1)
    qT = tlx.local_trans(q_tiles[q_buf_id])
    tlx.async_dot(
        k_tiles[kv_buf_id],
        qT,
        qk_tiles[tmem_buf_id],
        use_acc=False,
        mBarriers=[qk_fulls[tmem_buf_id]],
    )

    # Compute dpT = tl.dot(v, tl.trans(do))
    tlx.barrier_wait(do_fulls[do_buf_id], do_phase)
    tlx.barrier_wait(dp_empties[tmem_buf_id], tmem_phase ^ 1)
    doT = tlx.local_trans(do_tiles[do_buf_id])
    tlx.async_dot(
        v_tiles[kv_buf_id],
        doT,
        dp_tiles[tmem_buf_id],
        use_acc=False,
        mBarriers=[dp_fulls[tmem_buf_id]],
    )

    # Compute dv += tl.dot(ppT, do)
    tlx.barrier_wait(p_fulls[tmem_buf_id], tmem_phase)
    tlx.barrier_wait(dv_empties[kv_buf_id], kv_phase ^ 1)
    tlx.async_dot(
        p_tiles[tmem_buf_id],
        do_tiles[do_buf_id],
        dv_tiles[kv_buf_id],
        use_acc=False,
        mBarriers=[do_empties[do_buf_id]],
    )
    blk_idx += 1
    # -----------------------------------------------------------
    # Main loop
    # 1. qkT = tl.dot(k, qT)
    # 2. dq = tl.dot(tl.trans(dsT), k) from previous iteration
    # 3. dk += tl.dot(dsT, tl.trans(qT)) from previous iteration
    # 4. dpT = tl.dot(v, tl.trans(do))
    # 5. dv += tl.dot(ppT, do)
    # -----------------------------------------------------------
    tlx.barrier_wait(dk_empties[kv_buf_id], kv_phase ^ 1)
    for j in range(1, num_steps):
        q_buf_id, q_phase = get_bufidx_phase(blk_idx, NUM_BUFFERS_Q)
        tmem_buf_id, tmem_phase = get_bufidx_phase(blk_idx, NUM_BUFFERS_TMEM)
        # Compute qkT = tl.dot(k, qT)
        tlx.barrier_wait(q_fulls[q_buf_id], q_phase)
        tlx.barrier_wait(qk_empties[tmem_buf_id], tmem_phase ^ 1)
        qT = tlx.local_trans(q_tiles[q_buf_id])
        tlx.async_dot(
            k_tiles[kv_buf_id],
            qT,
            qk_tiles[tmem_buf_id],
            use_acc=False,
            mBarriers=[qk_fulls[tmem_buf_id]],
        )

        prev_blk_idx = blk_idx - 1
        q_buf_id_prev, _ = get_bufidx_phase(prev_blk_idx, NUM_BUFFERS_Q)
        tmem_buf_id_prev, tmem_phase_prev = get_bufidx_phase(prev_blk_idx, NUM_BUFFERS_TMEM)
        ds_buf_id_prev, ds_phase_prev = get_bufidx_phase(prev_blk_idx, NUM_BUFFERS_DS)

        # Compute dk += tl.dot(dsT, tl.trans(qT)) from previous iteration
        # Read dsT from TMEM (faster MMA read path than SMEM).
        # dk must read dsT_tmem BEFORE dq writes dq_tiles (same TMEM slot).
        tlx.barrier_wait(dsT_tmem_fulls[ds_buf_id_prev], ds_phase_prev)
        tlx.async_dot(
            dsT_tmem_tiles[ds_buf_id_prev],
            q_tiles[q_buf_id_prev],
            dk_tiles[kv_buf_id],
            use_acc=(j - 1) > 0,
            mBarriers=[
                q_empties[q_buf_id_prev],
            ],
        )

        # Compute dq = tl.dot(tl.trans(dsT), k) from previous iteration
        tlx.barrier_wait(ds_fulls[ds_buf_id_prev], ds_phase_prev)
        tlx.barrier_wait(dq_empties[tmem_buf_id_prev], tmem_phase_prev ^ 1)
        dsT_view = tlx.local_trans(ds_tiles[ds_buf_id_prev])
        tlx.async_dot(
            dsT_view,
            k_tiles[kv_buf_id],
            dq_tiles[tmem_buf_id_prev],
            use_acc=False,
            mBarriers=[
                dq_fulls[tmem_buf_id_prev],
            ],
        )

        do_buf_id, do_phase = get_bufidx_phase(blk_idx, NUM_BUFFERS_DO)
        # Compute dpT = tl.dot(v, tl.trans(do))
        tlx.barrier_wait(do_fulls[do_buf_id], do_phase)
        tlx.barrier_wait(dp_empties[tmem_buf_id], tmem_phase ^ 1)
        doT = tlx.local_trans(do_tiles[do_buf_id])
        tlx.async_dot(
            v_tiles[kv_buf_id],
            doT,
            dp_tiles[tmem_buf_id],
            use_acc=False,
            mBarriers=[dp_fulls[tmem_buf_id]],
        )

        # Compute dv += tl.dot(ppT, do)
        tlx.barrier_wait(p_fulls[tmem_buf_id], tmem_phase)
        tlx.async_dot(
            p_tiles[tmem_buf_id],
            do_tiles[do_buf_id],
            dv_tiles[kv_buf_id],
            use_acc=True,
            mBarriers=[do_empties[do_buf_id]],
        )
        blk_idx += 1

    tlx.tcgen05_commit(dv_fulls[kv_buf_id])

    # -----------------------------------------------------------
    # Epilog
    # 4. dk += tl.dot(dsT, tl.trans(qT))
    # 5. dq = tl.dot(tl.trans(dsT), k)
    # -----------------------------------------------------------
    prev_blk_idx = blk_idx - 1
    q_buf_id, _ = get_bufidx_phase(prev_blk_idx, NUM_BUFFERS_Q)
    tmem_buf_id, tmem_phase = get_bufidx_phase(prev_blk_idx, NUM_BUFFERS_TMEM)
    ds_buf_id, ds_phase = get_bufidx_phase(prev_blk_idx, NUM_BUFFERS_DS)
    # Compute dk += tl.dot(dsT, tl.trans(qT))
    # Read dsT from TMEM (faster MMA read path than SMEM).
    tlx.barrier_wait(dsT_tmem_fulls[ds_buf_id], ds_phase)
    tlx.async_dot(
        dsT_tmem_tiles[ds_buf_id],
        q_tiles[q_buf_id],
        dk_tiles[kv_buf_id],
        use_acc=num_steps > 1,
        mBarriers=[q_empties[q_buf_id], dk_fulls[tmem_buf_id]],
    )

    # Compute dq = tl.dot(tl.trans(dsT), k)
    tlx.barrier_wait(ds_fulls[ds_buf_id], ds_phase)
    tlx.barrier_wait(dq_empties[tmem_buf_id], tmem_phase ^ 1)
    dsT_view = tlx.local_trans(ds_tiles[ds_buf_id])
    tlx.async_dot(
        dsT_view,
        k_tiles[kv_buf_id],
        dq_tiles[tmem_buf_id],
        use_acc=False,
        mBarriers=[
            dq_fulls[tmem_buf_id],
        ],
    )
    tlx.tcgen05_commit(k_mma_done[kv_buf_id])

    return blk_idx


@triton.jit
def _bwd_mma_dots_2cta(
    blk_idx,
    num_steps,
    kv_buf_id,
    kv_phase,
    k_tiles,
    v_tiles,
    q_tiles,
    do_tiles,
    qk_tiles,
    qk_fulls,
    qk_empties,
    p_tiles,
    p_fulls,
    dp_tiles,
    dp_fulls,
    dp_empties,
    dv_tiles,
    dv_fulls,
    dv_empties,
    dk_tiles,
    dk_fulls,
    dk_empties,
    dq_tiles,
    dq_fulls,
    dq_empties,
    ds_tiles,
    ds_fulls,
    dsT_tmem_tiles,
    dsT_tmem_fulls,
    do_fulls,
    do_empties,
    q_fulls,
    q_empties,
    k_mma_done,
    k_empties,
    NUM_BUFFERS_Q: tl.constexpr,
    NUM_BUFFERS_DO: tl.constexpr,
    NUM_BUFFERS_TMEM: tl.constexpr,
    NUM_BUFFERS_DS: tl.constexpr,
    BLOCK_N1: tl.constexpr,
    qt_tiles,
    dot_tiles,
    kt_tiles,
    qt_fulls,
    qt_empties,
    dot_fulls,
    dot_empties,
    kt_fulls,
    kt_empties,
    k_fulls,
    v_fulls,
    ds_empties,
    DQ_BUF_OFFSET: tl.constexpr = 0,
    P_BUF_OFFSET: tl.constexpr = 0,
    PERSISTENT: tl.constexpr = False,
    qk_loaded=None,
):
    """2-CTA MMA dot sequence: prolog + main loop + epilog.

    Uses qt_tiles/dot_tiles for dots 1,2 and kt_tiles for dot 5.
    All dots use two_ctas=True.

    Differences from 1-CTA:
    - Dots 1,2 use qt_tiles/dot_tiles (transposed views, split along M)
      instead of q_tiles/do_tiles.
    - Dot 5 uses kt_tiles instead of k_tiles.
    - All dots use two_ctas=True for collaborative MMA.
    - K/V have separate barrier waits (not bundled into q_fulls/do_fulls).
    """

    # Wait for K and V loads to complete (not bundled into q_fulls/do_fulls in 2-CTA).
    tlx.barrier_wait(k_fulls[kv_buf_id], kv_phase)
    tlx.barrier_wait(v_fulls[kv_buf_id], kv_phase)

    q_buf_id, q_phase = get_bufidx_phase(blk_idx, NUM_BUFFERS_Q)
    do_buf_id, do_phase = get_bufidx_phase(blk_idx, NUM_BUFFERS_DO)
    tmem_buf_id, tmem_phase = get_bufidx_phase(blk_idx, NUM_BUFFERS_TMEM)

    # Dot 1: qkT = tl.dot(k, qT)
    tlx.barrier_wait(qt_fulls[q_buf_id], q_phase)
    if PERSISTENT:
        # qk aliases the previous tile's last dQ (epilog Dot 5).
        tlx.barrier_wait(dq_empties[tmem_buf_id], tmem_phase ^ 1)
    qT = tlx.local_trans(qt_tiles[q_buf_id])
    tlx.async_dot(
        k_tiles[kv_buf_id],
        qT,
        qk_tiles[tmem_buf_id],
        use_acc=False,
        mBarriers=[qk_fulls[tmem_buf_id], qt_empties[q_buf_id]],
        two_ctas=True,
    )

    # Dot 2: dpT = tl.dot(v, tl.trans(do))
    tlx.barrier_wait(dot_fulls[do_buf_id], do_phase)
    if PERSISTENT:
        # dp aliases the previous tile's last dsT (read by its epilog Dot 4).
        tlx.barrier_wait(dp_empties[tmem_buf_id], tmem_phase ^ 1)
    doT = tlx.local_trans(dot_tiles[do_buf_id])
    tlx.async_dot(
        v_tiles[kv_buf_id],
        doT,
        dp_tiles[tmem_buf_id],
        use_acc=False,
        mBarriers=[dp_fulls[tmem_buf_id], dot_empties[do_buf_id]],
        two_ctas=True,
    )

    # Dot 3: dv += tl.dot(ppT, do)
    # Wait for do_tiles to be loaded (2-CTA: not bundled into dot_fulls)
    tlx.barrier_wait(do_fulls[do_buf_id], do_phase)
    tlx.barrier_wait(p_fulls[tmem_buf_id], tmem_phase)
    tlx.barrier_wait(dv_empties[kv_buf_id], kv_phase ^ 1)
    tlx.async_dot(
        p_tiles[tmem_buf_id + P_BUF_OFFSET],
        do_tiles[do_buf_id],
        dv_tiles[kv_buf_id],
        use_acc=False,
        mBarriers=[do_empties[do_buf_id]],
        two_ctas=True,
    )
    blk_idx += 1

    # -----------------------------------------------------------
    # Main loop
    # Order: S → dK → dP → dQ → dV
    # -----------------------------------------------------------
    tlx.barrier_wait(dk_empties[kv_buf_id], kv_phase ^ 1)
    # kt is loaded once per n-block and reused across the whole m-loop, so wait
    # on it once here (like k_fulls/v_fulls) instead of every iteration.
    tlx.barrier_wait(kt_fulls[kv_buf_id], kv_phase)
    for j in range(1, num_steps):
        q_buf_id, q_phase = get_bufidx_phase(blk_idx, NUM_BUFFERS_Q)
        tmem_buf_id, tmem_phase = get_bufidx_phase(blk_idx, NUM_BUFFERS_TMEM)

        tlx.barrier_wait(qt_fulls[q_buf_id], q_phase)
        # qk overwrites P(j-1), which Dot 3 of the previous iteration read after
        # waiting p_fulls; tcgen05 MMAs execute in issue order, so no qk_empties.
        prev_blk_idx = blk_idx - 1
        tmem_buf_id_prev, tmem_phase_prev = get_bufidx_phase(prev_blk_idx, NUM_BUFFERS_TMEM)
        tlx.barrier_wait(dq_empties[tmem_buf_id_prev], tmem_phase_prev ^ 1)
        qT = tlx.local_trans(qt_tiles[q_buf_id])
        tlx.async_dot(
            k_tiles[kv_buf_id],
            qT,
            qk_tiles[tmem_buf_id],
            use_acc=False,
            mBarriers=[qk_fulls[tmem_buf_id], qt_empties[q_buf_id]],
            two_ctas=True,
        )

        q_buf_id_prev, q_phase_prev = get_bufidx_phase(prev_blk_idx, NUM_BUFFERS_Q)
        ds_buf_id_prev, ds_phase_prev = get_bufidx_phase(prev_blk_idx, NUM_BUFFERS_DS)

        tlx.barrier_wait(q_fulls[q_buf_id_prev], q_phase_prev)
        tlx.barrier_wait(dsT_tmem_fulls[ds_buf_id_prev], ds_phase_prev)
        tlx.async_dot(
            dsT_tmem_tiles[ds_buf_id_prev],
            q_tiles[q_buf_id_prev],
            dk_tiles[kv_buf_id],
            use_acc=(j - 1) > 0,
            mBarriers=[q_empties[q_buf_id_prev], dp_empties[ds_buf_id_prev]],
            two_ctas=True,
        )

        do_buf_id, do_phase = get_bufidx_phase(blk_idx, NUM_BUFFERS_DO)
        tlx.barrier_wait(dot_fulls[do_buf_id], do_phase)
        tlx.barrier_wait(dp_empties[tmem_buf_id], tmem_phase ^ 1)
        doT = tlx.local_trans(dot_tiles[do_buf_id])
        tlx.async_dot(
            v_tiles[kv_buf_id],
            doT,
            dp_tiles[tmem_buf_id],
            use_acc=False,
            mBarriers=[dp_fulls[tmem_buf_id], dot_empties[do_buf_id]],
            two_ctas=True,
        )
        # Dot 5: dq = tl.dot(tl.trans(dsT), k)
        # dq_empties[prev] was already waited before Dot 1 (qk aliases the dq
        # TMEM region), and kt_fulls is now waited once before the loop, so
        # neither needs re-waiting here.
        tlx.barrier_wait(ds_fulls[ds_buf_id_prev], ds_phase_prev)
        # dq (cols 64-127) aliases the qk TMEM region, which still holds qk(j);
        # ds_fulls above only proves compute consumed qk(j-1) (one iteration
        # stale on the single-buffered TMEM ring). Wait until compute has loaded
        # qk(j) into registers. P(j) (cols 0-63) does not overlap dq, so unlike
        # Dot 3, Dot 5 does not wait for it (as in FA4).
        tlx.barrier_wait(qk_loaded[tmem_buf_id], tmem_phase)
        dsT_view = tlx.local_trans(ds_tiles[ds_buf_id_prev])
        tlx.async_dot(
            dsT_view,
            kt_tiles[kv_buf_id],
            dq_tiles[tmem_buf_id_prev + DQ_BUF_OFFSET],
            use_acc=False,
            mBarriers=[dq_fulls[tmem_buf_id_prev], ds_empties[ds_buf_id_prev]],
            two_ctas=True,
        )
        # Dot 3: dv += tl.dot(ppT, do)
        tlx.barrier_wait(do_fulls[do_buf_id], do_phase)
        tlx.barrier_wait(p_fulls[tmem_buf_id], tmem_phase)
        tlx.async_dot(
            p_tiles[tmem_buf_id + P_BUF_OFFSET],
            do_tiles[do_buf_id],
            dv_tiles[kv_buf_id],
            use_acc=True,
            mBarriers=[do_empties[do_buf_id]],
            two_ctas=True,
        )
        blk_idx += 1

    # Commit dv accumulation after all loop iterations
    tlx.tcgen05_commit(dv_fulls[kv_buf_id], two_ctas=True)

    # -----------------------------------------------------------
    # Epilog
    # 4. dk += tl.dot(dsT, q) (TMEM path)
    # 5. dq = tl.dot(tl.trans(dsT), k)
    # -----------------------------------------------------------
    prev_blk_idx = blk_idx - 1
    q_buf_id, q_phase = get_bufidx_phase(prev_blk_idx, NUM_BUFFERS_Q)
    tmem_buf_id, tmem_phase = get_bufidx_phase(prev_blk_idx, NUM_BUFFERS_TMEM)
    ds_buf_id, ds_phase = get_bufidx_phase(prev_blk_idx, NUM_BUFFERS_DS)
    # Compute dk += tl.dot(dsT, q)
    # Read dsT from TMEM (faster MMA read path than SMEM).
    # Wait for q_tiles load (2-CTA: Dot 1 uses qt_tiles, not q_tiles).
    tlx.barrier_wait(q_fulls[q_buf_id], q_phase)
    tlx.barrier_wait(dsT_tmem_fulls[ds_buf_id], ds_phase)
    tlx.async_dot(
        dsT_tmem_tiles[ds_buf_id],
        q_tiles[q_buf_id],
        dk_tiles[kv_buf_id],
        use_acc=num_steps > 1,
        mBarriers=[q_empties[q_buf_id], dk_fulls[kv_buf_id], dp_empties[ds_buf_id]],
        two_ctas=True,
    )

    # Compute dq = tl.dot(tl.trans(dsT), k)
    tlx.barrier_wait(ds_fulls[ds_buf_id], ds_phase)
    tlx.barrier_wait(dq_empties[tmem_buf_id], tmem_phase ^ 1)
    dsT_view = tlx.local_trans(ds_tiles[ds_buf_id])
    tlx.barrier_wait(kt_fulls[kv_buf_id], kv_phase)
    if PERSISTENT:
        # Release ds_tiles for the next tile's first dS store.
        tlx.async_dot(
            dsT_view,
            kt_tiles[kv_buf_id],
            dq_tiles[tmem_buf_id + DQ_BUF_OFFSET],
            use_acc=False,
            mBarriers=[dq_fulls[tmem_buf_id], ds_empties[ds_buf_id]],
            two_ctas=True,
        )
    else:
        tlx.async_dot(
            dsT_view,
            kt_tiles[kv_buf_id],
            dq_tiles[tmem_buf_id + DQ_BUF_OFFSET],
            use_acc=False,
            mBarriers=[
                dq_fulls[tmem_buf_id],
            ],
            two_ctas=True,
        )
    tlx.tcgen05_commit(k_mma_done[kv_buf_id], two_ctas=True)
    tlx.tcgen05_commit(kt_empties[kv_buf_id], two_ctas=True)
    # Release k_empties from the leader's mma group (two_ctas updates each CTA's
    # copy). This tracks only the last K read; with CLC the default task also
    # arrives once the dK/dV staging stores that alias k_tiles/v_tiles drain.
    tlx.tcgen05_commit(k_empties[kv_buf_id], two_ctas=True)

    return blk_idx


@triton.jit
def _bwd_load_1cta(
    blk_idx,
    off_chz,
    batch,
    head,
    start_m,
    start_n,
    num_steps,
    tile_count,
    desc_k,
    desc_v,
    desc_q,
    desc_do,
    desc_m,
    desc_delta,
    M_ptr,
    delta_ptr,
    k_tiles,
    v_tiles,
    q_tiles,
    do_tiles,
    sM_tiles,
    sD_tiles,
    k_empties,
    q_fulls,
    q_empties,
    do_fulls,
    do_empties,
    m_fulls,
    m_empties,
    d_fulls,
    d_empties,
    K_BYTES_PER_ELEM: tl.constexpr,
    V_BYTES_PER_ELEM: tl.constexpr,
    Q_BYTES_PER_ELEM: tl.constexpr,
    DO_BYTES_PER_ELEM: tl.constexpr,
    BLOCK_M1: tl.constexpr,
    BLOCK_N1: tl.constexpr,
    NUM_BUFFERS_KV: tl.constexpr,
    NUM_BUFFERS_Q: tl.constexpr,
    NUM_BUFFERS_DO: tl.constexpr,
    M_STAGE: tl.constexpr,
    D_STAGE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    STAGE: tl.constexpr,
    NUM_CTAS: tl.constexpr,
    cluster_cta_rank,
    is_leader,
):
    start_block_n = start_n * BLOCK_N1
    kv_buf_id, kv_phase = get_bufidx_phase(tile_count, NUM_BUFFERS_KV)

    # Load K+Q bundled on q_fulls (prologue: first m_block includes K)
    curr_m = start_m
    step_m = BLOCK_M1
    q_buf_id, q_phase = get_bufidx_phase(blk_idx, NUM_BUFFERS_Q)
    tlx.barrier_wait(k_empties[kv_buf_id], kv_phase ^ 1)
    tlx.barrier_wait(q_empties[q_buf_id], q_phase ^ 1)
    tlx.barrier_expect_bytes(
        q_fulls[q_buf_id],
        K_BYTES_PER_ELEM * BLOCK_N1 * HEAD_DIM + Q_BYTES_PER_ELEM * BLOCK_M1 * (HEAD_DIM // NUM_CTAS))
    tlx.async_descriptor_load(
        desc_k,
        k_tiles[kv_buf_id],
        [batch, head, start_block_n, 0],
        q_fulls[q_buf_id],
    )
    tlx.async_descriptor_load(
        desc_q,
        q_tiles[q_buf_id],
        [batch, head, curr_m, cluster_cta_rank * (HEAD_DIM // NUM_CTAS)],
        q_fulls[q_buf_id],
    )

    # Load M (raw bulk copy — no TMA descriptor needed)
    m_buf_id, m_phase = get_bufidx_phase(blk_idx, M_STAGE)
    tlx.barrier_wait(m_empties[m_buf_id], m_phase ^ 1)
    # Order the compute warps' reads of the slot, released through this barrier, before the async refill.
    tlx.fence("async_shared")
    tlx.barrier_expect_bytes(m_fulls[m_buf_id], 4 * BLOCK_M1)
    tlx.async_load(M_ptr + off_chz + curr_m, sM_tiles[m_buf_id], bulk=True, barrier=m_fulls[m_buf_id])

    # Load V+dO bundled on do_fulls (prologue: first m_block includes V)
    do_buf_id, do_phase = get_bufidx_phase(blk_idx, NUM_BUFFERS_DO)
    tlx.barrier_wait(do_empties[do_buf_id], do_phase ^ 1)
    tlx.barrier_expect_bytes(
        do_fulls[do_buf_id],
        V_BYTES_PER_ELEM * BLOCK_N1 * HEAD_DIM + DO_BYTES_PER_ELEM * BLOCK_M1 * (HEAD_DIM // NUM_CTAS))
    tlx.async_descriptor_load(
        desc_v,
        v_tiles[kv_buf_id],
        [batch, head, start_block_n, 0],
        do_fulls[do_buf_id],
    )
    tlx.async_descriptor_load(
        desc_do,
        do_tiles[do_buf_id],
        [batch, head, curr_m, cluster_cta_rank * (HEAD_DIM // NUM_CTAS)],
        do_fulls[do_buf_id],
    )

    # Load D (raw bulk copy — no TMA descriptor needed)
    d_buf_id, d_phase = get_bufidx_phase(blk_idx, D_STAGE)
    tlx.barrier_wait(d_empties[d_buf_id], d_phase ^ 1)
    # Order the compute warps' reads of the slot, released through this barrier, before the async refill.
    tlx.fence("async_shared")
    tlx.barrier_expect_bytes(d_fulls[d_buf_id], 4 * BLOCK_M1)
    tlx.async_load(delta_ptr + off_chz + curr_m, sD_tiles[d_buf_id], bulk=True, barrier=d_fulls[d_buf_id])

    curr_m += step_m
    blk_idx += 1

    for _ in range(1, num_steps):
        q_buf_id, q_phase = get_bufidx_phase(blk_idx, NUM_BUFFERS_Q)
        do_buf_id, do_phase = get_bufidx_phase(blk_idx, NUM_BUFFERS_DO)
        # Load Q
        tlx.barrier_wait(q_empties[q_buf_id], q_phase ^ 1)
        tlx.barrier_expect_bytes(q_fulls[q_buf_id], Q_BYTES_PER_ELEM * BLOCK_M1 * (HEAD_DIM // NUM_CTAS))
        tlx.async_descriptor_load(
            desc_q,
            q_tiles[q_buf_id],
            [batch, head, curr_m, cluster_cta_rank * (HEAD_DIM // NUM_CTAS)],
            q_fulls[q_buf_id],
        )

        # Load M (raw bulk copy)
        m_buf_id, m_phase = get_bufidx_phase(blk_idx, M_STAGE)
        tlx.barrier_wait(m_empties[m_buf_id], m_phase ^ 1)
        # Order the compute warps' reads of the slot, released through this barrier, before the async refill.
        tlx.fence("async_shared")
        tlx.barrier_expect_bytes(m_fulls[m_buf_id], 4 * BLOCK_M1)
        tlx.async_load(M_ptr + off_chz + curr_m, sM_tiles[m_buf_id], bulk=True, barrier=m_fulls[m_buf_id])

        # Load dO
        tlx.barrier_wait(do_empties[do_buf_id], do_phase ^ 1)
        tlx.barrier_expect_bytes(do_fulls[do_buf_id], DO_BYTES_PER_ELEM * BLOCK_M1 * (HEAD_DIM // NUM_CTAS))
        tlx.async_descriptor_load(
            desc_do,
            do_tiles[do_buf_id],
            [batch, head, curr_m, cluster_cta_rank * (HEAD_DIM // NUM_CTAS)],
            do_fulls[do_buf_id],
        )

        # Load D (raw bulk copy)
        d_buf_id, d_phase = get_bufidx_phase(blk_idx, D_STAGE)
        tlx.barrier_wait(d_empties[d_buf_id], d_phase ^ 1)
        # Order the compute warps' reads of the slot, released through this barrier, before the async refill.
        tlx.fence("async_shared")
        tlx.barrier_expect_bytes(d_fulls[d_buf_id], 4 * BLOCK_M1)
        tlx.async_load(delta_ptr + off_chz + curr_m, sD_tiles[d_buf_id], bulk=True, barrier=d_fulls[d_buf_id])

        curr_m += step_m
        blk_idx += 1

    return blk_idx


@triton.jit
def _bwd_load_2cta(
    blk_idx,
    off_chz,
    batch,
    head,
    start_m,
    start_n,
    num_steps,
    tile_count,
    desc_k,
    desc_v,
    desc_q,
    desc_do,
    desc_m,
    desc_delta,
    M_ptr,
    delta_ptr,
    k_tiles,
    v_tiles,
    q_tiles,
    do_tiles,
    sM_tiles,
    sD_tiles,
    k_empties,
    q_fulls,
    q_empties,
    do_fulls,
    do_empties,
    m_fulls,
    m_empties,
    d_fulls,
    d_empties,
    K_BYTES_PER_ELEM: tl.constexpr,
    V_BYTES_PER_ELEM: tl.constexpr,
    Q_BYTES_PER_ELEM: tl.constexpr,
    DO_BYTES_PER_ELEM: tl.constexpr,
    BLOCK_M1: tl.constexpr,
    BLOCK_N1: tl.constexpr,
    NUM_BUFFERS_KV: tl.constexpr,
    NUM_BUFFERS_Q: tl.constexpr,
    NUM_BUFFERS_DO: tl.constexpr,
    M_STAGE: tl.constexpr,
    D_STAGE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    STAGE: tl.constexpr,
    NUM_CTAS: tl.constexpr,
    cluster_cta_rank,
    is_leader,
    # 2-CTA specific
    k_fulls,
    v_fulls,
    desc_kt,
    desc_qt,
    desc_dot,
    kt_tiles,
    kt_fulls,
    kt_empties,
    qt_tiles,
    qt_fulls,
    qt_empties,
    dot_tiles,
    dot_fulls,
    dot_empties,
):
    start_block_n = start_n * BLOCK_N1
    # Load K — both CTAs load same N-block via two_ctas
    kv_buf_id, kv_phase = get_bufidx_phase(tile_count, NUM_BUFFERS_KV)
    tlx.barrier_wait(k_empties[kv_buf_id], kv_phase ^ 1)
    if is_leader:
        tlx.barrier_expect_bytes(k_fulls[kv_buf_id], K_BYTES_PER_ELEM * BLOCK_N1 * HEAD_DIM * NUM_CTAS)
    tlx.async_descriptor_load(
        desc_k,
        k_tiles[kv_buf_id],
        [batch, head, start_block_n, 0],
        k_fulls[kv_buf_id],
        two_ctas=tl.constexpr(True),
    )

    # Load V
    if is_leader:
        tlx.barrier_expect_bytes(v_fulls[kv_buf_id], V_BYTES_PER_ELEM * BLOCK_N1 * HEAD_DIM * NUM_CTAS)
    tlx.async_descriptor_load(
        desc_v,
        v_tiles[kv_buf_id],
        [batch, head, start_block_n, 0],
        v_fulls[kv_buf_id],
        two_ctas=tl.constexpr(True),
    )

    # In 2-CTA, skip q_tiles prolog load — dot1 uses qt_tiles, not q_tiles.
    # q_tiles will be first loaded in the inner loop for dk.
    curr_m = start_m
    step_m = BLOCK_M1
    q_buf_id, q_phase = get_bufidx_phase(blk_idx, NUM_BUFFERS_Q)
    # Load Qt [HEAD_DIM, BLOCK_M1//2] per CTA (for dots 1,2)
    tlx.barrier_wait(qt_empties[q_buf_id], q_phase ^ 1)
    if is_leader:
        tlx.barrier_expect_bytes(qt_fulls[q_buf_id], Q_BYTES_PER_ELEM * BLOCK_M1 * HEAD_DIM)
    tlx.async_descriptor_load(
        desc_qt,
        qt_tiles[q_buf_id],
        [batch, head, curr_m + cluster_cta_rank * (BLOCK_M1 // NUM_CTAS), 0],
        qt_fulls[q_buf_id],
        two_ctas=tl.constexpr(True),
    )

    # Load M (raw bulk copy)
    m_buf_id, m_phase = get_bufidx_phase(blk_idx, M_STAGE)
    tlx.barrier_wait(m_empties[m_buf_id], m_phase ^ 1)
    # Order the compute warps' reads of the slot, released through this barrier, before the async refill.
    tlx.fence("async_shared")
    tlx.barrier_expect_bytes(m_fulls[m_buf_id], 4 * BLOCK_M1)
    tlx.async_load(M_ptr + off_chz + curr_m, sM_tiles[m_buf_id], bulk=True, barrier=m_fulls[m_buf_id])

    # Load dO: [BLOCK_M1, HEAD_DIM//NUM_CTAS] per CTA
    do_buf_id, do_phase = get_bufidx_phase(blk_idx, NUM_BUFFERS_DO)
    tlx.barrier_wait(do_empties[do_buf_id], do_phase ^ 1)
    if is_leader:
        tlx.barrier_expect_bytes(do_fulls[do_buf_id], DO_BYTES_PER_ELEM * BLOCK_M1 * HEAD_DIM)
    tlx.async_descriptor_load(
        desc_do,
        do_tiles[do_buf_id],
        [batch, head, curr_m, cluster_cta_rank * (HEAD_DIM // NUM_CTAS)],
        do_fulls[do_buf_id],
        two_ctas=tl.constexpr(True),
    )
    # Load dOt [HEAD_DIM, BLOCK_M1//2] per CTA (for dots 1,2)
    tlx.barrier_wait(dot_empties[do_buf_id], do_phase ^ 1)
    if is_leader:
        tlx.barrier_expect_bytes(dot_fulls[do_buf_id], DO_BYTES_PER_ELEM * BLOCK_M1 * HEAD_DIM)
    tlx.async_descriptor_load(
        desc_dot,
        dot_tiles[do_buf_id],
        [batch, head, curr_m + cluster_cta_rank * (BLOCK_M1 // NUM_CTAS), 0],
        dot_fulls[do_buf_id],
        two_ctas=tl.constexpr(True),
    )

    # Load D (raw bulk copy)
    d_buf_id, d_phase = get_bufidx_phase(blk_idx, D_STAGE)
    tlx.barrier_wait(d_empties[d_buf_id], d_phase ^ 1)
    # Order the compute warps' reads of the slot, released through this barrier, before the async refill.
    tlx.fence("async_shared")
    tlx.barrier_expect_bytes(d_fulls[d_buf_id], 4 * BLOCK_M1)
    tlx.async_load(delta_ptr + off_chz + curr_m, sD_tiles[d_buf_id], bulk=True, barrier=d_fulls[d_buf_id])

    # Load Kt (B for dQ = dS @ K), [BLOCK_N1*2, HEAD_DIM//2] per CTA.
    tlx.barrier_wait(kt_empties[kv_buf_id], kv_phase ^ 1)
    lower_start_block_n = start_block_n - cluster_cta_rank * BLOCK_N1
    if is_leader:
        tlx.barrier_expect_bytes(kt_fulls[kv_buf_id], K_BYTES_PER_ELEM * BLOCK_N1 * HEAD_DIM * NUM_CTAS)
    tlx.async_descriptor_load(
        desc_kt,
        kt_tiles[kv_buf_id],
        [batch, head, lower_start_block_n, cluster_cta_rank * (HEAD_DIM // NUM_CTAS)],
        kt_fulls[kv_buf_id],
        two_ctas=tl.constexpr(True),
    )

    curr_m += step_m
    blk_idx += 1

    for _ in range(1, num_steps):
        q_buf_id, q_phase = get_bufidx_phase(blk_idx, NUM_BUFFERS_Q)
        do_buf_id, do_phase = get_bufidx_phase(blk_idx, NUM_BUFFERS_DO)

        tlx.barrier_wait(qt_empties[q_buf_id], q_phase ^ 1)
        if is_leader:
            tlx.barrier_expect_bytes(qt_fulls[q_buf_id], Q_BYTES_PER_ELEM * BLOCK_M1 * HEAD_DIM)
        tlx.async_descriptor_load(
            desc_qt,
            qt_tiles[q_buf_id],
            [batch, head, curr_m + cluster_cta_rank * (BLOCK_M1 // NUM_CTAS), 0],
            qt_fulls[q_buf_id],
            two_ctas=tl.constexpr(True),
        )

        tlx.barrier_wait(dot_empties[do_buf_id], do_phase ^ 1)
        if is_leader:
            tlx.barrier_expect_bytes(dot_fulls[do_buf_id], DO_BYTES_PER_ELEM * BLOCK_M1 * HEAD_DIM)
        tlx.async_descriptor_load(
            desc_dot,
            dot_tiles[do_buf_id],
            [batch, head, curr_m + cluster_cta_rank * (BLOCK_M1 // NUM_CTAS), 0],
            dot_fulls[do_buf_id],
            two_ctas=tl.constexpr(True),
        )

        prev_q_buf_id, prev_q_phase = get_bufidx_phase(blk_idx - 1, NUM_BUFFERS_Q)
        tlx.barrier_wait(q_empties[prev_q_buf_id], prev_q_phase ^ 1)
        if is_leader:
            tlx.barrier_expect_bytes(q_fulls[prev_q_buf_id], Q_BYTES_PER_ELEM * BLOCK_M1 * HEAD_DIM)
        tlx.async_descriptor_load(
            desc_q,
            q_tiles[prev_q_buf_id],
            [batch, head, curr_m - step_m, cluster_cta_rank * (HEAD_DIM // NUM_CTAS)],
            q_fulls[prev_q_buf_id],
            two_ctas=tl.constexpr(True),
        )

        # Load M (raw bulk copy)
        m_buf_id, m_phase = get_bufidx_phase(blk_idx, M_STAGE)
        tlx.barrier_wait(m_empties[m_buf_id], m_phase ^ 1)
        # Order the compute warps' reads of the slot, released through this barrier, before the async refill.
        tlx.fence("async_shared")
        tlx.barrier_expect_bytes(m_fulls[m_buf_id], 4 * BLOCK_M1)
        tlx.async_load(M_ptr + off_chz + curr_m, sM_tiles[m_buf_id], bulk=True, barrier=m_fulls[m_buf_id])

        # Load dO: [BLOCK_M1, HEAD_DIM//NUM_CTAS] per CTA
        tlx.barrier_wait(do_empties[do_buf_id], do_phase ^ 1)
        if is_leader:
            tlx.barrier_expect_bytes(do_fulls[do_buf_id], DO_BYTES_PER_ELEM * BLOCK_M1 * HEAD_DIM)
        tlx.async_descriptor_load(
            desc_do,
            do_tiles[do_buf_id],
            [batch, head, curr_m, cluster_cta_rank * (HEAD_DIM // NUM_CTAS)],
            do_fulls[do_buf_id],
            two_ctas=tl.constexpr(True),
        )

        # Load D (raw bulk copy)
        d_buf_id, d_phase = get_bufidx_phase(blk_idx, D_STAGE)
        tlx.barrier_wait(d_empties[d_buf_id], d_phase ^ 1)
        # Order the compute warps' reads of the slot, released through this barrier, before the async refill.
        tlx.fence("async_shared")
        tlx.barrier_expect_bytes(d_fulls[d_buf_id], 4 * BLOCK_M1)
        tlx.async_load(delta_ptr + off_chz + curr_m, sD_tiles[d_buf_id], bulk=True, barrier=d_fulls[d_buf_id])

        curr_m += step_m
        blk_idx += 1

    # Load q_tiles for the last M-block (epilog dk will consume)
    last_q_buf_id, last_q_phase = get_bufidx_phase(blk_idx - 1, NUM_BUFFERS_Q)
    tlx.barrier_wait(q_empties[last_q_buf_id], last_q_phase ^ 1)
    if is_leader:
        tlx.barrier_expect_bytes(q_fulls[last_q_buf_id], Q_BYTES_PER_ELEM * BLOCK_M1 * HEAD_DIM)
    tlx.async_descriptor_load(
        desc_q,
        q_tiles[last_q_buf_id],
        [batch, head, curr_m - step_m, cluster_cta_rank * (HEAD_DIM // NUM_CTAS)],
        q_fulls[last_q_buf_id],
        two_ctas=tl.constexpr(True),
    )

    return blk_idx


@triton.jit
def _bwd_compute_inner_loop(
    start_n,
    qk_fulls,
    qk_tiles,
    qk_empties,
    p_tiles,
    p_fulls,
    dp_empties,
    dp_fulls,
    dp_tiles,
    ds_tiles,
    ds_fulls,
    dsT_tmem_tiles,
    dsT_tmem_fulls,
    sM_tiles,
    sD_tiles,
    m_fulls,
    m_empties,
    d_fulls,
    d_empties,
    curr_m,
    blk_idx,
    step_m,
    do_out_dtype,
    q_out_dtype,
    N_CTX,
    qk_scale,
    NUM_BUFFERS_TMEM: tl.constexpr,
    NUM_BUFFERS_DS: tl.constexpr,
    BLOCK_M1: tl.constexpr,
    BLOCK_N1: tl.constexpr,
    NUM_COMPUTE_SLICES: tl.constexpr,
    STAGE: tl.constexpr,
    REUSE_DP_FOR_DQ: tl.constexpr,
    M_STAGE: tl.constexpr,
    D_STAGE: tl.constexpr,
    # 2-CTA params (defaults for 1-CTA)
    USE_2CTA: tl.constexpr = False,
    NUM_CTAS: tl.constexpr = 1,
    dsT_xchg_tiles=None,
    ds_xchg_tiles=None,
    ds_peer_fulls=None,
    ds_empties=None,
    dsT_fulls=None,
    cluster_cta_rank=0,
    P_BUF_OFFSET: tl.constexpr = 0,
    num_steps_override=0,
    qk_loaded=None,
):
    # [BLOCK_N1, BLOCK_M1] row-major: lanes and the first 2 warp bits walk rows,
    # the last warp bit picks a 32-column chunk, registers hold 32 columns plus
    # the matching chunk in the other M-half.
    HALF_SPLIT_LAYOUT: tl.constexpr = tlx.layout(
        shape=((32, 4, 2), (32, 2)),
        stride=((BLOCK_M1, 32 * BLOCK_M1, 32), (1, BLOCK_M1 // 2)),
    )
    start_block_n = start_n * BLOCK_N1
    offs_n = start_block_n + tl.arange(0, BLOCK_N1)
    if num_steps_override > 0:
        num_steps = num_steps_override
    else:
        lo, hi = _get_unfused_bwd_loop_bounds(start_n, N_CTX, BLOCK_N1, STAGE)
        num_steps = (hi - lo) // BLOCK_M1
    for _ in range(num_steps):
        tmem_buf_id, tmem_phase = get_bufidx_phase(blk_idx, NUM_BUFFERS_TMEM)
        ds_buf_id, _ = get_bufidx_phase(blk_idx, NUM_BUFFERS_DS)

        # Wait for QK first (from MMA, typically ready sooner), then M.
        # D wait is deferred to right before dS computation (like FA4).
        m_buf_id, m_phase = get_bufidx_phase(blk_idx, M_STAGE)
        d_buf_id, d_phase = get_bufidx_phase(blk_idx, D_STAGE)
        tlx.barrier_wait(qk_fulls[tmem_buf_id], tmem_phase)
        tlx.barrier_wait(m_fulls[m_buf_id], m_phase)

        if USE_2CTA:
            # Pin a 32x32b TMEM layout where each warpgroup holds 32 columns of
            # each M-half (cols 0-31 + 64-95, or 32-63 + 96-127), so splitting
            # dsT into M-halves below is a register-only split.
            qkT = tlx.local_load(qk_tiles[tmem_buf_id], layout=HALF_SPLIT_LAYOUT)
            # S is in registers: Dot 5 may now write dQ over the upper half of the S region.
            tlx.barrier_arrive(qk_loaded[tmem_buf_id], 1, remote_cta_rank=0)
        else:
            qkT = tlx.local_load(qk_tiles[tmem_buf_id])
        m = tlx.local_load(sM_tiles[m_buf_id])
        # qkT/pT are transposed: [BLOCK_N1 (keys), BLOCK_M1 (queries)]. Apply the
        # causal mask to the logits via the R2P bitmask helper (keep query-cols
        # m >= key-row n), then exp2 (exp2(-inf) = 0), avoiding the per-element
        # ISETP arithmetic of `offs_m >= offs_n`.
        sT = _fma_f32x2(qkT, qk_scale, -m[None, :])
        if STAGE == 1:
            col_limit_left = (offs_n - curr_m)[:, None]
            sT = _apply_causal_mask(sT, col_limit_left, BLOCK_M1, keep_ge=True)
        pT = tl.math.exp2(sT)

        # Store P to TMEM.
        ppT = pT.to(do_out_dtype)
        tlx.local_store(p_tiles[tmem_buf_id + P_BUF_OFFSET], ppT)
        # P aliases the QK TMEM region, so qk_empties (which frees that region for
        # reuse) must be signaled after P is stored, not before. In 2-CTA, p_fulls
        # alone does that: Dot 1 is issued after Dot 3, which waits p_fulls. The
        # local_store->TMEM lowering auto-emits tcgen05.wait::st, so p_fulls
        # already observes the completed P store; no manual wait.
        if USE_2CTA:
            # These TMEM handshakes do not publish ordinary memory.
            tlx.barrier_arrive(p_fulls[tmem_buf_id], 1, remote_cta_rank=0)
        else:
            tlx.barrier_arrive(qk_empties[tmem_buf_id])
            tlx.barrier_arrive(p_fulls[tmem_buf_id])

        # --- Phase 3: Compute dS = pT * (dpT - Di). ---
        tlx.barrier_wait(dp_fulls[tmem_buf_id], tmem_phase)
        if USE_2CTA:
            dpT = tlx.local_load(dp_tiles[tmem_buf_id], layout=HALF_SPLIT_LAYOUT)
        else:
            dpT = tlx.local_load(dp_tiles[tmem_buf_id])
        tlx.barrier_wait(d_fulls[d_buf_id], d_phase)
        Di = tlx.local_load(sD_tiles[d_buf_id])
        tlx.barrier_arrive(m_empties[m_buf_id])
        tlx.barrier_arrive(d_empties[d_buf_id])
        dsT = pT * (dpT - Di[None, :])
        dsT = dsT.to(q_out_dtype)
        tlx.local_store(dsT_tmem_tiles[ds_buf_id], dsT)
        # dsT aliases the dP TMEM region, so dp_empties (which frees that region
        # for reuse) must be signaled after dsT is stored, not before. The
        # local_store->TMEM lowering auto-emits tcgen05.wait::st (+barrier), so the
        # dsT_tmem_fulls arrive and the 2-CTA TMEM read-back below both observe the
        # completed store; no manual wait.
        if not REUSE_DP_FOR_DQ and not USE_2CTA:
            tlx.barrier_arrive(dp_empties[tmem_buf_id])
        # 2-CTA: exchange half of dS with peer via DSMEM, then
        # overwrite ds_tiles so it contains mixed dS from both CTAs.
        if USE_2CTA:
            # This token reports TMEM store completion, not SMEM publication.
            tlx.barrier_arrive(dsT_tmem_fulls[ds_buf_id], 1, remote_cta_rank=0)
            _, ds_phase = get_bufidx_phase(blk_idx, NUM_BUFFERS_DS)
            # Wait for MMA Dot 5 to finish reading ds_tiles before overwriting.
            tlx.barrier_wait(ds_empties[ds_buf_id], ds_phase ^ 1)
            # Dot 5 has consumed the previous exchange, so ds_peer_fulls' previous
            # phase is complete; arm it here, where the threads are already in step.
            tlx.barrier_expect_bytes(ds_peer_fulls[ds_buf_id], 2 * BLOCK_N1 * (BLOCK_M1 // NUM_CTAS))
            peer_rank = 1 - cluster_cta_rank
            # Split own/peer M-columns of dsT in registers, store to SMEM.
            dsT_lo, dsT_hi = _split_n_2D(dsT, 2)
            # Pick the SMEM destinations by rank, not the data: swapping the halves
            # costs a SEL or MOV per register.
            if cluster_cta_rank == 0:
                own_smem = tlx.local_slice(ds_tiles[ds_buf_id], [0, 0], [BLOCK_N1, BLOCK_M1 // NUM_CTAS])
                # Same type as the ds_xchg_tiles view so either can flow out of the if.
                lo_smem = tlx.local_reinterpret(own_smem, ds_tiles.dtype, [BLOCK_N1, BLOCK_M1 // NUM_CTAS],
                                                layout=ds_xchg_tiles.type.layout, pin=False)
                hi_smem = ds_xchg_tiles[ds_buf_id]
            else:
                own_smem = tlx.local_slice(ds_tiles[ds_buf_id], [BLOCK_N1, 0], [BLOCK_N1, BLOCK_M1 // NUM_CTAS])
                lo_smem = ds_xchg_tiles[ds_buf_id]
                hi_smem = tlx.local_reinterpret(own_smem, ds_tiles.dtype, [BLOCK_N1, BLOCK_M1 // NUM_CTAS],
                                                layout=ds_xchg_tiles.type.layout, pin=False)
            tlx.local_store(lo_smem, dsT_lo)
            # dsT_tmem is no longer needed, MMA can overwrite dp/dq TMEM.
            tlx.barrier_arrive(dp_empties[tmem_buf_id], 1, remote_cta_rank=0)
            tlx.local_store(hi_smem, dsT_hi)
            tlx.fence("async_shared")
            remote_dst = own_smem
            tlx.async_remote_shmem_copy(
                dst=remote_dst,
                src=ds_xchg_tiles[ds_buf_id],
                remote_cta_rank=peer_rank,
                barrier=ds_peer_fulls[ds_buf_id],
            )
            # NOTE: ds_peer_fulls wait + ds_fulls signal moved to relay task.
        else:
            tlx.local_store(ds_tiles[ds_buf_id], dsT)
            tlx.fence("async_shared")
            tlx.barrier_arrive(ds_fulls[ds_buf_id])
            tlx.barrier_arrive(dsT_tmem_fulls[ds_buf_id])

        curr_m += step_m
        blk_idx += 1
    return curr_m, blk_idx


@triton.jit
def _bwd_tile_coords(tile_n, tile_h, tile_b, H, N_CTX, cluster_cta_rank, BLOCK_M1: tl.constexpr, BLOCK_N1: tl.constexpr,
                     NUM_CTAS: tl.constexpr, STAGE: tl.constexpr):
    """Per-tile coordinates of the (n-block, head, batch) tile at grid index (tile_n, tile_h, tile_b)."""
    off_chz = ((tile_b * H + tile_h) * N_CTX).to(tl.int64)
    if NUM_CTAS == 2 and STAGE == 3:
        # Causal 2-CTA: both CTAs must iterate the same M-blocks
        # because the MMA is collaborative (two_ctas=True).
        # Use the lower CTA's start_n to compute start_m.
        start_m = _get_start_m_bwd(tile_n - cluster_cta_rank, BLOCK_N1, STAGE)
    else:
        start_m = _get_start_m_bwd(tile_n, BLOCK_N1, STAGE)
    num_steps = (N_CTX - start_m) // BLOCK_M1
    return tile_n, tile_h, tile_b, off_chz, start_m, num_steps


@triton.jit
def _bwd_next_tile(clc_context, clc_phase, USE_CLC: tl.constexpr, NUM_CTAS: tl.constexpr):
    """Grid index of this CTA's next tile; tile_n is -1 when there is none."""
    if USE_CLC:
        tile_n, tile_h, tile_b = tlx.clc_consumer(clc_context, clc_phase, multi_ctas=NUM_CTAS > 1, return_3d=True)
        clc_phase ^= 1
    else:
        tile_n = tl.full([], -1, tl.int32)
        tile_h = tile_n
        tile_b = tile_n
    return tile_n, tile_h, tile_b, clc_phase


@triton.jit
def _attn_bwd_ws(
    desc_q,
    desc_k,
    desc_v,
    sm_scale,  #
    desc_do,  #
    desc_dq,
    desc_dk,
    desc_dv,  #
    desc_m,
    desc_delta,
    M_ptr,
    delta_ptr,
    dq_accum_ptr,
    H,
    Z,
    N_CTX,  #
    # 2-CTA descriptors (pass dummy descriptors for 1-CTA).
    desc_kt,
    desc_qt,
    desc_dot,
    BLOCK_M1: tl.constexpr,  #
    BLOCK_N1: tl.constexpr,  #
    BLK_SLICE_FACTOR: tl.constexpr,  #
    HEAD_DIM: tl.constexpr,
    NUM_BUFFERS_KV: tl.constexpr,
    NUM_BUFFERS_Q: tl.constexpr,
    NUM_BUFFERS_DO: tl.constexpr,
    NUM_BUFFERS_DS: tl.constexpr,
    NUM_BUFFERS_TMEM: tl.constexpr,
    NUM_COMPUTE_SLICES: tl.constexpr,
    DQ_REDUCE_STAGES: tl.constexpr,
    DQ_REDUCE_NCOL: tl.constexpr,
    DKV_STORE_NCOL: tl.constexpr,
    STAGE: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    USE_WARP_BARRIER: tl.constexpr = False,
    EPILOGUE_SUBTILE: tl.constexpr = 4,
    NUM_CTAS: tl.constexpr = 1,
    # 2-CTA only: if > 0, reduce dQ with non-tensor bulk reduces of
    # [BLOCK_M1, DQ_BULK_NCOL] chunks through a DQ_BULK_STAGES-deep ring (FA4
    # style) instead of tensor-map reduces of DQ_SLICE_N-column slices.
    DQ_BULK_NCOL: tl.constexpr = 0,
    DQ_BULK_STAGES: tl.constexpr = 4,
):
    # Runtime error if NUM_BUFFERS_DO != 1
    tl.static_assert(NUM_BUFFERS_DO == 1)

    # If we have BLOCK_M1 == 128 and HEAD_DIM == 128 we don't have enough
    # TMEM. We may need to expand this condition across other configs in
    # the future.
    # Note: Setting REUSE_DP_FOR_DQ=False with BLOCK_M1 == 64 and
    # HEAD_DIM == 128 will result in an accuracy issue.
    REUSE_DP_FOR_DQ: tl.constexpr = (BLOCK_M1 == 128) and (HEAD_DIM == 128) and (NUM_CTAS == 1)

    USE_2CTA: tl.constexpr = NUM_CTAS == 2

    # Compute bytes per element for each tensor type
    Q_BYTES_PER_ELEM: tl.constexpr = tlx.size_of(tlx.dtype_of(desc_q))
    K_BYTES_PER_ELEM: tl.constexpr = tlx.size_of(tlx.dtype_of(desc_k))
    V_BYTES_PER_ELEM: tl.constexpr = tlx.size_of(tlx.dtype_of(desc_v))
    DO_BYTES_PER_ELEM: tl.constexpr = tlx.size_of(tlx.dtype_of(desc_do))

    # 2-CTA runs persistently with cluster launch control (CLC): each cluster
    # starts on its own tile, then cancels not-yet-launched clusters and takes
    # their tiles. Every task walks the same tile sequence; barrier counters
    # carry across tiles.
    USE_CLC: tl.constexpr = USE_2CTA
    tl.static_assert(not USE_CLC or (NUM_BUFFERS_TMEM == 1 and NUM_BUFFERS_DS == 1))

    # =========================================================================
    # Allocate all barriers (before SMEM/TMEM allocations)
    # =========================================================================
    M_STAGE: tl.constexpr = 1 if USE_2CTA else 2
    D_STAGE: tl.constexpr = 2

    # K/V are bundled into Q/dO barriers (loaded once per n_block in prologue).
    # k_mma_done: signaled by MMA task after dq dot (last k_tiles read).
    k_mma_done = tlx.alloc_barriers(num_barriers=NUM_BUFFERS_KV)
    # CLC: the next tile's K/V loads overwrite the dK/dV staging aliases, so the
    # default task's staging-store completion also gates the refill.
    k_empties = tlx.alloc_barriers(num_barriers=NUM_BUFFERS_KV, arrive_count=2 if USE_CLC else 1)
    q_fulls = tlx.alloc_barriers(num_barriers=NUM_BUFFERS_Q)
    q_empties = tlx.alloc_barriers(num_barriers=NUM_BUFFERS_Q)
    do_fulls = tlx.alloc_barriers(num_barriers=NUM_BUFFERS_DO)
    do_empties = tlx.alloc_barriers(num_barriers=NUM_BUFFERS_DO)
    m_fulls = tlx.alloc_barriers(num_barriers=M_STAGE)
    d_fulls = tlx.alloc_barriers(num_barriers=D_STAGE)
    # 2-CTA: the compute task's arrives are per-thread (warp barriers), so they
    # need no warpgroup bar.sync; remote ones count arrivals from both CTAs.
    if USE_2CTA:
        m_empties = tlx.alloc_warp_barrier(num_barriers=M_STAGE, num_warps=8)
        d_empties = tlx.alloc_warp_barrier(num_barriers=D_STAGE, num_warps=8)
    else:
        m_empties = tlx.alloc_barriers(num_barriers=M_STAGE)
        d_empties = tlx.alloc_barriers(num_barriers=D_STAGE)
    if USE_WARP_BARRIER:
        ds_fulls = tlx.alloc_warp_barrier(num_barriers=NUM_BUFFERS_TMEM, num_warps=8)
    else:
        ds_fulls = tlx.alloc_barriers(num_barriers=NUM_BUFFERS_TMEM, arrive_count=NUM_CTAS)
    if USE_2CTA:
        dsT_tmem_fulls = tlx.alloc_warp_barrier(num_barriers=NUM_BUFFERS_DS, num_warps=8, num_arrivals=NUM_CTAS)
    else:
        dsT_tmem_fulls = tlx.alloc_barriers(num_barriers=NUM_BUFFERS_DS, arrive_count=NUM_CTAS)

    qk_fulls = tlx.alloc_barriers(num_barriers=NUM_BUFFERS_TMEM)
    if USE_2CTA:
        qk_loaded = tlx.alloc_warp_barrier(num_barriers=NUM_BUFFERS_TMEM, num_warps=8, num_arrivals=NUM_CTAS)
    else:
        qk_loaded = None
    if USE_WARP_BARRIER:
        qk_empties = tlx.alloc_warp_barrier(num_barriers=NUM_BUFFERS_TMEM, num_warps=8)
        p_fulls = tlx.alloc_warp_barrier(num_barriers=NUM_BUFFERS_TMEM, num_warps=8)
    else:
        qk_empties = tlx.alloc_barriers(num_barriers=NUM_BUFFERS_TMEM, arrive_count=NUM_CTAS)
        if USE_2CTA:
            p_fulls = tlx.alloc_warp_barrier(num_barriers=NUM_BUFFERS_TMEM, num_warps=8, num_arrivals=NUM_CTAS)
        else:
            p_fulls = tlx.alloc_barriers(num_barriers=NUM_BUFFERS_TMEM, arrive_count=NUM_CTAS)
    dp_fulls = tlx.alloc_barriers(num_barriers=NUM_BUFFERS_TMEM)
    dq_fulls = tlx.alloc_barriers(num_barriers=NUM_BUFFERS_TMEM)
    if USE_WARP_BARRIER:
        dq_empties = tlx.alloc_warp_barrier(num_barriers=NUM_BUFFERS_TMEM, num_warps=4)
    else:
        dq_empties = tlx.alloc_barriers(num_barriers=NUM_BUFFERS_TMEM, arrive_count=NUM_CTAS)

    dv_fulls = tlx.alloc_barriers(num_barriers=NUM_BUFFERS_KV)
    if USE_WARP_BARRIER:
        dv_empties = tlx.alloc_warp_barrier(num_barriers=NUM_BUFFERS_KV, num_warps=8)
    else:
        dv_empties = tlx.alloc_barriers(num_barriers=NUM_BUFFERS_KV, arrive_count=NUM_CTAS)
    dk_fulls = tlx.alloc_barriers(num_barriers=NUM_BUFFERS_KV)
    if USE_WARP_BARRIER:
        dk_empties = tlx.alloc_warp_barrier(num_barriers=NUM_BUFFERS_KV, num_warps=8)
    else:
        dk_empties = tlx.alloc_barriers(num_barriers=NUM_BUFFERS_KV, arrive_count=NUM_CTAS)

    if REUSE_DP_FOR_DQ:
        dp_empties = dq_empties
    else:
        if USE_WARP_BARRIER:
            dp_empties = tlx.alloc_warp_barrier(num_barriers=NUM_BUFFERS_TMEM, num_warps=8)
        elif USE_2CTA:
            # 2-CTA: dp_empties needs arrivals from both MMA (Dot 4 mBarrier)
            # and compute (after DSMEM exchange) before Dot 2 can write dp.
            dp_empties = tlx.alloc_barriers(num_barriers=NUM_BUFFERS_TMEM, arrive_count=NUM_CTAS + 1)
        else:
            dp_empties = tlx.alloc_barriers(num_barriers=NUM_BUFFERS_TMEM)

    # 2-CTA barriers for transposed views
    if USE_2CTA:
        k_fulls = tlx.alloc_barriers(num_barriers=NUM_BUFFERS_KV)  # noqa: F841
        v_fulls = tlx.alloc_barriers(num_barriers=NUM_BUFFERS_KV)  # noqa: F841
        kt_fulls = tlx.alloc_barriers(num_barriers=NUM_BUFFERS_KV)  # noqa: F841
        kt_empties = tlx.alloc_barriers(num_barriers=NUM_BUFFERS_KV)  # noqa: F841
        qt_fulls = tlx.alloc_barriers(num_barriers=NUM_BUFFERS_Q)  # noqa: F841
        qt_empties = tlx.alloc_barriers(num_barriers=NUM_BUFFERS_Q)  # noqa: F841
        dot_fulls = tlx.alloc_barriers(num_barriers=NUM_BUFFERS_DO)  # noqa: F841
        dot_empties = tlx.alloc_barriers(num_barriers=NUM_BUFFERS_DO)  # noqa: F841
        ds_peer_fulls = tlx.alloc_barriers(num_barriers=NUM_BUFFERS_DS)  # noqa: F841
        ds_empties = tlx.alloc_barriers(num_barriers=NUM_BUFFERS_DS)  # noqa: F841

    if USE_CLC:
        # Consumers per cluster: default, reduction, load, relay in each CTA + the leader's MMA.
        clc_context = tlx.clc_create_context(num_consumers=4 * NUM_CTAS + 1)
    else:
        clc_context = None

    # =========================================================================
    # Allocate SMEM and TMEM buffers
    # =========================================================================
    # dK/dV epilogue staging shares K/V SMEM (see sdv/sdk_store_buf below).
    k_smem_alias = tlx.storage_alias_spec(storage=tlx.storage_kind.smem)
    v_smem_alias = tlx.storage_alias_spec(storage=tlx.storage_kind.smem)
    k_tiles = tlx.local_alloc((BLOCK_N1, HEAD_DIM), tlx.dtype_of(desc_k), NUM_BUFFERS_KV, reuse=k_smem_alias)
    v_tiles = tlx.local_alloc((BLOCK_N1, HEAD_DIM), tlx.dtype_of(desc_v), NUM_BUFFERS_KV, reuse=v_smem_alias)
    q_tiles = tlx.local_alloc((BLOCK_M1, HEAD_DIM // NUM_CTAS), tlx.dtype_of(desc_q), NUM_BUFFERS_Q)
    do_tiles = tlx.local_alloc((BLOCK_M1, HEAD_DIM // NUM_CTAS), tlx.dtype_of(desc_do), NUM_BUFFERS_DO)

    DS_ROWS: tl.constexpr = BLOCK_N1 * NUM_CTAS
    DS_COLS: tl.constexpr = BLOCK_M1 // NUM_CTAS
    ds_tiles = tlx.local_alloc((DS_ROWS, DS_COLS), tlx.dtype_of(desc_q), NUM_BUFFERS_DS)

    DQ_STORE_M: tl.constexpr = BLOCK_M1 // NUM_CTAS
    DQ_SLICE_N: tl.constexpr = HEAD_DIM // EPILOGUE_SUBTILE
    if USE_2CTA:
        if DQ_BULK_NCOL > 0:
            # Unswizzled chunks ordered [col / 4][row][col % 4]: each one is
            # copied to global memory as a single contiguous range, and a warp's
            # 16-byte stores (one row per lane) land in consecutive bank groups.
            DQ_RING_LAYOUT: tl.constexpr = tlx.swizzled_layout(0, 0, 0, order=[2, 1, 0])
            dq_store_buf = tlx.local_alloc((DQ_BULK_NCOL // 4, BLOCK_M1, 4), tlx.dtype_of(desc_dq), DQ_BULK_STAGES,
                                           layout=DQ_RING_LAYOUT)
        else:
            DQ_STORE_STAGES: tl.constexpr = 1 if EPILOGUE_SUBTILE == 4 else 2
            dq_store_buf = tlx.local_alloc((BLOCK_M1, DQ_SLICE_N), tlx.dtype_of(desc_dq), DQ_STORE_STAGES)
    else:
        DQ_REDUCE_ITERS: tl.constexpr = HEAD_DIM // DQ_REDUCE_NCOL
        dq_store_buf = tlx.local_alloc((BLOCK_M1, DQ_REDUCE_NCOL), tlx.dtype_of(desc_dq), DQ_REDUCE_STAGES)

    # - sdv shares v_tiles' backing (free after dv_fulls; MMA's last
    #   v_tiles read — the dpT dot — precedes dv_fulls).
    # - sdk shares k_tiles' backing (MMA's dq dot still reads k_tiles after
    #   dk_fulls, so the compute task must wait on k_mma_done before writing
    #   sdk).
    sdv_store_buf = tlx.local_alloc((BLOCK_N1, DKV_STORE_NCOL), tlx.dtype_of(desc_dv), NUM_BUFFERS_KV,
                                    reuse=v_smem_alias)
    sdk_store_buf = tlx.local_alloc((BLOCK_N1, DKV_STORE_NCOL), tlx.dtype_of(desc_dk), NUM_BUFFERS_KV,
                                    reuse=k_smem_alias)
    v_smem_alias.set_buffer_overlap(tlx.reuse_group(v_tiles, sdv_store_buf, group_type=tlx.reuse_group_type.shared))
    k_smem_alias.set_buffer_overlap(tlx.reuse_group(k_tiles, sdk_store_buf, group_type=tlx.reuse_group_type.shared))

    sM_tiles = tlx.local_alloc((BLOCK_M1, ), tl.float32, M_STAGE)
    sD_tiles = tlx.local_alloc((BLOCK_M1, ), tl.float32, D_STAGE)

    # S/P/dQ share TMEM via storage alias. S and P fully overlap (shared).
    # In 2-CTA, P and dQ must be distinct (non-overlapping) so that
    # Dot 5 (dQ) doesn't overwrite P before Dot 3 (dV) reads it.
    qk_p_storage_alias = tlx.storage_alias_spec(storage=tlx.storage_kind.tmem)
    qk_tiles = tlx.local_alloc((BLOCK_N1, BLOCK_M1), tl.float32, NUM_BUFFERS_TMEM, tlx.storage_kind.tmem,
                               reuse=qk_p_storage_alias)
    P_NUM_BUFFERS: tl.constexpr = NUM_BUFFERS_TMEM
    P_BUF_IDX: tl.constexpr = 0
    p_tiles = tlx.local_alloc(
        (BLOCK_N1, BLOCK_M1),
        tlx.dtype_of(desc_do),
        P_NUM_BUFFERS,
        tlx.storage_kind.tmem,
        reuse=qk_p_storage_alias,
    )
    # dP, dS (TMEM for dk dot), and dQ share TMEM via storage alias.
    # dP and dS occupy the same offset (sequential lifetime: dpT consumed
    # before dsT written). dQ occupies a distinct offset (it may overlap
    # with dsT in the mma pipeline).
    dp_dq_storage_alias = tlx.storage_alias_spec(storage=tlx.storage_kind.tmem)
    dp_tiles = tlx.local_alloc(
        (BLOCK_N1, BLOCK_M1),
        tl.float32,
        NUM_BUFFERS_TMEM,
        tlx.storage_kind.tmem,
        reuse=dp_dq_storage_alias,
    )
    dsT_tmem_tiles = tlx.local_alloc(
        (BLOCK_N1, BLOCK_M1),
        tlx.dtype_of(desc_q),
        NUM_BUFFERS_DS,
        tlx.storage_kind.tmem,
        reuse=dp_dq_storage_alias,
    )

    dv_tiles = tlx.local_alloc((BLOCK_N1, HEAD_DIM), tl.float32, NUM_BUFFERS_KV, tlx.storage_kind.tmem)
    dk_tiles = tlx.local_alloc((BLOCK_N1, HEAD_DIM), tl.float32, NUM_BUFFERS_KV, tlx.storage_kind.tmem)

    # dQ uses the same storage alias group as dP/dS — all three share
    # the same TMEM slot.
    # Lifecycle within one block: dpT → dsT → dq (sequential, no overlap).
    if REUSE_DP_FOR_DQ:
        DQ_BUF_IDX: tl.constexpr = 0
        dq_tiles = tlx.local_alloc(
            (BLOCK_M1, HEAD_DIM),
            tl.float32,
            NUM_BUFFERS_TMEM,
            tlx.storage_kind.tmem,
            reuse=dp_dq_storage_alias,
        )
        dp_dq_storage_alias.set_buffer_overlap(
            tlx.reuse_group(
                dp_tiles,
                dsT_tmem_tiles,
                dq_tiles,
                group_type=tlx.reuse_group_type.shared,
            ))
    else:
        if USE_2CTA:
            # 2-CTA: place P and dQ explicitly via set_buffer_overlap.
            # SWAP: P at column 0, dQ at column 64 (was the reverse). dQ's real
            # TwoCTA_RHS footprint is 128x64 (64 i32 cols); storage-alias
            # lowering runs after layout propagation, so it knows this and can
            # place dQ at a non-zero column offset.
            DQ_BUF_IDX: tl.constexpr = 0
            dq_tiles = tlx.local_alloc(
                (BLOCK_M1 // NUM_CTAS, HEAD_DIM),
                tl.float32,
                NUM_BUFFERS_TMEM,
                tlx.storage_kind.tmem,
                reuse=qk_p_storage_alias,
            )
            dq_phys = tlx.local_alloc(
                (BLOCK_M1, HEAD_DIM // NUM_CTAS),
                tl.float32,
                NUM_BUFFERS_TMEM,
                tlx.storage_kind.tmem,
                reuse=qk_p_storage_alias,
            )
            # qk shares the whole region; within it, P and dQ occupy distinct
            # 64-col halves (P first -> col 0, dQ next -> col 64). dq_tiles and
            # dq_phys are two views of the same dQ storage (shared subgroup).
            qk_p_storage_alias.set_buffer_overlap(
                tlx.reuse_group(
                    qk_tiles,
                    tlx.reuse_group(
                        p_tiles,
                        tlx.reuse_group(
                            dq_tiles,
                            dq_phys,
                            group_type=tlx.reuse_group_type.shared,
                        ),
                        group_type=tlx.reuse_group_type.distinct,
                    ),
                    group_type=tlx.reuse_group_type.shared,
                ))
        else:
            # 1-CTA with bm1=64: separate dQ TMEM
            DQ_BUF_IDX: tl.constexpr = 0
            dq_tiles = tlx.local_alloc(
                (BLOCK_M1, HEAD_DIM),
                tl.float32,
                NUM_BUFFERS_TMEM,
                tlx.storage_kind.tmem,
            )

    qk_scale = sm_scale * 1.44269504  # 1/log(2)

    # 2-CTA setup
    if USE_2CTA:
        cluster_cta_rank = tlx.cluster_cta_rank()
        is_leader = cluster_cta_rank == 0
        # Kt tiles: B operand for dQ = dS @ K, shape [BLOCK_N1*2, HEAD_DIM//2] per CTA.
        kt_tiles = tlx.local_alloc((BLOCK_N1 * NUM_CTAS, HEAD_DIM // NUM_CTAS), tlx.dtype_of(desc_k),
                                   NUM_BUFFERS_KV)  # noqa: F841
        # Qt tiles: [BLOCK_M1//2, HEAD_DIM] — for dots 1,2 (transposed B, split along M)
        qt_tiles = tlx.local_alloc((BLOCK_M1 // NUM_CTAS, HEAD_DIM), tlx.dtype_of(desc_q), NUM_BUFFERS_Q)  # noqa: F841
        # dOt tiles: [BLOCK_M1//2, HEAD_DIM] — for dots 1,2
        dot_tiles = tlx.local_alloc((BLOCK_M1 // NUM_CTAS, HEAD_DIM), tlx.dtype_of(desc_do),
                                    NUM_BUFFERS_DO)  # noqa: F841
        # DSMEM exchange staging buffer
        ds_xchg_tiles = tlx.local_alloc((BLOCK_N1, BLOCK_M1 // NUM_CTAS), tlx.dtype_of(desc_q),
                                        NUM_BUFFERS_DS)  # noqa: F841
        # dp_tiles and dsT_tmem_tiles share the same TMEM
        # (sequential lifetime). Both use dp_dq_storage_alias.
        dp_dq_storage_alias.set_buffer_overlap(
            tlx.reuse_group(
                dp_tiles,
                dsT_tmem_tiles,
                group_type=tlx.reuse_group_type.shared,
            ))
    else:
        cluster_cta_rank = 0
        is_leader = True  # noqa: F841

    with tlx.async_tasks(exclusive=True, less_reg_mma=True, no_ws_header_tid_reuse=True):
        # compute
        with tlx.async_task("default"):
            blk_idx = 0
            tile_count = 0
            tile_n, tile_h, tile_b = tl.program_id(0), tl.program_id(1), tl.program_id(2)
            clc_phase_producer = 1
            clc_phase_consumer = 0
            step_m = BLOCK_M1
            do_out_dtype = tlx.dtype_of(desc_do)
            q_out_dtype = tlx.dtype_of(desc_q)
            while tile_n != -1:
                if USE_CLC:
                    tlx.clc_producer(clc_context, clc_phase_producer, multi_ctas=USE_2CTA)
                    clc_phase_producer ^= 1
                start_n, head, batch, off_chz, start_m, num_steps = _bwd_tile_coords(
                    tile_n, tile_h, tile_b, H, N_CTX, cluster_cta_rank, BLOCK_M1, BLOCK_N1, NUM_CTAS, STAGE)
                start_block_n = start_n * BLOCK_N1
                curr_m = start_m
                if USE_2CTA and STAGE == 3:
                    # 2-CTA causal: single loop with mask applied every iteration.
                    # Both CTAs have the same num_steps (from base_start_n).
                    curr_m, blk_idx = _bwd_compute_inner_loop(
                        start_n,
                        qk_fulls,
                        qk_tiles,
                        qk_empties,
                        p_tiles,
                        p_fulls,
                        dp_empties,
                        dp_fulls,
                        dp_tiles,
                        ds_tiles,
                        ds_fulls,
                        dsT_tmem_tiles,
                        dsT_tmem_fulls,
                        sM_tiles,
                        sD_tiles,
                        m_fulls,
                        m_empties,
                        d_fulls,
                        d_empties,
                        curr_m,
                        blk_idx,
                        step_m,
                        do_out_dtype,
                        q_out_dtype,
                        N_CTX,
                        qk_scale,
                        NUM_BUFFERS_TMEM,
                        NUM_BUFFERS_DS,
                        BLOCK_M1,
                        BLOCK_N1,
                        NUM_COMPUTE_SLICES,
                        STAGE=1,
                        REUSE_DP_FOR_DQ=REUSE_DP_FOR_DQ,
                        M_STAGE=M_STAGE,
                        D_STAGE=D_STAGE,
                        USE_2CTA=USE_2CTA,
                        NUM_CTAS=NUM_CTAS,
                        dsT_xchg_tiles=None,
                        ds_xchg_tiles=ds_xchg_tiles if USE_2CTA else None,
                        ds_peer_fulls=ds_peer_fulls if USE_2CTA else None,
                        ds_empties=ds_empties if USE_2CTA else None,
                        dsT_fulls=None,
                        cluster_cta_rank=cluster_cta_rank,
                        P_BUF_OFFSET=P_BUF_IDX,
                        num_steps_override=num_steps,
                        qk_loaded=qk_loaded,
                    )
                else:
                    if STAGE & 1:
                        curr_m, blk_idx = _bwd_compute_inner_loop(
                            start_n,
                            qk_fulls,
                            qk_tiles,
                            qk_empties,
                            p_tiles,
                            p_fulls,
                            dp_empties,
                            dp_fulls,
                            dp_tiles,
                            ds_tiles,
                            ds_fulls,
                            dsT_tmem_tiles,
                            dsT_tmem_fulls,
                            sM_tiles,
                            sD_tiles,
                            m_fulls,
                            m_empties,
                            d_fulls,
                            d_empties,
                            curr_m,
                            blk_idx,
                            step_m,
                            do_out_dtype,
                            q_out_dtype,
                            N_CTX,
                            qk_scale,
                            NUM_BUFFERS_TMEM,
                            NUM_BUFFERS_DS,
                            BLOCK_M1,
                            BLOCK_N1,
                            NUM_COMPUTE_SLICES,
                            STAGE=4 - STAGE,
                            REUSE_DP_FOR_DQ=REUSE_DP_FOR_DQ,
                            M_STAGE=M_STAGE,
                            D_STAGE=D_STAGE,
                            USE_2CTA=USE_2CTA,
                            NUM_CTAS=NUM_CTAS,
                            dsT_xchg_tiles=None,
                            ds_xchg_tiles=ds_xchg_tiles if USE_2CTA else None,
                            ds_peer_fulls=ds_peer_fulls if USE_2CTA else None,
                            ds_empties=ds_empties if USE_2CTA else None,
                            dsT_fulls=None,
                            cluster_cta_rank=cluster_cta_rank,
                            P_BUF_OFFSET=P_BUF_IDX,
                            qk_loaded=qk_loaded,
                        )
                    if STAGE & 2:
                        curr_m, blk_idx = _bwd_compute_inner_loop(
                            start_n,
                            qk_fulls,
                            qk_tiles,
                            qk_empties,
                            p_tiles,
                            p_fulls,
                            dp_empties,
                            dp_fulls,
                            dp_tiles,
                            ds_tiles,
                            ds_fulls,
                            dsT_tmem_tiles,
                            dsT_tmem_fulls,
                            sM_tiles,
                            sD_tiles,
                            m_fulls,
                            m_empties,
                            d_fulls,
                            d_empties,
                            curr_m,
                            blk_idx,
                            step_m,
                            do_out_dtype,
                            q_out_dtype,
                            N_CTX,
                            qk_scale,
                            NUM_BUFFERS_TMEM,
                            NUM_BUFFERS_DS,
                            BLOCK_M1,
                            BLOCK_N1,
                            NUM_COMPUTE_SLICES,
                            STAGE=2,
                            REUSE_DP_FOR_DQ=REUSE_DP_FOR_DQ,
                            M_STAGE=M_STAGE,
                            D_STAGE=D_STAGE,
                            USE_2CTA=USE_2CTA,
                            NUM_CTAS=NUM_CTAS,
                            dsT_xchg_tiles=None,
                            ds_xchg_tiles=ds_xchg_tiles if USE_2CTA else None,
                            ds_peer_fulls=ds_peer_fulls if USE_2CTA else None,
                            ds_empties=ds_empties if USE_2CTA else None,
                            dsT_fulls=None,
                            cluster_cta_rank=cluster_cta_rank,
                            P_BUF_OFFSET=P_BUF_IDX,
                            qk_loaded=qk_loaded,
                        )

                kv_buf_id, kv_phase = get_bufidx_phase(tile_count, NUM_BUFFERS_KV)

                tlx.barrier_wait(dv_fulls[kv_buf_id], kv_phase)
                DKV_STORE_ITERS: tl.constexpr = HEAD_DIM // DKV_STORE_NCOL
                for slice_id in tl.static_range(DKV_STORE_ITERS):
                    dv_slice = tlx.local_slice(
                        dv_tiles[kv_buf_id],
                        [0, slice_id * DKV_STORE_NCOL],
                        [BLOCK_N1, DKV_STORE_NCOL],
                    )
                    dv = tlx.local_load(dv_slice)
                    tlx.async_descriptor_store_wait(0, read_only=True)
                    tlx.local_store(sdv_store_buf[kv_buf_id], dv.to(tlx.dtype_of(desc_dv)))
                    tlx.fence("async_shared")
                    tlx.async_descriptor_store(
                        desc_dv,
                        sdv_store_buf[kv_buf_id],
                        [batch, head, start_block_n, slice_id * DKV_STORE_NCOL],
                    )
                if USE_2CTA:
                    # The dV accumulator has been consumed; no SMEM is published.
                    tlx.barrier_arrive(dv_empties[kv_buf_id], 1, remote_cta_rank=0)
                else:
                    tlx.barrier_arrive(dv_empties[kv_buf_id])
                tlx.barrier_wait(dk_fulls[kv_buf_id], kv_phase)
                # Wait for MMA's dq dot (last k_tiles read) before writing
                # sdk_store_buf which aliases k_tiles.
                tlx.barrier_wait(k_mma_done[kv_buf_id], kv_phase)
                for slice_id in tl.static_range(DKV_STORE_ITERS):
                    dk_slice = tlx.local_slice(
                        dk_tiles[kv_buf_id],
                        [0, slice_id * DKV_STORE_NCOL],
                        [BLOCK_N1, DKV_STORE_NCOL],
                    )
                    dk = tlx.local_load(dk_slice)
                    dk *= sm_scale
                    tlx.async_descriptor_store_wait(0, read_only=True)
                    tlx.local_store(sdk_store_buf[kv_buf_id], dk.to(tlx.dtype_of(desc_dk)))
                    tlx.fence("async_shared")
                    tlx.async_descriptor_store(
                        desc_dk,
                        sdk_store_buf[kv_buf_id],
                        [batch, head, start_block_n, slice_id * DKV_STORE_NCOL],
                    )
                tlx.async_descriptor_store_wait(0, read_only=True)
                # All staging stores done + MMA done reading k_tiles →
                # safe for load task to refill both k_tiles and v_tiles.
                #
                # 2-CTA: dk_empties funnels to the leader (remote arrive) — the
                # leader-issued cta_group::2 K/V TMAs write both CTAs' halves, so a
                # local-only arrive wouldn't gate the peer. k_empties is released by
                # the MMA (see _bwd_mma_dots_2cta), plus the CLC arrive below for
                # these staging stores into the sdk/sdv aliases.
                if USE_2CTA:
                    # The dK accumulator and staging aliases are ready for reuse.
                    tlx.barrier_arrive(dk_empties[kv_buf_id], 1, remote_cta_rank=0)
                else:
                    tlx.barrier_arrive(k_empties[kv_buf_id])
                    tlx.barrier_arrive(dk_empties[kv_buf_id])
                if USE_CLC:
                    # The staging stores into the sdk/sdv aliases of k_tiles/v_tiles
                    # have drained; together with the MMA's commit this frees K/V.
                    tlx.barrier_arrive(k_empties[kv_buf_id])
                tile_count += 1
                tile_n, tile_h, tile_b, clc_phase_consumer = _bwd_next_tile(clc_context, clc_phase_consumer, USE_CLC,
                                                                            NUM_CTAS)

        # reduction
        with tlx.async_task(num_warps=4, registers=96):
            blk_idx = 0
            tile_n, tile_h, tile_b = tl.program_id(0), tl.program_id(1), tl.program_id(2)
            clc_phase_consumer = 0
            step_m = BLOCK_M1
            while tile_n != -1:
                start_n, head, batch, off_chz, start_m, num_steps = _bwd_tile_coords(
                    tile_n, tile_h, tile_b, H, N_CTX, cluster_cta_rank, BLOCK_M1, BLOCK_N1, NUM_CTAS, STAGE)
                curr_m = start_m
                for _ in range(num_steps):
                    tmem_buf_id, tmem_phase = get_bufidx_phase(blk_idx, NUM_BUFFERS_TMEM)

                    # wait for dq = tl.dot(tl.trans(dsT), k)
                    tlx.barrier_wait(dq_fulls[tmem_buf_id], tmem_phase)
                    if USE_2CTA:
                        dq_m_offset = cluster_cta_rank * DQ_STORE_M
                        packed_row_base = 2 * (curr_m + dq_m_offset)
                        DQ_PACK_ITERS: tl.constexpr = (HEAD_DIM // NUM_CTAS) // DQ_SLICE_N
                        dq_full = tlx.local_load(dq_phys[tmem_buf_id + DQ_BUF_IDX])
                        if USE_WARP_BARRIER:
                            tlx.barrier_arrive(dq_empties[tmem_buf_id])
                        else:
                            # The dQ TMEM value has been consumed and can be reused.
                            tlx.barrier_arrive(
                                dq_empties[tmem_buf_id],
                                1,
                                remote_cta_rank=0,
                            )
                        dq_full = dq_full * sm_scale
                        if DQ_BULK_NCOL > 0:
                            # This CTA's dQ for the m-block is a contiguous
                            # [BLOCK_M1, HEAD_DIM // 2] region of dq_accum, stored
                            # as column chunks (see _attn_bwd_dq_postprocess). Each
                            # chunk is one contiguous bulk reduce, so L2 requests
                            # stay full-line however narrow the chunk.
                            DQ_BULK_ITERS: tl.constexpr = (HEAD_DIM // NUM_CTAS) // DQ_BULK_NCOL
                            DQ_CHUNK_ELEMS: tl.constexpr = BLOCK_M1 * DQ_BULK_NCOL
                            tl.static_assert(DQ_BULK_ITERS % DQ_BULK_STAGES == 0)
                            dq_region = dq_accum_ptr + (off_chz + curr_m + dq_m_offset) * HEAD_DIM
                            dq_chunks = _split_n_2D(dq_full, DQ_BULK_ITERS)
                            for chunk_id in tl.static_range(DQ_BULK_ITERS):
                                dq_smem = dq_store_buf[chunk_id % DQ_BULK_STAGES]
                                tlx.async_descriptor_store_wait(DQ_BULK_STAGES - 1, read_only=True)
                                dq_chunk = dq_chunks[chunk_id].to(tlx.dtype_of(desc_dq))
                                dq_chunk = dq_chunk.reshape([BLOCK_M1, DQ_BULK_NCOL // 4, 4]).permute(1, 0, 2)
                                tlx.local_store(dq_smem, dq_chunk)
                                tlx.fence("async_shared")
                                tlx.async_store(dq_region + chunk_id * DQ_CHUNK_ELEMS, dq_smem, DQ_CHUNK_ELEMS * 4,
                                                store_reduce="add")
                        else:
                            dq_slices = _split_n_2D(dq_full, DQ_PACK_ITERS)
                            for slice_id in tl.static_range(DQ_PACK_ITERS):
                                dq_smem = dq_store_buf[slice_id % DQ_STORE_STAGES]
                                # Only the staging buffer's SMEM reads must finish before reuse.
                                tlx.async_descriptor_store_wait(DQ_STORE_STAGES - 1, read_only=True)
                                tlx.local_store(dq_smem, dq_slices[slice_id].to(tlx.dtype_of(desc_dq)))
                                tlx.fence("async_shared")
                                tlx.async_descriptor_store(
                                    desc_dq,
                                    dq_smem,
                                    [
                                        batch,
                                        head,
                                        packed_row_base,
                                        slice_id * DQ_SLICE_N,
                                    ],
                                    store_reduce="add",
                                )
                    else:
                        HALF_HD: tl.constexpr = HEAD_DIM // 2
                        SLICES_PER_HALF: tl.constexpr = HALF_HD // DQ_REDUCE_NCOL
                        for slice_id in tl.static_range(DQ_REDUCE_ITERS):
                            dq_smem_idx = slice_id % DQ_REDUCE_STAGES
                            dq_slice = tlx.local_slice(
                                dq_tiles[tmem_buf_id],
                                [0, slice_id * DQ_REDUCE_NCOL],
                                [BLOCK_M1, DQ_REDUCE_NCOL],
                            )
                            dq = tlx.local_load(dq_slice)
                            dq = dq * sm_scale
                            tlx.async_descriptor_store_wait(DQ_REDUCE_STAGES - 1, read_only=True)
                            tlx.local_store(
                                dq_store_buf[dq_smem_idx],
                                dq.to(tlx.dtype_of(desc_dq)),
                            )
                            tlx.fence("async_shared")
                            packed_half = slice_id // SLICES_PER_HALF
                            packed_col = (slice_id % SLICES_PER_HALF) * DQ_REDUCE_NCOL
                            tlx.async_descriptor_store(
                                desc_dq,
                                dq_store_buf[dq_smem_idx],
                                [
                                    batch,
                                    head,
                                    2 * curr_m + BLOCK_M1 * packed_half,
                                    packed_col,
                                ],
                                store_reduce="add",
                            )
                        tlx.barrier_arrive(dq_empties[tmem_buf_id])

                    # Increment pointers.
                    curr_m += step_m
                    blk_idx += 1
                tile_n, tile_h, tile_b, clc_phase_consumer = _bwd_next_tile(clc_context, clc_phase_consumer, USE_CLC,
                                                                            NUM_CTAS)

            # Wait for the final tile's dQ reduces to finish reading SMEM
            tlx.async_descriptor_store_wait(0, read_only=True)

        # mma
        with tlx.async_task(num_warps=1, registers=96):
            blk_idx = 0
            if is_leader:
                tile_count = 0
                tile_n, tile_h, tile_b = tl.program_id(0), tl.program_id(1), tl.program_id(2)
                clc_phase_consumer = 0
                while tile_n != -1:
                    start_n, head, batch, off_chz, start_m, num_steps = _bwd_tile_coords(
                        tile_n, tile_h, tile_b, H, N_CTX, cluster_cta_rank, BLOCK_M1, BLOCK_N1, NUM_CTAS, STAGE)
                    kv_buf_id, kv_phase = get_bufidx_phase(tile_count, NUM_BUFFERS_KV)
                    if USE_2CTA:
                        blk_idx = _bwd_mma_dots_2cta(
                            blk_idx=blk_idx,
                            num_steps=num_steps,
                            kv_buf_id=kv_buf_id,
                            kv_phase=kv_phase,
                            k_tiles=k_tiles,
                            v_tiles=v_tiles,
                            q_tiles=q_tiles,
                            do_tiles=do_tiles,
                            qk_tiles=qk_tiles,
                            qk_fulls=qk_fulls,
                            qk_empties=qk_empties,
                            p_tiles=p_tiles,
                            p_fulls=p_fulls,
                            dp_tiles=dp_tiles,
                            dp_fulls=dp_fulls,
                            dp_empties=dp_empties,
                            dv_tiles=dv_tiles,
                            dv_fulls=dv_fulls,
                            dv_empties=dv_empties,
                            dk_tiles=dk_tiles,
                            dk_fulls=dk_fulls,
                            dk_empties=dk_empties,
                            dq_tiles=dq_tiles,
                            dq_fulls=dq_fulls,
                            dq_empties=dq_empties,
                            ds_tiles=ds_tiles,
                            ds_fulls=ds_fulls,
                            dsT_tmem_tiles=dsT_tmem_tiles,
                            dsT_tmem_fulls=dsT_tmem_fulls,
                            do_fulls=do_fulls,
                            do_empties=do_empties,
                            q_fulls=q_fulls,
                            q_empties=q_empties,
                            k_mma_done=k_mma_done,
                            k_empties=k_empties,
                            NUM_BUFFERS_Q=NUM_BUFFERS_Q,
                            NUM_BUFFERS_DO=NUM_BUFFERS_DO,
                            NUM_BUFFERS_TMEM=NUM_BUFFERS_TMEM,
                            NUM_BUFFERS_DS=NUM_BUFFERS_DS,
                            BLOCK_N1=BLOCK_N1,
                            qt_tiles=qt_tiles,
                            dot_tiles=dot_tiles,
                            kt_tiles=kt_tiles,
                            qt_fulls=qt_fulls,
                            qt_empties=qt_empties,
                            dot_fulls=dot_fulls,
                            dot_empties=dot_empties,
                            kt_fulls=kt_fulls,
                            kt_empties=kt_empties,
                            k_fulls=k_fulls,
                            v_fulls=v_fulls,
                            ds_empties=ds_empties,
                            DQ_BUF_OFFSET=DQ_BUF_IDX,
                            P_BUF_OFFSET=P_BUF_IDX,
                            PERSISTENT=USE_CLC,
                            qk_loaded=qk_loaded,
                        )
                    else:
                        blk_idx = _bwd_mma_dots_1cta(
                            blk_idx=blk_idx,
                            num_steps=num_steps,
                            kv_buf_id=kv_buf_id,
                            kv_phase=kv_phase,
                            k_tiles=k_tiles,
                            v_tiles=v_tiles,
                            q_tiles=q_tiles,
                            do_tiles=do_tiles,
                            qk_tiles=qk_tiles,
                            qk_fulls=qk_fulls,
                            qk_empties=qk_empties,
                            p_tiles=p_tiles,
                            p_fulls=p_fulls,
                            dp_tiles=dp_tiles,
                            dp_fulls=dp_fulls,
                            dp_empties=dp_empties,
                            dv_tiles=dv_tiles,
                            dv_fulls=dv_fulls,
                            dv_empties=dv_empties,
                            dk_tiles=dk_tiles,
                            dk_fulls=dk_fulls,
                            dk_empties=dk_empties,
                            dq_tiles=dq_tiles,
                            dq_fulls=dq_fulls,
                            dq_empties=dq_empties,
                            ds_tiles=ds_tiles,
                            ds_fulls=ds_fulls,
                            dsT_tmem_tiles=dsT_tmem_tiles,
                            dsT_tmem_fulls=dsT_tmem_fulls,
                            do_fulls=do_fulls,
                            do_empties=do_empties,
                            q_fulls=q_fulls,
                            q_empties=q_empties,
                            k_mma_done=k_mma_done,
                            NUM_BUFFERS_Q=NUM_BUFFERS_Q,
                            NUM_BUFFERS_DO=NUM_BUFFERS_DO,
                            NUM_BUFFERS_TMEM=NUM_BUFFERS_TMEM,
                            NUM_BUFFERS_DS=NUM_BUFFERS_DS,
                            BLOCK_M1=BLOCK_M1,
                            BLOCK_N1=BLOCK_N1,
                        )
                    tile_count += 1
                    tile_n, tile_h, tile_b, clc_phase_consumer = _bwd_next_tile(clc_context, clc_phase_consumer,
                                                                                USE_CLC, NUM_CTAS)

        # load
        with tlx.async_task(num_warps=1, registers=96):
            blk_idx = 0
            tile_count = 0
            tile_n, tile_h, tile_b = tl.program_id(0), tl.program_id(1), tl.program_id(2)
            clc_phase_consumer = 0
            while tile_n != -1:
                start_n, head, batch, off_chz, start_m, num_steps = _bwd_tile_coords(
                    tile_n, tile_h, tile_b, H, N_CTX, cluster_cta_rank, BLOCK_M1, BLOCK_N1, NUM_CTAS, STAGE)
                if USE_2CTA:
                    blk_idx = _bwd_load_2cta(
                        blk_idx=blk_idx,
                        off_chz=off_chz,
                        batch=batch,
                        head=head,
                        start_m=start_m,
                        start_n=start_n,
                        num_steps=num_steps,
                        tile_count=tile_count,
                        desc_k=desc_k,
                        desc_v=desc_v,
                        desc_q=desc_q,
                        desc_do=desc_do,
                        desc_m=desc_m,
                        desc_delta=desc_delta,
                        M_ptr=M_ptr,
                        delta_ptr=delta_ptr,
                        k_tiles=k_tiles,
                        v_tiles=v_tiles,
                        q_tiles=q_tiles,
                        do_tiles=do_tiles,
                        sM_tiles=sM_tiles,
                        sD_tiles=sD_tiles,
                        k_empties=k_empties,
                        q_fulls=q_fulls,
                        q_empties=q_empties,
                        do_fulls=do_fulls,
                        do_empties=do_empties,
                        m_fulls=m_fulls,
                        m_empties=m_empties,
                        d_fulls=d_fulls,
                        d_empties=d_empties,
                        K_BYTES_PER_ELEM=K_BYTES_PER_ELEM,
                        V_BYTES_PER_ELEM=V_BYTES_PER_ELEM,
                        Q_BYTES_PER_ELEM=Q_BYTES_PER_ELEM,
                        DO_BYTES_PER_ELEM=DO_BYTES_PER_ELEM,
                        BLOCK_M1=BLOCK_M1,
                        BLOCK_N1=BLOCK_N1,
                        NUM_BUFFERS_KV=NUM_BUFFERS_KV,
                        NUM_BUFFERS_Q=NUM_BUFFERS_Q,
                        NUM_BUFFERS_DO=NUM_BUFFERS_DO,
                        M_STAGE=M_STAGE,
                        D_STAGE=D_STAGE,
                        HEAD_DIM=HEAD_DIM,
                        STAGE=STAGE,
                        NUM_CTAS=NUM_CTAS,
                        cluster_cta_rank=cluster_cta_rank,
                        is_leader=is_leader,
                        k_fulls=k_fulls,
                        v_fulls=v_fulls,
                        desc_kt=desc_kt,
                        desc_qt=desc_qt,
                        desc_dot=desc_dot,
                        kt_tiles=kt_tiles,
                        kt_fulls=kt_fulls,
                        kt_empties=kt_empties,
                        qt_tiles=qt_tiles,
                        qt_fulls=qt_fulls,
                        qt_empties=qt_empties,
                        dot_tiles=dot_tiles,
                        dot_fulls=dot_fulls,
                        dot_empties=dot_empties,
                    )
                else:
                    blk_idx = _bwd_load_1cta(
                        blk_idx=blk_idx,
                        off_chz=off_chz,
                        batch=batch,
                        head=head,
                        start_m=start_m,
                        start_n=start_n,
                        num_steps=num_steps,
                        tile_count=tile_count,
                        desc_k=desc_k,
                        desc_v=desc_v,
                        desc_q=desc_q,
                        desc_do=desc_do,
                        desc_m=desc_m,
                        desc_delta=desc_delta,
                        M_ptr=M_ptr,
                        delta_ptr=delta_ptr,
                        k_tiles=k_tiles,
                        v_tiles=v_tiles,
                        q_tiles=q_tiles,
                        do_tiles=do_tiles,
                        sM_tiles=sM_tiles,
                        sD_tiles=sD_tiles,
                        k_empties=k_empties,
                        q_fulls=q_fulls,
                        q_empties=q_empties,
                        do_fulls=do_fulls,
                        do_empties=do_empties,
                        m_fulls=m_fulls,
                        m_empties=m_empties,
                        d_fulls=d_fulls,
                        d_empties=d_empties,
                        K_BYTES_PER_ELEM=K_BYTES_PER_ELEM,
                        V_BYTES_PER_ELEM=V_BYTES_PER_ELEM,
                        Q_BYTES_PER_ELEM=Q_BYTES_PER_ELEM,
                        DO_BYTES_PER_ELEM=DO_BYTES_PER_ELEM,
                        BLOCK_M1=BLOCK_M1,
                        BLOCK_N1=BLOCK_N1,
                        NUM_BUFFERS_KV=NUM_BUFFERS_KV,
                        NUM_BUFFERS_Q=NUM_BUFFERS_Q,
                        NUM_BUFFERS_DO=NUM_BUFFERS_DO,
                        M_STAGE=M_STAGE,
                        D_STAGE=D_STAGE,
                        HEAD_DIM=HEAD_DIM,
                        STAGE=STAGE,
                        NUM_CTAS=NUM_CTAS,
                        cluster_cta_rank=cluster_cta_rank,
                        is_leader=is_leader,
                    )
                tile_count += 1
                tile_n, tile_h, tile_b, clc_phase_consumer = _bwd_next_tile(clc_context, clc_phase_consumer, USE_CLC,
                                                                            NUM_CTAS)

        # relay — waits for peer's DSMEM to arrive, then signals ds_fulls
        # so the MMA task can read the combined ds_tiles.
        if USE_2CTA:
            with tlx.async_task(num_warps=1, registers=48):
                relay_idx = 0
                tile_n, tile_h, tile_b = tl.program_id(0), tl.program_id(1), tl.program_id(2)
                clc_phase_consumer = 0
                while tile_n != -1:
                    start_n, head, batch, off_chz, start_m, num_steps = _bwd_tile_coords(
                        tile_n, tile_h, tile_b, H, N_CTX, cluster_cta_rank, BLOCK_M1, BLOCK_N1, NUM_CTAS, STAGE)
                    for _ in range(num_steps):
                        ds_buf_id_relay, ds_phase_relay = get_bufidx_phase(relay_idx, NUM_BUFFERS_DS)
                        tlx.barrier_wait(ds_peer_fulls[ds_buf_id_relay], ds_phase_relay)
                        tlx.fence("async_shared")
                        tlx.barrier_arrive(ds_fulls[ds_buf_id_relay], 1, remote_cta_rank=0)
                        relay_idx += 1
                    tile_n, tile_h, tile_b, clc_phase_consumer = _bwd_next_tile(clc_context, clc_phase_consumer,
                                                                                USE_CLC, NUM_CTAS)

        # TODO: empty task to absorb warps — needs num_warps bump in configs
        # EMPTY_WARPS: tl.constexpr = 1 if USE_2CTA else 2
        # with tlx.async_task(num_warps=EMPTY_WARPS, registers=24):
        #     pass


@triton.jit
def _attn_bwd_dkdv_hd256_kernel(desc_k, desc_v, desc_qt, desc_dot, desc_q, desc_do, desc_dk, desc_dv,  #
                                M_ptr, delta_ptr, sm_scale, H, N_CTX, VALID_N_CTX: tl.constexpr,  #
                                HEAD_DIM: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                                CAUSAL: tl.constexpr, HAS_TAIL: tl.constexpr):
    # dK and dV at HEAD_DIM=256 need 2 * 256 TMEM columns per 128 accumulator rows, so a cluster owns
    # BLOCK_N key rows, BLOCK_N // 2 per CTA. A collective MMA with 64 rows per CTA spreads each
    # accumulator over all 128 lanes with half the columns: dK + dV + S^T + dP^T = 128 + 128 + 64 + 64.
    NUM_CTAS: tl.constexpr = 2
    BLOCK_N_CTA: tl.constexpr = BLOCK_N // NUM_CTAS
    BLOCK_M_CTA: tl.constexpr = BLOCK_M // NUM_CTAS
    HEAD_DIM_CTA: tl.constexpr = HEAD_DIM // NUM_CTAS
    VALUE_DIM: tl.constexpr = desc_v.block_shape[-1]
    VALUE_DIM_CTA: tl.constexpr = VALUE_DIM // NUM_CTAS
    tl.static_assert(BLOCK_N_CTA == 64)
    cta_rank = tlx.cluster_cta_rank()
    is_leader = cta_rank == 0
    head = tl.program_id(1)
    batch = tl.program_id(2)
    off_hz = (batch * H + head).to(tl.int64)
    start_n = (tl.program_id(0) // NUM_CTAS) * BLOCK_N
    n_cta = start_n + cta_rank * BLOCK_N_CTA
    lo = start_n if CAUSAL else 0
    num_steps = (N_CTX - lo) // BLOCK_M
    dtype: tl.constexpr = tlx.dtype_of(desc_q)
    BYTES: tl.constexpr = tlx.size_of(dtype)

    # S^T = K Q^T and dP^T = V dO^T split Q by rows; dV = P^T dO and dK = dS^T Q split them by columns.
    k_smem = tlx.local_alloc((BLOCK_N_CTA, HEAD_DIM), dtype, 1)
    v_smem = tlx.local_alloc((BLOCK_N_CTA, VALUE_DIM), dtype, 1)
    qt_smem = tlx.local_alloc((BLOCK_M_CTA, HEAD_DIM), dtype, 1)
    dot_smem = tlx.local_alloc((BLOCK_M_CTA, VALUE_DIM), dtype, 1)
    q_smem = tlx.local_alloc((BLOCK_M, HEAD_DIM_CTA), dtype, 1)
    do_smem = tlx.local_alloc((BLOCK_M, VALUE_DIM_CTA), dtype, 1)
    m_smem = tlx.local_alloc((BLOCK_M, ), tl.float32, 1)
    d_smem = tlx.local_alloc((BLOCK_M, ), tl.float32, 1)

    sT_tmem = tlx.local_alloc((BLOCK_N_CTA, BLOCK_M), tl.float32, 1, tlx.storage_kind.tmem)
    dpT_tmem = tlx.local_alloc((BLOCK_N_CTA, BLOCK_M), tl.float32, 1, tlx.storage_kind.tmem)
    dv_tmem = tlx.local_alloc((BLOCK_N_CTA, VALUE_DIM), tl.float32, 1, tlx.storage_kind.tmem)
    dk_tmem = tlx.local_alloc((BLOCK_N_CTA, HEAD_DIM), tl.float32, 1, tlx.storage_kind.tmem)
    # P^T and dS^T feed dV and dK from the remaining TMEM columns; SMEM is full with the operand tiles.
    pT_tmem = tlx.local_alloc((BLOCK_N_CTA, BLOCK_M), dtype, 1, tlx.storage_kind.tmem)
    dsT_tmem = tlx.local_alloc((BLOCK_N_CTA, BLOCK_M), dtype, 1, tlx.storage_kind.tmem)

    kv_fulls = tlx.alloc_barriers(num_barriers=2)
    qt_fulls = tlx.alloc_barriers(num_barriers=1)
    qt_empties = tlx.alloc_barriers(num_barriers=1)
    dot_fulls = tlx.alloc_barriers(num_barriers=1)
    dot_empties = tlx.alloc_barriers(num_barriers=1)
    q_fulls = tlx.alloc_barriers(num_barriers=1)
    q_empties = tlx.alloc_barriers(num_barriers=1)
    do_fulls = tlx.alloc_barriers(num_barriers=1)
    do_empties = tlx.alloc_barriers(num_barriers=1)
    m_fulls = tlx.alloc_barriers(num_barriers=1)
    m_empties = tlx.alloc_barriers(num_barriers=1)
    d_fulls = tlx.alloc_barriers(num_barriers=1)
    d_empties = tlx.alloc_barriers(num_barriers=1)
    s_fulls = tlx.alloc_barriers(num_barriers=1)
    dp_fulls = tlx.alloc_barriers(num_barriers=1)
    p_fulls = tlx.alloc_barriers(num_barriers=1, arrive_count=NUM_CTAS)
    p_empties = tlx.alloc_barriers(num_barriers=1)
    ds_fulls = tlx.alloc_barriers(num_barriers=1, arrive_count=NUM_CTAS)
    ds_empties = tlx.alloc_barriers(num_barriers=1)
    acc_fulls = tlx.alloc_barriers(num_barriers=1)
    tlx.fence_mbarrier_init_cluster()

    with tlx.async_tasks():
        # compute
        with tlx.async_task("default"):
            qk_scale = sm_scale * 1.44269504
            offs_n = n_cta + tl.arange(0, BLOCK_N_CTA)
            for j in range(num_steps):
                phase = j & 1
                curr_m = lo + j * BLOCK_M
                tlx.barrier_wait(s_fulls[0], phase)
                sT = tlx.local_load(sT_tmem[0])
                tlx.barrier_wait(m_fulls[0], phase)
                m = tlx.local_load(m_smem[0])
                sT = _fma_f32x2(sT, qk_scale, -m[None, :])
                if CAUSAL:
                    if curr_m < start_n + BLOCK_N:
                        sT = _apply_causal_mask(sT, (offs_n - curr_m)[:, None], BLOCK_M, keep_ge=True)
                pT = tl.math.exp2(sT)
                if HAS_TAIL:
                    # S orientation is [KV row, Q col]: zero invalid KV rows and
                    # dummy query columns so tails contribute no dK/dV.
                    pT = tl.where(offs_n[:, None] < VALID_N_CTX, pT, 0.0)
                    pT = tl.where((curr_m + tl.arange(0, BLOCK_M))[None, :] < VALID_N_CTX, pT, 0.0)
                tlx.barrier_wait(p_empties[0], phase ^ 1)
                tlx.local_store(pT_tmem[0], pT.to(dtype))
                tlx.barrier_arrive(p_fulls[0], 1, remote_cta_rank=0)
                # Release M/delta only after their last use: the compiler may sink the SMEM read toward its use.
                tlx.barrier_arrive(m_empties[0])

                tlx.barrier_wait(dp_fulls[0], phase)
                dpT = tlx.local_load(dpT_tmem[0])
                tlx.barrier_wait(d_fulls[0], phase)
                delta = tlx.local_load(d_smem[0])
                dsT = pT * (dpT - delta[None, :])
                if HAS_TAIL:
                    dsT = tl.where(offs_n[:, None] < VALID_N_CTX, dsT, 0.0)
                    dsT = tl.where((curr_m + tl.arange(0, BLOCK_M))[None, :] < VALID_N_CTX, dsT, 0.0)
                tlx.barrier_wait(ds_empties[0], phase ^ 1)
                tlx.local_store(dsT_tmem[0], dsT.to(dtype))
                tlx.barrier_arrive(ds_fulls[0], 1, remote_cta_rank=0)
                tlx.barrier_arrive(d_empties[0])

            # Q^T and dO^T are dead once the last MMA completes; stage dV and dK in them.
            tlx.barrier_wait(acc_fulls[0], 0)
            tlx.local_store(dot_smem[0], tlx.local_load(dv_tmem[0]).to(dtype))
            tlx.fence("async_shared")
            tlx.async_descriptor_store(desc_dv, dot_smem[0], [batch, head, n_cta, 0])
            tlx.local_store(qt_smem[0], (tlx.local_load(dk_tmem[0]) * sm_scale).to(dtype))
            tlx.fence("async_shared")
            tlx.async_descriptor_store(desc_dk, qt_smem[0], [batch, head, n_cta, 0])
            tlx.async_descriptor_store_wait(0)

        # mma. Spills delay every MMA issue. ptxas 13.3+ spills this task at 128 registers but not at 144.
        with tlx.async_task(num_warps=1, registers=144):
            if is_leader:
                tlx.barrier_wait(kv_fulls[0], 0)
                tlx.barrier_wait(kv_fulls[1], 0)
                tlx.barrier_wait(qt_fulls[0], 0)
                _issue_hd256_qk(k_smem[0], qt_smem[0], sT_tmem[0], s_fulls[0], qt_empties[0], VALUE_DIM != HEAD_DIM)
                tlx.barrier_wait(dot_fulls[0], 0)
                tlx.async_dot(v_smem[0], tlx.local_trans(dot_smem[0]), dpT_tmem[0], use_acc=False,
                              mBarriers=[dp_fulls[0], dot_empties[0]], two_ctas=True)
                for j in range(num_steps):
                    phase = j & 1
                    # S^T(j + 1) overwrites S^T(j), which compute loaded before publishing P^T(j).
                    tlx.barrier_wait(p_fulls[0], phase)
                    tlx.barrier_wait(do_fulls[0], phase)
                    tlx.async_dot(pT_tmem[0], do_smem[0], dv_tmem[0], use_acc=j > 0,
                                  mBarriers=[p_empties[0], do_empties[0]], two_ctas=True)
                    if j + 1 < num_steps:
                        tlx.barrier_wait(qt_fulls[0], phase ^ 1)
                        _issue_hd256_qk(k_smem[0], qt_smem[0], sT_tmem[0], s_fulls[0], qt_empties[0], VALUE_DIM
                                        != HEAD_DIM)
                    tlx.barrier_wait(ds_fulls[0], phase)
                    tlx.barrier_wait(q_fulls[0], phase)
                    tlx.async_dot(dsT_tmem[0], q_smem[0], dk_tmem[0], use_acc=j > 0,
                                  mBarriers=[ds_empties[0], q_empties[0]], two_ctas=True)
                    if j + 1 < num_steps:
                        tlx.barrier_wait(dot_fulls[0], phase ^ 1)
                        tlx.async_dot(v_smem[0], tlx.local_trans(dot_smem[0]), dpT_tmem[0], use_acc=False,
                                      mBarriers=[dp_fulls[0], dot_empties[0]], two_ctas=True)
                tlx.tcgen05_commit(acc_fulls[0], two_ctas=True)

        # load
        with tlx.async_task(num_warps=1, registers=128):
            if is_leader:
                tlx.barrier_expect_bytes(kv_fulls[0], BYTES * BLOCK_N * HEAD_DIM)
                tlx.barrier_expect_bytes(kv_fulls[1], BYTES * BLOCK_N * VALUE_DIM)
            tlx.async_descriptor_load(desc_k, k_smem[0], [batch, head, n_cta, 0], kv_fulls[0],
                                      two_ctas=tl.constexpr(True))
            tlx.async_descriptor_load(desc_v, v_smem[0], [batch, head, n_cta, 0], kv_fulls[1],
                                      two_ctas=tl.constexpr(True))
            for j in range(num_steps):
                phase = j & 1
                curr_m = lo + j * BLOCK_M
                tlx.barrier_wait(qt_empties[0], phase ^ 1)
                if is_leader:
                    tlx.barrier_expect_bytes(qt_fulls[0], BYTES * BLOCK_M * HEAD_DIM)
                tlx.async_descriptor_load(desc_qt, qt_smem[0], [batch, head, curr_m + cta_rank * BLOCK_M_CTA, 0],
                                          qt_fulls[0], two_ctas=tl.constexpr(True))
                tlx.barrier_wait(m_empties[0], phase ^ 1)
                tlx.barrier_expect_bytes(m_fulls[0], 4 * BLOCK_M)
                tlx.async_load(M_ptr + off_hz * N_CTX + curr_m, m_smem[0], bulk=True, barrier=m_fulls[0])
                tlx.barrier_wait(dot_empties[0], phase ^ 1)
                if is_leader:
                    tlx.barrier_expect_bytes(dot_fulls[0], BYTES * BLOCK_M * VALUE_DIM)
                tlx.async_descriptor_load(desc_dot, dot_smem[0], [batch, head, curr_m + cta_rank * BLOCK_M_CTA, 0],
                                          dot_fulls[0], two_ctas=tl.constexpr(True))
                tlx.barrier_wait(d_empties[0], phase ^ 1)
                tlx.barrier_expect_bytes(d_fulls[0], 4 * BLOCK_M)
                tlx.async_load(delta_ptr + off_hz * N_CTX + curr_m, d_smem[0], bulk=True, barrier=d_fulls[0])
                tlx.barrier_wait(do_empties[0], phase ^ 1)
                if is_leader:
                    tlx.barrier_expect_bytes(do_fulls[0], BYTES * BLOCK_M * VALUE_DIM)
                tlx.async_descriptor_load(desc_do, do_smem[0], [batch, head, curr_m, cta_rank * VALUE_DIM_CTA],
                                          do_fulls[0], two_ctas=tl.constexpr(True))
                tlx.barrier_wait(q_empties[0], phase ^ 1)
                if is_leader:
                    tlx.barrier_expect_bytes(q_fulls[0], BYTES * BLOCK_M * HEAD_DIM)
                tlx.async_descriptor_load(desc_q, q_smem[0], [batch, head, curr_m, cta_rank * HEAD_DIM_CTA], q_fulls[0],
                                          two_ctas=tl.constexpr(True))


@triton.jit
def _attn_bwd_dq_hd256_kernel(desc_q, desc_do, desc_k, desc_v, desc_kt, desc_dq,  #
                              M_ptr, delta_ptr, sm_scale, H, N_CTX, VALID_N_CTX: tl.constexpr,  #
                              HEAD_DIM: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                              CAUSAL: tl.constexpr, HAS_TAIL: tl.constexpr):
    # Each CTA owns BLOCK_M query rows and keeps dQ in TMEM across the whole KV loop, so dQ is
    # written once instead of reduced: S + dP (dS aliased in it) + dQ = 128 + 128 + 256 columns.
    NUM_CTAS: tl.constexpr = 2
    NUM_SLICES: tl.constexpr = 2
    BLOCK_N_CTA: tl.constexpr = BLOCK_N // NUM_CTAS
    HEAD_DIM_CTA: tl.constexpr = HEAD_DIM // NUM_CTAS
    VALUE_DIM: tl.constexpr = desc_v.block_shape[-1]
    SLICE_N: tl.constexpr = BLOCK_N // NUM_SLICES
    tl.static_assert(BLOCK_M == 128)
    tl.static_assert(BLOCK_N + BLOCK_N + HEAD_DIM <= 512)
    cta_rank = tlx.cluster_cta_rank()
    is_leader = cta_rank == 0
    head = tl.program_id(1)
    batch = tl.program_id(2)
    off_hz = (batch * H + head).to(tl.int64)
    start_cluster_m = (tl.program_id(0) // NUM_CTAS) * (BLOCK_M * NUM_CTAS)
    m_cta = start_cluster_m + cta_rank * BLOCK_M
    # Both CTAs walk the same KV range for the collective MMA.
    hi = tl.minimum(start_cluster_m + BLOCK_M * NUM_CTAS, N_CTX) if CAUSAL else N_CTX
    num_steps = tl.cdiv(hi, BLOCK_N)
    dtype: tl.constexpr = tlx.dtype_of(desc_q)
    BYTES: tl.constexpr = tlx.size_of(dtype)

    q_smem = tlx.local_alloc((BLOCK_M, HEAD_DIM), dtype, 1)
    do_smem = tlx.local_alloc((BLOCK_M, VALUE_DIM), dtype, 1)
    k_smem = tlx.local_alloc((BLOCK_N_CTA, HEAD_DIM), dtype, 1)
    v_smem = tlx.local_alloc((BLOCK_N_CTA, VALUE_DIM), dtype, 1)
    kt_smem = tlx.local_alloc((BLOCK_N, HEAD_DIM_CTA), dtype, 1)

    s_tmem = tlx.local_alloc((BLOCK_M, BLOCK_N), tl.float32, 1, tlx.storage_kind.tmem)
    dp_alias = tlx.storage_alias_spec(storage=tlx.storage_kind.tmem)
    dp_tmem = tlx.local_alloc((BLOCK_M, BLOCK_N), tl.float32, 1, tlx.storage_kind.tmem, reuse=dp_alias)
    ds_tmem = tlx.local_alloc((BLOCK_M, SLICE_N), dtype, NUM_SLICES, tlx.storage_kind.tmem, reuse=dp_alias)
    dp_alias.set_buffer_overlap(
        tlx.reuse_group(
            dp_tmem,
            tlx.reuse_group(tlx.reuse_group(ds_tmem, group_size=NUM_SLICES), group_type=tlx.reuse_group_type.distinct),
            group_type=tlx.reuse_group_type.shared,
        ))
    dq_tmem = tlx.local_alloc((BLOCK_M, HEAD_DIM), tl.float32, 1, tlx.storage_kind.tmem)

    qdo_fulls = tlx.alloc_barriers(num_barriers=2)
    k_fulls = tlx.alloc_barriers(num_barriers=1)
    k_empties = tlx.alloc_barriers(num_barriers=1)
    v_fulls = tlx.alloc_barriers(num_barriers=1)
    v_empties = tlx.alloc_barriers(num_barriers=1)
    kt_fulls = tlx.alloc_barriers(num_barriers=1)
    kt_empties = tlx.alloc_barriers(num_barriers=1)
    s_fulls = tlx.alloc_barriers(num_barriers=1)
    s_empties = tlx.alloc_barriers(num_barriers=1, arrive_count=NUM_CTAS)
    dp_fulls = tlx.alloc_barriers(num_barriers=1)
    ds_fulls = tlx.alloc_barriers(num_barriers=1, arrive_count=NUM_CTAS)
    dq_fulls = tlx.alloc_barriers(num_barriers=1)
    tlx.fence_mbarrier_init_cluster()

    with tlx.async_tasks():
        # compute
        with tlx.async_task("default"):
            qk_scale = sm_scale * 1.44269504
            offs_m = m_cta + tl.arange(0, BLOCK_M)
            row_mask = offs_m < N_CTX
            m = tl.load(M_ptr + off_hz * N_CTX + offs_m, mask=row_mask, other=0.0)
            delta = tl.load(delta_ptr + off_hz * N_CTX + offs_m, mask=row_mask, other=0.0)
            for j in range(num_steps):
                phase = j & 1
                start_n = j * BLOCK_N
                tlx.barrier_wait(s_fulls[0], phase)
                # Finish each dS slice before loading the next score slice to bound register pressure.
                for slice_id in tl.static_range(NUM_SLICES):
                    slice_start = start_n + slice_id * SLICE_N
                    score = tlx.local_load(tlx.subslice(s_tmem[0], slice_id * SLICE_N, SLICE_N))
                    if slice_id == NUM_SLICES - 1:
                        tlx.barrier_arrive(s_empties[0], 1, remote_cta_rank=0)
                    score = _fma_f32x2(score, qk_scale, -m[:, None])
                    if CAUSAL:
                        if start_n + BLOCK_N > m_cta:
                            score = _apply_causal_mask(score, (offs_m - slice_start + 1)[:, None], SLICE_N)
                    p = tl.math.exp2(score)
                    if HAS_TAIL:
                        valid = ((offs_m[:, None] < VALID_N_CTX)
                                 & ((slice_start + tl.arange(0, SLICE_N))[None, :] < VALID_N_CTX))
                        p = tl.where(valid, p, 0.0)
                    if slice_id == 0:
                        tlx.barrier_wait(dp_fulls[0], phase)
                    # This dS slice only overwrites dP columns already loaded by this or earlier slices.
                    dp = tlx.local_load(tlx.subslice(dp_tmem[0], slice_id * SLICE_N, SLICE_N))
                    ds = p * (dp - delta[:, None])
                    if HAS_TAIL:
                        ds = tl.where(valid, ds, 0.0)
                    tlx.local_store(ds_tmem[slice_id], ds.to(dtype))
                tlx.barrier_arrive(ds_fulls[0], 1, remote_cta_rank=0)

            tlx.barrier_wait(dq_fulls[0], 0)
            # Q is dead once the last MMA completes; stage dQ in its tile.
            for slice_id in tl.static_range(HEAD_DIM // 64):
                dq = tlx.local_load(tlx.subslice(dq_tmem[0], 64 * slice_id, 64)) * sm_scale
                tlx.local_store(tlx.local_slice(q_smem[0], [0, 64 * slice_id], [BLOCK_M, 64]), dq.to(dtype))
            tlx.fence("async_shared")
            tlx.async_descriptor_store(desc_dq, q_smem[0], [batch, head, m_cta, 0])
            tlx.async_descriptor_store_wait(0)

        # mma. ptxas 13.3+ spills this task at 128 registers but not at 144.
        with tlx.async_task(num_warps=1, registers=144):
            if is_leader:
                tlx.barrier_wait(qdo_fulls[0], 0)
                tlx.barrier_wait(qdo_fulls[1], 0)
                tlx.barrier_wait(k_fulls[0], 0)
                _issue_hd256_qk(q_smem[0], k_smem[0], s_tmem[0], s_fulls[0], k_empties[0], VALUE_DIM != HEAD_DIM)
                tlx.barrier_wait(v_fulls[0], 0)
                tlx.async_dot(do_smem[0], tlx.local_trans(v_smem[0]), dp_tmem[0], use_acc=False,
                              mBarriers=[dp_fulls[0], v_empties[0]], two_ctas=True)
                for j in range(num_steps):
                    phase = j & 1
                    if j + 1 < num_steps:
                        tlx.barrier_wait(s_empties[0], phase)
                        tlx.barrier_wait(k_fulls[0], phase ^ 1)
                        _issue_hd256_qk(q_smem[0], k_smem[0], s_tmem[0], s_fulls[0], k_empties[0], VALUE_DIM
                                        != HEAD_DIM)
                    tlx.barrier_wait(ds_fulls[0], phase)
                    tlx.barrier_wait(kt_fulls[0], phase)
                    for slice_id in tl.static_range(NUM_SLICES):
                        kt_slice = tlx.local_slice(kt_smem[0], [SLICE_N * slice_id, 0], [SLICE_N, HEAD_DIM_CTA])
                        mBarriers = [kt_empties[0]] if slice_id == NUM_SLICES - 1 else []
                        tlx.async_dot(ds_tmem[slice_id], kt_slice, dq_tmem[0], use_acc=(j > 0) | (slice_id > 0),
                                      mBarriers=mBarriers, force_async=True, two_ctas=True)
                    # dP(j + 1) overwrites dS(j); MMAs run in issue order, so dQ(j) has read it.
                    if j + 1 < num_steps:
                        tlx.barrier_wait(v_fulls[0], phase ^ 1)
                        tlx.async_dot(do_smem[0], tlx.local_trans(v_smem[0]), dp_tmem[0], use_acc=False,
                                      mBarriers=[dp_fulls[0], v_empties[0]], two_ctas=True)
                tlx.tcgen05_commit(dq_fulls[0], two_ctas=True)

        # load
        with tlx.async_task(num_warps=1, registers=128):
            if is_leader:
                tlx.barrier_expect_bytes(qdo_fulls[0], BYTES * BLOCK_M * HEAD_DIM * NUM_CTAS)
                tlx.barrier_expect_bytes(qdo_fulls[1], BYTES * BLOCK_M * VALUE_DIM * NUM_CTAS)
            tlx.async_descriptor_load(desc_q, q_smem[0], [batch, head, m_cta, 0], qdo_fulls[0],
                                      two_ctas=tl.constexpr(True))
            tlx.async_descriptor_load(desc_do, do_smem[0], [batch, head, m_cta, 0], qdo_fulls[1],
                                      two_ctas=tl.constexpr(True))
            for j in range(num_steps):
                phase = j & 1
                start_n = j * BLOCK_N
                tlx.barrier_wait(k_empties[0], phase ^ 1)
                if is_leader:
                    tlx.barrier_expect_bytes(k_fulls[0], BYTES * BLOCK_N * HEAD_DIM)
                tlx.async_descriptor_load(desc_k, k_smem[0], [batch, head, start_n + cta_rank * BLOCK_N_CTA, 0],
                                          k_fulls[0], two_ctas=tl.constexpr(True))
                tlx.barrier_wait(v_empties[0], phase ^ 1)
                if is_leader:
                    tlx.barrier_expect_bytes(v_fulls[0], BYTES * BLOCK_N * VALUE_DIM)
                tlx.async_descriptor_load(desc_v, v_smem[0], [batch, head, start_n + cta_rank * BLOCK_N_CTA, 0],
                                          v_fulls[0], two_ctas=tl.constexpr(True))
                tlx.barrier_wait(kt_empties[0], phase ^ 1)
                if is_leader:
                    tlx.barrier_expect_bytes(kt_fulls[0], BYTES * BLOCK_N * HEAD_DIM)
                tlx.async_descriptor_load(desc_kt, kt_smem[0], [batch, head, start_n, cta_rank * HEAD_DIM_CTA],
                                          kt_fulls[0], two_ctas=tl.constexpr(True))


class _attention(torch.autograd.Function):

    @staticmethod
    def forward(ctx, q, k, v, sm_scale, causal):
        HEAD_DIM_Q, HEAD_DIM_K = q.shape[-1], k.shape[-1]
        HEAD_DIM_V = v.shape[-1]
        mixed_width = (HEAD_DIM_Q, HEAD_DIM_K, HEAD_DIM_V) == (192, 192, 128)
        assert mixed_width or (HEAD_DIM_Q == HEAD_DIM_K == HEAD_DIM_V and HEAD_DIM_K in {16, 32, 64, 128, 256})

        stage = 3 if causal else 1

        # Flat TMA descriptors require tile-aligned storage, even in inference.
        # S200-only candidate: bounded 4D TMA descriptors make QKV padding
        # unnecessary; pad_qkv is retained so backward still pads dO.
        valid_n_ctx = q.shape[2]
        d256_tile = HEAD_DIM_K in (192, 256)
        pad_qkv = d256_tile and valid_n_ctx % 128 != 0
        unpad_qkv = (d256_tile and valid_n_ctx == 200 and not causal and sm_scale is not None and sm_scale > 0)
        if pad_qkv and not unpad_qkv:
            padding = -valid_n_ctx % 128
            q, k, v = (F.pad(t, (0, 0, 0, padding)) for t in (q, k, v))

        if d256_tile:
            return _attention._fwd_d256(ctx, q, k, v, sm_scale, causal, valid_n_ctx, pad_qkv, unpad_qkv)

        o = torch.empty_like(q)
        extra_kern_args = {}

        M = torch.empty((q.shape[0], q.shape[1], q.shape[2]), device=q.device, dtype=torch.float32)
        # Note that on Hopper we cannot perform a FP8 dot with a non-transposed second tensor
        y_dim = q.shape[0] * q.shape[1] * q.shape[2]

        dummy_block = [1, 1]
        desc_q = TensorDescriptor(
            q,
            shape=[y_dim, HEAD_DIM_K],
            strides=[HEAD_DIM_K, 1],
            block_shape=dummy_block,
        )
        desc_v = TensorDescriptor(
            v,
            shape=[y_dim, HEAD_DIM_K],
            strides=[HEAD_DIM_K, 1],
            block_shape=dummy_block,
        )
        desc_k = TensorDescriptor(
            k,
            shape=[y_dim, HEAD_DIM_K],
            strides=[HEAD_DIM_K, 1],
            block_shape=dummy_block,
        )
        desc_o = TensorDescriptor(
            o,
            shape=[y_dim, HEAD_DIM_K],
            strides=[HEAD_DIM_K, 1],
            block_shape=dummy_block,
        )

        def alloc_fn(size: int, align: int, _):
            return torch.empty(size, dtype=torch.int8, device="cuda")

        triton.set_allocator(alloc_fn)

        def grid(META):
            # One cluster per tile of BLOCK_M * NUM_CTAS rows.
            num_ctas = META.get("NUM_CTAS") or 1
            n_ctas = triton.cdiv(q.shape[2], META["BLOCK_M"] * num_ctas) * q.shape[0] * q.shape[1] * num_ctas
            return (n_ctas, )

        ctx.grid = grid
        _tuned_fwd(_SPACE)[grid](
            sm_scale,
            M,  #
            q.shape[0],
            q.shape[1],  #
            desc_q,
            desc_k,
            desc_v,
            desc_o,  #
            N_CTX=q.shape[2],  #
            HEAD_DIM=HEAD_DIM_K,  #
            STAGE=stage,  #
            **extra_kern_args,
        )

        ctx.save_for_backward(q, k, v, o, M)
        ctx.sm_scale = sm_scale
        ctx.HEAD_DIM = HEAD_DIM_K
        ctx.causal = causal
        return o

    @staticmethod
    def _fwd_d256(ctx, q, k, v, sm_scale, causal, valid_n_ctx, pad_qkv, unpad_qkv=False):
        q, k, v = (t.contiguous() for t in (q, k, v))
        BATCH, N_HEAD = q.shape[0], q.shape[1]
        valid = valid_n_ctx
        n_pad = triton.cdiv(valid, 128) * 128
        o = torch.empty((BATCH, N_HEAD, n_pad, v.shape[-1]), device=q.device, dtype=q.dtype)
        m = torch.empty((BATCH, N_HEAD, n_pad), device=q.device, dtype=torch.float32)
        batch_desc = unpad_qkv or v.shape[-1] != 256
        if batch_desc:
            desc_q, desc_k, desc_v, desc_o = map(_bounded_hd256_descriptor, (q, k, v, o))
        else:
            # Flat 2D descriptors: block shapes are set per-config by the tuner's
            # _host_descriptor_pre_hook (2-CTA: Q/O [128, 256], K [64, 256], V [128, 128]).
            y_dim = q.shape[0] * q.shape[1] * n_pad
            dummy_block = [1, 1]
            desc_q = TensorDescriptor(q, shape=[y_dim, 256], strides=[256, 1], block_shape=dummy_block)
            desc_k = TensorDescriptor(k, shape=[y_dim, 256], strides=[256, 1], block_shape=dummy_block)
            desc_v = TensorDescriptor(v, shape=[y_dim, 256], strides=[256, 1], block_shape=dummy_block)
            desc_o = TensorDescriptor(o, shape=[y_dim, 256], strides=[256, 1], block_shape=dummy_block)

        def alloc_fn(size: int, align: int, _):
            return torch.empty(size, dtype=torch.int8, device="cuda")

        triton.set_allocator(alloc_fn)

        def grid(META):
            # One cluster per tile of BLOCK_M * NUM_CTAS rows.
            num_ctas = META.get("NUM_CTAS") or 1
            n_ctas = triton.cdiv(n_pad, META["BLOCK_M"] * num_ctas) * q.shape[0] * q.shape[1] * num_ctas
            return (n_ctas, )

        stage = 3 if causal else 1
        _tuned_fwd_hd256(_SPACE)[grid](
            sm_scale,
            m,
            BATCH,
            N_HEAD,
            desc_q,
            desc_k,
            desc_v,
            desc_o,
            N_CTX=n_pad,
            VALID_N_CTX=valid,
            HEAD_DIM=256,
            STAGE=stage,
            HAS_TAIL=(valid != n_pad),
            SCALE_POSITIVE=(sm_scale > 0),
            BATCH_DESCRIPTORS=batch_desc,
            VALUE_DIM=v.shape[-1],
        )
        ctx.save_for_backward(q, k, v, o, m)
        ctx.sm_scale = sm_scale
        ctx.HEAD_DIM = 256
        ctx.causal = causal
        ctx.valid_n_ctx = valid
        ctx.pad_qkv = pad_qkv
        ctx.unpad_qkv = unpad_qkv
        if pad_qkv:
            o = o[:, :, :valid, :].contiguous()
        return o

    @staticmethod
    def _bwd_d256(ctx, q, k, v, o, m, do):
        do = do.contiguous()
        # O/M stay padded even when QKV are unpadded (S200-only candidate),
        # so the padded length is derived from O, not Q.
        n_pad, valid = o.shape[2], ctx.valid_n_ctx
        BATCH, N_HEAD = q.shape[0], q.shape[1]
        HEAD_DIM = 256
        # dQ is written once per row (no atomics), so no zeroing is needed.
        # With unpadded QKV these are already exact-length; no crop below.
        dq = torch.empty_like(q)
        dk = torch.empty_like(k)
        dv = torch.empty_like(v)
        # Existing preprocess signature: delta over the padded rows is finite
        # (padded dO rows are zeros) and dummy-query P contributions are masked
        # in the kernels, so no masked preprocess is needed.
        PRE_BLOCK = 64
        delta = torch.empty((BATCH, N_HEAD, n_pad), device=q.device, dtype=torch.float32)
        _attn_bwd_preprocess[(n_pad // PRE_BLOCK, BATCH * N_HEAD)](o, do, delta, None, n_pad, BLOCK_M=PRE_BLOCK,
                                                                   HEAD_DIM=o.shape[-1], ZERO_DQ=False)

        def alloc_fn(size: int, align: int, _):
            return torch.empty(size, dtype=torch.int8, device=q.device)

        triton.set_allocator(alloc_fn)
        BLOCK_M, BLOCK_N = 128, 128
        value_width = v.shape[-1]
        has_tail = valid != n_pad
        desc = _bounded_hd256_descriptor
        _attn_bwd_dkdv_hd256_kernel[(n_pad // BLOCK_N * 2, N_HEAD, BATCH)](
            desc(k, BLOCK_N // 2, HEAD_DIM), desc(v, BLOCK_N // 2, value_width), desc(q, BLOCK_M // 2, HEAD_DIM),
            desc(do, BLOCK_M // 2, value_width), desc(q, BLOCK_M, HEAD_DIM // 2), desc(do, BLOCK_M, value_width // 2),
            desc(dk, BLOCK_N // 2, HEAD_DIM), desc(dv, BLOCK_N // 2, value_width), m, delta, ctx.sm_scale, N_HEAD,
            n_pad, valid,  #
            HEAD_DIM=HEAD_DIM, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, CAUSAL=ctx.causal, HAS_TAIL=has_tail,  #
            num_warps=8, num_stages=1, ctas_per_cga=(2, 1, 1))
        _attn_bwd_dq_hd256_kernel[(triton.cdiv(n_pad, 2 * BLOCK_M) * 2, N_HEAD, BATCH)](
            desc(q, BLOCK_M, HEAD_DIM), desc(do, BLOCK_M, value_width), desc(k, BLOCK_N // 2, HEAD_DIM),
            desc(v, BLOCK_N // 2, value_width), desc(k, BLOCK_N, HEAD_DIM // 2), desc(dq, BLOCK_M, HEAD_DIM), m, delta,
            ctx.sm_scale, N_HEAD, n_pad, valid,  #
            HEAD_DIM=HEAD_DIM, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, CAUSAL=ctx.causal, HAS_TAIL=has_tail,  #
            num_warps=4, num_stages=1, ctas_per_cga=(2, 1, 1))
        if ctx.pad_qkv and not ctx.unpad_qkv:
            dq, dk, dv = (t[:, :, :valid, :].contiguous() for t in (dq, dk, dv))
        return dq, dk, dv, None, None

    @staticmethod
    def backward(ctx, do):
        q, k, v, o, M = ctx.saved_tensors
        if ctx.HEAD_DIM == 256:
            if ctx.pad_qkv:
                do = F.pad(do, (0, 0, 0, o.shape[2] - ctx.valid_n_ctx))
            return _attention._bwd_d256(ctx, q, k, v, o, M, do)
        assert q.is_contiguous() and k.is_contiguous() and v.is_contiguous()
        assert o.is_contiguous() and do.is_contiguous()
        dq = torch.empty(q.shape, device=q.device, dtype=q.dtype)
        dk = torch.empty_like(k)
        dv = torch.empty_like(v)
        BATCH, N_HEAD, N_CTX = q.shape[:3]
        _HALF_HD = ctx.HEAD_DIM // 2
        # Zeroed by _attn_bwd_preprocess (and between autotuning runs by _bwd_reset_dq_accum).
        dq_accum = torch.empty([BATCH, N_HEAD, N_CTX, ctx.HEAD_DIM], device=q.device, dtype=torch.float32)
        PRE_BLOCK = 128
        BLK_SLICE_FACTOR = 2
        assert N_CTX % PRE_BLOCK == 0
        pre_grid = (N_CTX // PRE_BLOCK, BATCH * N_HEAD)
        delta = torch.empty_like(M)
        _attn_bwd_preprocess[pre_grid](
            o, do,  #
            delta,  #
            dq_accum,  #
            N_CTX,  #
            BLOCK_M=PRE_BLOCK, HEAD_DIM=ctx.HEAD_DIM,  #
        )

        dummy_block = [1, 1, 1, 1]
        HEAD_DIM = ctx.HEAD_DIM
        desc_shape = [BATCH, N_HEAD, N_CTX, HEAD_DIM]
        desc_strides = [N_HEAD * N_CTX * HEAD_DIM, N_CTX * HEAD_DIM, HEAD_DIM, 1]
        desc_k = TensorDescriptor(
            k,
            shape=desc_shape,
            strides=desc_strides,
            block_shape=dummy_block,
        )
        desc_v = TensorDescriptor(
            v,
            shape=desc_shape,
            strides=desc_strides,
            block_shape=dummy_block,
        )
        desc_q = TensorDescriptor(
            q,
            shape=desc_shape,
            strides=desc_strides,
            block_shape=dummy_block,
        )
        desc_do = TensorDescriptor(
            do,
            shape=desc_shape,
            strides=desc_strides,
            block_shape=dummy_block,
        )
        packed_shape = [BATCH, N_HEAD, 2 * N_CTX, _HALF_HD]
        packed_strides = [N_HEAD * N_CTX * HEAD_DIM, N_CTX * HEAD_DIM, _HALF_HD, 1]
        desc_dq = TensorDescriptor(
            dq_accum,
            shape=packed_shape,
            strides=packed_strides,
            block_shape=dummy_block,
        )
        desc_dk = TensorDescriptor(
            dk,
            shape=desc_shape,
            strides=desc_strides,
            block_shape=dummy_block,
        )
        desc_dv = TensorDescriptor(
            dv,
            shape=desc_shape,
            strides=desc_strides,
            block_shape=dummy_block,
        )
        desc_m = TensorDescriptor(
            M,
            shape=[BATCH * N_HEAD * N_CTX],
            strides=[1],
            block_shape=[1],
        )
        desc_delta = TensorDescriptor(
            delta,
            shape=[BATCH * N_HEAD * N_CTX],
            strides=[1],
            block_shape=[1],
        )

        desc_kt = TensorDescriptor(k, shape=desc_shape, strides=desc_strides, block_shape=dummy_block)
        desc_qt = TensorDescriptor(q, shape=desc_shape, strides=desc_strides, block_shape=dummy_block)
        desc_dot = TensorDescriptor(do, shape=desc_shape, strides=desc_strides, block_shape=dummy_block)

        def alloc_fn(size: int, align: int, _):
            return torch.empty(size, dtype=torch.int8, device="cuda")

        triton.set_allocator(alloc_fn)

        # NUM_SMS = torch.cuda.get_device_properties(q.device).multi_processor_count

        def grid_persistent(meta):
            n_tiles = triton.cdiv(N_CTX, meta["BLOCK_N1"])
            num_ctas = meta.get("NUM_CTAS", 1)
            n_tiles = triton.cdiv(n_tiles, num_ctas) * num_ctas
            return (n_tiles, N_HEAD, BATCH)

        stage = 3 if ctx.causal else 1
        _tuned_bwd(_SPACE)[grid_persistent](
            desc_q, desc_k, desc_v, ctx.sm_scale, desc_do, desc_dq, desc_dk, desc_dv,  #
            desc_m, desc_delta,  #
            M, delta,  #
            dq_accum,  #
            N_HEAD, BATCH,  #
            N_CTX,  #
            desc_kt, desc_qt, desc_dot,  #
            BLK_SLICE_FACTOR=BLK_SLICE_FACTOR,  #
            HEAD_DIM=ctx.HEAD_DIM,  #
            STAGE=stage,  #
            # Every generic-proxy SMEM write that an MMA or TMA store reads is
            # fenced by its writer before the barrier that publishes it, so skip
            # the consumer-side fences Triton would add before each MMA. Those
            # land on the K/V operands of Dot 1/Dot 2 (K/V alias the dK/dV
            # staging) and stall the single MMA-issuing warp every iteration.
            disable_all_nv_fence_insertion=True,  #
        )

        _blk = _bwd_selected_meta["BLOCK_M1"] // _bwd_selected_meta["NUM_CTAS"]
        _dq_chunk_n = _bwd_selected_meta["DQ_BULK_NCOL"] if _bwd_selected_meta["NUM_CTAS"] == 2 else 0
        post_grid = (N_CTX // PRE_BLOCK, BATCH * N_HEAD)
        _attn_bwd_dq_postprocess[post_grid](
            dq_accum, dq,  #
            N_CTX,  #
            BLK=_blk, HALF_HD=_HALF_HD,  #
            BLOCK_M=PRE_BLOCK, HEAD_DIM=ctx.HEAD_DIM,  #
            DQ_CHUNK_N=_dq_chunk_n,  #
        )

        return dq, dk, dv, None, None


def attention(q, k, v, sm_scale, causal, config=None):
    if config is None:
        return _attention.apply(q, k, v, sm_scale, causal)

    # Non-autotuned path with explicit config
    HEAD_DIM_K = q.shape[-1]
    stage = 3 if causal else 1
    o = torch.empty_like(q)
    M = torch.empty((q.shape[0], q.shape[1], q.shape[2]), device=q.device, dtype=torch.float32)
    y_dim = q.shape[0] * q.shape[1] * q.shape[2]

    dummy_block = [1, 1]
    desc_q = TensorDescriptor(q, shape=[y_dim, HEAD_DIM_K], strides=[HEAD_DIM_K, 1], block_shape=dummy_block)
    desc_v = TensorDescriptor(v, shape=[y_dim, HEAD_DIM_K], strides=[HEAD_DIM_K, 1], block_shape=dummy_block)
    desc_k = TensorDescriptor(k, shape=[y_dim, HEAD_DIM_K], strides=[HEAD_DIM_K, 1], block_shape=dummy_block)
    desc_o = TensorDescriptor(o, shape=[y_dim, HEAD_DIM_K], strides=[HEAD_DIM_K, 1], block_shape=dummy_block)

    # Apply pre_hook to set block shapes
    nargs = {**config, "HEAD_DIM": HEAD_DIM_K, "desc_q": desc_q, "desc_k": desc_k, "desc_v": desc_v, "desc_o": desc_o}
    _host_descriptor_pre_hook(nargs)

    def alloc_fn(size: int, align: int, _):
        return torch.empty(size, dtype=torch.int8, device="cuda")

    triton.set_allocator(alloc_fn)

    num_ctas = config.get("NUM_CTAS", 1)
    grid0 = triton.cdiv(q.shape[2], config["BLOCK_M"] * num_ctas) * q.shape[0] * q.shape[1] * num_ctas
    grid = (grid0, 1, 1)
    launch_kwargs = {}
    if num_ctas > 1:
        launch_kwargs["ctas_per_cga"] = (num_ctas, 1, 1)
    _attn_fwd_ws[grid](
        sm_scale,
        M,
        q.shape[0],
        q.shape[1],
        desc_q,
        desc_k,
        desc_v,
        desc_o,
        N_CTX=q.shape[2],
        HEAD_DIM=HEAD_DIM_K,
        STAGE=stage,
        num_stages=1,
        **launch_kwargs,
        **config,
    )
    return o


CONFIGS = lambda: configs  # noqa: E731
CONFIGS_HD256 = lambda: configs_hd256  # noqa: E731
BWD_CONFIGS_FULL = lambda: configs_bwd_tlx  # noqa: E731
# One historical config for each forward pruner path, plus the first 2-CTA config.
SMOKE_CONFIGS = lambda: [configs[i] for i in (0, 6, 12, 18, 24)]  # noqa: E731
SMOKE_CONFIGS_HD256 = lambda: configs_hd256[:1]  # noqa: E731
BWD_CONFIGS_SMOKE = lambda: [configs_bwd_1cta[0], configs_bwd_2cta[0]]  # noqa: E731

_SPACE = "full"


@functools.lru_cache(maxsize=None)
def _tuned_fwd(space):
    return triton.autotune(
        configs={"full": CONFIGS, "smoke": SMOKE_CONFIGS}[space](),
        key=["N_CTX", "HEAD_DIM", "STAGE", "Z", "H"],
        prune_configs_by={"early_config_prune": prune_configs_by_hdim},
    )(_attn_fwd_ws)


def _bwd_reset_dq_accum(nargs, reset_only=False):
    # dQ is accumulated with TMA reduce-add, so re-zero it around each autotuning run.
    # The autotuner calls this hook only while benchmarking, never on a regular launch.
    nargs["desc_dq"].base.zero_()


@functools.lru_cache(maxsize=None)
def _tuned_fwd_hd256(space):
    # Dedicated D256 tuner: wraps the 2CTA forward kernel directly with its own
    # configs and descriptor pre_hook. Logical tails and scaling domains tune separately.
    return triton.autotune(
        configs={"full": CONFIGS_HD256, "smoke": SMOKE_CONFIGS_HD256}[space](),
        key=["N_CTX", "VALID_N_CTX", "STAGE", "SCALE_POSITIVE", "BATCH_DESCRIPTORS", "VALUE_DIM"],
    )(_attn_fwd_ws_hd256_kernel)


@functools.lru_cache(maxsize=None)
def _tuned_bwd(space):
    return triton.autotune(
        configs={"full": BWD_CONFIGS_FULL, "smoke": BWD_CONFIGS_SMOKE}[space](),
        key=["N_CTX", "HEAD_DIM"],
        pre_hook=_bwd_reset_dq_accum,
    )(_attn_bwd_ws)


def flash_attn(q, k, v, causal=False, sm_scale=None, *, space="full"):
    """Fused attention over ``(Z, H, N_CTX, HEAD_DIM)``. Differentiable."""
    global _SPACE
    if space not in ("full", "smoke"):
        raise ValueError(f"space must be 'full' or 'smoke', got {space!r}")
    if sm_scale is None:
        sm_scale = q.shape[-1]**-0.5
    _SPACE = space
    return _attention.apply(q, k, v, sm_scale, causal)
