from pathlib import Path

from torch._inductor import config as inductor_config
from torch._inductor.kernel.mm_common import mm_grid  # noqa: F401
from torch._inductor.select_algorithm import (
    ExternKernelChoice,
    SymbolicGridFn,
    TritonTemplate,
)
from torch._inductor.utils import load_template

from ..hw.target import current_target, is_rocm

# TLX kernel .jinja templates ship alongside this module (packaged as buck
# resources of the triton beta python library), so load them from here rather
# than from the OSS inductor template dir.
_TLX_TEMPLATE_DIR = Path(__file__).parent


def _gfx950_mm_out(a, b, *, out, **_ignored):
    from triton.tlx.ops import mm

    return mm(a, b, out=out, space="heuristic")


gfx950_mm_extern = ExternKernelChoice.lookup("tlx_gfx950_mm") or ExternKernelChoice(
    _gfx950_mm_out,
    name="tlx_gfx950_mm",
)


def _gfx950_family_extern(name: str) -> ExternKernelChoice:
    return ExternKernelChoice.lookup(name) or ExternKernelChoice(
        _gfx950_mm_out,
        name=name,
    )


gfx950_mm_streamk_extern = _gfx950_family_extern("tlx_gfx950_mm_streamk")
gfx950_mm_ragged_n_extern = _gfx950_family_extern("tlx_gfx950_mm_ragged_n")
gfx950_mm_m192n256_extern = _gfx950_family_extern("tlx_gfx950_mm_m192n256")
gfx950_mm_hybrid_n160_extern = _gfx950_family_extern("tlx_gfx950_mm_hybrid_n160")


def load_tlx_template(name: str) -> str:
    return load_template(name, template_dir=_TLX_TEMPLATE_DIR)


@SymbolicGridFn
def _persistent_mm_grid_split_k(*args, cdiv, min):
    """Grid for persistent TLX GEMM kernels with split-K support.

    Accepts variable positional args to handle both MM (M, N, meta)
    and BMM (B, M, N, meta) call signatures.
    """
    meta = args[-1]
    M = args[-3]
    N = args[-2]
    # Pad M tiles to the cluster width like _compute_grid_info; a partial cluster fails to launch.
    num_ctas = meta.get("NUM_CTAS", 1)
    num_pid_m = cdiv(cdiv(M, meta["BLOCK_M"]), num_ctas) * num_ctas
    num_mn_tiles = num_pid_m * cdiv(N, meta["BLOCK_N"])
    split_k = meta.get("SPLIT_K", 1)
    return (min(meta["NUM_SMS"], num_mn_tiles * split_k), 1, 1)


@SymbolicGridFn
def _hopper_ws_grid(m, n, meta, *, cdiv, min):
    """Persistent grid for the Hopper WS template over (tile, K split) work
    units; under SWAP_AB the kernel tiles C^T, so its M extent is N and its N
    extent is M."""
    if meta.get("SWAP_AB", False):
        m, n = n, m
    units = cdiv(m, meta["BLOCK_M"]) * cdiv(n, meta["BLOCK_N"]) * meta.get("SPLIT_K", 1)
    return (min(meta["NUM_SMS"], units), 1, 1)


@SymbolicGridFn
def _mm_grid_split_k(m, n, meta, *, cdiv):
    """Non-persistent grid for the warp-pipe addmm: one program per (tile, K-split).

    grid = grid_m * grid_n * SPLIT_K (SPLIT_K defaults to 1 = the plain data-parallel grid,
    identical to mm_grid). Each program owns one output tile and one K-slice; partials are
    summed by _reduce_k_kernel. Unlike _persistent_mm_grid_split_k this is NOT capped at
    NUM_SMS -- the warp-pipe kernel is non-persistent (one tile per program).
    """
    return (
        cdiv(m, meta["BLOCK_M"]) * cdiv(n, meta["BLOCK_N"]) * meta.get("SPLIT_K", 1),
        1,
        1,
    )


@SymbolicGridFn
def _gfx942_mm_grid_split_k(m, n, meta, *, cdiv):
    tiles = cdiv(m, meta["BLOCK_M"]) * cdiv(n, meta["BLOCK_N"])
    split_k = meta.get("SPLIT_K", 1)
    chunk = meta.get("SPLIT_ORDER_CHUNK", 1)
    return (cdiv(tiles, chunk) * chunk * split_k, 1, 1)


@SymbolicGridFn
def _mm_grid_local_split_u(m, n, meta, *, cdiv):
    return (cdiv(n, meta["TILE_N"]), 1, 1)


@SymbolicGridFn
def _mm_grid_register(m, n, meta, *, cdiv):
    if meta.get("TRANSPOSED", False):
        m, n = n, m
    return (cdiv(m, meta["BLOCK_M"]) * cdiv(n, meta["BLOCK_N"]), 1, 1)


@SymbolicGridFn
def _mm_grid_wave_grid(m, n, meta, *, cdiv):
    if meta.get("TRANSPOSED", False):
        m, n = n, m
    instr = meta.get("INSTR_M", 16)
    block_m = instr * meta["MI_WAVE_TILE_M"] * meta["WARPS_M"]
    block_n = instr * meta["MI_WAVE_TILE_N"] * meta["WARPS_N"]
    tiles = cdiv(m, block_m) * cdiv(n, block_n)
    return (cdiv(tiles, meta["TILES_PER_PROGRAM"]), 1, 1)


@SymbolicGridFn
def _mm_grid_fragmented_register(m, n, meta, *, cdiv):
    block_m = meta["M_HEAD"] + meta["M_TAIL"]
    return (cdiv(n, block_m) * cdiv(m, meta["BLOCK_N"]), 1, 1)


@SymbolicGridFn
def _mm_grid_fragmented_m(m, n, meta, *, cdiv):
    if meta.get("TRANSPOSED", False):
        m, n = n, m
    block_m = meta["M0"] + meta["M1"] + meta.get("M2", 0)
    return (cdiv(m, block_m) * cdiv(n, meta["BLOCK_N"]), 1, 1)


@SymbolicGridFn
def _mm_grid_short_k(m, n, meta, *, cdiv):
    return (cdiv(m, 64) * cdiv(n, 64), 1, 1)


@SymbolicGridFn
def _mm_grid_fixed_programs(m, n, meta):
    return (meta["NUM_PROGRAMS"], 1, 1)


@SymbolicGridFn
def _bmm_grid_warppipe(b, m, n, meta, *, cdiv):
    """1-D grid for the warp-pipe bmm: BATCH * grid_m * grid_n programs, one per (batch, tile).

    The batch index is recovered in-kernel as pid // grid_mn (grid dim 0 is not 65535-limited,
    and BATCH*grid_mn stays well under 2**31), so no grid_y/grid_z batch split is needed.
    """
    return (b * cdiv(m, meta["BLOCK_M"]) * cdiv(n, meta["BLOCK_N"]), 1, 1)


blackwell_gemm_ws_template = TritonTemplate(
    name="tlx_blackwell_gemm_ws",
    grid=_persistent_mm_grid_split_k,
    source=load_tlx_template("blackwell_gemm_ws"),
)

hopper_gemm_ws_template = TritonTemplate(
    name="tlx_hopper_gemm_ws",
    grid=_hopper_ws_grid,
    source=load_tlx_template("hopper_gemm_ws"),
)

# tlx.ops.mm's small-K kernel: one tile per CTA, software-pipelined tl.dot. With
# only a few K steps the WS kernel's fixed cost dominates.
hopper_gemm_small_k_template = TritonTemplate(
    name="tlx_hopper_gemm_small_k",
    grid=_mm_grid_split_k,
    source=load_tlx_template("hopper_gemm_small_k"),
)

# TLX warp-pipelined addmm template (MI350X/gfx950), col-major B only.
# Hand-pipelined (num_stages=1): async_load prefetch into multi-buffered LDS +
# tlx.warp_pipeline_stage("mfma"/"mem"). Wins on latency-bound thin-N fp16 addmm.
# The col-major-B requirement is enforced by the heuristic's adjust_kernel_inputs
# (see registry.py); selection/gating is via TORCHINDUCTOR_TLX_MODE (tlx_config).
#
# Scope note, and why these carry an arch name rather than a vendor one: the
# gfx950_* templates are named for where they were tuned and validated, exactly
# as blackwell_* are. Registration is broader than the name -- the warp-pipe
# heuristics register for ALL of ROCm (register=IS_ROCM), just as the Blackwell
# GEMM registers for all of CUDA -- so a config still has to fit the LDS budget
# of the *actual* target. Use resources.AMD_WARP_PIPE with that target's
# DeviceLimits rather than assuming gfx950's 160KB when extending to MI300X
# (gfx942, only 64KB) or MI450X (gfx1250).
gfx950_addmm_warppipe_template = TritonTemplate(
    name="tlx_gfx950_addmm_warppipe",
    grid=_mm_grid_split_k,  # SPLIT_K=1 -> identical to mm_grid; >1 -> grid_mn*SPLIT_K
    source=load_tlx_template("gfx950_addmm_warppipe"),
)

# MI300X direct-load GEMM templates support fp32 split-K workspace output.
# The existing wrapper launches the shared reducer and applies addmm bias once.
gfx942_mm_template = TritonTemplate(
    name="tlx_gfx942_mm",
    grid=_gfx942_mm_grid_split_k,
    source="# tlx_gfx942_mm\n" + load_tlx_template("gfx942_mm_register"),
)

gfx942_addmm_template = TritonTemplate(
    name="tlx_gfx942_addmm",
    grid=_gfx942_mm_grid_split_k,
    source="# tlx_gfx942_addmm\n" + load_tlx_template("gfx942_mm_register"),
)

# gfx950-only inter-wave GEMM candidates derived from the a16w16 tutorial. The
# kernel is tuned for K-contiguous (column-major) B and also supports
# N-contiguous B with a layout-specific shared-memory swizzle. Plain mm and
# addmm use distinct template identities because their heuristic registrations
# and epilogue contracts differ, while sharing the same kernel source.
gfx950_mm_interwave_template = TritonTemplate(
    name="tlx_gfx950_mm_interwave",
    grid=mm_grid,
    source=load_tlx_template("gfx950_addmm_interwave"),
)

gfx950_mm_lds_template = TritonTemplate(
    name="tlx_gfx950_mm_lds",
    grid=_mm_grid_split_k,
    source=load_tlx_template("gfx950_mm_lds"),
)

gfx950_mm_fragmented_register_template = TritonTemplate(
    name="tlx_gfx950_mm_fragmented_register",
    grid=_mm_grid_fragmented_register,
    source=load_tlx_template("gfx950_mm_fragmented_register"),
)
gfx950_mm_fragmented_register_template.tlx_manual_output = True

gfx950_mm_fragmented_m_template = TritonTemplate(
    name="tlx_gfx950_mm_fragmented_m",
    grid=_mm_grid_fragmented_m,
    source=load_tlx_template("gfx950_mm_fragmented_m"),
)
gfx950_mm_fragmented_m_template.tlx_manual_output = True

gfx950_mm_short_k_template = TritonTemplate(
    name="tlx_gfx950_mm_short_k",
    grid=_mm_grid_short_k,
    source=load_tlx_template("gfx950_mm_short_k"),
)
gfx950_mm_short_k_template.tlx_manual_output = True

gfx950_mm_row_major_direct_template = TritonTemplate(
    name="tlx_gfx950_mm_row_major_direct",
    grid=_mm_grid_fixed_programs,
    source=load_tlx_template("gfx950_mm_row_major_direct"),
)
gfx950_mm_row_major_direct_template.tlx_manual_output = True

gfx950_mm_wave_grid_template = TritonTemplate(
    name="tlx_gfx950_mm_wave_grid",
    grid=_mm_grid_wave_grid,
    source=load_tlx_template("gfx950_mm_wave_grid"),
)
gfx950_mm_wave_grid_template.tlx_manual_output = True

gfx950_mm_local_split_u_template = TritonTemplate(
    name="tlx_gfx950_mm_local_split_u",
    grid=_mm_grid_local_split_u,
    source=load_tlx_template("gfx950_mm_local_split_u"),
)

gfx950_mm_cached_b_template = TritonTemplate(
    name="tlx_gfx950_mm_cached_b",
    grid=_mm_grid_fixed_programs,
    source=load_tlx_template("gfx950_mm_cached_b"),
)
gfx950_mm_cached_b_template.tlx_manual_output = True

gfx950_mm_register_template = TritonTemplate(
    name="tlx_gfx950_mm_register",
    grid=_mm_grid_register,
    source=load_tlx_template("gfx950_mm_register"),
)

gfx950_mm_persistent_template = TritonTemplate(
    name="tlx_gfx950_mm_persistent",
    grid=_mm_grid_fixed_programs,
    source=load_tlx_template("gfx950_mm_persistent"),
)

gfx950_addmm_interwave_template = TritonTemplate(
    name="tlx_gfx950_addmm_interwave",
    grid=mm_grid,
    source=load_tlx_template("gfx950_addmm_interwave"),
)

# TLX warp-pipelined bmm template (MI350X/gfx950). Same warp-pipe core as the addmm, plus a
# batch axis on the grid + a per-batch int64 base advance. B is the standard torch.bmm [BATCH,K,N]
# row-major layout (loaded as (BLOCK_K, BLOCK_N) tiles, no transpose). Selection via TLX_MODE.
# Dual path (USE_ASYNC constexpr from the heuristic): aligned K (K % 8 for fp16/bf16) uses the fast
# async_load direct-to-LDS warp-pipe; unaligned/odd K -- which async_copy can't legalize on CDNA4 --
# uses a register-path fallback (tl.load->tl.dot, T280910119). Gate: int32-representable per-batch
# offsets.
gfx950_bmm_warppipe_template = TritonTemplate(
    name="tlx_gfx950_bmm_warppipe",
    grid=_bmm_grid_warppipe,
    source=load_tlx_template("gfx950_bmm_warppipe"),
)

# Shared-LHS gfx950 BMM candidate.  Unlike the general warp-pipe template,
# this preserves the regime-specific macro tiles, LDS layouts, batch ordering,
# and scheduling options validated by amd_bmm_shared_a.py.  Its heuristic only
# yields configs for the validated shapes, a dense shared A, and dense batched B.
amd_bmm_shared_a_template = TritonTemplate(
    name="tlx_amd_bmm_shared_a",
    grid=_bmm_grid_warppipe,
    source=load_tlx_template("amd_bmm_shared_a"),
)

# Persistent variant of the gfx950 warp-pipe addmm: same warp-pipe body, but the grid
# is capped at NUM_SMS (_persistent_mm_grid_split_k) and the kernel loops over output
# tiles. Competes as an additional addmm candidate so per-template selection can be
# attributed in GEMM sweeps. Requires NUM_SMS in the template kwargs
# (supplied by Gfx950AddMMPersistentWarpPipeConfigHeuristic in registry.py).
gfx950_addmm_persistent_warppipe_template = TritonTemplate(
    name="tlx_gfx950_addmm_persistent_warppipe",
    grid=_persistent_mm_grid_split_k,
    source=load_tlx_template("gfx950_addmm_persistent_warppipe"),
)

# MI450X (gfx1250) TDM GEMM ported from tutorials/amd_tdm_gemm_pipelined.py.
# mm and addmm share the kernel source; addmm gets its bias expanded to [M, N]
# by tlx_kernel_inputs.
gfx1250_mm_tdm_template = TritonTemplate(
    name="tlx_gfx1250_mm_tdm",
    grid=mm_grid,
    source="# tlx_gfx1250_mm_tdm\n" + load_tlx_template("gfx1250_mm_tdm"),
)

gfx1250_addmm_tdm_template = TritonTemplate(
    name="tlx_gfx1250_addmm_tdm",
    grid=mm_grid,
    source="# tlx_gfx1250_addmm_tdm\n" + load_tlx_template("gfx1250_mm_tdm"),
)

# Templates whose every output store goes through reduction_store_output.
for _template in (
        hopper_gemm_small_k_template,
        gfx942_mm_template,
        gfx942_addmm_template,
        gfx950_addmm_warppipe_template,
        gfx950_addmm_persistent_warppipe_template,
        gfx950_mm_interwave_template,
        gfx950_addmm_interwave_template,
):
    _template.tlx_row_partials = True


def append_tlx(templates, op_name, kernel_inputs):
    # Import registry to trigger heuristic registration via decorators
    from . import registry  # noqa: F401

    if is_rocm():
        return _append_tlx_amd(templates, op_name)
    if current_target().is_blackwell:
        return _append_tlx_blackwell(templates, op_name)
    if current_target().is_hopper:
        return _append_tlx_hopper(templates, op_name)
    return templates


def _append_tlx_hopper(templates, op_name):
    if op_name == "addmm":
        # tuned_addmm issues several get_template_configs calls: join the unified one
        # (with the stock mm_template) or, without max_autotune, the ATen-only one.
        # tlx_kernel_inputs expands the latter's bias to the [M, N] the epilogue indexes.
        from torch._inductor.kernel.mm import aten_addmm, mm_template

        uids = {getattr(t, "uid", None) for t in templates}
        default_set = not (inductor_config.max_autotune or inductor_config.max_autotune_gemm) and aten_addmm.uid in uids
        if mm_template.uid not in uids and not default_set:
            return templates
    elif op_name != "mm":
        return templates
    # Each tuned_mm path makes a single "mm" get_template_configs call, so mm needs no uid gate.
    for template in (hopper_gemm_ws_template, hopper_gemm_small_k_template):
        if template not in templates:
            templates.append(template)
    return templates


def _append_tlx_amd(templates, op_name):
    if op_name in ("mm", "addmm"):
        # Identify the unified choice set when autotuning is enabled and the
        # default ATen choice set otherwise, avoiding duplicate TLX candidates.
        from torch._inductor.kernel.mm import aten_addmm, aten_mm, mm_template

        uids = {getattr(t, "uid", None) for t in templates}
        default_set = not (inductor_config.max_autotune
                           or inductor_config.max_autotune_gemm) and bool(uids & {aten_mm.uid, aten_addmm.uid})
        if mm_template.uid not in uids and not default_set:
            return templates
        if current_target().is_gfx942:
            template = (gfx942_mm_template if op_name == "mm" else gfx942_addmm_template)
            if template.uid not in uids:
                templates.append(template)
            return templates
        if current_target().is_gfx1250:
            template = (gfx1250_mm_tdm_template if op_name == "mm" else gfx1250_addmm_tdm_template)
            if template.uid not in uids:
                templates.append(template)
            return templates
        if not current_target().is_gfx950:
            return templates
        if op_name == "mm":
            for template in (
                    gfx950_mm_extern,
                    gfx950_mm_streamk_extern,
                    gfx950_mm_ragged_n_extern,
                    gfx950_mm_m192n256_extern,
                    gfx950_mm_hybrid_n160_extern,
                    gfx950_mm_cached_b_template,
                    gfx950_mm_interwave_template,
                    gfx950_mm_lds_template,
                    gfx950_mm_fragmented_register_template,
                    gfx950_mm_fragmented_m_template,
                    gfx950_mm_wave_grid_template,
                    gfx950_mm_short_k_template,
                    gfx950_mm_row_major_direct_template,
                    gfx950_mm_local_split_u_template,
                    gfx950_mm_register_template,
                    gfx950_mm_persistent_template,
            ):
                if template.uid not in uids:
                    templates.append(template)
            return templates
        # Inter-wave candidate for contiguous row- or column-major B.
        if gfx950_addmm_interwave_template.uid not in uids:
            templates.append(gfx950_addmm_interwave_template)
        # per-tile warp-pipe (existing candidate)
        if gfx950_addmm_warppipe_template.uid not in uids:
            templates.append(gfx950_addmm_warppipe_template)
        # persistent warp-pipe (new): competes as an ADDITIONAL addmm candidate,
        # kept a distinct template so the sweep attributes its selection count
        # separately from the per-tile warp-pipe.
        if gfx950_addmm_persistent_warppipe_template.uid not in uids:
            templates.append(gfx950_addmm_persistent_warppipe_template)
    elif op_name == "bmm":
        # Compete as an additional candidate alongside the stock bmm_template + aten. Inject once,
        # gated on bmm_template already being present (the unified choice call).
        from torch._inductor.kernel.bmm import bmm_template

        uids = {getattr(t, "uid", None) for t in templates}
        # Both AMD bmm heuristics configure only gfx950.
        if bmm_template.uid in uids and current_target().is_gfx950:
            if gfx950_bmm_warppipe_template.uid not in uids:
                templates.append(gfx950_bmm_warppipe_template)
            if amd_bmm_shared_a_template.uid not in uids:
                templates.append(amd_bmm_shared_a_template)
    # No AMD TLX template is available for other ops. Proposing the Blackwell
    # one here is the bug reported in P2462423082: it cannot be selected on
    # gfx9xx and only produces log noise.
    return templates


def tlx_kernel_inputs(template, kernel_inputs, op_name):
    """Expand default addmm bias inputs for the TLX addmm template epilogues."""
    if op_name != "addmm" or template not in (
            hopper_gemm_ws_template,
            hopper_gemm_small_k_template,
            gfx942_addmm_template,
            gfx1250_addmm_tdm_template,
            gfx950_addmm_interwave_template,
            gfx950_addmm_warppipe_template,
            gfx950_addmm_persistent_warppipe_template,
    ):
        return kernel_inputs
    bias, mat1, mat2 = kernel_inputs.nodes()
    size = [mat1.get_size()[0], mat2.get_size()[1]]
    if list(bias.get_size()) == size:
        return kernel_inputs
    from torch._inductor.ir import ExpandView
    from torch._inductor.kernel_inputs import MMKernelInputs

    return MMKernelInputs(
        [ExpandView.create(bias, size), mat1, mat2],
        scalars=kernel_inputs._scalars,
        out_dtype=kernel_inputs.out_dtype(),
    )


def _append_tlx_blackwell(templates, op_name):
    if op_name != "mm":
        return templates
    templates.append(blackwell_gemm_ws_template)
    return templates
