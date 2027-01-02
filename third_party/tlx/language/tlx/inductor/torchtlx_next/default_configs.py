"""The built-in Configs: the optimization knowledge the compiler uses unless a caller supplies other Configs.

Pure data in the ``configs`` schemas. Another Configs (public or private) is built the same way, often as
``dataclasses.replace(DEFAULT, ...)``, and passed to ``api.compile_graph(configs=...)``.
"""

from __future__ import annotations

import dataclasses

from ...hw.target import current_target
from .configs import (CompositionRecipe, Configs, CostModel, DecompositionPolicy, Mainloop, MainloopChoice, Residency,
                      RewriteRule, RoleResources, RowDefaults, SchedulingPolicy, SearchPolicy, StoragePolicy,
                      TilingPolicy)
from .tiling import ChainMode

STREAM_CONTRACTION_CHAIN = CompositionRecipe(
    id="stream_contraction_chain",
    mode=ChainMode.STREAM,
    residency=Residency.STREAMED,
    # Reused tlx.ops roles first: equal estimates should not favor the duplicated mainloops.
    mainloops=((Mainloop.TLX_OPS_COLLAB, Mainloop.TLX_OPS_COLLAB), (Mainloop.TLX_OPS_COLLAB, Mainloop.OWN),
               (Mainloop.OWN, Mainloop.OWN)),
    gemm_role_regs=40,
    transform_role=RoleResources(4, 128),
)

SLAB_RESIDENT_CHAIN = CompositionRecipe(
    id="slab_resident_chain",
    mode=ChainMode.SLAB,
    residency=Residency.RESIDENT,
    mainloops=((Mainloop.OWN, Mainloop.OWN), ),
    gemm_role_regs=40,
    transform_role=RoleResources(4, 152),
)

# The CTA-pair realization: both GEMMs are cta_group::2 MMAs; the pair redistributes Z over DSMEM.
SLAB_PAIR_RESIDENT_CHAIN = CompositionRecipe(
    id="slab_pair_resident_chain",
    mode=ChainMode.SLAB,
    residency=Residency.RESIDENT,
    mainloops=((Mainloop.OWN, Mainloop.OWN), ),
    gemm_role_regs=48,
    transform_role=RoleResources(4, None),
    ctas=2,
)

# Not in DEFAULT: SLAB with GEMM2 on tlx.ops' MMA role, reading the resident Z through ``B_VIEW``.
SLAB_RESIDENT_TLX_OPS = dataclasses.replace(SLAB_RESIDENT_CHAIN, id="slab_resident_tlx_ops",
                                            mainloops=((Mainloop.OWN, Mainloop.TLX_OPS_COLLAB), ))

# Not in DEFAULT: a STREAM program keeps its whole hidden row block resident and GEMM2 reads it through
# per-step views. An alternative structure over the same mechanisms, for Configs-only experiments.
STREAM_RESIDENT_HIDDEN = CompositionRecipe(
    id="stream_resident_hidden",
    mode=ChainMode.STREAM,
    residency=Residency.RESIDENT,
    mainloops=((Mainloop.TLX_OPS_COLLAB, Mainloop.OWN), (Mainloop.OWN, Mainloop.OWN)),
    gemm_role_regs=40,
    transform_role=RoleResources(4, 128),
)

DEFAULT = Configs(
    name="default",
    tiling=TilingPolicy(
        block_m=(64, 128),
        block_n=(64, 128, 256),
        block_k=(64, 128),
        epilogue_slice_widths=(64, 128),
        stream_block_m=(64, 128),
        stream_block_h=(64, 128),
        stream_block_k=(64, 128),
        stream_block_n=(64, 128, 256),
        stream_n_pieces=(1, 2, 3, 4),
        slab_block_z=(32, 64, 128),
        slab_block_k2=(32, 64, 128),
        slab_slice_widths=(32, 64),
        pair_slab_block_z=(32, 64, 128),
        pair_slab_chunk=(32, 64, 128),
        row_chunk_widths=(512, 256, 1024),
        row_block_m=(1, 2),
        scaled_block_n=(128, 256),
        scaled_block_k=(128, 256),
    ),
    decomposition=DecompositionPolicy(
        split_k=(2, 3, 4, 6, 8, 16),
        split_k_max_items_per_sm=2,
        h_splits=(1, 2, 4),
        row_epilogue=True,
        row_cluster_max_ctas=8,
    ),
    storage=StoragePolicy(
        max_stages=8,
        min_stages=2,
        smem_headroom=1024,
        acc_buffers=(2, 1),
        stream_stages1=(2, 3, 4),
        stream_stages2=(1, 2, 3, 4),
        stream_acc1_depth=(1, 2),
        stream_hidden_depth=(1, 2),
        stream_min_b_slots=2,
        stream_smem_headroom=4096,
        slab_stages1=(2, 3, 4),
        slab_stages2=(2, 3, 4, 6),
        slab_acc_buffers=(1, 2),
        slab_smem_headroom=4096,
        pair_slab_stages1=(2, 3, 4),
        pair_slab_stages2=(2, 3, 4, 6),
        pair_slab_smem_headroom=2048,
        row_resident_max_cols=16384,
        row_elems_per_warp=2048,
        row_stages=(1, 2, 3),
    ),
    scheduling=SchedulingPolicy(
        mainloops=(
            MainloopChoice(Mainloop.TLX_OPS_COLLAB),
            MainloopChoice(Mainloop.TLX_OPS_COLLAB, num_ctas=2),
            MainloopChoice(Mainloop.TLX_OPS),
            MainloopChoice(Mainloop.TLX_OPS, num_ctas=2),
            MainloopChoice(Mainloop.OWN),
            MainloopChoice(Mainloop.OWN, producers=2),
        ),
        group_m=(8, 32),
        maxnreg=(0, 96),
        epilogue_store=("ring", "desc"),
        epilogue_warps=(8, 4),
        split_k_base=(Mainloop.TLX_OPS_COLLAB, "ring", 0, 8),
        pdl=True,
        compare_pdl=True,
        row_warps_resident=(4, 8, 16),
        row_warps_chunked=(1, 2, 4),
        row_realizations=("generated", ),
        scaled_epilogue_warps=(4, 8),
    ),
    search=SearchPolicy(candidates_per_unit=3, measured_per_unit=12, sweeps=2, bench_rep_ms=50, pdl_rounds=3,
                        refine_per_unit=24),
    # First-order B200 estimates; only the ranking they induce matters.
    cost=CostModel(clock_hz=1.85e9, mma_flops_per_clk=8192.0, smem_bytes_per_clk=128.0, l2_bytes_per_clk=48.0,
                   hbm_bytes_per_s=7.0e12, launch_s=3e-6),
    rewrites=(RewriteRule("commute_row_scale"), RewriteRule("uncenter_second_moment"),
              RewriteRule("approx_transcendentals")),
    recipes=(STREAM_CONTRACTION_CHAIN, SLAB_RESIDENT_CHAIN, SLAB_PAIR_RESIDENT_CHAIN),
    row_defaults=RowDefaults(resident_max_cols=4096, resident_block_m=(8, 4, 2, 1), resident_tile_elems=8192,
                             programs_per_sm=2, elems_per_warp=1024, min_warps=4, max_warps=16,
                             chunk_widths=(512, 256, 128, 64, 32, 16, 8, 4, 2, 1), combine_block_m=64,
                             combine_block_n=128),
)

# sm_90: wgmma accumulates in registers, so STREAM and SLAB (TMEM recipes) are absent, and one kernel may cover
# several contractions. ``cost`` is first-order for an H100: HBM is what its kernels sustain, not the peak.
SM90 = dataclasses.replace(
    DEFAULT,
    name="sm90",
    tiling=dataclasses.replace(DEFAULT.tiling, block_m=(128, 64), block_n=(256, 128, 64), block_k=(64, 128),
                               epilogue_slice_widths=(64, 32, 128)),
    decomposition=dataclasses.replace(DEFAULT.decomposition, split_k=(2, 4, 8, 16, 22, 33, 44, 66),
                                      row_cluster_max_ctas=1, max_group=4),
    storage=dataclasses.replace(DEFAULT.storage, max_stages=6),
    scheduling=dataclasses.replace(DEFAULT.scheduling,
                                   mainloops=(MainloopChoice(Mainloop.TLX_OPS), MainloopChoice(Mainloop.OWN)),
                                   group_m=(1, 8), epilogue_store=("ring", "ptr"), programs_per_sm=(1, 2, 3, 4)),
    cost=CostModel(clock_hz=1.83e9, mma_flops_per_clk=4096.0, smem_bytes_per_clk=128.0, l2_bytes_per_clk=40.0,
                   hbm_bytes_per_s=2.3e12, launch_s=3e-6),
    rewrites=(RewriteRule("sum_contractions"), *DEFAULT.rewrites),
    recipes=(),
)

# gfx950: one 8-wave program fills a compute unit and holds 8192 fp32 values several times over in registers. Its GEMM
# space is ``gfx950.ranked_configs``.
GFX950 = dataclasses.replace(
    DEFAULT,
    name="gfx950",
    # AMD has no approximate tanh instruction.
    rewrites=tuple(r for r in DEFAULT.rewrites if r.id != "approx_transcendentals"),
    scheduling=dataclasses.replace(DEFAULT.scheduling, row_warps_resident=(8, 4)),
    storage=dataclasses.replace(DEFAULT.storage, row_resident_max_cols=8192),
    row_defaults=dataclasses.replace(DEFAULT.row_defaults, resident_max_cols=8192, max_warps=8),
)


def default_configs() -> Configs:
    """The built-in Configs of the visible target; ``DEFAULT`` (sm_100) without one."""
    from .gfx950 import is_target

    return GFX950 if is_target() else SM90 if current_target().is_hopper else DEFAULT
