"""Configs schemas: typed, declarative records of optimization knowledge that the core compiler interprets.

Every Config is an immutable record of data (numbers, enums, tuples): no callbacks, source text or imports.
The schemas here carry no optimization knowledge; ``default_configs`` holds the built-in values, and any
other Configs (public or private) are built from the same schemas and passed through the same entry point,
``api.compile_graph(configs=...)``.

Each record checks its own value domains when it is built (positive extents, depths, counts and budgets;
unique ids). Whether the core implements a value (a recipe topology, a rewrite id) is checked by the core,
``strategy.check_configs``. A Config proposes candidates and realizations; it cannot make an illegal candidate
legal: the device budget, divisibility, TMEM capacity and ``stream_partition`` still decide.
"""

from __future__ import annotations

import dataclasses
import enum
import hashlib

from .tiling import ChainMode


def _require(ok: bool, what: str) -> None:
    if not ok:
        raise ValueError(f"invalid Config: {what}")


def _positive(record: object, *names: str) -> None:
    """Every named field is a positive int, or a tuple of positive ints."""
    for n in names:
        v = getattr(record, n)
        values = v if isinstance(v, tuple) else (v, )
        _require(all(isinstance(x, int) and x > 0 for x in values),
                 f"{type(record).__name__}.{n} must be positive integers, got {v!r}")


def _non_negative(record: object, *names: str) -> None:
    for n in names:
        v = getattr(record, n)
        _require(isinstance(v, int) and v >= 0, f"{type(record).__name__}.{n} must be >= 0, got {v!r}")


# ---------------------------------------------------------------------------
# Per-family policies (candidate tuples are ordered: order is search preference).


@dataclasses.dataclass(frozen=True)
class TilingPolicy:
    """Tile extents to explore."""

    # Standalone GEMMs; epilogue slice widths (one unsliced pass is always offered).
    block_m: tuple[int, ...]
    block_n: tuple[int, ...]
    block_k: tuple[int, ...]
    epilogue_slice_widths: tuple[int, ...]
    # STREAM: GEMM1 tile (m, bound axis, k), GEMM2 output piece width and pieces per program.
    stream_block_m: tuple[int, ...]
    stream_block_h: tuple[int, ...]
    stream_block_k: tuple[int, ...]
    stream_block_n: tuple[int, ...]
    stream_n_pieces: tuple[int, ...]
    # SLAB: GEMM1 k chunk, GEMM2 k chunk, epilogue slice width; pair SLAB: GEMM1 and GEMM2 k chunks.
    slab_block_z: tuple[int, ...]
    slab_block_k2: tuple[int, ...]
    slab_slice_widths: tuple[int, ...]
    pair_slab_block_z: tuple[int, ...]
    pair_slab_chunk: tuple[int, ...]
    # Row kernels: chunk widths and rows per program of the chunked placement.
    row_chunk_widths: tuple[int, ...]
    row_block_m: tuple[int, ...]
    # Block-scaled (MXFP8) GEMMs: BLOCK_M is the scaled MMA's 128; n and k cover whole 128-row scale atoms.
    scaled_block_n: tuple[int, ...] = (128, 256)
    scaled_block_k: tuple[int, ...] = (128, 256)

    def __post_init__(self) -> None:
        _positive(self, *(f.name for f in dataclasses.fields(self)))


@dataclasses.dataclass(frozen=True)
class DecompositionPolicy:
    """How far to partition a reduction across programs."""

    # Split-K counts, explored only while the output tiles leave SMs idle, up to this many items per SM.
    split_k: tuple[int, ...]
    split_k_max_items_per_sm: int
    # STREAM bound-axis splits (combined by a generated kernel).
    h_splits: tuple[int, ...]
    # Complete full-row reductions in a GEMM epilogue where one tile covers the row.
    row_epilogue: bool
    # ... or where the row's n tiles span a cluster of up to this many CTAs (DSMEM exchange; 1: off).
    row_cluster_max_ctas: int = 1
    # Register accumulators: up to this many contractions that share an operand run in one kernel (1: off).
    max_group: int = 1

    def __post_init__(self) -> None:
        _positive(self, "split_k_max_items_per_sm", "h_splits")
        _require(all(isinstance(s, int) and s > 1 for s in self.split_k),
                 f"DecompositionPolicy.split_k counts must be > 1, got {self.split_k!r}")


@dataclasses.dataclass(frozen=True)
class StoragePolicy:
    """Pipeline and ring depths, and the SMEM held back from the operand rings."""

    max_stages: int
    min_stages: int
    # Bytes kept free for barriers and compiler scratch when sizing standalone GEMM rings.
    smem_headroom: int
    # TMEM accumulator buffers, most preferred first; the first that fits is used.
    acc_buffers: tuple[int, ...]
    # STREAM: GEMM1 ring stages, GEMM2 B ring stages, accumulator and hidden-tile depths, headroom.
    stream_stages1: tuple[int, ...]
    stream_stages2: tuple[int, ...]
    stream_acc1_depth: tuple[int, ...]
    stream_hidden_depth: tuple[int, ...]
    stream_min_b_slots: int
    stream_smem_headroom: int
    # SLAB: GEMM1 and GEMM2 ring stages, GEMM2 accumulator depths, headroom; pair SLAB likewise.
    slab_stages1: tuple[int, ...]
    slab_stages2: tuple[int, ...]
    slab_acc_buffers: tuple[int, ...]
    slab_smem_headroom: int
    pair_slab_stages1: tuple[int, ...]
    pair_slab_stages2: tuple[int, ...]
    pair_slab_smem_headroom: int
    # Row kernels: widest padded row kept resident, register elements per warp, chunked pipeline stages.
    row_resident_max_cols: int
    row_elems_per_warp: int
    row_stages: tuple[int, ...]

    def __post_init__(self) -> None:
        headrooms = ("smem_headroom", "stream_smem_headroom", "slab_smem_headroom", "pair_slab_smem_headroom")
        _non_negative(self, *headrooms)
        _positive(self, *(f.name for f in dataclasses.fields(self) if f.name not in headrooms))
        _require(self.min_stages <= self.max_stages, f"StoragePolicy: min_stages {self.min_stages} > max_stages "
                 f"{self.max_stages}")


class Mainloop(enum.Enum):
    """GEMM mainloop forms the core compiler implements."""

    TLX_OPS_COLLAB = "tlx_ops_collab"  # tlx.ops' per-tile roles under the composition layer's loop
    TLX_OPS = "tlx_ops"  # tlx.ops' static producer and MMA tasks, verbatim
    OWN = "own"  # the composition layer's re-emitted roles


@dataclasses.dataclass(frozen=True)
class MainloopChoice:
    mainloop: Mainloop
    num_ctas: int = 1
    producers: int = 1

    def __post_init__(self) -> None:
        _positive(self, "producers")
        _require(self.num_ctas in (1, 2), f"MainloopChoice.num_ctas must be 1 or 2, got {self.num_ctas}")


EPILOGUE_STORES = ("ring", "desc", "ptr")


@dataclasses.dataclass(frozen=True)
class SchedulingPolicy:
    """Placement and overlap choices of standalone GEMMs and row kernels."""

    # Mainloop forms of a standalone GEMM, most preferred first.
    mainloops: tuple[MainloopChoice, ...]
    group_m: tuple[int, ...]
    # Register caps per thread (0: the compiler default).
    maxnreg: tuple[int, ...]
    epilogue_store: tuple[str, ...]
    # Epilogue warps of a standalone GEMM, most preferred first.
    epilogue_warps: tuple[int, ...]
    # The scheduling choice split-K variants are derived from: (mainloop, epilogue store, maxnreg, GROUP_M).
    split_k_base: tuple[Mainloop, str, int, int]
    # Programmatic dependent launch: the default, and whether the search times the plan with it flipped.
    pdl: bool
    compare_pdl: bool
    # Row kernels: warps of the resident and the chunked placements.
    row_warps_resident: tuple[int, ...]
    row_warps_chunked: tuple[int, ...]
    # Realizations a row unit may take: "generated" (TorchTLX Next's row kernels) and/or "inductor". The first
    # is the default of every row unit the search does not tune; only the listed ones are ever used.
    row_realizations: tuple[str, ...]
    # Epilogue warps of block-scaled (MXFP8) GEMMs, whose epilogues are often the bound of memory-bound shapes.
    scaled_epilogue_warps: tuple[int, ...] = (4, 8)
    # Register accumulators: programs of one persistent kernel per SM (more warps for the epilogue's arithmetic).
    programs_per_sm: tuple[int, ...] = (1, )

    def __post_init__(self) -> None:
        _positive(self, "group_m", "row_warps_resident", "row_warps_chunked")
        _require(bool(self.mainloops), "SchedulingPolicy.mainloops is empty")
        _require(all(isinstance(r, int) and r >= 0 for r in self.maxnreg), f"maxnreg must be >= 0: {self.maxnreg!r}")
        _require(set(self.epilogue_store) <= set(EPILOGUE_STORES), f"epilogue_store must be in {EPILOGUE_STORES}")
        _require(
            bool(self.epilogue_warps) and set(self.epilogue_warps) <= {4, 8},
            f"epilogue_warps must be a non-empty subset of 4, 8: {self.epilogue_warps!r}")
        _require(
            bool(self.row_realizations) and set(self.row_realizations) <= {"generated", "inductor"},
            f"row_realizations must be a non-empty subset of generated, inductor: {self.row_realizations!r}")
        ml, store, nreg, group = self.split_k_base
        _require(
            isinstance(ml, Mainloop) and store in EPILOGUE_STORES and nreg >= 0 and group > 0,
            f"SchedulingPolicy.split_k_base is not a scheduling choice: {self.split_k_base!r}")


@dataclasses.dataclass(frozen=True)
class SearchPolicy:
    """Measurement budget and ranking parameters of the search."""

    # Options per unit combined by ``candidates`` (unmeasured enumeration) and measured by coordinate search.
    candidates_per_unit: int
    measured_per_unit: int
    sweeps: int
    # Benchmark repetition (ms per measurement) and rounds of the PDL comparison.
    bench_rep_ms: int
    pdl_rounds: int
    # After the sweeps, measure up to this many neighbors per unit (options one config axis away from the pick,
    # stages aside), moving to any that is faster; the estimate does not rank these axes. 0: off.
    refine_per_unit: int = 0

    def __post_init__(self) -> None:
        _positive(self, *(f.name for f in dataclasses.fields(self) if f.name != "refine_per_unit"))
        _require(self.refine_per_unit >= 0, f"SearchPolicy.refine_per_unit must be >= 0, got {self.refine_per_unit}")


@dataclasses.dataclass(frozen=True)
class CostModel:
    """Tunable parameters of the core's first-order cost estimate (``strategy.kstep_clk``, ``estimate_s``).

    These are estimates, not device facts: the SM count and the on-chip budgets come from the device
    (``lower.num_sms()`` and ``lower.device_limits()``, from the driver through ``tlx.hw.target``), and the
    estimate's formulas stay in the core.
    """

    clock_hz: float
    mma_flops_per_clk: float
    smem_bytes_per_clk: float
    l2_bytes_per_clk: float
    hbm_bytes_per_s: float
    launch_s: float
    # Instructions per clock one warp issues in a dependent arithmetic chain.
    warp_ipc: float = 0.25

    def __post_init__(self) -> None:
        for f in dataclasses.fields(self):
            v = getattr(self, f.name)
            _require(isinstance(v, (int, float)) and v > 0, f"CostModel.{f.name} must be > 0, got {v!r}")


@dataclasses.dataclass(frozen=True)
class RewriteRule:
    """A semantic rewrite the core implements, by id; enabled rules are tried in order.

    Whether a rule's numerics are acceptable is not configured here: a ``SAMPLED`` rule still needs the
    caller's ``allow_sampled_rewrites``.
    """

    id: str
    enabled: bool = True

    def __post_init__(self) -> None:
        _require(bool(self.id), "RewriteRule.id is empty")


# ---------------------------------------------------------------------------
# Composition recipes.


class Residency(enum.Enum):
    """How the consumer GEMM holds the intermediate it reads on chip."""

    # One slot per consumer reduction step: the producer streams tile by tile (STREAM's hidden tile).
    STREAMED = "streamed"
    # The consumer's whole reduction extent in one slot, read through a per-step view (SLAB's Z; a STREAM
    # program's hidden row block).
    RESIDENT = "resident"


@dataclasses.dataclass(frozen=True)
class RoleResources:
    num_warps: int
    # Register cap of the role (None: the compiler's default).
    num_regs: int | None = None

    def __post_init__(self) -> None:
        _positive(self, "num_warps")
        _require(self.num_regs is None or self.num_regs > 0, f"RoleResources.num_regs must be > 0: {self.num_regs}")


@dataclasses.dataclass(frozen=True)
class CompositionRecipe:
    """How components participate in a contraction-chain realization; the core derives the structure.

    ``mode`` and the Program's axes fix the binding (STREAM: producer n = consumer k, the intermediate is the
    consumer's A; SLAB: producer m = consumer k, it is the consumer's B) and the traversals (STREAM: the
    producer walks its bound-axis tiles, the consumer owns one tile of NT pieces; SLAB: the producer is one
    tile of row-group pieces, the consumer walks its m tiles). ``residency`` chooses the consumer's operand
    source over the same mechanisms; the core checks legality (partition, budgets, layouts) whatever the
    recipe says, and rejects a combination with no mechanism by name.
    """

    id: str
    mode: ChainMode
    residency: Residency
    # Mainloop pairs (producer, consumer), most preferred first. They bound the search, and the core rejects
    # an explicit Strategy that names this recipe with a pair outside them.
    mainloops: tuple[tuple[Mainloop, Mainloop], ...]
    # Register cap of the single-warp producer and MMA roles.
    gemm_role_regs: int
    # The role that turns the producer's accumulator into the consumer's operand.
    transform_role: RoleResources
    # CTAs per program: 2 runs both GEMMs as cta_group::2 MMAs on a CTA pair, which redistributes the
    # intermediate between its CTAs (SLAB only).
    ctas: int = 1

    def __post_init__(self) -> None:
        _require(bool(self.id), "CompositionRecipe.id is empty")
        _require(bool(self.mainloops), f"recipe {self.id}: mainloops is empty")
        _positive(self, "gemm_role_regs")
        _require(self.ctas in (1, 2), f"recipe {self.id}: ctas must be 1 or 2: {self.ctas}")


# ---------------------------------------------------------------------------
# The whole set.


@dataclasses.dataclass(frozen=True)
class RowDefaults:
    """Choices a row unit takes when its ``RowConfig`` leaves them automatic (mode "auto", zeros), and the H-split
    combine kernel's tile. Optimization defaults only: divisibility and budgets are checked by the core."""

    # Padded rows up to this width are one register tile per program ("resident"); wider rows are chunked.
    resident_max_cols: int
    # Resident rows per program, most preferred first; a candidate's rows x padded width stays within
    # ``resident_tile_elems`` (or one row), and the largest that leaves ``programs_per_sm`` programs per SM wins.
    resident_block_m: tuple[int, ...]
    resident_tile_elems: int
    programs_per_sm: int
    # Resident warps: one per this many elements of the tile, clamped to [min_warps, max_warps].
    elems_per_warp: int
    min_warps: int
    max_warps: int
    # Chunk widths of a chunked row, most preferred first (the widest that divides the row).
    chunk_widths: tuple[int, ...]
    # H-split combine tile (block_n is capped at the output width).
    combine_block_m: int
    combine_block_n: int

    def __post_init__(self) -> None:
        _positive(self, "resident_max_cols", "resident_block_m", "resident_tile_elems", "programs_per_sm",
                  "elems_per_warp", "min_warps", "max_warps", "chunk_widths", "combine_block_m", "combine_block_n")
        _require(self.min_warps <= self.max_warps, "RowDefaults: min_warps > max_warps")


@dataclasses.dataclass(frozen=True)
class Configs:
    """Every Config the compiler consults, one record per family; ``name`` is for reports only."""

    name: str
    tiling: TilingPolicy
    decomposition: DecompositionPolicy
    storage: StoragePolicy
    scheduling: SchedulingPolicy
    search: SearchPolicy
    cost: CostModel
    rewrites: tuple[RewriteRule, ...]
    recipes: tuple[CompositionRecipe, ...]
    row_defaults: RowDefaults

    def __post_init__(self) -> None:
        for ids, what in (([r.id for r in self.recipes], "recipe"), ([r.id for r in self.rewrites], "rewrite")):
            dup = sorted({i for i in ids if ids.count(i) > 1})
            _require(not dup, f"configs {self.name!r}: duplicate {what} ids {dup}")

    def identity(self) -> str:
        """A stable digest of the content (not of ``name``), for cache keys and reports."""
        return hashlib.sha256(repr(dataclasses.replace(self, name="")).encode()).hexdigest()[:16]

    def recipes_for(self, mode: ChainMode) -> list[CompositionRecipe]:
        """Recipes realizing ``mode``, in declared order."""
        return [r for r in self.recipes if r.mode is mode]

    def recipe(self, recipe_id: str) -> CompositionRecipe:
        found = [r for r in self.recipes if r.id == recipe_id]
        if not found:
            raise ValueError(f"configs {self.name!r} have no recipe {recipe_id!r}")
        return found[0]

    def summary(self) -> str:
        rules = [r.id for r in self.rewrites if r.enabled]
        return f"configs {self.name} ({self.identity()}): rewrites {rules}; recipes {[r.id for r in self.recipes]}"
