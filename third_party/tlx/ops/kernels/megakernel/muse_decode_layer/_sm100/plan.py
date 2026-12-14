"""Model dimensions and the per-width stage plan of the ``muse_decode_layer`` kernel.

``DIMS`` holds every model dimension the kernel is specialized for (one TP4 rank of a Muse Spark Open decode layer);
the kernel modules derive their constants from it. ``plan_for(arch, world, rows)`` returns the frozen ``LayerPlan`` of
one decode width: the choices that differ between widths (attention splits and path, which exchanges carry partial
sums). The table holds the fastest choice of each width on B200; every entry is validated, and ``protocol_digest``
hashes the table together with the kernel source, so that ranks can check at workspace creation that they run the same
cross-rank protocol.
"""

from __future__ import annotations

import dataclasses
import hashlib
from typing import NamedTuple


class ModelDims(NamedTuple):
    """Dimensions of one rank of a Muse Spark Open decode layer at tensor parallelism ``world``."""
    hidden: int = 8192  # residual stream width H
    q_heads: int = 32  # query heads of one rank
    kv_heads: int = 4  # KV heads of one rank
    head_dim: int = 64
    pooled: int = 4096  # width of the pooled row the experts read (pooler output, unpooler input)
    experts: int = 256
    top_k: int = 8
    expert_inter: int = 1024  # intermediate columns of each expert held by one rank (expert TP)
    world: int = 4
    page: int = 64  # KV-cache page (tokens)
    window: int = 2048  # sliding-window layers
    max_rows: int = 8  # decode rows per launch

    @property
    def q_width(self):
        return self.q_heads * self.head_dim

    @property
    def gate_offset(self):
        """First column of the output gate in the fused qkv + gate projection."""
        return self.q_width + 2 * self.kv_heads * self.head_dim

    @property
    def qkv_rows(self):
        """Rows of one rank's fused q, k, v and gate projection."""
        return self.gate_offset + self.q_width

    @property
    def pool_rows(self):
        """Pooler output rows of one rank."""
        return self.pooled // self.world

    @property
    def unpool_rows(self):
        """Unpooler output rows of one rank."""
        return self.hidden // self.world


DIMS = ModelDims()

# Split-KV splits per (row, KV head) are a power of two up to ATT_SPLITS (the scratch is sized for it).
ATT_SPLITS = 32
WIDTHS = (1, 2, 4, 8)


@dataclasses.dataclass(frozen=True)
class LayerPlan:
    """Stage choices of one decode width (``rows``); one entry per (arch, world, rows) in ``_PLANS``.

    ``att_splits``: split-KV splits per (row, KV head), the same for sliding and full layers. ``tc_attention``:
    attention on tcgen05 tiles (else the register path). ``pool_push``: the last pooler K-part of each tile sums the
    partials and pushes the pooled words itself (else per-task flags and a push by the quant row). ``ffn_partial_sums``:
    the last unpooler K-part of each tile pushes the tile and the FFN boundary's partial sums of squares (else the
    boundary chunks sum, push and exchange their sums). ``expert_ws``: warp-specialized expert phase (a TMA warp and an
    MMA warp next to the 8 compute warps)."""
    arch: str
    world: int
    rows: int
    att_splits: int
    tc_attention: bool
    pool_push: bool
    ffn_partial_sums: bool
    expert_ws: bool

    def __post_init__(self):
        if self.arch != "sm100":
            raise ValueError(f"muse_decode_layer: no plan for arch {self.arch!r}")
        if self.world != DIMS.world:
            raise ValueError(f"muse_decode_layer: world {self.world} != {DIMS.world}")
        if self.rows not in WIDTHS:
            raise ValueError(f"muse_decode_layer: rows {self.rows} not in {WIDTHS}")
        s = self.att_splits
        if not (1 <= s <= ATT_SPLITS and s & (s - 1) == 0):
            raise ValueError(f"muse_decode_layer: att_splits {s} must be a power of two <= {ATT_SPLITS}")
        # tcgen05 attention holds a sliding split's pages in at most 5 tiles of 128 keys.
        if self.tc_attention and (self.rows < 2 or (DIMS.window // DIMS.page + s) // s > 9):
            raise ValueError(f"muse_decode_layer: tcgen05 attention needs rows >= 2 and att_splits >= 4 ({self})")
        if self.expert_ws and self.rows < 2:
            raise ValueError("muse_decode_layer: the warp-specialized expert phase needs rows >= 2")

    def constexprs(self):
        """The kernel's constexpr arguments for this plan."""
        return dict(SPL=self.att_splits, USE_ATC=self.tc_attention, PX2_ON=self.pool_push, B2X_ON=self.ffn_partial_sums,
                    XWS_ON=self.expert_ws)


_PLANS = {
    ("sm100", 4, 1):
    LayerPlan("sm100", 4, 1, att_splits=32, tc_attention=False, pool_push=True, ffn_partial_sums=True, expert_ws=False),
    ("sm100", 4, 2):
    LayerPlan("sm100", 4, 2, att_splits=16, tc_attention=True, pool_push=True, ffn_partial_sums=True, expert_ws=True),
    ("sm100", 4, 4):
    LayerPlan("sm100", 4, 4, att_splits=8, tc_attention=True, pool_push=False, ffn_partial_sums=True, expert_ws=True),
    ("sm100", 4, 8):
    LayerPlan("sm100", 4, 8, att_splits=4, tc_attention=True, pool_push=False, ffn_partial_sums=False, expert_ws=True),
}


def plan_for(arch, world, rows):
    """The ``LayerPlan`` of ``rows`` decode rows on ``arch`` with ``world`` ranks; raises ``ValueError`` if none."""
    plan = _PLANS.get((arch, world, rows))
    if plan is None:
        raise ValueError(f"muse_decode_layer: no plan for arch {arch!r}, world {world}, rows {rows} "
                         f"(supported: {sorted(_PLANS)})")
    return plan


def protocol_digest(arch, world, extra=()):
    """Hash of everything that decides which words the ranks exchange: the model dimensions, the plans of every width,
    and ``extra`` (the caller adds the kernel's source key and its plane layout)."""
    h = hashlib.sha256()
    h.update(repr(tuple(DIMS)).encode())
    for rows in WIDTHS:
        h.update(repr(dataclasses.astuple(plan_for(arch, world, rows))).encode())
    for e in extra:
        h.update(repr(e).encode())
    return h.hexdigest()
