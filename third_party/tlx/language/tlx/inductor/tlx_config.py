"""TLX configuration sub-knobs.

The primary enable/mode knob (``tlx_mode`` / ``TORCHINDUCTOR_TLX_MODE``) is an
OSS-visible Inductor config option (``torch._inductor.config.triton.tlx_mode``).
The knobs below stay here in the FB Triton fork alongside the TLX templates.
"""

import os
from contextlib import contextmanager
from typing import Generator

# Use shape-based heuristic rules to pick a single GEMM config.
# When False, falls back to iterating base configs from mm_configs.
use_heuristic_config: bool = (os.environ.get("TORCHINDUCTOR_TLX_USE_HEURISTIC_CONFIG", "1") == "1")

# Use TMA (asynchronous descriptor) stores for the GEMM epilogue.
# Matches upstream TLX behavior; the tl.store path is incompatible with
# NUM_CTAS=2 (MultiCTAReduction pass can't distribute direct stores across CTAs).
tma_epilogue_store: bool = (os.environ.get("TORCHINDUCTOR_TLX_TMA_EPILOGUE_STORE", "1") == "1")

# When True, yield both TMA_EPILOGUE_STORE=0 and TMA_EPILOGUE_STORE=1 variants
# so autotuning can pick the faster path. When False, always prefer TMA=1 if it
# fits in SMEM and fall back to TMA=0 otherwise (single variant, no autotuning).
autotune_tma_epilogue_store: bool = (os.environ.get("TORCHINDUCTOR_TLX_AUTOTUNE_TMA_EPILOGUE_STORE", "0") == "1")

# In "allow" mode, minimum speedup TLX must achieve over the best extern
# kernel (cublas) to be selected. Below this threshold, the extern kernel wins.
# Autotune times each candidate alone at one sample shape; on the H100 OneFeed
# merge net, TLX GEMMs that won it by under 10% ran 1.15-1.25x slower than
# cuBLAS in serving.
allow_min_speedup: float = float(os.environ.get("TORCHINDUCTOR_TLX_ALLOW_MIN_SPEEDUP", "1.1"))

# Lower eligible SDPA flash-attention calls (see sdpa_to_flex.eligible) through the
# flex-attention lowering so flex templates can serve SDPA callers. Read at forward
# compile and again at the lazy backward compile, so set it process-wide (env var):
# toggling it around a compile call pairs a flex forward with an FA2 backward.
sdpa_to_flex: bool = os.environ.get("TORCHINDUCTOR_TLX_SDPA_TO_FLEX", "0") == "1"

# Lower eligible (K, 1) convolutions to GEMMs and fused pointwise ops (see
# conv1d_to_mm). Read at forward and backward compile, so set it process-wide.
conv1d_to_mm: bool = os.environ.get("TORCHINDUCTOR_TLX_CONV1D_TO_MM", "1") == "1"

# On sm90, fuse a decomposed LayerNorm backward, its gradient add tree and the
# dgrads in it into one TLX template kernel (see layernorm_bwd._plan). Only under tlx_mode.
layernorm_bwd: bool = os.environ.get("TORCHINDUCTOR_TLX_LAYERNORM_BWD", "1") == "1"

# On sm90, run regions that match a pinned TorchTLX Next plan on it (see next_regions). Only under tlx_mode.
next_regions: bool = os.environ.get("TORCHINDUCTOR_TLX_NEXT_REGIONS", "0") == "1"

# Hand every region of the post-grad graph that TorchTLX Next models to it, collectives included, and keep its plan where
# it beats Inductor's code (see next_autofuse). Only under tlx_mode; the first call of a region searches.
next_autofuse: bool = os.environ.get("TORCHINDUCTOR_TLX_NEXT_AUTOFUSE", "0") == "1"

# Lower causal and sliding-window attention to tlx.ops where that kernel is faster (see next_attention). Only under
# tlx_mode.
next_attention: bool = os.environ.get("TORCHINDUCTOR_TLX_NEXT_ATTENTION", "0") == "1"

# With next_autofuse: when the rows of a tensor-parallel residual stream follow from all-reduces, keep each row on one
# rank and gather only what needs all rows (see next_autofuse.shard_rows).
# All ranks must use the same graph and equal row operands on every call. Check fingerprints once per graph text and group.
next_shard_rows: bool = os.environ.get("TORCHINDUCTOR_TLX_NEXT_SHARD_ROWS", "0") == "1"

# With next_shard_rows: check in every call (slow; for debugging).
next_check_ranks: bool = os.environ.get("TORCHINDUCTOR_TLX_NEXT_CHECK_RANKS", "0") == "1"

# Rewrite cat([gelu(h_i)]) as gelu(cat([h_i])) so a stacked bmm operand runs one GELU
# per element (see stacked_gelu). Only under tlx_mode.
stacked_gelu: bool = os.environ.get("TORCHINDUCTOR_TLX_STACKED_GELU", "1") == "1"

# Lower batch-1 baddbmm to addmm (see baddbmm_to_addmm) so GEMM templates and their
# epilogue fusion serve batched-linear modules with one group.
baddbmm_to_addmm: bool = os.environ.get("TORCHINDUCTOR_TLX_BADDBMM_TO_ADDMM", "1") == "1"

# Extends the persistent threshold of gfx942 INNER reductions under tlx_mode
# (one pass over the row instead of two or three). Set to 0 to opt out.
gfx942_persistent_inner_reductions: bool = (
    os.environ.get("TORCHINDUCTOR_TLX_GFX942_PERSISTENT_INNER_REDUCTIONS", "1") == "1"
)

@contextmanager
def patch(**kwargs: object) -> Generator[None, None, None]:
    """Context manager to temporarily override TLX config values."""
    import sys

    _self = sys.modules[__name__]

    saved = {k: getattr(_self, k) for k in kwargs}
    try:
        for k, v in kwargs.items():
            setattr(_self, k, v)
        yield
    finally:
        for k, v in saved.items():
            setattr(_self, k, v)
