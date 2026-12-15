"""Scale-layout assignment and packing shared by the MXFP8/MXFP6 benches.

``bench_mm_mxfp6.py`` mirrors ``bench_mm_mxfp.py`` case for case; keeping the
layout rule and both packers here means the mirror cannot drift in either.
The shapes themselves already come from ``mm_mxfp/_shapes.py``, the canonical
copy both ops' suites read.
"""

from __future__ import annotations

import torch

from triton._internal_testing import swizzle_scale_to_5d
from triton.tlx.ops.kernels.mm_mxfp._shapes import MODEL_LINEAR_PRESHUFFLE_REPEATS, MODEL_LINEAR_SHAPES

SCALE_LAYOUTS = ("natural", "cublas_blocked")
MODEL_LINEAR_SHAPE_SET = frozenset(MODEL_LINEAR_SHAPES)


def scale_layouts(shape: tuple[int, int, int]) -> tuple[str, ...]:
    if shape in MODEL_LINEAR_PRESHUFFLE_REPEATS:
        return ("mfma_preshuffled", )
    if shape in MODEL_LINEAR_SHAPE_SET:
        return ("cublas_blocked", )
    return SCALE_LAYOUTS


def blocked_scale(scale_bytes: torch.Tensor, rows: int, k: int) -> torch.Tensor:
    padded = torch.nn.functional.pad(scale_bytes, (0, 0, 0, -rows % 128), value=127)
    return swizzle_scale_to_5d(padded[None], (rows + 127) // 128, k // 128).view(torch.float8_e8m0fnu)


def mfma_preshuffled_scale(scale_bytes: torch.Tensor, repeat: int) -> torch.Tensor:
    rows, groups = scale_bytes.shape
    logical_row_chunk = repeat * 32
    physical_row_chunk = ((repeat + 1) // 2) * 64
    padded_rows = (rows + logical_row_chunk - 1) // logical_row_chunk * physical_row_chunk
    padded = torch.full((padded_rows, groups), 127, dtype=torch.uint8, device=scale_bytes.device)
    logical_rows = torch.arange(rows, device=scale_bytes.device)
    physical_rows = logical_rows // logical_row_chunk * physical_row_chunk + logical_rows % logical_row_chunk
    padded[physical_rows] = scale_bytes
    return (padded.view(padded_rows // 64, 2, 32, groups // 4, 2, 2).permute(0, 3, 5, 2, 4,
                                                                             1).contiguous().view(torch.float8_e8m0fnu))
