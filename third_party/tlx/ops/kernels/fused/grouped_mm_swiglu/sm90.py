"""M-grouped GEMM over row offsets with a fused SwiGLU epilogue, for sm90 (H100). BF16.

    h = a[rows of group g] @ b[g]                          [rows, 2F]
    act = bf16(bf16(silu(h[:, F:])) * h[:, :F])            [rows, F]

The GEMM is ``grouped_mm``'s warp-specialized kernel (``kernels/grouped_mm/sm90.py``); a tile computes up block ``j``
and gate block ``j`` as two accumulators and stores both and the activation from registers, so ``act`` costs no extra
pass over ``h``.
"""

import torch
from torch._subclasses.fake_tensor import FakeTensor

from ...grouped_mm.sm90 import EPI_SWIGLU, _launch


def grouped_mm_swiglu(a, b, offs):
    """Launch; inputs are validated by ``tlx.ops.grouped_mm_swiglu``."""
    rows, n = a.shape[0], b.shape[2]
    h = torch.empty(rows, n, device=a.device, dtype=a.dtype)
    act = torch.empty(rows, n // 2, device=a.device, dtype=a.dtype)
    if isinstance(a, FakeTensor) or rows == 0:
        return h, act
    _launch(a, b, offs, h, act, n=n, f=n // 2, trans_b=False, epi=EPI_SWIGLU)
    return h, act
