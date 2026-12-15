"""gfx950 correctness coverage for the GDPA tutorial kernel.

Ported from the former tutorial suite's ``test_amd_gfx950_gdpa`` case.
"""

import pytest
import torch

from triton._internal_testing import is_hip_cdna4
from triton.language.extra.tlx.tutorials.gfx950_gdpa import (
    gdpa as _gdpa,
    gdpa_ref as _gdpa_ref,
    generate_gdpa_data as _generate_gdpa_data,
    gelu_approx_error as _gelu_approx_error,
)

pytestmark = pytest.mark.skipif(not is_hip_cdna4(), reason="Requires gfx950")

# Pinned instead of sweeping the shipped config space once per distinct shape.
GDPA_CONFIG = {
    "BLOCK_M": 128,
    "BLOCK_N": 64,
    "NUM_BUFFERS": 2,
    "matrix_instr_nonkdim": 16,
    "waves_per_eu": 0,
    "num_stages": 1,
    "num_warps": 4,
}


@pytest.mark.parametrize(
    "B,max_M,H,dff,sparsity,seq_len_mode",
    [(8, 500, 4, 256, 0.68, "uniform")],
    ids=["uniform"],
)
def test_gdpa_gfx950_forward(B, max_M, H, dff, sparsity, seq_len_mode):
    """GDPA forward: jagged Q x dense KV, out = gelu(q @ k.T) @ v per sequence."""
    D = H * 64
    data = _generate_gdpa_data(
        B,
        max_M,
        D,
        H,
        dff,
        sparsity=sparsity,
        dtype=torch.bfloat16,
        device="cuda",
        seed=42,
        seq_len_mode=seq_len_mode,
    )
    q, k, v, q_offsets = data["q"], data["k"], data["v"], data["q_offsets"]

    ref = _gdpa_ref(q, k, v, q_offsets, dff, qk_scale=1.0)
    out = _gdpa(q, k, v, q_offsets, dff, qk_scale=1.0, config=GDPA_CONFIG)

    assert out.shape == q.shape and out.dtype == q.dtype
    diff = (out.float() - ref.float()).abs()
    rel_l2 = (diff.norm() / ref.float().norm().clamp_min(1e-6)).item()
    if rel_l2 >= 1e-2:
        floor = _gelu_approx_error(q, k, v, q_offsets, dff, qk_scale=1.0)
        pytest.fail(
            f"GDPA rel_l2={rel_l2:.4e} exceeds 1e-2; "
            f"gelu-approximation floor is rel_l2={floor['rel_l2']:.4e} "
            f"(max_abs={floor['max_abs']:.4e}) -- a result near the floor "
            f"means the approximation, not the kernel", )
