"""sm100 smoke coverage for the GDPA tutorial kernel.

The tutorial has no torch reference for its jagged data, so this covers launch,
output dtype and finiteness on the kernel's validated configuration; numeric
coverage is gfx950-only today (``test_gdpa_gfx950``).
"""

import importlib

import pytest
import torch

from triton._internal_testing import is_blackwell
# Dashed module name, so it can only be imported by name.
get_tlx_gdpa_fn = importlib.import_module("triton.language.extra.tlx.tutorials.blackwell-gdpa").get_tlx_gdpa_fn

pytestmark = pytest.mark.skipif(not is_blackwell(), reason="Requires sm100")


def test_gdpa_sm100_forward_smoke():
    config = {
        "B": 16,
        "max_M": 256,
        "D": 512,
        "H": 4,
        "dense_q_len": 192,
        "sparsity": 1.0,
        "dense_q": False,
        "dff": None,
        "bias": False,
        "dtype": torch.bfloat16,
        "window_size": None,
        "broadcast_q": False,
        "activation": "fast_gelu",
    }
    out = get_tlx_gdpa_fn(config)()
    assert out.dtype == torch.bfloat16
    assert torch.isfinite(out.float()).all()
