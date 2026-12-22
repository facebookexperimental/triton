"""L1 correctness for ``tlx.ops.grouped_mm_swiglu`` on Hopper: bitwise against ``torch._grouped_mm`` and the SwiGLU
of its rounded output. Forward only."""

import pytest
import torch
from triton._internal_testing import is_hopper

pytestmark = pytest.mark.skipif(not is_hopper(), reason="tlx.ops.grouped_mm_swiglu on sm90 requires Hopper")


def _operands(sizes, k, f, extra_rows=0, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    a = torch.randn(sum(sizes) + extra_rows, k, device="cuda", generator=g).bfloat16()
    b = (torch.randn(len(sizes), k, 2 * f, device="cuda", generator=g) * k**-0.5).bfloat16()
    return a, b, torch.tensor(sizes, device="cuda").cumsum(0).to(torch.int32)


def _assert_bitwise(got, ref, offs):
    end = int(offs[-1])
    for g, r in zip(got, ref):
        assert g.shape == r.shape and g.dtype == r.dtype
        assert torch.equal(g[:end], r[:end])


def _shape_cases():
    from triton.tlx.ops.kernels.fused.grouped_mm_swiglu._shapes import CORRECTNESS_SHAPES, label
    return [pytest.param(shape, id=label(*shape)) for shape in CORRECTNESS_SHAPES]


@pytest.mark.parametrize("shape", _shape_cases())
def test_grouped_mm_swiglu_matches_reference_bitwise(shape):
    from triton.tlx.ops import grouped_mm_swiglu
    from triton.tlx.ops.kernels.fused.grouped_mm_swiglu._shapes import inputs, reference
    a, b, offs = inputs(*shape[:-1], torch.bfloat16)
    _assert_bitwise(grouped_mm_swiglu(a, b, offs), reference(a, b, offs), offs)


@pytest.mark.parametrize(
    "sizes, k, f, extra_rows",
    [([0, 0, 5, 0], 128, 128, 0), ([127, 1, 129, 256, 0, 64, 63, 1000], 512, 256, 0), ([3000], 1024, 384, 0),
     ([700, 0, 333], 256, 192, 0),  # 128-wide tiles of 64 up and 64 gate columns
     ([2000, 5, 900], 512, 512, 0),  # 128-wide tiles: N of 1024 and more
     ([100, 300, 0, 50], 256, 128, 77),  # rows past offs[-1] are not written
     ],
)
def test_grouped_mm_swiglu_group_sizes(sizes, k, f, extra_rows):
    from triton.tlx.ops import grouped_mm_swiglu
    from triton.tlx.ops.kernels.fused.grouped_mm_swiglu._shapes import reference
    a, b, offs = _operands(sizes, k, f, extra_rows)
    _assert_bitwise(grouped_mm_swiglu(a, b, offs), reference(a, b, offs), offs)


def test_grouped_mm_swiglu_large_gates():
    """Gates far into both tails, where exp(-gate) overflows or vanishes."""
    from triton.tlx.ops import grouped_mm_swiglu
    from triton.tlx.ops.kernels.fused.grouped_mm_swiglu._shapes import reference
    a, b, offs = _operands([700, 300], 256, 128)
    b = b * 40
    _assert_bitwise(grouped_mm_swiglu(a, b, offs), reference(a, b, offs), offs)


def test_grouped_mm_swiglu_zero_rows():
    from triton.tlx.ops import grouped_mm_swiglu
    a, b, offs = _operands([0], 128, 128)
    h, act = grouped_mm_swiglu(a, b, offs)
    assert h.shape == (0, 256) and act.shape == (0, 128)


def test_grouped_mm_swiglu_rejects_invalid_inputs():
    from triton.tlx.ops import InvalidInput, grouped_mm_swiglu
    a, b, offs = _operands([64, 64], 128, 128)
    with pytest.raises(InvalidInput):  # transposed b: the epilogue reads up and gate blocks of a row-major b
        grouped_mm_swiglu(a, b.transpose(-2, -1).contiguous().transpose(-2, -1), offs)
    with pytest.raises(InvalidInput):  # F not a multiple of 64
        grouped_mm_swiglu(a, b[:, :, :96].contiguous(), offs)
    with pytest.raises(InvalidInput):
        grouped_mm_swiglu(a.half(), b.half(), offs)
    with pytest.raises(InvalidInput):
        grouped_mm_swiglu(a, b, offs.long())


def test_grouped_mm_swiglu_has_no_backward():
    from triton.tlx.ops import UnsupportedBackward, grouped_mm_swiglu
    a, b, offs = _operands([64, 64], 128, 128)
    with pytest.raises(UnsupportedBackward):
        grouped_mm_swiglu(a, b.requires_grad_(), offs)
