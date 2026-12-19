"""L1 correctness for ``tlx.ops.grouped_mm`` on Hopper: bitwise against ``torch._grouped_mm``. Forward only."""

import contextlib

import pytest
import torch
from triton._internal_testing import is_hopper

pytestmark = pytest.mark.skipif(not is_hopper(), reason="tlx.ops.grouped_mm on sm90 requires Hopper")

# torch runs bf16 grouped GEMMs on CUTLASS, or on cuBLASLt where this torch has the switch and it is set.
BACKENDS = ["cutlass"] + (["cublaslt"] if hasattr(torch.backends.cuda.matmul, "prefer_cublaslt_grouped_gemm") else [])


@contextlib.contextmanager
def _torch_backend(name):
    matmul = torch.backends.cuda.matmul
    if not hasattr(matmul, "prefer_cublaslt_grouped_gemm"):
        yield
        return
    old = matmul.prefer_cublaslt_grouped_gemm
    matmul.prefer_cublaslt_grouped_gemm = name == "cublaslt"
    try:
        yield
    finally:
        matmul.prefer_cublaslt_grouped_gemm = old


def _operands(sizes, k, n, b_layout, extra_rows=0, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    rows = sum(sizes) + extra_rows
    a = torch.randn(rows, k, device="cuda", generator=g).bfloat16()
    shape = (len(sizes), k, n) if b_layout == "kn" else (len(sizes), n, k)
    b = (torch.randn(shape, device="cuda", generator=g) * k**-0.5).bfloat16()
    if b_layout == "nk":
        b = b.transpose(-2, -1)
    offs = torch.tensor(sizes, device="cuda").cumsum(0).to(torch.int32)
    return a, b, offs


def _assert_bitwise(out, ref, offs):
    end = int(offs[-1])
    assert out.shape == ref.shape and out.dtype == ref.dtype
    assert torch.equal(out[:end], ref[:end])


def _shape_cases():
    from triton.tlx.ops.kernels.grouped_mm._shapes import CORRECTNESS_SHAPES, label
    return [pytest.param(shape, id=label(*shape)) for shape in CORRECTNESS_SHAPES]


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("shape", _shape_cases())
def test_grouped_mm_matches_torch_bitwise(shape, backend):
    from triton.tlx.ops import grouped_mm
    from triton.tlx.ops.kernels.grouped_mm._shapes import inputs, reference
    a, b, offs = inputs(*shape[:-1], torch.bfloat16)
    with _torch_backend(backend):
        ref = reference(a, b, offs)
    _assert_bitwise(grouped_mm(a, b, offs), ref, offs)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("b_layout", ["kn", "nk"])
@pytest.mark.parametrize(
    "sizes, k, n, extra_rows",
    [([0, 0, 5, 0], 128, 256, 0),  # empty groups, and a group shorter than a tile
     ([1] * 8, 128, 256, 0), ([127, 1, 129, 256, 0, 64, 63, 1000], 512, 512, 0),  # group ends anywhere inside a tile
     ([3000], 1024, 768, 0),  # one group
     ([700, 0, 333], 256, 384, 0),  # 128-wide tiles: N not a multiple of 256
     ([2000, 5, 900], 512, 2048, 0),  # 128-wide tiles: N of 1024 and more
     ([100, 300, 0, 50], 256, 512, 77),  # rows past offs[-1] are not written
     ],
)
def test_grouped_mm_group_sizes(sizes, k, n, extra_rows, b_layout, backend):
    from triton.tlx.ops import grouped_mm
    a, b, offs = _operands(sizes, k, n, b_layout, extra_rows)
    with _torch_backend(backend):
        ref = torch._grouped_mm(a, b, offs=offs)
    _assert_bitwise(grouped_mm(a, b, offs), ref, offs)


def test_grouped_mm_many_groups():
    """1000 groups (the op takes up to 1024; torch._grouped_mm, the reference, takes fewer)."""
    from triton.tlx.ops import grouped_mm
    sizes = [(i * 37) % 97 for i in range(1000)]
    a, b, offs = _operands(sizes, 128, 256, "kn")
    _assert_bitwise(grouped_mm(a, b, offs), torch._grouped_mm(a, b, offs=offs), offs)


def test_grouped_mm_zero_rows():
    from triton.tlx.ops import grouped_mm
    a, b, offs = _operands([0, 0], 128, 256, "kn")
    assert grouped_mm(a, b, offs).shape == (0, 256)


def test_grouped_mm_is_deterministic():
    from triton.tlx.ops import grouped_mm
    a, b, offs = _operands([500, 0, 4000, 37, 1200], 512, 1024, "kn")
    first = grouped_mm(a, b, offs)
    assert all(torch.equal(first, grouped_mm(a, b, offs)) for _ in range(3))


def test_grouped_mm_rejects_invalid_inputs():
    from triton.tlx.ops import InvalidInput, grouped_mm
    a, b, offs = _operands([64, 64], 128, 256, "kn")
    with pytest.raises(InvalidInput):  # K not a multiple of 64
        grouped_mm(a[:, :96].contiguous(), b[:, :96].contiguous(), offs)
    with pytest.raises(InvalidInput):  # a single K chunk
        grouped_mm(a[:, :64].contiguous(), b[:, :64].contiguous(), offs)
    with pytest.raises(InvalidInput):  # N not a multiple of 128
        grouped_mm(a, b[:, :, :192].contiguous(), offs)
    with pytest.raises(InvalidInput):
        grouped_mm(a.half(), b.half(), offs)
    with pytest.raises(InvalidInput):
        grouped_mm(a, b, offs.long())
    with pytest.raises(InvalidInput):  # a not row-major
        grouped_mm(a.t().contiguous().t(), b, offs)
    with pytest.raises(InvalidInput):  # b neither layout
        grouped_mm(a, torch.empty(2, 128, 512, device="cuda", dtype=torch.bfloat16)[:, :, ::2], offs)
    with pytest.raises(InvalidInput):  # one offset per group
        grouped_mm(a, b, offs[:1])


def test_grouped_mm_rejects_misaligned_b():
    """TMA reads b, so data that does not start on a 16-byte boundary is rejected."""
    from triton.tlx.ops import InvalidInput, grouped_mm
    a, b, offs = _operands([64, 64], 128, 256, "kn")
    shifted = torch.empty(b.numel() + 1, device="cuda", dtype=torch.bfloat16)[1:].view(b.shape)
    shifted.copy_(b)
    with pytest.raises(InvalidInput):
        grouped_mm(a, shifted, offs)


def test_grouped_mm_has_no_backward():
    from triton.tlx.ops import UnsupportedBackward, grouped_mm
    a, b, offs = _operands([64, 64], 128, 256, "kn")
    with pytest.raises(UnsupportedBackward):
        grouped_mm(a.requires_grad_(), b, offs)
    with torch.no_grad():
        grouped_mm(a, b, offs)


def test_grouped_mm_fake_output_matches_real():
    from torch._subclasses.fake_tensor import FakeTensorMode
    from triton.tlx.ops.kernels.grouped_mm.sm90 import grouped_mm
    a, b, offs = _operands([100, 28], 128, 256, "nk")
    real = grouped_mm(a, b, offs)
    with FakeTensorMode() as mode:
        fake = grouped_mm(*(mode.from_tensor(t) for t in (a, b, offs)))
    assert fake.shape == real.shape and fake.stride() == real.stride() and fake.dtype == real.dtype
