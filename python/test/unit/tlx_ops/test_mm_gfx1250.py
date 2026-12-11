"""Public BF16 ``tlx.ops.mm`` coverage for gfx1250."""

import subprocess
import sys

import pytest
import torch

from triton._internal_testing import is_hip_cdna5

requires_gfx1250 = pytest.mark.skipif(not is_hip_cdna5(), reason="Requires CDNA5")


def _operands(m, n, k, offset=0):
    a = torch.randn(m * k + offset, device="cuda", dtype=torch.bfloat16)[offset:].view(m, k)
    b = torch.randn(n * k + offset, device="cuda", dtype=torch.bfloat16)[offset:].view(n, k).T
    return a, b


def _check(out, a, b):
    reference = a.float() @ b.float()
    error = out.float() - reference
    assert torch.isfinite(out).all()
    assert error.square().mean().sqrt() <= 0.008 * reference.square().mean().sqrt()
    assert error.abs().max() <= 0.02 * reference.abs().max()


def test_mm_gfx1250_catalog():
    from triton.tlx.ops._catalog import CATALOG, InvalidInput, check_inputs

    specs = [s for s in CATALOG if (s.op, s.arch) == ("mm", "gfx1250")]
    assert len(specs) == 1
    spec = specs[0]
    assert spec.impl == "triton.tlx.ops.kernels.mm.gfx1250:mm"
    assert spec.dtypes == frozenset({"bfloat16"})
    assert not spec.supports_backward and not spec.enforces_invariance
    check_inputs(spec, dtype=torch.bfloat16)
    with pytest.raises(InvalidInput, match="does not support float16"):
        check_inputs(spec, dtype=torch.float16)


def test_mm_gfx1250_lazy_import():
    script = """
import sys
from triton.tlx.ops import mm
assert 'triton.tlx.ops.kernels.mm.gfx1250' not in sys.modules
"""
    subprocess.run([sys.executable, "-c", script], check=True)


@requires_gfx1250
@pytest.mark.parametrize("m,n,k", [(256, 256, 256), (129, 257, 256), (257, 513, 768), (512, 6144, 6144),
                                   (512, 6144, 18432), (512, 6144, 15360), (3600, 128, 6144)])
@torch.no_grad()
def test_mm_gfx1250_numerics_and_out(m, n, k):
    from triton.tlx.ops import mm

    a, b = _operands(m, n, k, offset=8)
    out = mm(a, b)
    assert out.shape == (m, n) and out.dtype == a.dtype and out.is_contiguous()
    _check(out, a, b)
    another = mm(a, b, b_static=True)
    assert another.data_ptr() != out.data_ptr()
    torch.testing.assert_close(out, another, atol=0, rtol=0)
    provided = torch.empty_like(out)
    assert mm(a, b, out=provided) is provided
    torch.testing.assert_close(out, provided, atol=0, rtol=0)


@requires_gfx1250
@pytest.mark.parametrize("m,n,k", [(257, 513, 512), (512, 6144, 6144)])
@torch.no_grad()
def test_mm_gfx1250_graph_replay(m, n, k):
    from triton.tlx.ops import mm

    a, b = _operands(m, n, k)
    mm(a, b)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        mm(a, b)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = mm(a, b)
    out.fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize()
    _check(out, a, b)
    a.mul_(0.5)
    b.mul_(0.5)
    graph.replay()
    torch.cuda.synchronize()
    _check(out, a, b)


@requires_gfx1250
@pytest.mark.parametrize("tail_rows", [1, 7, 16])
@pytest.mark.parametrize("block_n,block_k,stages", [(128, 128, 2), (128, 128, 3)])
@torch.no_grad()
def test_mm_gfx1250_small_tail_graph_and_bounds(tail_rows, block_n, block_k, stages):
    from triton.tlx.ops.kernels.mm.gfx1250 import _mm

    m, n, k = 256 + tail_rows, 513, 768
    a, b = _operands(m, n, k, offset=8)
    storage = torch.full((m * n + 16, ), float("nan"), device="cuda", dtype=a.dtype)
    out = storage[8:-8].view(m, n)
    baseline = _mm(a, b)

    def run():
        return _mm(a, b, out=out, split_tail=True, tail_block_n=block_n, tail_block_k=block_k, tail_num_stages=stages)

    assert run() is out
    _check(out, a, b)
    torch.testing.assert_close(out[:256], baseline[:256], atol=0, rtol=0)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    out.fill_(float("nan"))
    a.mul_(0.5)
    b.mul_(0.5)
    graph.replay()
    torch.cuda.synchronize()
    _check(out, a, b)
    assert torch.isnan(storage[:8]).all() and torch.isnan(storage[-8:]).all()


@requires_gfx1250
@torch.no_grad()
def test_mm_gfx1250_rejects_unsupported_inputs():
    from triton.tlx.ops import BitwiseInvarianceSpec, InvalidInput, Space, UnsupportedOp, mm

    a, b = _operands(256, 256, 256)
    with pytest.raises(InvalidInput, match="column-major B"):
        mm(a, b.contiguous())
    with pytest.raises(InvalidInput, match="divisible by 256"):
        mm(*_operands(256, 256, 384))
    with pytest.raises(InvalidInput, match="16-byte aligned"):
        mm(*_operands(256, 256, 256, offset=1))
    with pytest.raises(InvalidInput, match="out must be"):
        mm(a, b, out=torch.empty((256, 257), device=a.device, dtype=a.dtype))
    with pytest.raises(InvalidInput, match="share storage"):
        mm(a, b, out=a)
    with pytest.raises(InvalidInput, match="does not provide space"):
        mm(a, b, space="full")
    with pytest.raises(UnsupportedOp, match="bitwise"):
        mm(a, b, space=Space("heuristic", invariance=BitwiseInvarianceSpec.all()))


@requires_gfx1250
def test_mm_gfx1250_backward_policy():
    from triton.tlx.ops import UnsupportedBackward, mm

    a, b = _operands(256, 256, 256)
    a.requires_grad_(True)
    with pytest.raises(UnsupportedBackward, match="does not support backward"):
        mm(a, b)
    with torch.no_grad():
        _check(mm(a, b), a, b)


@pytest.mark.parametrize("m,n,bm,processors,expected", [
    (4112, 55296, 256, 256, True),
    (3600, 36864, 256, 256, True),
    (4112, 6144, 256, 256, False),
    (3600, 6144, 256, 256, False),
    (3600, 128, 128, 256, False),
    (512, 36864, 256, 256, False),
    (257, 256, 256, 1, True),
    (257, 256, 256, 256, False),
    (273, 55296, 256, 256, False),
    (16, 55296, 256, 256, False),
])
def test_mm_gfx1250_tail_round_eligibility(m, n, bm, processors, expected):
    from triton.tlx.ops.kernels.mm.gfx1250 import _tail_reduces_rounds
    assert _tail_reduces_rounds(m, n, bm, processors) is expected


@requires_gfx1250
@pytest.mark.parametrize("m,n,k", [(256, 25600, 768), (769, 33025, 768)])
@torch.no_grad()
def test_mm_gfx1250_streamk_boundary_reduction(m, n, k):
    """Exercise workers spanning tiles, partial N, full rounds and a row tail."""
    from triton.tlx.ops.kernels.mm.gfx1250 import _mm

    a, b = _operands(m, n, k, offset=8)
    storage = torch.full((m * n + 16, ), float("nan"), device=a.device, dtype=a.dtype)
    out = storage[8:-8].view(m, n)

    def run():
        return _mm(a, b, out=out, split_tail="round_reduction", stream_k=True)

    assert run() is out
    _check(out, a, b)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    a.mul_(0.5)
    b.mul_(0.5)
    out.fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize()
    _check(out, a, b)
    assert torch.isnan(storage[:8]).all() and torch.isnan(storage[-8:]).all()
