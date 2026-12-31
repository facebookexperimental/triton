"""gfx1250 correctness coverage for ``tlx.ops.mm`` (decode widths, M <= 64)."""

import pytest
import torch
import triton
from triton._internal_testing import is_hip_cdna5
from triton.tlx import ops as tlx_ops
from triton.tlx.ops import InvalidInput
from triton.tlx.ops.kernels.mm._shapes import FOCUS, label

from mm_test_utils import REL_PRECISION, run_mm_case

requires_gfx1250 = pytest.mark.skipif(not is_hip_cdna5(), reason="Requires gfx1250")

ARCH = "gfx1250"


def _gfx1250():
    from triton.tlx.ops.kernels.mm import gfx1250

    return gfx1250


def _operands(M, N, K, pad=0, seed=0):
    """BF16 a [M, K] row-major and b = w.T for a row-major w [N, K]; `pad` widens both leading dimensions."""
    torch.manual_seed(seed)
    a = torch.randn((M, K + pad), device="cuda", dtype=torch.bfloat16)[:, :K]
    w = torch.randn((N, K + pad), device="cuda", dtype=torch.bfloat16)[:, :K]
    return a, w.T


def _check(out, a, b):
    ref = torch.matmul(a.float(), b.float())
    precision = REL_PRECISION[torch.bfloat16]
    torch.testing.assert_close(out.float(), ref, atol=precision * ref.abs().max().item(), rtol=precision)


def test_table_plans_are_launchable():
    gfx1250 = _gfx1250()
    for (N, K), rows in gfx1250._TABLE.items():
        assert [m for m, _ in rows] == list(gfx1250._M_BUCKETS)
        for max_m, plan in rows:
            assert plan.BM >= max_m and plan.BM % (16 * plan.WM) == 0 and plan.BN % (16 * plan.WN) == 0
            assert K % (plan.SK * plan.BK) == 0
            assert plan.VEC in (0, 1, 8)
            assert not plan.FUSED or (plan.ADV and plan.WM * plan.WN >= 2)
            assert triton.cdiv(N, plan.BN) % plan.CLUSTER == 0
            assert plan.CLUSTER == 1 or plan.FUSED
    for (N, K), rows in gfx1250._SUBTILED_TABLE.items():
        for max_m, plan in rows:
            if plan is not None:
                assert plan.BM >= max_m and plan.BM % (16 * plan.WM) == 0 and plan.BNS % (16 * plan.WN) == 0
                assert plan.BNS & (plan.BNS - 1) == 0 and 1 <= plan.NSUB <= 3 and K % plan.BK == 0


def _variants(plan):
    """The plan with each optional optimization switched off, as the ablations run it."""
    gfx1250 = _gfx1250()
    if isinstance(plan, gfx1250._SubtiledPlan):
        return [plan]
    single = plan._replace(FUSED=0, CLUSTER=1, CB=0)
    return [plan, single, single._replace(ADV=0)]


@pytest.mark.parametrize("M", [1, 5, 16, 33, 64])
@pytest.mark.parametrize("N,K", [(777, 1024), (4096, 128), (3000, 8192), (520, 4096)])
def test_heuristic_plans_are_launchable(M, N, K):
    plan = _gfx1250().heuristic_plan(M, N, K, num_cus=128)
    assert plan.BM >= M and K % (plan.SK * plan.BK) == 0


@requires_gfx1250
@pytest.mark.parametrize("shape", FOCUS.shapes(ARCH), ids=lambda s: label(*s))
def test_focus_shapes(shape):
    run_mm_case(ARCH, *shape, allow_decline=False)


@requires_gfx1250
@pytest.mark.parametrize("M", [1, 5, 16, 33, 64])
@pytest.mark.parametrize("N,K", [(777, 1024), (4096, 128), (3000, 8192), (520, 4096)])
@pytest.mark.parametrize("pad", [0, 64])
def test_heuristic_shapes(M, N, K, pad):
    a, b = _operands(M, N, K, pad=pad, seed=M + N + K)
    _check(tlx_ops.mm(a, b), a, b)


@requires_gfx1250
@pytest.mark.parametrize("N,K", [(2304, 8192), (8192, 1024), (1024, 4096), (25256, 8192)])
@pytest.mark.parametrize("M", [1, 8, 33, 64])
def test_optimizations_switched_off(M, N, K):
    gfx1250 = _gfx1250()
    a, b = _operands(M, N, K, seed=M)
    for plan in _variants(gfx1250.plan_for(M, N, K, torch.cuda.get_device_properties(0).multi_processor_count)):
        _check(gfx1250.launch(a, b, torch.empty((M, N), device="cuda", dtype=torch.bfloat16), plan), a, b)


@requires_gfx1250
def test_out_with_padded_rows():
    M, N, K = 16, 8192, 1024
    a, b = _operands(M, N, K)
    out = torch.full((M, N + 8), float("nan"), device="cuda", dtype=torch.bfloat16)
    assert tlx_ops.mm(a, b, out=out[:, :N]).data_ptr() == out.data_ptr()
    _check(out[:, :N], a, b)
    assert out[:, N:].isnan().all()


@requires_gfx1250
@pytest.mark.parametrize("M,N,K", [(8, 1024, 4096), (1, 512, 8192), (64, 2304, 8192), (5, 520, 4096)])
def test_split_k_is_deterministic(M, N, K):
    a, b = _operands(M, N, K, seed=M)
    first = tlx_ops.mm(a, b)
    for _ in range(3):
        assert torch.equal(tlx_ops.mm(a, b), first)
    _check(first, a, b)


@requires_gfx1250
def test_split_k_under_cuda_graph():
    M, N, K = 8, 1024, 4096
    a, b = _operands(M, N, K)
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            out = tlx_ops.mm(a, b)
        # The counters were created during capture: the first eager launch on this stream must still see them zeroed.
        eager = tlx_ops.mm(a, b)
    stream.synchronize()
    _check(eager, a, b)
    for _ in range(3):
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(out, eager)


@requires_gfx1250
@pytest.mark.parametrize(
    "make",
    [
        pytest.param(lambda: _operands(65, 1024, 1024), id="M>64"),
        pytest.param(lambda: _operands(8, 1024, 1000), id="K%128"),
        pytest.param(lambda: (_operands(8, 1024, 1024)[0], torch.randn(1024, 1024, device="cuda",
                                                                       dtype=torch.bfloat16)), id="row-major-b"),
        pytest.param(lambda: (_operands(8, 1024, 1024)[0].float(), _operands(8, 1024, 1024)[1].float()), id="fp32"),
    ],
)
def test_declines(make):
    a, b = make()
    with pytest.raises(InvalidInput):
        tlx_ops.mm(a, b)


@requires_gfx1250
def test_declines_fp32_out_and_full_space():
    a, b = _operands(8, 1024, 1024)
    with pytest.raises(InvalidInput):
        tlx_ops.mm(a, b, out=torch.empty((8, 1024), device="cuda", dtype=torch.float32))
    with pytest.raises(InvalidInput):
        tlx_ops.mm(a, b, space="full")
