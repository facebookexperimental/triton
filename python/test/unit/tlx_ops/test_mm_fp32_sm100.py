"""FP32-accurate bf16-plane GEMM on sm100 (`tlx.ops.mm_fp32`)."""

import pytest
import torch
from triton._internal_testing import is_blackwell
from triton.runtime.errors import OutOfResources
from triton.tlx.ops import InvalidInput, UnsupportedBackward, mm_fp32
from triton.tlx.ops.kernels.mm_fp32 import sm100
from triton.tlx.ops.kernels.mm_fp32._shapes import CORRECTNESS_SHAPES, inputs

pytestmark = pytest.mark.skipif(not is_blackwell(), reason="Requires sm100")


@pytest.fixture(autouse=True)
def _fp32_reference_without_tf32():
    # The accuracy bound scales with torch.mm's own error, which TF32 would inflate.
    saved = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    yield
    torch.backends.cuda.matmul.allow_tf32 = saved


def _rel_err(c, ref):
    return ((c.double() - ref).abs().max() / ref.abs().max()).item()


def _assert_fp32_class(out, a, b):
    # FP32 class: at most 1.5x the error of the FP32 SIMT GEMM, or 2e-6 relative to the fp64 result.
    af, bf = a.float(), b.float()
    ref = af.double() @ bf.double()
    assert out.dtype == torch.float32 and out.shape == ref.shape
    assert _rel_err(out, ref) <= max(1.5 * _rel_err(torch.mm(af, bf), ref), 2e-6)


def test_split3_is_exact():
    w = torch.randn(3072, 256, device="cuda") * 0.02
    p = sm100.split3(w)
    assert p.dtype == torch.bfloat16 and p.shape == (3, 3072, 256)
    assert torch.equal(p[0].double() + p[1].double() + p[2].double(), w.double())


def test_split3_is_exact_down_to_2_pow_minus_110():
    # Below 2^-110 the lowest bit of an FP32 value is under the smallest bf16 subnormal, 2^-133.
    g = torch.Generator().manual_seed(0)
    mant = 1 + torch.randint(0, 1 << 23, (4096, ), generator=g, dtype=torch.float64) * 2.0**-23  # 24-bit mantissas
    exp = torch.randint(-110, -90, (4096, ), generator=g, dtype=torch.float64)
    x = (mant * torch.pow(2.0, exp)).float().cuda()  # exact: FP64 holds these products
    x[::2] = -x[::2]
    p = sm100.split3(x)
    assert torch.equal(p[0].double() + p[1].double() + p[2].double(), x.double())


@pytest.mark.parametrize("operands", ["fp32@bf16", "bf16@fp32", "fp32@fp32"])
def test_cancellation_at_the_smallest_supported_magnitude(operands):
    # Two products of size 2^10 cancel to the 2^-13 carried by the last mantissa bit of a 2^-110 element, whose
    # plane-2 residual is the smallest bf16 subnormal.
    small = torch.zeros(8, 8, device="cuda")
    small[:, 0] = 2.0**-110 + 2.0**-133
    small[:, 1] = -(2.0**-110)
    big = torch.zeros(8, 8, device="cuda")
    big[0:2, :] = 2.0**120
    if operands == "fp32@bf16":
        a, b = small, big.bfloat16()
    elif operands == "bf16@fp32":
        a, b = big.bfloat16().t(), small.t()
    else:
        a, b = small, big
    assert torch.equal(mm_fp32(a, b), torch.full((8, 8), 2.0**-13, device="cuda"))


@pytest.mark.parametrize("entry", CORRECTNESS_SHAPES, ids=str)
def test_router_shapes(entry):
    a, b = inputs(entry)
    _assert_fp32_class(mm_fp32(a, b), a, b)


@pytest.mark.parametrize("T", [1, 130, 1000, 8192, 16384])
@pytest.mark.parametrize("gemm", ["fwd", "dgrad", "wgrad"])
@pytest.mark.parametrize("dtype", ["fp32", "bf16"])
def test_router_token_counts(T, gemm, dtype):
    a, b = inputs((gemm, T, 3072, 256, dtype))
    _assert_fp32_class(mm_fp32(a, b), a, b)


@pytest.mark.parametrize("a_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("b_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("a_col_major", [False, True])
@pytest.mark.parametrize("b_col_major", [False, True])
def test_dtypes_and_layouts(a_dtype, b_dtype, a_col_major, b_col_major):
    M, N, K = 520, 136, 1032
    a = torch.randn(K, M, device="cuda").t() if a_col_major else torch.randn(M, K, device="cuda")
    b = torch.randn(N, K, device="cuda").t() if b_col_major else torch.randn(K, N, device="cuda")
    a, b = a.to(a_dtype), b.to(b_dtype)
    _assert_fp32_class(mm_fp32(a, b), a, b)


@pytest.mark.parametrize("T", [1000, 16384])  # split-K and direct epilogue store
def test_bf16_output_is_the_rounded_fp32_result(T):
    a, b = inputs(("dgrad", T, 1024, 128, "bf16"))
    out = mm_fp32(a, b, out_dtype=torch.bfloat16)
    assert out.dtype == torch.bfloat16
    assert torch.equal(out, mm_fp32(a, b).bfloat16())


def test_row_strided_and_non_contiguous_operands():
    a = torch.randn(300, 1040, device="cuda").bfloat16()[:, :1024]  # bf16 rows read in place with stride 1040
    b = torch.randn(256, 2048, device="cuda")[:, ::2].t()  # neither layout has unit stride: copied
    _assert_fp32_class(mm_fp32(a, b), a, b)


@pytest.mark.parametrize("M,N,K", [(200, 72, 104), (128, 256, 3072), (520, 136, 80)])
@pytest.mark.parametrize("a_kmajor,b_kmajor", [(True, False), (True, True), (False, False)])
@pytest.mark.parametrize("split_k", [1, 3])
def test_planes_mm_layouts_and_tails(M, N, K, a_kmajor, b_kmajor, split_k):
    a = torch.randn(M, K, device="cuda")
    b = torch.randn(K, N, device="cuda")
    ap, bp = sm100.split3(a), sm100.split3(b)
    a_planes = [t if a_kmajor else t.t().contiguous() for t in ap]
    b_planes = [t.t().contiguous() if b_kmajor else t for t in bp]
    out = sm100.planes_mm(a_planes, b_planes, sm100.PAIRS_FP32, a_kmajor=a_kmajor, b_kmajor=b_kmajor, split_k=split_k,
                          BN=128, num_tmem=2, chunk_k=64)
    _assert_fp32_class(out, a, b)


@pytest.mark.parametrize("na,nb", [(1, 3), (3, 1), (3, 3)])
def test_planes_mm_defaults_fit_the_sm(na, nb):
    a = torch.randn(300, 1024, device="cuda")
    b = torch.randn(1024, 520, device="cuda")
    if na == 1:
        a = a.bfloat16()
    if nb == 1:
        b = b.bfloat16()
    a_planes = [a] if na == 1 else list(sm100.split3(a))
    b_planes = [b] if nb == 1 else list(sm100.split3(b))
    out = sm100.planes_mm(a_planes, b_planes, sm100._pairs(na, nb), a_kmajor=True, b_kmajor=False)
    _assert_fp32_class(out, a, b)


def test_planes_mm_tile_too_large_for_the_sm_raises_out_of_resources():
    # One stage of 3 + 3 planes at BN=256, BK=128 needs more shared memory than the SM has.
    a = torch.randn(256, 1024, device="cuda")
    b = torch.randn(1024, 512, device="cuda")
    with pytest.raises(OutOfResources, match="shared memory"):
        sm100.planes_mm(list(sm100.split3(a)), list(sm100.split3(b)), sm100.PAIRS_FP32, a_kmajor=True, b_kmajor=False,
                        BN=256, BK=128)


def test_chunked_accumulation_beats_a_single_tmem_accumulator():
    a, b = inputs(("fwd", 4096, 3072, 256, "fp32"))
    ref = a.double() @ b.double()
    planes = [a], list(sm100.split3(b))
    cfg = dict(BM=128, BN=256, BK=32, num_stages=3, num_tmem=1, split_k=1)
    e_chunk = _rel_err(sm100.planes_mm(*planes, sm100.PAIRS_A_EXACT, a_kmajor=True, b_kmajor=False, **cfg), ref)
    e_flat = _rel_err(sm100.planes_mm(*planes, sm100.PAIRS_A_EXACT, a_kmajor=True, b_kmajor=False, chunk_k=0, **cfg),
                      ref)
    assert e_chunk < e_flat / 3


@pytest.mark.parametrize("M,N,K,a_kmajor,b_kmajor,num_sms,split_k", [
    (3072, 256, 16384, False, False, 148, 3),  # router wgrad: 48 output tiles
    (3072, 256, 16384, False, False, 160, 3), (16384, 256, 3072, True, False, 148, 1),  # router fwd: 128 tiles
    (16384, 3072, 256, True, True, 148, 1),  # router dgrad: 3072 tiles
    (130, 256, 3072, True, False, 148, 24),  # 2 tiles: capped at a quarter of the 96 K-tiles
])
def test_heuristic_split_k(M, N, K, a_kmajor, b_kmajor, num_sms, split_k):
    assert sm100.heuristic_config(M, N, K, 1, 3, a_kmajor, b_kmajor, num_sms)["split_k"] == split_k


def test_unaligned_inner_dim_raises():
    a = torch.randn(64, 100, device="cuda").bfloat16()
    b = torch.randn(100, 64, device="cuda").bfloat16()
    with pytest.raises(InvalidInput, match="does not support these inputs"):
        mm_fp32(a, b)


def test_misaligned_bf16_base_raises():
    a = torch.randn(64 * 128 + 1, device="cuda").bfloat16()[1:].view(64, 128)
    b = torch.randn(128, 64, device="cuda").bfloat16()
    with pytest.raises(InvalidInput, match="does not support these inputs"):
        mm_fp32(a, b)


def test_rejects_other_dtypes_and_bad_arguments():
    a = torch.randn(64, 128, device="cuda")
    b = torch.randn(128, 64, device="cuda")
    with pytest.raises(InvalidInput, match="float16"):
        mm_fp32(a.half(), b)
    with pytest.raises(InvalidInput, match="out_dtype"):
        mm_fp32(a, b, out_dtype=torch.float16)
    with pytest.raises(InvalidInput, match="reduction"):
        mm_fp32(a, b[:64])
    with pytest.raises(InvalidInput, match="space"):
        mm_fp32(a, b, space="full")


def test_forward_only():
    a = torch.randn(64, 128, device="cuda", requires_grad=True)
    b = torch.randn(128, 64, device="cuda")
    with pytest.raises(UnsupportedBackward):
        mm_fp32(a, b)
    with torch.no_grad():
        _assert_fp32_class(mm_fp32(a, b), a.detach(), b)
