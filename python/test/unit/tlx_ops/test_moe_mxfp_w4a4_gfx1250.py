"""gfx1250 MXFP4 W4A4 and A8W4 routed MoE coverage (MXFP4 or MXFP8 activations, MXFP4 weights) at the ``moe_mxfp``
focus shapes."""

import pytest
import torch
import triton
import triton.language as tl

from triton._internal_testing import is_hip_cdna5
from triton.tlx.ops.kernels.moe_mxfp._shapes import FOCUS, label
from triton.tlx.ops.kernels.moe_mxfp import gfx1250_w4a4
from triton.tlx.ops.kernels.moe_mxfp.gfx1250_w4a4 import (moe_mxfp4_a8w4, moe_mxfp4_w4a4, pick_config,
                                                          prepare_moe_mxfp4_w4a4_weights)

requires_gfx1250 = pytest.mark.skipif(not is_hip_cdna5(), reason="Requires CDNA5")

_SHAPES = FOCUS.all_shapes()
_SHAPE = _SHAPES[0]
_K, _I, _H, _E, _E_TOTAL, _TOPK = (_SHAPE.K, _SHAPE.I, _SHAPE.H, _SHAPE.local_experts, _SHAPE.num_experts, _SHAPE.topk)
assert all(
    (s.K, s.I, s.H, s.local_experts, s.num_experts, s.topk) == (_K, _I, _H, _E, _E_TOTAL, _TOPK) for s in _SHAPES)
_E2M1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]
# E2M1 magnitudes and the round-to-nearest-even decision points between them (ties go to the even code).
_E2M1_POS = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
_UP = [(0.25, False), (0.75, True), (1.25, False), (1.75, True), (2.5, False), (3.5, True), (5.0, False)]


def _dequant(q, s):
    lut = torch.tensor(_E2M1, device=q.device)
    v = torch.stack([lut[(q & 0xF).long()], lut[(q >> 4).long()]], -1).flatten(-2)
    return v * torch.exp2(s.float() - 127).repeat_interleave(32, -1)


def _fake_quant(v):
    """MXFP4 quantize-dequantize of fp32 v [..., n] along the last dim (AITER / Quark even mode)."""
    vb = v.float().reshape(*v.shape[:-1], -1, 32)
    amax = vb.abs().amax(-1)
    e = ((amax.view(torch.int32) + 0x200000) & 0x7F800000) >> 23
    unb = (e - 129).clamp(-127, 127).float()
    q = vb * torch.exp2(-unb)[..., None]
    m = q.abs()
    code = torch.zeros_like(m, dtype=torch.long)
    for t, inclusive in _UP:
        code += (m >= t if inclusive else m > t).long()
    mag = torch.tensor(_E2M1_POS, device=v.device)[code]
    return (torch.where(q < 0, -mag, mag) * torch.exp2(unb)[..., None]).reshape(v.shape)


def _fake_quant8(v):
    """MXFP8 quantize-dequantize of fp32 v [..., n] along the last dim: E8M0 scale 2^(floor(log2(amax rounded to two
    mantissa bits)) - 8), E4M3 round to nearest even."""
    vb = v.float().reshape(*v.shape[:-1], -1, 32)
    e = ((vb.abs().amax(-1).view(torch.int32) + 0x200000) & 0x7F800000) >> 23
    unb = (e - 135).clamp(-127, 127).float()
    q = (vb * torch.exp2(-unb)[..., None]).to(torch.float8_e4m3fn).float()
    return (q * torch.exp2(unb)[..., None]).reshape(v.shape)


def _fake_quant8_roundup(v):
    """MXFP8 quantize-dequantize as serving's A8W4 MoE: E8M0 scale ceil_pow2(amax / 448) (AITER's RoundUp, so no value
    clips), E4M3 round to nearest even."""
    vb = v.float().reshape(*v.shape[:-1], -1, 32)
    bits = (vb.abs().amax(-1) * torch.tensor(1.0 / 448.0, device=v.device)).view(torch.int32)
    e = (bits >> 23) & 0xFF
    unb = (e + ((e < 0xFF) & ((bits & 0x7FFFFF) != 0)).to(torch.int32) - 127).float()
    q = (vb * torch.exp2(-unb)[..., None]).to(torch.float8_e4m3fn).float()
    return (q * torch.exp2(unb)[..., None]).reshape(v.shape)


def _dequant8(q, s):
    return q.float() * torch.exp2(s.float() - 127).repeat_interleave(32, -1)


def _shuffle16_weight(w):
    """16x16 shuffle of packed E2M1 [E, N, K/2], as AITER's ``shuffle_weight(layout=(16, 16))``: per 16 rows, the rows'
    16-byte K chunks in turn."""
    e, n, kb = w.shape
    return w.view(e, n // 16, 16, kb // 16, 16).permute(0, 1, 3, 2, 4).contiguous().view(e, n, kb)


def _n32k4_scale(s):
    """n32k4 order of E8M0 [E, N, K/32], as AITER's ``shuffle_scale_n32k4``: per 32 rows, 4 scales of each row in
    turn."""
    e, n, ks = s.shape
    return s.view(e, n // 32, 32, ks // 4, 4).permute(0, 1, 3, 2, 4).contiguous().view(e, n // 32, ks * 32)


def _shuffle16_weights(w13, s13, w2, s2):
    """Serving's gfx1250 A8W4 weights (the op's shuffle16 layout) from natural ones, as AITER's
    ``moe_shuffle_weight(is_guinterleave=True, gate_up=True, layout=(16, 16))`` and ``moe_shuffle_scale`` lay them out:
    gate and up rows of w13 and its scales interleaved (gate j at row 2j, up j at 2j + 1), then shuffled."""

    def interleave(t):
        i = t.shape[1] // 2
        return torch.stack([t[:, :i], t[:, i:]], dim=2).flatten(1, 2)

    return _shuffle16_weight(interleave(w13)), _n32k4_scale(interleave(s13)), _shuffle16_weight(w2), _n32k4_scale(s2)


def _random_weights(E, N, K, gen):
    """Random MXFP4 weights in the natural layout: any byte is a valid E2M1 pair; scales keep values O(0.1)."""
    q = torch.randint(0, 256, (E, N, K // 2), dtype=torch.uint8, device="cuda", generator=gen)
    s = torch.randint(118, 122, (E, N, K // 32), dtype=torch.uint8, device="cuda", generator=gen)
    return q, s


def _reference(x, wts, ids, w13, s13, w2, s2, start, norm, eps, gain, a8=False, serving=False, serving_a8w4=False,
               serving_a4w4=False):
    """Op rounding points: MXFP4 (MXFP8 with a8) x, fp32 GEMM, BF16 gate / up, fp32 SiLU * up, MXFP4 (MXFP8), fp32
    GEMM, BF16 expert output. With ``serving``, the finalize rounds as serving's FusedPostExpertNormWeightedSum (the
    prepared-weights paths): BF16 normalized rows and BF16 routing-weighted terms. With ``serving_a8w4`` (serving's A8W4
    numerics), the MXFP8 scales are ceil_pow2(amax / 448) and gate / up stay fp32. With ``serving_a4w4`` (AITER's Gluon
    moe_gemm_a4w4), gate / up stay fp32 and SiLU * up is rounded to BF16 before the MXFP4 quantization."""
    T = x.shape[0]
    E, two_i, _ = w13.shape
    I = two_i // 2
    fake_quant = _fake_quant8_roundup if serving_a8w4 else _fake_quant8 if a8 else _fake_quant
    xq = fake_quant(x.float())
    out = torch.zeros(T, w2.shape[1], device=x.device)
    for e in range(E):
        tt, jj = torch.nonzero(ids == e + start, as_tuple=True)
        if not len(tt):
            continue
        gu = xq[tt] @ _dequant(w13[e], s13[e]).T
        if not (serving_a8w4 or serving_a4w4):
            gu = gu.to(torch.bfloat16).float()
        g, u = gu[:, :I], gu[:, I:]
        h = g / (1.0 + torch.exp2(g * -1.4426950408889634)) * u
        h = fake_quant(h.to(torch.bfloat16).float() if serving_a4w4 else h)
        y = (h @ _dequant(w2[e], s2[e]).T).to(torch.bfloat16).float()
        if norm is not None:
            y = (y * (norm.float() + gain).to(norm.dtype).float()).to(torch.bfloat16).float()
            y = y * torch.rsqrt((y * y).mean(-1, keepdim=True) + eps)
            if serving:
                y = y.to(torch.bfloat16).float()
        y = y * wts[tt, jj, None]
        out.index_add_(0, tt, y.to(torch.bfloat16).float() if serving else y)
    return out.to(torch.bfloat16)


@pytest.fixture(scope="module")
def weights():
    gen = torch.Generator(device="cuda").manual_seed(0)
    w13, s13 = _random_weights(_E, 2 * _I, _K, gen)
    w2, s2 = _random_weights(_E, _H, _I, gen)
    norm = (torch.randn(_H, device="cuda", generator=gen) * 0.05).to(torch.bfloat16)
    return w13, s13, w2, s2, norm


def _routing(T, gen):
    x = torch.randn(T, _K, device="cuda", generator=gen).to(torch.bfloat16)
    ids = torch.rand(T, _E_TOTAL, device="cuda", generator=gen).argsort(dim=1)[:, :_TOPK].to(torch.int32)
    wts = torch.softmax(torch.randn(T, _TOPK, device="cuda", generator=gen), -1)
    return x, wts, ids


def _assert_close(got, ref, tol=4e-3):
    rel = (got.float() - ref.float()).norm() / ref.float().norm().clamp_min(1e-9)
    assert rel < tol, rel


def _check(weights, T, start, use_norm, seed, cfg=None):
    w13, s13, w2, s2, norm = weights
    gen = torch.Generator(device="cuda").manual_seed(seed)
    x, wts, ids = _routing(T, gen)
    norm = norm if use_norm else None
    got = moe_mxfp4_w4a4(x, wts, ids, w13, s13, w2, s2, expert_start=start, post_norm_weight=norm, post_norm_eps=1e-8,
                         post_norm_gain=1.0, cfg=cfg)
    _assert_close(got, _reference(x, wts, ids, w13, s13, w2, s2, start, norm, 1e-8, 1.0))


def test_fake_quant_rounding():
    """The reference quantizer: E8M0 scale from the amax rounded to two mantissa bits, then E2M1 round to nearest
    even with saturation."""
    v = torch.zeros(32)
    v[:12] = torch.tensor([6.0, 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, -0.3, 2.9, 5.9, -6.0])
    want = torch.tensor([6.0, 0.0, 1.0, 1.0, 2.0, 2.0, 4.0, 4.0, -0.5, 3.0, 6.0, -6.0])
    assert torch.equal(_fake_quant(v)[:12], want)
    # amax 7.0 rounds up to 8 -> scale 2, so 7.0 / 2 = 3.5 rounds (to even) to 4 -> 8.
    assert _fake_quant(torch.full((32, ), 7.0))[0] == 8.0


def test_fake_quant8_rounding():
    """The MXFP8 reference quantizer: amax 448 (1.75 * 2^8) rounds up to 512, so the scale is 2 and 448 stays exact;
    amax 400 keeps scale 1, where E4M3 steps are 32 apart above 256 and the smallest subnormal is 2^-9."""
    v = torch.zeros(32)
    v[:4] = torch.tensor([448.0, 1.0, 3.0, -0.75])
    assert torch.equal(_fake_quant8(v)[:4], v[:4])
    v[:4] = torch.tensor([400.0, 300.0, 1.0625, -0.001])
    assert torch.equal(_fake_quant8(v)[:4], torch.tensor([384.0, 288.0, 1.0, -0.001953125]))


@pytest.mark.parametrize("K, I, out_shape, norm_shape, routed_rows, match", [
    (384, 512, None, None, None, "K=384 is not a multiple of 512"),
    (512, 640, None, None, None, "I=640 is not a multiple of 512"),
    (512, 512, (1, 256), None, None, "out must be"),
    (512, 512, None, (256, ), None, "post_norm_weight must be"),
    (512, 512, None, None, -1, "routed_rows must be non-negative"),
])
def test_moe_mxfp4_w4a4_rejects_bad_inputs(K, I, out_shape, norm_shape, routed_rows, match):
    """Validation runs before any launch, so CPU tensors exercise it."""
    E, H, topk = 2, 512, 2
    u8 = lambda *shape: torch.zeros(shape, dtype=torch.uint8)  # noqa: E731
    x = torch.zeros(1, K, dtype=torch.bfloat16)
    ids = torch.zeros(1, topk, dtype=torch.int32)
    wts = torch.ones(1, topk)
    out = torch.empty(out_shape, dtype=torch.bfloat16) if out_shape else None
    norm = torch.ones(norm_shape) if norm_shape else None
    with pytest.raises(ValueError, match=match):
        moe_mxfp4_w4a4(x, wts, ids, u8(E, 2 * I, K // 2), u8(E, 2 * I, K // 32), u8(E, H, I // 2), u8(E, H, I // 32),
                       post_norm_weight=norm, out=out, routed_rows=routed_rows)


@requires_gfx1250
@pytest.mark.parametrize("shape", _SHAPES, ids=label)
@pytest.mark.parametrize("use_norm", [True, False])
def test_moe_mxfp4_w4a4_gfx1250_matches_reference(weights, shape, use_norm):
    _check(weights, shape.tokens, shape.expert_start, use_norm, shape.tokens)


@requires_gfx1250
@pytest.mark.parametrize("start", [0, 64])
def test_moe_mxfp4_w4a4_gfx1250_expert_start(weights, start):
    """Other EP ranks' expert windows, including the first."""
    _check(weights, 40, start, True, start)


@requires_gfx1250
@pytest.mark.parametrize("block_m", [32, 64, 128])
def test_moe_mxfp4_w4a4_gfx1250_every_block_m(weights, block_m):
    """Every BLOCK_M on one 1024-token routing, so ragged expert tails hit each tile height (and the half-height
    tail tile for BLOCK_M >= 64)."""
    _check(weights, 1024, 0, True, 7, cfg=dict(pick_config(1024), BLOCK_M=block_m))


@requires_gfx1250
def test_moe_mxfp4_w4a4_gfx1250_no_local_routes(weights):
    w13, s13, w2, s2, _ = weights
    ids = (torch.arange(9 * _TOPK, device="cuda", dtype=torch.int32).reshape(9, _TOPK) % 8) + 100
    x = torch.randn(9, _K, device="cuda").to(torch.bfloat16)
    wts = torch.full((9, _TOPK), 1.0 / _TOPK, device="cuda")
    got = moe_mxfp4_w4a4(x, wts, ids, w13, s13, w2, s2, expert_start=0)
    assert torch.equal(got, torch.zeros_like(got))


@requires_gfx1250
def test_moe_mxfp4_w4a4_gfx1250_one_hot_expert(weights):
    """All tokens routed to one local expert (the largest group a rank can see)."""
    w13, s13, w2, s2, norm = weights
    gen = torch.Generator(device="cuda").manual_seed(3)
    T = 300
    x = torch.randn(T, _K, device="cuda", generator=gen).to(torch.bfloat16)
    ids = torch.full((T, _TOPK), 200, device="cuda", dtype=torch.int32)
    ids[:, 0] = 5
    wts = torch.softmax(torch.randn(T, _TOPK, device="cuda", generator=gen), -1)
    got = moe_mxfp4_w4a4(x, wts, ids, w13, s13, w2, s2, post_norm_weight=norm, post_norm_eps=1e-8, post_norm_gain=1.0)
    _assert_close(got, _reference(x, wts, ids, w13, s13, w2, s2, 0, norm, 1e-8, 1.0))


@requires_gfx1250
@pytest.mark.parametrize("T, start, use_norm, routed_rows", [(16, 0, False, None), (40, 64, True, None),
                                                             (40, 0, False, 600), (300, 64, True, 300),
                                                             (300, 0, False, 100), (1024, 0, False, None),
                                                             (3001, 64, True, None), (3001, 0, False, 100),
                                                             (8192, 0, False, None)])
@pytest.mark.parametrize("slot_layout", [False, True], ids=["packed", "slots"])
def test_moe_mxfp4_w4a4_gfx1250_prepared_weights(weights, T, start, use_norm, routed_rows, slot_layout):
    """With prepared weights the GEMMs run on grouped_gemm_mxfp (128-row tiles) or, up to 512 expected routed rows, on
    grouped_gemm_mxfp_w4a4_small (also when more or fewer rows than expected arrive: 600 expected at T = 40 runs
    128-row tiles over 320 slots, 100 expected at T = 3001 runs small tiles over 24008 slots, which also moves the
    slot layout to the packed path); its finalize sums few-token slots in another order, so the output is compared
    with the reference rather than bit for bit with the natural path."""
    w13, s13, w2, s2, norm = weights
    gen = torch.Generator(device="cuda").manual_seed(T)
    x, wts, ids = _routing(T, gen)
    kw = dict(expert_start=start, post_norm_weight=norm if use_norm else None, post_norm_eps=1e-8, post_norm_gain=1.0)
    want = moe_mxfp4_w4a4(x, wts, ids, w13, s13, w2, s2, **kw)
    got = moe_mxfp4_w4a4(x, wts, ids, *prepare_moe_mxfp4_w4a4_weights(w13, s13, w2, s2), weights_prepared=True,
                         routed_rows=routed_rows, slot_layout=slot_layout, **kw)
    _assert_close(got,
                  _reference(x, wts, ids, w13, s13, w2, s2, start, norm if use_norm else None, 1e-8, 1.0, serving=True))
    # The natural path's finalize keeps the combine in FP32.
    _assert_close(got, want, tol=1e-2)


@requires_gfx1250
@pytest.mark.parametrize("slot_layout", [False, True], ids=["packed", "slots"])
def test_moe_mxfp4_w4a4_gfx1250_prepared_top6(weights, slot_layout):
    """Top-6 routing (not a power of two) at 40 tokens."""
    w13, s13, w2, s2, _ = weights
    gen = torch.Generator(device="cuda").manual_seed(6)
    x, wts, ids = _routing(40, gen)
    ids, wts = ids[:, :6].contiguous(), torch.softmax(torch.randn(40, 6, device="cuda", generator=gen), -1)
    got = moe_mxfp4_w4a4(x, wts, ids, *prepare_moe_mxfp4_w4a4_weights(w13, s13, w2, s2), weights_prepared=True,
                         slot_layout=slot_layout)
    _assert_close(got, _reference(x, wts, ids, w13, s13, w2, s2, 0, None, 1e-8, 1.0, serving=True))


@requires_gfx1250
@pytest.mark.parametrize("slot_layout", [False, True], ids=["packed", "slots"])
def test_moe_mxfp4_w4a4_gfx1250_prepared_mixed_m(weights, slot_layout):
    """32 local experts with 300 expected routed rows (more than 8 per expert) take the small path's 32-row tiles with
    ``mixed_m``: a tile of at most 16 rows runs the 16-row body."""
    w13, s13, w2, s2 = (w[:_E // 2].contiguous() for w in weights[:4])
    norm = weights[4]
    assert gfx1250_w4a4._small_cfg(1, 300, _E // 2)["mixed_m"]
    gen = torch.Generator(device="cuda").manual_seed(32)
    x, wts, ids = _routing(300, gen)
    kw = dict(expert_start=0, post_norm_weight=norm, post_norm_eps=1e-8, post_norm_gain=1.0)
    got = moe_mxfp4_w4a4(x, wts, ids, *prepare_moe_mxfp4_w4a4_weights(w13, s13, w2, s2), weights_prepared=True,
                         routed_rows=300, slot_layout=slot_layout, **kw)
    _assert_close(got, _reference(x, wts, ids, w13, s13, w2, s2, 0, norm, 1e-8, 1.0, serving=True))


@triton.jit
def _serving_finalize_kernel(EXPERT_OUT, TOPK_WEIGHTS, TOPK_IDS, WEIGHT, OUTPUT, eps, local_start, num_local,
                             H: tl.constexpr, K: tl.constexpr, BLOCK_H: tl.constexpr):
    # sglang_meta_common FusedPostExpertNormWeightedSum (_post_expert_norm_weighted_sum_triton_kernel with validity, a
    # norm weight and INPUT_SCALE), slots outside the local experts masked. Launch it with enable_tree_reduction=True:
    # serving's upstream Triton sums the mean square as a tree.
    token = tl.program_id(0)
    cols = tl.arange(0, BLOCK_H)
    experts = tl.arange(0, K)
    mask = cols < H
    ids = tl.load(TOPK_IDS + token * K + experts)
    valid = (ids >= local_start) & (ids < local_start + num_local)
    x = tl.load(EXPERT_OUT + token * K * H + experts[:, None] * H + cols[None, :], mask=mask[None, :] & valid[:, None],
                other=0.0)
    w = tl.load(WEIGHT + cols, mask=mask, other=0.0)
    norm_input = (x * w[None, :]).to(tl.float32)
    sum_sq = tl.sum(tl.where(mask[None, :], norm_input * norm_input, 0.0), axis=1)
    normed = (norm_input * tl.rsqrt(sum_sq / H + eps)[:, None]).to(tl.bfloat16).to(tl.float32)
    weights = tl.load(TOPK_WEIGHTS + token * K + experts).to(tl.float32)
    weighted = (normed * weights[:, None]).to(tl.bfloat16).to(tl.float32)
    tl.store(OUTPUT + token * H + cols, tl.sum(weighted, axis=0), mask=mask)


@requires_gfx1250
@pytest.mark.parametrize("id_range", [2, 1], ids=["half_local", "all_local"])
@pytest.mark.parametrize("T, prefill", [(96, False), (96, True), (2560, True)], ids=["tree", "fused", "list"])
def test_moe_mxfp4_w4a4_finalize_matches_serving(id_range, T, prefill):
    """The prepared paths' finalize against serving's post-expert norm + weighted sum on the same expert rows (slot
    rows t * topk + j). With every slot local, most tokens sum eight terms, so the summation order shows. The prefill
    forms (light tokens on the slot-order kernel, the others on the tree path in the same launch or, above 16384
    slots, from a listed grid) give the same bits."""
    start = 32
    gen = torch.Generator(device="cuda").manual_seed(11)
    y = (torch.randn(T * _TOPK, _H, device="cuda", generator=gen) * 0.3).to(torch.bfloat16)
    norm = (torch.rand(_H, device="cuda", generator=gen) + 0.5).to(torch.bfloat16)
    lo = 0 if id_range == 2 else start
    ids = torch.randint(lo, id_range * _E + start, (T, _TOPK), device="cuda", dtype=torch.int32, generator=gen)
    wts = torch.softmax(torch.randn(T, _TOPK, device="cuda", generator=gen), -1)
    want = torch.empty(T, _H, dtype=torch.bfloat16, device="cuda")
    _serving_finalize_kernel[(T, )](y, wts, ids, norm, want, 1e-6, start, _E, H=_H, K=_TOPK,
                                    BLOCK_H=triton.next_power_of_2(_H), num_warps=8, enable_tree_reduction=True)
    got = torch.empty_like(want)
    gfx1250_w4a4._finalize(T, y, norm, wts, ids, ids, ids, got, _H, start, _E, 1e-6, 0.0, TOP_K=_TOPK, HAS_NORM=True,
                           BLOCK_H=triton.next_power_of_2(_H), SLOT_ROWS=True, prefill=prefill)
    diff = (got.float() - want.float()).abs()
    print(f"finalize vs serving: {(diff > 0).float().mean().item():.2e} of "
          f"outputs differ, max {diff.max().item():.3e}")
    assert torch.equal(got, want)


@requires_gfx1250
@pytest.mark.parametrize("T, start, use_norm, routed_rows", [(40, 0, False, 40), (64, 64, True, 64),
                                                             (16, 0, False, None), (40, 64, True, None),
                                                             (300, 0, False, 100), (1024, 0, True, None)])
@pytest.mark.parametrize("slot_layout", [False, True], ids=["packed", "slots"])
def test_moe_mxfp4_w4a4_gfx1250_shuffle16_layout(weights, T, start, use_norm, routed_rows, slot_layout):
    """W4A4 on serving's shuffle16 weights (the A8W4 default's single copy) matches AITER's Gluon moe_gemm_a4w4
    numerics (fp32 SwiGLU rounded to BF16, AITER MXFP4, serving's finalize rounding); small tiles at every row count."""
    w13, s13, w2, s2, norm = weights
    gen = torch.Generator(device="cuda").manual_seed(T + 1)
    x, wts, ids = _routing(T, gen)
    norm = norm if use_norm else None
    got = moe_mxfp4_w4a4(x, wts, ids, *_shuffle16_weights(w13, s13, w2, s2), expert_start=start, post_norm_weight=norm,
                         post_norm_eps=1e-8, post_norm_gain=1.0, routed_rows=routed_rows, slot_layout=slot_layout,
                         weight_layout="shuffle16")
    _assert_close(got, _reference(x, wts, ids, w13, s13, w2, s2, start, norm, 1e-8, 1.0, serving=True,
                                  serving_a4w4=True))


@requires_gfx1250
@pytest.mark.parametrize("block_m", [16, 32])
@pytest.mark.parametrize("block_n, block_k, num_buffers", [(128, 128, 4), (256, 256, 2)])
def test_grouped_gemm_mxfp_w4a4_small_shuffle16_layout(block_m, block_n, block_k, num_buffers):
    """W4A4 on 16x16-shuffled weights and n32k4 scales gives the preshuffled layouts' result bit for bit."""
    from triton.tlx.ops.kernels.grouped_gemm_mxfp import gfx1250 as grouped
    from triton.tlx.ops.kernels.grouped_gemm_mxfp.gfx1250_small import grouped_gemm_mxfp_w4a4_small

    n, k, splits = 1024, 2048, _SPLITS[0]
    gen = torch.Generator(device="cuda").manual_seed(4)
    gm = sum(splits) + 24
    x, xs = _random_weights(1, gm, k, gen)
    w, ws = _random_weights(len(splits), n, k, gen)
    tm = grouped.prepare_grouped_gemm_mxfp(torch.tensor(splits, dtype=torch.int32, device="cuda"), gm, block_m=block_m)
    kw = dict(block_n=block_n, block_k=block_k, num_buffers=num_buffers, num_warps=4, weight_cache=".cv")
    want = grouped_gemm_mxfp_w4a4_small(x[0], xs[0], grouped.preshuffle_grouped_weight(w),
                                        grouped.preshuffle_grouped_weight_scale(ws), tm,
                                        torch.zeros(gm, n, dtype=torch.bfloat16, device="cuda"), **kw)
    got = grouped_gemm_mxfp_w4a4_small(x[0], xs[0], _shuffle16_weight(w), _n32k4_scale(ws), tm,
                                       torch.zeros(gm, n, dtype=torch.bfloat16, device="cuda"),
                                       weight_layout="shuffle16", **kw)
    assert torch.equal(got[:sum(splits)], want[:sum(splits)])


def _grouped_inputs(splits, n, k, gen, swiglu=False):
    from triton.tlx.ops.kernels.grouped_gemm_mxfp import gfx1250 as grouped

    gm = sum(splits) + 24
    x, xs = _random_weights(1, gm, k, gen)
    w, ws = _random_weights(len(splits), n, k, gen)
    if swiglu:
        w, ws = grouped.permute_w13_for_swiglu_mxfp4(w), grouped.permute_w13_for_swiglu_mxfp4(ws)
    split_sizes = torch.tensor(splits, dtype=torch.int32, device="cuda")
    return (x[0], xs[0], grouped.preshuffle_grouped_weight(w), grouped.preshuffle_grouped_weight_scale(ws), split_sizes,
            gm)


_SPLITS = [(3, 0, 17, 1, 0, 9, 40, 2), (0, ) * 8, (33, ) * 8]


@requires_gfx1250
@pytest.mark.parametrize("splits", _SPLITS, ids=["mixed", "empty", "full"])
@pytest.mark.parametrize("block_m, mixed_m", [(16, False), (32, False), (32, True)])
@pytest.mark.parametrize("block_n, block_k, num_buffers, num_warps", [(128, 128, 2, 2), (128, 128, 3, 2),
                                                                      (256, 256, 2, 4), (128, 256, 2, 2)])
def test_grouped_gemm_mxfp_w4a4_small_matches_tile_grid(splits, block_m, mixed_m, block_n, block_k, num_buffers,
                                                        num_warps):
    """The small-workgroup decode GEMM gives the tile grid's result bit for bit on the routed rows, for groups that
    are empty, shorter than a tile or span several tiles; with ``mixed_m``, the tiles of at most 16 rows (most groups
    of "mixed", the second tile of each group of "full") run the 16-row body."""
    from triton.tlx.ops.kernels.grouped_gemm_mxfp import gfx1250 as grouped
    from triton.tlx.ops.kernels.grouped_gemm_mxfp.gfx1250_small import grouped_gemm_mxfp_w4a4_small

    x, xs, w, ws, split_sizes, gm = _grouped_inputs(splits, 1024, 2048, torch.Generator(device="cuda").manual_seed(1))
    kw = dict(w_preshuffled=True, w_scale_preshuffled=True, rows_upper_bound=True)
    want = grouped.grouped_gemm_mxfp(x, xs, w, ws, split_sizes, out=torch.zeros(gm, 1024, dtype=torch.bfloat16,
                                                                                device="cuda"),
                                     tile_map=grouped.prepare_grouped_gemm_mxfp(split_sizes, gm, block_m=32), **kw)
    got = grouped_gemm_mxfp_w4a4_small(x, xs, w, ws,
                                       grouped.prepare_grouped_gemm_mxfp(split_sizes, gm, block_m=block_m),
                                       torch.zeros(gm, 1024, dtype=torch.bfloat16, device="cuda"), block_n=block_n,
                                       block_k=block_k, num_buffers=num_buffers, num_warps=num_warps, mixed_m=mixed_m)
    rows = sum(splits)
    assert torch.equal(got[:rows], want[:rows])


@requires_gfx1250
@pytest.mark.parametrize("block_m, num_warps, mixed_m", [(16, 4, False), (32, 4, False), (16, 2, False), (32, 4, True)])
def test_grouped_gemm_mxfp_w4a4_small_swiglu_epilogue(block_m, num_warps, mixed_m):
    """The fused SwiGLU + MXFP4 epilogue matches the tile grid's fused epilogue bit for bit and the unfused reference
    (BF16 gate / up, fp32 SiLU * up, AITER MXFP4) numerically."""
    from triton.tlx.ops.kernels.grouped_gemm_mxfp import gfx1250 as grouped
    from triton.tlx.ops.kernels.grouped_gemm_mxfp.gfx1250_small import grouped_gemm_mxfp_w4a4_small

    n, k, splits = 1024, 2048, _SPLITS[0]
    x, xs, w, ws, split_sizes, gm = _grouped_inputs(splits, n, k,
                                                    torch.Generator(device="cuda").manual_seed(2), swiglu=True)
    q_want, s_want = grouped.grouped_gemm_mxfp(x, xs, w, ws, split_sizes,
                                               tile_map=grouped.prepare_grouped_gemm_mxfp(split_sizes, gm, block_m=32),
                                               w_preshuffled=True, w_scale_preshuffled=True, rows_upper_bound=True,
                                               epilogue="swiglu_mxfp4", act_quant="aiter")
    q, s = grouped_gemm_mxfp_w4a4_small(x, xs, w, ws,
                                        grouped.prepare_grouped_gemm_mxfp(split_sizes, gm, block_m=block_m),
                                        torch.zeros(gm, n // 4, dtype=torch.uint8, device="cuda"), block_n=256,
                                        block_k=256, num_buffers=2, num_warps=num_warps,
                                        out_scale=torch.zeros(gm, n // 64, dtype=torch.uint8,
                                                              device="cuda"), epilogue="swiglu_mxfp4", mixed_m=mixed_m)
    rows = sum(splits)
    assert torch.equal(q[:rows], q_want[:rows]) and torch.equal(s[:rows], s_want[:rows])
    gen = torch.Generator(device="cuda").manual_seed(2)
    xn, xsn = _random_weights(1, gm, k, gen)
    wn, wsn = _random_weights(len(splits), n, k, gen)
    xd = _dequant(xn[0][:rows], xsn[0][:rows])
    expert = torch.repeat_interleave(torch.arange(len(splits), device="cuda"), split_sizes.long())
    gu = torch.cat([(xd[expert == e] @ _dequant(wn[e], wsn[e]).T) for e in range(len(splits))]).to(torch.bfloat16)
    g, u = gu.float()[:, :n // 2], gu.float()[:, n // 2:]
    ref = _fake_quant(g / (1.0 + torch.exp2(g * -1.4426950408889634)) * u)
    _assert_close(_dequant(q[:rows], s[:rows]), ref)


def _weights_beyond_2gib(n, k, gen):
    """Preshuffled MXFP4 weights [E, n, k / 2] just over 2 GiB with random values in the last expert only, placed 2 GiB
    into a zeroed buffer: an expert offset that wraps in 32 bits lands in the zeroed pad (a wrong result instead of a
    page fault). Also returns the last expert's natural weights and scales."""
    from triton.tlx.ops.kernels.grouped_gemm_mxfp import gfx1250 as grouped

    per_expert = n * k // 2
    E = (1 << 31) // per_expert + 2
    pad = 1 << 31
    backing = torch.zeros(pad + E * per_expert, dtype=torch.uint8, device="cuda")
    w = backing[pad:].view(E, n, k // 2)
    wn, wsn = _random_weights(1, n, k, gen)
    w[-1:].copy_(grouped.preshuffle_grouped_weight(wn))
    ws = torch.zeros((E, n // 128, k // 32 * 128), dtype=torch.uint8, device="cuda")
    ws[-1:].copy_(grouped.preshuffle_grouped_weight_scale(wsn))
    return w, ws, wn[0], wsn[0]


@requires_gfx1250
@pytest.mark.parametrize("path", ["small_slot_table", "small_slot_table_a8w4", "grouped_device_loop"])
def test_grouped_gemm_mxfp_w4a4_weights_beyond_2gib(path):
    """Rows routed to an expert whose weights start past 2 GiB (the expert offset needs 64 bits), through the
    small-workgroup GEMM's slot-table tiles (MXFP4 or MXFP8 activations) and the 128-row GEMM's device-side group loop
    (no tile map)."""
    from triton.tlx.ops.kernels.grouped_gemm_mxfp import gfx1250 as grouped
    from triton.tlx.ops.kernels.grouped_gemm_mxfp import gfx1250_small as small

    n, k, rows = 8192, 4096, 33
    gen = torch.Generator(device="cuda").manual_seed(5)
    w, ws, wn, wsn = _weights_beyond_2gib(n, k, gen)
    E = w.shape[0]
    x, xs = _random_weights(1, rows, k, gen)
    x, xs = x[0], xs[0]
    counts = torch.zeros(E, dtype=torch.int32, device="cuda")
    counts[-1] = rows
    out = torch.zeros(rows, n, dtype=torch.bfloat16, device="cuda")
    tiles = small.SlotTiles(counts, torch.arange(rows, dtype=torch.int32, device="cuda"), rows, 32, 1, True)
    if path == "small_slot_table_a8w4":
        x8 = torch.randn(rows, k, device="cuda", generator=gen).mul(64).to(torch.float8_e4m3fn)
        small.grouped_gemm_mxfp_a8w4_small(x8, xs, w, ws, tiles, out)
        _assert_close(out, _dequant8(x8, xs) @ _dequant(wn, wsn).T)
        return
    if path == "small_slot_table":
        small.grouped_gemm_mxfp_w4a4_small(x, xs, w, ws, tiles, out)
    else:
        grouped.grouped_gemm_mxfp(x, xs, w, ws, counts, out=out, w_preshuffled=True, w_scale_preshuffled=True)
    _assert_close(out, _dequant(x, xs) @ _dequant(wn, wsn).T)


def _grouped_a8_inputs(splits, n, k, gen, swiglu=False):
    """``_grouped_inputs`` with MXFP8 activations; also returns the natural weights for the reference."""
    from triton.tlx.ops.kernels.grouped_gemm_mxfp import gfx1250 as grouped

    gm = sum(splits) + 24
    x = torch.randn(gm, k, device="cuda", generator=gen).mul(64).to(torch.float8_e4m3fn)
    xs = torch.randint(118, 122, (gm, k // 32), dtype=torch.uint8, device="cuda", generator=gen)
    w, ws = _random_weights(len(splits), n, k, gen)
    wp, wsp = (grouped.permute_w13_for_swiglu_mxfp4(w), grouped.permute_w13_for_swiglu_mxfp4(ws)) if swiglu else (w, ws)
    split_sizes = torch.tensor(splits, dtype=torch.int32, device="cuda")
    return (x, xs, grouped.preshuffle_grouped_weight(wp), grouped.preshuffle_grouped_weight_scale(wsp), split_sizes, gm,
            w, ws)


def _grouped_a8_reference(x, xs, w, ws, splits):
    rows = sum(splits)
    xd = _dequant8(x[:rows], xs[:rows])
    expert = torch.repeat_interleave(torch.arange(len(splits), device="cuda"),
                                     torch.tensor(splits, device="cuda").long())
    return torch.cat([xd[expert == e] @ _dequant(w[e], ws[e]).T for e in range(len(splits))])


@requires_gfx1250
@pytest.mark.parametrize("splits", _SPLITS, ids=["mixed", "empty", "full"])
@pytest.mark.parametrize("block_m", [16, 32])
@pytest.mark.parametrize("block_n, block_k, num_buffers, num_warps", [(128, 128, 2, 2), (128, 128, 3, 2),
                                                                      (256, 256, 2, 4), (128, 256, 2, 2)])
def test_grouped_gemm_mxfp_a8w4_small_matches_reference(splits, block_m, block_n, block_k, num_buffers, num_warps):
    """The small-workgroup decode GEMM with MXFP8 activations: every product is exact in fp32, so only the summation
    order separates it from the fp32 reference."""
    from triton.tlx.ops.kernels.grouped_gemm_mxfp import gfx1250 as grouped
    from triton.tlx.ops.kernels.grouped_gemm_mxfp.gfx1250_small import grouped_gemm_mxfp_a8w4_small

    n, k = 1024, 2048
    x, xs, w, ws, split_sizes, gm, wn, wsn = _grouped_a8_inputs(splits, n, k,
                                                                torch.Generator(device="cuda").manual_seed(1))
    got = grouped_gemm_mxfp_a8w4_small(x, xs, w, ws,
                                       grouped.prepare_grouped_gemm_mxfp(split_sizes, gm, block_m=block_m),
                                       torch.zeros(gm, n, dtype=torch.bfloat16, device="cuda"), block_n=block_n,
                                       block_k=block_k, num_buffers=num_buffers, num_warps=num_warps)
    rows = sum(splits)
    if rows:
        ref = _grouped_a8_reference(x, xs, wn, wsn, splits).to(torch.bfloat16)
        assert (got[:rows].float() - ref.float()).abs().max() <= 1e-2 * ref.float().abs().max()
        _assert_close(got[:rows], ref)


@requires_gfx1250
@pytest.mark.parametrize("block_m, num_warps, block_k, num_buffers", [(16, 4, 256, 2), (32, 4, 256, 2), (16, 2, 256, 2),
                                                                      (16, 4, 128, 3)])
def test_grouped_gemm_mxfp_a8w4_small_swiglu_epilogue(block_m, num_warps, block_k, num_buffers):
    """The fused SwiGLU + MXFP8 epilogue matches the unfused reference: BF16 gate / up, fp32 SiLU * up, MXFP8."""
    from triton.tlx.ops.kernels.grouped_gemm_mxfp import gfx1250 as grouped
    from triton.tlx.ops.kernels.grouped_gemm_mxfp.gfx1250_small import grouped_gemm_mxfp_a8w4_small

    n, k, splits = 1024, 2048, _SPLITS[0]
    x, xs, w, ws, split_sizes, gm, wn, wsn = _grouped_a8_inputs(splits, n, k,
                                                                torch.Generator(device="cuda").manual_seed(2),
                                                                swiglu=True)
    q, s = grouped_gemm_mxfp_a8w4_small(x, xs, w, ws,
                                        grouped.prepare_grouped_gemm_mxfp(split_sizes, gm, block_m=block_m),
                                        torch.zeros(gm, n // 2, dtype=torch.float8_e4m3fn, device="cuda"), block_n=256,
                                        block_k=block_k, num_buffers=num_buffers, num_warps=num_warps,
                                        out_scale=torch.zeros(gm, n // 64, dtype=torch.uint8,
                                                              device="cuda"), epilogue="swiglu_mxfp8")
    rows = sum(splits)
    gu = _grouped_a8_reference(x, xs, wn, wsn, splits).to(torch.bfloat16).float()
    g, u = gu[:, :n // 2], gu[:, n // 2:]
    ref = _fake_quant8(g / (1.0 + torch.exp2(g * -1.4426950408889634)) * u)
    _assert_close(_dequant8(q[:rows], s[:rows]), ref)


@requires_gfx1250
@pytest.mark.parametrize("T, start, use_norm, routed_rows", [(16, 0, False, None), (40, 64, True, None),
                                                             (300, 64, True, 300), (300, 0, False, 100),
                                                             (1024, 0, True, None)])
@pytest.mark.parametrize("slot_layout", [False, True], ids=["packed", "slots"])
def test_moe_mxfp4_a8w4_gfx1250_matches_reference(weights, T, start, use_norm, routed_rows, slot_layout):
    w13, s13, w2, s2, norm = weights
    gen = torch.Generator(device="cuda").manual_seed(T)
    x, wts, ids = _routing(T, gen)
    norm = norm if use_norm else None
    got = moe_mxfp4_a8w4(x, wts, ids, *prepare_moe_mxfp4_w4a4_weights(w13, s13, w2, s2), expert_start=start,
                         post_norm_weight=norm, post_norm_eps=1e-8, post_norm_gain=1.0, routed_rows=routed_rows,
                         slot_layout=slot_layout, weight_layout="prepared")
    _assert_close(got, _reference(x, wts, ids, w13, s13, w2, s2, start, norm, 1e-8, 1.0, a8=True, serving=True))


@requires_gfx1250
@pytest.mark.parametrize("slot_layout", [False, True], ids=["packed", "slots"])
def test_moe_mxfp4_a8w4_gfx1250_no_local_routes(weights, slot_layout):
    ids = (torch.arange(9 * _TOPK, device="cuda", dtype=torch.int32).reshape(9, _TOPK) % 8) + 100
    x = torch.randn(9, _K, device="cuda").to(torch.bfloat16)
    wts = torch.full((9, _TOPK), 1.0 / _TOPK, device="cuda")
    got = moe_mxfp4_a8w4(x, wts, ids, *prepare_moe_mxfp4_w4a4_weights(*weights[:4]), expert_start=0,
                         slot_layout=slot_layout, weight_layout="prepared")
    assert torch.equal(got, torch.zeros_like(got))
    got = moe_mxfp4_a8w4(x, wts, ids, *_shuffle16_weights(*weights[:4]), expert_start=0, slot_layout=slot_layout)
    assert torch.equal(got, torch.zeros_like(got))


@requires_gfx1250
@pytest.mark.parametrize("T, start, use_norm, routed_rows", [(40, 0, False, 40), (64, 64, True, 64),
                                                             (16, 0, False, None), (40, 64, True, None),
                                                             (300, 0, False, 100), (1024, 0, True, None)])
@pytest.mark.parametrize("slot_layout", [False, True, None], ids=["packed", "slots", "auto"])
def test_moe_mxfp4_a8w4_gfx1250_shuffle16_layout(weights, T, start, use_norm, routed_rows, slot_layout):
    """The default A8W4 op reads serving's shuffle16 weights in place and matches serving's numerics (RoundUp MXFP8
    scales, fp32 SwiGLU, serving's finalize rounding); the cases cover each shuffle16 tile config."""
    w13, s13, w2, s2, norm = weights
    gen = torch.Generator(device="cuda").manual_seed(T)
    x, wts, ids = _routing(T, gen)
    norm = norm if use_norm else None
    got = moe_mxfp4_a8w4(x, wts, ids, *_shuffle16_weights(w13, s13, w2, s2), expert_start=start, post_norm_weight=norm,
                         post_norm_eps=1e-8, post_norm_gain=1.0, routed_rows=routed_rows, slot_layout=slot_layout)
    _assert_close(
        got, _reference(x, wts, ids, w13, s13, w2, s2, start, norm, 1e-8, 1.0, a8=True, serving=True,
                        serving_a8w4=True))


@requires_gfx1250
@pytest.mark.parametrize("T, start, use_norm, slot_layout", [(2048, 0, True, None), (2048, 64, False, False),
                                                             (3072, 64, True, None)])
def test_moe_mxfp4_a8w4_gfx1250_prefill(weights, T, start, use_norm, slot_layout):
    """From 8192 slots the default A8W4 op runs the 128-row prefill GEMMs (tile-blocked FC1 output scales) and matches
    serving's numerics: the list-row path and the routed path up to 16384 slots (one finalize launch), the routed
    path with the listed heavy-token finalize above."""
    w13, s13, w2, s2, norm = weights
    gen = torch.Generator(device="cuda").manual_seed(T + start)
    x, wts, ids = _routing(T, gen)
    norm = norm if use_norm else None
    got = moe_mxfp4_a8w4(x, wts, ids, *_shuffle16_weights(w13, s13, w2, s2), expert_start=start, post_norm_weight=norm,
                         post_norm_eps=1e-8, post_norm_gain=1.0, slot_layout=slot_layout)
    _assert_close(
        got, _reference(x, wts, ids, w13, s13, w2, s2, start, norm, 1e-8, 1.0, a8=True, serving=True,
                        serving_a8w4=True))


@requires_gfx1250
@pytest.mark.parametrize("T", [1024, 2048, 4096])
def test_moe_mxfp4_a8w4_prefill_ep8(weights, monkeypatch, T):
    """Exercise default list and packed dispatch against generic prefill on the same inputs."""
    from triton.tlx.ops.kernels.moe_mxfp import gfx1250_w4a4 as moe

    w13, s13, w2, s2, norm = weights
    packed = _shuffle16_weights(w13[:32], s13[:32], w2[:32], s2[:32])
    x, scores, ids = _routing(T, torch.Generator(device="cuda").manual_seed(T))
    calls = []
    select = moe._a8w4_prefill_configs

    def record(*args, **kwargs):
        cfg = select(*args, **kwargs)
        calls.append(cfg)
        return cfg

    def run():
        return moe.moe_mxfp4_a8w4(x, scores, ids, *packed, expert_start=32,
                                  post_norm_weight=norm if T != 2048 else None)

    monkeypatch.setattr(moe, "_a8w4_prefill_configs", record)
    actual = run()
    assert len(calls) == 1
    for cfg in calls[0]:
        assert cfg.get("tail32", False) == (T == 1024)
        assert cfg["m_group"] == (16 if T <= 2048 else 1)
    monkeypatch.setattr(moe, "_a8w4_prefill_configs", lambda *args, **kwargs: None)
    torch.testing.assert_close(actual, run(), rtol=0, atol=0)


@requires_gfx1250
def test_moe_mxfp4_a8w4_gfx1250_prefill_h_not_256(weights):
    """With H not a multiple of 256 (FC2's prefill tile), 8192 slots keep the small-tile configs."""
    w13, s13 = weights[:2]
    w2, s2 = _random_weights(_E, 384, _I, torch.Generator(device="cuda").manual_seed(5))
    x, wts, ids = _routing(1024, torch.Generator(device="cuda").manual_seed(6))
    got = moe_mxfp4_a8w4(x, wts, ids, *_shuffle16_weights(w13, s13, w2, s2), expert_start=0, routed_rows=100)
    _assert_close(
        got, _reference(x, wts, ids, w13, s13, w2, s2, 0, None, 1e-8, 1.0, a8=True, serving=True, serving_a8w4=True))


@requires_gfx1250
def test_grouped_gemm_mxfp_a8w4_small_blocked_scales_rejects_n():
    """The tile-blocked SwiGLU scales need whole 8-byte pieces per row: N % 512 == 0."""
    from triton.tlx.ops.kernels.grouped_gemm_mxfp import gfx1250 as grouped
    from triton.tlx.ops.kernels.grouped_gemm_mxfp.gfx1250_small import grouped_gemm_mxfp_a8w4_small

    n, k = 256, 512
    x, xs, w, ws, split_sizes, gm, wn, wsn = _grouped_a8_inputs((100, ), n, k,
                                                                torch.Generator(device="cuda").manual_seed(7),
                                                                swiglu=True)
    with pytest.raises(ValueError, match="N % 512 == 0"):
        grouped_gemm_mxfp_a8w4_small(x, xs, _shuffle16_weight(wn), _n32k4_scale(wsn),
                                     grouped.prepare_grouped_gemm_mxfp(split_sizes, gm, block_m=128),
                                     torch.zeros(gm, n // 2, dtype=torch.float8_e4m3fn, device="cuda"),
                                     out_scale=torch.zeros(4 * 128, n // 64, dtype=torch.uint8, device="cuda"),
                                     epilogue="swiglu_mxfp8_interleaved", block_n=256, block_k=256, num_buffers=2,
                                     num_warps=4, tiles_per_warp=(1, 4), weight_cache="none", weight_layout="shuffle16",
                                     acc_epilogue=True, split_tdm=True, blocked_scales=True)


@requires_gfx1250
def test_moe_mxfp4_a8w4_rejects_mismatched_layout(weights):
    x, wts, ids = _routing(8, torch.Generator(device="cuda").manual_seed(0))
    with pytest.raises(ValueError, match="shuffle16 w13_scale"):
        moe_mxfp4_a8w4(x, wts, ids, *prepare_moe_mxfp4_w4a4_weights(*weights[:4]))
    with pytest.raises(ValueError, match="prepared w13_scale"):
        moe_mxfp4_a8w4(x, wts, ids, *_shuffle16_weights(*weights[:4]), weight_layout="prepared")


@requires_gfx1250
@pytest.mark.parametrize("block_m", [16, 32])
@pytest.mark.parametrize("block_n, block_k, num_buffers", [(128, 128, 4), (256, 128, 2), (256, 256, 2)])
def test_grouped_gemm_mxfp_a8w4_small_shuffle16_layout(block_m, block_n, block_k, num_buffers):
    """16x16-shuffled weights and n32k4 scales give the preshuffled layouts' result bit for bit: the same products
    in the same order."""
    from triton.tlx.ops.kernels.grouped_gemm_mxfp import gfx1250 as grouped
    from triton.tlx.ops.kernels.grouped_gemm_mxfp.gfx1250_small import grouped_gemm_mxfp_a8w4_small

    n, k = 1024, 2048
    x, xs, w, ws, split_sizes, gm, wn, wsn = _grouped_a8_inputs(_SPLITS[0], n, k,
                                                                torch.Generator(device="cuda").manual_seed(3))
    tm = grouped.prepare_grouped_gemm_mxfp(split_sizes, gm, block_m=block_m)
    kw = dict(block_n=block_n, block_k=block_k, num_buffers=num_buffers, num_warps=4, weight_cache=".cv")
    want = grouped_gemm_mxfp_a8w4_small(x, xs, w, ws, tm, torch.zeros(gm, n, dtype=torch.bfloat16, device="cuda"), **kw)
    got = grouped_gemm_mxfp_a8w4_small(x, xs, _shuffle16_weight(wn), _n32k4_scale(wsn), tm,
                                       torch.zeros(gm, n, dtype=torch.bfloat16, device="cuda"),
                                       weight_layout="shuffle16", **kw)
    rows = sum(_SPLITS[0])
    assert torch.equal(got[:rows], want[:rows])
    with pytest.raises(ValueError, match="needs a weight_cache policy"):
        grouped_gemm_mxfp_a8w4_small(x, xs, _shuffle16_weight(wn), _n32k4_scale(wsn), tm,
                                     torch.zeros(gm, n, dtype=torch.bfloat16, device="cuda"), weight_layout="shuffle16",
                                     **dict(kw, weight_cache=""))


@requires_gfx1250
@pytest.mark.parametrize("a8", [False, True], ids=["w4a4", "a8w4"])
@pytest.mark.parametrize("slot_layout", [False, True], ids=["packed", "slots"])
def test_moe_mxfp4_prepared_concurrent_streams(weights, a8, slot_layout):
    """Calls share no state across streams: two routings (small-tile and, for W4A4, 128-row paths) run concurrently on
    two streams, each bit for bit equal to its call alone."""
    w13, s13, w2, s2, norm = weights
    prepared = prepare_moe_mxfp4_w4a4_weights(w13, s13, w2, s2)

    def run(x, wts, ids, out=None):
        if a8:
            return moe_mxfp4_a8w4(x, wts, ids, *prepared, post_norm_weight=norm, out=out, slot_layout=slot_layout,
                                  weight_layout="prepared")
        return moe_mxfp4_w4a4(x, wts, ids, *prepared, weights_prepared=True, post_norm_weight=norm, out=out,
                              slot_layout=slot_layout)

    gen = torch.Generator(device="cuda").manual_seed(11)
    inputs = [_routing(T, gen) for T in (40, 300)]
    want = [run(*inp) for inp in inputs]
    outs = [[torch.empty_like(w) for _ in range(8)] for w in want]
    streams = [torch.cuda.Stream(), torch.cuda.Stream()]
    for s in streams:
        s.wait_stream(torch.cuda.current_stream())
    for i in range(8):
        for s, inp, o in zip(streams, inputs, outs):
            with torch.cuda.stream(s):
                run(*inp, out=o[i])
    torch.cuda.synchronize()
    for w, o in zip(want, outs):
        assert all(torch.equal(got, w) for got in o)


@requires_gfx1250
@pytest.mark.parametrize("T, E, start, block_m", [(40, 32, 0, 16), (512, 32, 7, 32), (1024, 32, 0, 32),
                                                  (128, 256, 0, 16), (2048, 64, 3, 128)])
def test_moe_mxfp4_route_tiles_matches_atomic_route(T, E, start, block_m):
    """The one-launch routing (per-expert histogram, no atomics) gives the atomic count's per-expert counts and tile
    map, ranks each expert's slots in slot order, and marks remote slots -1 (two scan chunks above 4096 slots)."""
    from triton.tlx.ops.kernels.moe_mxfp import gfx1250 as a16w4
    from triton.tlx.ops.kernels.moe_mxfp import gfx1250_w4a4 as w4a4

    gen = torch.Generator(device="cuda").manual_seed(T + E)
    ids = torch.rand(T, _E_TOTAL, device="cuda", generator=gen).argsort(dim=1)[:, :_TOPK].to(torch.int32).contiguous()
    n = T * _TOPK
    pos, counts, (meta0, meta1, count, max_tiles, group_base) = w4a4._route(ids, start, E, n, block_m)
    local = ids.flatten().long() - start
    is_local = (local >= 0) & (local < E)
    assert torch.equal(counts, torch.bincount(local[is_local], minlength=E).int())
    want_pos = torch.full((n, ), -1, dtype=torch.int32, device="cuda")
    for e in range(E):
        slots = torch.nonzero(local == e).flatten()
        want_pos[slots] = torch.arange(len(slots), dtype=torch.int32, device="cuda")
    assert torch.equal(pos, want_pos)
    ref = a16w4._tile_map(counts.clone(), n, block_m)
    tiles = int(ref[2][0])
    assert torch.equal(count, ref[2]) and torch.equal(group_base, ref[4])
    assert torch.equal(meta0[:tiles], ref[0][:tiles]) and torch.equal(meta1[:tiles], ref[1][:tiles])
