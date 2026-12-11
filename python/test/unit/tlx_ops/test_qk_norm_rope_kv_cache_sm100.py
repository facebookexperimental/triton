"""Public ``tlx.ops.qk_norm_rope_kv_cache`` coverage for sm100."""

import pytest
import torch
import triton
import triton.language as tl

from triton._internal_testing import is_blackwell
from triton.tlx.ops import InvalidInput, UnsupportedBackward, qk_norm_rope_kv_cache
from triton.tlx.ops._catalog import CATALOG
from triton.tlx.ops.kernels.fused.qk_norm_rope_kv_cache import sm100
from triton.tlx.ops.kernels.fused.qk_norm_rope_kv_cache._shapes import (CORRECTNESS_SHAPES, QKNormRopeShape,
                                                                        head_sum_squares_sm100, inputs, label,
                                                                        reference)

requires_sm100 = pytest.mark.skipif(not is_blackwell(), reason="Requires sm100")
# One rank of 32 query and 4 KV heads of 64, a 64-slot page and FP32 RoPE, as served with trtllm-gen attention.
PRODUCTION = (32, 4, 64)
SERVED = dict(page=64, rope_bf16=False)


@triton.jit
def _rsqrt_kernel(X, Y, N, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(Y + offs, tl.rsqrt(tl.load(X + offs, mask=offs < N)), mask=offs < N)


def hw_rsqrt(x):
    """The hardware reciprocal square root the op uses."""
    x = x.contiguous()
    y = torch.empty_like(x)
    _rsqrt_kernel[(triton.cdiv(x.numel(), 1024), )](x, y, x.numel(), BLOCK=1024)
    return y


def _bits(x):
    return x.view(torch.uint8) if x.element_size() == 1 else x.view(torch.int16)


def _shape(T, rope, remap, q_fp8, heads=PRODUCTION, page=64, rope_bf16=False):
    return QKNormRopeShape(T, *heads, rope, remap, q_fp8, page, rope_bf16)


def _exact_reference(args, rope_bf16):
    return reference(**args, rope_bf16=rope_bf16, rsqrt=hw_rsqrt, sum_squares=head_sum_squares_sm100, rope_fma=True)


def _run(args, **kw):
    """The op on clones of the caches; returns ``(q_out, k_cache, v_cache)``."""
    args = dict(args, k_cache=args["k_cache"].clone(), v_cache=args["v_cache"].clone(), **kw)
    q = qk_norm_rope_kv_cache(**args)
    return q, args["k_cache"], args["v_cache"]


def _check(shape, args=None, **kw):
    """The op equals the exact reference bit for bit."""
    args = inputs(shape) if args is None else args
    got = _run(args, rope_bf16=shape.rope_bf16, **kw)
    _assert_equal(got, _exact_reference(args, shape.rope_bf16))
    return got


def _assert_equal(got, ref):
    for g, r, name in zip(got, ref, ("q", "k_cache", "v_cache")):
        assert g.dtype == r.dtype and g.shape == r.shape, name
        diff = int((_bits(g) != _bits(r)).sum())
        assert diff == 0, f"{name}: {diff} of {g.numel()} differ"


def _assert_close(got, ref, max_fraction):
    """Equal up to one rounding step of the output dtype, in at most ``max_fraction`` of the elements."""
    for g, r, name in zip(got, ref, ("q", "k_cache", "v_cache")):
        assert g.dtype == r.dtype and g.shape == r.shape, name
        differ = _bits(g) != _bits(r)
        assert differ.float().mean() <= max_fraction, name
        gi, ri = _bits(g).int(), _bits(r).int()
        assert ((gi - ri).abs()[differ] <= 1).all(), f"{name}: more than one rounding step apart"


def test_catalog_entry():
    specs = [spec for spec in CATALOG if (spec.op, spec.arch) == ("qk_norm_rope_kv_cache", "sm100")]
    assert len(specs) == 1
    spec, = specs
    assert spec.dtypes == frozenset({"bfloat16"})
    assert not spec.supports_backward
    for dims in ({"HQ": 32, "HK": 4, "D": 64}, {"HQ": 16, "HK": 2, "D": 64}, {"HQ": 16, "HK": 16, "D": 256}):
        assert spec.accepts(dims)
    for dims in ({"HQ": 12, "HK": 2, "D": 64}, {"HQ": 16, "HK": 2, "D": 96}, {"HQ": 16, "HK": 2, "D":
                                                                              8}, {"HQ": 32, "HK": 2, "D": 256}):
        assert not spec.accepts(dims)


@requires_sm100
@pytest.mark.parametrize("shape", CORRECTNESS_SHAPES, ids=label)
def test_shapes_bitwise(shape):
    # The order of every sum is written out in the kernel, so every head shape is exact.
    _check(shape)


@requires_sm100
@pytest.mark.parametrize("T", [1, 2, 5, 64, 1000, 8356])
@pytest.mark.parametrize("rope,remap,q_fp8,rope_bf16", [(True, False, True, False), (False, False, True, False),
                                                        (True, True, False, True), (True, False, False, False),
                                                        (False, True, True, False)])
def test_token_counts_and_modes(T, rope, remap, q_fp8, rope_bf16):
    shape = _shape(T, rope, remap, q_fp8, rope_bf16=rope_bf16)
    _check(shape, inputs(shape, seed=T))


@requires_sm100
@pytest.mark.parametrize("heads", [(16, 2, 64), (8, 1, 128), (64, 8, 16), (4, 4, 256), (1, 1, 32)])
def test_head_shapes(heads):
    for rope_bf16 in (False, True):
        _check(_shape(37, True, False, True, heads=heads, page=16, rope_bf16=rope_bf16))


@requires_sm100
@pytest.mark.parametrize("heads", [(64, 8, 64), (16, 16, 256), (4, 4, 256)])
@pytest.mark.parametrize("rope", [True, False])
def test_long_grid_head_shapes(heads, rope):
    # Long grids take one token of all query heads (up to 4096 elements) per program with 2 warps.
    assert sm100._config(3000, *heads, 148)[4] == 2
    _check(_shape(3000, rope, False, True, heads=heads))


@requires_sm100
@pytest.mark.parametrize("rope,q_fp8", [(True, True), (False, False)])
@pytest.mark.parametrize("heads", [PRODUCTION, (8, 2, 128)])
def test_head_sums_in_fixed_order(rope, q_fp8, heads):
    # Elements spread over 2**-12 .. 2**12 make the per-head sums depend on the summation order.
    shape = _shape(4096, rope, False, q_fp8, heads=heads)
    args = inputs(shape, seed=5)
    gen = torch.Generator(device="cuda").manual_seed(5)
    for name in ("q", "k"):
        x = args[name]
        x.mul_(torch.exp2(torch.randint(-12, 13, x.shape, device="cuda", generator=gen)).to(x.dtype))
    _check(shape, args)


@requires_sm100
@pytest.mark.parametrize("k_scale,v_scale", [(0.5, 2.0), (0.25, 0.125)])
def test_power_of_two_scales(k_scale, v_scale):
    shape = _shape(300, True, True, True)
    _check(shape, inputs(shape, k_scale=k_scale, v_scale=v_scale))


@requires_sm100
def test_other_scales():
    # K and V are divided exactly; the FP8 q uses the hardware reciprocal of q_out_scale, the reference divides.
    shape = _shape(300, True, False, True)
    args = inputs(shape, k_scale=0.37, v_scale=1.7)
    got = _run(args, rope_bf16=False)
    ref = _exact_reference(args, False)
    _assert_equal(got[1:], ref[1:])
    _assert_close(got[:1], ref[:1], max_fraction=0.01)


@requires_sm100
@pytest.mark.parametrize("rope,remap,q_fp8", [(True, True, False), (True, False, True), (False, True, True)])
def test_without_kv_scales(rope, remap, q_fp8):
    # No k_scale and v_scale: K and V are converted unscaled, the same as with unit scales.
    shape = _shape(300, rope, remap, q_fp8)
    args = inputs(shape)
    unscaled = dict(args, k_scale=None, v_scale=None)
    got = _check(shape, unscaled)
    _assert_equal(got, _run(args, rope_bf16=False))


@requires_sm100
def test_rope_fp32_differs_from_bf16():
    args = inputs(_shape(300, True, False, False))
    assert (_bits(_run(args, rope_bf16=False)[0]) != _bits(_run(args, rope_bf16=True)[0])).any()


@requires_sm100
def test_saturation():
    shape = _shape(64, True, False, True)
    args = inputs(shape)
    v = args["v"]
    v[:, :4] = torch.tensor([500.0, -1e4, 448.0, -464.0], device="cuda", dtype=torch.bfloat16)
    got = _check(shape, args)
    s = args["slot_mapping"][0]
    row = _bits(got[2][s // 64, s % 64].flatten()[:4]).tolist()
    assert row == [0x7E, 0xFE, 0x7E, 0xFE]


@requires_sm100
def test_q_fp8_saturates_and_maps_nan_to_min():
    # q * 64 passes 448; a NaN head of q turns into -448, as a clamp with max(x, -448) first does.
    shape = _shape(64, True, False, True)
    args = inputs(shape, k_scale=2.0**-6, v_scale=2.0**-6)
    args["q"][3, 64:128] = float("nan")
    got = _check(shape, args)
    q = got[0].float()
    assert (q == 448).any() and (q == -448).any()
    assert (_bits(got[0][3, 64:128]) == 0xFE).all()


@requires_sm100
def test_skipped_slots_leave_cache_untouched():
    shape = _shape(100, True, True, False)
    args = inputs(shape)
    args["slot_mapping"][:10] = -1
    sentinel = torch.full_like(args["k_cache"], 3.0)
    args = dict(args, k_cache=sentinel, v_cache=sentinel.clone())
    got = _check(shape, args)
    slots = args["slot_mapping"].long()
    slots = torch.where(slots >= 0, args["slot_remap"].long()[slots.clamp_min(0)], slots)
    written = torch.zeros(args["k_cache"].shape[:2], dtype=torch.bool, device="cuda").flatten()
    written[slots[slots >= 0]] = True
    assert (slots < 0).sum() > 10  # padding and the remap's -1 entries
    for cache in got[1:]:
        assert (cache.flatten(0, 1)[~written].float() == 3.0).all()


def _pool(slots, row, layers=1, layer=0):
    """A flat FP8 KV pool of ``slots`` rows of ``row`` elements per layer, stored as uint8 as serving pools are, with
    ``layers`` layers interleaved in each row; the ``layer`` slice as ``(slots, row)`` FP8."""
    buf = torch.full((slots, layers * row), 0x38, device="cuda", dtype=torch.uint8)  # 0x38 is 1.0
    return buf, buf.view(torch.float8_e4m3fn)[:, layer * row:(layer + 1) * row]


@requires_sm100
@pytest.mark.parametrize("page", [1, 16, 64])
@pytest.mark.parametrize("T", [1, 33])
def test_token_major_pool(page, T):
    # A token-major pool (num_slots, kv_heads * head_dim) with slot 0 for padding tokens, viewed as
    # (num_slots / page, page, kv_heads, head_dim): the layout trtllm-gen attention reads through an HND view.
    HQ, HK, D = PRODUCTION
    shape = _shape(T, True, False, True)
    args = inputs(shape, seed=T)
    slots = 64 * 40
    k_buf, k_flat = _pool(slots, HK * D)
    v_buf, v_flat = _pool(slots, HK * D)
    slot_mapping = torch.randperm(slots - 64, device="cuda")[:T] + 64
    slot_mapping[T // 2] = 0  # a padding token writes the reserved slot 0
    k_ref, v_ref = k_flat.clone(), v_flat.clone()
    ref = _exact_reference(
        dict(args, k_cache=k_ref.view(-1, 1, HK, D), v_cache=v_ref.view(-1, 1, HK, D), slot_mapping=slot_mapping,
             inplace=True), False)
    q = qk_norm_rope_kv_cache(
        **dict(args, k_cache=k_flat.view(-1, page, HK, D), v_cache=v_flat.view(-1, page, HK, D),
               slot_mapping=slot_mapping), rope_bf16=False)
    _assert_equal((q, k_flat, v_flat), (ref[0], k_ref, v_ref))
    assert (_bits(k_flat[slot_mapping.long()]) != 0x38).any(dim=-1).all()


@requires_sm100
def test_layer_interleaved_pool():
    # Pools that keep every layer of a token in one row: a layer's slots are HK * D wide with a longer slot stride.
    HQ, HK, D = PRODUCTION
    shape = _shape(48, True, False, True)
    args = inputs(shape)
    k_buf, k_flat = _pool(1024, HK * D, layers=3, layer=1)
    v_buf, v_flat = _pool(1024, HK * D, layers=3, layer=1)
    slot_mapping = torch.randperm(1024, device="cuda")[:48]
    k_before, v_before = k_buf.clone(), v_buf.clone()
    q = qk_norm_rope_kv_cache(
        **dict(args, k_cache=k_flat.view(-1, 1, HK, D), v_cache=v_flat.view(-1, 1, HK, D), slot_mapping=slot_mapping),
        rope_bf16=False)
    k_ref, v_ref = k_before.view(torch.float8_e4m3fn)[:, HK * D:2 * HK * D], v_before.view(
        torch.float8_e4m3fn)[:, HK * D:2 * HK * D]
    ref = _exact_reference(
        dict(args, k_cache=k_ref.view(-1, 1, HK, D), v_cache=v_ref.view(-1, 1, HK, D), slot_mapping=slot_mapping,
             inplace=True), False)
    _assert_equal((q, k_buf, v_buf), (ref[0], k_before, v_before))


def _served_unfused(qkv_q, k, v, positions, cos_sin_cache, eps):
    """The two kernels this op replaces in serving, in torch: per-head RMSNorm and FP32 RoPE on BF16 values (each
    rounded to BF16), then the FP8 conversion of q, k and v with unit scales, saturating."""
    D = cos_sin_cache.shape[1]
    out = []
    cos, sin = cos_sin_cache[positions.long()].chunk(2, dim=-1)
    for t in (qkv_q, k):
        x = torch.nn.functional.rms_norm(t.reshape(-1, D), (D, ), None, eps).reshape(t.shape[0], -1, D // 2, 2)
        a, b = x[..., 0].float(), x[..., 1].float()
        c, s = cos[:, None, :], sin[:, None, :]
        out.append(torch.stack((a * c - b * s, a * s + b * c), -1).reshape(t.shape).to(torch.bfloat16))
    return [x.float().clamp(-448, 448).to(torch.float8_e4m3fn) for x in (out[0], out[1], v)]


@requires_sm100
def test_matches_served_unfused_kernels():
    # q_scale = 1, FP32 RoPE, q_out_scale = 1 and no KV scales: the computation of the unfused serving path, up to
    # the per-head summation order and FMA contraction (one FP8 step in a small fraction of the elements).
    HQ, HK, D = PRODUCTION
    shape = _shape(2048, True, False, True, page=1)
    args = inputs(shape)
    args = dict(args, q_scale=1.0, k_scale=None, v_scale=None, q_out_scale=torch.ones(1, device="cuda"))
    q, k_cache, v_cache = _run(args, rope_bf16=False)
    q_ref, k_ref, v_ref = _served_unfused(args["q"], args["k"], args["v"], args["positions"], args["cos_sin_cache"],
                                          args["eps"])
    live = args["slot_mapping"] >= 0
    s = args["slot_mapping"][live].long()
    got = (q[live], k_cache.view(-1, HK * D)[s], v_cache.view(-1, HK * D)[s])
    _assert_close(got, (q_ref[live], k_ref[live], v_ref[live]), max_fraction=0.002)


@requires_sm100
def test_int32_indices_and_q_out():
    shape = _shape(77, True, True, True)
    args = inputs(shape)
    ref = _exact_reference(args, False)
    q_out = torch.empty(77, 2048, device="cuda", dtype=torch.float8_e4m3fn)
    got = _run(args, positions=args["positions"].int(), slot_mapping=args["slot_mapping"].int(),
               slot_remap=args["slot_remap"].int(), q_out=q_out, rope_bf16=False)
    assert got[0].data_ptr() == q_out.data_ptr()
    _assert_equal(got, ref)


@requires_sm100
@pytest.mark.parametrize("offset", [8, 3])
def test_row_strided_q_and_cache_block_stride(offset):
    # A column slice at an odd offset is not 16-byte aligned, so the loads are narrower; the bits do not change.
    shape = _shape(50, True, False, False)
    args = inputs(shape)
    ref = _exact_reference(args, False)
    wide = torch.zeros(50, 4099, device="cuda", dtype=torch.bfloat16)
    wide[:, offset:offset + 2048] = args["q"]
    padded = lambda: torch.zeros(args["k_cache"].shape[0], 2, 64, 4, 64, device="cuda",  # noqa: E731
                                 dtype=torch.float8_e4m3fn)[:, 0]
    k_cache, v_cache = padded(), padded()
    q = qk_norm_rope_kv_cache(**dict(args, q=wide[:, offset:offset + 2048], k_cache=k_cache, v_cache=v_cache),
                              rope_bf16=False)
    _assert_equal((q, k_cache, v_cache), ref)


@requires_sm100
def test_batch_invariance():
    args = inputs(_shape(4096, True, True, False))
    full = _run(args, rope_bf16=False)[0]
    for lo, hi in ((0, 1), (1000, 1333)):
        part = dict(args, q=args["q"][lo:hi], k=args["k"][lo:hi], v=args["v"][lo:hi],
                    slot_mapping=args["slot_mapping"][lo:hi], positions=args["positions"][lo:hi])
        assert torch.equal(_bits(_run(part, rope_bf16=False)[0]), _bits(full[lo:hi]))


def test_tile_choice():
    # Short grids: one head-tile of the smallest query tile with at most 8 programs per SM (at most 4096 elements),
    # KV tiles of half as many rows (4 to 16), 4 warps. When that tile would cover a whole token: one token of all
    # query heads per program, KV programs of 1024 elements, 2 warps.
    config = sm100._config
    short8, short16, long = (1, 8, 1, 4, 4), (1, 16, 2, 4, 4), (1, 32, 4, 4, 2)
    tokens = (1, 64, 296, 297, 592, 593, 1184, 1185, 8356)
    expected = [short8, short8, short8, short16, short16, long, long, long, long]
    assert [config(T, 32, 4, 64, 148) for T in tokens] == expected
    assert config(320, 32, 4, 64, 148) == short16 and config(320, 32, 4, 64, 78) == long  # fewer SMs, larger tiles
    assert config(8356, 4, 4, 256, 148) == (1, 4, 1, 4, 2)
    assert config(5, 64, 8, 16, 148) == (1, 8, 1, 4, 4)  # KV tile of 4 rows: half of the 8 KV heads
    assert config(1, 1, 1, 16, 148) == (1, 1, 64, 1, 2)


@requires_sm100
@pytest.mark.parametrize("sms", [148, 78])
def test_launch_uses_device_sm_count(monkeypatch, sms):
    real, launched = sm100._qk_norm_rope_kv_cache_kernel, []

    class Spy:

        def __getitem__(self, grid):

            def launch(*args, **kwargs):
                launched.append((grid, args[-4:], kwargs["num_warps"]))
                return real[grid](*args, **kwargs)

            return launch

    monkeypatch.setattr(sm100, "_qk_norm_rope_kv_cache_kernel", Spy())
    monkeypatch.setattr(sm100, "_sm_count", lambda index: sms)
    shape = _shape(400, True, False, True)
    _check(shape)
    bt_q, hb_q, bt_kv, hb_kv, num_warps = sm100._config(400, 32, 4, 64, sms)
    grid = triton.cdiv(400, bt_kv) * (4 // hb_kv) + triton.cdiv(400, bt_q) * (32 // hb_q)
    assert launched == [((grid, ), (bt_q, hb_q, bt_kv, hb_kv), num_warps)]
    assert hb_q == (16 if sms == 148 else 32)


@requires_sm100
@pytest.mark.parametrize("tiles", [(1, 8, 1, 4, 4), (1, 16, 2, 4, 4), (1, 32, 4, 4, 2), (2, 32, 4, 4, 4),
                                   (1, 32, 16, 4, 4), (4, 8, 1, 2, 1), (1, 4, 2, 1, 2)])
def test_every_tile_gives_the_same_bits(monkeypatch, tiles):
    monkeypatch.setattr(sm100, "_config", lambda T, HQ, HK, D, sms: tiles)
    for shape in (_shape(77, True, True, True), _shape(300, False, False, False, rope_bf16=True)):
        _check(shape, inputs(shape, seed=3))


@requires_sm100
def test_zero_tokens():
    args = inputs(_shape(3, True, False, True))
    args = dict(args, q=args["q"][:0], k=args["k"][:0], v=args["v"][:0], slot_mapping=args["slot_mapping"][:0],
                positions=args["positions"][:0])
    q, k_cache, _ = _run(args)
    assert q.shape == (0, 2048) and q.dtype == torch.float8_e4m3fn
    assert torch.equal(_bits(k_cache), _bits(args["k_cache"]))


@requires_sm100
def test_graph_replay_with_new_inputs():
    # The inputs are rewritten by copy kernels right before the op in the graph, so the op's programmatic dependent
    # launch must wait for them.
    shape = _shape(16, True, True, True)
    first, second = inputs(shape, seed=1), inputs(shape, seed=2)
    args = dict(first, k_cache=first["k_cache"].clone(), v_cache=first["v_cache"].clone())
    q_out = torch.empty(16, 2048, device="cuda", dtype=torch.float8_e4m3fn)
    names = ("q", "k", "v", "positions", "slot_mapping", "slot_remap")
    staged = {name: second[name].clone() for name in names}
    qk_norm_rope_kv_cache(**args, q_out=q_out, rope_bf16=False)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for name in names:
            args[name].copy_(staged[name])
        qk_norm_rope_kv_cache(**args, q_out=q_out, rope_bf16=False)
    args["k_cache"].zero_()
    args["v_cache"].zero_()
    graph.replay()
    _assert_equal((q_out, args["k_cache"], args["v_cache"]), _exact_reference(second, False))


@triton.jit
def _late_copy_kernel(SRC, DST, N, BLOCK: tl.constexpr):
    """Lets dependent kernels launch at once, then copies after about 50 us."""
    tl.extra.cuda.gdc_launch_dependents()
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(SRC + offs, mask=offs < N)
    delay = tl.inline_asm_elementwise("nanosleep.u32 50000; mov.u32 $0, $1;", "=r,r", [offs], dtype=tl.int32,
                                      is_pure=False, pack=1)
    tl.store(DST + offs + (delay - offs), x, mask=offs < N)


@requires_sm100
def test_waits_for_the_previous_kernel():
    # The previous kernel triggers its dependents before it writes the op's input; the op must wait for it.
    shape = _shape(16, True, False, True)
    first, second = inputs(shape, seed=1), inputs(shape, seed=2)
    args = dict(first, k_cache=first["k_cache"].clone(), v_cache=first["v_cache"].clone())
    q = args["q"].contiguous()
    staged = second["q"].contiguous()
    q_out = torch.empty(16, 2048, device="cuda", dtype=torch.float8_e4m3fn)
    qk_norm_rope_kv_cache(**dict(args, q=q), q_out=q_out, rope_bf16=False)  # compiled before the pair below
    _late_copy_kernel[(triton.cdiv(q.numel(), 1024), )](staged, q, q.numel(), BLOCK=1024)
    qk_norm_rope_kv_cache(**dict(args, q=q), q_out=q_out, rope_bf16=False)
    _assert_equal((q_out, ), _exact_reference(dict(first, q=staged), False)[:1])


@requires_sm100
def test_side_stream():
    shape = _shape(64, True, False, True)
    args = inputs(shape)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        got = _run(args, rope_bf16=False)
    torch.cuda.current_stream().wait_stream(stream)
    _assert_equal(got, _exact_reference(args, False))


@requires_sm100
@pytest.mark.parametrize("dynamic", [False, True])
def test_torch_compile(dynamic):
    shape = _shape(40, True, True, True)
    args = inputs(shape)

    @torch.compile(dynamic=dynamic)  # the catalog lookup is a graph break
    def fn(q, k, v, k_cache, v_cache, slot_mapping, positions, cos_sin_cache, slot_remap, scale):
        return qk_norm_rope_kv_cache(q, k, v, k_cache, v_cache, slot_mapping, eps=args["eps"], q_scale=args["q_scale"],
                                     positions=positions, cos_sin_cache=cos_sin_cache, rope_bf16=False,
                                     slot_remap=slot_remap, k_scale=scale, v_scale=scale, q_out_scale=scale)

    for T in (40, 17) if dynamic else (40, ):
        a = inputs(_shape(T, True, True, True), seed=T)
        k_cache, v_cache = a["k_cache"].clone(), a["v_cache"].clone()
        q = fn(a["q"], a["k"], a["v"], k_cache, v_cache, a["slot_mapping"], a["positions"], a["cos_sin_cache"],
               a["slot_remap"], a["k_scale"])
        _assert_equal((q, k_cache, v_cache), _exact_reference(a, False))


@requires_sm100
def test_torch_compile_keeps_fp32_scalars():
    # Inductor passes eps and q_scale as FP64; the kernel still computes the norm in FP32, so the bits are eager's.
    shape = _shape(4096, True, False, True)
    args = inputs(shape, seed=5)
    gen = torch.Generator(device="cuda").manual_seed(5)
    for name in ("q", "k"):
        x = args[name]
        x.mul_(torch.exp2(torch.randint(-12, 13, x.shape, device="cuda", generator=gen)).to(x.dtype))

    @torch.compile(dynamic=False)
    def fn(q, k, v, k_cache, v_cache, slot_mapping, positions, cos_sin_cache, q_out_scale):
        return qk_norm_rope_kv_cache(q, k, v, k_cache, v_cache, slot_mapping, eps=args["eps"], q_scale=5.47,
                                     positions=positions, cos_sin_cache=cos_sin_cache, rope_bf16=False,
                                     q_out_scale=q_out_scale)

    k_cache, v_cache = args["k_cache"].clone(), args["v_cache"].clone()
    q = fn(args["q"], args["k"], args["v"], k_cache, v_cache, args["slot_mapping"], args["positions"],
           args["cos_sin_cache"], args["q_out_scale"])
    ref = _exact_reference(dict(args, q_scale=5.47, k_scale=None, v_scale=None), False)
    _assert_equal((q, k_cache, v_cache), ref)


@requires_sm100
def test_invalid_inputs():
    args = inputs(_shape(8, True, True, True))
    bad = [
        dict(q=args["q"].float()),
        dict(k=args["k"][:, :64]),
        dict(v=args["v"][:4]),
        dict(q=args["q"].t().contiguous().t()),
        dict(k_cache=args["k_cache"].to(torch.bfloat16)),
        dict(v_cache=args["v_cache"][:2]),
        dict(k_cache=args["k_cache"].transpose(1, 2)),
        dict(slot_mapping=args["slot_mapping"].float()),
        dict(slot_mapping=args["slot_mapping"][:4]),
        dict(slot_remap=args["slot_remap"].view(2, -1)),
        dict(positions=None),
        dict(cos_sin_cache=args["cos_sin_cache"][:, :32]),
        dict(cos_sin_cache=args["cos_sin_cache"].bfloat16()),
        dict(positions=args["positions"].float()),
        dict(v_scale=None),
        dict(k_scale=torch.ones(2, device="cuda")),
        dict(q_out_scale=torch.ones(1, device="cuda", dtype=torch.float16)),
        dict(eps=torch.tensor(1e-5)),
        dict(q_out=torch.empty(8, 2048, device="cuda", dtype=torch.bfloat16)),
        dict(q_out=args["q"]),
        dict(space="full"),
    ]
    for override in bad:
        with pytest.raises(InvalidInput):
            qk_norm_rope_kv_cache(**dict(args, **override))
    # Envelope: 32 query heads of 256 is past one program's tile.
    with pytest.raises(InvalidInput):
        qk_norm_rope_kv_cache(**inputs(QKNormRopeShape(2, 32, 2, 256, False, False, False)))
    # Outputs must not alias the inputs or each other.
    q = args["q"].contiguous()
    with pytest.raises(InvalidInput):
        qk_norm_rope_kv_cache(**dict(args, q=q, q_out=q.view(-1).view(torch.float8_e4m3fn)[:8 * 2048].view(8, 2048)))
    with pytest.raises(InvalidInput):
        qk_norm_rope_kv_cache(**dict(args, q_out=args["k_cache"].view(-1)[:8 * 2048].view(8, 2048)))
    with pytest.raises(InvalidInput):
        qk_norm_rope_kv_cache(**dict(args, v_cache=args["k_cache"]))


@requires_sm100
def test_autograd_rejected():
    args = inputs(_shape(8, True, False, False))
    with pytest.raises(UnsupportedBackward):
        qk_norm_rope_kv_cache(**dict(args, q=args["q"].clone().requires_grad_()))
    q_out = torch.empty(8, 2048, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    with pytest.raises(UnsupportedBackward):
        qk_norm_rope_kv_cache(**args, q_out=q_out)
    with torch.no_grad():
        qk_norm_rope_kv_cache(**args, q_out=q_out)
