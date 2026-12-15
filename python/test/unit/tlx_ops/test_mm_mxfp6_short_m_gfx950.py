"""gfx950 coverage for the short-M (M <= 128) ``tlx.ops.mm_mxfp6`` kernel.

Routing checks run anywhere; kernel numerics require a gfx950 (CDNA4) device.
"""

from __future__ import annotations

import pytest
import torch
from test_mm_mxfp6_gfx950 import _pack_fp6_dense, _random_codes, _reference, _to_blocked
from triton._internal_testing import is_hip_cdna4


def _problem(M, N, K, a_format="e2m3", b_format="e3m2", seed=0):
    """Random packed operands, natural E8M0 scales and the shared FP64 reference with its error bound."""
    a_codes, sa, b_codes, sb = _random_codes(M, N, K, seed=seed)
    reference, tolerance = _reference(a_codes, sa, b_codes, sb, a_format, b_format)
    return (_pack_fp6_dense(a_codes), sa, _pack_fp6_dense(b_codes), sb), reference, tolerance


def _assert_matches(result, reference, tolerance):
    error = (result.double() - reference).abs()
    assert torch.all(error <= tolerance), f"maximum error/tolerance: {(error / tolerance).max().item()}"


def test_mm_mxfp6_gfx950_short_m_supports():
    from triton.tlx.ops.kernels.mm_mxfp6.gfx950_short_m import _plan, supports

    def tensors(M, N, K):
        a, b = torch.zeros((M, K), dtype=torch.uint8), torch.zeros((N, K), dtype=torch.uint8)
        sa, sb = torch.zeros((M, K // 32), dtype=torch.uint8), torch.zeros((N, K // 32), dtype=torch.uint8)
        return a, sa, b, sb, torch.empty((M, N), dtype=torch.bfloat16)

    assert supports(*tensors(85, 23040, 1792))
    assert supports(*tensors(128, 3584, 25600))
    assert supports(*tensors(1, 64, 128), cu_count=256)  # CPU tensors: the CU count is explicit, not queried
    assert not supports(*tensors(129, 256, 1024))
    assert not supports(*tensors(128, 256, 192))
    a, sa, b, sb, out = tensors(128, 256, 1024)
    assert not supports(a, sa, b, sb, torch.empty((256, 128), dtype=torch.bfloat16).T)
    # Tuned long-K shapes split K into at most 28 tiles per program.
    for N, K in ((3584, 25600), (3072, 18048)):
        bn, tiles, nbuf, split, wm, kts = _plan(128, N, K)
        assert split > 1 and kts <= 28 and kts * split >= K // 128 > kts * (split - 1)
    # The default route splits K far enough to stay in the tested range, and it plans for the CU
    # count it is given rather than whatever device happens to be current.
    assert _plan(128, 16384, 7168, cu_count=256)[5] == 28
    assert _plan(128, 16384, 8192, cu_count=256)[5] <= 28
    assert _plan(128, 512, 8192, cu_count=256)[3] != _plan(128, 512, 8192, cu_count=32)[3]
    with pytest.raises(ValueError, match="CU count"):
        _plan(128, 512, 8192)


@pytest.mark.skipif(not is_hip_cdna4(), reason="Requires gfx950")
@pytest.mark.parametrize("M,N,K,config", [
    # Default (untuned) configs: ragged M and N, one K tile, split K.
    (1, 64, 128, None),
    (64, 200, 512, None),
    (85, 448, 1024, None),
    (128, 1000, 4096, None),
    # Tuned table entries' code paths at small N: 96 columns as three 32-column dots, a 128-column split-K
    # program with a ragged last split (141 K tiles in 10 splits), two K tiles per stage, two waves.
    (85, 300, 1792, (96, 1, 4, 1)),
    (128, 256, 18048, (128, 1, 3, 10)),
    # Four 128-column stages leave no room for separate scale images: they share the ring's last slot.
    (85, 256, 25600, (128, 1, 4, 9)),
    # The tuned 3072x18048 config at reduced N: it shares the slot with read-ahead on, so the
    # shared slot is refilled inside the first loop iteration rather than before the loop.
    (128, 192, 18048, (96, 1, 4, 8)),
    (128, 192, 1024, (64, 2, 3, 1)),
    (85, 192, 2048, (64, 1, 4, 1, 2)),
    # The routed boundary: 28 K tiles in one 64-column program, every scale in registers up front.
    (128, 256, 3584, (64, 1, 4, 1)),

    # 28 K tiles without aliasing, as production's 15360x3584: scale chunks load at t=6, 14 and 22,
    # and the final chunk is partial.
    (85, 192, 3584, (64, 1, 4, 1)),
])
@pytest.mark.parametrize("blocked", [False, True])
def test_mm_mxfp6_gfx950_short_m_random(M, N, K, config, blocked):
    from triton.tlx.ops.kernels.mm_mxfp6.gfx950_short_m import mm_mxfp6_short_m

    (a, sa, b, sb), reference, tolerance = _problem(M, N, K)
    if blocked:
        sa, sb = _to_blocked(sa), _to_blocked(sb)
    out = torch.full((M, N), float("nan"), device="cuda", dtype=torch.bfloat16)
    result = mm_mxfp6_short_m(a, sa, b, sb, out, blocked=blocked, config=config)
    assert result is out
    _assert_matches(result, reference, tolerance)
    # Split-K partials are reduced in split order: repeated calls are bitwise equal.
    repeat = mm_mxfp6_short_m(a, sa, b, sb, torch.empty_like(out), blocked=blocked, config=config)
    assert torch.equal(repeat, result)


@pytest.mark.skipif(not is_hip_cdna4(), reason="Requires gfx950")
@pytest.mark.parametrize("a_format", ["e2m3", "e3m2"])
@pytest.mark.parametrize("b_format", ["e2m3", "e3m2"])
def test_mm_mxfp6_gfx950_short_m_formats(a_format, b_format):
    from triton.tlx.ops import mm_mxfp6

    M, N, K = 85, 320, 1536
    (a, sa, b, sb), reference, tolerance = _problem(M, N, K, a_format, b_format, seed=1)
    result = mm_mxfp6(a, sa, b, sb, a_format=a_format, b_format=b_format)
    _assert_matches(result, reference, tolerance)


@pytest.mark.skipif(not is_hip_cdna4(), reason="Requires gfx950")
@pytest.mark.parametrize("M,N,K", [(85, 448, 1024), (128, 192, 3584), (128, 256, 18048)])
def test_mm_mxfp6_gfx950_short_m_route_matches_native(M, N, K):
    """``mm_mxfp6`` routes M <= 128 to the short-M kernel; it agrees with the native kernel (split_k=2 keeps
    ``mm_mxfp6`` on the native path) within MFMA rounding, and natural and cuBLAS-blocked scales agree bitwise."""
    from triton.tlx.ops import mm_mxfp6
    from triton.tlx.ops.kernels.mm_mxfp6.gfx950 import mm_mxfp6 as gfx950_mm_mxfp6
    from triton.tlx.ops.kernels.mm_mxfp6.gfx950_short_m import mm_mxfp6_short_m

    (a, sa, b, sb), reference, tolerance = _problem(M, N, K, seed=2)
    routed = mm_mxfp6(a, sa, b, sb)
    direct = mm_mxfp6_short_m(a, sa, b, sb, torch.empty_like(routed))
    assert torch.equal(routed, direct)
    _assert_matches(routed, reference, tolerance)
    native = gfx950_mm_mxfp6(a, sa, b, sb, split_k=2, space="heuristic")
    _assert_matches(native, reference, tolerance)
    blocked = mm_mxfp6(a, _to_blocked(sa), b, _to_blocked(sb), sf_layout="cublas_blocked")
    assert torch.equal(blocked, routed)


@pytest.mark.skipif(not is_hip_cdna4(), reason="Requires gfx950")
def test_mm_mxfp6_gfx950_short_m_preserves_rows_outside_out():
    from triton.tlx.ops import mm_mxfp6

    M, N, K = 85, 384, 1792
    (a, sa, b, sb), reference, tolerance = _problem(M, N, K, seed=3)
    backing = torch.full((M + 64, N), -17, device="cuda", dtype=torch.bfloat16)
    result = mm_mxfp6(a, sa, b, sb, out=backing[:M])
    _assert_matches(result, reference, tolerance)
    torch.testing.assert_close(backing[M:], torch.full_like(backing[M:], -17), rtol=0, atol=0)


@pytest.mark.skipif(not is_hip_cdna4(), reason="Requires gfx950")
def test_mm_mxfp6_gfx950_short_m_partial_stage_ignores_operand_padding():
    """TILES=2 with three K tiles: the last stage's second tile is past K, and the operand
    rows' padding there is unpublished, so the kernel must zero-fill it rather than copy it."""
    from triton.tlx.ops.kernels.mm_mxfp6.gfx950_short_m import mm_mxfp6_short_m

    M, N, K = 128, 128, 384
    (a, sa, b, sb), reference, tolerance = _problem(M, N, K, seed=4)
    a[:, 3 * K // 4:] = 255
    b[:, 3 * K // 4:] = 255
    out = torch.full((M, N), float("nan"), device="cuda", dtype=torch.bfloat16)
    _assert_matches(mm_mxfp6_short_m(a, sa, b, sb, out, config=(64, 2, 3, 1)), reference, tolerance)


@pytest.mark.parametrize("scale_chunk", [1, 3, 5, 6, 12, -8, True])
def test_mm_mxfp6_gfx950_short_m_rejects_bad_scale_chunk(scale_chunk):
    from triton.tlx.ops.kernels.mm_mxfp6.gfx950_short_m import mm_mxfp6_short_m

    a = torch.zeros((128, 2048), dtype=torch.uint8)
    scales = torch.zeros((128, 64), dtype=torch.uint8)
    with pytest.raises(ValueError, match="scale_chunk"):
        mm_mxfp6_short_m(a, scales, a, scales, torch.empty((128, 128), dtype=torch.bfloat16), scale_chunk=scale_chunk)


@pytest.mark.skipif(not is_hip_cdna4(), reason="Requires gfx950")
@pytest.mark.parametrize("M,N,K,config,packed", [
    # A rows past M are not copied; three pair stages refill in turn.
    (85, 192, 3584, (64, 3, 1), (64, 1, 4, 1)),
    # Ragged N (the last column block has 8 rows); two stages.
    (128, 200, 1024, (64, 2, 1), (64, 1, 4, 1)),
    # 96 columns, split K with an odd tile count in the last split (a half-masked pair), and scale images
    # without padding (the padded ones do not fit next to the ring).
    (85, 96, 18048, (96, 2, 8), (96, 1, 4, 8)),
    # 64 A rows (BM=64), reachable only through an explicit config: routing takes M=85 and 128 only.
    (64, 192, 3584, (64, 3, 1), (64, 1, 4, 1)),
])
@pytest.mark.parametrize("blocked", [False, True])
def test_mm_mxfp6_gfx950_short_m_dense(M, N, K, config, packed, blocked):
    from triton.tlx.ops.kernels.mm_mxfp6.gfx950_short_m import mm_mxfp6_short_m

    (a, sa, b, sb), reference, tolerance = _problem(M, N, K, seed=4)
    if blocked:
        sa, sb = _to_blocked(sa), _to_blocked(sb)
    out = torch.full((M, N), float("nan"), device="cuda", dtype=torch.bfloat16)
    result = mm_mxfp6_short_m(a, sa, b, sb, out, blocked=blocked, config=config, dense=True)
    assert result is out
    _assert_matches(result, reference, tolerance)
    # Same K tiles, splits and MFMA order as the packed-stage kernel: bitwise equal.
    expected = mm_mxfp6_short_m(a, sa, b, sb, torch.empty_like(out), blocked=blocked, config=packed, dense=False)
    assert torch.equal(result, expected)


def test_mm_mxfp6_gfx950_short_m_dense_routing():
    from triton.tlx.ops.kernels.mm_mxfp6.gfx950_short_m import _DENSE_CONFIGS, _dense_config

    # The whole table, literally: packed output is bitwise equal, so a typo'd shape or config
    # wouldn't fail any numerics case.
    assert _DENSE_CONFIGS == {(15360, 3584): {85: (64, 3, 1), 128: (64, 2, 1)}}
    assert _dense_config(85, 15360, 3584) == (64, 3, 1)
    assert _dense_config(128, 15360, 3584) == (64, 2, 1)
    assert _dense_config(128, 14976, 1024) is None
    # Only the measured M values route.
    for M in (1, 64, 84, 86, 96, 97, 127):
        assert _dense_config(M, 15360, 3584) is None


def test_mm_mxfp6_gfx950_short_m_dense_dispatch(monkeypatch):
    """A routed shape with no config really launches the dense kernel. Output comparisons can't
    show this, because the two kernels agree bitwise."""
    from triton.tlx.ops.kernels.mm_mxfp6 import gfx950_short_m

    calls, launch_dense = [], gfx950_short_m._launch_dense
    monkeypatch.setattr(gfx950_short_m, "_launch_dense", lambda *args: calls.append(args[8]) or args[4])

    def tensors(M, N, K):
        a, b = torch.zeros((M, K), dtype=torch.uint8), torch.zeros((N, K), dtype=torch.uint8)
        sa, sb = torch.zeros((M, K // 32), dtype=torch.uint8), torch.zeros((N, K // 32), dtype=torch.uint8)
        return a, sa, b, sb, torch.empty((M, N), dtype=torch.bfloat16)

    out = tensors(85, 15360, 3584)
    assert gfx950_short_m.mm_mxfp6_short_m(*out) is out[4]
    assert calls == [(64, 3, 1)]
    # An explicit dense=True on a routed shape uses its routed config rather than running packed.
    gfx950_short_m.mm_mxfp6_short_m(*tensors(128, 15360, 3584), dense=True)
    assert calls[-1] == (64, 2, 1)

    class _Packed(Exception):
        pass

    monkeypatch.setattr(gfx950_short_m, "_plan", lambda *args, **kwargs: (_ for _ in ()).throw(_Packed))
    with pytest.raises(_Packed):
        gfx950_short_m.mm_mxfp6_short_m(*tensors(85, 128, 1024))
    with pytest.raises(_Packed):
        gfx950_short_m.mm_mxfp6_short_m(*tensors(96, 15360, 3584))
    assert len(calls) == 2
    with pytest.raises(ValueError, match="dense=True needs a config"):
        gfx950_short_m.mm_mxfp6_short_m(*tensors(85, 128, 1024), dense=True)
    with pytest.raises(ValueError, match="dense config"):
        launch_dense(*tensors(85, 192, 3584), "e2m3", "e3m2", False, (64, 1, 4, 1), 8)
