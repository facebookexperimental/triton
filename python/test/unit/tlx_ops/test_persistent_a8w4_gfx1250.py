"""The prefill scheduler must cover all tiles even when the direct prefix is too small."""
import pytest
import torch

from triton._internal_testing import is_hip_cdna5


@pytest.mark.skipif(not is_hip_cdna5(), reason="gfx1250 only")
def test_persistent_a8w4_prefill():
    from triton.tlx.ops.kernels.moe_mxfp import gfx1250_w4a4 as moe

    # One expert. The last tile alternates between the half and full bodies.
    device = "cuda"
    rng = torch.Generator(device=device).manual_seed(42)
    x = torch.randn((512, 1024), generator=rng, device=device).to(torch.float8_e4m3fn)
    xs = torch.full((512, 32), 125, dtype=torch.uint8, device=device)

    def weight(n):
        w = torch.randint(256, (1, n, 512), generator=rng, dtype=torch.uint8, device=device)
        return w, torch.full((1, n // 32, 1024), 123, dtype=torch.uint8, device=device)

    up, down = weight(2048), weight(1024)
    meta0 = torch.empty(4, dtype=torch.int64, device=device)
    meta1 = torch.arange(4, dtype=torch.int64, device=device) << 32
    count = torch.empty(2, dtype=torch.int64, device=device)
    tiles = moe.grouped.GroupedTileMap(meta0, meta1, count, 512, 128)

    def run(mode):
        h = torch.zeros_like(x)
        hs = torch.zeros_like(xs)
        y = torch.zeros(x.shape, device=device, dtype=torch.bfloat16)
        for i, a, scales, w, out in [(1, x, xs, up, h), (2, h, hs, down, y)]:
            kw = dict(moe._PREFILL_CFG[i], m_group=1, weight_layout="shuffle16")
            if i == 1:
                kw.update(epilogue=moe._fc1_epilogue(True, True), out_scale=hs)
            if mode == "tail":
                kw.update(tail32=True)
            elif mode == "weights" and i == 1:
                kw.update(prefetch="weights")
            elif mode == "persistent":
                kw.update(prefetch="activations")
                # Only one workgroup per column, forcing repeated LDS reuse.
                kw.update(persistent_groups=w[0].shape[1] // kw["block_n"], direct_m=int(i == 1))
            moe.small.grouped_gemm_mxfp_a8w4_small(a, scales, *w, tiles, out, **kw)
        return h.view(torch.uint8), hs, y

    for rows in (0, 1, 32, 33, 64, 129, 448, 449, 512):
        meta0.fill_(rows << 32)
        count[0] = (rows + 127) // 128
        count[1] = rows
        reference = run(None)
        for mode in ("tail", "weights", "persistent"):
            for actual, expected in zip(run(mode), reference):
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.skipif(not is_hip_cdna5(), reason="gfx1250 only")
def test_prefill_local_row_map():
    """Check expert-relative positions, the absolute map and both reduction paths."""
    from triton.tlx.ops.kernels.moe_mxfp import gfx1250_w4a4 as moe

    def tensor(data):
        return torch.tensor(data, device="cuda", dtype=torch.int32)

    t, h = 4, 4096
    # Local experts [32, 35) see 2, 2 and 2 rows. Each token has 0, 1, 2 or 3 local slots.
    ids = tensor([[0, 1, 2, 3, 4, 5, 6, 7], [0, 1, 2, 34, 4, 5, 6, 7], [33, 1, 2, 3, 4, 5, 6, 32],
                  [0, 34, 2, 33, 4, 32, 6, 7]])
    pos = torch.full_like(ids, -1)
    pos[1, 3] = 0
    pos[2, 0] = pos[2, 7] = 0
    pos[3, 1] = pos[3, 3] = pos[3, 5] = 1
    base = tensor([0, 2, 4])
    rows = torch.full_like(pos, -1)
    x = tensor([1, 2, 4, 8])[:, None].expand(t, h).contiguous().bfloat16()
    q = torch.zeros((6, h), dtype=torch.float8_e4m3fn, device="cuda")
    scales = torch.zeros((6, h // 32), dtype=torch.uint8, device="cuda")
    moe._local_quant[(t, )](x, q, scales, ids, pos, base, rows, 32, h, K=h, TOP_K=8, num_warps=4)
    assert torch.equal(rows[pos >= 0], tensor([4, 2, 0, 5, 3, 1]))
    assert (q.float() == 256).all()
    assert (scales == tensor([121, 122, 121, 122, 120, 122])[:, None]).all()

    rng = torch.Generator(device="cuda").manual_seed(19)
    y = torch.randn((6, h), generator=rng, device="cuda", dtype=torch.bfloat16)
    scores = torch.rand((t, 8), generator=rng, device="cuda")
    norm = torch.ones(h, device="cuda", dtype=torch.bfloat16)

    def reduce_slots(mapped):
        out = torch.empty((t, h), device="cuda", dtype=torch.bfloat16)
        moe._finalize(t, y, norm, scores, ids, rows if mapped else pos, base, out, h, 32, 3, 1e-8, 1.0, TOP_K=8,
                      HAS_NORM=True, BLOCK_H=h, ROW_MAP=mapped, prefill=mapped, local_rows=mapped)
        return out

    torch.testing.assert_close(reduce_slots(True), reduce_slots(False), rtol=0, atol=0)


@pytest.mark.skipif(not is_hip_cdna5(), reason="gfx1250 only")
def test_prefill_dispatch():
    from triton.tlx.ops.kernels.moe_mxfp import gfx1250_w4a4 as moe

    def configs(t, e=32):
        return moe._a8w4_prefill_configs(t, 4096, 4096, 4096, e, 8)

    assert configs(1024)[1]["tail32"]
    assert configs(8192)[0]["prefetch"] == "weights"
    assert "prefetch" not in configs(8192)[1]
    assert configs(16384)[0]["direct_m"] == 287
    assert configs(16384)[1]["persistent_groups"] == 1536
    for t in (2048, 4096):
        assert configs(t) == tuple(dict(moe._PREFILL_CFG[i], m_group=1) for i in (1, 2))
    assert configs(8192, 64) is None
    assert configs(3072) is None
    assert moe._a8w4_prefill_configs(8192, 4096, 2048, 4096, 32, 8) is None
    assert moe._a8w4_prefill_configs(8192, 4096, 4096, 4096, 32, 4) is None
    assert moe._PREFILL_CFG[1]["m_group"] == 16
