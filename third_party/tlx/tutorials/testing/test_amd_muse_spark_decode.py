"""Packing and distributed tests for the gfx950 Muse Spark Open tutorial."""

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import triton
import triton.language as tl

from third_party.tlx.tutorials.amd_muse_spark_decode.benchmark import bf16_distance, error_stats, fp8_distance, mailbox_snapshot
from triton.tlx.ops.kernels.megakernel.muse_decode_layer._gfx950.experts import interleave_gate_up, shuffle_gdot, swizzle_scales
from third_party.tlx.tutorials.amd_muse_spark_decode.fixtures import make_batch, mark_sliding_window_edges
from triton.tlx.ops.kernels.megakernel.muse_decode_layer._gfx950.kernels import mailbox
from triton.tlx.ops.kernels.megakernel.muse_decode_layer._gfx950.kernels._tlx import linear_layout
from triton.tlx.ops.kernels.megakernel.muse_decode_layer._gfx950.kernels.muse_spark import layer
from triton.tlx.ops.kernels.megakernel.muse_decode_layer._gfx950.kernels.plan import launch_tag
from triton.tlx.ops.kernels.megakernel.muse_decode_layer._gfx950.kernels.weights import bf16_tiles, dequantize_mxfp4
from triton.tlx.ops.kernels.megakernel.muse_decode_layer._gfx950.peer import WORLD, topology_issue
from third_party.tlx.tutorials.amd_muse_spark_decode.reference import cache_reference, mxfp4_roundtrip
from third_party.tlx.tutorials.amd_muse_spark_decode.reference import pool_accumulation_reference
from third_party.tlx.tutorials.amd_muse_spark_decode.runtime import WIDTHS, WINDOW, launch_decode, scratch_pairs

# Each thread holds both elements, and all lanes and warps replicate them.
_MASKED_MAILBOX_LAYOUT = tl.constexpr(linear_layout([[1]], [[0]] * 6, [[0]] * 3, [2]))


@triton.jit
def _masked_mailbox_store(out):
    index = tl.arange(0, 2)
    tag = tl.full((), 13, tl.int32)
    mailbox._put_pinned(out + index, index + 7, tag, index == 1, "sys", _MASKED_MAILBOX_LAYOUT)


def test_packed_mailbox_store_masks_each_element():
    if not torch.cuda.is_available() or getattr(torch.cuda.get_device_properties(0), "gcnArchName",
                                                "").split(":")[0] != "gfx950":
        pytest.skip("requires a gfx950 GPU")
    out = torch.full((2, ), -1, dtype=torch.int64, device="cuda:0")
    with torch.cuda.device(out.device):
        _masked_mailbox_store[(1, )](out, num_warps=8)
    assert out.tolist() == [-1, (13 << 32) | 8]


def test_pack_bf16():
    weight = torch.arange(32 * 64).view(32, 64).to(torch.bfloat16)
    packed = bf16_tiles(weight).flatten()
    for n, k in [(0, 0), (15, 31), (18, 63), (24, 42)]:
        dst = ((n // 16) * 2 + k // 32) * 512 + ((k % 32) // 8 * 16 + n % 16) * 8 + k % 8
        assert packed[dst] == weight[n, k]


def test_pack_mxfp4():
    codes = torch.randint(0, 256, (2, 256, 256), generator=torch.Generator().manual_seed(1), dtype=torch.uint8)
    packed = shuffle_gdot(codes).flatten(1)
    for e, n, k in [(0, 0, 0), (1, 18, 77), (1, 123, 31), (0, 207, 181)]:
        tile = k // 128 * 2 + n // 128
        within = (n % 128 // 16) * 2048 + (k % 128 // 64) * 1024
        within += (k % 64 // 16) * 256 + (n % 16) * 16 + k % 16
        assert packed[e, tile * 16384 + within] == codes[e, n, k]

    scales = codes[..., :16].contiguous()
    actual = swizzle_scales(scales)
    assert actual.stride() == (4096, 1, 512)
    for e, n, k in [(0, 0, 0), (1, 65, 11), (1, 47, 7), (0, 254, 15)]:
        offset = k // 8 * 256 + (k % 4) * 64 + (n % 16) * 4 + (k % 8 // 4) * 2 + n % 32 // 16
        assert actual[e, offset, n // 32] == scales[e, n, k]

    weight = torch.arange(8).reshape(1, 4, 2)
    assert interleave_gate_up(weight).flatten().tolist() == [0, 1, 4, 5, 2, 3, 6, 7]


def test_reference_quantization():
    code = torch.tensor([[0x62, 0xFB] + [0] * 14], dtype=torch.uint8)
    scale = torch.tensor([[128]], dtype=torch.uint8)
    assert dequantize_mxfp4(code, scale)[0, :4].tolist() == [2.0, 8.0, -3.0, -12.0]
    values = torch.zeros(2, 32)
    values[0, :6] = torch.tensor([4.0, 0.75, 1.25, 1.75, 2.5, -3.5])
    values[0, 6] = -0.75
    result = mxfp4_roundtrip(values)
    assert result[0, :7].tolist() == [4.0, 1.0, 1.0, 2.0, 2.0, -4.0, -1.0]
    assert not result[1].any()


def test_cache_reference_rotates_and_quantizes_once():
    qkvg = torch.zeros(1280, 1, dtype=torch.bfloat16)
    qkvg[1024:1152:2] = 1.0
    qkvg[1152:] = 0.5
    weights = {"qkvg": qkvg, "cos_sin": torch.tensor([[0.0] * 32 + [1.0] * 32])}
    dtype = torch.float8_e4m3fn
    k, v = cache_reference(weights, torch.ones(1, 1), torch.tensor([0]), full=False, dtype=dtype)
    assert k.view(dtype).float()[0, 0, :4].tolist() == [0.0, 1.375, 0.0, 1.375]
    assert v.view(dtype).float().eq(0.5).all()

    actual = torch.tensor([0, 2, 129], dtype=torch.uint8)
    expected = torch.tensor([128, 0, 1], dtype=torch.uint8)
    assert fp8_distance(actual, expected).tolist() == [0, 2, 2]
    actual_bf16 = torch.tensor([-32768, 0x2C01, -32767], dtype=torch.int16).view(torch.bfloat16)
    expected_bf16 = torch.tensor([0, 0x2C00, 1], dtype=torch.int16).view(torch.bfloat16)
    assert bf16_distance(actual_bf16, expected_bf16).tolist() == [0, 1, 2]


def test_paged_batch_addresses():
    batch = make_batch(torch.device("cpu"), 3, (16, 17, 1, 32), 17)
    assert batch.h_owned.is_contiguous()
    torch.testing.assert_close(batch.h_owned, batch.h[:, 3 * 1024:4 * 1024])
    assert batch.page_table.stride(0) % 16 == 0
    for row, length in enumerate(batch.lengths):
        page, offset = divmod(length - 1, 16)
        assert batch.slots[row] == batch.page_table[row, page] * 16 + offset


def test_pool_checks_cancellation_in_absolute_units():
    x = torch.tensor([[1, 1, 1]], dtype=torch.bfloat16)
    w = torch.tensor([[1, -1, 2.0**-24], [1, 1, 0]], dtype=torch.bfloat16)
    observed = torch.tensor([[0, 2]], dtype=torch.bfloat16)
    exact, bound = pool_accumulation_reference(x, w, observed)
    assert exact.tolist() == [[2.0**-24, 2]]
    assert ((observed.double() - exact).abs() <= bound).all()
    wrong = torch.tensor([[0.01, 2.125]], dtype=torch.bfloat16)
    assert ((wrong.double() - exact).abs() > bound).all()


def test_sliding_window_edges_follow_page_table():
    batch = make_batch(torch.device("cpu"), 3, (WINDOW + 16, WINDOW), 17)
    stale = batch.page_table[0, 0].item() * 16 + 15
    first = batch.page_table[0, 1].item() * 16
    k = batch.k_cache.float()
    v = batch.v_cache.float()
    k[stale] = v[stale] = 448.0
    v[first, :, ::2], v[first, :, 1::2] = -32.0, 32.0

    mark_sliding_window_edges(batch)

    torch.testing.assert_close(batch.k_cache.float(), k, rtol=0, atol=0)
    torch.testing.assert_close(batch.v_cache.float(), v, rtol=0, atol=0)


def test_error_stats_identifies_concentrated_error():
    expected = torch.ones(1, 2048, dtype=torch.bfloat16)
    actual = expected.clone()
    actual[0, 1090] += 0.5
    stats = error_stats(actual, expected, 1024)
    assert stats["relative_l2"] == pytest.approx(0.5 / 2048**0.5)
    assert stats["max_ulp"] == 64
    assert stats["top16_sq_share"] == 1
    assert stats["largest_group_sq_share"] == 1


def test_snapshot_reads_tagged_peer_parity():
    plan = layer.layer_plan(False, 1, True, False, False, False)
    scratch = torch.zeros(plan.scratch_pairs, dtype=torch.int64)
    step = torch.tensor(7, dtype=torch.int32)
    tag = launch_tag(step.item(), 1) << 32

    def fill(region, values):
        start = plan.offset(region)
        if plan.is_peer(region):
            start += plan.peer_copy(region)
        scratch[start:start + values.numel()] = tag | (values.long() & 0xFFFFFFFF)

    fill("route", torch.arange(16, dtype=torch.int32))
    fill("pflag", torch.ones(32, dtype=torch.int32))
    fill("z", torch.ones(1024, dtype=torch.bfloat16).view(torch.int32))
    fill("hp", torch.ones(1024, dtype=torch.float32).view(torch.int32))
    fill("xflag", torch.ones(WORLD * 8, dtype=torch.int32))
    xin = torch.arange(8192, dtype=torch.float32).bfloat16()[None]
    xin_index = 2 * (plan.offset("xin") + plan.peer_copy("xin"))
    scratch.view(torch.int32)[xin_index:xin_index + 8192 // 2] = xin.flatten().view(torch.int32)
    pooled = torch.arange(4096, dtype=torch.float32).bfloat16()[None]
    fill("cg", pooled.flatten().view(torch.int32))
    fill("rr", torch.ones(WORLD * 8 * 512, dtype=torch.bfloat16).view(torch.int32))
    words = scratch.view(torch.float32)
    lse = words[2 * plan.offset("lse"):2 * plan.offset("lse") + 16 * 16].reshape(16, 16)
    lse.fill_(float("-inf"))
    lse[0], lse[1] = 0.0, 1.0
    partial = words[2 * plan.offset("part"):2 * plan.offset("part") + 16 * 1024].reshape(16, 1024)
    partial[0], partial[1] = 1.0, 4.0
    observed, bad_tags = mailbox_snapshot(scratch, step, False, 1)
    assert bad_tags == []
    torch.testing.assert_close(observed["attention"], torch.full((1, 16, 64), 3.0, dtype=torch.bfloat16))
    torch.testing.assert_close(observed["z"], torch.ones(1, 1024, dtype=torch.bfloat16))
    torch.testing.assert_close(observed["hp"], torch.ones(1, 1024))
    torch.testing.assert_close(observed["xin"], xin, rtol=0, atol=0)
    torch.testing.assert_close(observed["pooled"], pooled, rtol=0, atol=0)
    torch.testing.assert_close(observed["experts"], torch.full((1, 8, 512), 8.0))
    torch.testing.assert_close(observed["ids"], torch.arange(8)[None, :])

    _, bad_tags = mailbox_snapshot(scratch, step + 1, False, 1)
    assert set(bad_tags) == {"pflag", "route", "rr", "z", "hp", "xflag", "cg"}


@pytest.mark.parametrize("full", (False, True))
def test_launch_uses_source_window(monkeypatch, full):

    def check(*args, **kwargs):
        assert kwargs["window"] == 2047
        assert kwargs["full"] is full

    monkeypatch.setattr(layer, "launch_layer", check)
    for rows in WIDTHS:
        peer = SimpleNamespace(scratch=torch.empty(scratch_pairs(rows, full), dtype=torch.int64), addresses=None)
        batch = SimpleNamespace(
            h=torch.empty(rows, 8192),
            h_owned=None,
            a=None,
            seq_len=None,
            slots=None,
            page_table=torch.empty(rows, 16),
            k_cache=None,
            v_cache=None,
        )
        weights = SimpleNamespace(kernel_args=lambda **kwargs: (None, None))
        launch_decode(peer, None, 1, weights, batch, None, None, rank=0, full=full)


def test_muse_spark_decode_tp8():
    if reason := topology_issue():
        pytest.skip(reason)
    root = Path(__file__).resolve().parents[4]
    result = subprocess.run(
        [
            sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc-per-node=8", "--module",
            "third_party.tlx.tutorials.amd_muse_spark_decode.benchmark", "--mode", "correctness"
        ],
        cwd=root,
        capture_output=True,
        text=True,
        timeout=480,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert f"correctness PASS: ranks={WORLD}" in result.stdout
