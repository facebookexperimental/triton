"""Paged BF16 GQA: independent FP64 reference, boundaries and recovery."""

import math
from unittest.mock import Mock

import pytest
import torch
import triton
from triton._internal_testing import is_hip_cdna5
from triton.tlx.ops import InvalidInput, Space, BitwiseInvarianceSpec, UnsupportedBackward, UnsupportedOp, paged_prefill, paged_attention_prefill

pytestmark = pytest.mark.skipif(not is_hip_cdna5(), reason="Requires gfx1250")


def _pack_cache(k, v):
    pages, _, heads, _ = k.shape
    kk = k.reshape(pages, 64, heads, 8, 8).permute(0, 2, 3, 1, 4).contiguous()
    vv = v.reshape(pages, 8, 8, heads, 64).permute(0, 3, 1, 4, 2).contiguous()
    return kk, vv


def _packed_call(q, k, v, out, cu_q, used_k, table, max_q, max_k, window, shuffled):
    return paged_attention_prefill(q, k, v, out, cu_q, max_q, used_k, max_k, 0.125, True, (window - 1, 0) if window else
                                   (-1, -1), table, 0, None, None, None, shuffled_kv_cache=shuffled)


@pytest.mark.parametrize("shuffled", [False, True])
def test_paged_prefill_int32_context_boundary(shuffled):
    # Repeated physical pages make the logical int32 limit cheap to exercise:
    # 128 MiB of page IDs, one physical KV page, and only a 2048-key window.
    max_k = 2**31 - 1
    q = torch.ones((769, 16, 64), device="cuda", dtype=torch.bfloat16)
    k = torch.zeros((1, 64, 2, 64), device=q.device, dtype=q.dtype)
    v = torch.arange(64, device=q.device, dtype=q.dtype)[None, :, None, None].expand_as(k).contiguous()
    table = torch.zeros((1, triton.cdiv(max_k, 64)), device=q.device, dtype=torch.int32)
    cu = torch.tensor([0, 1], device=q.device, dtype=torch.int32)
    used = torch.tensor([max_k], device=q.device, dtype=torch.int32)
    out = torch.empty_like(q)
    for sq, sk, recover in ((1, max_k - 63, False), (9, max_k, False), (769, max_k, False), (1, max_k, True)):
        cu[1] = sq
        used[0] = sk
        # Extreme equal logits force online recovery, including a partial
        # query tile whose second replay chunk has no valid rows.
        q.fill_(2.0**50 if recover else 1)
        k.fill_(-(2.0**50) if recover else 0)
        kp, vp = _pack_cache(k, v) if shuffled else (k, v)
        out.fill_(float("nan"))
        _packed_call(q, kp, vp, out, cu, used, table, q.shape[0], max_k, 2048, shuffled)
        # Any 2048 consecutive keys contain 32 complete repeats of 0..63.
        torch.testing.assert_close(out[:sq], torch.full_like(out[:sq], 31.5), atol=0, rtol=0)
        assert torch.isnan(out[sq:]).all()
        if not shuffled:
            actual = paged_prefill(q[:sq][None], k, v, table, kv_length=sk, window=2048)
            torch.testing.assert_close(actual, torch.full_like(actual, 31.5), atol=0, rtol=0)
    if not shuffled:
        with pytest.raises(InvalidInput):
            paged_prefill(q[None], k, v, table, kv_length=2**31, window=2048)


@pytest.mark.parametrize("query,keys,batch,kv_heads", [(4096, 32768, 16, 2), (2048, 32768, 8, 4), (1024, 16384, 64, 2),
                                                       (2048, 8192, 16, 2)])
def test_packed_rule_keeps_longest_sequence_parallel(query, keys, batch, kv_heads):
    # The packed entry sees only the longest query; however many short
    # sequences share the batch, a 512-row tile must leave that one sequence
    # at least one CTA per compute unit.
    from triton.tlx.ops.kernels.paged_prefill.gfx1250 import _select_packed

    bm = _select_packed(query, keys, 0, batch=batch, kv_heads=kv_heads)[0]
    assert bm < 512 or triton.cdiv(query * 8, bm) * kv_heads >= 256


@pytest.mark.parametrize("shuffled", [False, True])
@pytest.mark.parametrize("window", [0, 2048])
def test_paged_prefill_packed_runtime_graph(shuffled, window):
    # These lengths take the tuned packed kernel.
    from triton.tlx.ops.kernels.paged_prefill.gfx1250_wmma_tuned import packed_prefill_kernel

    torch.manual_seed(41)
    q = torch.randn((2048, 16, 64), device="cuda", dtype=torch.bfloat16)
    k = torch.randn((5 * 65 + 3, 64, 2, 64), device=q.device, dtype=q.dtype)
    v = torch.randn_like(k)
    table = torch.randperm(k.shape[0], device=q.device, dtype=torch.int32)[:5 * 65].reshape(5, 65)
    cu_q = torch.tensor([0, 0, 8, 73, 586, 1355], device=q.device, dtype=torch.int32)
    used_k = torch.tensor([0, 4097, 129, 1025, 2817], device=q.device, dtype=torch.int32)
    kp, vp = _pack_cache(k, v) if shuffled else (k, v)
    out = torch.empty_like(q)
    args = (q, kp, vp, out, cu_q, used_k, table, 1024, 4097, window, shuffled)
    _packed_call(*args)
    cache = packed_prefill_kernel.device_caches[torch.cuda.current_device()][0]
    compiled = set(cache)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _packed_call(*args)
    for mode, qlens, klens in (
        ("random", [0, 8, 65, 513, 769], [0, 4097, 129, 1025, 2817]),
        ("cap44", [1, 63, 17, 257, 769], [1, 128, 2049, 4097, 1025]),
        ("late_spike", [0, 8, 65, 513, 769], [0, 4097, 129, 1025, 2817]),
        ("negative", [1, 63, 17, 257, 769], [1, 128, 2049, 4097, 1025]),
        ("random", [0, 8, 65, 513, 769], [0, 4097, 129, 1025, 2817]),
    ):
        offsets = [0]
        for n in qlens:
            offsets.append(offsets[-1] + n)
        cu_q.copy_(torch.tensor(offsets, device=q.device, dtype=cu_q.dtype))
        used_k.copy_(torch.tensor(klens, device=q.device, dtype=used_k.dtype))
        q.normal_()
        k.normal_()
        v.normal_()
        if mode == "cap44":
            q.fill_(1)
            k.fill_(5.5)
        elif mode == "late_spike":
            q.fill_(1)
            k.zero_()
            for b, sk in enumerate(klens):
                if sk:
                    position = max(0, sk - 1024)
                    k[table[b, position // 64].long(), position % 64] = 32
        elif mode == "negative":
            q.fill_(2.0**50)
            k.fill_(-(2.0**50))
            v.fill_(1)
        for b, sk in enumerate(klens):
            if sk % 64:
                k[table[b, sk // 64].long(), sk % 64:] = float("nan")
                v[table[b, sk // 64].long(), sk % 64:] = float("nan")
        if shuffled:
            kk, vv = _pack_cache(k, v)
            kp.copy_(kk)
            vp.copy_(vv)
        out.fill_(float("nan"))
        graph.replay()
        for b, (sq, sk) in enumerate(zip(qlens, klens)):
            if sq:
                qq = q[offsets[b]:offsets[b + 1]][None]
                oo = out[offsets[b]:offsets[b + 1]][None]
                _check(qq, k, v, table[b:b + 1, :triton.cdiv(sk, 64)], sk, window, oo)
        assert torch.isnan(out[offsets[-1]:]).all()
        expected = out[:offsets[-1]].clone()
        out.fill_(float("nan"))
        graph.replay()
        assert torch.equal(out[:offsets[-1]], expected)
        _packed_call(*args)
        assert set(cache) == compiled


@pytest.mark.parametrize("module", ["gfx1250_wmma", "gfx1250_wmma_tuned"])
@pytest.mark.parametrize("shuffled", [False, True])
def test_paged_prefill_runtime_capacity_reuses_binary(shuffled, module):
    import importlib

    launch_packed = importlib.import_module(f"triton.tlx.ops.kernels.paged_prefill.{module}").launch_packed

    binaries = []
    for sq, sk, capacity in ((769, 4097, 81), (1031, 8192, 145), (513, 2048, 49)):
        q, k, v, table, _ = _inputs(1, sq, sk)
        # Change both physical pool capacity and page-table row stride.
        larger = torch.randn((capacity, 64, 2, 64), device=q.device, dtype=q.dtype)
        larger[:k.shape[0]].copy_(k)
        values = torch.randn_like(larger)
        values[:v.shape[0]].copy_(v)
        bt = torch.full((1, capacity), -1, device=q.device, dtype=torch.int32)
        bt[:, :table.shape[1]].copy_(table)
        kk, vv = _pack_cache(larger, values) if shuffled else (larger, values)
        cu = torch.tensor([0, sq], device=q.device, dtype=torch.int32)
        used = torch.tensor([sk], device=q.device, dtype=torch.int64)
        out = torch.empty_like(q)
        compiled = launch_packed(q[0], kk, vv, bt, out[0], cu, used, sq, bm=128, shuffled=shuffled)
        _check(q, k, v, table, sk, 0, out, full=False)
        binaries.append(compiled)
    assert all(binary is binaries[0] for binary in binaries)


@pytest.mark.parametrize("kv_heads", [4, 16])
@pytest.mark.parametrize("window", [0, 2048])
def test_paged_prefill_shuffled_heads_and_query_offset(kv_heads, window):
    torch.manual_seed(43)
    offsets, lengths = [5, 5, 70, 839], [0, 129, 2817]
    q = torch.randn((851, kv_heads * 8, 64), device="cuda", dtype=torch.bfloat16)
    k = torch.randn((3 * 45 + 3, 64, kv_heads, 64), device=q.device, dtype=q.dtype)
    v = torch.randn_like(k)
    table = torch.randperm(k.shape[0], device=q.device, dtype=torch.int32)[:3 * 45].reshape(3, 45)
    # An empty sequence must never dereference its page table or write output.
    table[0].fill_(-1)
    for b in (1, 2):
        k[table[b, lengths[b] // 64].long(), lengths[b] % 64:] = float("nan")
        v[table[b, lengths[b] // 64].long(), lengths[b] % 64:] = float("nan")
    kp, vp = _pack_cache(k, v)
    cu = torch.tensor(offsets, device=q.device, dtype=torch.int32)
    used = torch.tensor(lengths, device=q.device, dtype=torch.int64)
    out = torch.full_like(q, float("nan"))
    _packed_call(q, kp, vp, out, cu, used, table, 769, 2817, window, True)
    for b in (1, 2):
        _check(q[offsets[b]:offsets[b + 1]][None], k, v, table[b:b + 1, :triton.cdiv(lengths[b], 64)], lengths[b],
               window, out[offsets[b]:offsets[b + 1]][None], full=False)
    assert torch.isnan(out[:offsets[0]]).all()
    assert torch.isnan(out[offsets[-1]:]).all()


@pytest.mark.parametrize("shuffled", [False, True])
@pytest.mark.parametrize("batch", [0, 2])
def test_paged_prefill_empty_packed_cache(shuffled, batch):
    q = torch.empty((0, 16, 64), device="cuda", dtype=torch.bfloat16)
    k = torch.empty((0, 64, 2, 64), device=q.device, dtype=q.dtype)
    v = torch.empty_like(k)
    if shuffled:
        k, v = _pack_cache(k, v)
    cu = torch.zeros(batch + 1, device=q.device, dtype=torch.int32)
    used = torch.zeros(batch, device=q.device, dtype=torch.int32)
    table = torch.empty((batch, 0), device=q.device, dtype=torch.int32)
    out = torch.empty_like(q)
    assert _packed_call(q, k, v, out, cu, used, table, 0, 0, 0, shuffled) is out


@pytest.mark.parametrize("window", [0, 2048])
@pytest.mark.parametrize("sq", [256, 769])
@pytest.mark.parametrize("q_value,k_value", [(4096, 4224), (65536, 66560), (4128, 6368), (66048, 101888),
                                             (2.0**50, 2.0**50), (4096, -4224), (2.0**50, -(2.0**50))])
def test_paged_prefill_large_equal_logits_keep_page_weights(window, sq, q_value, k_value):
    q, k, v, table, _ = _inputs(1, sq, 4096)
    q.fill_(q_value)
    k.fill_(k_value)
    v.zero_()
    for page in range(table.shape[1]):
        v[table[0, page].long()] = page % 2
    out = paged_prefill(q, k, v, table, kv_length=4096, window=window)
    # Every key has exactly the same score: use an analytic uniform mean,
    # with alternating page values so first-page-only normalization fails.
    values = (torch.arange(4096, device=q.device) // 64 % 2).double()
    prefix_sum = torch.cat((torch.zeros(1, device=q.device, dtype=torch.float64), values.cumsum(0)))
    end = torch.arange(sq, device=q.device) + 4096 - sq + 1
    start = (end - window).clamp_min(0) if window else torch.zeros_like(end)
    expected = ((prefix_sum[end] - prefix_sum[start]) / (end - start))[None, :, None, None].expand_as(out)
    torch.testing.assert_close(out.double(), expected, atol=0.003, rtol=0.005)


@pytest.mark.parametrize("shuffled", [False, True])
def test_paged_prefill_packed_qk_cancellation_keeps_page_weights(shuffled):
    sq, sk, window = 4097, 8192, 2048
    q, k, v, table, _ = _inputs(1, sq, sk)
    q.fill_(2.0**15)
    k.fill_(2.0**15)
    k[..., 32:] = -(2.0**15)
    v.zero_()
    # Every dot product is exactly zero, but its first K=32 partial sum
    # would erase a small nonzero accumulator seed in FP32. Distinct values
    # at the window edges expose unequal weighting of boundary/interior pages.
    for page in (96, 97, 126, 127):
        v[table[0, page].long()] = 1
    kp, vp = _pack_cache(k, v) if shuffled else (k, v)
    cu = torch.tensor([0, sq], device=q.device, dtype=torch.int32)
    used = torch.tensor([sk], device=q.device, dtype=torch.int32)
    out = torch.full_like(q, float("nan"))
    _packed_call(q[0], kp, vp, out[0], cu, used, table, sq, sk, window, shuffled)
    pages = torch.arange(sk, device=q.device) // 64
    values = ((pages == 96) | (pages == 97) | (pages == 126) | (pages == 127)).double()
    prefix_sum = torch.cat((torch.zeros(1, device=q.device, dtype=torch.float64), values.cumsum(0)))
    end = torch.arange(sq, device=q.device) + sk - sq + 1
    start = (end - window).clamp_min(0)
    expected = ((prefix_sum[end] - prefix_sum[start]) / (end - start))[None, :, None, None].expand_as(out)
    torch.testing.assert_close(out.double(), expected, atol=0.003, rtol=0.005)
    torch.testing.assert_close(out[0, -1], torch.full_like(out[0, -1], 0.125), atol=0, rtol=0)


def test_paged_prefill_packed_rejects_metadata_rank_and_output_alias():
    q, k, v, table, _ = _inputs(1, 65, 129)
    cu = torch.tensor([0, 65], device=q.device, dtype=torch.int32)
    used = torch.tensor([129], device=q.device, dtype=torch.int32)
    with pytest.raises(InvalidInput, match="overlap"):
        _packed_call(q[0], k, v, q[0], cu, used, table, 65, 129, 0, False)
    bad_used = torch.tensor([[129, 129]], device=q.device, dtype=torch.int32)
    with pytest.raises(InvalidInput):
        _packed_call(q[0], k, v, torch.empty_like(q[0]), cu, bad_used, table, 65, 129, 0, False)


def test_paged_prefill_full_large_values_keep_recovery_guard():
    q, k, v, table, _ = _inputs(1, 2048, 2048)
    q.fill_(1)
    k.fill_(5.5)
    magnitude = (201 / 128) * 2.0**30
    v[table[0, :16].long()] = magnitude
    v[table[0, 16:].long()] = -magnitude
    v[table[0].long(), 63] = 0
    out = paged_prefill(q, k, v, table)
    # The last row has equal probabilities and exact cancellation. Widening
    # the uncentered denominator guard admits a finite but inaccurate PV sum.
    assert torch.count_nonzero(out[0, -1]) == 0


@pytest.mark.parametrize("shuffled", [False, True])
@pytest.mark.parametrize("sk", [2048, 4096])
def test_paged_prefill_packed_large_values_cancellation(shuffled, sk):
    q, k, v, table, _ = _inputs(1, 2048, sk)
    q.fill_(1)
    k.fill_(5.5)
    magnitude = (201 / 128) * 2.0**30
    midpoint = sk // 128
    v[table[0, :midpoint].long()] = magnitude
    v[table[0, midpoint:].long()] = -magnitude
    v[table[0].long(), 63] = 0
    kp, vp = _pack_cache(k, v) if shuffled else (k, v)
    cu = torch.tensor([0, 2048], device=q.device, dtype=torch.int32)
    used = torch.tensor([sk], device=q.device, dtype=torch.int32)
    out = torch.empty_like(q)
    _packed_call(q[0], kp, vp, out[0], cu, used, table, 2048, sk, 0, shuffled)
    assert torch.isfinite(out).all()
    # The sampled center permits the fast path. FP32 PV accumulation can
    # leave roundoff at exact cancellation; bound it relative to the input.
    assert out[0, -1].float().abs().max() < magnitude * 1.0e-6


@pytest.mark.parametrize("shuffled", [False, True])
@pytest.mark.parametrize("bm", [64, 128, 256, 512])
@pytest.mark.parametrize("sk,window", [(128, 0), (4096, 0), (4096, 2048)])
def test_paged_prefill_small_probabilities_large_values(shuffled, bm, sk, window):
    from triton.tlx.ops.kernels.paged_prefill.gfx1250_wmma import launch_packed

    max_q = 65
    q, k, v, table, _ = _inputs(1, max_q, sk)
    q.zero_()
    q[..., 0] = 8
    k.zero_()
    v.zero_()
    # Both keys are visible to every query, including the window's last row.
    position = max(0, sk - window) if window else 0
    page = table[0, position // 64].long()
    key = position % 64
    values = torch.tensor([2.0**120, -(2.0**119), 0, 2.0**115], device=q.device, dtype=q.dtype).repeat(16)
    v[page, key + 1] = values
    cu = torch.tensor([0, max_q], device=q.device, dtype=torch.int32)
    used = torch.tensor([sk], device=q.device, dtype=torch.int32)
    kp, vp = _pack_cache(k, v) if shuffled else (k, v)
    out = torch.empty_like(q)

    def run():
        launch_packed(q[0], kp, vp, table, out[0], cu, used, max_q, window=window, bm=bm, shuffled=shuffled)

    run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    for sq in (17, 33, max_q):
        cu[1] = sq
        for shift in (0, -64, 0):
            k[..., 0] = shift - 256
            k[page, key, :, 0] = shift
            k[page, key + 1, :, 0] = shift - 83
            if shuffled:
                kk, _ = _pack_cache(k, v)
                kp.copy_(kk)
            out.fill_(float("nan"))
            graph.replay()
            # exp(-83) is a normal BF16 number. Scaling it by an extra 2**-16
            # before PV rounds it to zero, silently losing an order-one output.
            # A low sampled center must request recovery too, for every tile size.
            # Other keys carry zero V; exp(-256) does not affect this FP64 sum.
            weight = torch.exp(torch.tensor(-83.0, device=q.device, dtype=torch.float64))
            expected = (values.double() * weight / (1.0 + weight)).expand_as(out[:, :sq])
            torch.testing.assert_close(out[:, :sq].double(), expected, atol=1.0e-5, rtol=0.005)

            assert torch.isnan(out[:, sq:]).all()


@pytest.mark.parametrize("shuffled", [False, True])
def test_paged_prefill_wide_runtime_tail_and_recovery(shuffled):
    max_q, sk = 16385, 65537
    q, k, v, table, _ = _inputs(1, max_q, sk)
    logical_values = (torch.arange(sk, device=q.device) // 64 % 2).double()
    page_values = (torch.arange(table.shape[1], device=q.device) % 2).to(v.dtype)
    v[table[0].long()] = page_values[:, None, None, None]
    v[table[0, -1].long(), 1:] = float("nan")
    kp, vp = _pack_cache(k, v) if shuffled else (k, v)
    cu = torch.tensor([0, max_q], device=q.device, dtype=torch.int32)
    used = torch.tensor([sk], device=q.device, dtype=torch.int32)
    out = torch.empty_like(q)
    args = (q[0], kp, vp, out[0], cu, used, table, max_q, sk, 0, shuffled)
    _packed_call(*args)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _packed_call(*args)
    prefix_sum = torch.cat((torch.zeros(1, device=q.device, dtype=torch.float64), logical_values.cumsum(0)))
    for sq, mode in ((max_q, "cap44"), (65, "negative"), (63, "positive"), (64, "spike"), (max_q, "uniform")):
        cu[1] = sq
        q.fill_(1)
        k.zero_()
        if mode == "cap44":
            k.fill_(5.5)
        elif mode in ("negative", "positive"):
            q.fill_(2.0**50)
            k.fill_(-(2.0**50) if mode == "negative" else 2.0**50)
        elif mode == "spike":
            # An unsampled, fully visible key forces online recovery.
            k[table[0, 511].long(), 7] = 32
        k[table[0, -1].long(), 1:] = float("nan")
        if shuffled:
            kk, _ = _pack_cache(k, v)
            kp.copy_(kk)
        out.fill_(float("nan"))
        graph.replay()
        end = torch.arange(sq, device=q.device) + sk - sq + 1
        expected = torch.ones(sq, device=q.device, dtype=torch.float64) if mode == "spike" else prefix_sum[end] / end
        expected = expected[None, :, None, None].expand_as(out[:, :sq])
        torch.testing.assert_close(out[:, :sq].double(), expected, atol=0.003, rtol=0.005)
        assert torch.isnan(out[:, sq:]).all()


@pytest.mark.parametrize("shuffled", [False, True])
@pytest.mark.parametrize("sq,sk,window", [(513, 2561, 0), (2049, 6146, 2048), (4097, 4137, 0), (4097, 8194, 0)])
def test_paged_prefill_packed_recovery_keeps_rows_distinct(shuffled, sq, sk, window):
    """Equal extreme logits replay every tile; each row still averages only its own visible values."""
    q, k, v, table, _ = _inputs(1, sq, sk)
    q.fill_(1)
    k.fill_(16)
    if sk % 64:
        k[table[:, -1].long(), sk % 64:] = float("nan")
    kp, vp = _pack_cache(k, v) if shuffled else (k, v)
    cu = torch.tensor([0, sq], device=q.device, dtype=torch.int32)
    used = torch.tensor([sk], device=q.device, dtype=torch.int32)
    out = torch.empty_like(q)
    # Repeat: a provisional row landing after its replayed value is a race.
    for _ in range(3):
        out.fill_(float("nan"))
        _packed_call(q[0], kp, vp, out[0], cu, used, table, sq, sk, window, shuffled)
        _check(q, k, v, table, sk, window, out)


@pytest.mark.parametrize("extreme", [False, True])
@pytest.mark.parametrize("sq,sk", [(16384, 16384), (16384, 49183)])
def test_paged_prefill_packed_long_prompt_tiles(extreme, sq, sk):
    """Long global prompts, with and without a cached prefix, including their replay."""
    q, k, v, table, _ = _inputs(1, sq, sk)
    if extreme:
        q.fill_(1)
        k.fill_(16)
        if sk % 64:
            k[table[:, -1].long(), sk % 64:] = float("nan")
    kp, vp = _pack_cache(k, v)
    cu = torch.tensor([0, sq], device=q.device, dtype=torch.int32)
    used = torch.tensor([sk], device=q.device, dtype=torch.int32)
    out = torch.full_like(q, float("nan"))
    _packed_call(q[0], kp, vp, out[0], cu, used, table, sq, sk, 0, True)
    _check(q, k, v, table, sk, 0, out, full=False)


@pytest.mark.parametrize("tuned", [False, True])
@pytest.mark.parametrize("sq,sk,window", [(769, 2817, 0), (2049, 6146, 2048), (16384, 16384, 0), (4097, 20480, 2048)])
def test_paged_prefill_packed_both_kernels(monkeypatch, tuned, sq, sk, window):
    """Both packed kernels stay correct on every regime, whichever one the entry picks."""
    from triton.tlx.ops.kernels.paged_prefill import gfx1250

    monkeypatch.setattr(gfx1250, "_use_tuned", lambda *args: tuned)
    q, k, v, table, _ = _inputs(1, sq, sk)
    kp, vp = _pack_cache(k, v)
    cu = torch.tensor([0, sq], device=q.device, dtype=torch.int32)
    used = torch.tensor([sk], device=q.device, dtype=torch.int32)
    out = torch.full_like(q, float("nan"))
    _packed_call(q[0], kp, vp, out[0], cu, used, table, sq, sk, window, True)
    _check(q, k, v, table, sk, window, out, full=False)


def _inputs(batch, sq, sk, q_offset=0, kv_heads=2):
    torch.manual_seed(41)
    q_storage = torch.full((batch * sq * kv_heads * 8 * 64 + q_offset + 1, ), 13, dtype=torch.bfloat16, device="cuda")
    q = q_storage[q_offset:-1].view(batch, sq, kv_heads * 8, 64).normal_()
    pages = triton.cdiv(sk, 64)
    k = torch.randn((batch * pages + 3, 64, kv_heads, 64), dtype=q.dtype, device=q.device)
    v = torch.randn_like(k)
    table = torch.randperm(k.shape[0], device=q.device, dtype=torch.int32)[:batch * pages].reshape(batch, pages)
    if sk % 64:
        # Padding represents uninitialized cache slots and must not enter PV.
        k[table[:, -1].long(), sk % 64:] = float("nan")
        v[table[:, -1].long(), sk % 64:] = float("nan")
    return q, k, v, table, q_storage


def _check(q, k, v, table, sk, window, out, *, full=True):
    assert out.shape == q.shape and out.dtype == q.dtype
    assert torch.isfinite(out).all()
    sq = q.shape[1]
    if full:
        rows = torch.arange(sq, device=q.device)
    else:
        rows = torch.tensor(
            sorted(
                {x
                 for x in (0, 1, 7, 8, 15, 16, 31, 32, 63, 64, 127, 128, 2047, 2048, sq - 2, sq - 1)
                 if 0 <= x < sq}), device=q.device)
    keys = torch.arange(sk, device=q.device)
    error_sq = torch.zeros((), device=q.device, dtype=torch.float64)
    reference_sq = torch.zeros_like(error_sq)
    for batch in range(q.shape[0]):
        kk = k[table[batch].long()].reshape(-1, k.shape[2], 64)[:sk].double()
        vv = v[table[batch].long()].reshape(-1, k.shape[2], 64)[:sk].double()
        for h in range(q.shape[2]):
            # Bound reference memory while checking every requested query row.
            for positions in rows.split(512):
                scores = q[batch, positions, h].double() @ kk[:, h // 8].T * 0.125
                end = positions[:, None] + sk - sq
                mask = keys[None, :] <= end
                if window:
                    mask &= keys[None, :] > end - window
                ref = scores.masked_fill(~mask, -float("inf")).softmax(-1) @ vv[:, h // 8]
                actual = out[batch, positions, h].double()
                torch.testing.assert_close(actual, ref, atol=0.025, rtol=0.025)
                error_sq += (actual - ref).square().sum()
                reference_sq += ref.square().sum()
    assert error_sq < 0.005**2 * reference_sq


@pytest.mark.parametrize("batch,sq,prefix,offset", [
    (1, 8, 4097, 0),
    (2, 63, 0, 1),
    (3, 65, 17, 0),
    (1, 255, 0, 0),
    (1, 256, 0, 0),
    (1, 512, 0, 0),
    (1, 768, 0, 0),
    (1, 769, 0, 0),
    (1, 2049, 63, 1),
    (1, 4096, 17, 0),
    (1, 4097, 96, 0),
    (2, 4097, 1, 0),
    (1, 8192, 32, 0),
    (1, 8193, 17, 0),
    (1, 8193, 32, 0),
    (1, 8193, 17, 1),
])
@pytest.mark.parametrize("window", [0, 2048])
def test_paged_prefill_boundaries(batch, sq, prefix, offset, window):
    sk = sq + prefix
    q, k, v, table, storage = _inputs(batch, sq, sk, offset)
    out = paged_prefill(q, k, v, table, kv_length=sk, window=window)
    _check(q, k, v, table, sk, window, out, full=sq <= 769)
    assert storage[-1] == 13
    if offset:
        assert storage[0] == 13


@pytest.mark.parametrize("kv_heads", [4, 16])
@pytest.mark.parametrize("window", [0, 2048])
@pytest.mark.parametrize("sq,sk,offset", [(65, 129, 1), (512, 512, 0), (769, 2817, 0), (2048, 8192, 0)])
def test_paged_prefill_head_counts(kv_heads, window, sq, sk, offset):
    q, k, v, table, storage = _inputs(2, sq, sk, offset, kv_heads)
    out = paged_prefill(q, k, v, table, kv_length=sk, window=window)
    _check(q, k, v, table, sk, window, out, full=sq <= 769)
    assert storage[-1] == 13
    if offset:
        assert storage[0] == 13
    # Replay the stable recovery path with the same head strides.
    q.fill_(1)
    k.fill_(16)
    out = paged_prefill(q, k, v, table, kv_length=sk, window=window)
    _check(q, k, v, table, sk, window, out, full=False)


@pytest.mark.parametrize("sq", [2048, 8192, 16384])
@pytest.mark.parametrize("window", [0, 2048])
def test_paged_prefill_full_rows_and_graph_replay(sq, window):
    q, k, v, table, _ = _inputs(1, sq, sq)
    expected = paged_prefill(q, k, v, table, window=window)
    _check(q, k, v, table, sq, window, expected)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = paged_prefill(q, k, v, table, window=window)
    for _ in range(20):
        out.fill_(float("nan"))
        graph.replay()
        assert torch.equal(expected, out)


@pytest.mark.parametrize("sq,prefix,window,offset", [
    (65, 0, 0, 0),
    (512, 0, 0, 0),
    (769, 0, 0, 0),
    (4097, 4097, 2048, 0),
    (8193, 17, 0, 0),
    (8193, 17, 2048, 1),
    # A staged wide tile whose second replay chunk has no valid rows.
    (16385, 0, 0, 0),
])
@pytest.mark.parametrize("mode", ["negative_extreme", "positive", "late_spike"])
def test_paged_prefill_recovery_recomputes_each_replay(sq, prefix, window, offset, mode):
    sk = sq + prefix
    q, k, v, table, _ = _inputs(1, sq, sk, offset)
    paged_prefill(q, k, v, table, kv_length=sk, window=window)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = paged_prefill(q, k, v, table, kv_length=sk, window=window)
    for unsafe in (False, True, False):
        q.normal_()
        k.normal_()
        v.normal_()
        if unsafe and mode == "negative_extreme":
            q.fill_(2.0**50)
            k.fill_(-(2.0**50))
            v.fill_(1)
        elif unsafe and mode == "positive":
            q.fill_(1)
            k.fill_(16)
        elif unsafe:
            q.fill_(1)
            k.zero_()
            k[table[0, -1].long(), 0] = 32
        if sk % 64:
            k[table[:, -1].long(), sk % 64:] = float("nan")
            v[table[:, -1].long(), sk % 64:] = float("nan")
        for _ in range(3):
            out.fill_(float("nan"))
            graph.replay()
            if unsafe and mode == "negative_extreme":
                torch.testing.assert_close(out, torch.ones_like(out), atol=0, rtol=0)
            else:
                _check(q, k, v, table, sk, window, out, full=False)


@pytest.mark.parametrize("bad", [
    "dtype", "shape", "strides", "table_dtype", "table_rank", "table_short", "kv_short", "kv_bool", "window",
    "window_float", "k_alignment", "cpu"
])
def test_paged_prefill_rejects_invalid_inputs(bad):
    q, k, v, table, _ = _inputs(1, 65, 65)
    kwargs = {}
    if bad == "dtype":
        q = q.float()
    elif bad == "shape":
        q = q[:, :, :8].contiguous()
    elif bad == "strides":
        q = torch.empty((*q.shape[:-1], 128), dtype=q.dtype, device=q.device)[..., ::2]
    elif bad == "table_dtype":
        table = table.long()
    elif bad == "table_rank":
        table = table.flatten()
    elif bad == "table_short":
        table = table[:, :1]
    elif bad == "kv_short":
        kwargs["kv_length"] = 64
    elif bad == "kv_bool":
        kwargs["kv_length"] = True
    elif bad == "window":
        kwargs["window"] = 1024
    elif bad == "window_float":
        kwargs["window"] = 0.0
    elif bad == "k_alignment":
        k = torch.empty(k.numel() + 1, dtype=k.dtype, device=k.device)[1:].view_as(k)
    else:
        q, k, v, table = (t.cpu() for t in (q, k, v, table))
    with pytest.raises(InvalidInput):
        paged_prefill(q, k, v, table, **kwargs)


def test_paged_prefill_dispatch_contract():
    q, k, v, table, _ = _inputs(1, 65, 65)
    q.requires_grad_(True)
    with pytest.raises(UnsupportedBackward):
        paged_prefill(q, k, v, table)
    with torch.no_grad():
        _check(q, k, v, table, 65, 0, paged_prefill(q, k, v, table, space="heuristic"))
        with pytest.raises(InvalidInput):
            paged_prefill(q, k, v, table, space="full")
        with pytest.raises(UnsupportedOp):
            paged_prefill(q, k, v, table, space=Space("heuristic", BitwiseInvarianceSpec({"SQ"})))


def test_paged_prefill_uses_tensor_device():
    if torch.cuda.device_count() < 2:
        pytest.skip("Requires two gfx1250 GPUs")
    with torch.cuda.device(1):
        if not is_hip_cdna5():
            pytest.skip("Requires gfx1250 on device 1")
        q, k, v, table, _ = _inputs(1, 65, 65)
    with torch.cuda.device(0):
        out = paged_prefill(q, k, v, table)
        assert torch.cuda.current_device() == 0
    with torch.cuda.device(1):
        _check(q, k, v, table, 65, 0, out)


LOG2E = 1.4426950408889634


def _d128_inputs(seqs, kv_heads=2, nan_padding=True, q_capacity=0, seed=43):
    """Packed head-128 inputs with AITER's shuffled page-64 cache; ``seqs`` holds (query rows, cached prefix)."""
    gen = torch.Generator(device="cuda").manual_seed(seed)
    tokens = sum(s for s, _ in seqs)
    q = torch.randn((max(tokens, q_capacity), kv_heads * 8, 128), generator=gen, device="cuda").to(torch.bfloat16)
    pages = [triton.cdiv(s + p, 64) for s, p in seqs]
    blocks = sum(pages) + 3
    k = torch.randn((blocks, 64, kv_heads, 128), generator=gen, device="cuda").to(torch.bfloat16)
    v = torch.randn_like(k)
    table = torch.zeros((len(seqs), max(pages)), dtype=torch.int32, device="cuda")
    ids = torch.randperm(blocks, device="cuda", dtype=torch.int32)
    used = 0
    for b, ((s, p), n) in enumerate(zip(seqs, pages)):
        table[b, :n] = ids[used:used + n]
        used += n
        if nan_padding and (s + p) % 64:
            # Unused slots of the last page must not reach the output.
            k[table[b, n - 1].long(), (s + p) % 64:] = float("nan")
            v[table[b, n - 1].long(), (s + p) % 64:] = float("nan")
    kp = k.reshape(blocks, 64, kv_heads, 16, 8).permute(0, 2, 3, 1, 4).contiguous()
    vp = v.reshape(blocks, 8, 8, kv_heads, 128).permute(0, 3, 1, 4, 2).contiguous()
    cu = torch.tensor([0] + [sum(s for s, _ in seqs[:i + 1]) for i in range(len(seqs))], dtype=torch.int32,
                      device="cuda")
    lengths = torch.tensor([s + p for s, p in seqs], dtype=torch.int64, device="cuda")
    return q, k, v, kp, vp, table, cu, lengths


def _d128_call(q, kp, vp, out, cu, lengths, table, seqs, window, *, prescaled):
    max_q = max([s for s, _ in seqs], default=0)
    max_k = table.shape[1] * 64
    return paged_attention_prefill(q, kp, vp, out, cu, max_q, lengths, max_k, 128**-0.5, True,
                                   (window - 1, 0) if window else (-1, -1), table, 0, None, None, None,
                                   shuffled_kv_cache=True, q_prescaled=prescaled)


def _d128_check(q, k, v, table, seqs, window, out, *, prescaled, rows_per_seq=None):
    """FP64 reference for each sequence's rows (all, or ``rows_per_seq`` sampled at the edges)."""
    start = 0
    error_sq = torch.zeros((), device=q.device, dtype=torch.float64)
    reference_sq = torch.zeros_like(error_sq)
    for b, (s, p) in enumerate(seqs):
        sk = s + p
        kk = k[table[b].long()].reshape(-1, k.shape[2], 128)[:sk].double()
        vv = v[table[b].long()].reshape(-1, k.shape[2], 128)[:sk].double()
        rows = torch.arange(s, device=q.device)
        if rows_per_seq is not None and s > 2 * rows_per_seq:
            rows = torch.cat([rows[:rows_per_seq], rows[-rows_per_seq:]])
        keys = torch.arange(sk, device=q.device)
        for h in range(q.shape[1]):
            for positions in rows.split(512):
                qq = q[start + positions, h].double()
                scores = qq @ kk[:, h // 8].T * (math.log(2.0) if prescaled else 128**-0.5)
                end = positions[:, None] + p
                mask = keys[None, :] <= end
                if window:
                    mask &= keys[None, :] > end - window
                ref = scores.masked_fill(~mask, -float("inf")).softmax(-1) @ vv[:, h // 8]
                actual = out[start + positions, h].double()
                torch.testing.assert_close(actual, ref, atol=0.025, rtol=0.025)
                error_sq += (actual - ref).square().sum()
                reference_sq += ref.square().sum()
        start += s
    assert error_sq < 0.005**2 * reference_sq


@pytest.mark.parametrize("window", [0, 2047])
@pytest.mark.parametrize("seqs", [
    [(512, 0)],
    [(40, 0)],
    # One valid key on each final page. Full query blocks keep padded rows from triggering replay,
    # so every four-slot ring remainder is checked on the fast path as well.
    [(1, 64 * pages) for pages in range(522, 526)] + [(32, 64 * pages - 31) for pages in range(522, 526)],
    [(300, 0), (700, 0)],
    [(100, 3000)],
    [(1000, 0), (17, 2500), (0, 64)],
    [(1024, 4096)],
    [(2049, 63), (65, 17)],
])
def test_paged_prefill_d128_matches_reference(window, seqs):
    q, k, v, kp, vp, table, cu, lengths = _d128_inputs(seqs, q_capacity=sum(s for s, _ in seqs) + 7)
    out = torch.full_like(q, float("nan"))
    qs = (q.float() * (128**-0.5 * LOG2E)).to(torch.bfloat16)
    _d128_call(qs, kp, vp, out, cu, lengths, table, seqs, window, prescaled=True)
    tokens = int(cu[-1])
    assert torch.isnan(out[tokens:]).all()
    assert torch.isfinite(out[:tokens]).all()
    _d128_check(qs, k, v, table, seqs, window, out, prescaled=True)
    # Without q_prescaled, Q is scaled first: the same kernel input, so the same bits.
    plain = torch.full_like(q, float("nan"))
    _d128_call(q, kp, vp, plain, cu, lengths, table, seqs, window, prescaled=False)
    assert torch.equal(plain[:tokens], out[:tokens])


@pytest.mark.parametrize("seqs", [[(8192, 0)], [(4096, 32768)], [(2048, 40001)]])
def test_paged_prefill_d128_single_sequence_tail_split(seqs):
    """One sequence after a cached prefix of at least 32K keys: the lightest query blocks of a partial last round
    split their keys three ways. A fresh prompt takes one launch."""
    q, k, v, kp, vp, table, cu, lengths = _d128_inputs(seqs)
    out = torch.full_like(q, float("nan"))
    _d128_call(q, kp, vp, out, cu, lengths, table, seqs, 0, prescaled=True)
    assert torch.isfinite(out).all()
    _d128_check(q, k, v, table, seqs, 0, out, prescaled=True, rows_per_seq=160)
    # A second sequence disables the tail split. Check both sequences against the reference.
    seqs2 = seqs + [(64, 0)]
    q2, k2, v2, kp2, vp2, table2, cu2, lengths2 = _d128_inputs(seqs2)
    out2 = torch.full_like(q2, float("nan"))
    _d128_call(q2, kp2, vp2, out2, cu2, lengths2, table2, seqs2, 0, prescaled=True)
    _d128_check(q2, k2, v2, table2, seqs2, 0, out2, prescaled=True, rows_per_seq=160)


def test_paged_prefill_d128_three_way_tail_split(monkeypatch):
    from triton.tlx.ops.kernels.paged_prefill import gfx1250_d128 as d128

    # Two KV heads per 32-query block. Leave one block in the last round (4128 queries on 256 CUs).
    cus = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
    blocks = triton.cdiv(cus, 2) + 1
    seqs = [(32 * blocks, 32768)]
    q, k, v, kp, vp, table, cu, lengths = _d128_inputs(seqs)
    out = torch.full_like(q, float("nan"))
    # The C dispatcher can bypass Python run wrappers on a cache hit.
    monkeypatch.setattr(triton.knobs.runtime, "use_triton_dispatcher", False)
    full = Mock(wraps=d128.full_kernel.run)
    combine = Mock(wraps=d128.tail_combine_kernel.run)
    monkeypatch.setattr(d128.full_kernel, "run", full)
    monkeypatch.setattr(d128.tail_combine_kernel, "run", combine)
    _d128_call(q, kp, vp, out, cu, lengths, table, seqs, 0, prescaled=True)
    assert [call.kwargs["grid"] for call in full.call_args_list] == [(2, blocks - 1), (2, 1, 3)]
    assert full.call_args.kwargs["NSPLIT"] == 3
    assert full.call_args.kwargs["SLOTS"] == 4
    combine.assert_called_once()
    assert combine.call_args.kwargs["SPLITS"] == 3
    assert torch.isfinite(out).all()
    # The split covers the first 32 rows. Also check the last block from the unsplit launch.
    _d128_check(q, k, v, table, seqs, 0, out, prescaled=True, rows_per_seq=32)


@pytest.mark.parametrize("window", [0, 2047])
def test_paged_prefill_d128_large_logits_replay(window):
    """Logits far above the fixed center overflow the row sum: the cold exact pass recomputes the block."""
    seqs = [(1024, 2048)]
    q, k, v, kp, vp, table, cu, lengths = _d128_inputs(seqs)
    q = (q.float() * 30).to(torch.bfloat16)
    out = torch.full_like(q, float("nan"))
    _d128_call(q, kp, vp, out, cu, lengths, table, seqs, window, prescaled=True)
    assert torch.isfinite(out).all()
    _d128_check(q, k, v, table, seqs, window, out, prescaled=True, rows_per_seq=96)


def test_paged_prefill_d128_four_slot_overflow_replay():
    seqs = [(32, 32768)]
    q, k, v, kp, vp, table, cu, lengths = _d128_inputs(seqs)
    # Plant a score of 256 outside the first and peek pages. The fixed-center exp2 must overflow.
    q.fill_(1)
    page = table[0, 1]
    k[page, 0] = 2
    kp[page, :, :, 0, :] = 2
    out = torch.full_like(q, float("nan"))
    _d128_call(q, kp, vp, out, cu, lengths, table, seqs, 0, prescaled=True)
    _d128_check(q, k, v, table, seqs, 0, out, prescaled=True)


def _d128_qparam_pages(seqs, kv_heads=2, pitch_pad=48, seed=7):
    """FP8 pages with per-token asymmetric qparams (codes, then 64 int32 fp16 scale | shift << 16, per (page, KV
    head) row), their BF16 values bf16(fma(code, scale, shift)) as [blocks, 64, KH, 128], and the page table. Unused
    slots of each last page hold NaN codes, and pages no sequence references are all NaN."""
    gen = torch.Generator(device="cuda").manual_seed(seed)
    pages = [triton.cdiv(s + p, 64) for s, p in seqs]
    blocks = sum(pages) + 3
    pitch = 64 * 128 + 256 + pitch_pad
    nan8 = torch.tensor(0x7F, dtype=torch.uint8, device="cuda")
    table = torch.zeros((len(seqs), max(pages)), dtype=torch.int32, device="cuda")
    ids = torch.randperm(blocks, device="cuda", dtype=torch.int32)
    used = 0
    for b, n in enumerate(pages):
        table[b, :n] = ids[used:used + n]
        used += n
    referenced = torch.zeros(blocks, dtype=torch.bool, device="cuda")
    referenced[ids[:used].long()] = True
    views, values = [], []
    for kind in "kv":
        codes = (torch.randn((blocks, kv_heads, 64, 128), generator=gen, device="cuda") * 64).clamp(-440, 440)
        codes = codes.to(torch.float8_e4m3fn).view(torch.uint8)
        codes[~referenced] = nan8
        for b, ((s, p), n) in enumerate(zip(seqs, pages)):
            if (s + p) % 64:
                codes[table[b, n - 1].long(), :, (s + p) % 64:] = nan8
        scale = (torch.rand((blocks, kv_heads, 64), generator=gen, device="cuda") * 0.02 + 0.005).to(torch.float16)
        shift = (torch.randn((blocks, kv_heads, 64), generator=gen, device="cuda") * 0.05).to(torch.float16)
        rows = torch.zeros((blocks, kv_heads, pitch), dtype=torch.uint8, device="cuda")
        if kind == "k":
            laid = codes.view(blocks, kv_heads, 64, 8, 16).permute(0, 1, 3, 2, 4)
            shape, strides = (blocks, kv_heads, 8, 64, 16), (kv_heads * pitch, pitch, 1024, 16, 1)
        else:
            laid = codes.view(blocks, kv_heads, 4, 16, 128).permute(0, 1, 2, 4, 3)
            shape, strides = (blocks, kv_heads, 4, 128, 16), (kv_heads * pitch, pitch, 2048, 16, 1)
        rows[:, :, :64 * 128] = laid.reshape(blocks, kv_heads, -1)
        qp = scale.view(torch.int16).to(torch.int32) & 0xFFFF | (shift.view(torch.int16).to(torch.int32) << 16)
        rows[:, :, 64 * 128:64 * 128 + 256] = qp.contiguous().view(torch.uint8).view(blocks, kv_heads, 256)
        views.append(rows.view(torch.float8_e4m3fn).as_strided(shape, strides))
        # code * scale + shift is exact in FP64, so rounding it to FP32 is the FMA
        val = codes.view(torch.float8_e4m3fn).double() * scale.double()[..., None] + shift.double()[..., None]
        values.append(val.float().to(torch.bfloat16).permute(0, 2, 1, 3).contiguous())
    return views[0], views[1], values[0], values[1], table


def _d128_qparam_call(q, k8, v8, out, cu, lengths, table, seqs, window):
    max_q = max([s for s, _ in seqs], default=0)
    return paged_attention_prefill(q, k8, v8, out, cu, max_q, lengths, table.shape[1] * 64, 128**-0.5, True,
                                   (window - 1, 0) if window else (-1, -1), table, 0, None, None, None,
                                   shuffled_kv_cache=True, q_prescaled=True, kv_qparams=True)


@pytest.mark.parametrize("window", [0, 2047])
@pytest.mark.parametrize("seqs", [
    [(40, 0)],
    [(32, 32768)],
    [(300, 0), (700, 0)],
    [(100, 3000)],
    [(1000, 0), (17, 2500), (0, 64)],
    [(2049, 63), (65, 17)],
])
def test_paged_prefill_d128_fp8_qparams_matches_bf16(window, seqs):
    """FP8 qparam pages give the BF16 kernel's bits on the dequantized values; neither the NaN codes in unused
    slots nor unreferenced or out-of-window pages reach the output."""
    tokens = sum(s for s, _ in seqs)
    q, *_ = _d128_inputs(seqs, q_capacity=tokens + 7)
    q = (q.float() * (128**-0.5 * LOG2E)).to(torch.bfloat16)
    cu = torch.tensor([0] + [sum(s for s, _ in seqs[:i + 1]) for i in range(len(seqs))], dtype=torch.int32,
                      device="cuda")
    lengths = torch.tensor([s + p for s, p in seqs], dtype=torch.int64, device="cuda")
    k8, v8, kd, vd, table = _d128_qparam_pages(seqs)
    out = torch.full_like(q, float("nan"))
    _d128_qparam_call(q, k8, v8, out, cu, lengths, table, seqs, window)
    assert torch.isnan(out[tokens:]).all()
    assert torch.isfinite(out[:tokens]).all()
    _d128_check(q, kd, vd, table, seqs, window, out, prescaled=True)
    blocks, kh = kd.shape[0], kd.shape[2]
    kp = kd.reshape(blocks, 64, kh, 16, 8).permute(0, 2, 3, 1, 4).contiguous()
    vp = vd.reshape(blocks, 8, 8, kh, 128).permute(0, 3, 1, 4, 2).contiguous()
    ref = torch.full_like(q, float("nan"))
    _d128_call(q, kp, vp, ref, cu, lengths, table, seqs, window, prescaled=True)
    assert torch.equal(out[:tokens], ref[:tokens])


def test_paged_prefill_d128_fp8_qparams_rejects_unsupported():
    seqs = [(65, 0)]
    q, _, _, kp, vp, table, cu, lengths = _d128_inputs(seqs)
    k8, v8, *_ = _d128_qparam_pages(seqs)
    out = torch.empty_like(q)
    with pytest.raises(InvalidInput):  # BF16 pages
        paged_attention_prefill(q, kp, vp, out, cu, 65, lengths, 128, 128**-0.5, True, (-1, -1), table, 0, None, None,
                                None, shuffled_kv_cache=True, kv_qparams=True)
    with pytest.raises(InvalidInput):  # linear cache
        paged_attention_prefill(q, k8, v8, out, cu, 65, lengths, 128, 128**-0.5, True, (-1, -1), table, 0, None, None,
                                None, kv_qparams=True)
    with pytest.raises(InvalidInput):  # row pitch too short for the qparams
        short = k8.as_strided(k8.shape, (k8.stride(0), 64 * 128, 1024, 16, 1))
        paged_attention_prefill(q, short, v8, out, cu, 65, lengths, 128, 128**-0.5, True, (-1, -1), table, 0, None,
                                None, None, shuffled_kv_cache=True, kv_qparams=True)
    q64 = torch.randn((65, 16, 64), device="cuda").to(torch.bfloat16)
    with pytest.raises(InvalidInput):  # head dimension 64
        paged_attention_prefill(q64, k8, v8, torch.empty_like(q64), cu, 65, lengths, 128, 0.125, True, (-1, -1), table,
                                0, None, None, None, shuffled_kv_cache=True, kv_qparams=True)


def test_paged_prefill_d128_rejects_unsupported():
    seqs = [(65, 0)]
    q, k, v, kp, vp, table, cu, lengths = _d128_inputs(seqs)
    out = torch.empty_like(q)
    with pytest.raises(InvalidInput):  # head 128 takes only the shuffled cache
        paged_attention_prefill(q, k, v, out, cu, 65, lengths, table.shape[1] * 64, 128**-0.5, True, (-1, -1), table, 0,
                                None, None, None, q_prescaled=True)
    q64, k64, v64, table64, _ = _inputs(1, 65, 65)
    with pytest.raises(InvalidInput):  # q_prescaled is a head-128 option
        _q = q64[0].contiguous()
        paged_attention_prefill(_q, k64, v64, torch.empty_like(_q),
                                torch.tensor([0, 65], dtype=torch.int32, device="cuda"), 65,
                                torch.tensor([65], dtype=torch.int32, device="cuda"), 128, 0.125, True, (-1, -1),
                                table64, 0, None, None, None, q_prescaled=True)
