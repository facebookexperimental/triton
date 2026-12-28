"""Public-operator correctness for the sm100 paged causal GQA prefill (``tlx.ops.paged_attention_prefill``)."""

import math

import pytest
import torch
import triton
from triton._internal_testing import is_blackwell
from triton.tlx.ops import InvalidInput, paged_attention_prefill

requires_sm100 = pytest.mark.skipif(not is_blackwell(), reason="Requires sm100")

# (query lengths, KV lengths): fresh, prefix, ragged with an empty and a query-free sequence, decode rows.
SHAPES = {
    "fresh": ([77], [77]),
    "prefix": ([200], [1000]),
    "ragged": ([5, 130, 0, 64], [5, 900, 17, 64]),
    "decode_mix": ([1, 1, 300, 1], [4000, 33, 2500, 129]),
    "multi_tile": ([1000], [5000]),
}


def _inputs(q_lens, kv_lens, q_heads, kv_heads, head_dim, page, seed=0):
    """Pages scattered over the pool; unreferenced pages and the tail of each last page hold NaN."""
    gen = torch.Generator().manual_seed(seed)
    pages = [triton.cdiv(n, page) for n in kv_lens]
    blocks = sum(pages) + 3
    perm = torch.randperm(blocks, generator=gen)
    table = torch.zeros((len(kv_lens), max(1, max(pages))), dtype=torch.int32)
    used = 0
    for b, n in enumerate(pages):
        table[b, :n] = perm[used:used + n].int()
        used += n
    q = (torch.randn((sum(q_lens), q_heads, head_dim), generator=gen) * 0.5).to(torch.bfloat16).cuda()
    k = torch.randn((blocks, page, kv_heads, head_dim), generator=gen).to(torch.bfloat16).cuda()
    v = torch.randn((blocks, page, kv_heads, head_dim), generator=gen).to(torch.bfloat16).cuda()
    live = torch.zeros((blocks, page), dtype=torch.bool)
    for b, n in enumerate(kv_lens):
        for t in range(0, n, page):
            live[table[b, t // page], :min(page, n - t)] = True
    live = live.cuda()[:, :, None, None].expand_as(k)
    k.masked_fill_(~live, float("nan"))
    v.masked_fill_(~live, float("nan"))
    cu = torch.zeros(len(q_lens) + 1, dtype=torch.int32)
    cu[1:] = torch.tensor(q_lens).cumsum(0)
    return q, k, v, cu.cuda(), torch.tensor(kv_lens, dtype=torch.int32).cuda(), table.cuda()


def _reference(q, k, v, cu, kv_lens, table, window):
    page = k.shape[1]
    out = torch.zeros_like(q, dtype=torch.float32)
    for b, lk in enumerate(kv_lens.tolist()):
        a, e = int(cu[b]), int(cu[b + 1])
        if e == a:
            continue
        t = torch.arange(lk, device=q.device)
        rows = table[b, t // page].long() * page + t % page
        kk = k.reshape(-1, k.shape[2], k.shape[3])[rows].float()
        vv = v.reshape(-1, v.shape[2], v.shape[3])[rows].float()
        group = q.shape[1] // k.shape[2]
        kk, vv = kk.repeat_interleave(group, 1), vv.repeat_interleave(group, 1)
        qq = q[a:e].float()
        last = lk - (e - a) + torch.arange(e - a, device=q.device)[:, None]
        keep = t[None, :] <= last
        if window > 0:
            keep &= t[None, :] > last - window
        s = torch.einsum("qhd,khd->hqk", qq, kk) / math.sqrt(q.shape[2])
        s = s.masked_fill(~keep[None], float("-inf"))
        out[a:e] = torch.einsum("hqk,khd->qhd", torch.softmax(s, -1), vv)
    return out


def _call(q, k, v, cu, kv_lens, table, window=0, out=None):
    out = torch.empty_like(q) if out is None else out
    return paged_attention_prefill(q, k, v, out, cu, int(
        (cu[1:] - cu[:-1]).max()), kv_lens, table.shape[1] * k.shape[1], q.shape[2]**-0.5, True,
                                   (window - 1, 0) if window > 0 else (-1, -1), table, 0.0, None, None, None)


@requires_sm100
@pytest.mark.parametrize("shape", list(SHAPES))
@pytest.mark.parametrize("page", [64, 2128])
@pytest.mark.parametrize("heads", [(32, 2), (8, 8)])
@pytest.mark.parametrize("head_dim", [64, 128])
def test_paged_prefill_sm100(shape, page, heads, head_dim):
    q_lens, kv_lens = SHAPES[shape]
    inputs = _inputs(q_lens, kv_lens, *heads, head_dim, page)
    out = _call(*inputs)
    ref = _reference(*inputs, window=0)
    assert not out.isnan().any()
    torch.testing.assert_close(out.float(), ref, atol=2e-2, rtol=0)


@requires_sm100
@pytest.mark.parametrize("window", [1, 256])
def test_paged_prefill_sm100_window(window):
    inputs = _inputs([300, 1], [333, 4000], 32, 2, 128, 2128)
    torch.testing.assert_close(
        _call(*inputs, window=window).float(), _reference(*inputs, window=window), atol=2e-2, rtol=0)


@requires_sm100
def test_paged_prefill_sm100_rejects_fp8_kv():
    q, k, v, cu, kv_lens, table = _inputs([8], [8], 8, 8, 128, 64)
    with pytest.raises(InvalidInput):
        _call(q, k.to(torch.float8_e4m3fn), v.to(torch.float8_e4m3fn), cu, kv_lens, table)


@requires_sm100
@pytest.mark.parametrize("layout", ["interleaved", "different_inner_strides"])
def test_paged_prefill_sm100_interleaved_cache_and_strided_table(layout):
    page = 64 if layout == "interleaved" else 63
    q, k, v, cu, kv_lens, table = _inputs([130, 64], [300, 64], 8, 8, 64, page)
    packed_out = _call(q, k, v, cu, kv_lens, table)
    if layout == "interleaved":
        cache = torch.empty((k.shape[0], 2, *k.shape[1:]), dtype=k.dtype, device=q.device)
        cache[:, 0], cache[:, 1] = k, v
        k, v = cache[:, 0], cache[:, 1]
    else:
        k = k.transpose(1, 2).contiguous().transpose(1, 2)
        storage = torch.empty((*v.shape[:-1], v.shape[-1] + 8), dtype=v.dtype, device=v.device)
        storage[..., 8:] = v
        v = storage[..., 8:]
    wide = torch.full((table.shape[0], 2 * table.shape[1]), 999, dtype=torch.int32, device=q.device)
    wide[:, ::2] = table
    table = wide[:, ::2]
    assert not k.is_contiguous() and not v.is_contiguous() and not table.is_contiguous()
    out = _call(q, k, v, cu, kv_lens, table)
    torch.testing.assert_close(out, packed_out, atol=0, rtol=0)
    ref = _reference(q, k, v, cu, kv_lens, table, window=0)
    torch.testing.assert_close(out.float(), ref, atol=2e-2, rtol=0)


@requires_sm100
def test_paged_prefill_sm100_keeps_padding_rows():
    """Rows outside cu_q keep their sentinel, through a strided out and a permuted q."""
    q, k, v, cu, kv_lens, table = _inputs([130, 64], [300, 64], 8, 8, 64, 64)
    tokens, heads, head_dim = q.shape
    q = torch.cat([q, torch.zeros((7, heads, head_dim), dtype=q.dtype, device=q.device)])
    q = q.transpose(0, 1).contiguous().transpose(0, 1)
    storage = torch.full((tokens + 7, heads, head_dim + 8), 123.0, dtype=q.dtype, device=q.device)
    out = storage[:, :, :head_dim]
    assert not q.is_contiguous() and not out.is_contiguous()
    _call(q, k, v, cu, kv_lens, table, out=out)
    ref = _reference(q[:tokens], k, v, cu, kv_lens, table, window=0)
    torch.testing.assert_close(out[:tokens].float(), ref, atol=2e-2, rtol=0)
    torch.testing.assert_close(out[tokens:], torch.full_like(out[tokens:], 123.0))


@requires_sm100
def test_paged_prefill_sm100_three_kv_heads():
    """Three KV heads at D128: a gathered row is 384 wide, which is not a power of two."""
    inputs = _inputs([130, 5], [300, 77], 6, 3, 128, 64)
    out = _call(*inputs)
    ref = _reference(*inputs, window=0)
    assert not out.isnan().any()
    torch.testing.assert_close(out.float(), ref, atol=2e-2, rtol=0)
