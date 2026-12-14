"""L1 correctness for ``tlx.ops.flash_attn_varlen`` on Ampere: forward, causal and windowed, with and without KV splits."""

import itertools

import pytest
import torch
from triton._internal_testing import is_cuda
from triton.tlx.ops.kernels.flash_attn_varlen import sm80 as _sm80

pytestmark = pytest.mark.skipif(not (is_cuda() and torch.cuda.get_device_capability() == (8, 0)),
                                reason="requires an sm80 GPU")

FWD_TOL = dict(atol=2e-2, rtol=2e-2)


def _cu(lengths):
    return torch.tensor([0, *itertools.accumulate(lengths)], device="cuda", dtype=torch.int32)


def _reference(q, k, v, cu_q, cu_k, causal, window, scale):
    """FP32 attention per sequence with flash-attn's bottom-right band; a row with no key is 0."""
    left, right = window
    if causal:
        right = 0
    group = q.shape[1] // k.shape[1]
    outs = []
    for b in range(cu_q.numel() - 1):
        q0, q1, k0, k1 = cu_q[b].item(), cu_q[b + 1].item(), cu_k[b].item(), cu_k[b + 1].item()
        qs = q[q0:q1].float()
        ks = k[k0:k1].float().repeat_interleave(group, 1)
        vs = v[k0:k1].float().repeat_interleave(group, 1)
        s = torch.einsum("qhd,khd->hqk", qs, ks) * scale
        rel = (torch.arange(k1 - k0, device=q.device)[None, :] - torch.arange(q1 - q0, device=q.device)[:, None] -
               ((k1 - k0) - (q1 - q0)))
        keep = torch.ones_like(rel, dtype=torch.bool)
        if left >= 0:
            keep &= rel >= -left
        if right >= 0:
            keep &= rel <= right
        s = s.masked_fill(~keep, float("-inf"))
        p = torch.softmax(s, -1).nan_to_num(0.0)
        outs.append(torch.einsum("hqk,khd->qhd", p, vs))
    return torch.cat(outs) if outs else q.float() * 0


def _check(lens_q, lens_k, causal=False, window=(-1, -1), heads=2, kv_heads=None, head_dim=128, dtype=torch.float16,
           scale=None):
    from triton.tlx.ops import flash_attn_varlen

    torch.manual_seed(20)
    kv_heads = kv_heads or heads
    q = torch.randn(sum(lens_q), heads, head_dim, device="cuda", dtype=dtype)
    k = torch.randn(sum(lens_k), kv_heads, head_dim, device="cuda", dtype=dtype)
    v = torch.randn(sum(lens_k), kv_heads, head_dim, device="cuda", dtype=dtype)
    cu_q, cu_k = _cu(lens_q), _cu(lens_k)
    out = flash_attn_varlen(q, k, v, cu_q, cu_k, max(lens_q), max(lens_k), scale, causal=causal, window_size=window)
    ref = _reference(q, k, v, cu_q, cu_k, causal, window, head_dim**-0.5 if scale is None else scale)
    assert out.dtype == dtype and out.shape == q.shape
    torch.testing.assert_close(out.float(), ref, **FWD_TOL)


LENGTHS = [
    [1],
    # Partial, exact and one-past tiles of the 128-row query and 64-row key blocks.
    [5, 64, 65, 127, 128, 129, 255, 256, 257, 300],
    [700, 129, 1, 1000],
]
WINDOWS = [(-1, -1), (256, 0), (100, 100), (0, 0), (300, -1), (64, 64)]


@pytest.mark.parametrize("lens", LENGTHS)
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("window", WINDOWS)
def test_self_attention(lens, causal, window):
    _check(lens, lens, causal=causal, window=window)


@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("window", [(-1, -1), (64, 0)])
@pytest.mark.parametrize(
    "lens_q,lens_k",
    [
        # More keys than queries: causal rows see the whole key prefix.
        ([100, 37], [250, 600]),
        # Fewer keys than queries: causal rows before the offset see no key and return 0.
        ([300, 600], [120, 50]),
        # Empty sequences are skipped without disturbing their neighbours.
        ([0, 100, 0, 257], [0, 100, 0, 257]),
        # Queries with no keys return 0.
        ([50, 70], [0, 90]),
    ],
)
def test_ragged(lens_q, lens_k, causal, window):
    _check(lens_q, lens_k, causal=causal, window=window)


@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("window", [(-1, -1), (64, 0)])
def test_short_queries(causal, window):
    """A few dozen queries per sequence over a long key sequence: candidate tokens over a user history."""
    lens_q = torch.randint(1, 129, (24, ), generator=torch.Generator().manual_seed(1)).tolist()
    lens_k = torch.randint(1, 2000, (24, ), generator=torch.Generator().manual_seed(2)).tolist()
    _check(lens_q, lens_k, causal=causal, window=window)


@pytest.mark.parametrize("causal, window", [(False, (-1, -1)), (False, (100, 100)), (True, (256, 0))])
def test_gqa(causal, window):
    _check([300, 129, 513], [300, 129, 513], causal=causal, window=window, heads=8, kv_heads=2)


@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("causal, window", [(False, (-1, -1)), (True, (256, 0))])
def test_dtypes_and_head_dims(head_dim, dtype, causal, window):
    _check([200, 700], [200, 1300], causal=causal, window=window, head_dim=head_dim, dtype=dtype)


@pytest.mark.parametrize("causal, window", [(False, (-1, -1)), (True, (-1, -1)), (False, (1000, 1000))])
@pytest.mark.parametrize("head_dim", [64, 128])
def test_split_kv(causal, window, head_dim):
    """Two sequences with long keys launch 12 query tiles, so the KV range is split and merged."""
    lens_q, lens_k = [300, 129], [5000, 3001]
    slots = 2 * torch.cuda.get_device_properties(0).multi_processor_count
    assert _sm80.num_splits(3 * 2 * 2, 2128 // 64, slots) > 1
    _check(lens_q, lens_k, causal=causal, window=window, head_dim=head_dim)


def test_onefeed_cross_attention():
    """OneFeed merge-net attention (Vanguard case 1765810494513395): a few users' candidate tokens over their
    histories, 2 heads, head_dim 128, with the model's scale sqrt(128)."""
    lens_q = [3024, 2700, 3360]
    lens_k = [12000, 5000, 900]
    _check(lens_q, lens_k, scale=128**0.5)


def test_num_splits():
    assert _sm80.num_splits(300, 100, 216) == 1
    # 48 tiles fill 216 slots best with 4 or 8 splits (89%); 4 is the fewer.
    assert _sm80.num_splits(48, 200, 216) == 4
    # Too few KV blocks to split.
    assert _sm80.num_splits(6, 6, 216) == 1


def test_rejects_invalid_window():
    from triton.tlx.ops import InvalidInput, flash_attn_varlen

    q = torch.randn(10, 2, 128, device="cuda", dtype=torch.float16)
    cu = _cu([10])
    with pytest.raises(InvalidInput):
        flash_attn_varlen(q, q, q, cu, cu, 10, 10, window_size=(-2, 0))
