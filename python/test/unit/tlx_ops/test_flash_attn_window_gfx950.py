"""Correctness for the gfx950 ``tlx.ops.flash_attn_window`` operator. Forward only."""

import pytest
import torch
import triton
from triton._internal_testing import is_hip_cdna4
from triton.tlx.ops import InvalidInput, UnsupportedBackward, flash_attn_window
from triton.tlx.ops.kernels.flash_attn_window import gfx950 as fw
from triton.tlx.ops.kernels.flash_attn_window._shapes import CORRECTNESS_SHAPES

pytestmark = pytest.mark.skipif(not is_hip_cdna4(), reason="gfx950 flash_attn_window requires CDNA4")

DEVICE = triton.runtime.driver.active.get_active_torch_device()
D = 128


def _inputs(batch, heads, kv_heads, context, seed=0):
    generator = torch.Generator(DEVICE).manual_seed(seed)
    return tuple(
        torch.randn(batch, h, context, D, device=DEVICE, dtype=torch.float32, generator=generator).to(torch.bfloat16)
        for h in (heads, kv_heads, kv_heads))


def _reference(q, k, v, window, sm_scale=None):
    group = q.shape[-3] // k.shape[-3]
    k, v = (x.float().repeat_interleave(group, -3) for x in (k, v))
    score = q.float() @ k.transpose(-1, -2) * (D**-0.5 if sm_scale is None else sm_scale)
    pos = torch.arange(q.shape[-2], device=q.device)
    seen = pos[None, :] <= pos[:, None]
    if window:
        seen &= pos[None, :] > pos[:, None] - window
    return score.masked_fill_(~seen, float("-inf")).softmax(-1) @ v


def _check(q, k, v, window=0, sm_scale=None, out=None, run=flash_attn_window):
    if out is None:
        out = torch.empty_like(q)
    out.fill_(float("nan"))
    result = run(q, k, v, window, sm_scale, out=out)
    assert result is out
    torch.testing.assert_close(out.float(), _reference(q, k, v, window, sm_scale), atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("batch,heads,kv_heads,context,head_dim,window,dtype", CORRECTNESS_SHAPES)
def test_flash_attn_window_shapes(batch, heads, kv_heads, context, head_dim, window, dtype):
    assert (head_dim, dtype) == (D, "bf16")
    _check(*_inputs(batch, heads, kv_heads, context), window)


@pytest.mark.parametrize("window", [1, 2, 63, 64, 65, 640, 1023, 1024, 5000])
def test_flash_attn_window_windows(window):
    _check(*_inputs(1, 4, 1, 1024), window)


@pytest.mark.parametrize("context", [1, 63, 64, 65, 257, 1023])
@pytest.mark.parametrize("window", [0, 48])
def test_flash_attn_window_contexts(context, window):
    _check(*_inputs(1, 4, 1, context), window)


@pytest.mark.parametrize("heads,kv_heads", [(1, 1), (3, 3), (32, 1), (128, 1), (12, 2)])
def test_flash_attn_window_heads(heads, kv_heads):
    _check(*_inputs(1, heads, kv_heads, 600), 200)


@pytest.mark.parametrize("window", [0, 300])
@pytest.mark.parametrize("sm_scale", [0.01, 1.0])
def test_flash_attn_window_scale(window, sm_scale):
    _check(*_inputs(1, 4, 1, 1500), window, sm_scale)


@pytest.mark.parametrize("window", [0, 777])
@pytest.mark.parametrize("seg_len", [4, 7, 16])
def test_flash_attn_window_segments(window, seg_len):
    """Every tile split along the keys, at even and odd segment lengths."""
    q, k, v = _inputs(2, 4, 1, 2500)
    _check(q, k, v, window, run=lambda *args, **kw: fw.flash_attn_window(*args, **kw, seg_len=seg_len))


@pytest.mark.parametrize("window", [0, 2048])
def test_flash_attn_window_growing_scores(window):
    """Row maxima that grow along the keys, in both the pipelined prefix and the merge of its segments."""
    q, k, v = _inputs(1, 4, 1, 4096)
    q = torch.ones_like(q)
    k = (k.float() * 0.1 + torch.linspace(-8, 8, 4096, device=DEVICE)[None, None, :, None]).to(k.dtype)
    _check(q, k, v, window)


@pytest.mark.parametrize("window", [0, 200])
def test_flash_attn_window_strided(window):
    """Q/K/V as views of one (tokens, QKV heads, D) buffer, and out as a view whose surroundings stay untouched."""
    T, heads, kv_heads = 900, 4, 2
    buf = torch.randn(T, heads + 2 * kv_heads + 1, D, device=DEVICE, dtype=torch.bfloat16)
    q, k, v = (buf[:, lo:lo + n].transpose(0, 1)
               for lo, n in ((0, heads), (heads, kv_heads), (heads + kv_heads, kv_heads)))
    whole = torch.full((T, heads + 2, D + 32), 7.0, device=DEVICE, dtype=torch.bfloat16)
    out = whole[:, 1:1 + heads, 16:16 + D].transpose(0, 1)
    _check(q, k, v, window, out=out)
    out.fill_(7.0)
    assert (whole == 7.0).all()


def test_flash_attn_window_reads_only_visible_keys():
    """NaN keys and values after the last token of a longer buffer never reach the output."""
    q, k, v = _inputs(1, 4, 1, 1100)
    k[:, :, 1001:] = float("nan")
    v[:, :, 1001:] = float("nan")
    _check(q[:, :, :1001], k[:, :, :1001], v[:, :, :1001], 130)


def test_flash_attn_window_no_out_and_rank3():
    q, k, v = _inputs(1, 4, 1, 512)
    torch.testing.assert_close(flash_attn_window(q[0], k[0], v[0], 100),
                               flash_attn_window(q, k, v, 100)[0], rtol=0, atol=0)


def test_flash_attn_window_rejects():
    q, k, v = _inputs(1, 4, 2, 128)
    for bad in (dict(q=q[:, :3]), dict(k=k[:, :, :64]), dict(q=q[..., :64], k=k[..., :64], v=v[..., :64]),
                dict(q=q.half(), k=k.half(), v=v.half()), dict(window=-1), dict(window=True), dict(sm_scale=0.0),
                dict(out=q), dict(out=torch.empty_like(q)[:, :, :1].expand_as(q)),
                dict(out=torch.empty_like(q).as_strided(q.shape, (65536, 16384, 64, 1))), dict(q=q[..., None]),
                dict(q=q.transpose(2, 3)), dict(space="full")):
        with pytest.raises(InvalidInput):
            flash_attn_window(**{"q": q, "k": k, "v": v, **bad})
    with pytest.raises(UnsupportedBackward):
        flash_attn_window(q.clone().requires_grad_(), k, v)
