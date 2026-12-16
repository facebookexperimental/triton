"""sm80 L1 correctness for ``tlx.ops.hstu_attn_dev`` and ``tlx.ops.hstu_attn_dev_backward``."""

import pytest
import torch
from triton._internal_testing import is_cuda
from triton.tlx.ops import InvalidInput, UnsupportedOp, hstu_attn_dev, hstu_attn_dev_backward
from triton.tlx.ops.kernels.hstu_attn._shapes import SYNTHETIC

pytestmark = pytest.mark.skipif(not (is_cuda() and torch.cuda.get_device_capability() == (8, 0)),
                                reason="requires an sm80 GPU")

PRECISION = 8e-3
RAGGED = (1, 2, 31, 32, 33, 63, 64, 65, 127, 128, 129, 300, 1000)


def _inputs(lengths, H, D, targets=True, seed=0, row_stride=None):
    torch.manual_seed(seed)
    lengths = torch.tensor(lengths, device="cuda", dtype=torch.int64)
    offsets = torch.zeros(len(lengths) + 1, device="cuda", dtype=torch.int64)
    offsets[1:] = torch.cumsum(lengths, 0)
    total = int(offsets[-1])
    # A row stride above H * D views q, k and v out of one fused buffer.
    fused = torch.randn(total, row_stride or 3 * H * D, device="cuda", dtype=torch.bfloat16)
    q, k, v = (fused[:, i * H * D:(i + 1) * H * D].view(total, H, D) for i in range(3))
    if row_stride is None:
        q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
    num_targets = (torch.rand(len(lengths), device="cuda") * (lengths + 1)).long() if targets else None
    return q, k, v, offsets, num_targets


def _reference(q, k, v, offsets, max_seq_len, alpha, attn_scale, num_targets, max_attn_len=0, full_attn_size=0):
    """FP32 HSTU attention, one dense sequence at a time."""
    outs = []
    for b in range(offsets.numel() - 1):
        s, e = int(offsets[b]), int(offsets[b + 1])
        n = e - s
        n_history = n - int(num_targets[b]) if num_targets is not None else n
        i = torch.arange(n, device=q.device)
        pos = torch.clamp(i, max=n_history)
        before = pos[None, :] < pos[:, None]
        if max_attn_len:
            band = (pos[:, None] - pos[None, :]) <= max_attn_len
            if full_attn_size:
                band = band | (pos[:, None] >= n_history - full_attn_size)
            before = before & band
        valid = (i[:, None] == i[None, :]) | before
        qk = torch.einsum("qhd,khd->hqk", q[s:e].float(), k[s:e].float()) * alpha
        if attn_scale is None:
            scale = 1.0 / max_seq_len
        elif attn_scale.ndim == 0:
            scale = attn_scale.float()
        else:
            scale = attn_scale[s:e].float()[None, :, None]
        act = torch.nn.functional.silu(qk) * scale * valid[None]
        outs.append(torch.einsum("hqk,khd->qhd", act, v[s:e].float()))
    return torch.cat(outs, 0)


def _assert_close(actual, expected):
    torch.testing.assert_close(actual, expected.to(actual.dtype), atol=PRECISION * expected.abs().max().item(),
                               rtol=PRECISION)


def _reference_grads(q, k, v, offsets, max_seq_len, alpha, attn_scale, num_targets, dout, **mask):
    leaves = [t.detach().float().requires_grad_() for t in (q, k, v)]
    out = _reference(*leaves, offsets, max_seq_len, alpha, attn_scale, num_targets, **mask)
    return torch.autograd.grad(out, leaves, dout.float())


@pytest.mark.parametrize("Z,MAX_SEQ_LEN,H,HEAD_DIM,causal,dtype_name", SYNTHETIC)
def test_hstu_attn_uniform(Z, MAX_SEQ_LEN, H, HEAD_DIM, causal, dtype_name):
    q, k, v, offsets, _ = _inputs([MAX_SEQ_LEN] * Z, H, HEAD_DIM, targets=False, seed=Z + MAX_SEQ_LEN)
    attn_scale = torch.tensor(1.0 / MAX_SEQ_LEN, device="cuda")
    alpha = HEAD_DIM**-0.5
    out = hstu_attn_dev(q, k, v, offsets, MAX_SEQ_LEN, attn_scale, alpha=alpha, causal=causal)
    _assert_close(out, _reference(q, k, v, offsets, MAX_SEQ_LEN, alpha, attn_scale, None))


@pytest.mark.parametrize("scale_kind", ["none", "scalar", "dynamic"])
@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("targets", [False, True])
def test_hstu_attn_ragged(scale_kind, head_dim, targets):
    q, k, v, offsets, num_targets = _inputs(RAGGED, 2, head_dim, targets=targets, row_stride=6 * 128)
    max_seq_len = max(RAGGED)
    attn_scale = {
        "none": None,
        "scalar": torch.tensor(1.0 / max_seq_len, device="cuda"),
        "dynamic": torch.rand(q.shape[0], device="cuda") / max_seq_len,
    }[scale_kind]
    out = hstu_attn_dev(q, k, v, offsets, max_seq_len, attn_scale, alpha=head_dim**-0.5, num_targets=num_targets)
    _assert_close(out, _reference(q, k, v, offsets, max_seq_len, head_dim**-0.5, attn_scale, num_targets))
    torch.testing.assert_close(
        hstu_attn_dev(q, k, v, offsets, max_seq_len, attn_scale, alpha=head_dim**-0.5, num_targets=num_targets), out,
        atol=0, rtol=0)


@pytest.mark.parametrize("max_seq_len", [1000, 4100])  # 64- and 128-row KV blocks
@pytest.mark.parametrize("targets", [False, True])
def test_hstu_attn_autograd(max_seq_len, targets):
    lengths = [max_seq_len, 7, 300, max_seq_len // 2, 129]
    q, k, v, offsets, num_targets = _inputs(lengths, 2, 128, targets=targets, seed=max_seq_len)
    q, k, v = (t.requires_grad_() for t in (q, k, v))
    attn_scale = torch.tensor(1.0 / max_seq_len, device="cuda")
    alpha = 128**-0.5
    out = hstu_attn_dev(q, k, v, offsets, max_seq_len, attn_scale, alpha=alpha, num_targets=num_targets)
    dout = torch.randn_like(out)
    out.backward(dout)
    expected = _reference_grads(q, k, v, offsets, max_seq_len, alpha, attn_scale, num_targets, dout)
    for actual, ref in zip((q.grad, k.grad, v.grad), expected):
        _assert_close(actual, ref)


@pytest.mark.parametrize("max_attn_len, full_attn_size", [(0, 0), (40, 0), (40, 64), (200, 300)])
def test_hstu_attn_backward_band(max_attn_len, full_attn_size):
    q, k, v, offsets, num_targets = _inputs(RAGGED, 4, 128, row_stride=4 * 4 * 128, seed=max_attn_len)
    max_seq_len = max(RAGGED)
    alpha = 128**-0.5
    dout = torch.randn_like(q)
    grads = torch.empty(q.shape[0], 4, 3 * 128, device="cuda", dtype=torch.bfloat16)
    out = tuple(grads[..., i * 128:(i + 1) * 128] for i in range(3))
    actual = hstu_attn_dev_backward(dout, q, k, v, offsets, max_seq_len, None, alpha=alpha, num_targets=num_targets,
                                    max_attn_len=max_attn_len, full_attn_size=full_attn_size, out=out)
    assert all(a is o for a, o in zip(actual, out))
    expected = _reference_grads(q, k, v, offsets, max_seq_len, alpha, None, num_targets, dout,
                                max_attn_len=max_attn_len, full_attn_size=full_attn_size)
    for a, ref in zip(actual, expected):
        _assert_close(a, ref)


@pytest.mark.parametrize(
    "case",
    ["non_causal", "contextual", "max_attn_len", "gqa", "fp16", "grad_d64", "grad_dynamic_scale", "full_attn_size",
     "strided_offsets", "strided_targets", "strided_scale", "grad_attn_scale"],
)
def test_hstu_attn_rejects(case):
    head_dim = 64 if case == "grad_d64" else 128
    q, k, v, offsets, num_targets = _inputs([100, 200], 2, head_dim)
    attn_scale = torch.tensor(1.0 / 200, device="cuda")
    kwargs = dict(alpha=head_dim**-0.5, num_targets=num_targets)
    error = InvalidInput
    if case == "non_causal":
        kwargs["causal"] = False
    elif case == "contextual":
        kwargs["contextual_seq_len"] = 4
    elif case == "max_attn_len":
        kwargs["max_attn_len"] = 16
    elif case == "gqa":
        k, v = k[:, :1], v[:, :1]
    elif case == "fp16":
        q, k, v = q.half(), k.half(), v.half()
    elif case in ("grad_d64", "grad_dynamic_scale"):
        q.requires_grad_()
        if case == "grad_dynamic_scale":
            attn_scale = torch.full((q.shape[0], ), 1.0 / 200, device="cuda")
    elif case == "full_attn_size":
        kwargs.update(max_attn_len=16, full_attn_size=8)
        error = UnsupportedOp
    elif case == "strided_offsets":
        offsets = offsets.repeat_interleave(2)[::2]
    elif case == "strided_targets":
        kwargs["num_targets"] = num_targets.repeat_interleave(2)[::2]
    elif case == "strided_scale":
        attn_scale = torch.full((2 * q.shape[0], ), 1.0 / 200, device="cuda")[::2]
    elif case == "grad_attn_scale":
        attn_scale.requires_grad_()
        error = UnsupportedOp
    with pytest.raises(error):
        hstu_attn_dev(q, k, v, offsets, 200, attn_scale, **kwargs)


def test_hstu_attn_backward_rejects_dynamic_scale():
    q, k, v, offsets, num_targets = _inputs([100, 200], 2, 128)
    with pytest.raises(InvalidInput):
        hstu_attn_dev_backward(torch.randn_like(q), q, k, v, offsets, 200, torch.full((q.shape[0], ), 0.005,
                                                                                      device="cuda"))
    # The differentiable forward rejects a trainable attn_scale (above); the graph-free backward
    # op, whose contract is only (dq, dk, dv), still takes one.
    attn_scale = torch.tensor(0.005, device="cuda", requires_grad=True)
    dq, dk, dv = hstu_attn_dev_backward(torch.randn_like(q), q, k, v, offsets, 200, attn_scale)
    assert dq.shape == dk.shape == dv.shape == q.shape
    # A caller under no_grad asks for no gradient at all, so the same scale is fine there too.
    with torch.no_grad():
        out = hstu_attn_dev(q, k, v, offsets, 200, attn_scale, num_targets=num_targets)
    assert out.shape == q.shape
