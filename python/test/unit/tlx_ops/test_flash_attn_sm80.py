"""L1 correctness for the Ampere ``tlx.ops.flash_attn`` backend."""

import pytest
import torch
import triton
from triton._internal_testing import is_cuda
from triton.tlx.ops import InvalidInput, UnsupportedBackward, flash_attn
from triton.tlx.ops.kernels.flash_attn import sm80 as _sm80
from triton.tlx.ops.kernels.flash_attn._shapes import (
    CORRECTNESS_SHAPES,
    FlashAttentionShape,
    SYNTHETIC,
)

pytestmark = pytest.mark.skipif(not (is_cuda() and torch.cuda.get_device_capability() == (8, 0)),
                                reason="requires an sm80 GPU")

DTYPES = {"fp16": torch.float16, "bf16": torch.bfloat16}
# Partial Q and KV tiles, a single short tile, and causal tails.
TAIL_SHAPES = tuple(
    FlashAttentionShape(batch, heads, context, head_dim, causal, dtype)
    for dtype in ("fp16", "bf16")
    for head_dim in (64, 128)
    for batch, heads, context, causal in ((2, 2, 100, False), (1, 1, 1, False), (1, 3, 257, True), (2, 2, 600, True)))
FWD_SHAPES = tuple(
    dict.fromkeys((
        *(shape for shape in CORRECTNESS_SHAPES if shape.head_dim in (64, 128)),
        *(shape._replace(dtype="bf16") for shape in SYNTHETIC),
        *TAIL_SHAPES,
    )))


def _qkv(Z, H, N_Q, N_KV, HEAD_DIM, dtype):
    q = torch.randn((Z, H, N_Q, HEAD_DIM), device="cuda", dtype=dtype)
    k, v = (torch.randn((Z, H, N_KV, HEAD_DIM), device="cuda", dtype=dtype) for _ in range(2))
    return q, k, v


def _check(out, q, k, v, causal, scale):
    atol = 1e-2 if q.dtype == torch.float16 else 4e-2
    assert out.dtype == q.dtype and out.shape == q.shape
    for idx in range(q.shape[0]):
        batch = slice(idx, idx + 1)
        ref = torch.nn.functional.scaled_dot_product_attention(q[batch], k[batch], v[batch], is_causal=causal,
                                                               scale=scale)
        torch.testing.assert_close(out[batch], ref, atol=atol, rtol=0)


@pytest.mark.parametrize("Z,H,N_CTX,HEAD_DIM,causal,dtype_name", FWD_SHAPES)
def test_flash_attn_fwd(Z, H, N_CTX, HEAD_DIM, causal, dtype_name):
    torch.manual_seed(0)
    q, k, v = _qkv(Z, H, N_CTX, N_CTX, HEAD_DIM, DTYPES[dtype_name])
    scale = None if causal else 0.7
    _check(flash_attn(q, k, v, causal=causal, sm_scale=scale), q, k, v, causal, scale)


@pytest.mark.parametrize("N_Q,N_KV", ((1, 4096), (100, 257), (1024, 96), (4096, 1)))
@pytest.mark.parametrize("HEAD_DIM", (64, 128))
def test_flash_attn_fwd_cross(N_Q, N_KV, HEAD_DIM):
    torch.manual_seed(0)
    q, k, v = _qkv(2, 3, N_Q, N_KV, HEAD_DIM, torch.bfloat16)
    _check(flash_attn(q, k, v), q, k, v, False, None)


def test_flash_attn_fwd_strided():
    torch.manual_seed(0)
    # BSHD storage viewed as BHSD: non-contiguous batch/head/sequence strides.
    q, k, v = (torch.randn((2, 300, 4, 128), device="cuda", dtype=torch.float16).transpose(1, 2) for _ in range(3))
    _check(flash_attn(q, k, v, causal=True), q, k, v, True, None)


# Every autotune config, alternating head dim and causality, on ragged lengths.
@pytest.mark.parametrize("index", range(len(_sm80._CONFIGS)))
def test_flash_attn_fwd_every_config(index):
    config = _sm80._CONFIGS[index]
    head_dim = (64, 128)[index % 2]
    causal = index % 4 >= 2
    torch.manual_seed(index)
    q, k, v = _qkv(2, 3, 333, 333, head_dim, torch.float16)
    if _sm80._smem_bytes(config, head_dim, q.element_size()) > _sm80._SMEM_BYTES:
        pytest.skip("config does not fit in shared memory at this head dim")
    out = torch.empty_like(q)
    grid = (triton.cdiv(333, config.kwargs["BLOCK_M"]), 6)
    _sm80._attn_fwd_heuristic[grid](q, k, v, out, *q.stride()[:3], *k.stride()[:3], *v.stride()[:3], *out.stride()[:3],
                                    3, 333, 333, head_dim**-0.5, HEAD_DIM=head_dim, IS_CAUSAL=causal,
                                    **config.all_kwargs())
    _check(out, q, k, v, causal, None)


def test_flash_attn_fwd_full_space():
    torch.manual_seed(0)
    q, k, v = _qkv(1, 2, 512, 512, 128, torch.bfloat16)
    _check(flash_attn(q, k, v, causal=True, space="full"), q, k, v, True, None)


@pytest.mark.parametrize(
    "kwargs,shapes,message",
    (
        ({"causal": True}, ((1, 1, 64, 64), (1, 1, 128, 64)), "equal Q and KV lengths"),
        ({}, ((1, 1, 64, 96), (1, 1, 64, 96)), None),
        ({"space": "bogus"}, ((1, 1, 64, 64), (1, 1, 64, 64)), "space"),
    ),
)
def test_flash_attn_rejects(kwargs, shapes, message):
    q = torch.randn(shapes[0], device="cuda", dtype=torch.float16)
    k = torch.randn(shapes[1], device="cuda", dtype=torch.float16)
    with pytest.raises(InvalidInput, match=message):
        flash_attn(q, k, k.clone(), **kwargs)


def test_flash_attn_rejects_backward():
    q, k, v = _qkv(1, 1, 64, 64, 64, torch.float16)
    q.requires_grad_()
    with pytest.raises(UnsupportedBackward):
        flash_attn(q, k, v)
