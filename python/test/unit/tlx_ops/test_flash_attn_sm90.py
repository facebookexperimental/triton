"""L1 correctness for the Hopper ``tlx.ops.flash_attn`` backend."""

import pytest
import torch
from triton._internal_testing import is_hopper
from triton.tlx.ops.kernels.flash_attn._shapes import (
    CORRECTNESS_SHAPES,
    FlashAttentionShape,
    SYNTHETIC,
)

pytestmark = pytest.mark.skipif(not is_hopper(), reason="requires an sm90 GPU")

DTYPES = {"fp16": torch.float16, "bf16": torch.bfloat16}
TAIL_SHAPES = tuple(
    FlashAttentionShape(batch, heads, context, 128, causal, dtype)
    for dtype in ("fp16", "bf16")
    for batch, heads, context, causal in (
        (2, 2, 100, False),
        (2, 2, 150, False),
        (1, 1, 150, True),
    ))
BOUNDARY_SHAPES = tuple(FlashAttentionShape(1, 1, context, 128, False, "bf16") for context in (256, 257, 320))
# Causal tails past the non-persistent cutoff, so the unpadded persistent path runs.
CAUSAL_TAIL_SHAPES = (
    FlashAttentionShape(2, 2, 600, 128, True, "bf16"),
    FlashAttentionShape(1, 1, 200, 64, True, "bf16"),
    FlashAttentionShape(1, 1, 320, 64, True, "bf16"),
)
FWD_SHAPES = tuple(
    dict.fromkeys((
        *CORRECTNESS_SHAPES,
        *(shape._replace(dtype="bf16") for shape in SYNTHETIC),
        *TAIL_SHAPES,
        *BOUNDARY_SHAPES,
        *CAUSAL_TAIL_SHAPES,
    )))
BWD_SHAPES = tuple(
    dict.fromkeys((
        *CORRECTNESS_SHAPES,
        *(shape._replace(dtype="bf16") for shape in SYNTHETIC if shape.head_dim == 64 and shape.batch == 1),
        *TAIL_SHAPES,
        *CAUSAL_TAIL_SHAPES,
    )))


def _qkv(Z, H, N_CTX, HEAD_DIM, dtype, requires_grad=False):
    return [
        torch.randn(
            (Z, H, N_CTX, HEAD_DIM),
            device="cuda",
            dtype=dtype,
        ).requires_grad_(requires_grad) for _ in range(3)
    ]


def _sdpa(q, k, v, causal, scale=None):
    return torch.nn.functional.scaled_dot_product_attention(
        q,
        k,
        v,
        is_causal=causal,
        scale=scale,
    )


@pytest.mark.parametrize("Z,H,N_CTX,HEAD_DIM,causal,dtype_name", FWD_SHAPES)
def test_flash_attn_fwd(Z, H, N_CTX, HEAD_DIM, causal, dtype_name):
    from triton.tlx.ops import flash_attn

    if HEAD_DIM not in (64, 128):
        pytest.skip(f"sm90 takes HEAD_DIM 64/128, got {HEAD_DIM}")
    dtype = DTYPES[dtype_name]
    torch.manual_seed(0)
    q, k, v = _qkv(Z, H, N_CTX, HEAD_DIM, dtype)
    scale = None if causal else 0.7
    out = flash_attn(
        q,
        k,
        v,
        causal=causal,
        sm_scale=scale,
        space="smoke",
    )
    ref = _sdpa(q, k, v, causal, scale=scale)
    atol = 1e-2 if dtype == torch.float16 else 4e-2
    torch.testing.assert_close(out, ref, atol=atol, rtol=0)


@pytest.mark.parametrize("Z,H,N_CTX,HEAD_DIM,causal,dtype_name", BWD_SHAPES)
def test_flash_attn_bwd(Z, H, N_CTX, HEAD_DIM, causal, dtype_name):
    from triton.tlx.ops import flash_attn

    if HEAD_DIM not in (64, 128):
        pytest.skip(f"sm90 takes HEAD_DIM 64/128, got {HEAD_DIM}")
    dtype = DTYPES[dtype_name]
    torch.manual_seed(0)
    q, k, v = _qkv(Z, H, N_CTX, HEAD_DIM, dtype, requires_grad=True)
    do = torch.randn_like(q)

    # Batch items are independent. Compute the reference before allocating TLX gradients.
    ref_grads = tuple(torch.empty_like(tensor) for tensor in (q, k, v))
    for idx in range(Z):
        batch = slice(idx, idx + 1)
        inputs = tuple(tensor[batch].detach().requires_grad_() for tensor in (q, k, v))
        grads = torch.autograd.grad(_sdpa(*inputs, causal=causal), inputs, do[batch])
        for ref_grad, grad in zip(ref_grads, grads):
            ref_grad[batch].copy_(grad)

    flash_attn(q, k, v, causal=causal, space="smoke").backward(do)
    for got, expected in zip((q.grad, k.grad, v.grad), ref_grads):
        for got_batch, expected_batch in zip(got, expected):
            assert torch.isfinite(got_batch).all()
            torch.testing.assert_close(got_batch, expected_batch, atol=0.2, rtol=0.1)


@pytest.mark.parametrize(
    "head_dim,causal,expected_block_n,expected_num_buffers",
    (
        (64, False, 128, 3),
        (64, True, 128, 2),
        (128, False, 128, 2),
        (128, True, 128, 2),
    ),
)
def test_flash_attn_fwd_config(head_dim, causal, expected_block_n, expected_num_buffers):
    from triton.tlx.ops.kernels.flash_attn.sm90 import _prune_configs_by_head_dim, configs

    selected = _prune_configs_by_head_dim(
        configs,
        {},
        HEAD_DIM=head_dim,
        CAUSAL=causal,
        USE_BM192=False,
    )
    assert len(selected) == 1
    assert selected[0].kwargs["BLOCK_N"] == expected_block_n
    assert selected[0].kwargs["NUM_BUFFERS"] == expected_num_buffers


@pytest.mark.parametrize("causal,expected_num_buffers", ((False, 3), (True, 2)))
def test_flash_attn_fwd_bm192_config(causal, expected_num_buffers):
    from triton.tlx.ops.kernels.flash_attn.sm90 import _prune_configs_by_head_dim, configs

    selected = _prune_configs_by_head_dim(
        configs,
        {},
        HEAD_DIM=64,
        CAUSAL=causal,
        USE_BM192=True,
    )
    assert len(selected) == 1
    assert selected[0].kwargs["BLOCK_M"] == 192
    assert selected[0].kwargs["BLOCK_N"] == 128
    assert selected[0].kwargs["NUM_BUFFERS"] == expected_num_buffers
    assert selected[0].kwargs["NUM_MMA_GROUPS"] == 3


@pytest.mark.parametrize("causal", (False, True))
@pytest.mark.parametrize("N_CTX", (1024, 2048, 4096, 8192))
def test_flash_attn_fwd_bm192(N_CTX, causal):
    from triton.tlx.ops import flash_attn

    torch.manual_seed(0)
    q, k, v = _qkv(4, 48, N_CTX, 64, torch.bfloat16)
    out = flash_attn(q, k, v, causal=causal, sm_scale=0.7, space="smoke")
    ref = _sdpa(q, k, v, causal=causal, scale=0.7)
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out, ref, atol=4e-2, rtol=0)


def test_flash_attn_fwd_launch_policy():
    from triton.tlx.ops.kernels.flash_attn.sm90 import _select_forward_policy

    _, steady_unroll, target_workers = _select_forward_policy(True, (4, 48, 1024, 128), torch.bfloat16, 128, 132)
    assert (steady_unroll, target_workers) == (1, 132)

    shape = (4, 48, 2048, 64)
    _, steady_unroll, target_workers = _select_forward_policy(True, shape, torch.bfloat16, 128, 132)
    assert (steady_unroll, target_workers) == (1, 132)

    for n_ctx in (1024, 2048, 4096, 8192):
        _, steady_unroll, target_workers = _select_forward_policy(False, (4, 48, n_ctx, 64), torch.bfloat16, 192, 132)
        assert (steady_unroll, target_workers) == (1, 132)

        _, steady_unroll, target_workers = _select_forward_policy(
            True,
            (4, 48, n_ctx, 64),
            torch.bfloat16,
            192,
            132,
            use_bm192=True,
        )
        assert (steady_unroll, target_workers) == (1, 132)

    _, steady_unroll, target_workers = _select_forward_policy(True, (4, 48, 4096, 64), torch.bfloat16, 128, 132)
    assert (steady_unroll, target_workers) == (2, 129)


@pytest.mark.parametrize("dtype", (torch.float16, torch.bfloat16))
def test_flash_attn_d64_causal_diagonal(dtype):
    from triton.tlx.ops import flash_attn

    torch.manual_seed(0)
    q, k, v = _qkv(1, 1, 128, 64, dtype)
    scale = 0.7
    out = flash_attn(q, k, v, causal=True, sm_scale=scale, space="smoke")
    ref = _sdpa(q, k, v, causal=True, scale=scale)
    atol = 1e-2 if dtype == torch.float16 else 2e-2
    torch.testing.assert_close(out, ref, atol=atol, rtol=0)


@pytest.mark.parametrize("N_CTX", (64, 192, 320))
def test_flash_attn_d64_partial_block_m(N_CTX):
    from triton.tlx.ops import flash_attn

    torch.manual_seed(0)
    q, k, v = _qkv(1, 1, N_CTX, 64, torch.bfloat16)
    out = flash_attn(q, k, v, causal=False, space="smoke")
    torch.testing.assert_close(out, _sdpa(q, k, v, False), atol=4e-2, rtol=0)


def test_flash_attn_rejects_mismatched_sequence_lengths():
    from triton.tlx.ops import flash_attn
    from triton.tlx.ops.kernels.flash_attn.sm90 import attention

    q = _qkv(1, 1, 100, 128, torch.bfloat16)[0]
    k, v = _qkv(1, 1, 150, 128, torch.bfloat16)[1:]
    with pytest.raises(ValueError, match="equal Q/K/V shapes"):
        flash_attn(q, k, v, causal=False, space="smoke")
    with pytest.raises(ValueError, match="equal Q/K/V shapes"):
        attention(q, k, v, 0.5)


@pytest.mark.parametrize(
    "N_CTX,HEAD_DIM,requires_grad,expected",
    (
        (100, 128, False, True),
        (150, 128, False, True),
        (192, 128, False, True),
        (256, 128, False, False),
        (257, 128, False, True),
        (400, 128, False, True),
        (511, 128, False, True),
        (512, 128, False, False),
        (513, 128, False, False),
        (2000, 128, False, False),
        (100, 128, True, False),
        (64, 64, False, False),
    ),
)
def test_flash_attn_non_persistent_dispatch_policy(N_CTX, HEAD_DIM, requires_grad, expected):
    from triton.tlx.ops.kernels.flash_attn.sm90 import _should_use_non_persistent

    q, k, v = _qkv(
        1,
        1,
        N_CTX,
        HEAD_DIM,
        torch.bfloat16,
        requires_grad=requires_grad,
    )
    assert _should_use_non_persistent(q, k, v, None) is expected


def test_flash_attn_releases_outputs():
    from triton.tlx.ops import flash_attn

    q, k, v = _qkv(2, 2, 256, 128, torch.bfloat16)
    flash_attn(q, k, v)
    torch.cuda.synchronize()
    baseline = torch.cuda.memory_allocated()
    for _ in range(5):
        flash_attn(q, k, v)
    torch.cuda.synchronize()
    assert torch.cuda.memory_allocated() == baseline


def test_flash_attn_rejects_d32():
    from triton.tlx.ops import InvalidInput, flash_attn

    q, k, v = _qkv(1, 1, 128, 32, torch.float16)
    with pytest.raises(InvalidInput, match="does not support"):
        flash_attn(q, k, v, space="smoke")
