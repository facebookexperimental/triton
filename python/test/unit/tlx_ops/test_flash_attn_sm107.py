"""``tlx.ops.flash_attn`` on Rubin (sm107)."""
import pytest
import torch
from triton._internal_testing import is_rubin
from triton.tlx.ops import flash_attn
from triton.tlx.ops.kernels.flash_attn import sm107
from triton.tlx.ops.kernels.flash_attn._shapes import CORRECTNESS_SHAPES, FOCUS

pytestmark = pytest.mark.skipif(not is_rubin(), reason="Requires Rubin (SM107)")

REL_PRECISION = {torch.float16: 1e-3, torch.bfloat16: 8e-3}
DTYPES = {"fp16": torch.float16, "bf16": torch.bfloat16}


def _qkv(Z, H, N_CTX, HEAD_DIM, dtype, requires_grad=False):
    return [
        torch.randn((Z, H, N_CTX, HEAD_DIM), device="cuda", dtype=dtype).requires_grad_(requires_grad) for _ in range(3)
    ]


def _sdpa(q, k, v, causal):
    return torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=causal, scale=q.shape[-1]**-0.5)


def _assert_close(out, ref, dtype):
    precision = REL_PRECISION[dtype]
    torch.testing.assert_close(out, ref, atol=precision * ref.abs().max().item(), rtol=precision)


def _skip_unsupported(N_CTX, HEAD_DIM):
    if N_CTX % 128 or HEAD_DIM not in (64, 128):
        pytest.skip(f"takes N_CTX % 128 == 0 and HEAD_DIM 64/128, got {N_CTX}x{HEAD_DIM}")


@pytest.mark.parametrize("Z,H,N_CTX,HEAD_DIM,causal,dtype_name", FOCUS.shapes("sm107"))
def test_flash_attn_fwd_full_space(Z, H, N_CTX, HEAD_DIM, causal, dtype_name):
    _skip_unsupported(N_CTX, HEAD_DIM)
    dtype = DTYPES[dtype_name]
    q, k, v = _qkv(Z, H, N_CTX, HEAD_DIM, dtype)
    _assert_close(flash_attn(q, k, v, causal=causal, space="full"), _sdpa(q, k, v, causal), dtype)


@pytest.mark.parametrize("Z,H,N_CTX,HEAD_DIM,causal,dtype_name", CORRECTNESS_SHAPES)
def test_flash_attn_fwd_bwd(Z, H, N_CTX, HEAD_DIM, causal, dtype_name):
    _skip_unsupported(N_CTX, HEAD_DIM)
    dtype = DTYPES[dtype_name]
    q, k, v = _qkv(Z, H, N_CTX, HEAD_DIM, dtype, requires_grad=True)
    rq, rk, rv = (t.detach().clone().requires_grad_() for t in (q, k, v))
    do = torch.randn_like(q)
    out = flash_attn(q, k, v, causal=causal, space="smoke")
    ref = _sdpa(rq, rk, rv, causal)
    _assert_close(out, ref, dtype)
    out.backward(do)
    ref.backward(do)
    for got, want in ((q.grad, rq.grad), (k.grad, rk.grad), (v.grad, rv.grad)):
        _assert_close(got, want, dtype)


def test_flash_attn_causal_row_max_folds_into_tmem_load(monkeypatch):
    """The causal softmax's row max reduces the TMEM load of S itself, so it compiles to tcgen05.ld.red."""
    import triton

    compiled = []

    def tuned_fwd(space):
        tuner = triton.autotune(configs=[sm107.configs[2]], key=["N_CTX", "HEAD_DIM", "STAGE", "Z", "H"],
                                prune_configs_by={"early_config_prune":
                                                  sm107.prune_configs_by_hdim})(sm107._attn_fwd_ws)
        run = tuner.run

        def recording_run(*args, **kwargs):
            compiled.append(run(*args, **kwargs))
            return compiled[-1]

        tuner.run = recording_run
        return tuner

    monkeypatch.setattr(sm107, "_tuned_fwd", tuned_fwd)
    q, k, v = _qkv(2, 4, 1024, 128, torch.bfloat16)
    _assert_close(flash_attn(q, k, v, causal=True, space="smoke"), _sdpa(q, k, v, True), torch.bfloat16)
    assert "tcgen05.ld.red" in compiled[0].asm["ptx"]


@pytest.mark.parametrize("causal", [False, True])
def test_flash_attn_d192_v128(causal):
    """192-wide queries and keys with 128-wide values."""
    dtype = torch.bfloat16
    q, k = (torch.randn((2, 2, 256, 192), device="cuda", dtype=dtype, requires_grad=True) for _ in range(2))
    v = torch.randn((2, 2, 256, 128), device="cuda", dtype=dtype, requires_grad=True)
    rq, rk, rv = (t.detach().clone().requires_grad_() for t in (q, k, v))
    do = torch.randn((2, 2, 256, 128), device="cuda", dtype=dtype)
    out = flash_attn(q, k, v, causal=causal, space="smoke")
    ref = _sdpa(rq, rk, rv, causal)
    _assert_close(out, ref, dtype)
    out.backward(do)
    ref.backward(do)
    for got, want in ((q.grad, rq.grad), (k.grad, rk.grad), (v.grad, rv.grad)):
        _assert_close(got, want, dtype)
