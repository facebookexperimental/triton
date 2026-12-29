"""TLX dot tests -- Hopper-only."""
import pytest
import torch
import triton
import triton.language as tl
import triton.language.extra.tlx as tlx
from triton._C.libtriton import ir
from triton._internal_testing import is_hopper
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
from triton.compiler.compiler import make_backend
from triton.compiler.errors import CompilationError
from triton.tools.tensor_descriptor import TensorDescriptor


@triton.jit
def _synchronous_width_dot_kernel(A, B, C, WIDTH: tl.constexpr, REGISTER_A: tl.constexpr):
    m = tl.arange(0, 64)
    n = tl.arange(0, 128)
    k = tl.arange(0, 32)
    a = tl.load(A + m[:, None] * 32 + k[None, :])
    b = tl.load(B + k[:, None] * 128 + n[None, :])
    if REGISTER_A:
        a = (a.to(tl.float32) * 1.25).to(a.dtype)
    initial = tl.full((64, 128), 1.25, tl.float32)
    if WIDTH is None:
        result = tl.dot(a, b, initial)
    else:
        result = tlx.dot(a, b, initial, valid_n=WIDTH)
    tl.store(C + m[:, None] * 128 + n[None, :], result)


@pytest.mark.skipif(not is_hopper(), reason="Need Hopper")
@pytest.mark.parametrize("register_a", [False, True])
def test_synchronous_dot_valid_n(device, register_a):
    generator = torch.Generator(device=device).manual_seed(29)
    a = torch.randn((64, 32), dtype=torch.float16, device=device, generator=generator)
    b = torch.randn((32, 128), dtype=torch.float16, device=device, generator=generator)
    expected = torch.empty((64, 128), dtype=torch.float32, device=device)
    actual = torch.empty_like(expected)

    _synchronous_width_dot_kernel[(1, )](a, b, expected, None, register_a, num_warps=4)
    kernel = _synchronous_width_dot_kernel[(1, )](a, b, actual, 112, register_a, num_warps=4)

    assert kernel.asm["ptx"].count("m64n112k16") == 2
    expected[:, 112:] = 0
    torch.testing.assert_close(actual.view(torch.int32), expected.view(torch.int32), rtol=0, atol=0)


@pytest.mark.skipif(not is_hopper(), reason="Need Hopper")
def test_synchronous_dot_valid_n_requires_warp_group(device):
    a = torch.empty((64, 32), dtype=torch.float16, device=device)
    b = torch.empty((32, 128), dtype=torch.float16, device=device)
    out = torch.empty((64, 128), dtype=torch.float32, device=device)

    with pytest.raises(RuntimeError, match="valid_n requires Hopper warp-group dot lowering"):
        _synchronous_width_dot_kernel[(1, )](a, b, out, 112, False, num_warps=2)


@triton.jit
def _synchronous_width_dot_loop(A, B, Gate, Out, NARROW: tl.constexpr):
    m = tl.arange(0, 64)
    n = tl.arange(0, 128)
    rk = tl.arange(0, 32)
    acc = tl.full((64, 128), 1.25, tl.float32)
    for step in tl.range(0, 4, num_stages=3):
        k = step * 32 + rk
        a = tl.load(A + m[:, None] * 128 + k[None, :])
        gates = tl.load(Gate + k)
        b = tl.load(B + k[:, None] * 128 + n[None, :])
        a = a * gates[None, :]
        if NARROW:
            acc = tlx.dot(a, b, acc, valid_n=112)
        else:
            acc = tl.dot(a, b, acc)
    tl.store(Out + m[:, None] * 128 + n[None, :], acc)


@pytest.mark.skipif(not is_hopper(), reason="Need Hopper")
def test_synchronous_dot_valid_n_survives_pipelining(device):
    rng = torch.Generator(device=device).manual_seed(23)
    a = torch.randn((64, 128), dtype=torch.float16, device=device, generator=rng)
    b = torch.randn((128, 128), dtype=torch.float16, device=device, generator=rng)
    gate = torch.randn(128, dtype=torch.float16, device=device, generator=rng)
    expected = torch.empty((64, 128), dtype=torch.float32, device=device)
    actual = torch.empty_like(expected)

    _synchronous_width_dot_loop[(1, )](a, b, gate, expected, False, num_warps=4, num_stages=3)
    kernel = _synchronous_width_dot_loop[(1, )](a, b, gate, actual, True, num_warps=4, num_stages=3)

    assert kernel.asm["ptx"].count("m64n112k16") >= 2
    assert "m64n128k16" not in kernel.asm["ptx"]
    expected[:, 112:] = 0
    torch.testing.assert_close(actual.view(torch.int32), expected.view(torch.int32), rtol=0, atol=0)


@triton.jit
def _async_dot_valid_n_kernel(
    A,
    B,
    C,
    VALID_N: tl.constexpr,
    REGISTER_A: tl.constexpr = False,
    BLOCK_M: tl.constexpr = 64,
    LOGICAL_N: tl.constexpr = 128,
    TRANSPOSE_B: tl.constexpr = False,
    NARROW_N: tl.constexpr = 0,
    REPEATS=0,
):
    m = tl.arange(0, BLOCK_M)
    n = tl.arange(0, LOGICAL_N)
    k = tl.arange(0, 32)
    a = tl.load(A + m[:, None] * 32 + k[None, :])
    b = tl.load(B + k[:, None] * LOGICAL_N + n[None, :])
    if REGISTER_A:
        a_operand = a
    else:
        a_operand = tlx.local_alloc((BLOCK_M, 32), tlx.dtype_of(A), 1)[0]
        tlx.local_store(a_operand, a)
    if TRANSPOSE_B:
        b_layout: tl.constexpr = tlx.nv_mma_shared_layout_encoding(
            (LOGICAL_N, 32),
            [1, 0],
            tlx.dtype_of(B),
            [1, 1],
            [1, 1],
            [1, 0],
            False,
            True,
        )
        b_tile = tlx.local_alloc((LOGICAL_N, 32), tlx.dtype_of(B), 1, layout=b_layout)[0]
        tlx.local_store(b_tile, tl.trans(b))
        b_smem = tlx.local_trans(b_tile)
    else:
        b_smem = tlx.local_alloc((32, LOGICAL_N), tlx.dtype_of(B), 1)[0]
        tlx.local_store(b_smem, b)
    tlx.fence("async_shared")

    acc = (7 + m[:, None] % 3 + n[None, :] % 5).to(tl.float32)
    if NARROW_N:
        for _ in range(REPEATS):
            acc = tlx.async_dot(a_operand, b_smem, acc, valid_n=VALID_N)
            acc = tlx.async_dot_wait(0, acc)
            acc = tlx.async_dot(a_operand, b_smem, acc, valid_n=NARROW_N)
            acc = tlx.async_dot_wait(0, acc)
    acc = tlx.async_dot(a_operand, b_smem, acc, valid_n=VALID_N)
    acc = tlx.async_dot_wait(0, acc)
    tl.store(C + m[:, None] * LOGICAL_N + n[None, :], acc)


def _valid_n_inputs(device, dtype, logical_n, block_m=64):
    rows = torch.arange(block_m, device=device)[:, None]
    columns = torch.arange(logical_n, device=device)[None, :]
    reduction = torch.arange(32, device=device) // 16
    a = (rows % 7 - 3 + reduction[None, :]).to(dtype)
    b = (columns % 17 - 8 + 2 * reduction[:, None]).to(dtype)
    acc = (7 + rows % 3 + columns % 5).float()
    return a, b, acc


@pytest.mark.skipif(not is_hopper(), reason="Need Hopper")
@pytest.mark.parametrize(
    "valid_n,dtype",
    [(width, torch.float16) for width in range(8, 256, 8)] + [(96, torch.bfloat16)],
)
def test_async_dot_valid_n_codegen_and_zero_tail(device, valid_n, dtype):
    logical_n = 128 if valid_n < 128 else 256
    a, b, initial = _valid_n_inputs(device, dtype, logical_n)
    out = torch.full_like(initial, float("nan"))

    kernel = _async_dot_valid_n_kernel[(1, )](a, b, out, VALID_N=valid_n, LOGICAL_N=logical_n, num_warps=4,
                                              num_stages=1)

    assert f"wgmma.mma_async.sync.aligned.m64n{valid_n}k16" in kernel.asm["ptx"]
    assert f"m64n{logical_n}k16" not in kernel.asm["ptx"]
    expected = initial + a.float() @ b.float()
    expected[:, valid_n:] = 0
    torch.testing.assert_close(out, expected, atol=0, rtol=0)


@pytest.mark.skipif(not is_hopper(), reason="Need Hopper")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("register_a", [False, True], ids=["shared-a", "register-a"])
def test_async_dot_valid_n_matches_padded_accumulator_bits(device, dtype, register_a):
    generator = torch.Generator(device=device).manual_seed(17)
    a_scale = torch.exp2(torch.arange(32, device=device, dtype=torch.float32) % 17 - 8)
    b_scale = torch.exp2(torch.arange(128, device=device, dtype=torch.float32) % 11 - 5)
    a = (torch.randn((64, 32), device=device, generator=generator) * a_scale).to(dtype)
    b = (torch.randn((32, 128), device=device, generator=generator) * b_scale).to(dtype)
    padded = torch.empty((64, 128), device=device, dtype=torch.float32)
    native = torch.full_like(padded, float("nan"))

    padded_kernel = _async_dot_valid_n_kernel[(1, )](a, b, padded, VALID_N=None, REGISTER_A=register_a, num_warps=4,
                                                     num_stages=1)
    native_kernel = _async_dot_valid_n_kernel[(1, )](a, b, native, VALID_N=96, REGISTER_A=register_a, num_warps=4,
                                                     num_stages=1)

    assert "m64n128k16" in padded_kernel.asm["ptx"]
    native_instructions = [line for line in native_kernel.asm["ptx"].splitlines() if "m64n96k16" in line]
    assert len(native_instructions) == 2
    a_operand_prefix = "{" if register_a else "%rd"
    assert all(line.split("},", 1)[1].lstrip().startswith(a_operand_prefix) for line in native_instructions)
    torch.testing.assert_close(native[:, :96].view(torch.int32), padded[:, :96].view(torch.int32), atol=0, rtol=0)
    tail_bits = native[:, 96:].view(torch.int32)
    torch.testing.assert_close(tail_bits, torch.zeros_like(tail_bits), atol=0, rtol=0)


@pytest.mark.skipif(not is_hopper(), reason="Need Hopper")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_async_dot_valid_n_loop_carried_accumulator(device, dtype):
    a, b, initial = _valid_n_inputs(device, dtype, 128, block_m=128)
    out = torch.full_like(initial, float("nan"))
    repeats, wide_n, narrow_n = 3, 96, 40
    kernel = _async_dot_valid_n_kernel[(1, )](
        a,
        b,
        out,
        VALID_N=wide_n,
        BLOCK_M=128,
        TRANSPOSE_B=True,
        NARROW_N=narrow_n,
        REPEATS=repeats,
        num_warps=4,
        num_stages=1,
    )

    assert "transposed = true" in kernel.asm["ttgir"]
    product = a.float() @ b.float()
    expected = torch.zeros_like(out)
    expected[:, :narrow_n] = initial[:, :narrow_n] + (2 * repeats + 1) * product[:, :narrow_n]
    # The last wide dot sees the zeros written by the narrow dot.
    expected[:, narrow_n:wide_n] = product[:, narrow_n:wide_n]
    torch.testing.assert_close(out, expected, atol=0, rtol=0)


@pytest.mark.skipif(not is_hopper(), reason="Need Hopper")
@pytest.mark.parametrize("valid_n", [0, 92, 128])
def test_async_dot_valid_n_rejects_invalid_width(device, valid_n):
    a = torch.empty((64, 32), device=device, dtype=torch.float16)
    b = torch.empty((32, 128), device=device, dtype=torch.float16)
    out = torch.empty((64, 128), device=device, dtype=torch.float32)

    with pytest.raises(CompilationError,
                       match="valid_n must be a positive constexpr multiple of 8 smaller than the logical N"):
        _async_dot_valid_n_kernel[(1, )](a, b, out, VALID_N=valid_n, num_warps=4, num_stages=1)


@pytest.mark.skipif(not is_hopper(), reason="Need Hopper")
@pytest.mark.parametrize("register_a", [False, True], ids=["shared-a", "register-a"])
def test_async_dot_valid_n_rejects_fp32_operands(device, register_a):
    a = torch.empty((64, 32), device=device, dtype=torch.float32)
    b = torch.empty((32, 128), device=device, dtype=torch.float32)
    out = torch.empty((64, 128), device=device, dtype=torch.float32)

    with pytest.raises(CompilationError,
                       match="valid_n requires shared or register A, shared B, matching FP16 or BF16 operands"):
        _async_dot_valid_n_kernel[(1, )](a, b, out, VALID_N=96, REGISTER_A=register_a, num_warps=4, num_stages=1)


@pytest.mark.skipif(not is_hopper(), reason="Need Hopper")
def test_async_dot_valid_n_rejects_multiple_ctas(device):
    a = torch.empty((64, 32), device=device, dtype=torch.float16)
    b = torch.empty((32, 128), device=device, dtype=torch.float16)
    out = torch.empty((64, 128), device=device, dtype=torch.float32)

    with pytest.raises(CompilationError, match="valid_n requires a single logical CTA"):
        _async_dot_valid_n_kernel[(1, )](a, b, out, VALID_N=96, num_warps=4, num_ctas=2, num_stages=1)


def test_async_dot_valid_n_rejects_sm100():
    constexprs = {
        "VALID_N": 96,
        "REGISTER_A": False,
        "BLOCK_M": 64,
        "LOGICAL_N": 128,
        "TRANSPOSE_B": False,
        "NARROW_N": 0,
        "REPEATS": 0,
    }
    src = ASTSource(
        fn=_async_dot_valid_n_kernel,
        signature={"A": "*fp16", "B": "*fp16", "C": "*fp32", **dict.fromkeys(constexprs, "constexpr")},
        constexprs=constexprs,
    )
    with pytest.raises(CompilationError, match="valid_n requires SM90"):
        triton.compile(src, target=GPUTarget("cuda", 100, 32), options={"num_warps": 4})


@triton.jit
def _async_dot_valid_k_kernel(A, B, C, VALID_K: tl.constexpr, VALID_N: tl.constexpr = None,
                              REGISTER_A: tl.constexpr = False):
    m = tl.arange(0, 64)
    n = tl.arange(0, 64)
    k = tl.arange(0, 128)
    a = tl.load(A + m[:, None] * 128 + k[None, :])
    b = tl.load(B + k[:, None] * 64 + n[None, :])
    if REGISTER_A:
        a_operand = a
    else:
        a_operand = tlx.local_alloc((64, 128), tlx.dtype_of(A), 1)[0]
        tlx.local_store(a_operand, a)
    b_smem = tlx.local_alloc((128, 64), tlx.dtype_of(B), 1)[0]
    tlx.local_store(b_smem, b)
    tlx.fence("async_shared")

    acc = tl.full((64, 64), 7, tl.float32)
    acc = tlx.async_dot(a_operand, b_smem, acc, valid_n=VALID_N, valid_k=VALID_K)
    acc = tlx.async_dot_wait(0, acc)
    tl.store(C + m[:, None] * 64 + n[None, :], acc)


@pytest.mark.skipif(not is_hopper(), reason="Need Hopper")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("valid_n", [None, 48])
def test_async_dot_valid_k_uses_prefix(device, dtype, valid_n):
    valid_k = 96
    rows = torch.arange(64, device=device)[:, None]
    columns = torch.arange(64, device=device)[None, :]
    reduction = torch.arange(128, device=device)
    a = (1 + rows % 7 + reduction[None, :] % 5).to(dtype)
    b = (1 + reduction[:, None] % 9 + columns % 13).to(dtype)
    out = torch.full((64, 64), float("nan"), device=device, dtype=torch.float32)

    kernel = _async_dot_valid_k_kernel[(1, )](a, b, out, VALID_K=valid_k, VALID_N=valid_n, num_warps=4, num_stages=1)

    assert kernel.asm["ptx"].count(f"wgmma.mma_async.sync.aligned.m64n{valid_n or 64}k16") == 6
    expected = 7 + a[:, :valid_k].float() @ b[:valid_k, :].float()
    if valid_n is not None:
        expected[:, valid_n:] = 0
    torch.testing.assert_close(out, expected, atol=0, rtol=0)


@pytest.mark.skipif(not is_hopper(), reason="Need Hopper")
@pytest.mark.parametrize("valid_k", [0, 92, 128])
def test_async_dot_valid_k_rejects_invalid_width(device, valid_k):
    a = torch.empty((64, 128), device=device, dtype=torch.float16)
    b = torch.empty((128, 64), device=device, dtype=torch.float16)
    out = torch.empty((64, 64), device=device, dtype=torch.float32)

    with pytest.raises(CompilationError, match="valid_k must be a positive constexpr multiple of 16"):
        _async_dot_valid_k_kernel[(1, )](a, b, out, VALID_K=valid_k, num_warps=4, num_stages=1)


@pytest.mark.skipif(not is_hopper(), reason="Need Hopper")
def test_async_dot_valid_k_rejects_register_a(device):
    a = torch.empty((64, 128), device=device, dtype=torch.float16)
    b = torch.empty((128, 64), device=device, dtype=torch.float16)
    out = torch.empty((64, 64), device=device, dtype=torch.float32)

    with pytest.raises(CompilationError, match="valid_k requires matching shared FP16 or BF16 operands"):
        _async_dot_valid_k_kernel[(1, )](a, b, out, VALID_K=96, REGISTER_A=True, num_warps=4, num_stages=1)


def test_async_dot_valid_k_rejects_sm100():
    constexprs = {"VALID_K": 96, "VALID_N": None, "REGISTER_A": False}
    src = ASTSource(
        fn=_async_dot_valid_k_kernel,
        signature={"A": "*fp16", "B": "*fp16", "C": "*fp32", **dict.fromkeys(constexprs, "constexpr")},
        constexprs=constexprs,
    )
    with pytest.raises(CompilationError, match="valid_k requires SM90"):
        triton.compile(src, target=GPUTarget("cuda", 100, 32), options={"num_warps": 4})


@triton.jit
def _raw_ttir_async_dot_kernel():
    a_tiles = tlx.local_alloc((64, 32), tl.float16, 1)
    b_tiles = tlx.local_alloc((32, 64), tl.float16, 1)
    acc = tlx.async_dot(a_tiles[0], b_tiles[0])
    tlx.async_dot_wait(0, acc)


@triton.jit
def _raw_ttir_ws_async_dot_kernel():
    a_tiles = tlx.local_alloc((64, 32), tl.float16, 1)
    b_tiles = tlx.local_alloc((32, 64), tl.float16, 1)
    with tlx.async_tasks():
        with tlx.async_task("default"):
            _ = tl.arange(0, 1)
        with tlx.async_task(num_warps=4):
            acc = tlx.async_dot(a_tiles[0], b_tiles[0])
            tlx.async_dot_wait(0, acc)


@pytest.mark.skipif(not is_hopper(), reason="Need Hopper")
def test_raw_ttir_async_dot_has_num_warps():
    target = GPUTarget("cuda", 90, 32)
    backend = make_backend(target)
    options = backend.parse_options({"num_warps": 8})
    context = ir.context()
    ir.load_dialects(context)
    backend.load_dialects(context)
    source = ASTSource(fn=_raw_ttir_async_dot_kernel, signature={}, constexprs={})

    module = source.make_ir(
        target,
        options,
        backend.get_codegen_implementation(options),
        backend.get_module_map(),
        context,
    )

    assert module.get_int_attr("ttg.num-warps") == 8
    assert module.get_int_attr("ttg.threads-per-warp") == 32
    assert module.get_int_attr("ttg.num-ctas") == 1
    assert module.get_bool_attr("tlx.has_tlx_ops")
    assert module.verify()


@pytest.mark.skipif(not is_hopper(), reason="Need Hopper")
def test_raw_ttir_async_dot_uses_partition_num_warps():
    target = GPUTarget("cuda", 90, 32)
    backend = make_backend(target)
    options = backend.parse_options({"num_warps": 8})
    context = ir.context()
    ir.load_dialects(context)
    backend.load_dialects(context)
    source = ASTSource(fn=_raw_ttir_ws_async_dot_kernel, signature={}, constexprs={})

    module = source.make_ir(
        target,
        options,
        backend.get_codegen_implementation(options),
        backend.get_module_map(),
        context,
    )
    module_text = str(module)

    assert module.get_int_attr("ttg.num-warps") == 8
    assert module_text.count("partition0(") == 1
    assert module_text.count("num_warps(4)") == 1
    assert module_text.count("warpsPerCTA = [4, 1]") == 1
    assert module.verify()


@pytest.mark.skipif(not is_hopper(), reason="Need Hopper")
def test_async_dot(device):

    @triton.jit
    def wgmma_kernel_A_smem(
        X,
        stride_xm,
        stride_xk,
        Y,
        stride_yk,
        stride_yn,
        Z,
        stride_zm,
        stride_zn,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        off_m = tl.arange(0, BLOCK_M)
        off_n = tl.arange(0, BLOCK_N)
        off_k = tl.arange(0, BLOCK_K)

        a_ptrs = X + (off_m[:, None] * stride_xm + off_k[None, :] * stride_xk)
        b_ptrs = Y + (off_k[:, None] * stride_yk + off_n[None, :] * stride_yn)

        buf_alloc_a = tlx.local_alloc((BLOCK_M, BLOCK_K), tlx.dtype_of(X), 1)
        buf_alloc_b = tlx.local_alloc((BLOCK_K, BLOCK_N), tlx.dtype_of(Y), 1)
        a_tile = tlx.local_view(buf_alloc_a, 0)
        b_tile = tlx.local_view(buf_alloc_b, 0)

        tlx.async_load(a_ptrs, a_tile)
        tlx.async_load(b_ptrs, b_tile)

        # wait for buffers to be ready
        tlx.async_load_commit_group()
        tlx.async_load_wait_group(tl.constexpr(0))

        c = tlx.async_dot(a_tile, b_tile)
        c = tlx.async_dot_wait(tl.constexpr(0), c)
        c = c.to(tlx.dtype_of(Z))
        c_ptrs = Z + stride_zm * off_m[:, None] + stride_zn * off_n[None, :]
        tl.store(c_ptrs, c)

    @triton.jit
    def wgmma_kernel_A_reg(
        X,
        stride_xm,
        stride_xk,
        Y,
        stride_yk,
        stride_yn,
        Z,
        stride_zm,
        stride_zn,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        off_m = tl.arange(0, BLOCK_M)
        off_n = tl.arange(0, BLOCK_N)
        off_k = tl.arange(0, BLOCK_K)

        a_ptrs = X + (off_m[:, None] * stride_xm + off_k[None, :] * stride_xk)
        b_ptrs = Y + (off_k[:, None] * stride_yk + off_n[None, :] * stride_yn)

        buf_alloc_b = tlx.local_alloc((BLOCK_K, BLOCK_N), tlx.dtype_of(Y), 1)
        b_tile = tlx.local_view(buf_alloc_b, 0)

        a_tile = tl.load(a_ptrs)
        tlx.async_load(b_ptrs, b_tile)

        # wait for buffers to be ready
        tlx.async_load_commit_group()
        tlx.async_load_wait_group(tl.constexpr(0))

        c = tlx.async_dot(a_tile, b_tile)
        c = tlx.async_dot_wait(tl.constexpr(0), c)
        c = c.to(tlx.dtype_of(Z))
        c_ptrs = Z + stride_zm * off_m[:, None] + stride_zn * off_n[None, :]
        tl.store(c_ptrs, c)

    torch.manual_seed(0)
    M, N, K = (64, 64, 32)
    x = torch.randn((M, K), device=device, dtype=torch.float16)
    y = torch.randn((K, N), device=device, dtype=torch.float16)
    z = torch.zeros((M, N), device=device, dtype=torch.float16)

    # test smem
    kern_kwargs = {"BLOCK_M": M, "BLOCK_K": K, "BLOCK_N": N}
    kernel = wgmma_kernel_A_smem[(1, 1)](x, x.stride(0), x.stride(1), y, y.stride(0), y.stride(1), z, z.stride(0),
                                         z.stride(1), **kern_kwargs)
    ttgir = kernel.asm["ttgir"]
    assert ttgir.count("ttg.async_copy_global_to_local") == 2
    z_ref = torch.matmul(x, y)
    torch.testing.assert_close(z, z_ref)

    # test reg
    kern_kwargs = {"BLOCK_M": M, "BLOCK_K": K, "BLOCK_N": N}
    kernel = wgmma_kernel_A_reg[(1, 1)](x, x.stride(0), x.stride(1), y, y.stride(0), y.stride(1), z, z.stride(0),
                                        z.stride(1), **kern_kwargs)
    ttgir = kernel.asm["ttgir"]
    assert ttgir.count("ttg.async_copy_global_to_local") == 1
    torch.testing.assert_close(z, z_ref)


@pytest.mark.skipif(not is_hopper(), reason="Need Hopper")
def test_async_dot_wait_tuple(device):

    @triton.jit
    def _kernel(X, Y, Z0, Z1, BLOCK: tl.constexpr):
        off = tl.arange(0, BLOCK)
        ptrs = off[:, None] * BLOCK + off[None, :]
        a_tile = tlx.local_view(tlx.local_alloc((BLOCK, BLOCK), tl.float16, 1), 0)
        b_tile = tlx.local_view(tlx.local_alloc((BLOCK, BLOCK), tl.float16, 1), 0)
        tlx.async_load(X + ptrs, a_tile)
        tlx.async_load(Y + ptrs, b_tile)
        tlx.async_load_commit_group()
        tlx.async_load_wait_group(tl.constexpr(0))
        c0 = tlx.async_dot(a_tile, b_tile)
        c1 = tlx.async_dot(b_tile, a_tile)
        c0, c1, _ = tlx.async_dot_wait(0, (c0, c1, a_tile))
        tl.store(Z0 + ptrs, c0.to(tl.float16))
        tl.store(Z1 + ptrs, c1.to(tl.float16))

    torch.manual_seed(0)
    B = 64
    x = torch.randn((B, B), device=device, dtype=torch.float16)
    y = torch.randn((B, B), device=device, dtype=torch.float16)
    z0 = torch.empty_like(x)
    z1 = torch.empty_like(x)
    kernel = _kernel[(1, )](x, y, z0, z1, BLOCK=B)
    ttgir = kernel.asm["ttgir"]
    # One wait covers both dots and the buffer they read.
    assert ttgir.count("ttng.warp_group_dot_wait") == 1
    assert "!ttg.memdesc" in next(line for line in ttgir.splitlines() if "ttng.warp_group_dot_wait" in line)
    torch.testing.assert_close(z0, torch.matmul(x, y))
    torch.testing.assert_close(z1, torch.matmul(y, x))


@pytest.mark.skipif(not is_hopper(), reason="Need Hopper")
def test_async_dot_explicit_accumulator_layout(device):

    @triton.jit
    def _kernel(
        X,
        stride_xm,
        stride_xk,
        Y,
        stride_yk,
        stride_yn,
        Z,
        stride_zm,
        stride_zn,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        off_m = tl.arange(0, BLOCK_M)
        off_n = tl.arange(0, BLOCK_N)
        off_k = tl.arange(0, BLOCK_K)

        a_ptrs = X + off_m[:, None] * stride_xm + off_k[None, :] * stride_xk
        b_ptrs = Y + off_k[:, None] * stride_yk + off_n[None, :] * stride_yn

        b_alloc = tlx.local_alloc((BLOCK_K, BLOCK_N), tlx.dtype_of(Y), 1)
        b_tile = tlx.local_view(b_alloc, 0)

        a_tile = tl.load(a_ptrs)
        tlx.async_load(b_ptrs, b_tile)
        tlx.async_load_commit_group()
        tlx.async_load_wait_group(tl.constexpr(0))

        acc_layout: tl.constexpr = tlx.nv_mma_layout(
            warps_per_cta=(2, 2),
            instr_shape=(16, 64, 16),
        )
        acc = tlx.zeros((BLOCK_M, BLOCK_N), tl.float32, layout=acc_layout)
        c = tlx.async_dot(a_tile, b_tile, acc)
        c = tlx.async_dot_wait(tl.constexpr(0), c).to(tlx.dtype_of(Z))
        c_ptrs = Z + stride_zm * off_m[:, None] + stride_zn * off_n[None, :]
        tl.store(c_ptrs, c)

    torch.manual_seed(0)
    M, N, K = (64, 64, 32)
    x = torch.randn((M, K), device=device, dtype=torch.float16)
    y = torch.randn((K, N), device=device, dtype=torch.float16)
    z = torch.empty((M, N), device=device, dtype=torch.float16)

    kernel = _kernel[(1, 1)](
        x,
        x.stride(0),
        x.stride(1),
        y,
        y.stride(0),
        y.stride(1),
        z,
        z.stride(0),
        z.stride(1),
        BLOCK_M=M,
        BLOCK_K=K,
        BLOCK_N=N,
        num_stages=1,
        num_warps=4,
    )

    assert "warpsPerCTA = [2, 2]" in kernel.asm["ttgir"]
    torch.testing.assert_close(z, torch.matmul(x, y))


@pytest.mark.skipif(not is_hopper(), reason="Need Hopper")
def test_async_dot_explicit_nv_mma_shared_layout(device):

    @triton.jit
    def _kernel(
        X,
        stride_xm,
        stride_xk,
        Y,
        stride_yk,
        stride_yn,
        Z,
        stride_zm,
        stride_zn,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        off_m = tl.arange(0, BLOCK_M)
        off_n = tl.arange(0, BLOCK_N)
        off_k = tl.arange(0, BLOCK_K)

        a_ptrs = X + off_m[:, None] * stride_xm + off_k[None, :] * stride_xk
        b_ptrs = Y + off_k[:, None] * stride_yk + off_n[None, :] * stride_yn

        b_layout: tl.constexpr = tlx.nv_mma_shared_layout_encoding(
            (BLOCK_K, BLOCK_N // 2),
            [1, 0],
            tlx.dtype_of(Y),
            [1, 1],
            [1, 1],
            [1, 0],
            False,
            True,
        ).make_shared_linear(tile_shape=(BLOCK_K, BLOCK_N))
        b_alloc = tlx.local_alloc(
            (BLOCK_K, BLOCK_N),
            tlx.dtype_of(Y),
            1,
            layout=b_layout,
        )
        b_tile = tlx.local_view(b_alloc, 0)

        a_tile = tl.load(a_ptrs)
        tlx.async_load(b_ptrs, b_tile)
        tlx.async_load_commit_group()
        tlx.async_load_wait_group(tl.constexpr(0))

        acc_layout: tl.constexpr = tlx.nv_mma_layout(
            warps_per_cta=(2, 2),
            instr_shape=(16, 64, 16),
        )
        acc = tlx.zeros((BLOCK_M, BLOCK_N), tl.float32, layout=acc_layout)
        c = tlx.async_dot(a_tile, b_tile, acc)
        c = tlx.async_dot_wait(tl.constexpr(0), c).to(tlx.dtype_of(Z))
        c_ptrs = Z + stride_zm * off_m[:, None] + stride_zn * off_n[None, :]
        tl.store(c_ptrs, c)

    torch.manual_seed(0)
    M, N, K = (64, 64, 32)
    x = torch.randn((M, K), device=device, dtype=torch.float16)
    y = torch.randn((K, N), device=device, dtype=torch.float16)
    z = torch.empty((M, N), device=device, dtype=torch.float16)

    kernel = _kernel[(1, 1)](
        x,
        x.stride(0),
        x.stride(1),
        y,
        y.stride(0),
        y.stride(1),
        z,
        z.stride(0),
        z.stride(1),
        BLOCK_M=M,
        BLOCK_K=K,
        BLOCK_N=N,
        num_stages=1,
        num_warps=4,
    )

    assert "warpsPerCTA = [2, 2]" in kernel.asm["ttgir"]
    assert "#ttg.shared_linear" in kernel.asm["ttgir"]
    torch.testing.assert_close(z, torch.matmul(x, y))


@pytest.mark.skipif(not is_hopper(), reason="Need Hopper")
def test_memdesc_trans_sliced_shared_linear_layout(device):

    @triton.jit
    def _kernel(X, K, Z, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, HEAD_DIM: tl.constexpr):
        NUM_MMA_GROUPS: tl.constexpr = 2
        CID_BLOCK_N: tl.constexpr = BLOCK_N // NUM_MMA_GROUPS

        off_n = tl.arange(0, CID_BLOCK_N)
        off_m = tl.arange(0, BLOCK_M)
        off_d = tl.arange(0, HEAD_DIM)

        score_layout: tl.constexpr = tlx.nv_mma_shared_layout_encoding(
            (CID_BLOCK_N, BLOCK_M),
            [1, 0],
            tlx.dtype_of(X),
            [1, 1],
            [1, 1],
            [1, 0],
            False,
            True,
        ).tile_to_shape((BLOCK_N, BLOCK_M))
        k_layout: tl.constexpr = tlx.nv_mma_shared_layout_encoding(
            (CID_BLOCK_N, HEAD_DIM // NUM_MMA_GROUPS),
            [1, 0],
            tlx.dtype_of(K),
            [1, 1],
            [1, 1],
            [1, 0],
            False,
            True,
        ).tile_to_shape((BLOCK_N, HEAD_DIM))

        score_full = tlx.local_alloc((BLOCK_N, BLOCK_M), tlx.dtype_of(X), 1, layout=score_layout)
        k_full = tlx.local_alloc((BLOCK_N, HEAD_DIM), tlx.dtype_of(K), 1, layout=k_layout)
        score = tlx.local_slice(score_full[0], [0, 0], [CID_BLOCK_N, BLOCK_M])
        score_t = tlx.local_trans(score)
        k_tile = tlx.local_slice(k_full[0], [0, 0], [CID_BLOCK_N, HEAD_DIM])

        x = tl.load(X + off_n[:, None] * BLOCK_M + off_m[None, :])
        k = tl.load(K + off_n[:, None] * HEAD_DIM + off_d[None, :])
        tlx.local_store(score, x)
        tlx.local_store(k_tile, k)
        tlx.fence_async_shared()

        z = tlx.async_dot(score_t, k_tile)
        z = tlx.async_dot_wait(0, z)
        tl.store(Z + off_m[:, None] * HEAD_DIM + off_d[None, :], z)

    torch.manual_seed(0)
    block_m = 64
    block_n = 128
    head_dim = 128
    cid_block_n = block_n // 2
    x = torch.randn((cid_block_n, block_m), device=device, dtype=torch.bfloat16)
    k = torch.randn((cid_block_n, head_dim), device=device, dtype=torch.bfloat16)
    z = torch.empty((block_m, head_dim), device=device, dtype=torch.float32)

    kernel = _kernel[(1, 1)](
        x,
        k,
        z,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        HEAD_DIM=head_dim,
        num_stages=1,
        num_warps=4,
    )

    ttgir = kernel.asm["ttgir"]
    assert "ttg.memdesc_trans" in ttgir
    assert "ttg.local_load" not in ttgir
    torch.testing.assert_close(z, x.T.float() @ k.float(), atol=0.2, rtol=0.2)


@pytest.mark.skipif(not is_hopper(), reason="Need Hopper")
@pytest.mark.parametrize("BLOCK", [64, 128])
def test_async_dot_local_store(BLOCK, device):
    """Test WGMMA dot result stored to SMEM via local_store then TMA-stored out."""

    @triton.jit
    def _kernel(desc_a, desc_b, desc_c, BLOCK: tl.constexpr):
        a_tiles = tlx.local_alloc((BLOCK, BLOCK), tlx.dtype_of(desc_a), 1)
        b_tiles = tlx.local_alloc((BLOCK, BLOCK), tlx.dtype_of(desc_b), 1)
        out_tiles = tlx.local_alloc((BLOCK, BLOCK), tlx.dtype_of(desc_c), 1)
        a_fulls = tlx.alloc_barriers(num_barriers=1, arrive_count=tl.constexpr(1))
        b_fulls = tlx.alloc_barriers(num_barriers=1, arrive_count=tl.constexpr(1))

        a_view = tlx.local_view(a_tiles, 0)
        b_view = tlx.local_view(b_tiles, 0)

        a_full = tlx.local_view(a_fulls, 0)
        tlx.barrier_expect_bytes(a_full, 2 * BLOCK * BLOCK)
        tlx.async_descriptor_load(desc_a, a_view, [0, 0], a_full)
        b_full = tlx.local_view(b_fulls, 0)
        tlx.barrier_expect_bytes(b_full, 2 * BLOCK * BLOCK)
        tlx.async_descriptor_load(desc_b, b_view, [0, 0], b_full)

        tlx.barrier_wait(a_full, 0)
        tlx.barrier_wait(b_full, 0)
        acc = tlx.async_dot(a_view, b_view)
        acc = tlx.async_dot_wait(0, acc)

        acc_fp16 = acc.to(tlx.dtype_of(desc_c))
        out_view = tlx.local_view(out_tiles, 0)
        tlx.local_store(out_view, acc_fp16)
        tlx.fence_async_shared()
        tlx.async_descriptor_store(desc_c, out_view, [0, 0])
        tlx.async_descriptor_store_wait(0)

    a = torch.randn(BLOCK, BLOCK, device=device, dtype=torch.float16)
    b = torch.randn(BLOCK, BLOCK, device=device, dtype=torch.float16)
    c = torch.empty(BLOCK, BLOCK, device=device, dtype=torch.float16)
    desc_a = TensorDescriptor(a, shape=[BLOCK, BLOCK], strides=[BLOCK, 1], block_shape=[BLOCK, BLOCK])
    desc_b = TensorDescriptor(b, shape=[BLOCK, BLOCK], strides=[BLOCK, 1], block_shape=[BLOCK, BLOCK])
    desc_c = TensorDescriptor(c, shape=[BLOCK, BLOCK], strides=[BLOCK, 1], block_shape=[BLOCK, BLOCK])

    _kernel[(1, )](desc_a, desc_b, desc_c, BLOCK=BLOCK, num_stages=1, num_warps=4)
    z_ref = torch.matmul(a, b)
    torch.testing.assert_close(c, z_ref)
