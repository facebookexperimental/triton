"""TLX AMD tests -- gfx1250."""
import pytest
import torch
import triton
import triton.language as tl
import triton.language.extra.tlx as tlx
from triton.language.extra.tlx.tutorials.amd_grouped_gemm_gfx1250 import (
    amd_grouped_gemm_gfx1250_test as _gfx1250_grouped, )
from triton.tlx.ops.kernels.grouped_gemm import gfx1250 as _gfx1250_grouped_ops
from triton.tlx.ops.kernels.mm_mxfp import gfx1250 as _gfx1250_mxfp
from triton.tlx.ops.kernels.grouped_gemm_mxfp import gfx1250 as _gfx1250_grouped_mxfp_op
from triton.tools.mxfp import MXFP4Tensor, MXScaleTensor
from triton._internal_testing import is_hip_cdna5


@triton.jit
def _async_amd_desc_load_kernel(
    x_ptr,
    output_ptr,
    M: tl.constexpr,
    N: tl.constexpr,
    CACHE: tl.constexpr = "",
):
    desc = tl.make_tensor_descriptor(x_ptr, [M, N], [N, 1], [M, N])
    buf = tlx.local_alloc((M, N), tl.float16, 1)
    buf0 = tlx.local_view(buf, 0)
    tlx.async_amd_descriptor_load(desc, buf0, [0, 0], cache_modifier=CACHE)
    tlx.async_amd_descriptor_wait(pendings=0)
    x = tlx.local_load(buf0)
    tl.store(output_ptr + tl.arange(0, M)[:, None] * N + tl.arange(0, N)[None, :], x)


@triton.jit
def _async_amd_desc_load_fused_kernel(
    a_ptr,
    b_ptr,
    output_ptr,
    M: tl.constexpr,
    N: tl.constexpr,
    MULTICAST_MASKS: tl.constexpr = None,
    SHARED_LAYOUT: tl.constexpr = None,
    MASK_SHIFT_BITS: tl.constexpr = 0,
):
    a_desc = tl.make_tensor_descriptor(a_ptr, [M, N], [N, 1], [M, N])
    b_desc = tl.make_tensor_descriptor(b_ptr, [M, N], [N, 1], [M, N])
    if SHARED_LAYOUT is None:
        a_buf = tlx.local_alloc((M, N), tl.float16, 1)
        b_buf = tlx.local_alloc((M, N), tl.float16, 1)
    else:
        a_buf = tlx.local_alloc((M, N), tl.float16, 1, layout=SHARED_LAYOUT)
        b_buf = tlx.local_alloc((M, N), tl.float16, 1, layout=SHARED_LAYOUT)
    a_smem = tlx.local_view(a_buf, 0)
    b_smem = tlx.local_view(b_buf, 0)
    # A missing member load must not pass by reading a previous launch's LDS.
    tlx.local_store(a_smem, tl.full((M, N), float("nan"), tl.float16))
    tlx.local_store(b_smem, tl.full((M, N), float("nan"), tl.float16))
    tlx.workgroup_barrier()
    a_desc = tlx.update_tensor_descriptor(a_desc, add_offsets=[0, 0], pred=True, clamp_bounds=True)
    b_desc = tlx.update_tensor_descriptor(b_desc, add_offsets=[0, 0], pred=True, clamp_bounds=True)
    if MASK_SHIFT_BITS and MULTICAST_MASKS is not None:
        shift = tlx.cluster_cta_rank() & MASK_SHIFT_BITS
        token = tlx.async_amd_descriptor_load_fused([(a_desc, a_smem, 0b0011), (b_desc, b_smem, 0b1100)],
                                                    multicast_masks=(MULTICAST_MASKS[0] << shift,
                                                                     MULTICAST_MASKS[1] << shift))
    else:
        token = tlx.async_amd_descriptor_load_fused([(a_desc, a_smem, 0b0011), (b_desc, b_smem, 0b1100)],
                                                    multicast_masks=MULTICAST_MASKS)
    tlx.async_amd_descriptor_wait(tokens=[token])
    # TDM completion is per wave. Consumers only read their own CTA's LDS,
    # so the handoff requires workgroup synchronization, not a cluster barrier.
    tlx.workgroup_barrier()
    a = tlx.local_load(a_smem)
    b = tlx.local_load(b_smem)
    offsets = tl.arange(0, M)[:, None] * N + tl.arange(0, N)[None, :]
    # Check each member separately: A+B would also pass if A and B were swapped.
    tl.store(output_ptr + offsets, a)
    tl.store(output_ptr + M * N + offsets, b)


@triton.jit
def _tdm_fused_positioned_kernel(a, b, output, row_offset, col_offset, pred, CLAMP: tl.constexpr,
                                 SET_BOUNDS: tl.constexpr):
    # Leave backing storage before and after the descriptor's logical extent
    # so unclamped backward/forward updates are valid memory accesses.
    a_desc = tl.make_tensor_descriptor(a + 32 * 256, [128, 128], [256, 1], [64, 64])
    b_desc = tl.make_tensor_descriptor(b + 32 * 256, [128, 128], [256, 1], [64, 64])
    a_desc = tlx.update_tensor_descriptor(a_desc, add_offsets=[row_offset, col_offset], pred=pred, clamp_bounds=CLAMP)
    b_desc = tlx.update_tensor_descriptor(b_desc, add_offsets=[row_offset, col_offset], clamp_bounds=CLAMP)
    if SET_BOUNDS:
        a_desc = tlx.update_tensor_descriptor(a_desc, set_bounds=[16, 32])
        b_desc = tlx.update_tensor_descriptor(b_desc, set_bounds=[16, 32])
    a_buf = tlx.local_alloc((64, 64), tl.float16, 1)
    b_buf = tlx.local_alloc((64, 64), tl.float16, 1)
    a_view = tlx.local_view(a_buf, 0)
    b_view = tlx.local_view(b_buf, 0)
    # A false predicate must preserve the old LDS contents.
    tlx.local_store(a_view, tl.full((64, 64), -3, tl.float16))
    token = tlx.async_amd_descriptor_load_fused([(a_desc, a_view, 3), (b_desc, b_view, 12)])
    tlx.async_amd_descriptor_wait(tokens=[token])
    offsets = tl.arange(0, 64)[:, None] * 64 + tl.arange(0, 64)[None, :]
    tl.store(output + offsets, tlx.local_load(a_view))
    tl.store(output + 64 * 64 + offsets, tlx.local_load(b_view))


@triton.jit
def _async_amd_desc_store_kernel(
    x_ptr,
    y_ptr,
    M: tl.constexpr,
    N: tl.constexpr,
):
    desc_in = tl.make_tensor_descriptor(x_ptr, [M, N], [N, 1], [M, N])
    desc_out = tl.make_tensor_descriptor(y_ptr, [M, N], [N, 1], [M, N])
    # Exercise separate input and output staging allocations.
    load_buf = tlx.local_alloc((M, N), tl.float16, 1)
    store_buf = tlx.local_alloc((M, N), tl.float16, 1)
    load_view = tlx.local_view(load_buf, 0)
    store_view = tlx.local_view(store_buf, 0)
    tlx.async_amd_descriptor_load(desc_in, load_view, [0, 0])
    tlx.async_amd_descriptor_wait(pendings=0)
    data = tlx.local_load(load_view)
    tlx.local_store(store_view, data)
    tlx.async_amd_descriptor_store(desc_out, store_view, [0, 0])
    tlx.async_amd_descriptor_wait(pendings=0)


@triton.jit
def _update_tensor_descriptor_store_kernel(
    x_ptr,
    y_ptr,
    M: tl.constexpr,
    N: tl.constexpr,
):
    desc_in = tl.make_tensor_descriptor(x_ptr, [M, N], [N, 1], [M, N])
    desc_out = tl.make_tensor_descriptor(y_ptr, [M, N], [N, 1], [M, N])
    load_buf = tlx.local_alloc((M, N), tl.float16, 1)
    store_buf = tlx.local_alloc((M, N), tl.float16, 1)
    load_view = tlx.local_view(load_buf, 0)
    store_view = tlx.local_view(store_buf, 0)

    pred = tl.program_id(0) == 0
    desc_in = tlx.update_tensor_descriptor(desc_in, set_bounds=[M, N], pred=pred)
    offset_m = desc_in.shape[0] - M
    offset_n = (desc_in.strides[1] - 1).to(tl.int32)
    desc_in = tlx.update_tensor_descriptor(desc_in, add_offsets=[offset_m, offset_n])
    tlx.async_amd_descriptor_load(desc_in, load_view)
    tlx.async_amd_descriptor_wait(0)
    tlx.local_store(store_view, tlx.local_load(load_view))

    desc_out = tlx.update_tensor_descriptor(desc_out, add_offsets=[0, 0], clamp_bounds=True)
    tlx.async_amd_descriptor_store(desc_out, store_view)
    tlx.async_amd_descriptor_wait(0)


@triton.jit
def _local_reshape_kernel(
    input_ptr,
    output_ptr,
    ROWS: tl.constexpr,
    COLS: tl.constexpr,
):
    offsets = tl.arange(0, ROWS * COLS)
    values = tl.load(input_ptr + offsets)

    flat_buffers = tlx.local_alloc((ROWS * COLS, ), tl.float32, 1)
    flat = tlx.local_view(flat_buffers, 0)
    tlx.local_store(flat, values)

    reshaped = tlx.local_reshape(flat, [ROWS, COLS])
    result = tlx.local_load(reshaped)

    offs_m = tl.arange(0, ROWS)
    offs_n = tl.arange(0, COLS)
    output_offsets = offs_m[:, None] * COLS + offs_n[None, :]
    tl.store(output_ptr + output_offsets, result)


@pytest.mark.skipif(not is_hip_cdna5(), reason="Requires CDNA5 hardware")
@pytest.mark.parametrize("M, N", [(32, 32), (64, 128)])
@pytest.mark.parametrize("cache", ["", ".ca", ".cg", ".cs", ".cv"])
def test_async_amd_desc_load_correctness_gfx1250(device, M, N, cache):
    """async_amd_descriptor_load produces correct results on gfx1250."""
    x = torch.randn(M, N, dtype=torch.float16, device=device)
    output = torch.empty_like(x)
    _async_amd_desc_load_kernel[(1, )](x, output, M=M, N=N, CACHE=cache)
    torch.testing.assert_close(x, output)


@triton.jit
def _async_amd_desc_warp_token_wait_kernel(src, dst, n):
    desc = tl.make_tensor_descriptor(src, [64, 32], [32, 1], [32, 32])
    buffers = tlx.local_alloc((32, 32), tl.float16, 2)
    for i in tl.range(0, n, num_stages=1):
        with tlx.warp_pipeline_stage("load", priority=1):
            token0 = tlx.async_amd_descriptor_load(desc, tlx.local_view(buffers, 0), [0, 0])
            token1 = tlx.async_amd_descriptor_load(desc, tlx.local_view(buffers, 1), [32, 0])
        tlx.async_amd_descriptor_wait(tokens=[token0])
        with tlx.warp_pipeline_stage("store", priority=0):
            value = tlx.local_load(tlx.local_view(buffers, 0))
            offsets = tl.arange(0, 32)[:, None] * 32 + tl.arange(0, 32)[None, :]
            tl.store(dst + i * 1024 + offsets, value)
        tlx.async_amd_descriptor_wait(tokens=[token1])


@pytest.mark.skipif(not is_hip_cdna5(), reason="Requires CDNA5 hardware")
@pytest.mark.parametrize("iterations", [1, 3])
def test_async_amd_desc_token_wait_warp_pipeline_gfx1250(device, iterations):
    import re

    src = torch.randn((64, 32), dtype=torch.float16, device=device)
    dst = torch.empty((iterations, 32, 32), dtype=torch.float16, device=device)
    compiled = _async_amd_desc_warp_token_wait_kernel[(1, )](src, dst, iterations, num_stages=1)
    # Wait for the first load while allowing the second load to remain in flight.
    assert re.search(r"s_wait_tensorcnt\s+(?:0x)?1\b", compiled.asm["amdgcn"])
    assert re.search(r"s_wait_tensorcnt\s+(?:0x)?0\b", compiled.asm["amdgcn"])
    torch.testing.assert_close(dst, src[:32].expand(iterations, -1, -1))


@pytest.mark.skipif(not is_hip_cdna5(), reason="Requires CDNA5 hardware")
def test_async_amd_desc_load_fused_correctness_gfx1250(device):
    rows, cols = 16, 32
    a = torch.randn((rows, cols), device=device, dtype=torch.float16)
    b = torch.randn((rows, cols), device=device, dtype=torch.float16)
    output = torch.full((2, rows, cols), float("nan"), device=device, dtype=torch.float16)
    _async_amd_desc_load_fused_kernel[(1, )](a, b, output, M=rows, N=cols)
    torch.testing.assert_close(output, torch.stack((a, b)), rtol=0, atol=0)


@pytest.mark.skipif(not is_hip_cdna5(), reason="Requires CDNA5 hardware")
@pytest.mark.parametrize("row_offset,col_offset", [(-32, 0), (0, -32), (0, 64), (96, 96)])
@pytest.mark.parametrize("clamp,set_bounds,pred", [(False, False, True), (True, False, True), (False, True, True),
                                                   (False, False, False)])
def test_tdm_fused_positioned_offsets(device, row_offset, col_offset, clamp, set_bounds, pred):
    a = torch.randn((192, 256), device=device, dtype=torch.float16)
    b = torch.randn_like(a)
    output = torch.empty((2, 64, 64), device=device, dtype=torch.float16)
    _tdm_fused_positioned_kernel[(1, )](a, b, output, row_offset, col_offset, pred, clamp, set_bounds)
    for index, source in enumerate((a, b)):
        # Address the backing allocation directly: an unclamped negative
        # column offset reads the preceding row's padding before column zero.
        rows = 32 + row_offset + torch.arange(64, device=device)
        cols = col_offset + torch.arange(64, device=device)
        expected = source.flatten()[rows[:, None] * 256 + cols[None, :]]
        if set_bounds:
            expected[16:, :] = 0
            expected[:, 32:] = 0
        elif clamp:
            rows = 0 if row_offset < 0 else min(64, max(0, 128 - row_offset))
            cols = 0 if col_offset < 0 else min(64, max(0, 128 - col_offset))
            expected[rows:, :] = 0
            expected[:, cols:] = 0
        if index == 0 and not pred:
            expected.fill_(-3)
        torch.testing.assert_close(output[index], expected)


@pytest.mark.skipif(not is_hip_cdna5(), reason="Requires CDNA5 hardware")
def test_update_tensor_descriptor_roundtrip_gfx1250(device):
    x = torch.randn((32, 32), dtype=torch.float16, device=device)
    y = torch.empty_like(x)
    _update_tensor_descriptor_store_kernel[(1, )](x, y, M=32, N=32)
    torch.testing.assert_close(x, y)


@pytest.mark.skipif(not is_hip_cdna5(), reason="Requires CDNA5 hardware")
@pytest.mark.parametrize("M, N", [(32, 32), (64, 128)])
def test_async_amd_desc_store_correctness_gfx1250(device, M, N):
    """TDM load → store round-trip produces correct results on gfx1250."""
    x = torch.randn(M, N, dtype=torch.float16, device=device)
    y = torch.zeros_like(x)
    _async_amd_desc_store_kernel[(1, )](x, y, M=M, N=N)
    torch.testing.assert_close(x, y)


@pytest.mark.skipif(not is_hip_cdna5(), reason="Requires CDNA5 hardware")
def test_local_reshape_correctness_gfx1250(device):
    """End-to-end: local_reshape reinterprets a flat LDS buffer as a 2D tile."""
    rows, cols = 8, 8
    inp = torch.arange(rows * cols, dtype=torch.float32, device=device)
    out = torch.empty((rows, cols), dtype=torch.float32, device=device)
    _local_reshape_kernel[(1, )](inp, out, ROWS=rows, COLS=cols)
    torch.testing.assert_close(out, inp.reshape(rows, cols))


@triton.jit
def tlx_square_non_ws(
    x_ptr,
    z_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
    EXPECTED_ARRIVAL_COUNT: tl.constexpr,
):
    """Pairs of arrive/wait across alternating phases, with work interleaved."""
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    bars = tlx.alloc_barriers(num_barriers=1, arrive_count=EXPECTED_ARRIVAL_COUNT)
    bar = tlx.local_view(bars, 0)

    x = tl.load(x_ptr + offsets, mask=mask)

    p = 0
    tlx.barrier_arrive(bar=bar)
    tlx.barrier_wait(bar=bar, phase=p)

    z = x * x

    p = p ^ 1
    tlx.barrier_arrive(bar=bar)
    tlx.barrier_wait(bar=bar, phase=p)

    tl.store(z_ptr + offsets, z, mask=mask)

    p = p ^ 1
    tlx.barrier_arrive(bar=bar)
    tlx.barrier_wait(bar=bar, phase=0)


def run_tlx_square(func, BLOCK_SIZE, device, expected_arrival_count=1):
    torch.manual_seed(0)
    size = 98432
    x = torch.rand(size, device=device)
    z = torch.empty_like(x)

    n_elements = x.numel()

    grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]), )

    kernel = func[grid](x, z, n_elements, BLOCK_SIZE, expected_arrival_count)

    torch.testing.assert_close(z, x * x, check_dtype=False)
    return kernel


@pytest.mark.skipif(not is_hip_cdna5(), reason="Requires CDNA5 hardware")
@pytest.mark.parametrize("BLOCK_SIZE", [(1024)])
def test_wait_arrive_non_ws_gfx1250(BLOCK_SIZE, device):
    # Four waves per workgroup all arrive on the one barrier.
    kernel = run_tlx_square(tlx_square_non_ws, BLOCK_SIZE, device, expected_arrival_count=4)

    ttgir = kernel.asm["ttgir"]
    assert ((ttgir.count("amdg.init_barrier") == 1) and (ttgir.count("amdg.read_barrier_phase") == 3)
            and (ttgir.count("amdg.arrive_barrier") == 3)), f"TTGIR {ttgir}"
    assert "s_wait_dscnt" in kernel.asm["amdgcn"]
    assert "s_waitcnt" not in kernel.asm["amdgcn"]


@triton.jit
def _tdm_copy_view_kernel(input_ptr, other_ptr, output_ptr, row, VIEW: tl.constexpr, MODE: tl.constexpr,
                          PADDED: tl.constexpr = True):
    narrow_store: tl.constexpr = MODE == "store" and (VIEW == "transpose" or VIEW == "compatible_transpose"
                                                      or VIEW == "reshape" or VIEW == "inner_slice")
    interval: tl.constexpr = 64 if narrow_store else 128
    order: tl.constexpr = [0, 1] if VIEW == "compatible_transpose" else [1, 0]
    if PADDED:
        layout: tl.constexpr = tlx.padded_shared_layout_encoding.with_identity_for([(interval, 8)], [64, 128], order)
    else:
        layout: tl.constexpr = tlx.swizzled_layout(0, 0, 0, order=order)
    buffers = tlx.local_alloc((64, 128), tl.float16, 1, layout=layout)
    full = tlx.local_view(buffers, 0)
    if MODE == "store":
        offsets = tl.arange(0, 64)[:, None] * 128 + tl.arange(0, 128)[None, :]
        tlx.local_store(full, tl.load(input_ptr + offsets))
    if VIEW == "transpose" or VIEW == "compatible_transpose":
        view = tlx.local_trans(full)
        M: tl.constexpr = 128
        N: tl.constexpr = 64
    elif VIEW == "reshape":
        view = tlx.local_reshape(full, [128, 64])
        M: tl.constexpr = 128
        N: tl.constexpr = 64
    elif VIEW == "slice":
        view = tlx.local_slice(full, [32, 0], [32, 128])
        M: tl.constexpr = 32
        N: tl.constexpr = 128
    elif VIEW == "dynamic_slice":
        view = tlx.local_slice(full, [row, 0], [32, 128])
        M: tl.constexpr = 32
        N: tl.constexpr = 128
    elif VIEW == "inner_slice":
        view = tlx.local_slice(full, [0, 64], [64, 64])
        M: tl.constexpr = 64
        N: tl.constexpr = 64
    else:
        view = full
        M: tl.constexpr = 64
        N: tl.constexpr = 128
    if MODE == "store":
        desc = tl.make_tensor_descriptor(output_ptr, [M, N], [N, 1], [M, N])
        tlx.async_amd_descriptor_store(desc, view, [0, 0])
        tlx.async_amd_descriptor_wait(pendings=0)
    else:
        desc = tl.make_tensor_descriptor(input_ptr, [M, N], [N, 1], [M, N])
        if MODE == "fused":
            other_buffers = tlx.local_alloc((M, N), tl.float16, 1)
            other = tlx.local_view(other_buffers, 0)
            other_desc = tl.make_tensor_descriptor(other_ptr, [M, N], [N, 1], [M, N])
            other_desc = tlx.update_tensor_descriptor(other_desc, add_offsets=[0, 0], pred=True, clamp_bounds=True)
            desc = tlx.update_tensor_descriptor(desc, add_offsets=[0, 0], pred=True, clamp_bounds=True)
            token = tlx.async_amd_descriptor_load_fused([(desc, view, 3), (other_desc, other, 12)])
        else:
            token = tlx.async_amd_descriptor_load(desc, view, [0, 0])
        tlx.async_amd_descriptor_wait(tokens=[token])
        values = tlx.local_load(view)
        tl.store(output_ptr + tl.arange(0, M)[:, None] * N + tl.arange(0, N)[None, :], values)


@pytest.mark.skipif(not is_hip_cdna5(), reason="Requires CDNA5 hardware")
@pytest.mark.parametrize(
    "view, padded",
    [("full", True), ("compatible_transpose", True), ("reshape", True), ("slice", True), ("dynamic_slice", True),
     ("full", False), ("slice", False), ("dynamic_slice", False)],
)
@pytest.mark.parametrize("mode", ["load", "fused", "store"])
def test_tdm_copy_view_correctness_gfx1250(device, view, padded, mode):
    shape = (32, 128) if "slice" in view else ((64, 128) if view == "full" else (128, 64))
    x = torch.randn((64, 128) if mode == "store" else shape, device=device, dtype=torch.float16)
    expected = x
    if mode == "store":
        if "slice" in view:
            expected = x[32:, :]
        elif view == "compatible_transpose":
            expected = x.T
        elif view == "reshape":
            expected = x.reshape(shape)
    output = torch.full(shape, float("nan"), device=device, dtype=torch.float16)
    compiled = _tdm_copy_view_kernel[(1, )](x, x, output, 32, VIEW=view, MODE=mode, PADDED=padded)
    if view == "dynamic_slice":
        assert "ttg.memdesc_dynamic_subslice" in compiled.asm["ttgir"]
    torch.testing.assert_close(output, expected, rtol=0, atol=0)


@triton.jit
def _tdm_reused_descriptor_kernel(input_ptr, output_ptr, FUSED: tl.constexpr):
    first_layout: tl.constexpr = tlx.padded_shared_layout_encoding.with_identity_for([(256, 8)], [64, 128])
    second_layout: tl.constexpr = tlx.padded_shared_layout_encoding.with_identity_for([(256, 8)], [32, 128])
    first_buffers = tlx.local_alloc((64, 128), tl.float16, 1, layout=first_layout)
    second_buffers = tlx.local_alloc((32, 128), tl.float16, 1, layout=second_layout)
    first = tlx.local_slice(tlx.local_view(first_buffers, 0), [0, 0], [32, 128])
    second = tlx.local_view(second_buffers, 0)
    desc = tl.make_tensor_descriptor(input_ptr, [32, 128], [128, 1], [32, 128])
    desc = tlx.update_tensor_descriptor(desc, add_offsets=[0, 0], pred=True, clamp_bounds=True)
    if FUSED:
        tlx.async_amd_descriptor_load_fused([(desc, first, 3), (desc, second, 12)])
    else:
        tlx.async_amd_descriptor_load(desc, first)
        tlx.async_amd_descriptor_load(desc, second)
    tlx.async_amd_descriptor_wait(pendings=0)
    values = tlx.local_load(first) + tlx.local_load(second)
    tl.store(output_ptr + tl.arange(0, 32)[:, None] * 128 + tl.arange(0, 128)[None, :], values)


@pytest.mark.skipif(not is_hip_cdna5(), reason="Requires CDNA5 hardware")
@pytest.mark.parametrize("fused", [False, True])
def test_tdm_descriptor_reuse_different_allocations_gfx1250(device, fused):
    x = torch.randn((32, 128), device=device, dtype=torch.float16)
    output = torch.empty_like(x)
    _tdm_reused_descriptor_kernel[(1, )](x, output, FUSED=fused)
    torch.testing.assert_close(output, x + x, rtol=0, atol=0)


@pytest.mark.skipif(not is_hip_cdna5(), reason="Requires CDNA5 hardware")
@pytest.mark.parametrize("TRANSPOSE_B", [False, True])
@pytest.mark.parametrize("SEED", [0, 7])
@pytest.mark.parametrize(
    "M,N,K,SCHEDULE,DTYPE_A,DTYPE_B,BLOCK_M,BLOCK_N,BLOCK_K,NUM_BUFFERS,SCALE_PRESHUFFLE,WITH_A_SCALE,"
    "TDM_FUSION,L2_PREFETCH_DISTANCE,TDM_SPLIT",
    [
        (256, 256, 512, "baseline", "float8_e5m2", "float8_e5m2", 128, 128, 128, 2, True, True, "none", -1, False),
        (256, 256, 512, "baseline", "float8_e4m3", "float8_e5m2", 128, 128, 128, 2, False, False, "none", 2, False),
        (256, 256, 512, "sliceK", "float8_e4m3", "float8_e5m2", 128, 128, 256, 2, True, True, "2way", 2, False),
        (256, 512, 512, "sliceNK", "float8_e5m2", "float4", 256, 256, 256, 2, True, True, "2way", 2, False),
        (256, 256, 512, "sliceMNK", "float8_e4m3", "float8_e4m3", 256, 256, 256, 2, True, True, "none", 2, False),
        (256, 256, 512, "sliceMNK", "float8_e4m3", "float8_e4m3", 256, 256, 256, 2, True, True, "2way", 2, False),
        (256, 256, 512, "sliceMNK", "float8_e4m3", "float8_e4m3", 256, 256, 256, 2, True, True, "4way", 2, False),
        (256, 256, 512, "sliceMNK", "float8_e4m3", "float8_e4m3", 256, 256, 256, 2, True, True, "partial", 2, False),
        (256, 256, 512, "sliceMNK", "float8_e4m3", "float4", 256, 256, 256, 2, True, True, "partial", -1, True),
        (384, 384, 1280, "sliceMNK", "float8_e4m3", "float4", 256, 256, 256, 2, True, True, "partial", -1, True),
        (384, 384, 768, "sliceMNK", "float8_e4m3", "float8_e4m3", 256, 256, 256, 2, True, True, "partial", -1, True),
        (256, 512, 1024, "sliceMNK", "float8_e4m3", "float4", 128, 256, 256, 3, True, True, "partial", -1, True),
        (384, 384, 640, "sliceMNK", "float8_e4m3", "float8_e4m3", 256, 256, 128, 3, True, True, "partial", -1, True),
        (384, 384, 640, "sliceMNK", "float8_e4m3", "float8_e4m3", 256, 256, 128, 4, True, True, "partial", -1, True),
        (384, 384, 640, "sliceMNK", "float8_e4m3", "float4", 256, 256, 128, 4, True, True, "partial", -1, True),
        (256, 256, 512, "sliceMNK", "float8_e4m3", "float8_e4m3", 256, 256, 128, 4, True, True, "partial", -1, False),
        (256, 256, 512, "sliceMNK", "float8_e4m3", "float4", 256, 256, 128, 3, False, False, "none", -1, True),
        (256, 256, 512, "sliceMNK", "float4", "float4", 256, 256, 128, 2, True, True, "partial", -1, True),
        (384, 384, 640, "sliceMNK", "float8_e4m3", "float8_e4m3", 128, 256, 128, 4, True, True, "partial", -1, True),
        (256, 256, 512, "sliceMNK", "float8_e4m3", "float4", 256, 256, 256, 2, False, False, "none", -1, True),
        (256, 256, 512, "sliceMNK", "float4", "float4", 256, 256, 256, 2, True, True, "partial", -1, True),
        (256, 512, 512, "sliceMNK", "float8_e4m3", "float8_e5m2", 128, 256, 256, 2, True, True, "4way", 2, False),
        (256, 256, 512, "baseline", "float4", "float4", 128, 128, 128, 2, True, True, "4way", 2, False),
        (384, 384, 512, "sliceMNK", "float8_e4m3", "float8_e4m3", 256, 256, 256, 2, True, True, "4way", 2, False),
        (384, 512, 768, "sliceMNK", "float8_e5m2", "float8_e4m3", 256, 256, 256, 2, True, True, "2way", 2, False),
    ],
)
def test_gfx1250_mxgemm_tdm_pipelined(TRANSPOSE_B, SEED, M, N, K, SCHEDULE, DTYPE_A, DTYPE_B, BLOCK_M, BLOCK_N, BLOCK_K,
                                      NUM_BUFFERS, SCALE_PRESHUFFLE, WITH_A_SCALE, TDM_FUSION, L2_PREFETCH_DISTANCE,
                                      TDM_SPLIT):
    torch.manual_seed(SEED)
    a = _gfx1250_mxfp._init_data(DTYPE_A, M, K)
    b = _gfx1250_mxfp._init_data(DTYPE_B, K, N)
    if WITH_A_SCALE:
        a_scale = MXScaleTensor(size=(M, triton.cdiv(K, 32))).random(high=32.0).data
    else:
        a_scale = None
    b_scale = MXScaleTensor(size=(N, triton.cdiv(K, 32))).random(high=32.0).data
    ref = _gfx1250_mxfp.torch_gemm_mxfp(a, b, a_scale, b_scale, 32, M, N, K)

    a_scale_input = _gfx1250_mxfp.pack_scale(a_scale) if SCALE_PRESHUFFLE else a_scale
    b_scale_input = _gfx1250_mxfp.pack_scale(b_scale) if SCALE_PRESHUFFLE else b_scale
    if DTYPE_A == "float4":
        a = a.to_packed_tensor(dim=1)
    if DTYPE_B == "float4":
        b = b.to_packed_tensor(dim=0)

    a_d = a.data.contiguous().cuda() if DTYPE_A == "float4" else a.contiguous().cuda()
    if DTYPE_B == "float4":
        b_d = b.data.T.contiguous().cuda() if TRANSPOSE_B else b.data.contiguous().cuda()
    else:
        b_d = b.T.contiguous().cuda() if TRANSPOSE_B else b.contiguous().cuda()
    if a_scale_input is not None:
        a_scale_d = a_scale_input.cuda()
    else:
        a_scale_d = None
    out = _gfx1250_mxfp.mxgemm_tdm_pipelined(a_d, b_d, a_scale_d, b_scale_input.cuda(), BLOCK_M, BLOCK_N, BLOCK_K,
                                             TRANSPOSE_B, NUM_BUFFERS, _gfx1250_mxfp.DTYPE_TO_TRITON[DTYPE_A],
                                             _gfx1250_mxfp.DTYPE_TO_TRITON[DTYPE_B], SCALE_PRESHUFFLE, WITH_A_SCALE,
                                             SCHEDULE, L2_PREFETCH_DISTANCE, M, N, K, TDM_FUSION, TDM_SPLIT)
    torch.testing.assert_close(out.cpu(), ref, rtol=1e-5, atol=2e-2)


@pytest.mark.skipif(not is_hip_cdna5(), reason="Requires CDNA5 hardware")
@pytest.mark.parametrize("dtype_a", ["e4m3", "e2m1"])
@pytest.mark.parametrize(
    "group_sizes",
    [
        pytest.param((65, 129, 7), id="ragged"),
        pytest.param((8, ) * 32, id="32-expert-uniform"),
        pytest.param((64, 64, 64, 64) + (0, ) * 28, id="32-expert-skewed"),
    ],
)
def test_gfx1250_grouped_mxfp_gemm(dtype_a, group_sizes):
    experts = len(group_sizes)
    gm, n, k = sum(group_sizes), 640, 512
    torch.manual_seed(17)

    if dtype_a == "e4m3":
        a_values = torch.randint(20, 40, (gm, k), dtype=torch.uint8).view(torch.float8_e4m3fn)
        a_data = a_values
    else:
        a_mxfp4 = MXFP4Tensor(size=(gm, k)).random()
        a_values = a_mxfp4.to(torch.float32)
        a_data = a_mxfp4.to_packed_tensor(dim=1).data
    w_mxfp4 = MXFP4Tensor(size=(experts, n, k)).random()
    w_values = w_mxfp4.to(torch.float32)
    w_data = w_mxfp4.to_packed_tensor(dim=2).data
    a_scale = torch.full((gm, k // 32), 127, dtype=torch.uint8)
    w_scale = torch.full((experts, n, k // 32), 127, dtype=torch.uint8)

    expected = torch.empty((gm, n), dtype=torch.float32)
    row_start = 0
    a_f32 = a_values.float()
    for expert, rows in enumerate(group_sizes):
        expected[row_start:row_start + rows] = a_f32[row_start:row_start + rows] @ w_values[expert].T
        row_start += rows

    a_data = a_data.contiguous().cuda()
    w_data = w_data.contiguous().cuda()
    split_sizes = torch.tensor(group_sizes, dtype=torch.int32, device="cuda")
    actual = _gfx1250_grouped_mxfp_op.grouped_gemm_mxfp(a_data, a_scale.cuda(), w_data, w_scale.cuda(), split_sizes,
                                                        x_dtype=dtype_a, validate=True)
    assert actual.dtype == torch.bfloat16
    torch.testing.assert_close(actual.cpu().float(), expected, rtol=2e-2, atol=2.0)


@pytest.mark.skipif(not is_hip_cdna5(), reason="Requires CDNA5 hardware")
@pytest.mark.parametrize(
    "group_sizes",
    [(1, 0, 2, 1, 0), (4, 3, 3, 3, 3), (65, 0, 129, 7, 0), (64, ) * 32],
)
@pytest.mark.parametrize("preshuffle_b_scale", [False, True])
@pytest.mark.parametrize("preshuffle_b", [False, True])
def test_gfx1250_grouped_mxfp_tdm_schedule(group_sizes, preshuffle_b_scale, preshuffle_b):
    gm, n, k = sum(group_sizes), 256, 512
    torch.manual_seed(1250)

    a = torch.randint(20, 40, (gm, k), dtype=torch.uint8).view(torch.float8_e4m3fn)
    w_mxfp4 = MXFP4Tensor(size=(len(group_sizes), n, k)).random()
    w_values = w_mxfp4.to(torch.float32)
    w = w_mxfp4.to_packed_tensor(dim=2).data
    a_scale = torch.full((gm, k // 32), 127, dtype=torch.uint8)
    w_scale = torch.full((len(group_sizes), n, k // 32), 127, dtype=torch.uint8)
    if preshuffle_b_scale:
        w_scale = _gfx1250_grouped_mxfp_op.preshuffle_grouped_weight_scale(w_scale.cuda())

    expected = torch.empty((gm, n), dtype=torch.float32)
    row_start = 0
    for expert, rows in enumerate(group_sizes):
        expected[row_start:row_start + rows] = a.float()[row_start:row_start + rows] @ w_values[expert].T
        row_start += rows

    split_sizes = torch.tensor(group_sizes, dtype=torch.int32, device="cuda")
    tile_map = _gfx1250_grouped_mxfp_op.prepare_grouped_gemm_mxfp(split_sizes, gm)
    w = w.cuda()
    if preshuffle_b:
        w = _gfx1250_grouped_mxfp_op.preshuffle_grouped_weight(w)
    actual = _gfx1250_grouped_mxfp_op.grouped_gemm_mxfp(
        a.cuda(),
        a_scale.cuda(),
        w,
        w_scale.cuda(),
        split_sizes,
        x_dtype="e4m3",
        tile_map=tile_map,
        w_preshuffled=preshuffle_b,
        w_scale_preshuffled=preshuffle_b_scale,
    )
    torch.testing.assert_close(actual.cpu().float(), expected, rtol=2e-2, atol=0.125)


_E2M1_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)


def _random_w4a4_grouped(group_sizes, n, k, seed):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    gm, experts = sum(group_sizes), len(group_sizes)

    def randint(low, high, shape):
        return torch.randint(low, high, shape, dtype=torch.uint8, device="cuda", generator=gen)

    return (randint(0, 256, (gm, k // 2)), randint(124, 131, (gm, k // 32)), randint(0, 256, (experts, n, k // 2)),
            randint(124, 131, (experts, n, k // 32)))


def _w4a4_grouped_reference(x, x_scale, w, w_scale, group_sizes):
    lut = torch.tensor(_E2M1_VALUES, dtype=torch.float64, device=x.device)

    def dequant(packed, scale):
        values = torch.stack((lut[(packed & 0xF).long()], lut[(packed >> 4).long()]), dim=-1).flatten(-2)
        return values * torch.exp2(scale.double() - 127).repeat_interleave(32, dim=-1)

    out = torch.zeros((x.shape[0], w.shape[1]), dtype=torch.float64, device=x.device)
    row = 0
    for expert, rows in enumerate(group_sizes):
        if rows:
            out[row:row +
                rows] = dequant(x[row:row + rows], x_scale[row:row + rows]) @ dequant(w[expert], w_scale[expert]).T
        row += rows
    return out


def _run_grouped_w4a4(x, x_scale, w, w_scale, group_sizes, *, w_pre, s_pre, kstep_major=False, split_sizes=None,
                      **kwargs):
    if w_pre:
        w = _gfx1250_grouped_mxfp_op.preshuffle_grouped_weight(w, kstep_major=kstep_major)
    if s_pre:
        w_scale = _gfx1250_grouped_mxfp_op.preshuffle_grouped_weight_scale(w_scale, kstep_major=kstep_major)
    if split_sizes is None:
        split_sizes = torch.tensor(group_sizes, dtype=torch.int32, device="cuda")
    return _gfx1250_grouped_mxfp_op.grouped_gemm_mxfp(x, x_scale, w, w_scale, split_sizes, w_preshuffled=w_pre,
                                                      w_scale_preshuffled=s_pre, w_kstep_major=kstep_major, **kwargs)


def _assert_close_bf16(actual, expected):
    torch.testing.assert_close(actual.double(), expected, rtol=1e-2, atol=1.0)


@pytest.mark.skipif(not is_hip_cdna5(), reason="Requires CDNA5 hardware")
@pytest.mark.parametrize(
    "group_sizes, n, k, uniform",
    [
        # BLOCK_M=32 tile map; the last M tile and the last N tile both run past the end of X and W.
        pytest.param((0, 257, 0), 640, 512, False, id="tile-map-final-tail"),
        # BLOCK_M=16 linear scan; the final group's only tile has 7 rows.
        pytest.param((65, 0, 129, 7, 0), 640, 512, False, id="linear-scan-final-tail"),
        pytest.param((64, ) * 8, 1024, 512, True, id="uniform"),
        # The static ring only applies with preshuffled weights and scales; raw layouts take the uniform loop.
        pytest.param((64, ) * 32, 1024, 4096, True, id="uniform-static-ring"),
    ],
)
@pytest.mark.parametrize("s_pre", [False, True])
@pytest.mark.parametrize("w_pre", [False, True])
def test_gfx1250_grouped_mxfp_w4a4(group_sizes, n, k, uniform, s_pre, w_pre):
    x, x_scale, w, w_scale = _random_w4a4_grouped(group_sizes, n, k, seed=1250)
    expected = _w4a4_grouped_reference(x, x_scale, w, w_scale, group_sizes)
    actual = _run_grouped_w4a4(x, x_scale, w, w_scale, group_sizes, w_pre=w_pre, s_pre=s_pre, uniform_grouped=uniform)
    _assert_close_bf16(actual, expected)


@pytest.mark.skipif(not is_hip_cdna5(), reason="Requires CDNA5 hardware")
# 32 * N / 512 tiles over 2 programs per CU: N=512 gives each program at most one tile, and N=6144/8192 give
# programs two and three tiles on devices with up to 256 CUs.
@pytest.mark.parametrize("n", [512, 6144, 8192])
def test_gfx1250_grouped_mxfp_w4a4_persistent(n):
    group_sizes = (64, ) * 32
    x, x_scale, w, w_scale = _random_w4a4_grouped(group_sizes, n, 4096, seed=n)
    expected = _w4a4_grouped_reference(x, x_scale, w, w_scale, group_sizes)
    actual = _run_grouped_w4a4(x, x_scale, w, w_scale, group_sizes, w_pre=True, s_pre=True, kstep_major=True,
                               uniform_grouped=True)
    _assert_close_bf16(actual, expected)


@pytest.mark.skipif(not is_hip_cdna5(), reason="Requires CDNA5 hardware")
def test_gfx1250_grouped_mxfp_w4a4_persistent_graph_replay():
    group_sizes, n, k = (64, ) * 32, 1024, 4096
    x, x_scale, w_raw, w_scale = _random_w4a4_grouped(group_sizes, n, k, seed=0)
    w = _gfx1250_grouped_mxfp_op.preshuffle_grouped_weight(w_raw, kstep_major=True)
    w_scale_pre = _gfx1250_grouped_mxfp_op.preshuffle_grouped_weight_scale(w_scale, kstep_major=True)
    split_sizes = torch.tensor(group_sizes, dtype=torch.int32, device="cuda")
    out = torch.empty((sum(group_sizes), n), dtype=torch.bfloat16, device="cuda")

    def run():
        _gfx1250_grouped_mxfp_op.grouped_gemm_mxfp(x, x_scale, w, w_scale_pre, split_sizes, out=out, w_preshuffled=True,
                                                   w_scale_preshuffled=True, uniform_grouped=True, w_kstep_major=True)

    run()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    for seed in (1, 2):
        new_x, new_x_scale, _, _ = _random_w4a4_grouped(group_sizes, n, k, seed=seed)
        x.copy_(new_x)
        x_scale.copy_(new_x_scale)
        out.zero_()
        graph.replay()
        torch.cuda.synchronize()
        _assert_close_bf16(out, _w4a4_grouped_reference(x, x_scale, w_raw, w_scale, group_sizes))


# GM > 4096 selects the 128x256x256 W4A4 tile. Groups 2000 and 1500 end in 80- and 92-row tiles (full), 37, 64 and
# 700 in 37-, 64- and 60-row tiles (upper half only); one group is empty.
_LARGE_M_GROUPS = (2000, 37, 0, 1500, 700, 64)


def _large_m_tile_map(group_sizes, use_tile_map):
    if not use_tile_map:
        return None
    split_sizes = torch.tensor(group_sizes, dtype=torch.int32, device="cuda")
    return _gfx1250_grouped_mxfp_op.prepare_grouped_gemm_mxfp(split_sizes, sum(group_sizes))


@pytest.mark.skipif(not is_hip_cdna5(), reason="Requires CDNA5 hardware")
@pytest.mark.parametrize("k", [512, 1024])
@pytest.mark.parametrize("use_tile_map", [False, True])
def test_gfx1250_grouped_mxfp_w4a4_large_m(k, use_tile_map):
    group_sizes, n = _LARGE_M_GROUPS, 768
    x, x_scale, w, w_scale = _random_w4a4_grouped(group_sizes, n, k, seed=k)
    expected = _w4a4_grouped_reference(x, x_scale, w, w_scale, group_sizes)
    actual = _run_grouped_w4a4(x, x_scale, w, w_scale, group_sizes, w_pre=True, s_pre=True,
                               tile_map=_large_m_tile_map(group_sizes, use_tile_map))
    _assert_close_bf16(actual, expected)


def _swiglu_mxfp4_reference(acc, limit):
    """MXFP4 quantization of silu(gate) * up for [rows, 2 I] accumulators with the gate columns first."""
    inter = acc.shape[1] // 2
    gate, up = acc[:, :inter].clamp(max=limit), acc[:, inter:].clamp(-limit, limit)
    y = (gate * torch.sigmoid(gate) * up).float().view(acc.shape[0], -1, 32)
    bits = (y.abs().amax(-1) / 6).view(torch.int32)
    e8 = (((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).int()).clamp(1, 254)
    v = y.bfloat16().float() / torch.exp2(e8.float() - 127)[..., None]
    a = v.abs()
    code = sum((a > t).int() for t in (0.25, 1.25, 2.5, 5.0)) + sum((a >= t).int() for t in (0.75, 1.75, 3.5))
    code = code | (((v < 0) & (code > 0)).int() << 3)
    return code.view(acc.shape[0], inter), e8


@pytest.mark.skipif(not is_hip_cdna5(), reason="Requires CDNA5 hardware")
@pytest.mark.parametrize("k", [512, 1024])
@pytest.mark.parametrize("use_tile_map", [False, True])
def test_gfx1250_grouped_mxfp_swiglu_mxfp4(k, use_tile_map):
    group_sizes, n, limit = _LARGE_M_GROUPS, 512, 7.0
    x, x_scale, w, w_scale = _random_w4a4_grouped(group_sizes, n, k, seed=k + 1)
    expected_codes, expected_scale = _swiglu_mxfp4_reference(
        _w4a4_grouped_reference(x, x_scale, w, w_scale, group_sizes), limit)
    out, out_scale = _run_grouped_w4a4(x, x_scale, _gfx1250_grouped_mxfp_op.permute_w13_for_swiglu_mxfp4(w),
                                       _gfx1250_grouped_mxfp_op.permute_w13_for_swiglu_mxfp4(w_scale), group_sizes,
                                       w_pre=True, s_pre=True, epilogue="swiglu_mxfp4", swiglu_limit=limit,
                                       tile_map=_large_m_tile_map(group_sizes, use_tile_map))
    assert out.shape == (sum(group_sizes), n // 4) and out_scale.shape == (sum(group_sizes), n // 64)
    lut = torch.tensor(_E2M1_VALUES, dtype=torch.float64, device="cuda")
    codes = torch.stack((out & 0xF, out >> 4), dim=-1).flatten(-2).long()
    # tanh-based silu can move an amax across a power of two, so allow a few scale and code differences.
    assert (out_scale.int() == expected_scale).float().mean() > 0.999
    actual = lut[codes] * torch.exp2(out_scale.double() - 127).repeat_interleave(32, dim=-1)
    ref = lut[expected_codes.long()] * torch.exp2(expected_scale.double() - 127).repeat_interleave(32, dim=-1)
    assert ((actual - ref).norm() / ref.norm()).item() < 5e-3


@pytest.mark.skipif(not is_hip_cdna5(), reason="Requires CDNA5 hardware")
def test_gfx1250_grouped_mxfp_swiglu_mxfp4_rejects_small_m():
    group_sizes = (64, 64)
    x, x_scale, w, w_scale = _random_w4a4_grouped(group_sizes, 512, 512, seed=0)
    with pytest.raises(ValueError, match="swiglu_mxfp4 needs"):
        _run_grouped_w4a4(x, x_scale, w, w_scale, group_sizes, w_pre=True, s_pre=True, epilogue="swiglu_mxfp4")


def _random_a8w4_grouped(group_sizes, n, k, seed, gm=None):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    gm, experts = gm or sum(group_sizes), len(group_sizes)
    x = torch.randn((gm, k), device="cuda", generator=gen).to(torch.float8_e4m3fn)
    x_scale = torch.randint(124, 131, (gm, k // 32), dtype=torch.uint8, device="cuda", generator=gen)
    w = torch.randint(0, 256, (experts, n, k // 2), dtype=torch.uint8, device="cuda", generator=gen)
    w_scale = torch.randint(124, 131, (experts, n, k // 32), dtype=torch.uint8, device="cuda", generator=gen)
    return x, x_scale, w, w_scale


def _a8w4_grouped_reference(x, x_scale, w, w_scale, group_sizes):
    lut = torch.tensor(_E2M1_VALUES, dtype=torch.float64, device=x.device)

    def scales(scale):
        return torch.exp2(scale.double() - 127).repeat_interleave(32, dim=-1)

    out = torch.zeros((sum(group_sizes), w.shape[1]), dtype=torch.float64, device=x.device)
    row = 0
    for expert, rows in enumerate(group_sizes):
        if rows:
            w_values = torch.stack((lut[(w[expert] & 0xF).long()], lut[(w[expert] >> 4).long()]), dim=-1).flatten(-2)
            x_values = x[row:row + rows].double() * scales(x_scale[row:row + rows])
            out[row:row + rows] = x_values @ (w_values * scales(w_scale[expert])).T
        row += rows
    return out


def _swiglu_mxfp8_reference(acc, limit):
    """MXFP8 quantization of silu(gate) * up for [rows, 2 I] accumulators with interleaved (gate, up) columns."""
    gate, up = acc[:, 0::2].clamp(max=limit), acc[:, 1::2].clamp(-limit, limit)
    y = (gate * torch.sigmoid(gate) * up).float().view(acc.shape[0], -1, 32)
    bits = (y.abs().amax(-1).view(torch.int32) + 0x200000) & 0x7F800000
    scale = (torch.log2(bits.view(torch.float32)).floor() - 8).clamp(-127, 127)
    codes = (y * torch.exp2(-scale)[..., None]).view(acc.shape[0], -1).to(torch.float8_e4m3fn)
    return codes, (scale + 127).to(torch.uint8)


def _mxfp8_dequant(codes, scale):
    return codes.double() * torch.exp2(scale.double() - 127).repeat_interleave(32, dim=-1)


@pytest.mark.skipif(not is_hip_cdna5(), reason="Requires CDNA5 hardware")
@pytest.mark.parametrize(
    "group_sizes",
    [
        # BLOCK_M=16 with few (expert, N tile) programs: the 256x512 decode tile.
        pytest.param((1, 0, 2, 1) + (0, ) * 28, id="bm16-narrow"),
        # BLOCK_M=16 512x256 decode tile.
        pytest.param((3, 0, 9, 1) * 8, id="bm16"),
        # BLOCK_M=32 sliceMNK decode tile with partial and multi-tile groups.
        pytest.param((20, 0, 7, 33) * 4 + (0, ) * 16, id="bm32"),
    ],
)
@pytest.mark.parametrize("x_dtype", ["e4m3", "e2m1"])
def test_gfx1250_grouped_mxfp_decode(group_sizes, x_dtype):
    n, k = 1024, 2048
    if x_dtype == "e4m3":
        x, x_scale, w, w_scale = _random_a8w4_grouped(group_sizes, n, k, seed=7)
        expected = _a8w4_grouped_reference(x, x_scale, w, w_scale, group_sizes)
    else:
        x, x_scale, w, w_scale = _random_w4a4_grouped(group_sizes, n, k, seed=7)
        expected = _w4a4_grouped_reference(x, x_scale, w, w_scale, group_sizes)
    actual = _run_grouped_w4a4(x, x_scale, w, w_scale, group_sizes, w_pre=True, s_pre=True, x_dtype=x_dtype)
    assert ((actual.double() - expected).norm() / expected.norm()).item() < 1e-2


@pytest.mark.skipif(not is_hip_cdna5(), reason="Requires CDNA5 hardware")
@pytest.mark.parametrize(
    "group_sizes, slots, block_m",
    [
        pytest.param((3, 0, 9, 1) * 8, None, 16, id="bm16"),
        pytest.param((20, 0, 7, 33) * 4 + (0, ) * 16, None, 32, id="bm32"),
        # Slots for top-8 routing of 13 tokens with the BLOCK_M that 13 routed rows would pick.
        pytest.param((1, 0, 2, 1, 0, 3, 1, 5) + (0, ) * 24, 104, 16, id="upper-bound"),
    ],
)
def test_gfx1250_grouped_mxfp_decode_epilogues(group_sizes, slots, block_m):
    rows, n, k, limit = sum(group_sizes), 1024, 2048, 7.0
    gm = slots or rows
    x, x_scale, w, w_scale = _random_a8w4_grouped(group_sizes, n, k, seed=11, gm=gm)
    acc = _a8w4_grouped_reference(x, x_scale, w, w_scale, group_sizes)
    split_sizes = torch.tensor(group_sizes, dtype=torch.int32, device="cuda")
    tile_map = _gfx1250_grouped_mxfp_op.prepare_grouped_gemm_mxfp(split_sizes, gm, "e4m3", "e2m1", block_m=block_m)
    # The tile map must come from the split_sizes tensor the op gets.
    kwargs = dict(x_dtype="e4m3", tile_map=tile_map, rows_upper_bound=slots is not None, validate=True,
                  split_sizes=split_sizes)

    out = torch.full((gm, n // 2), 1.0, dtype=torch.float8_e4m3fn, device="cuda")
    out_scale = torch.full((gm, n // 64), 1, dtype=torch.uint8, device="cuda")
    _run_grouped_w4a4(x, x_scale, w, w_scale, group_sizes, w_pre=True, s_pre=True, epilogue="swiglu_mxfp8", out=out,
                      out_scale=out_scale, swiglu_limit=limit, **kwargs)
    expected_codes, expected_scale = _swiglu_mxfp8_reference(acc, limit)
    assert (out_scale[:rows] == expected_scale).float().mean() > 0.999
    ref = _mxfp8_dequant(expected_codes, expected_scale)
    assert ((_mxfp8_dequant(out[:rows], out_scale[:rows]) - ref).norm() / ref.norm()).item() < 2e-2
    assert (out_scale[rows:] == 1).all() and (out[rows:].float() == 1.0).all()

    gen = torch.Generator(device="cuda").manual_seed(3)
    dst_row = torch.full((gm, ), -1, dtype=torch.int32, device="cuda")
    dst_row[:rows] = torch.randperm(rows + 5, device="cuda", generator=gen)[:rows].to(torch.int32)
    # Destinations outside [0, rows + 5) are dropped.
    dst_row[0], dst_row[rows - 1] = rows + 5, -2
    scattered = torch.full((rows + 5, n), 7.0, dtype=torch.bfloat16, device="cuda")
    _run_grouped_w4a4(x, x_scale, w, w_scale, group_sizes, w_pre=True, s_pre=True, epilogue="scatter", out=scattered,
                      dst_row=dst_row, **kwargs)
    kept = torch.arange(1, rows - 1, device="cuda")
    written = dst_row[kept].long()
    _assert_close_bf16(scattered[written], acc[kept])
    untouched = torch.ones(rows + 5, dtype=torch.bool, device="cuda")
    untouched[written] = False
    assert (scattered[untouched] == 7.0).all()


@pytest.mark.skipif(not is_hip_cdna5(), reason="Requires CDNA5 hardware")
@pytest.mark.parametrize("bad", [
    "scatter_no_dst", "scatter_out_dtype", "upper_bound_no_map", "block_m", "swiglu_n", "persistent_map", "lean",
    "short_k"
])
def test_gfx1250_grouped_mxfp_decode_rejects(bad):
    group_sizes = (4, 4)
    x, x_scale, w, w_scale = _random_a8w4_grouped(group_sizes, 1024 if bad != "swiglu_n" else 1056,
                                                  1024 if bad == "short_k" else 2048, seed=0)
    split_sizes = torch.tensor(group_sizes, dtype=torch.int32, device="cuda")
    kwargs = dict(x_dtype="e4m3")
    if bad == "scatter_no_dst":
        kwargs.update(epilogue="scatter", out=torch.empty((8, 1024), dtype=torch.bfloat16, device="cuda"))
        match = "scatter needs dst_row"
    elif bad == "scatter_out_dtype":
        kwargs.update(epilogue="scatter", out=torch.empty((8, 1024), dtype=torch.float16, device="cuda"),
                      dst_row=torch.zeros(8, dtype=torch.int32, device="cuda"))
        match = "scatter needs a contiguous BF16 out"
    elif bad == "upper_bound_no_map":
        kwargs.update(rows_upper_bound=True)
        match = "rows_upper_bound needs a tile_map"
    elif bad == "block_m":
        with pytest.raises(ValueError, match="block_m must be one of"):
            _gfx1250_grouped_mxfp_op.prepare_grouped_gemm_mxfp(split_sizes, 8, block_m=48)
        return
    elif bad == "swiglu_n":
        kwargs.update(epilogue="swiglu_mxfp8")
        match = "swiglu_mxfp8 needs N divisible by 64"
    elif bad == "persistent_map":
        # A persistent-path (256-row) map on the pipelined path, which rows_upper_bound forces.
        kwargs.update(tile_map=_gfx1250_grouped_mxfp_op._persistent_tile_map(split_sizes, 8), rows_upper_bound=True)
        match = "tile_map has 256-row tiles"
    elif bad == "lean":
        x = torch.zeros((8, 1024), dtype=torch.uint8, device="cuda")
        kwargs.update(x_dtype="e2m1", epilogue="scatter", out=torch.empty(
            (8, 1024), dtype=torch.bfloat16, device="cuda"), dst_row=torch.zeros(8, dtype=torch.int32, device="cuda"),
                      tile_map=_gfx1250_grouped_mxfp_op.prepare_grouped_gemm_mxfp(split_sizes, 8, block_m=128),
                      w_preshuffled=True, w_scale_preshuffled=True)
        w = _gfx1250_grouped_mxfp_op.preshuffle_grouped_weight(w)
        w_scale = _gfx1250_grouped_mxfp_op.preshuffle_grouped_weight_scale(w_scale)
        match = "scatter needs 16- or 32-row tiles"
    else:
        kwargs.update(epilogue="swiglu_mxfp8",
                      tile_map=_gfx1250_grouped_mxfp_op.prepare_grouped_gemm_mxfp(split_sizes, 8, block_m=16),
                      w_preshuffled=True, w_scale_preshuffled=True)
        w = _gfx1250_grouped_mxfp_op.preshuffle_grouped_weight(w)
        w_scale = _gfx1250_grouped_mxfp_op.preshuffle_grouped_weight_scale(w_scale)
        match = "swiglu_mxfp8 needs 16- or 32-row tiles"
    with pytest.raises(ValueError, match=match):
        _gfx1250_grouped_mxfp_op.grouped_gemm_mxfp(x, x_scale, w, w_scale, split_sizes, **kwargs)


@pytest.mark.skipif(not is_hip_cdna5(), reason="Requires CDNA5 hardware")
@pytest.mark.parametrize(
    "group_sizes, uniform, match",
    [
        pytest.param((64, 0), False, "sum to the 128 rows of X", id="sum-mismatch"),
        pytest.param((63, 65) + (64, ) * 30, True, "every group", id="non-uniform"),
    ],
)
def test_gfx1250_grouped_mxfp_rejects_bad_split_sizes(group_sizes, uniform, match):
    x, x_scale, w, w_scale = _random_w4a4_grouped((64, ) * len(group_sizes), 512, 512, seed=0)
    split_sizes = torch.tensor(group_sizes, dtype=torch.int32, device="cuda")
    with pytest.raises(ValueError, match=match):
        _gfx1250_grouped_mxfp_op.grouped_gemm_mxfp(x, x_scale, w, w_scale, split_sizes, uniform_grouped=uniform,
                                                   validate=True)


@pytest.mark.skipif(not is_hip_cdna5(), reason="Requires CDNA5 hardware")
def test_gfx1250_grouped_mxfp_zero_rows():
    x, x_scale, w, w_scale = _random_w4a4_grouped((0, 0), 512, 512, seed=0)
    split_sizes = torch.zeros(2, dtype=torch.int32, device="cuda")
    out = _gfx1250_grouped_mxfp_op.grouped_gemm_mxfp(x, x_scale, w, w_scale, split_sizes)
    assert out.shape == (0, 512) and out.dtype == torch.bfloat16


@pytest.mark.skipif(not is_hip_cdna5(), reason="Requires CDNA5 hardware")
def test_gfx1250_grouped_mxfp_rejects_stale_tile_map():
    group_sizes = (300, 300)
    x, x_scale, w, w_scale = _random_w4a4_grouped(group_sizes, 512, 512, seed=0)
    split_sizes = torch.tensor(group_sizes, dtype=torch.int32, device="cuda")
    tile_map = _gfx1250_grouped_mxfp_op.prepare_grouped_gemm_mxfp(split_sizes, 5000)
    with pytest.raises(ValueError, match="tile_map was built for 5000 rows"):
        _gfx1250_grouped_mxfp_op.grouped_gemm_mxfp(x, x_scale, w, w_scale, split_sizes, tile_map=tile_map)


@pytest.mark.skipif(not is_hip_cdna5(), reason="Requires CDNA5 hardware")
@pytest.mark.parametrize(
    "bad", ["x_strided", "x_scale_shape", "w_scale_preshuffled_flag", "split_dtype", "out_dtype", "x_dtype", "w_dtype"])
def test_gfx1250_grouped_mxfp_rejects_bad_inputs(bad):
    group_sizes = (64, 64)
    x, x_scale, w, w_scale = _random_w4a4_grouped(group_sizes, 512, 512, seed=0)
    split_sizes = torch.tensor(group_sizes, dtype=torch.int32, device="cuda")
    kwargs = {}
    if bad == "x_strided":
        x = torch.empty((x.shape[0], 2 * x.shape[1]), dtype=x.dtype, device=x.device)[:, ::2]
    elif bad == "x_scale_shape":
        x_scale = x_scale[:, :-1].contiguous()
    elif bad == "w_scale_preshuffled_flag":
        kwargs["w_scale_preshuffled"] = True
    elif bad == "split_dtype":
        split_sizes = split_sizes.long()
    elif bad == "x_dtype":
        kwargs["x_dtype"] = "e4m3"
    elif bad == "w_dtype":
        kwargs["w_dtype"] = "e4m3"
    else:
        kwargs["out"] = torch.empty((sum(group_sizes), 512), dtype=torch.float16, device="cuda")
    with pytest.raises(ValueError, match="grouped_gemm_mxfp"):
        _gfx1250_grouped_mxfp_op.grouped_gemm_mxfp(x, x_scale, w, w_scale, split_sizes, **kwargs)


@pytest.mark.skipif(not is_hip_cdna5(), reason="Requires CDNA5 hardware")
def test_gfx1250_grouped_mxfp_persistent_rejects_too_many_tiles():
    programs = 2 * torch.cuda.get_device_properties(0).multi_processor_count
    n = 512 * (3 * programs // 32 + 1)
    group_sizes, k = (64, ) * 32, 4096
    x = torch.empty((sum(group_sizes), k // 2), dtype=torch.uint8, device="cuda")
    x_scale = torch.empty((sum(group_sizes), k // 32), dtype=torch.uint8, device="cuda")
    w = torch.empty((32, n, k // 2), dtype=torch.uint8, device="cuda")
    w_scale = torch.empty((32, n // 128, k // 32 * 128), dtype=torch.uint8, device="cuda")
    split_sizes = torch.tensor(group_sizes, dtype=torch.int32, device="cuda")
    with pytest.raises(ValueError, match="at most 3 tiles per program"):
        _gfx1250_grouped_mxfp_op.grouped_gemm_mxfp(x, x_scale, w, w_scale, split_sizes, w_preshuffled=True,
                                                   w_scale_preshuffled=True, uniform_grouped=True, w_kstep_major=True)


def _grouped_a8_inputs(group_sizes, n, k, w_dtype, seed=1250):
    torch.manual_seed(seed)
    groups, gm = len(group_sizes), sum(group_sizes)
    x = torch.randint(20, 40, (gm, k), dtype=torch.uint8).view(torch.float8_e4m3fn)
    if w_dtype == "e4m3":
        w = torch.randint(20, 40, (groups, n, k), dtype=torch.uint8).view(torch.float8_e4m3fn)
        w_values = w.float()
    else:
        w_mxfp4 = MXFP4Tensor(size=(groups, n, k)).random()
        w_values = w_mxfp4.to(torch.float32)
        w = w_mxfp4.to_packed_tensor(dim=2).data
    x_scale = torch.randint(124, 130, (gm, k // 32), dtype=torch.uint8)
    w_scale = torch.randint(124, 130, (groups, n, k // 32), dtype=torch.uint8)
    x_values = x.float() * torch.exp2(x_scale.float() - 127).repeat_interleave(32, 1)
    w_values = w_values * torch.exp2(w_scale.float() - 127).repeat_interleave(32, 2)
    starts = [sum(group_sizes[:g]) for g in range(groups)]
    ref = torch.cat(
        [x_values[start:start + rows] @ w_values[g].T for g, (start, rows) in enumerate(zip(starts, group_sizes))])
    return x, x_scale, w, w_scale, ref


def _assert_close_grouped(out, ref):
    # FP32 accumulation rounded once to BF16; mixed-sign FP4 products can sum near zero.
    err = ((out.cpu().float() - ref).abs() / ref.abs().clamp_min(1.0)).max().item()
    assert err < 1e-2, err


@pytest.mark.skipif(not is_hip_cdna5(), reason="Requires CDNA5 hardware")
@pytest.mark.parametrize("w_dtype", ["e4m3", "e2m1"])
@pytest.mark.parametrize("w_scale_preshuffled", [False, True])
@pytest.mark.parametrize(
    "group_sizes,n,k",
    [
        pytest.param((65, 0, 129, 7), 256, 512, id="ragged"),
        pytest.param((300, 5), 384, 1024, id="tall-bn128"),
        pytest.param((8, ) * 6, 128, 512, id="small"),
    ],
)
def test_gfx1250_grouped_mxfp_stream(w_dtype, w_scale_preshuffled, group_sizes, n, k):
    # E4M3 activations stream the weights through mxgemm_grouped_stream_kernel:
    # empty, short and multi-tile groups, BLOCK_N 128 and 256, and the per-call
    # weight-scale preshuffle.
    x, x_scale, w, w_scale, ref = _grouped_a8_inputs(group_sizes, n, k, w_dtype)
    w_scale = w_scale.cuda()
    if w_scale_preshuffled:
        w_scale = _gfx1250_grouped_mxfp_op.preshuffle_grouped_weight_scale(w_scale)
    split_sizes = torch.tensor(group_sizes, dtype=torch.int32, device="cuda")
    out = _gfx1250_grouped_mxfp_op.grouped_gemm_mxfp(x.cuda(), x_scale.cuda(), w.cuda(), w_scale, split_sizes,
                                                     x_dtype="e4m3", w_dtype=w_dtype,
                                                     w_scale_preshuffled=w_scale_preshuffled, validate=True)
    assert out.dtype == torch.bfloat16
    _assert_close_grouped(out, ref)


@pytest.mark.skipif(not is_hip_cdna5(), reason="Requires CDNA5 hardware")
@pytest.mark.parametrize("tile_map", ["uniform", "prepared", "default-map"])
def test_gfx1250_grouped_mxfp_stream_tile_maps(tile_map):
    # Uniform 64-row groups skip the tile map; any prepared map works, the
    # one built for the dtypes picks the streaming tile height.
    group_sizes, n, k = (64, ) * 4, 512, 1024
    x, x_scale, w, w_scale, ref = _grouped_a8_inputs(group_sizes, n, k, "e4m3")
    split_sizes = torch.tensor(group_sizes, dtype=torch.int32, device="cuda")
    gm = sum(group_sizes)
    kwargs = dict(uniform_grouped=True) if tile_map == "uniform" else dict(
        tile_map=_gfx1250_grouped_mxfp_op.prepare_grouped_gemm_mxfp(split_sizes, gm, "e4m3", "e4m3") if tile_map ==
        "prepared" else _gfx1250_grouped_mxfp_op.prepare_grouped_gemm_mxfp(split_sizes, gm))
    out = _gfx1250_grouped_mxfp_op.grouped_gemm_mxfp(x.cuda(), x_scale.cuda(), w.cuda(), w_scale.cuda(), split_sizes,
                                                     x_dtype="e4m3", w_dtype="e4m3", validate=True, **kwargs)
    _assert_close_grouped(out, ref)


@pytest.mark.skipif(not is_hip_cdna5(), reason="Requires CDNA5 hardware")
@pytest.mark.parametrize("w_dtype", ["e4m3", "e2m1"])
def test_gfx1250_grouped_mxfp_rejects_tile_map_for_other_split_sizes(w_dtype):
    # (64, 192) and (192, 64) have the same total rows but different maps.
    # A map from another tensor is always rejected; after an in-place update
    # of the map's own tensor, only validate=True detects the change.
    x, x_scale, w, w_scale, _ = _grouped_a8_inputs((64, 192), 512, 1024, w_dtype)
    x, x_scale, w, w_scale = x.cuda(), x_scale.cuda(), w.cuda(), w_scale.cuda()
    split_sizes = torch.tensor([64, 192], dtype=torch.int32, device="cuda")
    tile_map = _gfx1250_grouped_mxfp_op.prepare_grouped_gemm_mxfp(split_sizes, 256, "e4m3", w_dtype)
    kwargs = dict(x_dtype="e4m3", w_dtype=w_dtype, tile_map=tile_map)
    with pytest.raises(ValueError, match="different split_sizes tensor"):
        _gfx1250_grouped_mxfp_op.grouped_gemm_mxfp(x, x_scale, w, w_scale, split_sizes.clone(), **kwargs)
    _gfx1250_grouped_mxfp_op.grouped_gemm_mxfp(x, x_scale, w, w_scale, split_sizes, validate=True, **kwargs)
    split_sizes.copy_(torch.tensor([192, 64], dtype=torch.int32))
    with pytest.raises(ValueError, match="does not match the current split_sizes"):
        _gfx1250_grouped_mxfp_op.grouped_gemm_mxfp(x, x_scale, w, w_scale, split_sizes, validate=True, **kwargs)


@pytest.mark.skipif(not is_hip_cdna5(), reason="Requires CDNA5 hardware")
@pytest.mark.parametrize("w_dtype", ["e4m3", "e2m1"])
@pytest.mark.parametrize("config", [(256, 256, 3), (128, 128, 6)])
@pytest.mark.parametrize("num_programs", [3, 5])
def test_gfx1250_grouped_mxfp_stream_ring_phase(w_dtype, config, num_programs):
    # 3 groups x (512 // BLOCK_N) N tiles over 3 or 5 persistent programs:
    # programs run several tiles, and the ring carries loads across tile
    # boundaries and into the next group.
    group_sizes, n, k = (64, 40, 64), 512, 1024
    x, x_scale, w, w_scale, ref = _grouped_a8_inputs(group_sizes, n, k, w_dtype)
    split_sizes = torch.tensor(group_sizes, dtype=torch.int32, device="cuda")
    out = torch.empty((sum(group_sizes), n), dtype=torch.bfloat16, device="cuda")
    w_scale = _gfx1250_grouped_mxfp_op.preshuffle_grouped_weight_scale(w_scale.cuda())
    _gfx1250_grouped_mxfp_op._grouped_stream(x.cuda(), x_scale.cuda(), w.cuda(), w_scale, split_sizes, out, None,
                                             w_dtype, 0, 64, config, num_programs=num_programs)
    _assert_close_grouped(out, ref)


@pytest.mark.skipif(not is_hip_cdna5(), reason="Requires CDNA5 hardware")
@pytest.mark.parametrize("w_dtype,k", [("e4m3", 256), ("e4m3", 384), ("e4m3", 512), ("e4m3", 1024), ("e2m1", 768),
                                       ("e2m1", 1024)])
@pytest.mark.parametrize("num_programs", [None, 3])
def test_gfx1250_grouped_mxfp_persistent(w_dtype, k, num_programs):
    # A8W8 and A8W4 groups averaging more than 128 rows run 256x256 tiles on the
    # persistent mm_mxfp kernel: an empty group, groups ending in either half of
    # a tile, A rows past the last group, programs without a tile or with
    # several tiles across groups, the A8W8 dynamic two- to four-stage and
    # static rings, and the A8W4 three-stage BK256 ring.
    group_sizes, n = (300, 0, 700, 100, 257), 512
    x, x_scale, w, w_scale, ref = _grouped_a8_inputs(group_sizes, n, k, w_dtype)
    split_sizes = torch.tensor(group_sizes, dtype=torch.int32, device="cuda")
    gm = sum(group_sizes)
    if num_programs is None:
        out = _gfx1250_grouped_mxfp_op.grouped_gemm_mxfp(x.cuda(), x_scale.cuda(), w.cuda(), w_scale.cuda(),
                                                         split_sizes, x_dtype="e4m3", w_dtype=w_dtype, validate=True)
    else:
        tile_map = _gfx1250_grouped_mxfp_op.prepare_grouped_gemm_mxfp(split_sizes, gm, "e4m3", w_dtype)
        assert tile_map.block_m == 256
        out = torch.empty((gm, n), dtype=torch.bfloat16, device="cuda")
        w_scale = _gfx1250_grouped_mxfp_op.preshuffle_grouped_weight_scale(w_scale.cuda())
        _gfx1250_grouped_mxfp_op._grouped_persistent(x.cuda(), x_scale.cuda(), w.cuda(), w_scale, out, tile_map,
                                                     num_programs=num_programs)
    _assert_close_grouped(out, ref)


@pytest.mark.skipif(not is_hip_cdna5(), reason="Requires CDNA5 hardware")
@pytest.mark.parametrize("w_dtype,k", [("e4m3", 512), ("e4m3", 1024), ("e2m1", 1024)])
@pytest.mark.parametrize("num_programs", [16, 48, None])
def test_gfx1250_grouped_mxfp_persistent_clusters(w_dtype, k, num_programs):
    # 4x4 clusters on a map padded to whole cluster rows per group and whole
    # M groups: padding tiles in partial groups and an empty group. 64 tiles
    # over 16 or 48 programs, so clusters run different numbers of tiles; the
    # op picks the padded map for groups averaging 576 rows or more.
    group_sizes, n = ((1500, 0, 2700) if num_programs is None else (300, 0, 700, 100, 257)), 1024
    x, x_scale, w, w_scale, ref = _grouped_a8_inputs(group_sizes, n, k, w_dtype)
    split_sizes = torch.tensor(group_sizes, dtype=torch.int32, device="cuda")
    gm = sum(group_sizes)
    if num_programs is None:
        tile_map = _gfx1250_grouped_mxfp_op.prepare_grouped_gemm_mxfp(split_sizes, gm, "e4m3", w_dtype)
        assert (tile_map.block_m, tile_map.group_align, tile_map.tile_count[0].item()) == (256, 4, 24)
        out = _gfx1250_grouped_mxfp_op.grouped_gemm_mxfp(x.cuda(), x_scale.cuda(), w.cuda(), w_scale.cuda(),
                                                         split_sizes, x_dtype="e4m3", w_dtype=w_dtype,
                                                         tile_map=tile_map, validate=True)
    else:
        tile_map = _gfx1250_grouped_mxfp_op._tile_map(split_sizes, gm, 256, 4, 8)
        assert tile_map.tile_count[0].item() == 16
        out = torch.empty((gm, n), dtype=torch.bfloat16, device="cuda")
        w_scale = _gfx1250_grouped_mxfp_op.preshuffle_grouped_weight_scale(w_scale.cuda())
        _gfx1250_grouped_mxfp_op._grouped_persistent(x.cuda(), x_scale.cuda(), w.cuda(), w_scale, out, tile_map,
                                                     num_programs=num_programs)
    _assert_close_grouped(out, ref)


@pytest.mark.skipif(not is_hip_cdna5(), reason="Requires CDNA5 hardware")
@pytest.mark.parametrize("k_scale", [36, 256])
def test_gfx1250_grouped_mxfp_weight_scale_preshuffle(k_scale):
    # The device preshuffle copies four-scale words into block128 order; the
    # host path is the reference permutation.
    w_scale = torch.randint(0, 256, (3, 384, k_scale), dtype=torch.uint8)
    out = _gfx1250_grouped_mxfp_op.preshuffle_grouped_weight_scale(w_scale.cuda())
    assert torch.equal(out.cpu(), _gfx1250_grouped_mxfp_op.preshuffle_grouped_weight_scale(w_scale))


def test_gfx1250_grouped_mxfp_a8w8_rejects_unsupported_shapes():
    x = torch.empty((64, 768), dtype=torch.float8_e4m3fn, device="cuda")
    w = torch.empty((1, 256, 768), dtype=torch.float8_e4m3fn, device="cuda")
    with pytest.raises(ValueError, match="K by 512"):
        _gfx1250_grouped_mxfp_op.grouped_gemm_mxfp(x, torch.empty((64, 24), dtype=torch.uint8, device="cuda"), w,
                                                   torch.empty((1, 256, 24), dtype=torch.uint8, device="cuda"),
                                                   torch.tensor([64], dtype=torch.int32, device="cuda"), x_dtype="e4m3",
                                                   w_dtype="e4m3")


@pytest.mark.skipif(not is_hip_cdna5(), reason="Requires CDNA5 hardware")
@pytest.mark.parametrize("DTYPE_B", ["float8_e4m3", "float4"])
@pytest.mark.parametrize("TILES_PER_WARP", [(1, 1), (2, 1), (1, 2), (2, 2)])
def test_gfx1250_mxgemm_tdm_tiles_per_warp(DTYPE_B, TILES_PER_WARP):
    M = N = 256
    K = 512
    torch.manual_seed(7)
    a = _gfx1250_mxfp._init_data("float8_e4m3", M, K)
    b = _gfx1250_mxfp._init_data(DTYPE_B, K, N)
    a_scale = MXScaleTensor(size=(M, K // 32)).random(high=32.0).data
    b_scale = MXScaleTensor(size=(N, K // 32)).random(high=32.0).data
    ref = _gfx1250_mxfp.torch_gemm_mxfp(a, b, a_scale, b_scale, 32, M, N, K)

    b_data = b.to_packed_tensor(dim=0).data if DTYPE_B == "float4" else b
    a_d = a.contiguous().cuda()
    b_d = b_data.T.contiguous().cuda()
    a_scale_d = _gfx1250_mxfp.pack_scale(a_scale).cuda()
    b_scale_d = _gfx1250_mxfp.pack_scale(b_scale).cuda()
    out = _gfx1250_mxfp.mxgemm_tdm_pipelined(a_d, b_d, a_scale_d, b_scale_d, BLOCK_M=256, BLOCK_N=256, BLOCK_K=256,
                                             TRANSPOSE_B=True, NUM_BUFFERS=2, DTYPE_A="e4m3",
                                             DTYPE_B=_gfx1250_mxfp.DTYPE_TO_TRITON[DTYPE_B], SCHEDULE="sliceMNK",
                                             TDM_FUSION="partial", TILES_PER_WARP=TILES_PER_WARP)
    torch.testing.assert_close(out.cpu(), ref, rtol=1e-5, atol=2e-2)


def _mxgemm_ring_phase_params():
    params = []
    for k, buffers in [(2, 2), (3, 2), (3, 3), (4, 3), (5, 3), (4, 4), (5, 4), (6, 4), (7, 4)]:
        for prefetch in (False, True):
            params.append(
                pytest.param(k, buffers, prefetch, "float8_e4m3", 128, 1, id=f"a8w8-k{k}-b{buffers}-p{prefetch}"))
    for k in (3, 4, 5, 6):
        for prefetch in (False, True):
            params.append(pytest.param(k, 3, prefetch, "float4", 256, 1, id=f"a8w4-k{k}-p{prefetch}"))
    for k in (2, 3):
        params.append(pytest.param(k, 2, False, "float4", 256, 1, id=f"a8w4-k{k}-b2"))
        params.append(pytest.param(k, 2, False, "float8_e4m3", 256, 1, id=f"a8w8-bk256-k{k}-b2"))
    for k in (3, 4, 5, 6, 9):
        params.append(pytest.param(k, 3, True, "float8_e4m3", 128, 4, id=f"a8w8-cluster-k{k}"))
    for k in (3, 6, 9):
        for prefetch in (False, True):
            params.append(pytest.param(k, 3, prefetch, "float4", 256, 4, id=f"a8w4-cluster-k{k}-p{prefetch}"))
    return params


def test_mxgemm_a8w8_specialized_dispatch_predicate():
    config = dict(
        M=8192,
        N=8192,
        K=4096,
        num_programs=256,
        block_m=256,
        block_n=256,
        block_k=128,
        transpose_b=True,
        num_buffers=4,
        dtype_a="e4m3",
        dtype_b="e4m3",
        scale_preshuffle=True,
        with_a_scale=True,
        schedule="sliceMNK",
        l2_prefetch_distance=-1,
        tdm_fusion="partial",
        tdm_split=False,
        group_size_m=8,
        persistent=True,
        cross_tile_prefetch=True,
        xcd_remap="chunked",
        num_xcds=8,
        xcd_chunk=2,
        cluster_size=16,
        cluster_multicast=True,
        cluster_barrier_interval=16,
        cluster_layout="4x4",
        split_cluster_barrier=False,
        early_c_stores=False,
        static_slot_unroll=True,
        output_c_slots=2,
        overlap_peel=True,
        merged_handoff_barrier=True,
        static_cluster_steps=True,
        scale_layout="wave256",
        out_dtype="fp16",
        tiles_per_warp=(2, 2),
        enable_wmma_queuing=True,
        a_row_pairs=True,
        b_row_pairs=True,
    )
    assert _gfx1250_mxfp._use_a8w8_specialized_kernel(**config)
    assert _gfx1250_mxfp._use_a8w8_specialized_kernel(**(config
                                                         | dict(K=8192, cluster_barrier_interval=32, out_dtype="bf16")))
    for changed in (
            dict(block_m=128),
            dict(dtype_b="e2m1"),
            dict(cluster_barrier_interval=8),
            dict(scale_layout="block128"),
            dict(a_row_pairs=False),
            dict(out_dtype="fp32"),
    ):
        assert not _gfx1250_mxfp._use_a8w8_specialized_kernel(**(config | changed))


@pytest.mark.skipif(not is_hip_cdna5(), reason="Requires CDNA5")
@pytest.mark.parametrize("K_ITERS,NUM_BUFFERS,CROSS_TILE_PREFETCH,DTYPE_B,BLOCK_K,CLUSTER_SIZE",
                         _mxgemm_ring_phase_params())
def test_mxgemm_persistent_ring_phase(K_ITERS, NUM_BUFFERS, CROSS_TILE_PREFETCH, DTYPE_B, BLOCK_K, CLUSTER_SIZE,
                                      CLUSTER_LAYOUT="linear", SPLIT_CLUSTER_BARRIER=False, EARLY_C_STORES=False,
                                      CLUSTER_BARRIER_INTERVAL=4, STATIC_SLOT_UNROLL=False, OUTPUT_C_SLOTS=None,
                                      OVERLAP_PEEL=False, OUT_DTYPE="fp32", MERGED_HANDOFF_BARRIER=False,
                                      STATIC_CLUSTER_STEPS=False, SCALE_LAYOUT="block128", A_ROW_PAIRS=False,
                                      B_ROW_PAIRS=False):
    # Ten tiles over three programs exercise uneven tile counts, changes in
    # both M and N, the zero-length steady loop, and input/output slot reuse
    # across ring wrap. Cluster cases give each program two tiles; K5/K9 also
    # exercise periodic cluster synchronization in the steady loop and across
    # the tile transition.
    M, N = (2048, 1024) if CLUSTER_SIZE > 1 else (1280, 512)
    programs = 16 if CLUSTER_SIZE > 1 else 3
    K = K_ITERS * BLOCK_K
    torch.manual_seed(123)
    a = (torch.randn((M, K)) * 0.5).to(torch.float8_e4m3fn)
    b = _gfx1250_mxfp._init_data(DTYPE_B, K, N)
    a_scale = torch.randint(125, 130, (M, K // 32), dtype=torch.uint8)
    b_scale = torch.randint(125, 130, (N, K // 32), dtype=torch.uint8)
    ref = _gfx1250_mxfp.torch_gemm_mxfp(a, b, a_scale, b_scale, 32, M, N, K)
    b_data = b.to_packed_tensor(dim=0) if DTYPE_B == "float4" else b
    a_in = _gfx1250_mxfp.pack_row_pairs(a, BLOCK_K) if A_ROW_PAIRS else a
    b_in = b_data.T.contiguous()
    b_in = _gfx1250_mxfp.pack_row_pairs(b_in, BLOCK_K) if B_ROW_PAIRS else b_in
    out = _gfx1250_mxfp.matmul(
        a_in.cuda(), b_in.cuda(),
        _gfx1250_mxfp.pack_scale(a_scale, layout=SCALE_LAYOUT).cuda(),
        _gfx1250_mxfp.pack_scale(b_scale, layout=SCALE_LAYOUT).cuda(), config=dict(
            BLOCK_M=256, BLOCK_N=256, BLOCK_K=BLOCK_K, NUM_BUFFERS=NUM_BUFFERS, DTYPE_A="e4m3",
            DTYPE_B=_gfx1250_mxfp.DTYPE_TO_TRITON[DTYPE_B], TRANSPOSE_B=True, SCHEDULE="sliceMNK", TDM_FUSION="partial",
            PERSISTENT=True, NUM_PROGRAMS=programs, CROSS_TILE_PREFETCH=CROSS_TILE_PREFETCH, CLUSTER_SIZE=CLUSTER_SIZE,
            CLUSTER_BARRIER_INTERVAL=CLUSTER_BARRIER_INTERVAL, CLUSTER_LAYOUT=CLUSTER_LAYOUT,
            SPLIT_CLUSTER_BARRIER=SPLIT_CLUSTER_BARRIER, EARLY_C_STORES=EARLY_C_STORES,
            STATIC_SLOT_UNROLL=STATIC_SLOT_UNROLL, OUTPUT_C_SLOTS=OUTPUT_C_SLOTS, OVERLAP_PEEL=OVERLAP_PEEL,
            OUT_DTYPE=OUT_DTYPE, MERGED_HANDOFF_BARRIER=MERGED_HANDOFF_BARRIER,
            STATIC_CLUSTER_STEPS=STATIC_CLUSTER_STEPS, SCALE_LAYOUT=SCALE_LAYOUT, A_ROW_PAIRS=A_ROW_PAIRS,
            B_ROW_PAIRS=B_ROW_PAIRS))
    if OUT_DTYPE == "fp32":
        torch.testing.assert_close(out.cpu(), ref, atol=2e-3, rtol=1e-4)
    else:
        # FP32 accumulation rounded once to FP16 (relative step 2**-11).
        assert out.dtype == torch.float16
        torch.testing.assert_close(out.cpu().float(), ref, atol=2e-3, rtol=1e-3)


@pytest.mark.skipif(not is_hip_cdna5(), reason="Requires CDNA5")
@pytest.mark.parametrize("k_iters", [3, 4, 5, 6, 7, 9, 10])
@pytest.mark.parametrize("buffers", [3, 4])
@pytest.mark.parametrize("cluster_size", [1, 4])
def test_mxgemm_static_slot_unroll_ring_phase(k_iters, buffers, cluster_size):
    # Cover an empty steady loop, zero to three steps after the ring-depth
    # unroll, and every starting slot across uneven tile assignments.
    if k_iters < buffers:
        pytest.skip("needs at least one K tile per buffer")
    test_mxgemm_persistent_ring_phase(k_iters, buffers, True, "float8_e4m3", 128, cluster_size,
                                      CLUSTER_LAYOUT="2x2" if cluster_size == 4 else "linear", STATIC_SLOT_UNROLL=True)


@pytest.mark.skipif(not is_hip_cdna5(), reason="Requires CDNA5")
@pytest.mark.parametrize("k_iters", [4, 5, 6, 7, 9, 13])
@pytest.mark.parametrize("cluster_size", [1, 4])
@pytest.mark.parametrize("overlap_peel,out_dtype", [(False, "fp32"), (True, "fp16")])
def test_mxgemm_merged_handoff_barrier_ring_phase(k_iters, cluster_size, overlap_peel, out_dtype):
    # One split workgroup barrier per static K step must still order each
    # slot's last reads before its refill and publish every wave's next slot
    # across ring wrap, tile transitions, and periodic cluster synchronization.
    if overlap_peel and k_iters <= 4:
        pytest.skip("OVERLAP_PEEL needs more K tiles than buffers")
    test_mxgemm_persistent_ring_phase(k_iters, 4, True, "float8_e4m3", 128, cluster_size,
                                      CLUSTER_LAYOUT="2x2" if cluster_size == 4 else "linear", STATIC_SLOT_UNROLL=True,
                                      OUTPUT_C_SLOTS=2, OVERLAP_PEEL=overlap_peel, OUT_DTYPE=out_dtype,
                                      MERGED_HANDOFF_BARRIER=True)


@pytest.mark.skipif(not is_hip_cdna5(), reason="Requires CDNA5")
@pytest.mark.parametrize("k_iters", [6, 9, 13, 18, 21])
@pytest.mark.parametrize("buffers", [3, 4])
@pytest.mark.parametrize("interval", [2, 4, 8])
def test_mxgemm_static_cluster_steps_ring_phase(k_iters, buffers, interval):
    # Unrolled steps that can never refill a rendezvous stage drop the run-time
    # k % interval test; the others keep it. Cover intervals below, equal to,
    # and above the unroll depth, with steady loops of several iterations.
    test_mxgemm_persistent_ring_phase(k_iters, buffers, True, "float8_e4m3", 128, 4, CLUSTER_LAYOUT="2x2",
                                      CLUSTER_BARRIER_INTERVAL=interval, STATIC_SLOT_UNROLL=True,
                                      OUTPUT_C_SLOTS=3 if buffers == 3 else 2, OVERLAP_PEEL=True,
                                      OUT_DTYPE="fp16" if buffers == 4 else "fp32", MERGED_HANDOFF_BARRIER=buffers == 4,
                                      STATIC_CLUSTER_STEPS=True)


@pytest.mark.skipif(not is_hip_cdna5(), reason="Requires CDNA5")
@pytest.mark.parametrize("k_iters", [3, 4, 5, 6, 7, 9, 13])
@pytest.mark.parametrize("cluster_size", [1, 4])
@pytest.mark.parametrize("schedule", ["merged", "static3", "dynamic3", "dynamic4"])
def test_mxgemm_wave256_scales_ring_phase(k_iters, cluster_size, schedule):
    # wave256 scales hold both 128-row quadrants per 256-row tile. The merged
    # step reads them with one load per operand and splits them in registers,
    # carrying both quadrants across steps, the peeled first step, and tile
    # transitions. The other schedules read one quadrant per load.
    buffers = 4 if schedule in ("merged", "dynamic4") else 3
    if k_iters <= buffers:
        pytest.skip("OVERLAP_PEEL needs more K tiles than buffers")
    merged = schedule == "merged"
    test_mxgemm_persistent_ring_phase(k_iters, buffers, True, "float8_e4m3", 128, cluster_size,
                                      CLUSTER_LAYOUT="2x2" if cluster_size == 4 else "linear",
                                      STATIC_SLOT_UNROLL=schedule in ("merged", "static3"),
                                      OUTPUT_C_SLOTS=3 if buffers == 3 else 2, OVERLAP_PEEL=schedule != "dynamic4",
                                      OUT_DTYPE="fp16" if merged else "fp32", MERGED_HANDOFF_BARRIER=merged,
                                      STATIC_CLUSTER_STEPS=merged and cluster_size > 1, SCALE_LAYOUT="wave256")


@pytest.mark.skipif(not is_hip_cdna5(), reason="Requires CDNA5")
@pytest.mark.parametrize("k_iters", [5, 9])
@pytest.mark.parametrize("schedule", ["merged-4x4", "merged-2x2", "static3", "dynamic4", "unclustered"])
@pytest.mark.parametrize("operands", ["a", "b", "ab"])
def test_mxgemm_row_pairs_ring_phase(k_iters, schedule, operands):
    # Row-pair operands (pack_row_pairs) load one 256-byte TDM piece per row
    # pair into the unchanged LDS image: the partitioned static-slot slots of
    # the merged four-stage and three-stage loops, and the plain slots of the
    # dynamic four-stage ring, with and without multicast clusters.
    pairs = dict(A_ROW_PAIRS="a" in operands, B_ROW_PAIRS="b" in operands)
    if schedule.startswith("merged"):
        layout = schedule.split("-")[1]
        test_mxgemm_persistent_ring_phase(k_iters, 4, True, "float8_e4m3", 128, 16 if layout == "4x4" else 4,
                                          CLUSTER_LAYOUT=layout, CLUSTER_BARRIER_INTERVAL=8, STATIC_SLOT_UNROLL=True,
                                          OUTPUT_C_SLOTS=2, OVERLAP_PEEL=True, OUT_DTYPE="fp16",
                                          MERGED_HANDOFF_BARRIER=True, STATIC_CLUSTER_STEPS=True, **pairs)
    elif schedule == "static3":
        test_mxgemm_persistent_ring_phase(k_iters, 3, True, "float8_e4m3", 128, 4, CLUSTER_LAYOUT="2x2",
                                          STATIC_SLOT_UNROLL=True, OUTPUT_C_SLOTS=3, OVERLAP_PEEL=True, **pairs)
    elif schedule == "dynamic4":
        test_mxgemm_persistent_ring_phase(k_iters, 4, True, "float8_e4m3", 128, 16, CLUSTER_LAYOUT="4x4",
                                          CLUSTER_BARRIER_INTERVAL=8, OUT_DTYPE="fp16", **pairs)
    else:
        test_mxgemm_persistent_ring_phase(k_iters, 3, True, "float8_e4m3", 128, 1, **pairs)


@pytest.mark.skipif(not is_hip_cdna5(), reason="Requires CDNA5")
@pytest.mark.parametrize("k_iters", [3, 4, 5, 9])
@pytest.mark.parametrize("cluster_size", [1, 4])
@pytest.mark.parametrize("static_slot_unroll", [False, True])
def test_mxgemm_output_c_slots_ring_phase(k_iters, cluster_size, static_slot_unroll):
    # Three dedicated C slots rotate across quadrant boundaries and leave three
    # stores pending into the next tile, at every ring phase and both schedules.
    test_mxgemm_persistent_ring_phase(k_iters, 3, True, "float8_e4m3", 128, cluster_size,
                                      CLUSTER_LAYOUT="2x2" if cluster_size == 4 else "linear",
                                      STATIC_SLOT_UNROLL=static_slot_unroll, OUTPUT_C_SLOTS=3)


@pytest.mark.skipif(not is_hip_cdna5(), reason="Requires CDNA5")
@pytest.mark.parametrize("schedule,k_iters", [(schedule, k)
                                              for schedule in ("static", "dynamic")
                                              for k in (4, 5, 6, 9)] + [("4buf", k) for k in (5, 6, 7, 10)])
@pytest.mark.parametrize("cluster_size", [1, 4])
def test_mxgemm_overlap_peel_ring_phase(schedule, k_iters, cluster_size):
    # Each next tile's first K step runs in the previous C epilogue, and its
    # first ring refill precedes the last C chunks. Cover every starting slot,
    # uneven tile counts, the last tile's plain stores, short steady loops, and
    # both C staging shapes: three 64x128 slots, or two 64x64 slots with four
    # buffers (where the refill splits a quadrant's stores).
    four = schedule == "4buf"
    test_mxgemm_persistent_ring_phase(k_iters, 4 if four else 3, True, "float8_e4m3", 128, cluster_size,
                                      CLUSTER_LAYOUT="2x2" if cluster_size == 4 else "linear",
                                      STATIC_SLOT_UNROLL=schedule == "static", OUTPUT_C_SLOTS=None if four else 3,
                                      OVERLAP_PEEL=True)


@pytest.mark.skipif(not is_hip_cdna5(), reason="Requires CDNA5")
@pytest.mark.parametrize("schedule,slots,k_iters",
                         [("static", 6, k)
                          for k in (4, 5, 9)] + [("static", 3, 5)] + [("dynamic", 6, k)
                                                                      for k in (4, 5, 6)] + [("4buf", None, k)
                                                                                             for k in (5, 7)])
@pytest.mark.parametrize("cluster_size", [1, 4])
def test_mxgemm_fp16_output_ring_phase(schedule, slots, k_iters, cluster_size):
    # FP16 C halves the dedicated staging slots. Cover the overlapped epilogue
    # with six or three 64x128 slots on static and dynamic K loops, and two
    # 64x128 slots with four buffers, across ring phases, uneven tile counts,
    # and multicast clusters.
    four = schedule == "4buf"
    test_mxgemm_persistent_ring_phase(k_iters, 4 if four else 3, True, "float8_e4m3", 128, cluster_size,
                                      CLUSTER_LAYOUT="2x2" if cluster_size == 4 else "linear",
                                      STATIC_SLOT_UNROLL=schedule == "static", OUTPUT_C_SLOTS=slots, OVERLAP_PEEL=True,
                                      OUT_DTYPE="fp16")


@pytest.mark.skipif(not is_hip_cdna5(), reason="Requires CDNA5")
@pytest.mark.parametrize("schedule", ["a8w4-bench", "a8w4-prefetch", "a8w4-prefetch-cluster", "a8w4-two-buffers"])
def test_mxgemm_fp16_output_a8w4_ring_phase(schedule):
    # BK256 C aliases A input slots; FP16 slots hold twice the rows at the
    # same physical pitch.
    k_iters, buffers, prefetch, cluster, extra = {
        "a8w4-bench": (5, 3, False, 4, dict(CLUSTER_LAYOUT="2x2", SPLIT_CLUSTER_BARRIER=True, EARLY_C_STORES=True)),
        "a8w4-prefetch": (4, 3, True, 1, {}),
        "a8w4-prefetch-cluster": (9, 3, True, 4, dict(CLUSTER_LAYOUT="2x2")),
        "a8w4-two-buffers": (3, 2, False, 1, {}),
    }[schedule]
    test_mxgemm_persistent_ring_phase(k_iters, buffers, prefetch, "float4", 256, cluster, OUT_DTYPE="fp16", **extra)


@pytest.mark.skipif(not is_hip_cdna5(), reason="Requires CDNA5")
def test_mxgemm_fp16_output_nonpersistent():
    # The nonpersistent kernel converts before its direct store.
    M, N, K = (512, 512, 1024)
    torch.manual_seed(123)
    a = (torch.randn((M, K)) * 0.5).to(torch.float8_e4m3fn)
    b = (torch.randn((K, N)) * 0.5).to(torch.float8_e4m3fn)
    sa = torch.randint(125, 130, (M, K // 32), dtype=torch.uint8)
    sb = torch.randint(125, 130, (N, K // 32), dtype=torch.uint8)
    expected = _gfx1250_mxfp.torch_gemm_mxfp(a, b, sa, sb, 32, M, N, K)
    config = dict(BLOCK_M=256, BLOCK_N=256, BLOCK_K=128, NUM_BUFFERS=2, num_warps=4, DTYPE_A="e4m3", DTYPE_B="e4m3",
                  TRANSPOSE_B=True, SCALE_PRESHUFFLE=True, WITH_A_SCALE=True, SCHEDULE="sliceMNK", TDM_FUSION="partial",
                  OUT_DTYPE="fp16")
    result = _gfx1250_mxfp.matmul(a.cuda(),
                                  b.T.contiguous().cuda(),
                                  _gfx1250_mxfp.pack_scale(sa).cuda(),
                                  _gfx1250_mxfp.pack_scale(sb).cuda(), config=config)
    assert result.dtype == torch.float16
    torch.testing.assert_close(result.cpu().float(), expected, atol=2e-3, rtol=1e-3)


@pytest.mark.skipif(not is_hip_cdna5(), reason="Requires CDNA5")
@pytest.mark.parametrize("k_iters", [3, 4, 5, 9])
@pytest.mark.parametrize("dtype_b,block_k", [("float8_e4m3", 128), ("float4", 256)])
@pytest.mark.parametrize("schedule", ["2x2", "split", "early", "combined"])
def test_mxgemm_cluster_and_output_schedule_ring_phase(k_iters, dtype_b, block_k, schedule):
    # Signed inputs, varying scales, both short/steady K, and every three-slot
    # ring phase. The unclustered case also has uneven output tile assignments.
    cluster = 1 if schedule == "early" else 4
    test_mxgemm_persistent_ring_phase(k_iters, 3, block_k == 128, dtype_b, block_k, cluster,
                                      CLUSTER_LAYOUT="2x2" if schedule in ("2x2", "combined") else "linear",
                                      SPLIT_CLUSTER_BARRIER=schedule in ("split", "combined"), EARLY_C_STORES=schedule
                                      in ("early", "combined"), CLUSTER_BARRIER_INTERVAL=1 if k_iters == 5 else 4)


@pytest.mark.skipif(not is_hip_cdna5(), reason="Requires CDNA5")
@pytest.mark.parametrize("k_iters", [4, 5, 9])
@pytest.mark.parametrize("layout", ["4x2", "2x4", "4x4"])
@pytest.mark.parametrize("schedule", ["a8w8", "a8w8-4buf", "a8w4"])
def test_mxgemm_grid_cluster_ring_phase(k_iters, layout, schedule):
    # Grid clusters multicast A to the C CTAs of a row and B to the R CTAs of
    # a column. Use each operand's bench schedules: A8W8 with the static slot
    # unroll and three C slots or with a four-stage ring, and A8W4 with split
    # barriers and early C stores.
    rows, cols = map(int, layout.split("x"))
    a8w8 = schedule != "a8w4"
    static = schedule == "a8w8"
    test_mxgemm_persistent_ring_phase(k_iters, 4 if schedule == "a8w8-4buf" else 3, a8w8,
                                      "float8_e4m3" if a8w8 else "float4", 128 if a8w8 else 256, rows * cols,
                                      CLUSTER_LAYOUT=layout, STATIC_SLOT_UNROLL=static,
                                      OUTPUT_C_SLOTS=3 if static else None, SPLIT_CLUSTER_BARRIER=not a8w8,
                                      EARLY_C_STORES=not a8w8)


@pytest.mark.parametrize("config,match", [
    ({"TRANSPOSE_B": False}, "transposed B"),
    ({"NUM_PROGRAMS": 0}, "positive integer"),
    ({"NUM_BUFFERS": 4}, "at least NUM_BUFFERS"),
    ({"M": 384}, "full tiles"),
    ({"SCALE_PRESHUFFLE": False}, "preshuffled scales"),
    ({"TDM_SPLIT": True}, "unsplit descriptors"),
    ({"BLOCK_M": 128}, "256x256 M/N tiles"),
    ({"TDM_FUSION": "4way"}, "partial TDM fusion"),
    ({"BLOCK_K": 256, "NUM_BUFFERS": 2}, "BK256 cross-tile prefetch"),
    ({"CLUSTER_LAYOUT": "invalid"}, "CLUSTER_LAYOUT must be"),
    ({"CLUSTER_LAYOUT": "2x2"}, "CLUSTER_LAYOUT=2x2 requires CLUSTER_SIZE=4"),
    ({"CLUSTER_LAYOUT": "4x4"}, "CLUSTER_LAYOUT=4x4 requires CLUSTER_SIZE=16"),
    ({"SPLIT_CLUSTER_BARRIER": True}, "SPLIT_CLUSTER_BARRIER requires clustering"),
    ({"NUM_BUFFERS": 2, "EARLY_C_STORES": True}, "require three buffers"),
    ({"NUM_BUFFERS": 2, "STATIC_SLOT_UNROLL": True}, "STATIC_SLOT_UNROLL requires"),
    ({"MERGED_HANDOFF_BARRIER": True}, "MERGED_HANDOFF_BARRIER requires"),
    ({"STATIC_CLUSTER_STEPS": True}, "STATIC_CLUSTER_STEPS requires"),
    ({"SCALE_LAYOUT": "invalid"}, "SCALE_LAYOUT must be"),
    ({"BLOCK_K": 256, "NUM_BUFFERS": 2, "CROSS_TILE_PREFETCH": False, "SCALE_LAYOUT": "wave256"}, "wave256"),
    ({"OVERLAP_PEEL": True}, "OVERLAP_PEEL requires"),
    ({"OUTPUT_C_SLOTS": 1}, "OUTPUT_C_SLOTS requires"),
    ({"PERSISTENT": False, "OVERLAP_PEEL": True}, "require PERSISTENT"),
])
def test_mxgemm_persistent_invalid_config(config, match):
    # Validation happens before any GPU allocation or launch.
    M = config.pop("M", 512)
    a = torch.empty((M, 384), dtype=torch.float8_e4m3fn)
    b = torch.empty((512, 384), dtype=torch.float8_e4m3fn)
    a_scales = torch.empty((M // 128, 1536), dtype=torch.uint8)
    b_scales = torch.empty((4, 1536), dtype=torch.uint8)
    cfg = dict(BLOCK_M=256, BLOCK_N=256, BLOCK_K=128, NUM_BUFFERS=3, DTYPE_A="e4m3", DTYPE_B="e4m3", TRANSPOSE_B=True,
               SCHEDULE="sliceMNK", TDM_FUSION="partial", PERSISTENT=True, NUM_PROGRAMS=2)
    cfg.update(config)
    if not cfg["TRANSPOSE_B"]:
        b = b.T.contiguous()
    with pytest.raises(ValueError, match=match):
        _gfx1250_mxfp.matmul(a, b, a_scales, b_scales, config=cfg)


@triton.jit
def _mxfp_cluster_tile_ids(output, NUM_M: tl.constexpr, NUM_N: tl.constexpr, PROGRAMS: tl.constexpr,
                           GROUP_M: tl.constexpr, REMAP: tl.constexpr, LAYOUT: tl.constexpr = "2x2"):
    pid = tl.program_id(0)
    tile = _gfx1250_mxfp._mxgemm_cluster_program_id(pid, PROGRAMS, REMAP, 8, 2, LAYOUT)
    for step in range(NUM_M * NUM_N // PROGRAMS):
        off_m, off_n = _gfx1250_mxfp._mxgemm_tile_offsets(tile, NUM_M, NUM_N, GROUP_M, 256, 256, LAYOUT)
        tl.store(output + step * PROGRAMS + pid, off_m // 256 * NUM_N + off_n // 256)
        tile += PROGRAMS


@pytest.mark.skipif(not is_hip_cdna5(), reason="Requires CDNA5")
@pytest.mark.parametrize("num_m,num_n,programs", [(16, 8, 32), (12, 8, 32), (16, 8, 64), (12, 16, 64)])
@pytest.mark.parametrize("group_m", [4, 8])
@pytest.mark.parametrize("remap", [0, 2])
def test_mxgemm_cluster_2x2_tile_coverage(num_m, num_n, programs, group_m, remap):
    # Check the mapping separately from GEMM, including a short final M group.
    # Whole-cluster remapping must preserve the physical multicast rank bits.
    # Sixty-four programs exercise a full remap chunk; 32 cover its remainder.
    output = torch.empty(num_m * num_n, dtype=torch.int32, device="cuda")
    _mxfp_cluster_tile_ids[(programs, )](output, num_m, num_n, programs, group_m, remap, num_warps=4,
                                         ctas_per_cga=(4, 1, 1))
    ids = output.cpu().reshape(-1, 4)
    torch.testing.assert_close(ids.flatten().sort().values, torch.arange(num_m * num_n, dtype=torch.int32))
    rows, cols = ids // num_n, ids % num_n
    assert torch.equal(rows[:, 0], rows[:, 2]) and torch.equal(rows[:, 1], rows[:, 3])
    assert torch.equal(cols[:, 0], cols[:, 1]) and torch.equal(cols[:, 2], cols[:, 3])
    assert torch.equal(rows[:, 1], rows[:, 0] + 1)
    assert torch.equal(cols[:, 2], cols[:, 0] + 1)


@pytest.mark.skipif(not is_hip_cdna5(), reason="Requires CDNA5")
@pytest.mark.parametrize("layout", ["4x2", "2x4", "4x4", "8x2", "2x8"])
@pytest.mark.parametrize("num_m,num_n,programs", [(16, 16, 32), (8, 16, 64), (16, 8, 128), (16, 16, 256)])
@pytest.mark.parametrize("remap", [0, 2])
def test_mxgemm_cluster_grid_tile_coverage(layout, num_m, num_n, programs, remap):
    # Every tile is covered once, and rank r of each R x C cluster covers M
    # tile r % R and N tile r // R of one aligned block, matching the A
    # (equal r % R) and B (equal r // R) multicast masks. Chunked XCD remapping
    # permutes whole clusters (eight XCDs, chunk two).
    rows_per, cols_per = map(int, layout.split("x"))
    size = rows_per * cols_per
    output = torch.empty(num_m * num_n, dtype=torch.int32, device="cuda")
    _mxfp_cluster_tile_ids[(programs, )](output, num_m, num_n, programs, 8, remap, layout, num_warps=4,
                                         ctas_per_cga=(size, 1, 1))
    ids = output.cpu().reshape(-1, size)
    torch.testing.assert_close(ids.flatten().sort().values, torch.arange(num_m * num_n, dtype=torch.int32))
    rows, cols = ids // num_n, ids % num_n
    rank = torch.arange(size)
    assert torch.equal(rows - rows[:, :1], (rank % rows_per).expand_as(rows))
    assert torch.equal(cols - cols[:, :1], (rank // rows_per).expand_as(cols))
    assert torch.equal(rows[:, 0] % rows_per, torch.zeros_like(rows[:, 0]))
    assert torch.equal(cols[:, 0] % cols_per, torch.zeros_like(cols[:, 0]))


def test_mxgemm_bench_defaults_and_overrides():
    import inspect
    from triton.tlx.ops.kernels.mm_mxfp import bench_gfx1250 as bench

    single_parser = bench._single_parser()
    predicate = _gfx1250_mxfp._use_a8w8_specialized_kernel

    def specialized(cmd):
        run = single_parser.parse_args(cmd[3:])
        options = {name: value for name, value in vars(run).items() if name in inspect.signature(predicate).parameters}
        options.update(num_programs=min(run.num_programs, run.M // run.BM * (run.N // run.BN)), block_m=run.BM,
                       block_n=run.BN, block_k=run.BK, dtype_a=_gfx1250_mxfp.DTYPE_TO_TRITON[run.dtype_a],
                       dtype_b=_gfx1250_mxfp.DTYPE_TO_TRITON[run.dtype_b], scale_preshuffle=run.scale_preshuffled,
                       tiles_per_warp=tuple(run.tiles_per_warp))
        return predicate(**options)

    # Defaults: 4x4 clusters with an eight-block barrier interval and chunked
    # XCD remapping of whole clusters for both variants, each with FP32, FP16,
    # and then BF16 output. MX8xMX8 stores A and B as row pairs. Up to K=16384
    # (FP32 from K=8192) it uses the four-stage static loop with the merged
    # handoff barrier, static cluster steps, two C slots, the overlap peel,
    # wave256 scales, WMMA queuing, and a 32-block barrier interval (16 below
    # 64 K blocks); with FP16 and BF16 output that is the specialized A8W8
    # kernel. FP32 at K=4096 keeps three stages with the overlap peel, and
    # K=32768 uses a four-stage ring with two C slots. MX8xMX4 keeps plain
    # operands, splits cluster barriers, starts C stores early, and queues
    # WMMAs (SCHED_MODE[2]).
    _, shapes, variants = bench.parse_benchmark_args(["--dry-run"])
    assert [(variant, args.out_dtype) for variant, _, args in variants] == [("mx8xmx8", "fp32"), ("mx8xmx8", "fp16"),
                                                                            ("mx8xmx8", "bf16"), ("mx8xmx4", "fp32"),
                                                                            ("mx8xmx4", "fp16"), ("mx8xmx4", "bf16")]
    for variant, dtype_b, args in variants:
        for shape in shapes:
            cmd = bench._command(bench._case_args(args, shape), shape, dtype_b)
            a8w8 = variant == "mx8xmx8"
            merged = a8w8 and shape[2] <= 16384 and (args.out_dtype != "fp32" or shape[2] >= 8192)
            four_stage = a8w8 and (shape[2] >= 16384 or merged)
            interval = (32 if shape[2] // 128 >= 64 else 16) if merged else 8
            assert cmd[cmd.index("--cluster_layout") + 1] == "4x4"
            assert cmd[cmd.index("--cluster_size") + 1] == "16"
            assert cmd[cmd.index("--cluster_barrier_interval") + 1] == str(interval)
            assert cmd[cmd.index("--xcd_remap") + 1] == "chunked"
            assert cmd[cmd.index("-BK") + 1] == ("128" if a8w8 else "256")
            assert cmd[cmd.index("--num_buffers") + 1] == ("4" if four_stage else "3")
            slots = "2" if merged else (None if not a8w8 or four_stage else "3")
            assert (cmd[cmd.index("--output_c_slots") + 1] if "--output_c_slots" in cmd else None) == slots
            assert ("--static_slot_unroll" in cmd) == (merged or (a8w8 and shape[2] == 8192))
            assert ("--merged_handoff_barrier" in cmd) == ("--static_cluster_steps" in cmd) == merged
            assert ("--overlap_peel" in cmd) == (merged or (a8w8 and not four_stage))
            scale_layout = cmd[cmd.index("--scale_layout") + 1] if "--scale_layout" in cmd else None
            assert scale_layout == ("wave256" if merged else None)
            assert ("--a_row_pairs" in cmd) == ("--b_row_pairs" in cmd) == a8w8
            assert ("--no-cross_tile_prefetch" in cmd) == (not a8w8)
            assert ("--split_cluster_barrier" in cmd) == ("--early_c_stores" in cmd) == (not a8w8)
            assert ("--enable_wmma_queuing" in cmd) == (not a8w8 or merged)
            assert (cmd[cmd.index("--out_dtype") + 1] if "--out_dtype" in cmd else "fp32") == args.out_dtype
            assert specialized(cmd) == (merged and args.out_dtype != "fp32")

    # Plain MX8xMX8 operands restore the eight-block interval, block128 scales,
    # no WMMA queuing, and the generic persistent kernel.
    _, shapes, variants = bench.parse_benchmark_args(["--no-a-row-pairs", "--no-b-row-pairs", "--dry-run"])
    for variant, dtype_b, args in variants:
        for shape in shapes:
            cmd = bench._command(bench._case_args(args, shape), shape, dtype_b)
            assert cmd[cmd.index("--cluster_barrier_interval") + 1] == "8"
            assert "--scale_layout" not in cmd and "--a_row_pairs" not in cmd and "--b_row_pairs" not in cmd
            assert ("--enable_wmma_queuing" in cmd) == (variant == "mx8xmx4")
            assert not specialized(cmd)

    _, shapes, variants = bench.parse_benchmark_args(
        ["--cluster-size", "4", "--cluster-layout", "2x2", "--xcd-remap", "none", "--out-dtype", "fp16", "--dry-run"])
    assert [args.out_dtype for _, _, args in variants] == ["fp16", "fp16"]
    for _, dtype_b, args in variants:
        cmd = bench._command(bench._case_args(args, shapes[0]), shapes[0], dtype_b)
        assert cmd[cmd.index("--cluster_layout") + 1] == "2x2"
        assert cmd[cmd.index("--xcd_remap") + 1] == "none"

    # --no-enable-wmma-queuing turns off MX8xMX4's WMMA queuing.
    _, shapes, variants = bench.parse_benchmark_args(["--variant", "mx8xmx4", "--no-enable-wmma-queuing", "--dry-run"])
    for _, dtype_b, args in variants:
        assert "--enable_wmma_queuing" not in bench._command(bench._case_args(args, shapes[0]), shapes[0], dtype_b)

    # wave256 scales apply to MX8xMX8 only; opting out of the merged barrier
    # restores the three-stage FP16 schedule with six C slots.
    _, shapes, variants = bench.parse_benchmark_args(["--scale-layout", "wave256", "--out-dtype", "fp16", "--dry-run"])
    for variant, dtype_b, args in variants:
        cmd = bench._command(bench._case_args(args, shapes[1]), shapes[1], dtype_b)
        assert ("--scale_layout" in cmd) == (variant == "mx8xmx8")
    _, shapes, variants = bench.parse_benchmark_args(
        ["--variant", "mx8xmx8", "--out-dtype", "fp16", "--no-merged-handoff-barrier", "--dry-run"])
    (_, dtype_b, args), = variants
    cmd = bench._command(bench._case_args(args, shapes[1]), shapes[1], dtype_b)
    assert cmd[cmd.index("--num_buffers") + 1] == "3" and cmd[cmd.index("--output_c_slots") + 1] == "6"
    assert "--merged_handoff_barrier" not in cmd and "--static_slot_unroll" in cmd

    # Opting out of the overlap peel, and forcing it on for the four-stage ring.
    for flag, expected in (("--no-overlap-peel", (False, False)), ("--overlap-peel", (True, True))):
        _, shapes, variants = bench.parse_benchmark_args(
            ["--variant", "mx8xmx8", "--out-dtype", "fp32", flag, "--dry-run"])
        (_, dtype_b, args), = variants
        for shape, want in zip((shapes[0], shapes[2]), expected):
            cmd = bench._command(bench._case_args(args, shape), shape, dtype_b)
            assert ("--overlap_peel" in cmd) == want

    # Row pairs apply to MX8xMX8 only; MX8xMX4's BK256 tile keeps plain operands.
    _, shapes, variants = bench.parse_benchmark_args(["--a-row-pairs", "--b-row-pairs", "--dry-run"])
    for variant, dtype_b, args in variants:
        cmd = bench._command(bench._case_args(args, shapes[0]), shapes[0], dtype_b)
        assert ("--a_row_pairs" in cmd and "--b_row_pairs" in cmd) == (variant == "mx8xmx8")


test_gfx1250_grouped_gemm_phase0_ragged = _gfx1250_grouped.test_grouped_gemm_phase0_ragged_gfx1250

test_gfx1250_grouped_gemm_tdm_packed_ragged_m = _gfx1250_grouped.test_grouped_gemm_tdm_packed_ragged_m_gfx1250

test_gfx1250_grouped_gemm_tdm_asymmetric_depth3 = _gfx1250_grouped.test_grouped_gemm_tdm_asymmetric_depth3_gfx1250

test_gfx1250_grouped_gemm_tdm_cross_tile_prefetch = _gfx1250_grouped.test_grouped_gemm_tdm_cross_tile_prefetch_gfx1250

test_gfx1250_grouped_gemm_tdm_xcd_remap = _gfx1250_grouped.test_grouped_gemm_tdm_xcd_remap_gfx1250


@triton.jit
def _amd_wmma_queuing_kernel():
    pass


@pytest.mark.parametrize("enabled", [None, False, True])
def test_amd_wmma_queuing_compiles(enabled):
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    source = ASTSource(_amd_wmma_queuing_kernel, signature={})
    options = {} if enabled is None else dict(enable_wmma_queuing=enabled)
    compiled = triton.compile(source, target=GPUTarget("hip", "gfx1250", 32), options=options)
    assert compiled.metadata.enable_wmma_queuing == bool(enabled)
    assert "llvm.amdgcn.s.setreg" not in compiled.asm["ttir"]
    # A result-free intrinsic must survive optimization even in an empty kernel.
    assert compiled.asm["llir"].count("call void @llvm.amdgcn.s.setreg(i32 154, i32 1)") == int(bool(enabled))
    assert "asm sideeffect" not in compiled.asm["llir"]
    instruction = "s_setreg_imm32_b32 hwreg(HW_REG_WAVE_SCHED_MODE, 2, 1), 1"
    assert compiled.asm["amdgcn"].count(instruction) == int(bool(enabled))
    assert "s_mov_b32" not in compiled.asm["amdgcn"]


def test_amd_wmma_queuing_cache_key():
    from triton.backends.amd.compiler import HIPBackend
    from triton.backends.compiler import GPUTarget

    backend = HIPBackend(GPUTarget("hip", "gfx1250", 32))
    default = backend.parse_options({})
    disabled = backend.parse_options(dict(enable_wmma_queuing=False))
    enabled = backend.parse_options(dict(enable_wmma_queuing=True))
    assert default.hash() == disabled.hash()
    assert enabled.hash() != disabled.hash()


@pytest.mark.parametrize("value", [0, 1, -1, 1.0, "true"])
def test_amd_wmma_queuing_invalid_option(value):
    from triton.backends.amd.compiler import HIPOptions

    with pytest.raises(ValueError, match="enable_wmma_queuing must be a bool"):
        HIPOptions(arch="gfx1250", enable_wmma_queuing=value)


@pytest.mark.parametrize("arch", ["gfx942", "gfx950", "gfx1200", "gfx1201"])
def test_amd_wmma_queuing_unsupported_target(arch):
    from triton.backends.amd.compiler import HIPOptions

    assert not HIPOptions(arch=arch).enable_wmma_queuing
    with pytest.raises(ValueError, match="requires an AMD gfx1250 target"):
        HIPOptions(arch=arch, enable_wmma_queuing=True)


@pytest.mark.parametrize("independent_ctas", [False, True])
@pytest.mark.parametrize("cluster_size,masks,message", [
    (4, (-1, 3), "outside the cluster"),
    (4, (16, 3), "outside the cluster"),
    (4, (3, ), "one multicast mask per member"),
    (4, (1.5, 3), "scalar integers"),
    (8, (63, 3), "at most 5 recipients"),
])
def test_tdm_fused_multicast_invalid_masks(cluster_size, masks, message, independent_ctas):
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource
    from triton.compiler.errors import CompilationError
    source = ASTSource(_async_amd_desc_load_fused_kernel,
                       signature={"a_ptr": "*fp16", "b_ptr": "*fp16", "output_ptr":
                                  "*fp16"}, constexprs={"M": 64, "N": 64, "MULTICAST_MASKS": masks})
    options = dict(ctas_per_cga=(cluster_size, 1, 1)) if independent_ctas else dict(num_ctas=cluster_size)
    with pytest.raises(CompilationError, match=message):
        triton.compile(source, target=GPUTarget("hip", "gfx1250", 32), options=dict(num_warps=4, **options))


def _tdm_fused_distributed_constants(num_ctas, split_m, mask_mode):
    replicas = num_ctas // split_m
    shared = tlx.swizzled_shared_layout_encoding(
        vectorSize=1,
        perPhase=1,
        maxPhase=1,
        order=[1, 0],
        numCTAs=num_ctas,
        numCTAsPerCGA=[split_m, replicas],
        numCTASplit=[split_m, 1],
        numCTAOrder=[1, 0],
    )
    # Adjacent CTAs share a row partition, matching the default register layout
    # without requiring cross-CTA shared loads. Explicit masks disable one
    # member's multicast despite its replicated layout; test both member orders.
    mask = (1 << replicas) - 1
    masks = {"inferred": None, "explicit": (mask, 0), "explicit_b": (0, mask), "disabled": (0, 0)}[mask_mode]
    return dict(M=64, N=64, SHARED_LAYOUT=shared, MULTICAST_MASKS=masks, MASK_SHIFT_BITS=num_ctas - replicas)


def _check_tdm_fused_multicast_codegen(llvm_ir, num_ctas, split_m, mask_mode):
    from triton._filecheck import run_filecheck

    # Numerical correctness cannot distinguish multicast from separate loads.
    # Follow descriptor group 1, whose low 16 bits select recipients, all the
    # way to the TDM intrinsic. Also check which producer waves select each mask.
    enabled = (mask_mode in ("inferred", "explicit"), mask_mode in ("inferred", "explicit_b"))
    checks = ["CHECK: [[WAVE:%[^ ]+]] = {{.*}}call i32 @llvm.amdgcn.wave.id()"]
    dynamic_mask = split_m > 1 and any(enabled)
    if dynamic_mask:
        # With four CTAs and two row partitions, recipient groups are {0,1}
        # and {2,3}. Layout inference clears the replica bit; explicit masks
        # select the partition bit. Both must reach the descriptor's mask.
        partition_bits = -2 if mask_mode == "inferred" else 2
        checks += [
            "CHECK: [[CTA:%[^ ]+]] = {{.*}}call i32 @llvm.amdgcn.cluster.workgroup.id.x()",
            f"CHECK: [[SHIFT:%[^ ]+]] = and i32 [[CTA]], {partition_bits}",
            "CHECK: [[MASK:%[^ ]+]] = shl {{.*}}i32 3, [[SHIFT]]",
        ]
        mask_value = "[[MASK]]"
        if mask_mode == "inferred":
            checks += ["CHECK: [[CLEAN_MASK:%[^ ]+]] = and i32 [[MASK]], -327681"]
            mask_value = "[[CLEAN_MASK]]"
        checks += [f"CHECK-DAG: [[WORD:%[^ ]+]] = or {{{{.*}}}}i32 {mask_value}, 65536"]

    for multicast in dict.fromkeys(enabled):
        group = "MULTICAST" if multicast else "UNICAST"
        if multicast and dynamic_mask:
            checks += [
                "CHECK-DAG: [[PARTIAL:%[^ ]+]] = insertelement <8 x i32> {{.*}}, i32 [[WORD]], i64 0",
                f"CHECK-DAG: [[{group}:%[^ ]+]] = insertelement <8 x i32> [[PARTIAL]], i32 {{{{.*}}}}, i64 2",
            ]
        else:
            # data_size=1 (f16) occupies bit 16; all other control bits are zero.
            word = 65536 | ((1 << num_ctas) - 1 if multicast else 0)
            checks += [
                f"CHECK-DAG: [[{group}:%[^ ]+]] = insertelement <8 x i32> "
                f"<i32 {word}, {{{{.*}}}}>, i32 {{{{.*}}}}, i64 2"
            ]

    groups = ["[[MULTICAST]]" if multicast else "[[UNICAST]]" for multicast in enabled]
    if enabled[0] != enabled[1]:
        checks += [
            "CHECK: [[IS_B:%[^ ]+]] = icmp ugt i32 [[WAVE]], 1",
            f"CHECK: [[GROUP1:%[^ ]+]] = select i1 [[IS_B]], <8 x i32> {groups[1]}, <8 x i32> {groups[0]}",
        ]
        group1 = "[[GROUP1]]"
    else:
        group1 = groups[0]
    checks += [
        "CHECK: call void @llvm.amdgcn.tensor.load.to.lds(<4 x i32> {{[^,]+}}, <8 x i32> " + group1 + ",",
        "CHECK-NOT: = load {{.*}}ptr addrspace(3)",
        "CHECK: call void @llvm.amdgcn.s.wait.tensorcnt(i16 0)",
        "CHECK-NOT: = load {{.*}}ptr addrspace(3)",
        "CHECK: call void @llvm.amdgcn.s.barrier()",
        "CHECK: = load {{.*}}ptr addrspace(3)",
    ]
    run_filecheck("tdm_fused_multicast", llvm_ir, "\n".join(checks))


@pytest.mark.parametrize("num_ctas,split_m", [(2, 1), (4, 1), (4, 2)])
@pytest.mark.parametrize("mask_mode", ["inferred", "explicit", "explicit_b", "disabled"])
def test_tdm_fused_multicast_distributed_compiles(num_ctas, split_m, mask_mode):
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    source = ASTSource(_async_amd_desc_load_fused_kernel,
                       signature={"a_ptr": "*fp16", "b_ptr": "*fp16", "output_ptr":
                                  "*fp16"}, constexprs=_tdm_fused_distributed_constants(num_ctas, split_m, mask_mode))
    compiled = triton.compile(source, target=GPUTarget("hip", "gfx1250", 32),
                              options=dict(num_warps=4, num_ctas=num_ctas))
    assert compiled.metadata.num_ctas == num_ctas
    assert (" multicast " in compiled.asm["ttgir"]) == (mask_mode != "inferred")
    assert compiled.asm["amdgcn"].count("tensor_load_to_lds") == 1
    if split_m > 1:
        assert "CGALayout = [[0, 0], [1, 0]]" in compiled.asm["ttgir"]
    assert "amdg.cluster_barrier" not in compiled.asm["ttgir"]
    assert "s_barrier_signal -3" not in compiled.asm["amdgcn"]
    assert "s_barrier_wait -3" not in compiled.asm["amdgcn"]
    _check_tdm_fused_multicast_codegen(compiled.asm["llir"], num_ctas, split_m, mask_mode)


@pytest.mark.skipif(not is_hip_cdna5(), reason="Requires CDNA5")
@pytest.mark.parametrize("num_ctas,split_m", [(2, 1), (4, 1), (4, 2)])
@pytest.mark.parametrize("mask_mode", ["inferred", "explicit", "explicit_b", "disabled"])
def test_tdm_fused_multicast_distributed_correctness(device, num_ctas, split_m, mask_mode):
    # Distinct members and row partitions expose swapped descriptors, incorrect
    # CTA offsets, and missing stores from any CTA. Build the reference on CPU.
    generator = torch.Generator().manual_seed(0)
    inputs = torch.randint(1, 1000, (2, 64, 64), generator=generator).to(torch.float16)
    inputs[1].neg_()
    a, b = inputs[0].to(device), inputs[1].to(device)
    output = torch.full((2, 64, 64), float("nan"), dtype=torch.float16, device=device)
    constants = _tdm_fused_distributed_constants(num_ctas, split_m, mask_mode)
    _async_amd_desc_load_fused_kernel[(1, )](a, b, output, **constants, num_ctas=num_ctas)
    torch.testing.assert_close(output.cpu(), inputs, rtol=0, atol=0)


@pytest.mark.parametrize("cluster_size,multicast", [(1, False), (2, True), (4, True), (4, False), (16, True),
                                                    (16, False)])
@pytest.mark.parametrize("group_size", [1, 2])
@pytest.mark.parametrize("interface", ["packed", "list"])
@pytest.mark.parametrize("enable_wmma_queuing", [False, True])
def test_grouped_gemm_multicast_compiles(cluster_size, multicast, group_size, interface, enable_wmma_queuing):
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource
    from triton import knobs

    constants = dict(NUM_PROGRAMS=16, BLOCK_M=256, BLOCK_N=256, BLOCK_K=128, GROUP_M=4, NUM_BUFFERS=2,
                     L2_PREFETCH_DISTANCE=0, C_STAGING_MODE=0, CROSS_TILE_PREFETCH=True, XCD_REMAP_MODE=2, NUM_XCDS=8,
                     XCD_CHUNK=2, K=512, group_size=group_size, CLUSTER_SIZE=cluster_size, CLUSTER_MULTICAST=multicast)
    if interface == "packed":
        kernel = _gfx1250_grouped.grouped_gemm_tdm_kernel
        signature = _gfx1250_grouped._grouped_gemm_tdm_compile_signature()
        attrs = _gfx1250_grouped._grouped_gemm_tdm_compile_attrs()
    else:
        kernel = _gfx1250_grouped.grouped_gemm_tdm_list_kernel
        constants["ALLOW_MN_TAILS"] = False
        signature = _gfx1250_grouped._grouped_gemm_tdm_list_compile_signature()
        attrs = _gfx1250_grouped._grouped_gemm_tdm_list_compile_attrs()
    source = ASTSource(kernel, signature={k: v
                                          for k, v in signature.items()
                                          if k not in constants}, constexprs=constants, attrs=attrs)
    assert knobs.runtime.add_stages_inspection_hook is None
    compiled = triton.compile(
        source, target=GPUTarget("hip", "gfx1250", 32),
        options=dict(num_warps=4, waves_per_eu=1, ctas_per_cga=(cluster_size, 1, 1),
                     enable_wmma_queuing=enable_wmma_queuing))
    assert compiled.metadata.num_ctas == 1
    assert compiled.metadata.ctas_per_cga == (cluster_size, 1, 1)
    assert "llvm.amdgcn.s.setreg" not in compiled.asm["ttir"]
    assert compiled.asm["llir"].count("call void @llvm.amdgcn.s.setreg(i32 154, i32 1)") == int(enable_wmma_queuing)
    instruction = "s_setreg_imm32_b32 hwreg(HW_REG_WAVE_SCHED_MODE, 2, 1), 1"
    assert compiled.asm["amdgcn"].count(instruction) == int(enable_wmma_queuing)
    if enable_wmma_queuing:
        assert compiled.asm["amdgcn"].index(instruction) < compiled.asm["amdgcn"].index("v_wmma_")
    assert f'"amdgpu-cluster-dims"="{cluster_size},1,1"' in compiled.asm["llir"]
    assert compiled.metadata.global_scratch_size == 0
    assert compiled.metadata.shared <= 320 * 1024
    assert ("amdg.cluster_barrier_arrive" in compiled.asm["ttgir"]) == (cluster_size > 1)
    assert ("amdg.cluster_barrier_wait" in compiled.asm["ttgir"]) == (cluster_size > 1)
    assert (" multicast " in compiled.asm["ttgir"]) == (multicast and cluster_size > 1)


@pytest.mark.parametrize("dims,num_ctas,arch", [
    ((3, 1, 1), 1, "gfx1250"),
    ((4, 2, 1), 1, "gfx1250"),
    ((4, 1), 1, "gfx1250"),
    ((4, 1, 1), 2, "gfx1250"),
    ((4, 1, 1), 1, "gfx950"),
])
def test_amd_independent_cluster_invalid_options(dims, num_ctas, arch):
    from triton.backends.amd.compiler import HIPOptions
    with pytest.raises(ValueError, match="ctas_per_cga"):
        HIPOptions(arch=arch, num_ctas=num_ctas, ctas_per_cga=dims)


@pytest.mark.parametrize("m_list,n,num_programs,cluster_size,valid", [
    ([4096, 4096], 4096, 32, 4, True),
    ([4096, 4096], 4096, 256, 4, True),
    ([4096, 4096], 4096, 32, 16, True),
    ([2048, 2048], 512, 16, 4, True),
    ([2048, 2048], 512, 16, 16, False),
    ([4096, 2048], 4096, 32, 4, False),
    ([0, 4096], 4096, 32, 4, False),
    ([4096, 4096], 768, 32, 4, False),
    ([4096, 4096], 4096, 24, 4, False),
    ([4096, 4096], 4096, 48, 4, False),
])
def test_grouped_gemm_multicast_config_validation(m_list, n, num_programs, cluster_size, valid):

    def validate():
        _gfx1250_grouped.validate_grouped_gemm_cluster_config(m_list, n, num_programs, block_m=256, block_n=256,
                                                              block_k=128, group_m=4, tdm_pipeline_depth=2,
                                                              l2_prefetch_distance=0, c_staging_mode=0,
                                                              cross_tile_prefetch=True, auto_config=False,
                                                              xcd_remap_mode="chunked", num_xcds=8, xcd_chunk=2,
                                                              cluster_size=cluster_size)

    if valid:
        validate()
    else:
        with pytest.raises(ValueError):
            validate()


@triton.jit
def _amd_independent_cluster_ids(output, SPLIT: tl.constexpr = False):
    pid = tl.program_id(0)
    rank = tlx.cluster_cta_rank()
    if SPLIT:
        tlx.amd_cluster_arrive()
        tlx.amd_cluster_wait()
    else:
        tlx.cluster_barrier()
    tl.store(output + pid, pid * 16 + rank)


@pytest.mark.parametrize("arch,cluster_size", [
    ("gfx1250", None),
    ("gfx1250", 1),
    ("gfx1250", 2),
    ("gfx1250", 4),
    ("gfx950", None),
    ("gfx950", 1),
])
@pytest.mark.parametrize("split", [False, True])
def test_amd_cluster_barrier_compiles(arch, cluster_size, split):
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    options = dict(num_warps=4)
    if cluster_size is not None:
        options["ctas_per_cga"] = (cluster_size, 1, 1)
    source = ASTSource(_amd_independent_cluster_ids, signature={"output": "*i32"}, constexprs={"SPLIT": split})
    compiled = triton.compile(source, target=GPUTarget("hip", arch, 32 if arch == "gfx1250" else 64), options=options)
    ttgir = compiled.asm["ttgir"]
    assert ("ttg.barrier local" in ttgir) == (not split)
    assert "amdg.cluster_barrier_arrive" in ttgir
    assert "amdg.cluster_barrier_wait" in ttgir
    assert ("s_barrier" in compiled.asm["amdgcn"]) == (not split or (cluster_size is not None and cluster_size > 1))
    multi_cta = cluster_size is not None and cluster_size > 1
    assert ("s_barrier_signal -3" in compiled.asm["amdgcn"]) == multi_cta
    assert ("s_barrier_wait -3" in compiled.asm["amdgcn"]) == multi_cta


@pytest.mark.skipif(not is_hip_cdna5(), reason="Requires CDNA5")
def test_amd_independent_cluster_launch_grid_and_cache():
    output = torch.empty((8, ), device="cuda", dtype=torch.int32)
    pid = torch.arange(8, dtype=torch.int32)
    # Switching cluster shapes with one JIT signature must retain physical
    # program IDs and must not reuse a cached launch with the wrong cluster.
    for size in (1, 4, 2, 1):
        _amd_independent_cluster_ids[(8, )](output, ctas_per_cga=(size, 1, 1))
        torch.testing.assert_close(output.cpu(), pid * 16 + pid % size)
    with pytest.raises(ValueError, match="grid X must be divisible"):
        _amd_independent_cluster_ids[(3, )](output, ctas_per_cga=(4, 1, 1))


@pytest.mark.skipif(not is_hip_cdna5(), reason="Requires CDNA5")
@pytest.mark.parametrize("cluster_size,multicast", [(1, False), (2, True), (4, True), (4, False), (16, True),
                                                    (16, False)])
@pytest.mark.parametrize("group_size", [1, 2])
@pytest.mark.parametrize("interface", ["packed", "list"])
def test_grouped_gemm_multicast_correctness(cluster_size, multicast, group_size, interface):
    # Distinct CPU inputs detect sharing the wrong tile; two persistent tiles
    # per program exercise ring reuse, and G=2 also exercises a group boundary.
    torch.manual_seed(123)
    m, n, k = 2048, 1024, 512
    a = torch.randn((group_size * m, k), dtype=torch.float16)
    b = torch.randn((group_size, n, k), dtype=torch.float16)
    offsets = torch.arange(group_size + 1, dtype=torch.int32) * m
    config = dict(block_m=256, block_n=256, num_programs=16, cross_tile_prefetch=True, xcd_remap_mode="chunked",
                  cluster_size=cluster_size, cluster_multicast=multicast)
    if interface == "packed":
        out = _gfx1250_grouped.grouped_gemm_tdm(a.cuda(), b.cuda(), offsets.cuda(), **config).cpu()
        outputs = list(out.split(m))
    else:
        # Separate allocations prevent an accidental dependence on packed
        # group strides from passing this check.
        group_a = [value.cuda() for value in a.split(m)]
        group_b = [value.cuda().T for value in b.unbind()]
        outputs = _gfx1250_grouped.grouped_gemm_tdm_list(group_a, group_b, **config)
    for group in range(group_size):
        expected = (a[group * m:(group + 1) * m].float() @ b[group].float().T).half()
        torch.testing.assert_close(outputs[group].cpu(), expected, atol=1e-2, rtol=1e-2)


@pytest.mark.skipif(not is_hip_cdna5(), reason="Requires CDNA5")
@pytest.mark.parametrize("block_m,block_n,depth,staging,cross,k", [
    (128, 128, 2, 0, False, 256),
    (128, 128, 3, 0, False, 384),
    (128, 128, 4, 0, False, 512),
    (128, 256, 2, 1, True, 512),
    (256, 128, 2, 1, True, 512),
    (256, 256, 2, 0, False, 384),
    (256, 256, 2, 0, True, 512),
    (256, 256, 2, 1, True, 512),
])
def test_grouped_gemm_list_ragged_m(block_m, block_n, depth, staging, cross, k):
    torch.manual_seed(321)
    # Alternating sizes exercise successive group transitions and within-group
    # persistent reuse. B is shared by two groups, which pointer tables allow.
    m_list = [block_m, 3 * block_m, 2 * block_m]
    n = 2 * block_n
    cpu_a = [torch.randn((m, k), dtype=torch.float16) for m in m_list]
    cpu_b = [torch.randn((n, k), dtype=torch.float16) for _ in m_list]
    cpu_b[2] = cpu_b[0]
    group_a = []
    group_b = []
    group_c = []
    for index, (a, b, m) in enumerate(zip(cpu_a, cpu_b, m_list)):
        # Aligned offset views expose assumptions about allocation bases.
        shift = 8 * (index + 1)
        a_storage = torch.empty(a.numel() + shift, device="cuda", dtype=torch.float16)
        a_view = a_storage[shift:].view_as(a)
        a_view.copy_(a)
        group_a.append(a_view)
        group_b.append(b.cuda().T)
        c_storage = torch.empty(m * n + shift, device="cuda", dtype=torch.float16)
        group_c.append(c_storage[shift:].view(m, n))
    group_b[2] = group_b[0]
    config = dict(block_m=block_m, block_n=block_n, tdm_pipeline_depth=depth, c_staging_mode=staging,
                  cross_tile_prefetch=cross, num_programs=2)
    actual = _gfx1250_grouped.grouped_gemm_tdm_list(tuple(group_a), tuple(group_b), group_c, **config)
    offsets = [0]
    for m in m_list:
        offsets.append(offsets[-1] + m)
    packed = _gfx1250_grouped.grouped_gemm_tdm(
        torch.cat(cpu_a).cuda(),
        torch.stack(cpu_b).cuda(), torch.tensor(offsets, dtype=torch.int32, device="cuda"), **config).cpu()
    for index, (out, a, b) in enumerate(zip(actual, cpu_a, cpu_b)):
        assert out is group_c[index]
        expected = (a.float() @ b.float().T).half()
        torch.testing.assert_close(out.cpu(), expected, atol=1e-2, rtol=1e-2)
        torch.testing.assert_close(out.cpu(), packed[offsets[index]:offsets[index + 1]], atol=0, rtol=0)


@pytest.mark.skipif(not is_hip_cdna5(), reason="Requires CDNA5")
@pytest.mark.parametrize("staging,cross", [(0, False), (0, True), (1, True)])
def test_grouped_gemm_list_gfx950_metadata(staging, cross):
    from triton.tlx.ops.kernels.grouped_gemm import gfx950

    torch.manual_seed(456)
    n, k = 256, 512
    cpu_a = [torch.randn((m, k), dtype=torch.float16) for m in (256, 512, 256)]
    cpu_b = [torch.randn((n, k), dtype=torch.float16) for _ in cpu_a]
    group_a = [a.cuda() for a in cpu_a]
    group_b = [b.cuda().T for b in cpu_b]
    # Reuse the actual gfx950 builder's five device tables and outputs, with
    # no gfx1250 metadata builder, prefix sum, repacking, or host N argument.
    a_ptrs, b_ptrs, c_ptrs, sizes, lds, groups, _, outputs = gfx950._make_grouped_gemm_args(group_a, group_b)
    _gfx1250_grouped.grouped_gemm_tdm_list_kernel[(2, )](a_ptrs, b_ptrs, c_ptrs, sizes, lds, groups, K=k,
                                                         NUM_PROGRAMS=2, BLOCK_M=256, BLOCK_N=256, BLOCK_K=128,
                                                         GROUP_M=4, NUM_BUFFERS=2, L2_PREFETCH_DISTANCE=0,
                                                         C_STAGING_MODE=staging, CROSS_TILE_PREFETCH=cross,
                                                         XCD_REMAP_MODE=0, NUM_XCDS=8, XCD_CHUNK=2, num_warps=4,
                                                         waves_per_eu=1, enable_wmma_queuing=True)
    for output, a, b in zip(outputs, cpu_a, cpu_b):
        torch.testing.assert_close(output.cpu(), (a.float() @ b.float().T).half(), atol=1e-2, rtol=1e-2)


@pytest.mark.skipif(not is_hip_cdna5(), reason="Requires CDNA5")
@pytest.mark.parametrize("n", [1, 129, 256, 257])
@pytest.mark.parametrize("block_m,block_n,depth,staging,cross,k,prefetch", [
    (256, 256, 2, 0, False, 256, 0),
    (128, 128, 3, 0, False, 384, 0),
    (128, 128, 4, 0, False, 512, 0),
    (256, 256, 2, 0, True, 512, 0),
    (256, 256, 2, 1, True, 512, 0),
    (256, 256, 2, 1, True, 512, 2),
    (128, 128, 2, 0, False, 256, 0),
    (128, 256, 2, 1, True, 512, 0),
    (128, 256, 3, 0, False, 384, 0),
])
def test_grouped_gemm_list_unaligned_shapes(n, block_m, block_n, depth, staging, cross, k, prefetch):
    torch.manual_seed(654)
    # Include sub-tile groups, both sides of a tile boundary, persistent reuse,
    # and a gap longer than the cross-group lookahead window.
    ms = [0, 1, block_m - 1, 0, 0, 0, 0, block_m + 1, 2 * block_m + 1, 0]
    cpu_a = [torch.randn((m, k), dtype=torch.float16) for m in ms]
    cpu_b = [torch.randn((n, k), dtype=torch.float16) for _ in ms]
    group_a, group_b, outputs, storage = [], [], [], []
    for m, a, b in zip(ms, cpu_a, cpu_b):
        # Keep poison beyond each logical input extent while exercising
        # positioned descriptors at the final M/N tiles.
        a_backing = torch.full((m + block_m, k), float("nan"), dtype=torch.float16, device="cuda")
        b_backing = torch.full((n + block_n, k), float("nan"), dtype=torch.float16, device="cuda")
        a_backing[:m].copy_(a)
        b_backing[:n].copy_(b)
        group_a.append(a_backing[:m])
        group_b.append(b_backing[:n].T)
        c_backing = torch.full((8 + m * n + block_m * (n + block_n), ), -123, dtype=torch.float16, device="cuda")
        outputs.append(c_backing[8:8 + m * n].view(m, n))
        storage.append(c_backing)
    actual = _gfx1250_grouped.grouped_gemm_tdm_list(group_a, group_b, outputs, block_m=block_m, block_n=block_n,
                                                    tdm_pipeline_depth=depth, c_staging_mode=staging,
                                                    cross_tile_prefetch=cross, l2_prefetch_distance=prefetch,
                                                    num_programs=2)
    for m, a, b, out, backing in zip(ms, cpu_a, cpu_b, actual, storage):
        torch.testing.assert_close(out.cpu(), (a.float() @ b.float().T).half(), atol=1e-2, rtol=1e-2)
        guard = backing.cpu()
        assert (guard[:8] == -123).all()
        assert (guard[8 + m * n:] == -123).all()


@pytest.mark.parametrize("staging,cross,tdm_stores", [(0, False, 1), (0, True, 8), (1, True, 0)])
def test_grouped_gemm_list_tails_preserve_output_config(staging, cross, tdm_stores):
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    constants = dict(K=512, group_size=3, NUM_PROGRAMS=2, BLOCK_M=256, BLOCK_N=256, BLOCK_K=128, GROUP_M=4,
                     NUM_BUFFERS=2, L2_PREFETCH_DISTANCE=0, C_STAGING_MODE=staging, CROSS_TILE_PREFETCH=cross,
                     XCD_REMAP_MODE=0, NUM_XCDS=8, XCD_CHUNK=2, CLUSTER_SIZE=1, CLUSTER_MULTICAST=True,
                     ALLOW_MN_TAILS=True)
    signature = {
        k: v
        for k, v in _gfx1250_grouped._grouped_gemm_tdm_list_compile_signature().items()
        if k not in constants
    }
    source = ASTSource(_gfx1250_grouped.grouped_gemm_tdm_list_kernel, signature=signature, constexprs=constants,
                       attrs=_gfx1250_grouped._grouped_gemm_tdm_list_compile_attrs())
    compiled = triton.compile(source, target=GPUTarget("hip", "gfx1250", 32),
                              options=dict(num_warps=4, waves_per_eu=1, enable_wmma_queuing=True))
    asm = compiled.asm["amdgcn"]
    assert asm.count("tensor_store_from_lds") == tdm_stores
    assert ("global_store" in asm) == (tdm_stores == 0)
    assert compiled.metadata.global_scratch_size == 0


@pytest.mark.skipif(not is_hip_cdna5(), reason="Requires CDNA5")
@pytest.mark.parametrize("staging,cross", [(0, False), (0, True), (1, True)])
@pytest.mark.parametrize("tails", [False, True])
def test_grouped_gemm_list_device_metadata_updates(staging, cross, tails):
    torch.manual_seed(789)
    n, k, capacity = 257 if tails else 256, 512, 512
    # Force lookahead beyond its four-group window, including leading,
    # interior and trailing empty groups. M changes without replacing any
    # device table. Different strides also catch using the current group's
    # strides for a prefetched group's descriptors.
    shapes = [(0, 256, 0, 0, 0, 0, 512, 256, 0), (256, 0, 0, 0, 0, 256, 0, 0, 512)]
    if tails:
        shapes = [(0, 1, 0, 0, 0, 0, 257, 255, 0), (255, 0, 0, 0, 0, 1, 0, 0, 511)]
    groups = len(shapes[0])
    cpu_a, cpu_b, group_a, group_b, outputs = [], [], [], [], []
    strides = []
    for g in range(groups):
        lda, ldb, ldc = k + 8 * g, k + 16 * g, n + 8 * g
        a = torch.randn((capacity, lda), dtype=torch.float16)
        b = torch.randn((n, ldb), dtype=torch.float16)
        cpu_a.append(a[:, :k])
        cpu_b.append(b[:, :k])
        group_a.append(a.cuda())
        group_b.append(b.cuda())
        outputs.append(torch.empty((capacity, ldc), dtype=torch.float16, device="cuda"))
        strides.append((lda, ldb, ldc))
    ptrs = [
        torch.tensor([x.data_ptr()
                      for x in tensors], dtype=torch.int64, device="cuda")
        for tensors in (group_a, group_b, outputs)
    ]
    sizes = torch.tensor([[m, n, k] for m in shapes[0]], dtype=torch.int32, device="cuda")
    lds = torch.tensor(strides, dtype=torch.int32, device="cuda")

    def launch():
        return _gfx1250_grouped.grouped_gemm_tdm_list_kernel[(2, )](
            *ptrs, sizes, lds, groups, K=k, NUM_PROGRAMS=2, BLOCK_M=256, BLOCK_N=256, BLOCK_K=128, GROUP_M=4,
            NUM_BUFFERS=2, L2_PREFETCH_DISTANCE=0, C_STAGING_MODE=staging, CROSS_TILE_PREFETCH=cross, XCD_REMAP_MODE=0,
            NUM_XCDS=8, XCD_CHUNK=2, num_warps=4, waves_per_eu=1, enable_wmma_queuing=True)

    launch()  # Compile and initialize the launcher before checking allocations.
    torch.cuda.synchronize()
    for ms in shapes:
        sizes.copy_(torch.tensor([[m, n, k] for m in ms], dtype=torch.int32))
        for output in outputs:
            output.fill_(float("nan"))
        torch.cuda.synchronize()
        allocated = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        launch()
        torch.cuda.synchronize()
        assert torch.cuda.max_memory_allocated() == allocated
        for m, output, a, b in zip(ms, outputs, cpu_a, cpu_b):
            actual = output.cpu()
            expected = (a[:m].float() @ b.float().T).half()
            torch.testing.assert_close(actual[:m, :n], expected, atol=1e-2, rtol=1e-2)
            assert torch.isnan(actual[m:]).all()
            assert torch.isnan(actual[:m, n:]).all()


@pytest.mark.parametrize("dimension", ["N", "K"])
def test_grouped_gemm_list_rejects_ragged_nk(dimension):
    shapes = [(128, 256, 256), (256, 384 if dimension == "N" else 256, 384 if dimension == "K" else 256)]
    group_a = [torch.empty((m, k), dtype=torch.float16) for m, n, k in shapes]
    group_b = [torch.empty((n, k), dtype=torch.float16).T for m, n, k in shapes]
    with pytest.raises(ValueError, match="same N and K"):
        _gfx1250_grouped.grouped_gemm_tdm_list(group_a, group_b)


@pytest.mark.parametrize("config,k,match", [
    ({"TILE_MODE": 0}, 512, "unsupported.*config keys"),
    ({"HAS_K_TAIL": True}, 512, "unsupported.*config keys"),
    ({"BLOCK_SIZE_M": 64}, 512, "BLOCK_SIZE_M"),
    ({"BLOCK_SIZE_N": 192}, 512, "BLOCK_SIZE_N"),
    ({"BLOCK_SIZE_K": 64}, 512, "BLOCK_SIZE_K"),
    ({"num_warps": 8}, 512, "num_warps"),
    ({"waves_per_eu": 2}, 512, "waves_per_eu"),
    ({"CLUSTER_SIZE": 3}, 512, "CLUSTER_SIZE"),
    ({"NUM_BUFFERS": 1}, 512, "NUM_BUFFERS"),
    ({"NUM_BUFFERS": 3}, 512, "cross-tile prefetch requires depth 2"),
    ({"NUM_BUFFERS": 3, "C_STAGING_MODE": 1, "CROSS_TILE_PREFETCH": False}, 512, "full C buffer"),
    ({"BLOCK_SIZE_M": 128}, 512, "alias-C cross-tile"),
    ({"C_STAGING_MODE": 2}, 512, "C_STAGING_MODE"),
    ({"XCD_REMAP_MODE": 3}, 512, "XCD_REMAP_MODE"),
    ({"GROUP_SIZE_M": 0}, 512, "GROUP_SIZE_M"),
    ({"NUM_XCDS": 0}, 512, "NUM_XCDS"),
    ({"XCD_CHUNK": 0}, 512, "XCD_CHUNK"),
    ({"NUM_SM": 0}, 512, "NUM_SM"),
    ({"NUM_SM": 1.5}, 512, "NUM_SM must be an int"),
    ({"NUM_SM": True}, 512, "NUM_SM must be an int"),
    ({"CROSS_TILE_PREFETCH": 1}, 512, "must be a bool"),
    ({"L2_PREFETCH_DISTANCE": -1}, 512, "nonnegative"),
    ({"L2_PREFETCH_DISTANCE": 5}, 512, "number of K blocks"),
    ({"XCD_CHUNK": 1 << 30}, 512, "NUM_XCDS \\* XCD_CHUNK"),
    ({"GROUP_SIZE_M": 1 << 30}, 512, "GROUP_SIZE_M \\* number of N tiles"),
    ({"NUM_BUFFERS": 4, "CROSS_TILE_PREFETCH": False}, 512, "unsupported gfx1250 TDM schedule"),
    ({}, 264, "full K tiles"),
    ({}, 128, "fill the TDM pipeline"),
    ({}, 384, "even number of K blocks"),
    ([], 512, "config must be a dict"),
])
def test_grouped_gemm_interface_rejects_config(config, k, match, monkeypatch):
    a = torch.empty((1, k), dtype=torch.float16)
    b = torch.empty((257, k), dtype=torch.float16).T

    def no_allocation(*args, **kwargs):
        pytest.fail("invalid configuration reached device allocation")

    monkeypatch.setattr(torch, "empty", no_allocation)
    monkeypatch.setattr(torch, "tensor", no_allocation)
    with pytest.raises(ValueError, match=match):
        _gfx1250_grouped_ops._make_grouped_gemm_args([a], [b], config)


@pytest.mark.parametrize("condition,match", [
    ("ragged_n", "same N and K"),
    ("ragged_k", "same N and K"),
    ("dtype", "FP16"),
    ("row_major_b", "canonical strides"),
    ("padded_a", "canonical strides"),
    ("unaligned_a", "16-byte aligned"),
    ("grad", "forward-only"),
    ("empty_groups", "same nonzero length"),
    ("length", "same nonzero length"),
    ("rank", "rank-2"),
    ("non_tensor", "rank-2"),
    ("k_mismatch", "mismatched reduction"),
    ("empty_n", "positive"),
    ("cpu", "requires an AMD gfx1250"),
])
def test_grouped_gemm_interface_rejects_inputs(condition, match, monkeypatch):
    a = [torch.empty((1, 512), dtype=torch.float16) for _ in range(2)]
    b = [torch.empty((257, 512), dtype=torch.float16).T for _ in range(2)]
    if condition == "ragged_n":
        b[1] = torch.empty((256, 512), dtype=torch.float16).T
    elif condition == "ragged_k":
        a[1] = torch.empty((1, 256), dtype=torch.float16)
        b[1] = torch.empty((257, 256), dtype=torch.float16).T
    elif condition == "dtype":
        a[0] = a[0].float()
    elif condition == "row_major_b":
        b[0] = b[0].contiguous()
    elif condition == "padded_a":
        a[0] = torch.empty((1, 520), dtype=torch.float16)[:, :512]
    elif condition == "unaligned_a":
        a[0] = torch.empty(513, dtype=torch.float16)[1:].view(1, 512)
    elif condition == "grad":
        a[0].requires_grad_()
    elif condition == "empty_groups":
        a, b = [], []
    elif condition == "length":
        b.pop()
    elif condition == "rank":
        a[0] = a[0].view(-1)
    elif condition == "non_tensor":
        a[0] = None
    elif condition == "k_mismatch":
        b[0] = b[0][:-1]
    elif condition == "empty_n":
        b[0] = b[0][:, :0]

    def no_allocation(*args, **kwargs):
        pytest.fail("invalid input reached output/metadata allocation")

    monkeypatch.setattr(torch, "empty", no_allocation)
    monkeypatch.setattr(torch, "tensor", no_allocation)
    with pytest.raises(ValueError, match=match):
        _gfx1250_grouped_ops.grouped_gemm(a, b)


def test_grouped_gemm_interface_rejects_other_arch(monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setattr(torch.version, "hip", "test")
    monkeypatch.setattr(torch.cuda, "get_device_properties",
                        lambda device: SimpleNamespace(gcnArchName="gfx950:sramecc+"))
    with pytest.raises(ValueError, match="requires gfx1250; got gfx950"):
        _gfx1250_grouped_ops._require_grouped_gemm_gfx1250(torch.device("cuda"))


def test_grouped_gemm_interface_defaults_match_bench(monkeypatch):
    import sys
    from triton.language.extra.tlx.tutorials.amd_grouped_gemm_gfx1250 import bench

    checked = []

    def check_case(args, case, kernel_variant, index, total):
        cfg = _gfx1250_grouped_ops._grouped_gemm_interface_launch_config(
            _gfx1250_grouped_ops._grouped_gemm_interface_config(None, case.k), [case.m] * case.groups, case.n, case.k,
            256, auto_cluster=True)
        for key, value in dict(
                BLOCK_SIZE_M=args.block_m,
                BLOCK_SIZE_N=args.block_n,
                BLOCK_SIZE_K=args.block_k,
                GROUP_SIZE_M=args.group_m,
                NUM_BUFFERS=args.tdm_pipeline_depth,
                L2_PREFETCH_DISTANCE=args.l2_prefetch_distance,
                C_STAGING_MODE=int(args.dedicated_c_buffer),
                CROSS_TILE_PREFETCH=args.cross_tile_prefetch,
                XCD_REMAP_MODE=_gfx1250_grouped.XCD_REMAP_MODES[args.xcd_remap],
                NUM_XCDS=args.num_xcds,
                XCD_CHUNK=args.xcd_chunk,
                CLUSTER_SIZE=args.cluster_size,
                CLUSTER_MULTICAST=args.cluster_multicast,
        ).items():
            assert cfg[key] == value, (case, key)
        assert cfg["ALLOW_MN_TAILS"] is False
        assert cfg["NUM_SM"] == 256
        checked.append(case)
        return bench.BenchResult(case, kernel_variant, case.tensor_gib, 0, None, None)

    monkeypatch.setattr(sys, "argv", ["bench.py", "--dry-run"])
    monkeypatch.setattr(bench, "_run_case", check_case)
    monkeypatch.setattr(bench, "_print_summary", lambda results: None)
    assert bench.main() == 0
    assert len(checked) == 2 * len(bench.DEFAULT_CASES)


@pytest.mark.parametrize("ms,n,num_sm,config,expected", [
    ([2048, 2048], 1024, 16, {}, 16),
    ([2048, 2048], 512, 16, {}, 4),
    ([2048, 2048], 1024, 16, {"CLUSTER_SIZE": 16}, 16),
    ([2048, 2048], 1024, 16, {"CLUSTER_SIZE": 1}, 1),
    ([2048, 2048], 1024, 16, {"CLUSTER_SIZE": 2}, 2),
    ([2048, 2048], 1024, 16, {"CLUSTER_SIZE": 4}, 4),
    ([2048, 2048], 1024, 16, {"CROSS_TILE_PREFETCH": False}, 1),
    ([2048, 2048], 1024, 16, {"C_STAGING_MODE": 1}, 1),
    ([2048, 2048], 1024, 16, {"XCD_REMAP_MODE": 0}, 1),
    ([2048, 2048], 1024, 24, {}, 1),
    ([3072, 3072], 1024, 32, {}, 1),
    ([2048, 1024], 1024, 16, {}, 1),
    ([0, 2048], 1024, 16, {}, 1),
    ([0, 0], 1024, 16, {}, 1),
    ([257, 513], 257, 16, {}, 1),
    ([1024], 512, 32, {}, 1),
])
def test_grouped_gemm_interface_selects_cluster(ms, n, num_sm, config, expected):
    cfg = _gfx1250_grouped_ops._grouped_gemm_interface_launch_config(
        _gfx1250_grouped_ops._grouped_gemm_interface_config(config, 512), ms, n, 512, num_sm,
        auto_cluster="CLUSTER_SIZE" not in config)
    assert cfg["CLUSTER_SIZE"] == expected
    if expected == 1 and "CLUSTER_SIZE" not in config:
        explicit = dict(config, CLUSTER_SIZE=4)
        with pytest.raises(ValueError, match="clustering requires"):
            _gfx1250_grouped_ops._grouped_gemm_interface_launch_config(
                _gfx1250_grouped_ops._grouped_gemm_interface_config(explicit, 512), ms, n, 512, num_sm,
                auto_cluster=False)


@pytest.mark.skipif(not is_hip_cdna5(), reason="Requires CDNA5")
@pytest.mark.parametrize("cluster_size", [None, 4, 2, 1])
def test_grouped_gemm_interface_multicast_launch(cluster_size, monkeypatch):
    torch.manual_seed(1250)
    m, n, k = 2048, 1024, 256
    cpu_a = [torch.randn((m, k), dtype=torch.float16) for _ in range(2)]
    cpu_b = [torch.randn((n, k), dtype=torch.float16) for _ in range(2)]
    a, b = [x.cuda() for x in cpu_a], [x.cuda().T for x in cpu_b]
    config = {} if cluster_size is None else dict(CLUSTER_SIZE=cluster_size)
    # Pretend the device has 16 CUs so the 64 tiles give each program four:
    # cluster members then step through several tiles together, and NUM_SM does
    # not depend on the machine.
    monkeypatch.setattr(_gfx1250_grouped_ops, "_active_num_cus", lambda device: 16)
    *launch_args, outputs = _gfx1250_grouped_ops._make_grouped_gemm_args(a, b, config)
    assert launch_args[-1]["CLUSTER_SIZE"] == (16 if cluster_size is None else cluster_size)
    assert launch_args[-1]["NUM_SM"] == 16
    assert launch_args[-1]["ALLOW_MN_TAILS"] is False
    _gfx1250_grouped_ops._perf_fn(*launch_args)
    torch.cuda.synchronize()
    allocated = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    _gfx1250_grouped_ops._perf_fn(*launch_args)
    torch.cuda.synchronize()
    assert torch.cuda.max_memory_allocated() == allocated
    for out, x, w in zip(outputs, cpu_a, cpu_b):
        torch.testing.assert_close(out.cpu(), (x.float() @ w.float().T).half(), atol=1e-2, rtol=1e-2)


@pytest.mark.skipif(not is_hip_cdna5(), reason="Requires CDNA5")
@pytest.mark.parametrize("ms,n", [([0, 1, 255, 257], 257), ([256, 512], 256), ([0, 0], 1)])
def test_grouped_gemm_interface_list_api(ms, n):
    torch.manual_seed(1250)
    a = [torch.randn((m, 256), dtype=torch.float16) for m in ms]
    b = [torch.randn((n, 256), dtype=torch.float16) for _ in ms]
    outputs = _gfx1250_grouped_ops.grouped_gemm(tuple(x.cuda() for x in a), tuple(x.cuda().T for x in b))
    assert isinstance(outputs, list) and len(outputs) == len(ms)
    for out, x, w in zip(outputs, a, b):
        torch.testing.assert_close(out.cpu(), (x.float() @ w.float().T).half(), atol=1e-2, rtol=1e-2)


@pytest.mark.skipif(not is_hip_cdna5(), reason="Requires CDNA5")
@pytest.mark.parametrize("config,k", [
    ({}, 512),
    ({"CROSS_TILE_PREFETCH": False}, 384),
    ({"C_STAGING_MODE": 1}, 512),
    ({"BLOCK_SIZE_N": 128, "C_STAGING_MODE": 1}, 512),
    ({"BLOCK_SIZE_M": 128, "BLOCK_SIZE_N": 128, "NUM_BUFFERS": 3, "CROSS_TILE_PREFETCH": False}, 384),
])
def test_grouped_gemm_interface_prepared_launch(config, k, monkeypatch):
    torch.manual_seed(1250)
    ms, n = [1, 257], 257
    cpu_a = [torch.randn((m, k), dtype=torch.float16) for m in ms]
    cpu_b = [torch.randn((n, k), dtype=torch.float16) for _ in ms]
    a, b = [x.cuda() for x in cpu_a], [x.cuda().T for x in cpu_b]
    args = _gfx1250_grouped_ops._make_grouped_gemm_args(a, b, dict(config, NUM_SM=2))
    *launch_args, outputs = args
    assert len(args) == 8
    assert [tuple(t.shape) for t in args[:5]] == [(2, ), (2, ), (2, ), (6, ), (6, )]
    assert args[6]["NUM_SM"] == 2
    assert args[6]["CLUSTER_SIZE"] == 1
    assert args[6]["ALLOW_MN_TAILS"] is True
    assert args[0].cpu().tolist() == [x.data_ptr() for x in a]
    assert args[1].cpu().tolist() == [x.data_ptr() for x in b]
    _gfx1250_grouped_ops._perf_fn(*launch_args)
    torch.cuda.synchronize()

    def no_setup(*args, **kwargs):
        pytest.fail("prepared launch allocated tables/outputs or read device metadata")

    allocated = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    with monkeypatch.context() as patch:
        for name in ("empty", "empty_like", "tensor"):
            patch.setattr(torch, name, no_setup)
        for name in ("cpu", "item", "tolist"):
            patch.setattr(torch.Tensor, name, no_setup)
        _gfx1250_grouped_ops._perf_fn(*launch_args)
        torch.cuda.synchronize()
    assert torch.cuda.max_memory_allocated() == allocated
    for out, x, w in zip(outputs, cpu_a, cpu_b):
        torch.testing.assert_close(out.cpu(), (x.float() @ w.float().T).half(), atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize("condition,match", [
    ("dtype", "metadata table 0"),
    ("shape", "metadata table 3"),
    ("strides", "metadata table 4"),
    ("count", "positive int32 group count"),
    ("config", "cfg must include"),
    ("tail_flag", "ALLOW_MN_TAILS must be a bool"),
    ("cluster_tails", "clustered launches require ALLOW_MN_TAILS=False"),
    ("cluster_grid", "positive and divisible by 16"),
    ("device", "requires an AMD gfx1250"),
])
def test_grouped_gemm_interface_rejects_metadata(condition, match):
    tables = [torch.empty(2, dtype=torch.int64) for _ in range(3)]
    tables += [torch.empty(6, dtype=torch.int32) for _ in range(2)]
    g, cfg = 2, dict(K=512, NUM_SM=2, ALLOW_MN_TAILS=True, CLUSTER_SIZE=1)
    if condition == "dtype":
        tables[0] = tables[0].int()
    elif condition == "shape":
        tables[3] = tables[3][:-1]
    elif condition == "strides":
        tables[4] = torch.empty(12, dtype=torch.int32)[::2]
    elif condition == "count":
        g = 0
    elif condition == "config":
        cfg = {}
    elif condition == "tail_flag":
        cfg["ALLOW_MN_TAILS"] = 1
    elif condition == "cluster_tails":
        cfg.update(CLUSTER_SIZE=4, NUM_SM=16)
    elif condition == "cluster_grid":
        cfg.update(CLUSTER_SIZE=4, ALLOW_MN_TAILS=False)
    with pytest.raises(ValueError, match=match):
        _gfx1250_grouped_ops._perf_fn(*tables, g, cfg)


@pytest.mark.parametrize("m,n,k,match", [
    (128, 256, 264, "full K tiles"),
    (128, 256, 128, "fill the TDM pipeline"),
])
def test_grouped_gemm_list_rejects_unsupported_tiles(m, n, k, match):
    a = torch.empty((m, k), dtype=torch.float16)
    b = torch.empty((n, k), dtype=torch.float16).T
    with pytest.raises(ValueError, match=match):
        _gfx1250_grouped.grouped_gemm_tdm_list([a], [b], num_programs=2)


def test_grouped_gemm_list_rejects_clustered_tails():
    a = torch.empty((257, 256), dtype=torch.float16)
    b = torch.empty((257, 256), dtype=torch.float16).T
    with pytest.raises(ValueError, match="tails require cluster_size=1"):
        _gfx1250_grouped.grouped_gemm_tdm_list([a], [b], block_m=256, block_n=256, num_programs=2, c_staging_mode=0,
                                               cross_tile_prefetch=True, cluster_size=2)


def test_grouped_gemm_list_tail_config_selection():
    cfg = _gfx1250_grouped._pick_grouped_gemm_config([1, 257], 257, 512, 2, allow_mn_tails=True)
    assert cfg["block_k"] == 128
    with pytest.raises(ValueError, match="no validated"):
        _gfx1250_grouped._pick_grouped_gemm_config([1, 257], 257, 512, 2)


@pytest.mark.parametrize("condition", ["row_major_b", "padded_a", "unaligned_a", "empty_k"])
def test_grouped_gemm_list_rejects_layout(condition):
    a = torch.empty((128, 256), dtype=torch.float16)
    b = torch.empty((256, 256), dtype=torch.float16).T
    match = "canonical strides"
    if condition == "row_major_b":
        b = b.T
    elif condition == "padded_a":
        a = torch.empty((128, 264), dtype=torch.float16)[:, :256]
    elif condition == "unaligned_a":
        a = torch.empty(128 * 256 + 1, dtype=torch.float16)[1:].view(128, 256)
        match = "16-byte aligned"
    else:
        a = a[:, :0]
        b = b[:0]
        match = "positive"
    with pytest.raises(ValueError, match=match):
        _gfx1250_grouped.grouped_gemm_tdm_list([a], [b])


@pytest.mark.skipif(not is_hip_cdna5(), reason="Requires CDNA5")
@pytest.mark.parametrize("block_m,staging,cross", [(128, 0, False), (256, 0, True), (256, 1, True)])
@pytest.mark.parametrize("m_tiles", [[0, 1, 0, 0, 0, 0, 2, 0], [0, 0, 0]])
def test_grouped_gemm_list_empty_m(block_m, staging, cross, m_tiles):
    torch.manual_seed(123)
    n, k = 512, 512
    cpu_a = [torch.randn((tiles * block_m, k), dtype=torch.float16) for tiles in m_tiles]
    cpu_b = [torch.randn((n, k), dtype=torch.float16) for _ in m_tiles]
    outputs = _gfx1250_grouped.grouped_gemm_tdm_list(
        [a.cuda() for a in cpu_a],
        [b.cuda().T for b in cpu_b],
        block_m=block_m,
        block_n=256,
        num_programs=2,
        c_staging_mode=staging,
        cross_tile_prefetch=cross,
    )
    assert len(outputs) == len(m_tiles)
    for out, a, b in zip(outputs, cpu_a, cpu_b):
        expected = (a.float() @ b.float().T).half()
        torch.testing.assert_close(out.cpu(), expected, atol=1e-2, rtol=1e-2)


@triton.jit
def _tdm_multicast_skew_kernel(a_ptr, b_ptr, out_ptr, CLUSTER_SIZE: tl.constexpr, BEFORE_LOAD: tl.constexpr,
                               ITERS: tl.constexpr):
    pid = tl.program_id(0)
    rank = tlx.cluster_cta_rank()
    a_desc = tl.make_tensor_descriptor(a_ptr, [ITERS * 32, 32], [32, 1], [32, 32])
    b_desc = tl.make_tensor_descriptor(b_ptr, [ITERS * 32, 32], [32, 1], [32, 32])
    a_buf = tlx.local_alloc((32, 32), tl.int32, 1)
    b_buf = tlx.local_alloc((32, 32), tl.int32, 1)
    a_view, b_view = tlx.local_view(a_buf, 0), tlx.local_view(b_buf, 0)
    mask: tl.constexpr = (1 << CLUSTER_SIZE) - 1
    offsets = tl.arange(0, 32)[:, None] * 32 + tl.arange(0, 32)[None, :]
    for i in range(ITERS):
        # Delay one CTA either before requesting, or while its LDS slot is live.
        # Peers can advance several iterations, including reusing the same slot.
        if BEFORE_LOAD and rank == 1:
            tl.inline_asm_elementwise(".rept 4\ns_sleep 15\n.endr\ns_mov_b32 $0, 0", constraints="=s", args=[],
                                      dtype=tl.int32, is_pure=False, pack=1)
        ad = tlx.update_tensor_descriptor(a_desc, add_offsets=[i * 32, 0])
        bd = tlx.update_tensor_descriptor(b_desc, add_offsets=[i * 32, 0])
        tlx.async_amd_descriptor_load_fused([(ad, a_view, 5), (bd, b_view, 10)], multicast_masks=[mask, mask])
        tlx.async_amd_descriptor_wait(0)
        if not BEFORE_LOAD and rank == 1:
            tl.inline_asm_elementwise(".rept 4\ns_sleep 15\n.endr\ns_mov_b32 $0, 0", constraints="=s", args=[],
                                      dtype=tl.int32, is_pure=False, pack=1)
        tlx.workgroup_barrier()
        value = tlx.local_load(a_view) + tlx.local_load(b_view)
        tl.store(out_ptr + (pid * ITERS + i) * 1024 + offsets, value)


@pytest.mark.skipif(not is_hip_cdna5(), reason="Requires CDNA5 hardware")
@pytest.mark.parametrize("cluster_size", [2, 4])
@pytest.mark.parametrize("before_load", [False, True])
def test_tdm_multicast_skew_without_cluster_barriers(device, cluster_size, before_load):
    iters = 8
    a_cpu = torch.arange(iters * 1024, dtype=torch.int32).reshape(iters * 32, 32)
    b_cpu = a_cpu * 7 + 11
    a, b = a_cpu.to(device), b_cpu.to(device)
    out = torch.empty((cluster_size, iters * 32, 32), device=device, dtype=torch.int32)
    compiled = _tdm_multicast_skew_kernel[(cluster_size, )](a, b, out, cluster_size, before_load, iters, num_warps=4,
                                                            ctas_per_cga=(cluster_size, 1, 1))
    assert "amdg.cluster_barrier" not in compiled.asm["ttgir"]
    torch.testing.assert_close(out.cpu(), (a_cpu + b_cpu).expand(cluster_size, -1, -1), atol=0, rtol=0)


@triton.jit
def _partitioned_tdm_reshape_kernel(x_ptr, output_ptr, ROWS: tl.constexpr, K: tl.constexpr, R: tl.constexpr,
                                    GROUP_MAJOR: tl.constexpr):
    G: tl.constexpr = ROWS // R
    if GROUP_MAJOR:
        # [G, R, K] with R rows per group split into two pieces along dim 1.
        # One TDM load fills each partition; read it back as a flat view.
        piece: tl.constexpr = tlx.padded_shared_layout_encoding.with_identity_for([[K, 8]], [G, R // 2, K], [2, 1, 0])
        layout: tl.constexpr = tlx.partitioned_shared_layout_encoding(2, 1, 1, piece)
        desc = tl.make_tensor_descriptor(x_ptr, [G, R, K], [R * K, K, 1], [G, R, K])
        buf = tlx.local_alloc((G, R, K), tl.float16, 1, layout=layout)
        view = tlx.local_view(buf, 0)
        tlx.async_amd_descriptor_load(desc, view, [0, 0, 0])
        tlx.async_amd_descriptor_wait(pendings=0)
        flat = tlx.local_reshape(view, [ROWS, K])
        x = tlx.local_load(flat)
        offsets = tl.arange(0, ROWS)[:, None] * K + tl.arange(0, K)[None, :]
        tl.store(output_ptr + offsets, x)
    else:
        # [ROWS, K] with G groups of two R / 2-row pieces along dim 0; read it
        # back through the unfolded [G, R, K] view.
        piece: tl.constexpr = tlx.padded_shared_layout_encoding.with_identity_for([[K, 8]], [R // 2, K], [1, 0])
        layout: tl.constexpr = tlx.partitioned_shared_layout_encoding(2, G, 0, piece)
        desc = tl.make_tensor_descriptor(x_ptr, [ROWS, K], [K, 1], [ROWS, K])
        buf = tlx.local_alloc((ROWS, K), tl.float16, 1, layout=layout)
        view = tlx.local_view(buf, 0)
        tlx.async_amd_descriptor_load(desc, view, [0, 0])
        tlx.async_amd_descriptor_wait(pendings=0)
        grouped = tlx.local_reshape(view, [G, R, K])
        x = tlx.local_load(grouped)
        offsets = (tl.arange(0, G)[:, None, None] * (R * K) + tl.arange(0, R)[None, :, None] * K +
                   tl.arange(0, K)[None, None, :])
        tl.store(output_ptr + offsets, x)


@pytest.mark.skipif(not is_hip_cdna5(), reason="Requires CDNA5 hardware")
@pytest.mark.parametrize("group_major", [True, False])
@pytest.mark.parametrize("ROWS, R", [(256, 128), (256, 64)])
@pytest.mark.parametrize("num_warps", [2, 4, 8])
def test_partitioned_tdm_load_reshape_gfx1250(device, group_major, ROWS, R, num_warps):
    """TDM fills a partitioned buffer that is read back through a reshaped view.

    With more warps than pieces, the extra warps of a group-major load must
    split the groups rather than the pieces, so each warp's tile stays
    contiguous in its partition.
    """
    K = 64
    x = torch.randn(ROWS, K, dtype=torch.float16, device=device)
    output = torch.empty_like(x)
    _partitioned_tdm_reshape_kernel[(1, )](x, output, ROWS=ROWS, K=K, R=R, GROUP_MAJOR=group_major, num_warps=num_warps)
    torch.testing.assert_close(x, output, atol=0, rtol=0)


@triton.constexpr_function
def _tdm_partitioned_view_layout(partition_dim):
    shape = [64, 128] if partition_dim == 0 else [128, 64]
    inner = tlx.padded_shared_layout_encoding.with_identity_for([(128, 8)], shape)
    return tlx.partitioned_shared_layout_encoding(2, 1, partition_dim, inner)


@triton.jit
def _tdm_partitioned_views_kernel(input_ptr, output_ptr, PARTITION_DIM: tl.constexpr, VIEW: tl.constexpr,
                                  FUSED: tl.constexpr):
    encoding: tl.constexpr = _tdm_partitioned_view_layout(PARTITION_DIM)
    a_buffers = tlx.local_alloc((128, 128), tl.bfloat16, 2, layout=encoding)
    b_buffers = tlx.local_alloc((128, 128), tl.bfloat16, 2, layout=encoding)
    a_desc = tl.make_tensor_descriptor(input_ptr, [256, 128], [128, 1], [128, 128])
    b_desc = tl.make_tensor_descriptor(input_ptr + 256 * 128, [256, 128], [128, 1], [128, 128])
    SIZE: tl.constexpr = 64 if VIEW == 'slice' or VIEW == 'dynamic' else 128
    for stage in tl.static_range(2):
        a = tlx.local_view(a_buffers, stage)
        b = tlx.local_view(b_buffers, stage)
        if FUSED:
            ad = tlx.update_tensor_descriptor(a_desc, add_offsets=[stage * 128, 0])
            bd = tlx.update_tensor_descriptor(b_desc, add_offsets=[stage * 128, 0])
            token = tlx.async_amd_descriptor_load_fused([(ad, a, 3), (bd, b, 12)])
            tlx.async_amd_descriptor_wait(tokens=[token])
        else:
            tlx.async_amd_descriptor_load(a_desc, a, [stage * 128, 0])
            tlx.async_amd_descriptor_load(b_desc, b, [stage * 128, 0])
            tlx.async_amd_descriptor_wait(0)
        if VIEW == 'transpose':
            a = tlx.local_trans(a)
            b = tlx.local_trans(b)
        elif VIEW == 'slice':
            a = tlx.local_slice(a, [64, 64], [64, 64])
            b = tlx.local_slice(b, [64, 64], [64, 64])
        elif VIEW == 'dynamic':
            # The host initializes this element to 64, but the compiler must
            # select the physical partition using its runtime value.
            offset = tl.load(input_ptr).to(tl.int32) & 0x40
            a = tlx.local_slice(a, [offset, offset], [64, 64])
            b = tlx.local_slice(b, [offset, offset], [64, 64])
        offsets = tl.arange(0, SIZE)[:, None] * SIZE + tl.arange(0, SIZE)[None, :]
        tl.store(output_ptr + (stage * 2) * SIZE * SIZE + offsets, tlx.local_load(a))
        tl.store(output_ptr + (stage * 2 + 1) * SIZE * SIZE + offsets, tlx.local_load(b))


@pytest.mark.skipif(not is_hip_cdna5(), reason='Requires CDNA5')
@pytest.mark.parametrize('partition_dim', [0, 1])
@pytest.mark.parametrize('view', ['full', 'transpose', 'slice', 'dynamic'])
@pytest.mark.parametrize('fused', [False, True])
def test_tdm_partitioned_views_correctness(partition_dim, view, fused):
    torch.manual_seed(1250)
    source = torch.randn((512, 128), dtype=torch.bfloat16, device='cuda')
    if view == 'dynamic':
        source[0, 0] = 64
    size = 64 if view in ('slice', 'dynamic') else 128
    output = torch.empty((4, size, size), dtype=source.dtype, device='cuda')
    kernel = _tdm_partitioned_views_kernel.warmup(source, output, partition_dim, view, fused, grid=(1, ), num_warps=4)
    assert kernel.metadata.shared <= 327680
    import re
    assert int(re.search(r'\.private_segment_fixed_size:\s*(\d+)', kernel.asm['amdgcn'])[1]) == 0
    _tdm_partitioned_views_kernel[(1, )](source, output, partition_dim, view, fused, num_warps=4)
    expected = torch.stack((source[:128], source[256:384], source[128:256], source[384:512]))
    if view == 'transpose':
        expected = expected.transpose(-1, -2)
    elif view in ('slice', 'dynamic'):
        expected = expected[:, 64:, 64:]
    torch.testing.assert_close(output, expected, atol=0, rtol=0)
    assert '#ttg.partitioned_shared' in kernel.asm['ttgir']


@pytest.mark.parametrize('partitions,groups,dimension,message', [
    (3, 1, 0, 'num_partitions'),
    (2, 0, 0, 'num_groups'),
    (2, 3, 0, 'num_groups'),
    (2, 1, -1, 'partition_dim'),
])
def test_partitioned_shared_invalid_parameters(partitions, groups, dimension, message):
    inner = tlx.padded_shared_layout_encoding.with_identity_for([(128, 8)], [64, 128])
    with pytest.raises(ValueError, match=message):
        tlx.partitioned_shared_layout_encoding(partitions, groups, dimension, inner)


def test_partitioned_shared_permute_preserves_bases():
    inner = tlx.padded_shared_layout_encoding.with_bases([(8, 2)], [[1, 0], [0, 1], [2, 0], [0, 2]], [4, 4])
    original = tlx.partitioned_shared_layout_encoding(2, 1, 0, inner)
    transposed = original.make_permute([1, 0])
    assert transposed.partition_dim == 1
    assert transposed.partition_layout.offset_bases == [[0, 1], [1, 0], [0, 2], [2, 0]]
    assert transposed.make_permute([1, 0]).partition_layout.offset_bases == inner.offset_bases


@pytest.mark.skipif(not is_hip_cdna5(), reason="Requires CDNA5")
@pytest.mark.parametrize(
    "overrides",
    [dict(block_m=64),
     dict(cache_score_k=False),
     dict(q_splits=2),
     dict(reuse_q=False),
     dict(spread_dq=True)])
@pytest.mark.parametrize("bridge_regions", [3, 4])
def test_attention_backward_early_q_invalid_config(overrides, bridge_regions):
    import dataclasses
    from triton.tlx.ops.kernels.flash_attn import gfx1250_bwd

    q = torch.empty((1, 4, 256, 128), dtype=torch.bfloat16, device="cuda")
    lse = torch.empty((1, 4, 256), dtype=torch.float32, device="cuda")
    config = gfx1250_bwd.BackwardConfig(block_m=32, block_n=256, fragmented=True, ordered=True, async_stats=True,
                                        pingpong=True, reuse_q=True, cache_score_k=True, bridge_regions=bridge_regions)
    config = dataclasses.replace(config, **overrides)
    with pytest.raises(ValueError, match="early Q read requires"):
        gfx1250_bwd.fa_backward(q, q, q, q, q, lse, config=config)


def _attention_backward_policies():
    import itertools

    # The original transport, staging and scheduling controls.
    controls = [
        (2, False, True, 32, 128, 2, None),
        (4, False, True, 32, 128, 2, None),
        (4, True, True, 32, 128, 2, None),
        (8, True, True, 32, 128, 2, None),
        (4, True, False, 32, 128, 2, None),
        (8, True, True, 64, 256, 2, None),
        (8, True, True, 64, 256, 3, None),
        (8, True, True, 32, 128, 4, None),
        (8, True, True, 64, 256, 2, 0),
        (8, True, True, 64, 256, 2, 4086),
    ]
    rows = [row + (1, False, False, 0, False, False, False, False) for row in controls]
    for bn, splits, packed in itertools.product((128, 256), (1, 2, 3), (False, True)):
        rows.append((8, True, True, 64, bn, 2, None, splits, packed, True, 0, False, False, False, False))
    for splits in (1, 3):
        rows.append((4, True, False, 32, 128, 2, None, splits, True, True, 0, False, False, False, False))
    for splits in (2, 3):
        rows.append((8, True, True, 32, 256, 2, None, splits, True, True, 64, False, False, False, False))
    for bm, bn, splits, packed in itertools.product((32, 64), (128, 256), (1, 3), (False, True)):
        rows.append((8, True, True, bm, bn, 2, None, splits, packed, True, 0, True, False, False, False))
    for splits in (2, 4):
        rows.append((8, True, True, 64, 256, 2, None, splits, True, True, 0, True, False, False, False))
    for bn, splits, packed in itertools.product((128, 256), (1, 3), (False, True)):
        rows.append((4, True, True, 32, bn, 2, None, splits, packed, True, 0, False, False, False, False))
    for bm, splits in itertools.product((32, 64), (2, 3)):
        rows.append((8, True, True, bm, 256, 2, None, splits, False, True, 0, True, True, False, False))
    for packed in (True, False):
        rows.append((8, True, True, 64, 256, 2, None, 3, packed, True, 0, True, not packed, True, False))
    # Measured MHA schedule, with and without preprocessing the log2 LSE.
    for packed, log2_lse in itertools.product((True, False), (False, True)):
        rows.append((8, True, True, 32, 256, 2, None, 1, packed, True, 0, True, False, log2_lse, True))
    rows = [row + (False, False, 0, 0) for row in rows]
    # LDS partitions, front/bridge regions and grid order, alone and as selected.
    for packed in (True, False):
        gqa = (8, True, True, 64, 256, 2, None, 3, packed, True, 0, True, not packed, False, False)
        mha = (8, True, True, 32, 256, 2, None, 1, packed, True, 0, True, False, False, True)
        rows.append(gqa + (False, True, 0, 0))
        rows.append(gqa + (False, False, 1, 0))
        rows.append(gqa + (False, False, 0, 1))
        rows.append(gqa + (True, False, 0, 0))
        rows.append(gqa + (False, True, 1, 0))
        rows.append(gqa + (True, True, 2, 2))
        rows.append(mha + (False, True, 0, 0))
        rows.append(mha + (False, True, 0, 3))
        rows.append(mha + (False, True, 0, 4))
        rows.append(mha[:14] + (False, ) + (False, True, 1, 0))
    return rows


@pytest.mark.skipif(not is_hip_cdna5(), reason="Requires CDNA5")
@pytest.mark.parametrize(
    "num_warps,use_tdm,delayed,bm,bn,stages,fence_mask,q_splits,packed_dq,full_policy,outer_m,pingpong,spread_dq,log2_lse,cache_score_k,tile_major,partition_lds,front_regions,bridge_regions",
    _attention_backward_policies())
@pytest.mark.parametrize("batch,hq,hk,n", [(1, 1, 1, 256), (2, 6, 2, 512), (1, 4, 4, 512)])
def test_attention_backward_delayed_gqa(num_warps, use_tdm, delayed, bm, bn, stages, fence_mask, batch, hq, hk, n,
                                        q_splits, packed_dq, full_policy, outer_m, pingpong, spread_dq, log2_lse,
                                        cache_score_k, tile_major, partition_lds, front_regions, bridge_regions):
    from triton.tlx.ops.kernels.flash_attn.gfx1250_bwd import BackwardConfig, allocate_workspace, fa_backward

    torch.manual_seed(2709)
    q = torch.randn((batch, hq, n, 128), device="cuda", dtype=torch.bfloat16)
    k = torch.randn((batch, hk, n, 128), device="cuda", dtype=torch.bfloat16)
    v = torch.randn_like(k)
    dout = torch.randn_like(q)
    qr, kr, vr = [t.float().requires_grad_() for t in (q, k, v)]
    scores = qr @ kr.repeat_interleave(hq // hk, dim=1).transpose(-1, -2) * 128**-0.5
    out = scores.softmax(-1) @ vr.repeat_interleave(hq // hk, dim=1)
    expected = torch.autograd.grad(out, (qr, kr, vr), dout.float())
    lse = scores.detach().logsumexp(-1)
    # Immediate four-wave controls need the same spill-free allocation as delayed ones.
    wide_registers = full_policy and num_warps == 4
    config = BackwardConfig(block_m=bm, block_n=bn, num_warps=num_warps, use_tdm=use_tdm, delayed=delayed,
                            stages=stages, fragment_fences=fence_mask is not None, fragment_fence_mask=fence_mask or 0,
                            q_splits=q_splits, packed_dq=packed_dq, fragmented=full_policy, ordered=full_policy,
                            async_stats=full_policy and use_tdm, rematerialize=full_policy and not wide_registers,
                            regalloc=full_policy and not pingpong, waves_per_eu=1 if wide_registers else 0,
                            outer_m=outer_m, reuse_q=full_policy, pingpong=pingpong, spread_dq=spread_dq,
                            log2_lse=log2_lse, cache_score_k=cache_score_k, tile_major=tile_major,
                            partition_lds=partition_lds, front_regions=front_regions, bridge_regions=bridge_regions)
    if pingpong and bm == 64 and bn == 256 and q_splits == 1:
        with pytest.raises(ValueError, match="requires at least two Q splits"):
            fa_backward(q, k, v, out.detach().bfloat16(), dout, lse, config=config)
        return
    if pingpong and (hq // hk) * n // bm // q_splits < 2:
        with pytest.raises(ValueError, match="at least two steps per Q split"):
            fa_backward(q, k, v, out.detach().bfloat16(), dout, lse, config=config)
        return
    workspace = allocate_workspace(q, k, config=config)
    assert len(workspace) == (7 if q_splits > 1 else 5) + int(log2_lse)
    if q_splits > 1:
        assert all(value.dtype == torch.float32 and value.shape == k.shape for value in workspace[5:7])
    for _ in range(2):
        actual = fa_backward(q, k, v, out.detach().bfloat16(), dout, lse, config=config, workspace=workspace)
        if log2_lse:
            torch.testing.assert_close(workspace[-1], lse * 1.4426950408889634, rtol=0, atol=0)
        for name, value, ref in zip(("dq", "dk", "dv"), actual, expected):
            assert torch.isfinite(value).all()
            nrmse = ((value.float() - ref).square().mean() / ref.square().mean()).sqrt()
            assert nrmse < 0.008, (name, nrmse.item())


@pytest.mark.skipif(not is_hip_cdna5(), reason="Requires CDNA5")
@pytest.mark.parametrize("packed_dq", [False, True])
@pytest.mark.parametrize("shape", [(1, 4, 4, 512), (4, 16, 16, 1024), (2, 16, 16, 2048), (1, 16, 16, 4096),
                                   (1, 8, 2, 1024), (2, 6, 2, 512), (1, 64, 8, 2048), (1, 4, 4, 8192), (1, 8, 2, 8192),
                                   (1, 4, 4, 16384)])
def test_attention_backward_cluster_correctness(shape, packed_dq, monkeypatch):
    import dataclasses
    from triton.tlx.ops.kernels.flash_attn.gfx1250_bwd import _select_config_base as select_config, allocate_workspace, fa_backward

    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)
    torch.manual_seed(2709)
    b, hq, hk, n = shape
    q, dout = [torch.randn((b, hq, n, 128), device="cuda", dtype=torch.bfloat16) for _ in range(2)]
    k, v = [torch.randn((b, hk, n, 128), device="cuda", dtype=torch.bfloat16) for _ in range(2)]
    qr, kr, vr = [t.float().requires_grad_() for t in (q, k, v)]
    scores = qr @ kr.repeat_interleave(hq // hk, 1).transpose(-1, -2) * 128**-0.5
    out = scores.softmax(-1) @ vr.repeat_interleave(hq // hk, 1)
    expected = torch.autograd.grad(out, (qr, kr, vr), dout.float())
    case = (q, k, v, out.detach().bfloat16(), dout, scores.detach().logsumexp(-1))
    # GQA keeps its Q-split policy; uneven splits share one cluster per split.
    policy = select_config(n, b, hq, hk, num_cus=192, packed_dq=packed_dq) if hq > hk else select_config(
        1024, 16, 16, 16, num_cus=192, packed_dq=packed_dq)
    config = dataclasses.replace(policy, tile_major=True, cluster_dq=True)
    base_config = dataclasses.replace(config, cluster_dq=False)
    old_workspace = allocate_workspace(q, k, config=base_config)
    workspace = allocate_workspace(q, k, config=config)

    def nrmse(value, ref):
        return ((value.float() - ref.float()).square().mean() / ref.float().square().mean()).sqrt().item()

    production = []
    for call in range(5):
        value = fa_backward(*case, config=base_config, workspace=old_workspace)
        if call == 0:
            production_kv = (value[1].clone(), value[2].clone())
        production.append(value[0].clone())
    production_noise = max(nrmse(value, production[0]) for value in production[1:])
    bound = 2 * production_noise + 1e-3 if packed_dq else 1e-4
    for call in range(5):
        workspace[1].fill_(float("nan"))
        actual = fa_backward(*case, config=config, workspace=workspace)
        if call < 3:
            for value, ref in zip(actual, expected):
                assert torch.isfinite(value).all()
                assert nrmse(value, ref) < 0.012
        assert nrmse(actual[0], production[0]) <= bound
        assert all(nrmse(value, ref) <= 1e-4 for value, ref in zip(actual[1:], production_kv))


@pytest.mark.skipif(not is_hip_cdna5(), reason="Requires CDNA5")
def test_attention_backward_cluster_workspace_validation():
    import dataclasses
    from triton.tlx.ops.kernels.flash_attn.gfx1250_bwd import _select_config_base as select_config, allocate_workspace, fa_backward

    q = torch.empty((1, 4, 8192, 128), device="cuda", dtype=torch.bfloat16)
    lse = torch.empty(q.shape[:-1], device="cuda", dtype=torch.float32)
    config = dataclasses.replace(select_config(1024, 16, 16, 16, num_cus=192), tile_major=True, cluster_dq=True)
    workspace = allocate_workspace(q, q, config=config)
    assert workspace[1].shape == (2, ) + q.shape
    wrong = (workspace[0], torch.empty_like(q), *workspace[2:])
    with pytest.raises(ValueError, match="invalid backward workspace"):
        fa_backward(q, q, q, q, q, lse, config=config, workspace=wrong)


@pytest.mark.skipif(not is_hip_cdna5(), reason="Requires CDNA5")
@pytest.mark.parametrize("slices", [2, 4])
@pytest.mark.parametrize("packed", [False, True])
def test_attention_backward_convert_slices(slices, packed):
    from triton.tlx.ops.kernels.flash_attn.gfx1250_bwd import _convert_outputs

    size = 2 * 64 * 128
    dtype = torch.bfloat16 if packed else torch.float32
    source = torch.randint(-128, 128, (slices, size), device="cuda").to(dtype) / 16
    offsets = torch.arange(size, device="cuda", dtype=torch.int64)
    shuffled = (offsets & ~(1024 | 16)) | ((offsets & 1024) >> 6) | ((offsets & 16) << 6)
    if packed:
        shuffled = ((offsets & ~(15 | 16 | 32 | 128 | 1024)) | ((offsets & 15) << 1)
                    | ((offsets & 16) << 6) | ((offsets & 32) << 2) | ((offsets & 128) >> 7)
                    | ((offsets & 1024) >> 5))
    expected = source[:, shuffled].sum(0, dtype=torch.float32).bfloat16()
    result = torch.empty((size, ), device="cuda", dtype=torch.bfloat16)
    _convert_outputs[(triton.cdiv(size, 4096), )](source, result, result, result, result, result, size, 0, 1.0, 4096,
                                                  PACKED=packed, DQ_SLICES=slices, num_warps=4)
    torch.testing.assert_close(result, expected, rtol=0, atol=0)


@pytest.mark.skipif(not is_hip_cdna5(), reason="Requires CDNA5")
@pytest.mark.parametrize("slices", [1, 2, 4])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("block_m", [64, 128, 256])
def test_attention_backward_zero_dq_slices_tail(slices, dtype, block_m):
    from triton.tlx.ops.kernels.flash_attn.gfx950_bwd import _run_bwd_zero_dq

    batch_heads, n_ctx, head_dim = 6, 70, 128
    elements = slices * batch_heads * n_ctx * head_dim
    storage = torch.full((elements + 128, ), -123.0, device="cuda", dtype=dtype)
    dq_acc = storage[:elements].view(slices, batch_heads, n_ctx, head_dim)
    dq_acc.fill_(float("nan"))
    _run_bwd_zero_dq(dq_acc, batch_heads, n_ctx, head_dim, block_m=block_m, dq_slices=slices)
    torch.testing.assert_close(dq_acc, torch.zeros_like(dq_acc), atol=0, rtol=0)
    torch.testing.assert_close(storage[elements:], torch.full_like(storage[elements:], -123.0), atol=0, rtol=0)


@pytest.mark.skipif(not is_hip_cdna5(), reason="Requires CDNA5")
def test_attention_backward_split_preprocess_order(monkeypatch):
    from triton.tlx.ops.kernels.flash_attn import gfx1250_bwd as backward

    q = torch.empty((1, 4, 512, 128), device="cuda", dtype=torch.bfloat16)
    lse = torch.empty(q.shape[:-1], device="cuda", dtype=torch.float32)
    config = backward.select_config(512, 1, 4, 4, num_cus=192, packed_dq=False)
    assert config.q_splits > 1  # covers the dK/dV partial zeroing
    workspace = backward.allocate_workspace(q, q, config=config)
    calls = []

    def stats(*args, **kwargs):
        assert len(args) == 3 and "dq_acc" not in kwargs
        assert args[2] is workspace[0]
        calls.append("stats")

    def zero(dq_acc, batch_heads, n_ctx, head_dim, **kwargs):
        assert dq_acc is workspace[1]
        assert (batch_heads, n_ctx, head_dim) == (4, 512, 128)
        partials = workspace[5:7] if config.q_splits > 1 else (None, None)
        assert kwargs.pop("dk_acc") is partials[0] and kwargs.pop("dv_acc") is partials[1]
        assert kwargs == {"block_m": config.preprocess_block, "dq_slices": 1, "heads": 4, "kv_heads": 4}
        calls.append("zero")

    class RecordKernel:

        def __init__(self, name):
            self.name = name

        def __getitem__(self, grid):

            def record(*args, **kwargs):
                calls.append(self.name)

            return record

    monkeypatch.setattr(backward, "_run_bwd_preprocess", stats)
    monkeypatch.setattr(backward, "_run_bwd_zero_dq", zero)
    monkeypatch.setattr(backward, "_delayed_bwd_kernel", RecordKernel("main"))
    monkeypatch.setattr(backward, "_convert_outputs", RecordKernel("convert"))
    backward.fa_backward(q, q, q, q, q, lse, config=config, workspace=workspace)
    assert calls == ["stats", "zero", "main", "convert"]


def _attention_backward_occ1_config(packed_dq, *, q_splits=1):
    from triton.tlx.ops.kernels.flash_attn.gfx1250_bwd import BackwardConfig

    return BackwardConfig(block_m=32, num_warps=4, stages=3, ordered=True, packed_dq=packed_dq, outer_m=64,
                          async_stats=True, queue_wmma=True, regalloc=True, q_splits=q_splits, waves_per_eu=1,
                          convert_block=8192 if q_splits > 1 and packed_dq else 4096, tile_major=True, cluster_dq=True,
                          occ1=True, occ1_k_bands=2, occ1_load_after_dk=True, occ1_pad_k=not packed_dq or q_splits == 1,
                          log2_lse=True, merge_stats=True)


def _attention_backward_occ1_pad_k(config):
    import dataclasses

    # Split packed kernels keep the unpadded K image; padding spills them.
    pad_k = not config.packed_dq or config.q_splits == 1 and config.tail_splits == 1
    return dataclasses.replace(config, occ1_pad_k=pad_k) if config.occ1 else config


@pytest.mark.skipif(not is_hip_cdna5(), reason="Requires CDNA5")
@pytest.mark.parametrize("packed_dq", [False, True])
@pytest.mark.parametrize("dq_slices", [1, 2, 4])
@pytest.mark.parametrize("partials", [False, True])
@pytest.mark.parametrize("block", [1024, 2048, 4096, 8192])
def test_attention_backward_convert_vectorized(packed_dq, dq_slices, partials, block):
    import re
    from triton.tlx.ops.kernels.flash_attn.gfx1250_bwd import _convert_outputs

    torch.manual_seed(2709)
    size, kv_size = 65536, 8192
    dtype = torch.bfloat16 if packed_dq else torch.float32
    dqa = torch.randn((dq_slices, size), device="cuda", dtype=dtype)
    dka, dva = [torch.randn((kv_size, ), device="cuda", dtype=torch.float32) for _ in range(2)]
    dq = torch.full((size, ), float("nan"), device="cuda", dtype=torch.bfloat16)
    dk, dv = [torch.full((kv_size, ), float("nan"), device="cuda", dtype=torch.bfloat16) for _ in range(2)]
    indices = torch.arange(size, device="cuda", dtype=torch.int64)
    shuffled = ((indices & ~(1024 | 16)) | ((indices & 1024) >> 6) | ((indices & 16) << 6))
    if packed_dq:
        shuffled = ((indices & ~(15 | 16 | 32 | 128 | 1024)) | ((indices & 15) << 1) | ((indices & 16) << 6) |
                    ((indices & 32) << 2) | ((indices & 128) >> 7) | ((indices & 1024) >> 5))
    expected = dqa[0, shuffled].float()
    for i in range(1, dq_slices):
        expected += dqa[i, shuffled].float()
    if not packed_dq:
        expected *= 128**-0.5
    args = (dqa, dq, dka, dva, dk, dv, size, kv_size, 128**-0.5, block)
    kwargs = dict(PACKED=packed_dq, PARTIALS=partials, DQ_SLICES=dq_slices, SCALE_DQ=not packed_dq, num_warps=4)
    kernel = _convert_outputs.warmup(*args, grid=(triton.cdiv(size, block), ), **kwargs)
    asm = kernel.asm["amdgcn"]
    assert int(re.search(r"\.private_segment_fixed_size:\s*(\d+)", asm)[1]) == 0
    if block >= 2048:
        loads = re.findall(r"(?:buffer|global)_load_\w+", asm)
        assert loads and all(op.endswith("b128") for op in loads)
    _convert_outputs[(triton.cdiv(size, block), )](*args, **kwargs)
    assert torch.equal(dq, expected.bfloat16())
    if partials:
        assert torch.equal(dk, (dka * 128**-0.5).bfloat16())
        assert torch.equal(dv, dva.bfloat16())
    else:
        assert torch.isnan(dk).all() and torch.isnan(dv).all()


@pytest.mark.skipif(not is_hip_cdna5(), reason="Requires CDNA5")
@pytest.mark.parametrize("packed_dq", [False, True])
@pytest.mark.parametrize("shape,q_splits", [
    ((1, 4, 4, 512), 1),
    ((1, 8, 2, 512), 3),
    ((1, 4, 4, 8192), 1),
    # With three stages, the 3-way split has exactly 2/3/3 outers; the
    # 4-way split has exactly two. Exercise the guaranteed prologue loads.
    ((1, 4, 4, 512), 2),
    ((1, 4, 4, 512), 3),
    ((1, 4, 4, 512), 4),
    ((2, 4, 4, 512), 2),
    ((2, 4, 4, 512), 3),
    ((2, 4, 4, 512), 4),
    # GROUP=8 exercises the split seed across query heads and uneven 3-way tails.
    ((1, 64, 8, 512), 2),
    ((1, 64, 8, 512), 3),
    ((1, 64, 8, 512), 4),
    ((2, 64, 8, 1024), 2),
    ((2, 64, 8, 1024), 3),
    ((2, 64, 8, 1024), 4),
    ((8, 64, 8, 512), 2),
    ((8, 64, 8, 512), 3),
    ((8, 64, 8, 512), 4),
])
def test_attention_backward_occ1_correctness(shape, q_splits, packed_dq, monkeypatch):
    from triton.tlx.ops.kernels.flash_attn.gfx1250_bwd import _select_config_base, allocate_workspace, fa_backward

    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)
    torch.manual_seed(2709)
    b, hq, hk, n = shape
    q, dout = [torch.randn((b, hq, n, 128), device="cuda", dtype=torch.bfloat16) for _ in range(2)]
    k, v = [torch.randn((b, hk, n, 128), device="cuda", dtype=torch.bfloat16) for _ in range(2)]
    qr, kr, vr = [t.float().requires_grad_() for t in (q, k, v)]
    scores = qr @ kr.repeat_interleave(hq // hk, 1).transpose(-1, -2) * 128**-0.5
    out = scores.softmax(-1) @ vr.repeat_interleave(hq // hk, 1)
    expected = torch.autograd.grad(out, (qr, kr, vr), dout.float())
    case = (q, k, v, out.detach().bfloat16(), dout, scores.detach().logsumexp(-1))
    config = _attention_backward_occ1_config(packed_dq, q_splits=q_splits)
    baseline = _select_config_base(n, b, hq, hk, num_cus=192, packed_dq=packed_dq)
    workspace = allocate_workspace(q, k, config=config)
    base_workspace = allocate_workspace(q, k, config=baseline)
    assert workspace[1].shape == ((2, ) + q.shape if n == 8192 else q.shape)
    if q_splits > 1:
        assert workspace[5].shape == ((q_splits, ) + k.shape if packed_dq else k.shape)
        assert workspace[6].shape == workspace[5].shape

    def nrmse(value, ref):
        return ((value.float() - ref.float()).square().mean() / ref.float().square().mean()).sqrt().item()

    production = []
    for call in range(5):
        actual = fa_backward(*case, config=baseline, workspace=base_workspace)
        production.append(tuple(value.clone() for value in actual))
    noise = max(nrmse(value[0], production[0][0]) for value in production[1:])
    bound = 2 * noise + 1e-3 if packed_dq else 1e-4
    for call in range(5):
        workspace[1].fill_(float("nan"))
        if q_splits > 1:
            for partial in workspace[5:7]:
                partial.fill_(float("nan"))
        actual = fa_backward(*case, config=config, workspace=workspace)
        assert all(torch.isfinite(value).all() for value in actual)
        if call < 3:
            assert all(nrmse(value, ref) < 0.012 for value, ref in zip(actual, expected))
        assert nrmse(actual[0], production[0][0]) <= bound
        if not packed_dq:
            assert all(nrmse(value, ref) <= 1e-4 for value, ref in zip(actual[1:], production[0][1:]))


def _attention_backward_causal_config(packed_dq, q_splits=1):
    import dataclasses

    return dataclasses.replace(_attention_backward_occ1_config(packed_dq, q_splits=q_splits),
                               occ1_k_bands=0 if q_splits == 4 else 1)


@pytest.mark.skipif(not is_hip_cdna5(), reason="Requires CDNA5")
@pytest.mark.parametrize("packed_dq", [False, True])
@pytest.mark.parametrize("shape,q_splits", [
    ((1, 1, 1, 512), 1),
    ((2, 4, 4, 1024), 1),
    ((1, 4, 4, 4096), 1),
    ((1, 2, 2, 8192), 1),
    # GROUP > 1 restarts each query head at the KV tile's first unmasked row.
    ((1, 8, 2, 512), 1),
    ((1, 8, 2, 2048), 1),
    ((2, 64, 8, 512), 1),
    # Splits interleave each tile's outers; two dQ slices at 16K.
    ((1, 4, 4, 1024), 2),
    ((2, 8, 2, 1024), 2),
    ((2, 8, 2, 1024), 4),
    ((1, 64, 8, 512), 4),
    ((1, 2, 2, 16384), 2),
])
def test_attention_backward_causal_correctness(shape, q_splits, packed_dq, monkeypatch):
    from triton.tlx.ops.kernels.flash_attn.gfx1250_bwd import allocate_workspace, fa_backward, select_config

    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)
    torch.manual_seed(2709)
    b, hq, hk, n = shape
    q, dout = [torch.randn((b, hq, n, 128), device="cuda", dtype=torch.bfloat16) for _ in range(2)]
    k, v = [torch.randn((b, hk, n, 128), device="cuda", dtype=torch.bfloat16) for _ in range(2)]
    qr, kr, vr = [t.float().requires_grad_() for t in (q, k, v)]
    scores = qr @ kr.repeat_interleave(hq // hk, 1).transpose(-1, -2) * 128**-0.5
    causal = torch.ones((n, n), device="cuda", dtype=torch.bool).tril()
    scores = scores.masked_fill(~causal, float("-inf"))
    out = scores.softmax(-1) @ vr.repeat_interleave(hq // hk, 1)
    expected = torch.autograd.grad(out, (qr, kr, vr), dout.float())
    case = (q, k, v, out.detach().bfloat16(), dout, scores.detach().logsumexp(-1))
    config = _attention_backward_causal_config(packed_dq, q_splits)
    if q_splits == 1:
        assert select_config(n, b, hq, hk, num_cus=192, packed_dq=packed_dq, causal=True) == config
    workspace = allocate_workspace(q, k, config=config, causal=True)

    def nrmse(value, ref):
        return ((value.float() - ref.float()).square().mean() / ref.float().square().mean()).sqrt().item()

    for call in range(3):
        for buffer in workspace:
            buffer.fill_(float("nan"))
        actual = fa_backward(*case, causal=True, config=config, workspace=workspace)
        assert all(torch.isfinite(value).all() for value in actual)
        assert all(nrmse(value, ref) < 0.012 for value, ref in zip(actual, expected))


@pytest.mark.skipif(not is_hip_cdna5(), reason="Requires CDNA5")
@pytest.mark.parametrize("changes", [dict(q_splits=3), dict(q_splits=4), dict(tail_splits=3), dict(occ1=False)])
def test_attention_backward_causal_validation(changes):
    import dataclasses
    from triton.tlx.ops.kernels.flash_attn.gfx1250_bwd import fa_backward

    b, hq, hk, n = 2, 4, 4, 1024
    q, o, do = [torch.randn((b, hq, n, 128), device="cuda", dtype=torch.bfloat16) for _ in range(3)]
    k, v = [torch.randn((b, hk, n, 128), device="cuda", dtype=torch.bfloat16) for _ in range(2)]
    lse = torch.zeros((b, hq, n), device="cuda", dtype=torch.float32)
    config = dataclasses.replace(_attention_backward_occ1_config(True), **changes)
    with pytest.raises(ValueError, match="causal gfx1250 backward requires OCC1 without tail splits"):
        fa_backward(q, k, v, o, do, lse, causal=True, config=config)


@pytest.mark.skipif(not is_hip_cdna5(), reason="Requires CDNA5")
@pytest.mark.parametrize("packed_dq", [False, True])
@pytest.mark.parametrize("kv_slices", [2, 3, 4])
def test_attention_backward_convert_split_stores(packed_dq, kv_slices):
    from triton.tlx.ops.kernels.flash_attn.gfx1250_bwd import _convert_outputs

    torch.manual_seed(2709)
    dqa = torch.zeros(2048, device="cuda", dtype=torch.bfloat16 if packed_dq else torch.float32)
    dq = torch.full((2048, ), float("nan"), device="cuda", dtype=torch.bfloat16)
    dka, dva = [torch.randn((kv_slices, 2048), device="cuda", dtype=torch.float32) for _ in range(2)]
    dk, dv = [torch.full((2048, ), float("nan"), device="cuda", dtype=torch.bfloat16) for _ in range(2)]
    _convert_outputs[(1, )](dqa, dq, dka, dva, dk, dv, 2048, 2048, 128**-0.5, 2048, PACKED=packed_dq, PARTIALS=True,
                            KV_SLICES=kv_slices, num_warps=4)
    expected = []
    for partial in (dka, dva):
        value = partial[0].clone()
        for i in range(1, kv_slices):
            value = value + partial[i]
        expected.append(value)
    assert torch.equal(dk, (expected[0] * 128**-0.5).bfloat16())
    assert torch.equal(dv, expected[1].bfloat16())
    assert torch.count_nonzero(dq).item() == 0


@pytest.mark.skipif(not is_hip_cdna5(), reason="Requires CDNA5")
@pytest.mark.parametrize("block,size,kv_size,slices,packed_dq", [
    pytest.param(block, group * 8192, 8192, slices, packed,
                 id=f"b{block}-g{group}-s{slices}-{'packed' if packed else 'fp32'}")
    for block in (1024, 2048, 4096, 8192)
    for group in (1, 3, 8)
    for slices in (1, 2, 3, 4)
    for packed in (False, True)
] + [
    pytest.param(8192, size, kv_size, slices, packed, id=f"tail{size}-s{slices}-{'packed' if packed else 'fp32'}")
    for size, kv_size in ((24960, 8320), (65792, 8224))
    for slices in (1, 2, 3, 4)
    for packed in (False, True)
])
def test_attention_backward_convert_balanced_partials(block, size, kv_size, slices, packed_dq):
    from triton.tlx.ops.kernels.flash_attn.gfx1250_bwd import _convert_outputs

    torch.manual_seed(2709)
    # Padding belongs only to the unchanged dQ permutation, not to KV slices.
    padded = triton.cdiv(size, 2048) * 2048
    dtype = torch.bfloat16 if packed_dq else torch.float32
    dqa = torch.randn((padded, ), device="cuda", dtype=dtype)
    dka, dva = [torch.randn((slices, kv_size), device="cuda", dtype=torch.float32) for _ in range(2)]
    dq = torch.full((size, ), float("nan"), device="cuda", dtype=torch.bfloat16)
    dk, dv = [torch.full((kv_size, ), float("nan"), device="cuda", dtype=torch.bfloat16) for _ in range(2)]
    indices = torch.arange(size, device="cuda", dtype=torch.int64)
    shuffled = ((indices & ~(1024 | 16)) | ((indices & 1024) >> 6) | ((indices & 16) << 6))
    if packed_dq:
        shuffled = ((indices & ~(15 | 16 | 32 | 128 | 1024)) | ((indices & 15) << 1) | ((indices & 16) << 6) |
                    ((indices & 32) << 2) | ((indices & 128) >> 7) | ((indices & 1024) >> 5))
    expected_dq = dqa[shuffled].float()
    if not packed_dq:
        expected_dq *= 128**-0.5
    expected_dk, expected_dv = dka[0].clone(), dva[0].clone()
    for i in range(1, slices):
        expected_dk += dka[i]
        expected_dv += dva[i]
    _convert_outputs[(triton.cdiv(size, block), )](dqa, dq, dka, dva, dk, dv, size, kv_size, 128**-0.5, block,
                                                   PACKED=packed_dq, PARTIALS=True, SCALE_DQ=not packed_dq,
                                                   KV_SLICES=slices, num_warps=4)
    assert torch.isfinite(dq).all() and torch.isfinite(dk).all() and torch.isfinite(dv).all()
    assert torch.equal(dq, expected_dq.bfloat16())
    assert torch.equal(dk, (expected_dk * 128**-0.5).bfloat16())
    assert torch.equal(dv, expected_dv.bfloat16())


@pytest.mark.skipif(not is_hip_cdna5(), reason="Requires CDNA5")
@pytest.mark.parametrize("packed_dq", [False, True])
@pytest.mark.parametrize("kv_slices", [2, 3, 4])
def test_attention_backward_convert_compact_tail(packed_dq, kv_slices):
    from triton.tlx.ops.kernels.flash_attn.gfx1250_bwd import _convert_outputs

    torch.manual_seed(2709)
    size, tail_size, prefix, block = 16384, 1024, 3072, 4096
    dtype = torch.bfloat16 if packed_dq else torch.float32
    dqa = torch.zeros(size, device="cuda", dtype=dtype)
    dq = torch.full((size, ), float("nan"), device="cuda", dtype=torch.bfloat16)
    dka, dva = [torch.randn((kv_slices, tail_size), device="cuda", dtype=torch.float32) for _ in range(2)]
    dk, dv = [torch.full((prefix + tail_size, ), 17, device="cuda", dtype=torch.bfloat16) for _ in range(2)]
    _convert_outputs[(triton.cdiv(size, block), )](dqa, dq, dka, dva, dk[prefix:], dv[prefix:], size, tail_size,
                                                   128**-0.5, block, PACKED=packed_dq, PARTIALS=True,
                                                   SCALE_DQ=not packed_dq, KV_SLICES=kv_slices, num_warps=4)
    values = []
    for partial in (dka, dva):
        value = partial[0].clone()
        for i in range(1, kv_slices):
            value += partial[i]
        values.append(value)
    assert torch.count_nonzero(dq).item() == 0
    assert torch.all(dk[:prefix] == 17) and torch.all(dv[:prefix] == 17)
    assert torch.equal(dk[prefix:], (values[0] * 128**-0.5).bfloat16())
    assert torch.equal(dv[prefix:], values[1].bfloat16())


@pytest.mark.skipif(not is_hip_cdna5(), reason="Requires CDNA5")
@pytest.mark.parametrize("packed_dq", [False, True])
@pytest.mark.parametrize("shape", [(1, 4, 4, 512), (2, 4, 4, 512), (1, 8, 1, 512), (2, 8, 1, 512), (13, 16, 16, 512),
                                   (13, 64, 8, 512), (16, 64, 8, 512)])
def test_attention_backward_occ1_tail_correctness(shape, packed_dq, monkeypatch):
    import dataclasses

    from triton.tlx.ops.kernels.flash_attn.gfx1250_bwd import _tail_partition, allocate_workspace, fa_backward

    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)
    torch.manual_seed(2709)
    b, hq, hk, n = shape
    q, dout = [torch.randn((b, hq, n, 128), device="cuda", dtype=torch.bfloat16) for _ in range(2)]
    k, v = [torch.randn((b, hk, n, 128), device="cuda", dtype=torch.bfloat16) for _ in range(2)]
    qr, kr, vr = [x.float().requires_grad_() for x in (q, k, v)]
    scores = qr @ kr.repeat_interleave(hq // hk, 1).transpose(-1, -2) * 128**-0.5
    out = scores.softmax(-1) @ vr.repeat_interleave(hq // hk, 1)
    expected = torch.autograd.grad(out, (qr, kr, vr), dout.float())
    case = (q, k, v, out.detach().bfloat16(), dout, scores.detach().logsumexp(-1))
    base = _attention_backward_occ1_config(packed_dq)
    config = dataclasses.replace(base, tail_splits=3)
    prefix, tail = _tail_partition(config, b, hk, n)
    hw, cw = [allocate_workspace(q, k, config=c) for c in (base, config)]
    assert cw[5].shape == (3, tail, 256, 128)

    def error(a, e):
        return ((a.float() - e.float()).square().sum() / e.float().square().sum()).sqrt().item()

    first, noise = None, 0
    for i in range(5):
        actual = fa_backward(*case, config=base, workspace=hw)
        if first is None:
            first = tuple(x.clone() for x in actual)
        noise = max(noise, error(actual[0], first[0]))
    base_errors = [error(x, e) for x, e in zip(first, expected)]
    repeat = None
    for i in range(5):
        for x in (cw[1], *cw[2:7]):
            x.fill_(float("nan"))
        actual = fa_backward(*case, config=config, workspace=cw)
        assert all(torch.isfinite(x).all() for x in actual)
        assert error(actual[0], first[0]) <= (2 * noise + 1e-3 if packed_dq else 1e-4)
        for j in (1, 2):
            assert error(actual[j], expected[j]) < 0.012
            assert error(actual[j], expected[j]) <= 1.1 * base_errors[j]
            assert error(actual[j], first[j]) <= 5e-3
            if prefix:
                assert torch.equal(actual[j].reshape(-1)[:prefix * 256 * 128],
                                   first[j].reshape(-1)[:prefix * 256 * 128])
        if repeat is None:
            repeat = tuple(x.clone() for x in actual[1:])
        if packed_dq:
            assert all(torch.equal(x, e) for x, e in zip(actual[1:], repeat))


_E2M1_VALUES = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]


def _e2m1_dequant(packed, scale, sf):
    lut = torch.tensor(_E2M1_VALUES, device=packed.device)
    v = torch.stack([lut[(packed & 0xF).long()], lut[(packed >> 4).long()]], -1).flatten(-2)
    return v * torch.exp2(scale.float() - 127).repeat_interleave(sf, -1)


@triton.jit
def _scaled_upcast_fp4_kernel(X, S, Y, M: tl.constexpr, K: tl.constexpr, SF: tl.constexpr, F16: tl.constexpr):
    rows = tl.arange(0, M)[:, None]
    x = tl.load(X + rows * (K // 2) + tl.arange(0, K // 2)[None, :])
    s = tl.load(S + rows * (K // SF) + tl.arange(0, K // SF)[None, :])
    y = tlx.amd_scaled_upcast_fp4(x, s, tl.float16 if F16 else tl.bfloat16, axis=1)
    tl.store(Y + rows * K + tl.arange(0, K)[None, :], y)


@triton.jit
def _scaled_downcast_fp4_kernel(X, S, Y, M: tl.constexpr, K: tl.constexpr, SF: tl.constexpr):
    rows = tl.arange(0, M)[:, None]
    v = tl.load(X + rows * K + tl.arange(0, K)[None, :])
    s = tl.load(S + rows * (K // SF) + tl.arange(0, K // SF)[None, :])
    tl.store(Y + rows * (K // 2) + tl.arange(0, K // 2)[None, :], tlx.amd_scaled_downcast_fp4(v, s, axis=1))


@pytest.mark.skipif(not is_hip_cdna5(), reason="Requires CDNA5")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("sf", [32, 8])
@pytest.mark.parametrize("K", [64, 256])
def test_amd_scaled_upcast_fp4(K, sf, dtype):
    M = 32
    gen = torch.Generator(device="cuda").manual_seed(K + sf)
    x = torch.randint(0, 256, (M, K // 2), dtype=torch.uint8, device="cuda", generator=gen)
    s = torch.randint(120, 135, (M, K // sf), dtype=torch.uint8, device="cuda", generator=gen)
    y = torch.empty((M, K), dtype=dtype, device="cuda")
    pgm = _scaled_upcast_fp4_kernel[(1, )](x, s, y, M, K, sf, dtype == torch.float16, num_warps=4)
    assert f"v_cvt_scale_pk8_{'f16' if dtype == torch.float16 else 'bf16'}_fp4" in pgm.asm["amdgcn"]
    assert torch.equal(y, _e2m1_dequant(x, s, sf).to(dtype))


@pytest.mark.skipif(not is_hip_cdna5(), reason="Requires CDNA5")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("K", [64, 256])
def test_amd_scaled_downcast_fp4_round_trip(K, dtype):
    """Values that are exactly E2M1 times their scale pack back to the same bytes."""
    M, sf = 32, 32
    gen = torch.Generator(device="cuda").manual_seed(K)
    packed = torch.randint(0, 256, (M, K // 2), dtype=torch.uint8, device="cuda", generator=gen)
    # E2M1 -0 (nibble 8) dequantizes to -0.0; keep the canonical +0 so the round trip is unique.
    lo, hi = packed & 0xF, packed >> 4
    packed = torch.where(lo == 8, 0, lo) | (torch.where(hi == 8, 0, hi) << 4)
    s = torch.randint(120, 135, (M, K // sf), dtype=torch.uint8, device="cuda", generator=gen)
    x = _e2m1_dequant(packed, s, sf).to(dtype)
    y = torch.empty((M, K // 2), dtype=torch.uint8, device="cuda")
    _scaled_downcast_fp4_kernel[(1, )](x, s, y, M, K, sf, num_warps=4)
    assert torch.equal(y, packed)


@pytest.mark.skipif(not is_hip_cdna5(), reason="Requires CDNA5")
def test_amd_scaled_downcast_fp4_rounding():
    """Arbitrary values round to nearest even and saturate at 6 after dividing by the scale (MXFP4 quantization)."""
    M, K, sf = 32, 256, 32
    gen = torch.Generator(device="cuda").manual_seed(0)
    x = torch.randn((M, K), device="cuda", generator=gen) * 3
    x[0, :8] = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 7.0])
    s = torch.full((M, K // sf), 127, dtype=torch.uint8, device="cuda")
    s[1:] = torch.randint(124, 131, (M - 1, K // sf), dtype=torch.uint8, device="cuda", generator=gen)
    y = torch.empty((M, K // 2), dtype=torch.uint8, device="cuda")
    _scaled_downcast_fp4_kernel[(1, )](x, s, y, M, K, sf, num_warps=4)
    q = (x / torch.exp2(s.float() - 127).repeat_interleave(sf, -1)).abs()
    code = torch.zeros_like(q, dtype=torch.long)
    for t, ties_up in [(0.25, False), (0.75, True), (1.25, False), (1.75, True), (2.5, False), (3.5, True),
                       (5.0, False)]:
        code += (q >= t if ties_up else q > t).long()
    code |= (x < 0).long() << 3
    ref = (code[:, 0::2] | (code[:, 1::2] << 4)).to(torch.uint8)
    # A negative value that rounds to zero may encode as -0 (nibble 8); compare magnitudes there.
    got_lo, got_hi, ref_lo, ref_hi = y & 0xF, y >> 4, ref & 0xF, ref >> 4
    canon = lambda n: torch.where(n == 8, 0, n)  # noqa: E731
    assert torch.equal(canon(got_lo), canon(ref_lo)) and torch.equal(canon(got_hi), canon(ref_hi))
