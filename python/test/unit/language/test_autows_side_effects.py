"""autoWS persistent matmul with side effects that no partition uses."""

import pytest
import torch
import triton
import triton.language as tl
from triton._internal_testing import is_blackwell
from triton.tools.tensor_descriptor import TensorDescriptor


@triton.jit
def side_effect(counter, tile_id, KIND: tl.constexpr):
    if KIND == "add":
        tl.atomic_add(counter + tile_id, 1)
    elif KIND == "xchg":
        tl.atomic_xchg(counter + tile_id, 1)
    elif KIND == "cas":
        tl.atomic_cas(counter + tile_id, 0, 1)
    else:
        tl.atomic_add(counter + tile_id + tl.arange(0, 1), tl.full((1, ), 1, tl.int32))


@triton.jit
def matmul_counter_kernel(a_desc, b_desc, c_desc, counter, num_tiles, k_tiles, BLOCK: tl.constexpr, BK: tl.constexpr,
                          KIND: tl.constexpr, WHERE: tl.constexpr, NUM_SMS: tl.constexpr):
    for tile_id in tl.range(tl.program_id(0), num_tiles, NUM_SMS, warp_specialize=True):
        if WHERE == "tile":
            side_effect(counter, tile_id, KIND)
        elif WHERE == "if" and tile_id % 2 == 0:
            side_effect(counter, tile_id, KIND)
        acc = tl.zeros((BLOCK, BLOCK), dtype=tl.float32)
        for ki in range(k_tiles):
            if WHERE == "k_loop":
                side_effect(counter, tile_id, KIND)
            a = a_desc.load([tile_id * BLOCK, ki * BK])
            b = b_desc.load([0, ki * BK])
            acc = tl.dot(a, b.T, acc)
        c_desc.store([tile_id * BLOCK, 0], acc.to(tl.float16))


@pytest.mark.parametrize("KIND, WHERE", [("add", "tile"), ("add", "if"), ("add", "k_loop"), ("xchg", "tile"),
                                         ("cas", "tile"), ("tensor_add", "tile")])
@pytest.mark.skipif(not is_blackwell(), reason="Requires Blackwell")
def test_autows_unused_atomic(KIND, WHERE):
    """The atomic used to get no partition and was silently dropped."""
    with triton.knobs.nvidia.scope():
        triton.knobs.nvidia.use_meta_ws = True
        BLOCK, BK, num_tiles, k_tiles = 128, 64, 8, 4
        NUM_SMS = torch.cuda.get_device_properties("cuda").multi_processor_count
        torch.manual_seed(0)
        A = torch.randn(num_tiles * BLOCK, k_tiles * BK, device="cuda", dtype=torch.float16)
        B = torch.randn(BLOCK, k_tiles * BK, device="cuda", dtype=torch.float16)
        C = torch.zeros(num_tiles * BLOCK, BLOCK, device="cuda", dtype=torch.float16)
        counter = torch.zeros(num_tiles, device="cuda", dtype=torch.int32)
        matmul_counter_kernel[(min(NUM_SMS,
                                   num_tiles), )](TensorDescriptor.from_tensor(A, [BLOCK, BK]),
                                                  TensorDescriptor.from_tensor(B, [BLOCK, BK]),
                                                  TensorDescriptor.from_tensor(C, [BLOCK, BLOCK]), counter, num_tiles,
                                                  k_tiles, BLOCK, BK, KIND, WHERE, NUM_SMS, num_warps=8)
        expected = torch.ones_like(counter)
        if WHERE == "k_loop":
            expected *= k_tiles
        elif WHERE == "if":
            expected[1::2] = 0
        torch.testing.assert_close(counter, expected, atol=0, rtol=0)
        torch.testing.assert_close(C, (A.double() @ B.double().T).to(torch.float16), atol=1e-1, rtol=1e-2)


@triton.jit
def matmul_barrier_kernel(a_desc, b_desc, c_desc, row_ptr, out_ptr, num_tiles, k_tiles, BLOCK: tl.constexpr,
                          BK: tl.constexpr, KIND: tl.constexpr, NUM_SMS: tl.constexpr):
    for tile_id in tl.range(tl.program_id(0), num_tiles, NUM_SMS, warp_specialize=True):
        acc = tl.zeros((BLOCK, BLOCK), dtype=tl.float32)
        for ki in range(k_tiles):
            a = a_desc.load([tile_id * BLOCK, ki * BK])
            b = b_desc.load([0, ki * BK])
            acc = tl.dot(a, b.T, acc)
        offs = tl.arange(0, BLOCK)
        rows = row_ptr + tile_id * BLOCK
        total = tl.sum(acc, axis=0)
        if KIND == "read_after_write":
            # Every warp reads elements that another warp has just stored.
            tl.store(rows + offs, total)
            tl.debug_barrier()
            tl.store(out_ptr + tile_id * BLOCK + offs, tl.load(rows + BLOCK - 1 - offs))
        else:
            # Every warp loads the whole row before it is overwritten in place.
            acc += tl.load(rows + offs[None, :])
            tl.debug_barrier()
            tl.store(rows + offs, total)
        c_desc.store([tile_id * BLOCK, 0], acc.to(tl.float16))


@pytest.mark.parametrize("KIND", ["read_after_write", "write_after_read"])
@pytest.mark.skipif(not is_blackwell(), reason="Requires Blackwell")
def test_autows_debug_barrier(KIND):
    """tl.debug_barrier used to be silently dropped, so warps raced on row."""
    with triton.knobs.nvidia.scope():
        triton.knobs.nvidia.use_meta_ws = True
        BLOCK, BK, num_tiles, k_tiles = 128, 64, 64, 4
        NUM_SMS = torch.cuda.get_device_properties("cuda").multi_processor_count
        for seed in range(10):
            torch.manual_seed(seed)
            A = torch.randn(num_tiles * BLOCK, k_tiles * BK, device="cuda", dtype=torch.float16)
            B = torch.randn(BLOCK, k_tiles * BK, device="cuda", dtype=torch.float16)
            C = torch.zeros(num_tiles * BLOCK, BLOCK, device="cuda", dtype=torch.float16)
            row = torch.randn(num_tiles, BLOCK, device="cuda") * 50
            old_row, out = row.clone(), torch.zeros_like(row)
            kernel = matmul_barrier_kernel[(min(NUM_SMS, num_tiles), )](TensorDescriptor.from_tensor(A, [BLOCK, BK]),
                                                                        TensorDescriptor.from_tensor(B, [BLOCK, BK]),
                                                                        TensorDescriptor.from_tensor(C, [BLOCK, BLOCK]),
                                                                        row, out, num_tiles, k_tiles, BLOCK, BK, KIND,
                                                                        NUM_SMS, num_warps=8)
            assert "ttg.barrier all" in kernel.asm["ttgir"], "Expected the user barrier to survive"
            product = (A.double() @ B.double().T).view(num_tiles, BLOCK, BLOCK)
            total = product.sum(1)
            torch.testing.assert_close(row.double(), total, atol=2.0, rtol=1e-2)
            if KIND == "read_after_write":
                torch.testing.assert_close(out.double(), total.flip(1), atol=2.0, rtol=1e-2)
            else:
                product += old_row.double()[:, None, :]
            torch.testing.assert_close(C.double().view_as(product), product, atol=5e-1, rtol=1e-2)
