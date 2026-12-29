"""autoWS persistent matmul with side effects whose results nothing uses."""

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
