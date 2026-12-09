"""BF16 dense GEMM on gfx1250 using the persistent grouped TDM core.

A is canonical row-major [M, K], B canonical column-major [K, N], and
C canonical row-major [M, N]. K must be a positive multiple of 256;
M/N tails are supported. The two measured schedules use four waves,
two TDM stages, and no clustering. Pointer metadata is initialized on
the GPU so fresh outputs and updated operands work during graph replay.
"""

import torch
import triton
import triton.language as tl

from ..._catalog import InvalidInput
from ..grouped_gemm.gfx1250 import grouped_gemm_tdm_list_kernel

_SMALL_TILE_SHAPES = frozenset({
    (512, 6144, 6144),
    (512, 6144, 18432),
    (512, 6144, 15360),
    (3600, 128, 6144),
})


@triton.jit
def _initialize_metadata(storage, a, b, c, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr):
    # Each table starts at a 16-byte-aligned offset in one 128-byte allocation.
    tl.store(storage, a.to(tl.int64))
    tl.store(storage + 2, b.to(tl.int64))
    tl.store(storage + 4, c.to(tl.int64))
    sizes = (storage + 8).to(tl.pointer_type(tl.int32))
    strides = (storage + 10).to(tl.pointer_type(tl.int32))
    tl.store(sizes, M)
    tl.store(sizes + 1, N)
    tl.store(sizes + 2, K)
    tl.store(strides, K)
    tl.store(strides + 1, K)
    tl.store(strides + 2, N)


def mm(a, b, *, out=None, space="heuristic", invariance=None, b_static=False):
    """Run ``a @ b`` with the measured hybrid schedule; no input repacking.

    Only the heuristic space is supported. ``b_static`` is accepted without
    changing synchronization: both launches always use the current stream.
    """
    if space != "heuristic":
        raise InvalidInput(f"gfx1250 mm does not provide space={space!r}")
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[0]:
        raise InvalidInput("gfx1250 mm requires compatible rank-2 operands")
    m, k = a.shape
    n = b.shape[1]
    if a.dtype != torch.bfloat16 or b.dtype != a.dtype:
        raise InvalidInput("gfx1250 mm requires BF16 operands")
    if a.device.type != "cuda" or a.device != b.device:
        raise InvalidInput("gfx1250 mm operands must share an AMD GPU")
    if min(m, n, k) <= 0 or k % 256:
        raise InvalidInput("gfx1250 mm requires positive M/N and K divisible by 256")
    if max(m, n, k) >= 1 << 31:
        raise InvalidInput("gfx1250 mm dimensions must fit in int32")
    if a.stride() != (k, 1) or b.stride() != (1, k):
        raise InvalidInput("gfx1250 mm requires canonical row-major A and column-major B")
    if any(t.data_ptr() % 16 for t in (a, b)):
        raise InvalidInput("gfx1250 mm operand base pointers must be 16-byte aligned")
    if out is not None:
        if (not isinstance(out, torch.Tensor) or out.shape != (m, n) or out.dtype != a.dtype or out.device != a.device
                or out.stride() != (n, 1) or out.data_ptr() % 16):
            raise InvalidInput("gfx1250 mm out must be an aligned canonical BF16 [M, N] tensor on the input GPU")
        if any(out.untyped_storage().data_ptr() == t.untyped_storage().data_ptr() for t in (a, b)):
            raise InvalidInput("gfx1250 mm out must not share storage with an input")

    block_m = 128 if (m, n, k) in _SMALL_TILE_SHAPES else 256
    tile_count = triton.cdiv(m, block_m) * triton.cdiv(n, 256)
    num_programs = min(256, torch.cuda.get_device_properties(a.device).multi_processor_count, tile_count)
    if tile_count + num_programs >= 1 << 31:
        raise InvalidInput("gfx1250 mm tile count plus program count must fit in int32")
    with torch.cuda.device(a.device):
        if out is None:
            out = torch.empty((m, n), device=a.device, dtype=a.dtype)
        storage = torch.empty(16, device=a.device, dtype=torch.int64)
        ints = storage.view(torch.int32)
        _initialize_metadata[(1, )](storage, a, b, out, m, n, k, num_warps=4)
        grouped_gemm_tdm_list_kernel[(num_programs, )](
            storage[:1], storage[2:3], storage[4:5], ints[16:19], ints[20:23], tl.constexpr(1) if block_m == 256 else 1,
            K=k, NUM_PROGRAMS=num_programs, BLOCK_M=block_m, BLOCK_N=256, BLOCK_K=128, GROUP_M=4, NUM_BUFFERS=2,
            L2_PREFETCH_DISTANCE=0, C_STAGING_MODE=0 if block_m == 256 else 1, CROSS_TILE_PREFETCH=True,
            XCD_REMAP_MODE=2, NUM_XCDS=8, XCD_CHUNK=2, CLUSTER_SIZE=1, CLUSTER_MULTICAST=False,
            ALLOW_MN_TAILS=bool(m % block_m or n % 256), TABLE_DTYPE=tl.bfloat16, num_warps=4, waves_per_eu=1,
            enable_wmma_queuing=block_m == 256, ctas_per_cga=(1, 1, 1))
    return out
