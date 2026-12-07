"""Benchmark-only FLUX.2 BF16 linear adapter for the measured grouped schedules.

Metadata is initialized on the GPU so that a fresh output and pointer tables
can be allocated inside torch.compile/CUDA graph capture without a host copy.
The metadata launch is part of the operator and full-model timing contract.
"""

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys

import torch
import triton
import triton.language as tl

from gemm_shapes import SHAPES
from grouped_gemm_plans import PLANS, runtime_kernel


MAIN_SHAPES = {(s.m, s.n, s.k): s.name for s in SHAPES if s.flydsl_selected}
SMALL_SHAPES = {
    (512, 6144, 6144),
    (512, 6144, 18432),
    (512, 6144, 15360),
    (3600, 128, 6144),
}
REFERENCE_SHA256 = "491262080a139d64d1ef49d4ffa2f35cd270cee664d30f06cb57974573d60073"
_reference = None
_checked_launches = set()
_reported_routes = set()


def select_plan(shape, mode):
    if mode not in ("tlx_256", "tlx_hybrid"):
        raise ValueError(f"Unknown FLUX.2 TLX mode: {mode}")
    return PLANS["small_128x256" if mode == "tlx_hybrid" and shape in SMALL_SHAPES else "baseline_256"]


def load_reference():
    global _reference
    if _reference is None:
        path = Path(os.environ["FLUX2_TLX_REFERENCE"])
        if hashlib.sha256(path.read_bytes()).hexdigest() != REFERENCE_SHA256:
            raise RuntimeError("FLUX.2 grouped reference differs from the measured source")
        name = "triton.tlx.ops.kernels.grouped_gemm.flux2_sglang_bf16"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        _reference = module
    return _reference


@triton.jit
def _initialize_metadata(storage, a, b, c, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr):
    # Pointer tables begin at byte offsets0,16,32. Int32 size/stride tables
    # begin at offsets64,80. Each table retains16-byte base alignment.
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


def grouped_linear_2d(x, weight, plan):
    """Launch one native BF16 GEMM, including fresh graph-safe metadata."""
    m, k = x.shape
    n = weight.shape[0]
    if x.dtype != torch.bfloat16 or weight.dtype != x.dtype:
        raise ValueError("The measured adapter requires BF16 inputs")
    if x.stride() != (k, 1) or weight.stride() != (k, 1):
        raise ValueError("The measured adapter requires canonical row-major inputs")
    if x.device != weight.device or x.device.type != "cuda":
        raise ValueError("Inputs must share the target GPU")
    if min(m, n, k) <= 0 or k % 256:
        raise ValueError("The two-panel schedule requires positive sizes and K divisible by256")
    if x.data_ptr() % 16 or weight.data_ptr() % 16:
        raise ValueError("Inputs must have16-byte base alignment")
    module = load_reference()
    out = torch.empty((m, n), device=x.device, dtype=x.dtype)
    storage = torch.empty(16, device=x.device, dtype=torch.int64)
    ints = storage.view(torch.int32)
    tables = (storage[:1], storage[2:3], storage[4:5], ints[16:19], ints[20:23])
    cfg = plan.launch_config(256)
    cfg.update(K=k, NUM_SM=min(256, triton.cdiv(m, plan.block_m) * triton.cdiv(n, plan.block_n)),
               ALLOW_MN_TAILS=bool(m % plan.block_m or n % plan.block_n))
    prepared = (*tables, 1, cfg, [out])
    launch_key = (m, n, k, plan.name, x.device.index)
    if launch_key not in _checked_launches:
        kernel = runtime_kernel(module, prepared)
        if kernel.metadata.shared > 327680 or kernel.metadata.global_scratch_size:
            raise RuntimeError("Grouped launch exceeds the validated LDS/scratch budget")
        _checked_launches.add(launch_key)
    # Both launches use the current stream; the GEMM sees initialized metadata.
    _initialize_metadata[(1,)](storage, x, weight, out, m, n, k, num_warps=4)
    module._perf_fn(*prepared[:-1])
    return out


def try_linear(x, weight, bias, mode):
    """Replace only measured exact shapes; returnNone for the native route."""
    if x.ndim < 2 or weight.ndim != 2:
        return None
    shape = (x.numel() // x.shape[-1], weight.shape[0], x.shape[-1])
    if shape not in MAIN_SHAPES or x.dtype != torch.bfloat16 or weight.dtype != x.dtype:
        return None
    if bias is not None:
        raise RuntimeError(f"Unexpected bias on a measured FLUX.2 projection: {shape}")
    x_2d = x.reshape(-1, x.shape[-1])
    # Fail visibly if a targeted shape needs a layout outside the tested contract.
    # Do not hide lost coverage behind a fallback or an unmeasured input repack.
    plan = select_plan(shape, mode)
    out = grouped_linear_2d(x_2d, weight, plan)
    route = (shape, plan.name)
    if route not in _reported_routes:
        print("FLUX2-TLX-ROUTE " + json.dumps(dict(case=MAIN_SHAPES[shape], shape=shape,
              plan=plan.name, input_stride=x_2d.stride(), weight_stride=weight.stride(),
              metadata_launch_included=True)), flush=True)
        _reported_routes.add(route)
    return out.view(*x.shape[:-1], weight.shape[0])
