"""Rubin (SM107) TLX tests: PTX checks that launch nothing, plus runtime checks that need an SM107 GPU."""
import ctypes
import re

import pytest
import torch
import triton
import triton.language as tl
import triton.language.extra.tlx as tlx
from triton._C.libtriton import ir
from triton._internal_testing import is_rubin
from triton.backends.compiler import GPUTarget
from triton.backends.nvidia.compiler import get_ptxas, ptx_get_version
from triton.compiler import ASTSource
from triton.compiler.compiler import make_backend


def _compile_to_ptx(kernel, signature, constexprs, capability, ptx_version=None):
    # Stop at PTX: Rubin-only PTX needs a PTX 9.4 assembler for sm_107a.
    target = GPUTarget("cuda", capability, 32)
    src = ASTSource(
        fn=kernel,
        signature=signature,
        constexprs=constexprs,
        attrs={(i, ): [("tt.divisibility", 16)]
               for i in range(len(signature))},
    )
    backend = make_backend(target)
    options = backend.parse_options({"num_warps": 4, "ptx_version": ptx_version, **src.parse_options()})
    context = ir.context()
    ir.load_dialects(context)
    backend.load_dialects(context)
    module = src.make_ir(target, options, backend.get_codegen_implementation(options), backend.get_module_map(),
                         context)
    metadata = {"target": target, **options.__dict__}
    stages = {}
    backend.add_stages(stages, options, src.language)
    for stage_name, compile_stage in stages.items():
        module = compile_stage(module, metadata)
        if stage_name == "ptx":
            return module
    raise AssertionError("no ptx stage")


@triton.jit
def _shared_b_dots_kernel(a_ptr, b_ptr, c_ptr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    offs_m = tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    a0_smem = tlx.local_view(tlx.local_alloc((BLOCK_M, BLOCK_K), tl.float16, tl.constexpr(1)), 0)
    a1_smem = tlx.local_view(tlx.local_alloc((BLOCK_M, BLOCK_K), tl.float16, tl.constexpr(1)), 0)
    b_smem = tlx.local_view(tlx.local_alloc((BLOCK_K, BLOCK_N), tl.float16, tl.constexpr(1)), 0)
    a_ptrs = a_ptr + offs_m[:, None] * BLOCK_K + offs_k[None, :]
    tlx.async_load(a_ptrs, a0_smem)
    tlx.async_load(a_ptrs + BLOCK_M * BLOCK_K, a1_smem)
    tlx.async_load(b_ptr + offs_k[:, None] * BLOCK_N + offs_n[None, :], b_smem)
    tlx.async_load_commit_group()
    tlx.async_load_wait_group(tl.constexpr(0))

    acc = tlx.local_alloc((BLOCK_M, BLOCK_N), tl.float32, tl.constexpr(2), tlx.storage_kind.tmem)
    acc0 = tlx.local_view(acc, 0)
    acc1 = tlx.local_view(acc, 1)
    bar = tlx.local_view(tlx.alloc_barriers(tl.constexpr(1)), 0)
    # Rows [0, M) and [M, 2M) of one 2M x N product: different A, same B.
    tlx.async_dot(a0_smem, b_smem, acc0, use_acc=False, mBarriers=[], force_async=True)
    tlx.async_dot(a1_smem, b_smem, acc1, use_acc=False, mBarriers=[bar])
    tlx.barrier_wait(bar, tl.constexpr(0))

    c_ptrs = c_ptr + offs_m[:, None] * BLOCK_N + offs_n[None, :]
    tl.store(c_ptrs, tlx.local_load(acc0))
    tl.store(c_ptrs + BLOCK_M * BLOCK_N, tlx.local_load(acc1))


def _compile_shared_b_dots(capability):
    return _compile_to_ptx(
        _shared_b_dots_kernel,
        {"a_ptr": "*fp16", "b_ptr": "*fp16", "c_ptr": "*fp32"},
        {"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 32},
        capability,
    )


def _collectors(ptx):
    # (A action, B action) per f16 tcgen05.mma, whatever order the modifiers come in.
    def action(modifiers, operand):
        match = re.search(rf"\.collector::{operand}::(\w+)", modifiers)
        return match.group(1) if match else ""

    return [(action(m, "a"), action(m, "b")) for m in re.findall(r"tcgen05\.mma\.cta_group::1\.kind::f16(\S*)\s", ptx)]


def test_shared_b_dots_use_b_collector_on_sm107():
    ptx = _compile_shared_b_dots(107)
    assert ".target sm_107a" in ptx
    # Each 16-wide K slice: fill B for the first dot, last-use it for the second.
    assert _collectors(ptx) == [("", "fill"), ("", "lastuse")] * 2


@pytest.mark.parametrize("capability", [100, 103])
def test_shared_b_dots_skip_b_collector_before_sm107(capability):
    ptx = _compile_shared_b_dots(capability)
    assert ".collector::b" not in ptx
    assert _collectors(ptx) == [("", "")] * 4


@triton.jit
def _locality_domain_id_kernel(out_ptr):
    tl.store(out_ptr + tl.program_id(0), tlx.locality_domain_id())


@pytest.mark.parametrize("capability", [100, 103, 107])
def test_locality_domain_id_reads_special_register(capability):
    ptx = _compile_to_ptx(_locality_domain_id_kernel, {"out_ptr": "*i32"}, {}, capability, ptx_version=95)
    assert len(re.findall(r"mov\.u32\s+%r\d+, %locality_domain_id;", ptx)) == 1


@pytest.mark.parametrize("capability,ptx_version,message", [
    (90, 95, "requires an NVIDIA SM100\\+ target"),
    (107, 94, "requires PTX ISA 9.5"),
])
def test_locality_domain_id_rejects_unsupported_target(capability, ptx_version, message):
    with pytest.raises(triton.CompilationError, match=message):
        _compile_to_ptx(_locality_domain_id_kernel, {"out_ptr": "*i32"}, {}, capability, ptx_version=ptx_version)


def _num_locality_domains(device):
    # Ask the driver: torch.cuda.green_contexts reports 1 when cuda.bindings predates 13.4.
    cuda = ctypes.CDLL("libcuda.so.1")
    dev, count = ctypes.c_int(), ctypes.c_int()
    assert cuda.cuDeviceGet(ctypes.byref(dev), torch.device(device).index or 0) == 0
    assert cuda.cuDeviceGetAttribute(ctypes.byref(count), 149, dev) == 0  # CU_DEVICE_ATTRIBUTE_LOCALITY_DOMAIN_COUNT
    return count.value


@pytest.mark.skipif(not is_rubin(), reason="Need Rubin")
@pytest.mark.skipif(is_rubin() and ptx_get_version(get_ptxas(107).version) < 95, reason="Need a PTX 9.5 ptxas")
def test_locality_domain_id_executes_on_sm107(device):
    # Enough CTAs that every SM, and so every locality domain, runs at least one.
    num_ctas = 8 * torch.cuda.get_device_properties(device).multi_processor_count
    out = torch.full((num_ctas, ), -1, dtype=torch.int32, device=device)
    _locality_domain_id_kernel[(num_ctas, )](out)
    assert set(out.tolist()) == set(range(_num_locality_domains(device)))
