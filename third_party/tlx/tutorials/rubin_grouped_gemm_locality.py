"""Die-local bf16 grouped GEMM on Rubin (VR200), in one launch.

``rubin_grouped_gemm_die_split.py`` gets the same placement with two launches,
one per die on a green context; this tutorial needs no green contexts.

Rubin is two dies; CUDA exposes them as two locality domains, each with its own
HBM and 106 SMs. A default allocation is spread over both dies and a default
launch runs on every SM, so about half of all traffic crosses the die-to-die
link. Here the first half of the experts' x, w and y live in die 0's HBM and the
second half in die 1's, and the sm107 grouped GEMM runs with locality
scheduling: each CTA reads ``tlx.locality_domain_id()`` and claims only tiles of
the experts on its own die.

Each operand is still one contiguous tensor, so the kernel keeps its fused
full-domain TMA descriptors: one virtual address range is backed by die 0's
memory for its first part and die 1's for the rest. The installed cuda.bindings
predates 13.4, so torch.cuda.LocalizedAllocator is unavailable and the driver
is called through ctypes. ``tlx.locality_domain_id()`` needs a PTX 9.5 (CUDA
13.5) ptxas, e.g. ``TRITON_PTXAS_PATH=/usr/local/cuda-13.5/bin/ptxas``.

    python rubin_grouped_gemm_locality.py 64,128,8192,4096 16,2048,6144,12288
"""

import argparse
import ctypes
import json
import statistics
from ctypes import Structure, Union, byref, c_int, c_size_t, c_ubyte, c_uint64, c_ushort, c_void_p

import pytest
import torch
import triton
from triton._internal_testing import is_rubin
from triton.backends.nvidia.compiler import get_ptxas, ptx_get_version

_CU_MEM_LOCATION_TYPE_DEVICE = 1
_CU_MEM_LOCATION_TYPE_DEVICE_LOCALITY_DOMAIN = 6
_CU_MEM_ALLOCATION_TYPE_PINNED = 1
_CU_MEM_ACCESS_FLAGS_PROT_READWRITE = 3
_CU_DEVICE_ATTRIBUTE_LOCALITY_DOMAIN_COUNT = 149


class _Localized(Structure):
    _fields_ = [("deviceId", c_ubyte), ("localityDomainId", c_ubyte)]


class _LocationId(Union):
    _fields_ = [("id", c_int), ("localized", _Localized)]


class _MemLocation(Structure):
    _anonymous_ = ("u", )
    _fields_ = [("type", c_int), ("u", _LocationId)]


class _AllocFlags(Structure):
    _fields_ = [("compressionType", c_ubyte), ("gpuDirectRDMACapable", c_ubyte), ("usage", c_ushort),
                ("reserved", c_ubyte * 4)]


class _MemAllocationProp(Structure):
    _fields_ = [("type", c_int), ("requestedHandleTypes", c_int), ("location", _MemLocation),
                ("win32HandleMetaData", c_void_p), ("allocFlags", _AllocFlags)]


class _MemAccessDesc(Structure):
    _fields_ = [("location", _MemLocation), ("flags", c_int)]


def _driver():
    return ctypes.CDLL("libcuda.so.1")


def _check(rc, what):
    if rc != 0:
        raise RuntimeError(f"{what} failed with CUresult {rc}")


def num_locality_domains(index=0):
    cu = _driver()
    dev, count = c_int(), c_int()
    _check(cu.cuDeviceGet(byref(dev), index), "cuDeviceGet")
    _check(cu.cuDeviceGetAttribute(byref(count), _CU_DEVICE_ATTRIBUTE_LOCALITY_DOMAIN_COUNT, dev),
           "cuDeviceGetAttribute")
    return count.value


def _has_ptx95():
    return ptx_get_version(get_ptxas(107).version) >= 95


def _domain_prop(domain, index):
    prop = _MemAllocationProp()
    prop.type = _CU_MEM_ALLOCATION_TYPE_PINNED
    prop.location.type = _CU_MEM_LOCATION_TYPE_DEVICE_LOCALITY_DOMAIN
    prop.location.localized.deviceId = index
    prop.location.localized.localityDomainId = domain
    return prop


class _SplitMapping:
    """One virtual range: the first ``head_bytes`` (rounded up to the mapping granularity) are
    backed by memory of locality domain ``domains[0]``, the rest by ``domains[1]``."""

    def __init__(self, nbytes, head_bytes, domains, index):
        cu = _driver()
        granularity = c_size_t()
        _check(cu.cuMemGetAllocationGranularity(byref(granularity), byref(_domain_prop(domains[0], index)), 0),
               "cuMemGetAllocationGranularity")
        g = granularity.value
        self.size = triton.cdiv(nbytes, g) * g
        head = min(triton.cdiv(head_bytes, g) * g, self.size)
        self.ptr = c_uint64()
        _check(cu.cuMemAddressReserve(byref(self.ptr), c_size_t(self.size), c_size_t(0), c_uint64(0), c_uint64(0)),
               "cuMemAddressReserve")
        self.pieces = []
        for domain, offset, size in ((domains[0], 0, head), (domains[1], head, self.size - head)):
            if size == 0:
                continue
            handle = c_uint64()
            _check(cu.cuMemCreate(byref(handle), c_size_t(size), byref(_domain_prop(domain, index)), c_uint64(0)),
                   "cuMemCreate")
            _check(cu.cuMemMap(c_uint64(self.ptr.value + offset), c_size_t(size), c_size_t(0), handle, c_uint64(0)),
                   "cuMemMap")
            self.pieces.append((offset, size, handle))
        access = _MemAccessDesc()
        access.location.type = _CU_MEM_LOCATION_TYPE_DEVICE
        access.location.id = index
        access.flags = _CU_MEM_ACCESS_FLAGS_PROT_READWRITE
        _check(cu.cuMemSetAccess(self.ptr, c_size_t(self.size), byref(access), c_size_t(1)), "cuMemSetAccess")
        self.__cuda_array_interface__ = {
            "shape": (nbytes, ), "typestr": "|u1", "data": (self.ptr.value, False), "version": 3
        }

    def __del__(self):
        cu = _driver()
        torch.cuda.synchronize()
        for offset, size, handle in self.pieces:
            cu.cuMemUnmap(c_uint64(self.ptr.value + offset), c_size_t(size))
            cu.cuMemRelease(handle)
        cu.cuMemAddressFree(self.ptr, c_size_t(self.size))


def split_domain_empty(shape, dtype, head_rows, domains=(0, 1), index=0):
    """Like torch.empty, with the first ``head_rows`` rows (dim 0) on ``domains[0]`` and the rest on
    ``domains[1]``. Rows are split at the mapping granularity (2 MiB), so up to one page around the
    boundary lands on ``domains[0]``."""
    shape = torch.Size(shape)
    row_bytes = shape[1:].numel() * dtype.itemsize
    mapping = _SplitMapping(shape.numel() * dtype.itemsize, head_rows * row_bytes, domains, index)
    t = torch.as_tensor(mapping, device=f"cuda:{index}").view(dtype).view(shape)
    t._split_mapping = mapping
    return t


class GroupedGemm:
    """y[g] = x[g] @ w[g].T for G equal-M experts, through the sm107 kernel's fused-descriptor path.

    ``memory``: "default" for torch allocations, "local" for experts [0, G/2) on die 0 and the rest on
    die 1, "crossed" for the reverse placement.
    """

    def __init__(self, x, w, M, memory="default"):
        G, N, K = w.shape
        self.G, self.M, self.N, self.K = G, M, N, K
        self.die0_groups = G // 2
        if memory == "default":
            self.x, self.w = x, w
            self.y = torch.empty(G * M, N, device=x.device, dtype=x.dtype)
        else:
            domains = (0, 1) if memory == "local" else (1, 0)
            self.x = split_domain_empty((G * M, K), x.dtype, self.die0_groups * M, domains)
            self.w = split_domain_empty((G, N, K), w.dtype, self.die0_groups, domains)
            self.y = split_domain_empty((G * M, N), x.dtype, self.die0_groups * M, domains)
            self.x.copy_(x)
            self.w.copy_(w)
        dev = x.device
        elem = x.element_size()
        self.args = (
            torch.tensor([self.x.data_ptr() + g * M * K * elem for g in range(G)], dtype=torch.int64, device=dev),
            torch.tensor([self.w.data_ptr() + g * N * K * elem for g in range(G)], dtype=torch.int64, device=dev),
            torch.tensor([self.y.data_ptr() + g * M * N * elem for g in range(G)], dtype=torch.int64, device=dev),
            torch.tensor([M, N, K] * G, dtype=torch.int32, device=dev),
            torch.tensor([K, K, N] * G, dtype=torch.int32, device=dev),
            G,
        )

    def launcher(self, config, locality, static=False, num_sms=None):
        """``static`` gives each cluster a fixed stride through its domain's tiles instead of
        claiming tiles from a per-domain counter."""
        from triton.tlx.ops.kernels.grouped_gemm import sm107

        split = sm107._locality_split([(self.M, self.N, self.K)] * self.G, config, self.die0_groups)
        sources = (self.x, self.w.view(self.G * self.N, self.K), self.y)

        def launch():
            sm107._launch_grouped_gemm(*self.args, config, self.x.dtype, sources, True, num_sms=num_sms,
                                       locality_split=split if locality else None, static_locality=static)

        return launch


def gpu_time_ms(launch, iters):
    """GPU time per launch of back-to-back launches queued behind a sleep, hiding launch overhead."""
    launch()
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    torch.cuda._sleep(20_000_000)
    start.record()
    for _ in range(iters):
        launch()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / iters


def _dynamic_candidates():
    """Every autotune config, 1-CTA and 2-CTA, on the dynamic scheduler that locality scheduling extends.
    A 2-CTA cluster never spans two locality domains, so its claiming CTA's domain is the cluster's."""
    from triton.tlx.ops.kernels.grouped_gemm import sm107

    return {(name if config["DYNAMIC"] else f"d_{name}"): {**config, "DYNAMIC": True}
            for name, config in sm107._AUTOTUNE_CONFIGS.items()}


def _locality_candidates(static):
    """Dynamic locality claims tiles per domain, so every config runs on the dynamic scheduler.
    Static locality takes the autotune configs as they are: a static config strides through its
    domain without the dynamic scheduler's tile ring."""
    from triton.tlx.ops.kernels.grouped_gemm import sm107

    return dict(sm107._AUTOTUNE_CONFIGS) if static else _dynamic_candidates()


def _best(configs, make_launch, iters):
    times = {}
    for name, config in configs.items():
        try:
            times[name] = gpu_time_ms(make_launch(config), iters)
        except triton.runtime.errors.OutOfResources:
            continue
    return min(times, key=times.get)


def _reference(x, w, M):
    return torch.cat([x[g * M:(g + 1) * M].float() @ w[g].float().T for g in range(w.shape[0])])


@pytest.mark.skipif(not is_rubin() or num_locality_domains() < 2, reason="Need a multi-domain Rubin GPU")
@pytest.mark.skipif(is_rubin() and not _has_ptx95(), reason="Need a PTX 9.5 ptxas")
@pytest.mark.parametrize("G,M,N,K", [(4, 128, 1024, 512), (5, 256, 768, 1024), (16, 128, 2048, 4096)])
@pytest.mark.parametrize("memory", ["local", "crossed"])
@pytest.mark.parametrize("static", [False, True])
def test_locality_grouped_gemm(G, M, N, K, memory, static):
    torch.manual_seed(0)
    x = torch.randn(G * M, K, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(G, N, K, device="cuda", dtype=torch.bfloat16) / K**0.5
    gemm = GroupedGemm(x, w, M, memory)
    for config in _locality_candidates(static).values():
        gemm.y.zero_()
        gemm.launcher(config, locality=True, static=static)()
        torch.cuda.synchronize()
        torch.testing.assert_close(gemm.y.float(), _reference(x, w, M), atol=2e-2, rtol=2e-2)


@pytest.mark.skipif(not is_rubin() or num_locality_domains() < 2, reason="Need a multi-domain Rubin GPU")
@pytest.mark.skipif(is_rubin() and not _has_ptx95(), reason="Need a PTX 9.5 ptxas")
@pytest.mark.parametrize("num_sms", [4, 8, 12])
def test_static_locality_covers_uneven_placement(num_sms):
    """With few CTAs the domains rarely get equal shares, so clusters move to the other domain's
    free slots; every tile must still be computed exactly once."""
    torch.manual_seed(0)
    G, M, N, K = 6, 256, 1024, 512
    x = torch.randn(G * M, K, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(G, N, K, device="cuda", dtype=torch.bfloat16) / K**0.5
    gemm = GroupedGemm(x, w, M, "local")
    for config in _locality_candidates(static=True).values():
        gemm.y.zero_()
        gemm.launcher(config, locality=True, static=True, num_sms=num_sms)()
        torch.cuda.synchronize()
        torch.testing.assert_close(gemm.y.float(), _reference(x, w, M), atol=2e-2, rtol=2e-2)


@pytest.mark.skipif(not is_rubin() or num_locality_domains() < 2, reason="Need a multi-domain Rubin GPU")
@pytest.mark.skipif(is_rubin() and not _has_ptx95(), reason="Need a PTX 9.5 ptxas")
@pytest.mark.parametrize("num_sms", [1, 2, 3])
def test_dynamic_locality_covers_an_empty_domain(num_sms):
    """With one or a few CTAs a domain can get none; CTAs that run out of their own domain's tiles
    take the other domain's, so every tile must still be computed exactly once."""
    torch.manual_seed(0)
    G, M, N, K = 6, 256, 1024, 512
    x = torch.randn(G * M, K, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(G, N, K, device="cuda", dtype=torch.bfloat16) / K**0.5
    gemm = GroupedGemm(x, w, M, "local")
    for config in _locality_candidates(static=False).values():
        if config["NUM_CTAS"] > num_sms:
            continue
        gemm.y.zero_()
        gemm.launcher(config, locality=True, num_sms=num_sms)()
        torch.cuda.synchronize()
        torch.testing.assert_close(gemm.y.float(), _reference(x, w, M), atol=2e-2, rtol=2e-2)


def benchmark(shape, iters, rounds):
    from triton.tlx.ops.kernels.grouped_gemm import sm107

    G, M, N, K = shape
    x = torch.randn(G * M, K, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(G, N, K, device="cuda", dtype=torch.bfloat16) / K**0.5
    default = GroupedGemm(x, w, M)
    local = GroupedGemm(x, w, M, "local")
    crossed = GroupedGemm(x, w, M, "crossed")
    full_sms = torch.cuda.get_device_properties(0).multi_processor_count
    base_configs = {n: sm107._AUTOTUNE_CONFIGS[n] for n in sm107._autotune_candidates([(M, N, K)] * G, full_sms)}

    base_name = _best(base_configs, lambda c: default.launcher(c, False), iters // 2)
    # Each candidate under both locality schedules: per-tile claims or a fixed stride per cluster.
    loc_configs = {
        f"{name}{'_static' if static else ''}": (config, static)
        for static in (False, True)
        for name, config in _locality_candidates(static).items()
    }
    local_name = _best(loc_configs, lambda cs: local.launcher(cs[0], True, static=cs[1]), iters // 2)
    local_cfg, local_static = loc_configs[local_name]
    launches = {
        "base": default.launcher(base_configs[base_name], False),
        "locality": local.launcher(local_cfg, True, static=local_static),
        # Controls with the same config: die-local memory without locality scheduling, and locality
        # scheduling with each half's memory on the other die.
        "local_mem_only": local.launcher(local_cfg, False),
        "crossed": crossed.launcher(local_cfg, True, static=local_static),
    }
    for launch in launches.values():
        launch()
    torch.cuda.synchronize()
    ref = _reference(x, w, M)
    for gemm in (default, local, crossed):
        torch.testing.assert_close(gemm.y.float(), ref, atol=2e-2, rtol=2e-2)

    times = {name: [] for name in launches}
    for _ in range(rounds):
        for name, launch in launches.items():
            times[name].append(gpu_time_ms(launch, iters))
    rec = {"shape": ",".join(map(str, shape)), "base_cfg": base_name, "locality_cfg": local_name}
    for name, ts in times.items():
        rec[f"{name}_ms"] = round(statistics.median(ts), 4)
    rec["locality_speedup"] = round(rec["base_ms"] / rec["locality_ms"], 3)
    return rec


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--iters", type=int, default=30)
    parser.add_argument("--rounds", type=int, default=7)
    parser.add_argument("shapes", nargs="+", help="G,M,N,K with M a multiple of 128")
    args = parser.parse_args()
    torch.cuda.init()
    if num_locality_domains() < 2:
        raise SystemExit("needs a GPU with two locality domains (Rubin)")
    if not _has_ptx95():
        raise SystemExit("tlx.locality_domain_id needs a PTX 9.5 ptxas: set TRITON_PTXAS_PATH to CUDA 13.5's ptxas")
    for spec in args.shapes:
        print(json.dumps(benchmark(tuple(int(v) for v in spec.split(",")), args.iters, args.rounds)), flush=True)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
