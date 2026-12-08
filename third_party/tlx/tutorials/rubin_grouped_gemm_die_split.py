"""Die-local bf16 grouped GEMM on Rubin (VR200).

Rubin is two dies; CUDA exposes them as two locality domains, each with its own
HBM and 100 SMs (106 with supplemental SMs). A default allocation is spread over
both dies and a default launch runs on every SM, so about half of all traffic
crosses the die-to-die link. This tutorial splits the experts in half, puts each
half's x, w and y in one die's HBM, and runs that half on a green context
holding the same die's SMs, both halves concurrently. The kernel is the
unchanged sm107 TLX grouped GEMM; only its grid is capped to the die's SMs.

The installed cuda.bindings predates 13.4, so torch.cuda.LocalizedAllocator and
SMPartition.split(locality_domain_ids=...) are unavailable; the driver is called
through ctypes instead. torch's split also has no supplemental-SM option.

    python rubin_grouped_gemm_die_split.py 64,128,8192,4096 16,2048,6144,12288
"""

import argparse
import ctypes
import json
import statistics
import weakref
from ctypes import Structure, Union, byref, c_int, c_size_t, c_ubyte, c_uint, c_uint64, c_ushort, c_void_p

import pytest
import torch
import triton
from triton._internal_testing import is_rubin
from triton.tlx.ops.kernels.grouped_gemm import sm107

_CU_MEM_LOCATION_TYPE_DEVICE = 1
_CU_MEM_LOCATION_TYPE_DEVICE_LOCALITY_DOMAIN = 6
_CU_MEM_ALLOCATION_TYPE_PINNED = 1
_CU_MEM_ACCESS_FLAGS_PROT_READWRITE = 3
_CU_DEVICE_ATTRIBUTE_LOCALITY_DOMAIN_COUNT = 149
_CU_DEV_RESOURCE_TYPE_SM = 1
_GROUP_LOCALITY_DOMAIN_ID = 0x2
_GROUP_LOCALITY_DOMAIN_SUPPLEMENTAL_SMS = 0x4
_CU_STREAM_NON_BLOCKING = 1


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


class _SmResource(Structure):
    _fields_ = [("smCount", c_uint), ("minSmPartitionSize", c_uint), ("smCoscheduledAlignment", c_uint),
                ("flags", c_uint), ("localityDomainId", c_uint)]


class _ResourceUnion(Union):
    _fields_ = [("sm", _SmResource), ("_oversize", c_ubyte * 40)]


class _DevResource(Structure):
    _fields_ = [("type", c_int), ("_pad", c_ubyte * 92), ("u", _ResourceUnion), ("nextResource", c_void_p)]


class _SmGroupParams(Structure):
    _fields_ = [("smCount", c_uint), ("coscheduledSmCount", c_uint), ("preferredCoscheduledSmCount", c_uint),
                ("flags", c_uint), ("localityDomainId", c_uint), ("reserved", c_uint * 11)]


def _driver():
    return ctypes.CDLL("libcuda.so.1")


def _check(rc, what):
    if rc != 0:
        raise RuntimeError(f"{what} failed with CUresult {rc}")


def _cu_device(index):
    dev = c_int()
    _check(_driver().cuDeviceGet(byref(dev), index), "cuDeviceGet")
    return dev


def num_locality_domains(index=0):
    count = c_int()
    _check(_driver().cuDeviceGetAttribute(byref(count), _CU_DEVICE_ATTRIBUTE_LOCALITY_DOMAIN_COUNT, _cu_device(index)),
           "cuDeviceGetAttribute")
    return count.value


class _DomainMapping:
    """Physical memory on one locality domain, mapped for the device and exposed to torch."""

    def __init__(self, nbytes, domain, index):
        cu = _driver()
        prop = _MemAllocationProp()
        prop.type = _CU_MEM_ALLOCATION_TYPE_PINNED
        prop.location.type = _CU_MEM_LOCATION_TYPE_DEVICE_LOCALITY_DOMAIN
        prop.location.localized.deviceId = index
        prop.location.localized.localityDomainId = domain
        granularity = c_size_t()
        _check(cu.cuMemGetAllocationGranularity(byref(granularity), byref(prop), 0), "cuMemGetAllocationGranularity")
        self.size = triton.cdiv(nbytes, granularity.value) * granularity.value
        self.handle = c_uint64()
        _check(cu.cuMemCreate(byref(self.handle), c_size_t(self.size), byref(prop), c_uint64(0)), "cuMemCreate")
        self.ptr = c_uint64()
        _check(cu.cuMemAddressReserve(byref(self.ptr), c_size_t(self.size), c_size_t(0), c_uint64(0), c_uint64(0)),
               "cuMemAddressReserve")
        _check(cu.cuMemMap(self.ptr, c_size_t(self.size), c_size_t(0), self.handle, c_uint64(0)), "cuMemMap")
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
        cu.cuMemUnmap(self.ptr, c_size_t(self.size))
        cu.cuMemAddressFree(self.ptr, c_size_t(self.size))
        cu.cuMemRelease(self.handle)


def domain_empty(shape, dtype, domain, index=0):
    """Like torch.empty, but backed by HBM of one locality domain."""
    nbytes = torch.Size(shape).numel() * dtype.itemsize
    mapping = _DomainMapping(nbytes, domain, index)
    t = torch.as_tensor(mapping, device=f"cuda:{index}").view(dtype).view(shape)
    t._domain_mapping = mapping
    return t


def _destroy_green_stream(green, stream):
    cu = _driver()
    _check(cu.cuStreamSynchronize(stream), "cuStreamSynchronize")
    _check(cu.cuStreamDestroy_v2(stream), "cuStreamDestroy")
    _check(cu.cuGreenCtxDestroy(green), "cuGreenCtxDestroy")


def domain_stream(domain, index=0):
    """Return (stream, sm_count) for a green context holding every SM of one locality domain.
    The green context and its stream are destroyed when the returned stream is."""
    cu = _driver()
    dev = _cu_device(index)
    device_sms = _DevResource()
    _check(cu.cuDeviceGetDevResource(dev, byref(device_sms), _CU_DEV_RESOURCE_TYPE_SM), "cuDeviceGetDevResource")
    params = _SmGroupParams(coscheduledSmCount=2, localityDomainId=domain,
                            flags=_GROUP_LOCALITY_DOMAIN_ID | _GROUP_LOCALITY_DOMAIN_SUPPLEMENTAL_SMS)
    group, rest = _DevResource(), _DevResource()
    _check(cu.cuDevSmResourceSplit(byref(group), c_uint(1), byref(device_sms), byref(rest), c_uint(0), byref(params)),
           "cuDevSmResourceSplit")
    desc, green, stream = c_void_p(), c_void_p(), c_void_p()
    _check(cu.cuDevResourceGenerateDesc(byref(desc), byref(group), c_uint(1)), "cuDevResourceGenerateDesc")
    _check(cu.cuGreenCtxCreate(byref(green), desc, dev, c_uint(1)), "cuGreenCtxCreate")
    _check(cu.cuGreenCtxStreamCreate(byref(stream), green, c_uint(_CU_STREAM_NON_BLOCKING), c_int(0)),
           "cuGreenCtxStreamCreate")
    s = torch.cuda.ExternalStream(stream.value, device=torch.device("cuda", index))
    # ExternalStream destroys neither the stream nor its green context.
    weakref.finalize(s, _destroy_green_stream, green, stream)
    return s, group.u.sm.smCount


def _grouped_gemm_launcher(x, w, y, M, config, num_sms):
    """Launch y[g] = x[g] @ w[g].T for equal-M groups stored contiguously, on num_sms SMs."""
    G, N, K = w.shape
    elem = x.element_size()
    dev = x.device
    a = torch.tensor([x.data_ptr() + g * M * K * elem for g in range(G)], dtype=torch.int64, device=dev)
    b = torch.tensor([w.data_ptr() + g * N * K * elem for g in range(G)], dtype=torch.int64, device=dev)
    c = torch.tensor([y.data_ptr() + g * M * N * elem for g in range(G)], dtype=torch.int64, device=dev)
    sizes = torch.tensor([M, N, K] * G, dtype=torch.int32, device=dev)
    lds = torch.tensor([K, K, N] * G, dtype=torch.int32, device=dev)
    sources = (x, w.view(G * N, K), y)

    def launch():
        sm107._launch_grouped_gemm(a, b, c, sizes, lds, G, config, x.dtype, sources, True, num_sms=num_sms)

    return launch


class DieSplitGroupedGemm:
    """Experts [0, G/2) on die 0 and [G/2, G) on die 1, each half on its own die's SMs."""

    def __init__(self, x, w, M, streams, config, memory_domains=(0, 1)):
        G, N, K = w.shape
        H = G // 2
        self.streams = streams
        self.halves = []
        self.launches = []
        for die, (stream, num_sms) in enumerate(streams):
            home = memory_domains[die]
            xd = domain_empty((H * M, K), x.dtype, home)
            wd = domain_empty((H, N, K), w.dtype, home)
            yd = domain_empty((H * M, N), x.dtype, home)
            xd.copy_(x[die * H * M:(die + 1) * H * M])
            wd.copy_(w[die * H:(die + 1) * H])
            # The green-context streams are non-blocking, so order the copies before their launches.
            stream.wait_stream(torch.cuda.current_stream())
            self.halves.append((xd, wd, yd))
            self.launches.append((stream, _grouped_gemm_launcher(xd, wd, yd, M, config, num_sms)))

    def jobs(self):
        return self.launches

    def output(self):
        return torch.cat([yd for _, _, yd in self.halves])


def gpu_span_ms(jobs, iters):
    """GPU time per iteration of concurrently queued (stream, launch) jobs, with launch overhead hidden."""
    main = torch.cuda.current_stream()
    for stream, launch in jobs:
        with torch.cuda.stream(stream):
            launch()
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    torch.cuda._sleep(20_000_000)
    start.record(main)
    for stream, _ in jobs:
        stream.wait_event(start)
    for _ in range(iters):
        for stream, launch in jobs:
            with torch.cuda.stream(stream):
                launch()
    for stream, _ in jobs:
        main.wait_stream(stream)
    end.record(main)
    end.synchronize()
    return start.elapsed_time(end) / iters


def _best_config(candidates, make_jobs, iters):
    times = {}
    for name in candidates:
        try:
            times[name] = gpu_span_ms(make_jobs(sm107._AUTOTUNE_CONFIGS[name]), iters)
        except triton.runtime.errors.OutOfResources:
            continue
    return min(times, key=times.get)


def _reference(x, w, M):
    G = w.shape[0]
    return torch.cat([x[g * M:(g + 1) * M].float() @ w[g].float().T for g in range(G)])


@pytest.mark.skipif(not is_rubin() or num_locality_domains() < 2, reason="Need a multi-domain Rubin GPU")
@pytest.mark.parametrize("G,M,N,K", [(4, 128, 1024, 512), (8, 256, 768, 1024)])
def test_die_split_grouped_gemm(G, M, N, K):
    torch.manual_seed(0)
    x = torch.randn(G * M, K, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(G, N, K, device="cuda", dtype=torch.bfloat16) / K**0.5
    split = DieSplitGroupedGemm(x, w, M, [domain_stream(d) for d in (0, 1)], sm107._AUTOTUNE_CONFIGS["c1_s4_c2_bfirst"])
    gpu_span_ms(split.jobs(), 1)
    torch.cuda.synchronize()
    torch.testing.assert_close(split.output().float(), _reference(x, w, M), atol=2e-2, rtol=2e-2)


def benchmark(shape, streams, iters, rounds):
    G, M, N, K = shape
    x = torch.randn(G * M, K, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(G, N, K, device="cuda", dtype=torch.bfloat16) / K**0.5
    y = torch.empty(G * M, N, device="cuda", dtype=torch.bfloat16)
    full_sms = torch.cuda.get_device_properties(0).multi_processor_count
    die_sms = min(n for _, n in streams)
    main = torch.cuda.current_stream()

    base_cfg = _best_config(sm107._autotune_candidates([(M, N, K)] * G, full_sms),
                            lambda c: [(main, _grouped_gemm_launcher(x, w, y, M, c, full_sms))], iters // 2)
    split_cfg = _best_config(sm107._autotune_candidates([(M, N, K)] * (G // 2), die_sms),
                             lambda c: DieSplitGroupedGemm(x, w, M, streams, c).jobs(), iters // 2)
    split = DieSplitGroupedGemm(x, w, M, streams, sm107._AUTOTUNE_CONFIGS[split_cfg])
    # Same launches with each half's memory on the other die: isolates the locality effect.
    crossed = DieSplitGroupedGemm(x, w, M, streams, sm107._AUTOTUNE_CONFIGS[split_cfg], memory_domains=(1, 0))
    jobs = {
        "base": [(main, _grouped_gemm_launcher(x, w, y, M, sm107._AUTOTUNE_CONFIGS[base_cfg], full_sms))],
        "split": split.jobs(),
        "split_crossed": crossed.jobs(),
    }
    for j in jobs.values():
        gpu_span_ms(j, 1)
    torch.cuda.synchronize()
    ref = _reference(x, w, M)
    torch.testing.assert_close(y.float(), ref, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(split.output().float(), ref, atol=2e-2, rtol=2e-2)

    times = {name: [] for name in jobs}
    for _ in range(rounds):
        for name, j in jobs.items():
            times[name].append(gpu_span_ms(j, iters))
    rec = {"shape": ",".join(map(str, shape)), "base_cfg": base_cfg, "split_cfg": split_cfg, "die_sms": die_sms}
    for name, ts in times.items():
        rec[f"{name}_ms"] = round(statistics.median(ts), 4)
    rec["split_speedup"] = round(rec["base_ms"] / rec["split_ms"], 3)
    return rec


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--iters", type=int, default=30)
    parser.add_argument("--rounds", type=int, default=7)
    parser.add_argument("shapes", nargs="+", help="G,M,N,K with G even and M a multiple of 128")
    args = parser.parse_args()
    torch.cuda.init()
    if num_locality_domains() < 2:
        raise SystemExit("needs a GPU with two locality domains (Rubin)")
    streams = [domain_stream(d) for d in (0, 1)]
    for spec in args.shapes:
        shape = tuple(int(v) for v in spec.split(","))
        print(json.dumps(benchmark(shape, streams, args.iters, args.rounds)), flush=True)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
