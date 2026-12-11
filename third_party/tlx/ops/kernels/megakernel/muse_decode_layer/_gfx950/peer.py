"""HIP IPC buffers shared by eight local xGMI peers."""

import ctypes as C
from functools import lru_cache

import torch
import torch.distributed as dist

WORLD = 8
XGMI_LINK = 4  # HSA_AMD_LINK_INFO_TYPE_XGMI
UNCACHED = 3  # hipDeviceMallocUncached
LAZY_PEER_ACCESS = 1  # hipIpcMemLazyEnablePeerAccess
IPC_GRANULE = 2 * 1024 * 1024


class IpcHandle(C.Structure):
    _fields_ = [("data", C.c_ubyte * 64)]


@lru_cache(maxsize=1)
def hip_library():
    # Resolve the HIP runtime already loaded by PyTorch.
    with open("/proc/self/maps", encoding="utf-8") as maps:
        path = next((line.split()[-1] for line in maps if "/libamdhip64.so" in line), "libamdhip64.so")
    library = C.CDLL(path)
    signatures = {
        "hipDeviceCanAccessPeer": (C.POINTER(C.c_int), C.c_int, C.c_int),
        "hipExtGetLinkTypeAndHopCount": (C.c_int, C.c_int, C.POINTER(C.c_uint32), C.POINTER(C.c_uint32)),
        "hipExtMallocWithFlags": (C.POINTER(C.c_void_p), C.c_size_t, C.c_uint),
        "hipMemset": (C.c_void_p, C.c_int, C.c_size_t),
        "hipIpcGetMemHandle": (C.POINTER(IpcHandle), C.c_void_p),
        "hipIpcOpenMemHandle": (C.POINTER(C.c_void_p), IpcHandle, C.c_uint),
        "hipIpcCloseMemHandle": (C.c_void_p, ),
        "hipFree": (C.c_void_p, ),
        "hipModuleOccupancyMaxActiveBlocksPerMultiprocessor": (C.POINTER(C.c_int), C.c_void_p, C.c_int, C.c_size_t),
    }
    for name, types in signatures.items():
        function = getattr(library, name)
        function.argtypes = types
        function.restype = C.c_int
    return library


def hip(name, *args):
    status = getattr(hip_library(), name)(*args)
    if status:
        raise RuntimeError(f"{name} failed with HIP status {status}")


@lru_cache(maxsize=256)
def check_residency(kernel, device, grid):
    """Check the ordinary launch can fit one CTA per CU on an otherwise idle device."""
    units = torch.cuda.get_device_properties(device).multi_processor_count
    if grid > units:
        raise RuntimeError(f"persistent Muse decode grid needs {grid} CUs, device has {units}")
    kernel._init_handles()
    blocks = C.c_int()
    threads = kernel.metadata.num_warps * kernel.metadata.warp_size
    # The AMD module launcher passes zero dynamic shared memory. Static LDS is in the loaded binary.
    hip("hipModuleOccupancyMaxActiveBlocksPerMultiprocessor", C.byref(blocks), kernel.function, threads, 0)
    if blocks.value < 1:
        raise RuntimeError(f"persistent Muse decode kernel with {threads} threads cannot reside on a CU")


def topology_issue():
    if torch.version.hip is None or torch.cuda.device_count() < WORLD:
        return "requires eight visible ROCm GPUs"
    for rank in range(WORLD):
        props = torch.cuda.get_device_properties(rank)
        if getattr(props, "gcnArchName", "").split(":")[0] != "gfx950":
            return f"GPU {rank} must be gfx950"
        for peer in range(WORLD):
            if peer == rank:
                continue
            allowed, kind, hops = C.c_int(), C.c_uint32(), C.c_uint32()
            hip("hipDeviceCanAccessPeer", C.byref(allowed), rank, peer)
            hip("hipExtGetLinkTypeAndHopCount", rank, peer, C.byref(kind), C.byref(hops))
            if not allowed.value or kind.value != XGMI_LINK:
                return f"GPUs {rank} and {peer} require xGMI peer access"
    return None


class DeviceBytes:

    def __init__(self, ptr, size):
        self.__cuda_array_interface__ = {
            "shape": (size, ),
            "typestr": "|u1",
            "data": (ptr, False),
            "version": 3,
        }


def agree_on_errors(group, error):
    statuses = [None] * WORLD
    dist.all_gather_object(statuses, error, group=group)
    return [f"rank {rank}: {message}" for rank, message in enumerate(statuses) if message is not None]


class PeerScratch:
    """Local int64 scratch view and a table of the imported peer pointers."""

    def __init__(self, pairs, rank, group, device):
        self.local = C.c_void_p()
        self.imports = []
        self.group = group
        size = pairs * 8
        allocated = ((size + IPC_GRANULE - 1) // IPC_GRANULE) * IPC_GRANULE
        local_handle = IpcHandle()
        error = None
        try:
            hip("hipExtMallocWithFlags", C.byref(self.local), allocated, UNCACHED)
            hip("hipMemset", self.local, 0, allocated)
            torch.cuda.synchronize(device)
            self.scratch = torch.as_tensor(DeviceBytes(self.local.value, size), device=device).view(torch.int64)
            hip("hipIpcGetMemHandle", C.byref(local_handle), self.local)
        except RuntimeError as exc:
            error = str(exc)
        errors = agree_on_errors(group, error)
        if errors:
            if self.local:
                hip("hipFree", self.local)
            raise RuntimeError("Allocating peer scratch failed\n" + "\n".join(errors))

        handles = [None] * WORLD
        dist.all_gather_object(handles, bytes(local_handle.data), group=group)
        addresses = []
        error = None
        try:
            for peer, handle in enumerate(handles):
                if rank == peer:
                    addresses.append(self.local.value)
                    continue
                imported = C.c_void_p()
                hip("hipIpcOpenMemHandle", C.byref(imported), IpcHandle.from_buffer_copy(handle), LAZY_PEER_ACCESS)
                self.imports.append(imported)
                addresses.append(imported.value)
            self.addresses = torch.tensor(addresses, dtype=torch.int64, device=device)
        except RuntimeError as exc:
            error = str(exc)
        errors = agree_on_errors(group, error)
        if errors:
            self.close()
            raise RuntimeError("Opening peer scratch failed\n" + "\n".join(errors))

    def close(self):
        """Close imported views on all ranks before freeing owners."""
        torch.cuda.synchronize()
        self.scratch = None
        for ptr in self.imports:
            hip("hipIpcCloseMemHandle", ptr)
        self.imports.clear()
        dist.barrier(group=self.group)
        if self.local:
            hip("hipFree", self.local)
            self.local = C.c_void_p()
