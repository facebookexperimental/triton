"""CPU tests for HIP IPC allocation/mapping ownership; no GPU or process group needed."""
import ctypes

import pytest
import torch
from triton.tlx.ops.kernels.collectives import _hip_ipc as ipc


class _Hip:

    def __init__(self, events):
        self.events = events
        self.next_ptr = 8192
        self.fail = None
        self.opens = 0

    def hipMemGetAddressRange(self, base, size, ptr):
        base._obj.value = 4096
        size._obj.value = 4096
        return 0

    def hipExtMallocWithFlags(self, ptr, size, flags):
        assert flags.value == ipc._HIP_DEVICE_MALLOC_UNCACHED
        if self.fail == "alloc":
            return 7
        ptr._obj.value = self.next_ptr
        self.next_ptr += 4096
        self.events.append(("alloc", ptr._obj.value, size.value))
        return 0

    def hipMemset(self, ptr, value, size):
        self.events.append(("zero", ptr.value, value, size.value))
        return 7 if self.fail == "memset" else 0

    def hipIpcGetMemHandle(self, handle, ptr):
        ctypes.memmove(handle, ptr.value.to_bytes(8, "little") + bytes(56), 64)
        return 0

    def hipIpcOpenMemHandle(self, mapped, handle, flags):
        assert flags.value == ipc._HIP_IPC_MEM_LAZY_ENABLE_PEER_ACCESS
        self.opens += 1
        if self.fail == "open" and self.opens == 2:
            return 7
        mapped._obj.value = 100000 + int.from_bytes(bytes(handle)[:8], "little")
        self.events.append(("open", mapped._obj.value))
        return 0

    def hipIpcCloseMemHandle(self, ptr):
        self.events.append(("close", ptr.value))
        return 0

    def hipFree(self, ptr):
        self.events.append(("free", ptr.value))
        return 0


@pytest.fixture
def owner(monkeypatch):
    events = []
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: events.append(("sync", )))
    return ipc.HipIpcWorkspace(torch.device("cpu"), 1, hip=_Hip(events))


@pytest.mark.parametrize("offsets", (None, [16, 32, 48]))
def test_hip_ipc_mapping_offsets_and_cleanup(owner, offsets):
    assert owner._allocation_base(4128) == (4096, 32)
    ptr = owner._uncached_alloc(128)
    handles = [owner._ipc_handle(base) for base in (4096, ptr, 12288)]
    assert all(len(handle) == 64 for handle in handles)
    table = owner._open_peers(ptr, handles, offsets)
    add = offsets or [0, 0, 0]
    assert table.dtype == torch.int64
    assert table.tolist() == [104096 + add[0], ptr + add[1], 112288 + add[2]]
    assert owner._opened == [104096, 112288]
    assert owner._owned == [ptr]
    assert ("zero", ptr, 0, 128) in owner._hip.events
    owner._free()
    assert owner._closed
    assert not owner._opened and not owner._owned
    assert owner._hip.events[-4:] == [("sync", ), ("close", 104096), ("close", 112288), ("free", ptr)]
    owner._free()
    assert sum(event[0] == "free" for event in owner._hip.events) == 1
    assert sum(event[0] == "close" for event in owner._hip.events) == 2


def test_hip_ipc_uncached_local_pointer(owner):
    pointer = owner._uncached_local(32)
    assert pointer.dtype == torch.int64
    assert pointer.tolist() == owner._owned == [8192]
    owner._free()
    assert owner._hip.events[-1] == ("free", 8192)


@pytest.mark.parametrize("phase, api", [("alloc", "hipExtMallocWithFlags"), ("memset", "hipMemset"),
                                        ("open", "hipIpcOpenMemHandle")])
def test_hip_ipc_partial_setup_cleanup(owner, phase, api):
    if phase == "open":
        ptr = owner._uncached_alloc(128)
    owner._hip.fail = phase
    with pytest.raises(RuntimeError, match=api):
        if phase == "open":
            owner._open_peers(ptr, [owner._ipc_handle(base) for base in (4096, ptr, 12288)])
        else:
            owner._uncached_alloc(128)
    owned, opened = list(owner._owned), list(owner._opened)
    owner._free()
    assert [event[1] for event in owner._hip.events if event[0] == "free"] == owned
    assert [event[1] for event in owner._hip.events if event[0] == "close"] == opened
    assert not owner._owned and not owner._opened
