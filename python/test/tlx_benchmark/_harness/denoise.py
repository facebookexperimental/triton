# Do NOT check for a locked SM clock: measured on B200, a sustained 8192^3 fp16
# GEMM runs at ~830 MHz reporting sw_power_cap whether or not `nvidia-smi -lgc
# 1965` was applied. What denoise contributes is a fixed power cap, persistence
# mode and NUMA binding. A clock-lock check would fail on every correct run.

from __future__ import annotations

import contextlib
import ctypes
import dataclasses
import gc
import os
from pathlib import Path
import re
import shutil
import socket
import statistics
import subprocess
import threading
import time
from typing import Callable, Optional

from .measure import relative_interdecile_range

#: nvml.h clock event ("throttle") reason bits.
EVENT_REASONS = {
    0x1: "gpu_idle",
    0x2: "applications_clocks_setting",
    0x4: "sw_power_cap",
    0x8: "hw_slowdown",
    0x10: "sync_boost",
    0x20: "sw_thermal_slowdown",
    0x40: "hw_thermal_slowdown",
    0x80: "hw_power_brake_slowdown",
    0x100: "display_clock_setting",
}

#: Reasons that mean the card was degraded, as opposed to merely governed.
#: ``sw_power_cap`` is excluded on purpose: on B200 a compute-bound GEMM sits
#: against the power cap continuously, denoised or not, so counting it would
#: flag every healthy run. ``gpu_idle`` is excluded because it says nothing
#: about the measured window.
DEGRADING_REASONS = 0x8 | 0x20 | 0x40 | 0x80

#: Relative interdecile range of the SM clock across a measured window, above
#: which the operating point moved enough to be worth reporting. The trace
#: covers warmup as well as measurement, so some ramp is expected and this is
#: deliberately loose -- it is a diagnostic, not the gate. The gate is the
#: latency's between-run figure against ``measure.MAX_REPLICATE_DEVIATION``.
MAX_CLOCK_IDR = 0.10

#: Interval between operating-point samples. NVML costs ~16us per sample, so
#: 20 Hz is free even next to a host-bound case.
SAMPLE_INTERVAL_S = 0.05


def decode_event_reasons(mask: int) -> list[str]:
    return sorted(name for bit, name in EVENT_REASONS.items() if mask & bit)


# --------------------------------------------------------------------------
# NVML, via ctypes.
#
# nvidia-smi is fine for one-shot inventory but forks a process per reading,
# which is far too expensive to run inside a measurement window. NVML is
# already on any machine with a driver, and pynvml is not a dependency we want.
# --------------------------------------------------------------------------

_NVML_CLOCK_SM = 1


class _Nvml:

    def __init__(self):
        self.lib = None
        try:
            lib = ctypes.CDLL("libnvidia-ml.so.1")
        except OSError:
            return
        if lib.nvmlInit_v2() != 0:
            return
        self.lib = lib

    def handle(self, uuid: Optional[str]):
        if self.lib is None or not uuid:
            return None
        h = ctypes.c_void_p()
        if self.lib.nvmlDeviceGetHandleByUUID(uuid.encode(), ctypes.byref(h)) != 0:
            return None
        return h

    def sample(self, handle) -> Optional[tuple[int, int]]:
        if self.lib is None or handle is None:
            return None
        sm, reasons = ctypes.c_uint(), ctypes.c_ulonglong()
        if self.lib.nvmlDeviceGetClockInfo(handle, _NVML_CLOCK_SM, ctypes.byref(sm)) != 0:
            return None
        if self.lib.nvmlDeviceGetCurrentClocksThrottleReasons(handle, ctypes.byref(reasons)) != 0:
            return None
        return sm.value, reasons.value

    def count(self) -> int:
        n = ctypes.c_uint()
        if self.lib is None or self.lib.nvmlDeviceGetCount_v2(ctypes.byref(n)) != 0:
            return 0
        return n.value

    def by_index(self, index: int):
        if self.lib is None:
            return None
        h = ctypes.c_void_p()
        if self.lib.nvmlDeviceGetHandleByIndex_v2(ctypes.c_uint(index), ctypes.byref(h)) != 0:
            return None
        return h

    def text(self, fn: str, *args) -> Optional[str]:
        buf = ctypes.create_string_buffer(96)
        if self.lib is None or getattr(self.lib, fn)(*args, buf, ctypes.c_uint(len(buf))) != 0:
            return None
        return buf.value.decode()

    def uint(self, fn: str, *args) -> Optional[int]:
        v = ctypes.c_uint()
        if self.lib is None or getattr(self.lib, fn)(*args, ctypes.byref(v)) != 0:
            return None
        return v.value


class _NvmlMemory(ctypes.Structure):
    _fields_ = [("total", ctypes.c_ulonglong), ("free", ctypes.c_ulonglong), ("used", ctypes.c_ulonglong)]


class _NvmlPci(ctypes.Structure):
    _fields_ = [("bus_id_legacy", ctypes.c_char * 16), ("domain", ctypes.c_uint), ("bus", ctypes.c_uint),
                ("device", ctypes.c_uint), ("pci_device_id", ctypes.c_uint), ("pci_subsystem_id", ctypes.c_uint),
                ("bus_id", ctypes.c_char * 32)]


_nvml: Optional[_Nvml] = None


def nvml() -> _Nvml:
    global _nvml
    if _nvml is None:
        _nvml = _Nvml()
    return _nvml


# --------------------------------------------------------------------------
# One-shot inventory, via nvidia-smi.
# --------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class GpuState:

    available: bool
    index: Optional[int] = None
    uuid: Optional[str] = None
    name: Optional[str] = None
    driver: Optional[str] = None
    sm_clock_mhz: Optional[float] = None
    max_sm_clock_mhz: Optional[float] = None
    power_draw_w: Optional[float] = None
    power_limit_w: Optional[float] = None
    max_power_limit_w: Optional[float] = None
    temperature_c: Optional[float] = None
    persistence_mode: Optional[str] = None
    event_reasons: Optional[int] = None

    @property
    def event_reason_names(self) -> list[str]:
        return decode_event_reasons(self.event_reasons) if self.event_reasons is not None else []

    def to_dict(self) -> dict:
        d = dataclasses.asdict(self)
        d["event_reason_names"] = self.event_reason_names
        return d


@dataclasses.dataclass(frozen=True)
class ClockTrace:

    samples: int
    min_mhz: Optional[int] = None
    median_mhz: Optional[int] = None
    max_mhz: Optional[int] = None
    #: Relative interdecile range, ``(p90 - p10) / median``, not ``(max - min)``.
    #:
    #: The window necessarily contains the ramp from idle -- measured on B200,
    #: the card sits at 990 MHz until the first launch and settles to ~830 under
    #: load -- so a min/max spread is ~25% on every run, healthy or not, and
    #: carries no information. Quantiles ignore the handful of ramp samples for
    #: the same reason the latency path rejects outliers.
    rel_idr: Optional[float] = None
    #: Union of every reason seen, and the degrading subset of it.
    reasons: tuple = ()
    degrading: tuple = ()

    @property
    def stable(self) -> Optional[bool]:
        if self.rel_idr is None:
            return None
        return self.rel_idr <= MAX_CLOCK_IDR and not self.degrading

    def to_dict(self) -> dict:
        d = dataclasses.asdict(self)
        d["reasons"] = list(self.reasons)
        d["degrading"] = list(self.degrading)
        d["stable"] = self.stable
        return d


_QUERY = ("index,uuid,name,driver_version,clocks.current.sm,clocks.max.sm,power.draw,power.limit,"
          "power.max_limit,temperature.gpu,persistence_mode,clocks_event_reasons.active")
_QUERY_FIELDS = 12


def _smi(args: list[str]) -> Optional[str]:
    if not shutil.which("nvidia-smi"):
        return None
    try:
        out = subprocess.run(["nvidia-smi", *args], capture_output=True, text=True, timeout=30, check=True)
    except (subprocess.SubprocessError, OSError):
        return None
    return out.stdout.strip()


def _num(text: str) -> Optional[float]:
    try:
        return float(text)
    except ValueError:
        return None  # nvidia-smi prints "[N/A]" for unsupported fields


def gpu_uuid(device: int = 0) -> Optional[str]:
    # `device` is a physical index (see `driver.device_index`). Asking torch for
    # it breaks once the visibility variable pins GPU N: torch then sees one
    # device, the lookup fails, and every helper silently falls back to GPU 0.
    uuid = _smi(["-i", str(device), "--query-gpu=uuid", "--format=csv,noheader"])
    if uuid is None and shutil.which("nvidia-smi") is None:
        h = nvml().by_index(device)
        uuid = nvml().text("nvmlDeviceGetUUID", h) if h is not None else None
    return uuid or None


def _nvml_state(uuid: Optional[str], device: int) -> GpuState:
    """`gpu_state` without nvidia-smi: containers mount the driver's NVML but not its tools."""
    n = nvml()
    h = n.handle(uuid) if uuid else n.by_index(device)
    if h is None:
        return GpuState(available=False)

    def watts(fn: str) -> Optional[float]:
        mw = n.uint(fn, h)
        return None if mw is None else mw / 1000

    lo, hi = ctypes.c_uint(), ctypes.c_uint()
    max_limit = hi.value / 1000 if n.lib.nvmlDeviceGetPowerManagementLimitConstraints(
        h, ctypes.byref(lo), ctypes.byref(hi)) == 0 else None
    persistence = n.uint("nvmlDeviceGetPersistenceMode", h)
    sample = n.sample(h)
    return GpuState(
        available=True,
        index=n.uint("nvmlDeviceGetIndex", h),
        uuid=n.text("nvmlDeviceGetUUID", h),
        name=n.text("nvmlDeviceGetName", h),
        driver=n.text("nvmlSystemGetDriverVersion"),
        sm_clock_mhz=sample[0] if sample else None,
        max_sm_clock_mhz=n.uint("nvmlDeviceGetMaxClockInfo", h, _NVML_CLOCK_SM),
        power_draw_w=watts("nvmlDeviceGetPowerUsage"),
        power_limit_w=watts("nvmlDeviceGetPowerManagementLimit"),
        max_power_limit_w=max_limit,
        temperature_c=n.uint("nvmlDeviceGetTemperature", h, 0),
        persistence_mode=None if persistence is None else ("Enabled" if persistence else "Disabled"),
        event_reasons=sample[1] if sample else None,
    )


def _nvml_bus(uuid: Optional[str], device: int) -> Optional[str]:
    n = nvml()
    h = n.handle(uuid) if uuid else n.by_index(device)
    pci = _NvmlPci()
    if h is None or n.lib.nvmlDeviceGetPciInfo_v3(h, ctypes.byref(pci)) != 0:
        return None
    return pci.bus_id.decode().lower()


def _nvml_devices() -> list:
    n = nvml()
    found = []
    for index in range(n.count()):
        h = n.by_index(index)
        if h is None:
            continue
        mem = _NvmlMemory()
        used = mem.used / 2**20 if n.lib.nvmlDeviceGetMemoryInfo(h, ctypes.byref(mem)) == 0 else 0.0
        name = n.text("nvmlDeviceGetName", h) or f"NVIDIA GPU {index}"
        found.append(Device(NVIDIA, index, name, n.text("nvmlDeviceGetUUID", h), used))
    return found


def gpu_state(uuid: Optional[str] = None, device: int = 0) -> GpuState:
    uuid = uuid or gpu_uuid(device)
    out = _smi([f"--query-gpu={_QUERY}", "--format=csv,noheader,nounits"])
    if out is None:
        return _nvml_state(uuid, device) if shutil.which("nvidia-smi") is None else GpuState(available=False)
    for line in out.splitlines():
        f = [x.strip() for x in line.split(",")]
        if len(f) != _QUERY_FIELDS or (uuid is not None and f[1] != uuid):
            continue
        return GpuState(
            available=True,
            index=int(f[0]),
            uuid=f[1],
            name=f[2],
            driver=f[3],
            sm_clock_mhz=_num(f[4]),
            max_sm_clock_mhz=_num(f[5]),
            power_draw_w=_num(f[6]),
            power_limit_w=_num(f[7]),
            max_power_limit_w=_num(f[8]),
            temperature_c=_num(f[9]),
            persistence_mode=f[10],
            event_reasons=int(f[11], 16) if f[11].startswith("0x") else None,
        )
    return GpuState(available=False)


def foreign_processes(uuid: Optional[str] = None, device: int = 0) -> list[dict]:
    uuid = uuid or gpu_uuid(device)
    out = _smi(["--query-compute-apps=gpu_uuid,pid,used_memory", "--format=csv,noheader,nounits"])
    if not out:
        return []
    mine = os.getpid()
    found = []
    for line in out.splitlines():
        f = [x.strip() for x in line.split(",")]
        if len(f) != 3 or (uuid is not None and f[0] != uuid):
            continue
        if int(f[1]) != mine:
            found.append({"pid": int(f[1]), "used_mib": _num(f[2])})
    return found


# --------------------------------------------------------------------------
# NUMA.
# --------------------------------------------------------------------------


def parse_cpulist(text: str) -> set[int]:
    cpus: set[int] = set()
    for part in text.strip().split(","):
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-")
            cpus.update(range(int(lo), int(hi) + 1))
        else:
            cpus.add(int(part))
    return cpus


def numa_node(uuid: Optional[str] = None, device: int = 0) -> Optional[int]:
    uuid = uuid or gpu_uuid(device)
    out = _smi(["--query-gpu=uuid,pci.bus_id", "--format=csv,noheader"])
    bus = None
    if out is None and shutil.which("nvidia-smi") is None:
        bus = _nvml_bus(uuid, device)
    for line in (out or "").splitlines():
        f = [x.strip() for x in line.split(",")]
        if len(f) == 2 and (uuid is None or f[0] == uuid):
            bus = f[1].lower()
            break
    if bus is None:
        return None
    # nvidia-smi prints an eight-digit PCI domain; sysfs uses four.
    bus = re.sub(r"^[0-9a-f]{4}([0-9a-f]{4}:)", r"\1", bus)
    try:
        with open(f"{_PCI_DEVICES}/{bus}/numa_node") as fh:
            node = int(fh.read().strip())
    except (OSError, ValueError):
        return None
    return node if node >= 0 else None


def numa_bound(node: Optional[int]) -> Optional[bool]:
    if node is None:
        return None
    try:
        with open(f"/sys/devices/system/node/node{node}/cpulist") as fh:
            local = parse_cpulist(fh.read())
        affinity = os.sched_getaffinity(0)
    except (OSError, ValueError, AttributeError):
        return None
    return bool(affinity) and affinity <= local


# --------------------------------------------------------------------------
# Capture, check, and the measurement context.
# --------------------------------------------------------------------------


def capture_env(device: int = 0) -> dict:
    import torch

    import triton

    uuid = gpu_uuid(device)
    state = gpu_state(uuid, device)
    node = numa_node(uuid, device)
    return {
        "host": socket.gethostname(),
        "torch": torch.__version__,
        "triton": triton.__version__,
        "cuda": torch.version.cuda,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "gpu": state.to_dict(),
        "numa_node": node,
        "numa_bound": numa_bound(node),
        "foreign_processes": foreign_processes(uuid, device),
        "nvml": nvml().lib is not None,
    }


def check(device: int = 0) -> list[str]:
    problems = []
    uuid = gpu_uuid(device)
    state = gpu_state(uuid, device)
    if not state.available:
        return ["nvidia-smi unavailable: cannot verify NUMA, tenancy, or the GPU operating point"]

    if shutil.which("nvidia-smi") is None:
        problems.append("nvidia-smi unavailable: cannot verify tenancy")
    else:
        others = foreign_processes(uuid, device)
        if others:
            who = ", ".join(f"pid {p['pid']} ({p['used_mib']:.0f} MiB)" for p in others)
            problems.append(f"{len(others)} other process(es) on this GPU: {who}")

    node = numa_node(uuid, device)
    if numa_bound(node) is False:
        problems.append(f"CPU affinity is not confined to GPU-local NUMA node {node} -- "
                        f"run under third_party/tlx/denoise.sh")

    if state.persistence_mode and state.persistence_mode.lower() != "enabled":
        problems.append("persistence mode is disabled: driver teardown between launches adds latency -- "
                        "run under third_party/tlx/denoise.sh")

    degraded = (state.event_reasons or 0) & DEGRADING_REASONS
    if degraded:
        problems.append(f"GPU is already degraded before measuring: {', '.join(decode_event_reasons(degraded))}")

    if not nvml().lib:
        problems.append("NVML unavailable: the operating point cannot be watched during measurement")
    return problems


class _Sampler(threading.Thread):

    def __init__(self, uuid: Optional[str]):
        # Three names here belong to Thread and must not be reused: ``daemon``
        # (set via the constructor), ``_handle`` (hence ``_nvml_handle``), and
        # ``_stop``. The last one is not a flag but a *method* CPython calls
        # from inside ``join()``; shadowing it with an Event made every
        # successful join raise ``TypeError: 'Event' object is not callable``,
        # which discarded a whole run's results at the very end.
        super().__init__(daemon=True)
        self._nvml_handle = nvml().handle(uuid)
        self._stopped = threading.Event()
        self.clocks: list[int] = []
        self.reasons = 0

    def run(self):
        while not self._stopped.is_set():
            got = nvml().sample(self._nvml_handle)
            if got is not None:
                self.clocks.append(got[0])
                self.reasons |= got[1]
            self._stopped.wait(SAMPLE_INTERVAL_S)

    def finish(self) -> ClockTrace:
        self._stopped.set()
        self.join(timeout=5)
        if not self.clocks:
            return ClockTrace(samples=0)
        med = int(statistics.median(self.clocks))
        return ClockTrace(
            samples=len(self.clocks),
            min_mhz=min(self.clocks),
            median_mhz=med,
            max_mhz=max(self.clocks),
            rel_idr=relative_interdecile_range(self.clocks, med),
            reasons=tuple(decode_event_reasons(self.reasons)),
            degrading=tuple(decode_event_reasons(self.reasons & DEGRADING_REASONS)),
        )


@contextlib.contextmanager
def stable(device: int = 0, strict: bool = False, watch: bool = True):
    import warnings

    problems = check(device)
    if problems:
        message = "environment is not denoised:\n  - " + "\n  - ".join(problems)
        if strict:
            raise RuntimeError(message)
        warnings.warn(message, stacklevel=2)

    uuid = gpu_uuid(device)
    info = {"problems": problems, "gpu_before": gpu_state(uuid, device).to_dict()}

    sampler = _Sampler(uuid) if watch else None
    gc.collect()
    gc.freeze()
    gc_was_enabled = gc.isenabled()
    gc.disable()
    started = time.perf_counter()
    if sampler is not None:
        sampler.start()
    try:
        yield info
    finally:
        info["elapsed_s"] = time.perf_counter() - started
        info["clock_trace"] = (sampler.finish() if sampler is not None else ClockTrace(samples=0)).to_dict()
        if gc_was_enabled:
            gc.enable()
        gc.unfreeze()
        info["gpu_after"] = gpu_state(uuid, device).to_dict()


# --------------------------------------------------------------------------
# Device selection and governing.
#
# This duplicates what ``third_party/tlx/denoise.sh`` does, so that the suite
# is one command with no wrapper. The cost is two definitions of "denoised"
# that can drift; the mitigation is that the verification above is behavioural
# and will notice if this stops working.
#
# The AMD path mirrors denoise.sh's rocm-smi handling and has NOT been run on
# hardware -- there is no AMD card on the box this was written on. It degrades
# to "governed=False" rather than failing, and ``check()`` still reports the
# environment truthfully either way.
# --------------------------------------------------------------------------

NVIDIA, AMD = "nvidia", "amd"

#: Sustained power target per part, in watts. Same values as denoise.sh. The
#: point is a *fixed* cap rather than a high one: an unpinned cap is one more
#: thing that can differ between two runs being compared.
POWER_TARGET_W = {
    "H100": 700,
    "GB200": 1200,
    "GB300": 1400,
    "B200": 750,
    "MI300X": 750,
    "MI355X": 1400,
    "MI350X": 1000,
}

#: gfx clock to pin on AMD via perf-determinism. CDNA4 does not support
#: ``--setperflevel high`` (rocm-smi returns "Not supported"), so that silently
#: did nothing and determinism is the working knob.
AMD_DETERMINISM_MHZ = 2100

#: Part name -> ``tlx.ops`` catalog arch key.
#:
#: Resolved from the part rather than from torch because the arch is needed
#: *before* the first CUDA call: the visibility variable that pins the device is
#: read once at context creation, so anything that initializes a context first
#: silently defeats ``--device``. ``list_devices`` is smi-based and does not.
#:
#: Longer names first, as in ``POWER_TARGET_W``: the lookup is a substring test,
#: so "B200" would otherwise swallow "GB200".
ARCH_BY_PART = {
    "GB200": "sm100",
    "GB300": "sm100",
    "B200": "sm100",
    "H100": "sm90",
    "MI350X": "gfx950",
    "MI355X": "gfx950",
    "MI300X": "gfx942",
    "MI450X": "gfx1250",
    "MI455X": "gfx1250",
    "gfx1250": "gfx1250",
}


@dataclasses.dataclass(frozen=True)
class Device:
    vendor: str
    index: int
    name: str
    #: NVIDIA: the GPU UUID. AMD: the ROCr agent UUID, which is not rocm-smi's
    #: "Unique ID"; None when rocminfo could not be matched.
    uuid: Optional[str] = None
    memory_used_mib: float = 0.0
    pci_bus: Optional[str] = None
    gpu_arch: Optional[str] = None

    @property
    def visibility_env(self) -> str:
        return "CUDA_VISIBLE_DEVICES" if self.vendor == NVIDIA else "ROCR_VISIBLE_DEVICES"

    def pin(self) -> bool:
        """Make this the only GPU the process sees; False if its UUID is unknown.

        By UUID, not `index`: `index` is nvidia-smi's or rocm-smi's numbering, and
        CUDA and HIP number GPUs in their own order. On an MI350 host
        HIP_VISIBLE_DEVICES=5 ran on rocm-smi's card4.
        """
        if not self.uuid:
            return False
        os.environ[self.visibility_env] = self.uuid
        if self.vendor == AMD:
            # HIP applies these index lists on top of ROCR_VISIBLE_DEVICES, so an
            # inherited HIP_VISIBLE_DEVICES=4 (denoise.sh's default) hides the GPU.
            os.environ.pop("HIP_VISIBLE_DEVICES", None)
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        return True

    @property
    def power_target_w(self) -> Optional[int]:
        for part, watts in POWER_TARGET_W.items():
            if part.lower() in self.name.lower().replace(" ", ""):
                return watts
        return None

    @property
    def arch(self) -> Optional[str]:
        if self.gpu_arch is not None:
            return self.gpu_arch
        for part, key in ARCH_BY_PART.items():
            if part.lower() in self.name.lower().replace(" ", ""):
                return key
        return None


def _rocm_bin() -> Optional[str]:
    found = shutil.which("rocm-smi")
    if found:
        return found
    candidate = "/opt/rocm/bin/rocm-smi"
    return candidate if os.access(candidate, os.X_OK) else None


def _rocm(args: list[str]) -> Optional[str]:
    exe = _rocm_bin()
    if not exe:
        return None
    try:
        out = subprocess.run([exe, *args], capture_output=True, text=True, timeout=30, check=True)
    except (subprocess.SubprocessError, OSError):
        return None
    return out.stdout.strip()


def vendor() -> Optional[str]:
    smi = _smi(["--query-gpu=index", "--format=csv,noheader"])
    if smi is not None or (shutil.which("nvidia-smi") is None and nvml().count() > 0):
        return NVIDIA
    if _rocm(["--showid"]) is not None:
        return AMD
    return None


def list_devices() -> list[Device]:
    which = vendor()
    if which == NVIDIA:
        out = _smi(["--query-gpu=index,name,uuid,memory.used", "--format=csv,noheader,nounits"])
        if out is None and shutil.which("nvidia-smi") is None:
            return _nvml_devices()
        found = []
        for line in (out or "").splitlines():
            f = [x.strip() for x in line.split(",")]
            if len(f) == 4:
                found.append(Device(NVIDIA, int(f[0]), f[1], f[2], _num(f[3]) or 0.0))
        return found
    if which == AMD:
        lines = (_rocm(["--showmeminfo", "vram", "--showbus", "--csv"]) or "").splitlines()
        if not lines:
            return _amd_sysfs_devices()
        col = {name.strip(): i for i, name in enumerate(lines[0].split(","))}
        used_col, bus_col = col.get("VRAM Total Used Memory (B)"), col.get("PCI Bus")
        if used_col is None:
            return _amd_sysfs_devices()
        rocr = _rocr_agents()
        found = []
        for line in lines[1:]:
            f = [x.strip() for x in line.split(",")]
            idx = "".join(c for c in f[0] if c.isdigit())
            if not (f[0].lower().startswith("card") and idx and len(f) > used_col):
                continue
            bus = f[bus_col] if bus_col is not None and len(f) > bus_col else None
            used = _num(f[used_col])
            uuid, gpu_arch = rocr.get(_pci_bus_number(bus), (None, None))
            found.append(
                Device(AMD, int(idx), _amd_name(int(idx)), uuid, (used or 0.0) / 1024 / 1024, gpu_arch=gpu_arch))
        if found and all(d.uuid and d.arch for d in found):
            return found
        return _amd_sysfs_devices() or found
    return _amd_sysfs_devices()


def _pci_bus_number(bus: Optional[str]) -> Optional[int]:
    """0x88 for "0000:88:00.0"."""
    try:
        return int(bus.split(":")[1], 16)
    except (AttributeError, IndexError, ValueError):
        return None


def _rocminfo() -> Optional[str]:
    try:
        out = subprocess.run(["rocminfo"], capture_output=True, text=True, timeout=30, check=True)
    except (subprocess.SubprocessError, OSError):
        return None
    return out.stdout


def _rocr_agents() -> dict[int, tuple[Optional[str], Optional[str]]]:
    """ROCr UUID and architecture by PCI bus, before HIP context creation.

    rocm-smi and ROCr/HIP can number GPUs differently; PCI bus joins the tools.
    rocminfo's BDFID encodes bus << 8 | device << 3 | function.
    """
    found = {}
    uuid = bdf = arch = None
    gpu = False
    for line in (_rocminfo() or "").splitlines():
        line = line.strip()
        if re.match(r"Agent \d+", line):
            uuid = bdf = arch = None
            gpu = False
        elif line.startswith("Name:"):
            name = line.split()[-1]
            if re.fullmatch(r"gfx[0-9a-f]+", name):
                arch = name
        elif line.startswith("Uuid:"):
            value = line.split()[-1]
            # ROCr rejects the "GPU-XX" placeholder reported without a UUID.
            uuid = value if re.fullmatch(r"GPU-[0-9a-fA-F]+", value) else None
        elif line.startswith("BDFID:"):
            bdf = line.split()[-1]
        elif line.startswith("Device Type:"):
            gpu = line.split()[-1] == "GPU"
        if gpu and bdf and bdf.isdigit():
            found[int(bdf) >> 8] = (uuid, arch)
    return found


def _amd_name(index: int) -> str:
    info = _rocm(["-d", str(index), "--showproductname"]) or ""
    blob = info.lower()
    for marker, part in (("0x74a0", "MI300X"), ("0x74a1", "MI300X"), ("mi300", "MI300X"), ("gfx942", "MI300X"),
                         ("0x75a1", "MI355X"), ("0x75a3", "MI355X"), ("mi355", "MI355X"), ("0x75a0", "MI350X"),
                         ("mi350", "MI350X"), ("gfx950", "MI350X"), ("0x75c8", "MI450X"), ("mi455", "MI455X"),
                         ("gfx1250", "MI450X")):
        if marker in blob:
            return part
    return f"AMD GPU {index}"


def select_device(spec: str = "auto") -> Device:
    devices = list_devices()
    if not devices:
        raise RuntimeError("No benchmark GPU discovered; check GPU access and management tools")
    if spec != "auto":
        wanted = int(spec)
        device = next((d for d in devices if d.index == wanted), None)
        if device is None:
            raise ValueError(f"--device {spec}: no such GPU (have {[d.index for d in devices]})")
    else:
        # Among AMD GPUs, prefer those with a tlx.ops arch and a ROCr UUID. An APU's integrated GPU
        # (a Radeon gfx1036 beside the MI300X on one CI runner) is usually the least used, but the
        # suite has no kernels for it and ROCr gives it no UUID to pin.
        benchable = [d for d in devices if d.vendor != AMD or (d.uuid and d.arch in ARCH_BY_PART.values())]
        device = min(benchable or devices, key=lambda d: d.memory_used_mib)
    if device.vendor == AMD and (device.uuid is None or device.arch is None):
        raise RuntimeError("AMD benchmark GPU identity is incomplete; cannot pin its ROCr UUID and architecture")
    return device


#: Where sysfs enumerates PCI devices. A module constant so the resolution above
#: can be tested without a GPU.
_PCI_DEVICES = "/sys/bus/pci/devices"
_KFD_NODES = "/sys/class/kfd/kfd/topology/nodes"


def _amd_sysfs_devices() -> list[Device]:
    try:
        nodes = list(Path(_KFD_NODES).iterdir())
    except OSError:
        return []
    found = []
    parts = {
        0x74a0: "MI300X", 0x74a1: "MI300X", 0x75a0: "MI350X", 0x75a1: "MI355X", 0x75a3: "MI355X", 0x75c1: "gfx1250"
    }
    for node in nodes:
        try:
            props = dict(line.split() for line in (node / "properties").read_text().splitlines())
            if int(props["simd_count"]) == 0 or int(props["vendor_id"]) != 0x1002:
                continue
            unique_id = int(props["unique_id"])
            if not unique_id:
                continue
            bdf, domain = int(props["location_id"]), int(props["domain"])
            pci = f"{domain:04x}:{bdf >> 8:02x}:{(bdf >> 3) & 31:02x}.{bdf & 7}"
            used = int((Path(_PCI_DEVICES) / pci / "mem_info_vram_used").read_text())
            name = parts.get(int(props["device_id"]), "AMD GPU")
        except (OSError, KeyError, ValueError):
            continue
        # INVARIANT: ROCr formats the kernel UniqueID, not rocm-smi's ID, as its GPU UUID.
        found.append((pci, name, f"GPU-{unique_id:016x}", used / 1024 / 1024))
    return [Device(AMD, i, name, uuid, used, pci) for i, (pci, name, uuid, used) in enumerate(sorted(found))]


def _amd_numa_node(index: int) -> Optional[int]:
    # Via the PCI bus id, not /sys/class/drm/card<index>: the rocm-smi device index
    # and the DRM card index only coincide at 0 (rocm-smi card6 is card40 here).
    bus = _rocm(["-d", str(index), "--showbus", "--csv"]) or ""
    for line in bus.splitlines():
        fields = [f.strip() for f in line.split(",")]
        # e.g. "card6,0000:C8:00.0"; sysfs spells the domain in lowercase.
        if len(fields) >= 2 and fields[0].lower() == f"card{index}":
            try:
                with open(f"{_PCI_DEVICES}/{fields[1].lower()}/numa_node") as fh:
                    node = int(fh.read().strip())
            except (OSError, ValueError):
                return None
            return node if node >= 0 else None
    return None


def _read_sysfs_int(path: Path) -> Optional[int]:
    try:
        return int(path.read_text().strip())
    except (OSError, ValueError):
        return None


def _sysfs_skip_reason(err: str) -> str:
    low = err.lower()
    if "read-only file system" in low:
        return "sysfs is read-only"
    if "password" in low:
        return "needs passwordless sudo"
    detail = err.splitlines()[-1].strip() if err.strip() else ""
    return f"sysfs write failed: {detail}" if detail else "sysfs write failed"


class Governor(contextlib.AbstractContextManager):

    def __init__(self, device: Optional[Device], enable: bool = True):
        self.device = device
        self.enable = enable
        self.applied: list[str] = []
        self.skipped: list[str] = []
        self._restore: list[Callable[[], object]] = []
        self._affinity: Optional[set] = None

    def _sudo_run(self, args: list[str], stdin_text: Optional[str] = None) -> tuple[bool, str]:
        try:
            done = subprocess.run(["sudo", "-n", *args], input=stdin_text, capture_output=True, text=True, timeout=60)
        except (subprocess.SubprocessError, OSError) as exc:
            return False, str(exc)
        return done.returncode == 0, done.stderr.strip()

    def _sudo(self, args: list[str]) -> bool:
        ok, _ = self._sudo_run(args)
        return ok

    def _restore_sudo(self, args: list[str]):
        self._restore.append(lambda a=args: self._sudo(a))

    def _write_sysfs(self, path: Path, value: str) -> tuple[bool, str]:
        return self._sudo_run(["tee", str(path)], stdin_text=f"{value}\n")

    def _govern_nvidia(self, d: Device):
        state = gpu_state(d.uuid)
        if self._sudo(["nvidia-smi", "-i", str(d.index), "-pm", "1"]):
            self.applied.append("persistence mode")
        else:
            self.skipped.append("persistence mode (needs passwordless sudo)")
            return  # no sudo: the rest will fail the same way

        target = d.power_target_w
        cap = state.max_power_limit_w
        if target and cap:
            watts = min(target, cap)
            if self._sudo(["nvidia-smi", "-i", str(d.index), f"--power-limit={watts}"]):
                self.applied.append(f"power cap {watts:.0f} W")
                if state.power_limit_w:
                    self._restore_sudo(["nvidia-smi", "-i", str(d.index), f"--power-limit={state.power_limit_w}"])

        if state.max_sm_clock_mhz and self._sudo(
            ["nvidia-smi", "-lgc", str(int(state.max_sm_clock_mhz)), "-i",
             str(d.index)]):
            # Measured on B200: this changes nothing for compute-bound work,
            # which is power-governed well below the cap. Applied anyway because
            # it does bind for smaller kernels, and recorded so the artifact is
            # honest about what was attempted.
            self.applied.append(f"clock lock {state.max_sm_clock_mhz:.0f} MHz")
            self._restore_sudo(["nvidia-smi", "-rgc", "-i", str(d.index)])

    def _govern_amd_sysfs(self, d: Device):
        assert d.pci_bus is not None
        pci_dir = Path(_PCI_DEVICES) / d.pci_bus.lower()
        if not pci_dir.is_dir():
            self.skipped.append("AMD clock and power governing (PCI sysfs path unavailable)")
            return

        level_path = pci_dir / "power_dpm_force_performance_level"
        od_path = pci_dir / "pp_od_clk_voltage"
        if level_path.is_file() and od_path.is_file():
            # INVARIANT: amdgpu perf_determinism mirrors rsmi_perf_determinism_mode_set:
            # set level to perf_determinism, write max sclk (`s 1 <MHz>`), then commit (`c`).
            ok, err = self._write_sysfs(level_path, "perf_determinism")
            if ok:
                ok, err = self._write_sysfs(od_path, f"s 1 {AMD_DETERMINISM_MHZ}")
                if ok:
                    ok, err = self._write_sysfs(od_path, "c")
                if ok:
                    self.applied.append(f"perf determinism {AMD_DETERMINISM_MHZ} MHz")
                    self._restore.append(lambda p=level_path: self._write_sysfs(p, "auto"))
                else:
                    self._write_sysfs(level_path, "auto")
                    self.skipped.append(f"perf determinism ({_sysfs_skip_reason(err)})")
            else:
                self.skipped.append(f"perf determinism ({_sysfs_skip_reason(err)})")
        else:
            self.skipped.append("perf determinism (sysfs controls unavailable)")

        cap_paths = sorted((pci_dir / "hwmon").glob("hwmon*/power1_cap"))
        if not cap_paths:
            self.skipped.append("power cap (sysfs hwmon power1_cap unavailable)")
            return
        cap_path = cap_paths[0]
        hwmon_dir = cap_path.parent
        target_uw = (d.power_target_w or 500) * 1_000_000
        max_uw = _read_sysfs_int(hwmon_dir / "power1_cap_max")
        min_uw = _read_sysfs_int(hwmon_dir / "power1_cap_min")
        if max_uw is not None:
            target_uw = min(target_uw, max_uw)
        if min_uw is not None:
            target_uw = max(target_uw, min_uw)
        prev_uw = _read_sysfs_int(cap_path)
        default_uw = _read_sysfs_int(hwmon_dir / "power1_cap_default")
        ok, err = self._write_sysfs(cap_path, str(target_uw))
        if ok:
            self.applied.append(f"power cap {target_uw // 1_000_000} W")
            restore_uw = prev_uw if prev_uw is not None else (default_uw if default_uw is not None else 0)
            self._restore.append(lambda p=cap_path, v=str(restore_uw): self._write_sysfs(p, v))
        else:
            self.skipped.append(f"power cap ({_sysfs_skip_reason(err)})")

    def _govern_amd(self, d: Device):
        if d.arch == "gfx1250":
            self.skipped.append("gfx1250 clock/power policy is not calibrated")
            return
        index = d.index
        if d.pci_bus is not None:
            pci_bus = d.pci_bus.lower()
            rows = (_rocm(["--showbus", "--csv"]) or "").splitlines()
            fields = [line.split(",") for line in rows[1:]]
            index = next(
                (int(f[0][4:])
                 for f in fields
                 if len(f) == 2 and f[0].startswith("card") and f[0][4:].isdigit() and f[1].strip().lower() == pci_bus),
                None)
            if index is None:
                self._govern_amd_sysfs(d)
                return
        rocm_bin = _rocm_bin() or "rocm-smi"
        target = d.power_target_w or 500
        if self._sudo([rocm_bin, "-d", str(index), "--setperfdeterminism", str(AMD_DETERMINISM_MHZ)]):
            self.applied.append(f"perf determinism {AMD_DETERMINISM_MHZ} MHz")
            self._restore_sudo([rocm_bin, "-d", str(index), "--resetperfdeterminism"])
        else:
            self.skipped.append("perf determinism (needs passwordless sudo)")
        if self._sudo([rocm_bin, "-d", str(index), "--setpoweroverdrive", str(target)]):
            self.applied.append(f"power cap {target} W")
            self._restore_sudo([rocm_bin, "-d", str(index), "--resetpoweroverdrive"])

    def _bind_numa(self, d: Device):
        if d.pci_bus is not None:
            try:
                node = int((Path(_PCI_DEVICES) / d.pci_bus / "numa_node").read_text())
                node = node if node >= 0 else None
            except (OSError, ValueError):
                node = None
        else:
            node = _amd_numa_node(d.index) if d.vendor == AMD else numa_node(d.uuid)
        if node is None:
            self.skipped.append("NUMA binding (GPU-local node unknown)")
            return
        try:
            with open(f"/sys/devices/system/node/node{node}/cpulist") as fh:
                local = parse_cpulist(fh.read())
            self._affinity = set(os.sched_getaffinity(0))
            os.sched_setaffinity(0, local)
        except (OSError, ValueError, AttributeError):
            self.skipped.append(f"NUMA binding to node {node}")
            return
        # CPU affinity only; memory follows by first-touch, which is enough
        # because every allocation here happens after this point.
        self.applied.append(f"NUMA node {node} ({len(local)} CPUs)")

    def __enter__(self):
        if not self.enable or self.device is None:
            self.skipped.append("all governing (disabled or no GPU)")
            return self
        if self.device.vendor == NVIDIA:
            self._govern_nvidia(self.device)
        else:
            self._govern_amd(self.device)
        self._bind_numa(self.device)
        return self

    def __exit__(self, *exc):
        for restore in reversed(self._restore):
            restore()
        if self._affinity:
            try:
                os.sched_setaffinity(0, self._affinity)
            except OSError:
                pass
        return False

    def to_dict(self) -> dict:
        return {"applied": list(self.applied), "skipped": list(self.skipped)}
