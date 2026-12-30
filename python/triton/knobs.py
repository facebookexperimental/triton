from __future__ import annotations

import errno
import functools
import importlib
import os
import re
import subprocess
import sysconfig
import pathlib

from dataclasses import dataclass
from contextlib import contextmanager
from typing import (
    cast,
    Any,
    Callable,
    Generator,
    Generic,
    Optional,
    Protocol,
    Type,
    TypeVar,
    TypedDict,
    TYPE_CHECKING,
    Union,
)

from triton._C.libtriton import getenv, getenv_bool  # type: ignore

if TYPE_CHECKING:
    from .runtime.cache import CacheManager, RemoteCacheBackend
    from .runtime.jit import JitFunctionInfo, KernelParam, JITFunction
    from .runtime.autotuner import Config
    from .compiler.compiler import ASTSource, LazyDict, IRSource


class Env:
    pass


env = Env()

propagate_env: bool = True


def setenv(key: str, value: Optional[str]) -> None:
    if not propagate_env:
        return

    if value is not None:
        os.environ[key] = value
    elif key in os.environ:
        del os.environ[key]


def toenv(val: Any) -> Union[None, tuple[Optional[str]]]:
    if val is None:
        return (None, )

    t = type(val)
    if t is bool:
        return ("1" if val else "0", )

    if t is str:
        return (val, )

    if t is int:
        return (str(val), )

    return None


# There's an asymmetry here so that e.g. env_nvidia_tool can be specified with a
# a string but return an NvidiaTool.
SetType = TypeVar("SetType")
GetType = TypeVar("GetType")

_NOTHING = object()


class env_base(Generic[SetType, GetType]):

    def __init__(self, key: str) -> None:
        self.key = key

    def __set_name__(self, objclass: Type[object], name: str) -> None:
        self.name = name

    def __get__(self, obj: Optional[object], objclass: Optional[Type[object]]) -> GetType:
        py_val = obj.__dict__.get(self.name, _NOTHING)
        if py_val is _NOTHING:
            return self.get()
        return self.transform(py_val)

    def get(self) -> GetType:
        raise NotImplementedError()

    def __set__(self, obj: object, value: Union[SetType, Env]) -> None:
        if isinstance(value, Env):
            obj.__dict__.pop(self.name, None)
        else:
            obj.__dict__[self.name] = value
            if env_val := toenv(value):
                setenv(self.key, env_val[0])

    def __delete__(self, obj: object) -> None:
        obj.__dict__.pop(self.name, None)

    def transform(self, val: SetType) -> GetType:
        # See comment about GetType/SetType in their definition above. Only needed
        # if GetType != SetType.
        return cast(GetType, val)


class env_str(env_base[str, str]):

    def __init__(self, key: str, default: str):
        super().__init__(key)
        self.default = default

    def get(self) -> str:
        return getenv(self.key, self.default)


class env_str_callable_default(env_base[str, str]):

    def __init__(self, key: str, default_factory: Callable[[], str]):
        super().__init__(key)
        self.default_factory = default_factory

    def get(self) -> str:
        env_val = getenv(self.key)
        if env_val is None:
            return self.default_factory()
        return env_val


class env_bool(env_base[bool, bool]):

    def __init__(self, key: str, default: bool = False) -> None:
        super().__init__(key)
        self.default = default

    def get(self) -> bool:
        return getenv_bool(self.key, self.default)


class env_int(env_base[int, int]):

    def __init__(self, key: str, default: int = 0) -> None:
        super().__init__(key)
        self.default = default

    def get(self) -> int:
        val = getenv(self.key)
        if val is None:
            return self.default
        try:
            return int(val)
        except ValueError as exc:
            raise RuntimeError(f"Unable to use {self.key}={val}: expected int") from exc


ClassType = TypeVar("ClassType")


class env_class(Generic[ClassType], env_base[Optional[Type[ClassType]], Optional[Type[ClassType]]]):

    def __init__(self, key: str, type: str) -> None:
        super().__init__(key)
        # We can't pass the type directly to avoid import cycles
        self.type = type

    def get(self) -> Optional[Type[ClassType]]:
        val = getenv(self.key)
        if val is None:
            return None
        comps = val.split(":", 1)
        if len(comps) != 2:
            raise RuntimeError(f"Unable to read {self.key}: '{val}' isn't of the form MODULE:CLASS")
        cls = getattr(importlib.import_module(comps[0]), comps[1])

        if not any((c.__name__ == self.type for c in cls.mro())):
            raise RuntimeError(f"Unable to use '{val}' from {self.key}: not of type '{self.type}'")

        return cast(Type[ClassType], cls)


# How much of a failed tool's output to quote back in the failure reason. A tool
# that fails verbosely should not be able to turn into a multi-megabyte
# exception string. The tail is kept because that is where the error usually is.
_MAX_TOOL_OUTPUT = 2048


@dataclass
class NvidiaTool:
    path: str
    version: str

    @staticmethod
    @functools.lru_cache
    def probe(path: str) -> tuple[Optional[NvidiaTool], Optional[str]]:
        """Run `<path> --version`.

        Returns `(tool, None)` on success and `(None, reason)` on failure, where
        `reason` explains why the binary was unusable. Callers that surface a
        "cannot find" error should include it: a tool that exists but cannot be
        executed is indistinguishable from a missing one otherwise.
        """
        try:
            result = subprocess.check_output([path, "--version"], stderr=subprocess.STDOUT, env=nvidia.get_tool_env())
        except OSError as e:
            if e.errno in (errno.ENOENT, errno.ENOTDIR):
                return None, "no such file"
            if e.errno in (errno.EACCES, errno.EPERM, errno.ENOEXEC, errno.EISDIR):
                return None, f"cannot execute: {e.strerror or e}"
            # Anything else -- EMFILE, EAGAIN, ENOMEM -- is a failure of the
            # spawning process, not of this candidate. Reporting it as a
            # per-candidate reason would bury it under the same misleading
            # "Cannot find <tool>" that this reporting exists to eliminate.
            raise
        except subprocess.CalledProcessError as e:
            output = (e.output or b"").decode(errors="replace").strip()
            if len(output) > _MAX_TOOL_OUTPUT:
                output = "..." + output[-_MAX_TOOL_OUTPUT:]
            reason = f"`--version` exited with status {e.returncode}"
            return None, f"{reason}: {output}" if output else reason
        version = re.search(r".*release (\d+\.\d+).*", result.decode("utf-8"), flags=re.MULTILINE)
        if version is None:
            return None, "`--version` did not report a `release X.Y` version"
        return NvidiaTool(path, version.group(1)), None

    @staticmethod
    def from_path(path: str) -> Optional[NvidiaTool]:
        return NvidiaTool.probe(path)[0]


class env_nvidia_tool(env_base[str, NvidiaTool]):

    def __init__(self, binary: str) -> None:
        binary += sysconfig.get_config_var("EXE")
        self.binary = binary
        self.default_path = os.path.join(os.path.dirname(__file__), "backends", "nvidia", "bin", binary)
        super().__init__(f"TRITON_{binary.upper().replace('-', '_')}_PATH")

    def get(self) -> NvidiaTool:
        return self.transform(getenv(self.key))

    def transform(self, path: str) -> NvidiaTool:
        # We still add default as fallback in case the pointed binary isn't
        # accessible.
        if path is not None:
            paths = [path, self.default_path]
        else:
            paths = [self.default_path]

        failures = []
        for path in paths:
            tool, reason = NvidiaTool.probe(path)
            if tool is not None:
                return tool
            failures.append(f"  {path}: {reason}")

        raise RuntimeError("Cannot find {}. Tried:\n{}".format(self.binary, "\n".join(failures)))


# Separate classes so that types are correct
class env_opt_str(env_base[Optional[str], Optional[str]]):

    def get(self) -> Optional[str]:
        return getenv(self.key)


class env_opt_bool(env_base):

    def get(self) -> Optional[str]:
        return getenv_bool(self.key, None)


@dataclass(frozen=True)
class CompileTimes:
    """
    Model holding timing information for an invocation of the compiler.

    All times in microseconds.
    """

    # Duration of make_ir
    ir_initialization: int

    # Ordered mapping from lowering stage to duration spent in that stage.
    # Keyed by stage extension, e.g. ttir, ttgir
    lowering_stages: list[tuple[str, int]]

    # Duration of saving artifacts/metadata to cache
    store_results: int

    @property
    def total_lowering(self) -> int:
        return sum((stage[1] for stage in self.lowering_stages))

    @property
    def total(self) -> int:
        return self.ir_initialization + self.total_lowering + self.store_results


class CompilationListener(Protocol):

    def __call__(
        self,
        *,
        src: Union[ASTSource, IRSource],
        metadata: dict[str, Any],
        metadata_group: dict[str, str],
        times: CompileTimes,
        cache_hit: bool,
    ) -> None:
        ...


knobs_type = TypeVar("knobs_type", bound="base_knobs")


class base_knobs:

    @property
    def knob_descriptors(self) -> dict[str, env_base]:
        return {
            k: v
            # data descriptors live on the class object
            for k, v in type(self).__dict__.items()
            if isinstance(v, env_base)
        }

    @property
    def knobs(self) -> dict[str, Any]:
        return {k: getattr(self, k) for k in self.knob_descriptors.keys()}

    def copy(self: knobs_type) -> knobs_type:
        res = type(self)()
        res.__dict__.update(self.__dict__)
        return res

    def reset(self: knobs_type) -> knobs_type:
        for knob in self.knob_descriptors.keys():
            delattr(self, knob)
        return self

    @contextmanager
    def scope(self) -> Generator[None, None, None]:
        try:
            initial_env = {knob.key: getenv(knob.key) for knob in self.knob_descriptors.values()}
            orig = dict(self.__dict__)
            yield
        finally:
            self.__dict__.clear()
            self.__dict__.update(orig)

            for k, v in initial_env.items():
                if v is not None:
                    os.environ[k] = v
                elif k in os.environ:
                    del os.environ[k]


class BuildImpl(Protocol):

    def __call__(
        self,
        name: str,
        src: str,
        srcdir: str,
        library_dirs: list[str],
        include_dirs: list[str],
        libraries: list[str],
        ccflags: list[str],
        /,
    ) -> str:
        ...


class build_knobs(base_knobs):
    """Configuration controlling how the native compiler is invoked"""

    cc: env_opt_str = env_opt_str("CC")

    cudacrt_path: env_opt_str = env_opt_str("TRITON_CUDACRT_PATH")
    cudart_path: env_opt_str = env_opt_str("TRITON_CUDART_PATH")

    impl: Optional[BuildImpl] = None

    @property
    def backend_dirs(self) -> set[str]:
        return {path for path in (self.cudacrt_path, self.cudart_path) if path is not None}


class redis_knobs(base_knobs):
    key_format: env_str = env_str("TRITON_REDIS_KEY_FORMAT", "triton:{key}:{filename}")
    host: env_str = env_str("TRITON_REDIS_HOST", "localhost")
    port: env_int = env_int("TRITON_REDIS_PORT", 6379)


cache: cache_knobs


class cache_knobs(base_knobs):
    home_dir: env_str = env_str("TRITON_HOME", os.path.expanduser("~/"))

    dump_dir = env_str_callable_default("TRITON_DUMP_DIR", lambda: cache.get_triton_dir("dump"))
    override_dir = env_str_callable_default("TRITON_OVERRIDE_DIR", lambda: cache.get_triton_dir("override"))
    dir = env_str_callable_default("TRITON_CACHE_DIR", lambda: cache.get_triton_dir("cache"))

    manager_class: env_class[CacheManager] = env_class("TRITON_CACHE_MANAGER", "CacheManager")
    remote_manager_class: env_class[RemoteCacheBackend] = env_class("TRITON_REMOTE_CACHE_BACKEND", "RemoteCacheBackend")

    def get_triton_dir(self, dirname: str) -> str:
        return os.path.join(self.home_dir, ".triton", dirname)


class compilation_knobs(base_knobs):
    override: env_bool = env_bool("TRITON_KERNEL_OVERRIDE")
    dump_ir: env_bool = env_bool("TRITON_KERNEL_DUMP")
    dump_ir_extract_di_local_variables: env_bool = env_bool("LLVM_EXTRACT_DI_LOCAL_VARIABLES")
    # Dump the final TTGIR of each kernel as equivalent TLX Python
    dump_ttgir_to_tlx: env_bool = env_bool("TRITON_DUMP_TTGIR_TO_TLX")
    dump_tlx_benchmark: env_bool = env_bool("TRITON_DUMP_TLX_BENCHMARK")
    store_binary_only: env_bool = env_bool("TRITON_STORE_BINARY_ONLY")
    always_compile: env_bool = env_bool("TRITON_ALWAYS_COMPILE")
    # Perfetto trace of compilation; see triton/tools/compile_trace.py
    compile_trace: env_opt_str = env_opt_str("TRITON_COMPILE_TRACE")
    # TODO: Use enum to constrain / 'typecheck' the values
    use_ir_loc: env_opt_str = env_opt_str("USE_IR_LOC")
    use_ptx_loc: env_bool = env_bool("USE_PTX_LOC")
    enable_asan: env_bool = env_bool("TRITON_ENABLE_ASAN")
    disable_line_info: env_bool = env_bool("TRITON_DISABLE_LINE_INFO")
    front_end_debugging: env_bool = env_bool("TRITON_FRONT_END_DEBUGGING")
    allow_non_constexpr_globals: env_bool = env_bool("TRITON_ALLOW_NON_CONSTEXPR_GLOBALS")
    # Instrumentation mode is checked on every run, which is expensive.
    # We cache the value here to avoid the expensive check on every run.
    instrumentation_mode: str = env_str("TRITON_INSTRUMENTATION_MODE", "").get()
    fpsan_homomorphic_casts: env_bool = env_bool("TRITON_FPSAN_HOMOMORPHIC_CASTS")
    # os.pathsep-separated plugin extension shared objects. loadPlugins()
    # (lib/Tools/PluginUtils.cpp) reads the environment directly and is memoized on
    # the first call, which happens while libtriton is being imported, so assigning
    # this afterwards records the value but loads nothing.
    plugin_paths: env_opt_str = env_opt_str("TRITON_PLUGIN_PATHS")
    listener: Union[CompilationListener, None] = None


class AutotuneListener(Protocol):

    def __call__(self, *, fn: JITFunction, key: tuple, best_config: Config, configs_timings: dict[Config, list[float]],
                 duration: Optional[float], cache_hit: bool) -> None:
        ...


class autotuning_knobs(base_knobs):
    cache: env_bool = env_bool("TRITON_CACHE_AUTOTUNING")
    print: env_bool = env_bool("TRITON_PRINT_AUTOTUNING")
    dump_best_config_ir: env_bool = env_bool("TRITON_KERNEL_DUMP_BEST_CONFIG")
    warmup: env_int = env_int("TRITON_AUTOTUNE_WARMUP_MS", 25)
    rep: env_int = env_int("TRITON_AUTOTUNE_REP_MS", 100)
    use_entropy: env_bool = env_bool("TRITON_AUTOTUNE_USE_ENTROPY", True)
    listener: Union[AutotuneListener, None] = None


class LaunchHook(Protocol):
    """Hook invoked before and after kernel launching"""

    def __call__(self, metadata: LazyDict) -> None:
        ...


class InitHandleHook(Protocol):
    """Hook invoked around kernel binary/module loading.
    module/function can be None for the *start* hook (before loading).
    """

    def __call__(
        self,
        module: Optional[object],
        function: Optional[Callable],
        name: str,
        metadata_group: dict[str, str],
        hash: str,
    ) -> None:
        ...


F = TypeVar("F", bound=Callable)


class HookChain(Generic[F]):
    """A chain of hooks of the same type F to be called in order."""

    def __init__(self, reversed: bool = False):
        self.calls: list[F] = []
        self.reversed = reversed

    def add(self, func: F) -> None:
        if func not in self.calls:
            self.calls.append(func)

    def remove(self, func: F) -> None:
        if func in self.calls:
            self.calls.remove(func)

    def __bool__(self):
        return len(self.calls) > 0

    def __call__(self, *args, **kwargs):
        for call in self.calls if not self.reversed else reversed(self.calls):
            call(*args, **kwargs)


# This is of the form [attr_name, attr_val]
# TODO: Use tuple instead of list for better typing.
KernelAttr = list[Union[str, int]]


class JITHookCompileInfo(TypedDict):
    key: str
    signature: dict[KernelParam, str]
    device: int
    constants: None
    num_warps: int
    num_ctas: int
    num_stages: int
    minRegAutoWS: Optional[int]
    maxRegAutoWS: Optional[int]
    pingpongAutoWS: Optional[bool]
    enable_fp_fusion: bool
    launch_cooperative_grid: bool
    extern_libs: tuple[tuple[str, str], ...]
    configs: list[dict[tuple[int, ...], list[KernelAttr]]]
    specialization_data: str
    is_warmup: bool


class JITHook(Protocol):

    def __call__(
        self,
        *,
        key: str,
        repr: str,
        fn: JitFunctionInfo,
        compile: JITHookCompileInfo,
        is_manual_warmup: bool,
        already_compiled: bool,
    ) -> Optional[bool]:
        ...


class PipelineStagesHook(Protocol):

    def __call__(self, stages, options, language, capability):
        ...


class runtime_knobs(base_knobs):
    interpret: env_bool = env_bool("TRITON_INTERPRET")
    # debug is on critical path for kernel launches
    # avoid repeated reads from env-var by calling get directly
    debug: bool = env_bool("TRITON_DEBUG").get()
    # sanitize_overflow enables overflow checking for integer operations
    sanitize_overflow: bool = env_bool("TRITON_SANITIZE_OVERFLOW").get()
    override_arch: env_opt_str = env_opt_str("TRITON_OVERRIDE_ARCH")

    launch_enter_hook: HookChain[LaunchHook] = HookChain()
    launch_exit_hook: HookChain[LaunchHook] = HookChain(reversed=True)
    kernel_load_start_hook: HookChain[InitHandleHook] = HookChain()
    kernel_load_end_hook: HookChain[InitHandleHook] = HookChain(reversed=True)

    # hook to unload module when kernel is freed
    kernel_unload_hook: HookChain[InitHandleHook] = HookChain()

    # Hook for inspecting compiled functions and modules
    jit_cache_hook: Optional[JITHook] = None
    # Hook to signal that a kernel is done compiling and inspect compiled function.
    # jit_cache_hook will always be called before compilation and jit_post_compile_hook after.
    jit_post_compile_hook: Optional[JITHook] = None

    # Hook for inspecting compiler pipeline stages
    add_stages_inspection_hook: Optional[PipelineStagesHook] = None

    # Shared C dispatcher and FastCache controls apply to all supported backends.
    # Keep the environment names stable for existing users.
    use_triton_dispatcher: env_bool = env_bool("TRITON_USE_C_DISPATCHER", True)
    use_autotune_c_cache: env_bool = env_bool("TRITON_AUTOTUNE_USE_C_CACHE", True)
    enable_c_cache: env_bool = env_bool("TRITON_ENABLE_C_CACHE", True)


class language_knobs(base_knobs):
    fp32_default: env_opt_str = env_opt_str("TRITON_F32_DEFAULT")
    default_fp_fusion: env_bool = env_bool("TRITON_DEFAULT_FP_FUSION", True)
    force_disable_fp_fusion: env_bool = env_bool("TRITON_FORCE_DISABLE_FP_FUSION")
    allow_fp_fusion: env_bool = env_bool("TRITON_ALLOW_FP_FUSION")
    strict_reduction_ordering: env_bool = env_bool("TRITON_STRICT_REDUCTION_ORDERING")
    allow_npot: env_bool = env_bool("TRITON_ALLOW_NPOT")

    def fp_fusion_enabled(self, requested: Optional[bool]) -> bool:
        return self.allow_fp_fusion and not self.force_disable_fp_fusion and (self.default_fp_fusion
                                                                              if requested is None else requested)


class nvidia_knobs(base_knobs):
    cuobjdump: env_nvidia_tool = env_nvidia_tool("cuobjdump")
    nvdisasm: env_nvidia_tool = env_nvidia_tool("nvdisasm")
    ptxas: env_nvidia_tool = env_nvidia_tool("ptxas")

    dump_nvptx: env_bool = env_bool("NVPTX_ENABLE_DUMP")
    use_slp_vectorizer: env_bool = env_bool("TRITON_USE_SLP_VECTORIZER", False)
    disable_ptxas_opt: env_bool = env_bool("DISABLE_PTXAS_OPT")
    ptxas_options: env_opt_str = env_opt_str("PTXAS_OPTIONS")
    mock_ptx_version: env_opt_str = env_opt_str("TRITON_MOCK_PTX_VERSION")
    dump_ptxas_log: env_bool = env_bool("TRITON_DUMP_PTXAS_LOG")
    # Keep real source paths in PTX .file directives instead of virtualizing them
    # to <source>/<basename>, so profilers like ncu can resolve the source files.
    preserve_ptx_source_paths: env_bool = env_bool("TRITON_PRESERVE_PTX_SOURCE_PATHS")

    libdevice_path: env_opt_str = env_opt_str("TRITON_LIBDEVICE_PATH")
    libcuda_path: env_opt_str = env_opt_str("TRITON_LIBCUDA_PATH")
    use_meta_ws: env_bool = env_bool("TRITON_USE_META_WS")
    use_nvws_semaphores: env_bool = env_bool("TRITON_NVWS_USE_SEMAPHORES")
    use_nvws_meta: env_bool = env_bool("TRITON_NVWS_USE_META")
    # Re-issue tcgen05 MMAs that share operand A so A is read once through the
    # collector buffer (see triton-nvidia-mma-collector-reuse).
    disable_mma_collector_reuse: env_bool = env_bool("TRITON_DISABLE_MMA_COLLECTOR_REUSE")

    # Deprecated aliases. Use knobs.runtime for shared dispatcher controls.
    @property
    def use_triton_dispatcher(self) -> bool:
        return runtime.use_triton_dispatcher

    @use_triton_dispatcher.setter
    def use_triton_dispatcher(self, value: bool) -> None:
        runtime.use_triton_dispatcher = value

    @use_triton_dispatcher.deleter
    def use_triton_dispatcher(self) -> None:
        del runtime.use_triton_dispatcher

    @property
    def use_autotune_c_cache(self) -> bool:
        return runtime.use_autotune_c_cache

    @use_autotune_c_cache.setter
    def use_autotune_c_cache(self, value: bool) -> None:
        runtime.use_autotune_c_cache = value

    @use_autotune_c_cache.deleter
    def use_autotune_c_cache(self) -> None:
        del runtime.use_autotune_c_cache

    @property
    def enable_c_cache(self) -> bool:
        return runtime.enable_c_cache

    @enable_c_cache.setter
    def enable_c_cache(self, value: bool) -> None:
        runtime.enable_c_cache = value

    @enable_c_cache.deleter
    def enable_c_cache(self) -> None:
        del runtime.enable_c_cache

    # Environment used to spawn the NVIDIA tools above. `None` inherits the
    # current environment. Packagers whose interpreter runs with an environment
    # that is hostile to standalone binaries -- e.g. an LD_PRELOAD'd allocator
    # that only resolves its own symbols inside the host interpreter -- can
    # install a callable here to sanitize it. Set it before the first tool
    # lookup: `NvidiaTool.probe` caches per path.
    tool_env: Union[Callable[[], Optional[dict[str, str]]], None] = None

    def get_tool_env(self) -> Optional[dict[str, str]]:
        return self.tool_env() if self.tool_env is not None else None

    # Number of buffers for the dynamic-persistent tile-id broadcast channel
    # (cross-partition run-once atomic support). 1 = single-stage.
    ws_tile_prefetch_depth: env_int = env_int("TRITON_WS_TILE_PREFETCH_DEPTH", 1)
    # TMEM memory-planner top-K packing search. topk>1 enumerates the top-K
    # column packings; pick selects which rank to apply (0 = cost/occupancy-best,
    # == the default first-fit result); topk_dump writes the ranked packings as
    # JSON for a harness. Prefer these knobs over the TRITON_WS_MEM_PLAN_* env
    # vars so tests can scope them (knobs.nvidia.scope()) without leaking global
    # env state across a batch run.
    ws_mem_plan_topk: env_int = env_int("TRITON_WS_MEM_PLAN_TOPK", 1)
    ws_mem_plan_pick: env_int = env_int("TRITON_WS_MEM_PLAN_PICK", 0)
    ws_mem_plan_topk_dump: env_opt_str = env_opt_str("TRITON_WS_MEM_PLAN_TOPK_DUMP")
    use_modulo_schedule: env_opt_str = env_opt_str("TRITON_USE_MODULO_SCHEDULE")
    use_list_schedule: env_bool = env_bool("TRITON_USE_LIST_SCHEDULE")
    use_llm_schedule: env_bool = env_bool("TRITON_USE_LLM_SCHEDULE")
    use_joint_schedule: env_bool = env_bool("TRITON_USE_JOINT_SCHEDULE")
    # Terminal policy when the joint solver cannot produce a complete verified
    # schedule. Off (default) falls back to the baseline schedule + partition
    # path and emits a remark; on turns every terminal trigger into a
    # compilation error. Read on the C++ side, mirrored here so tests can scope
    # it (knobs.nvidia.scope()) instead of leaking global env state.
    modulo_strict_error: env_bool = env_bool("TRITON_MODULO_STRICT_ERROR")
    disable_wsbarrier_reorder: env_bool = env_bool("TRITON_DISABLE_WSBARRIER_REORDER")
    promote_mbarrier_to_named_barrier: env_bool = env_bool("TRITON_PROMOTE_MBAR_TO_NAMED_BARRIER")
    # Read-only TLX looped-barrier remarks; does not enable barrier promotion.
    report_tlx_barrier_hotspots: env_bool = env_bool("TRITON_REPORT_BARRIER_HOTSPOTS")
    use_no_compile_launcher: env_bool = env_bool("TRITON_USE_NO_COMPILE_LAUNCHER")
    auto_tma: env_bool = env_bool("TRITON_AUTO_TMA")
    auto_tma_device: env_bool = env_bool("TRITON_AUTO_TMA_DEVICE")
    generate_subtiled_region: env_bool = env_bool("TRITON_GENERATE_SUBTILED_REGION")
    # When True, run the triton-nvidia-interleave-tmem pass on Blackwell.
    # Default ON; set TRITON_ENABLE_INTERLEAVE_TMEM=0 to opt out for A/B
    # testing against the operand-D back-edge channel fix.
    enable_interleave_tmem: env_bool = env_bool("TRITON_ENABLE_INTERLEAVE_TMEM", True)
    # Default ON; opt out with TRITON_ENABLE_UNIFY_WS_BARRIER_LOCATIONS=0.
    enable_unify_ws_barrier_locations: env_bool = env_bool("TRITON_ENABLE_UNIFY_WS_BARRIER_LOCATIONS", True)
    enable_tileir: env_bool = env_bool("ENABLE_TILE")
    disable_budget_aware_layout_conversion: env_bool = env_bool("TRITON_DISABLE_BUDGET_AWARE_LAYOUT_CONVERSION")
    # Gate opt-in perf-benchmark tests (do_bench sweeps) so unit-test runs do
    # not pay the perf-sweep cost.
    run_perf: env_bool = env_bool("TRITON_RUN_PERF")
    # M2 (bitequiv): tritongpu-optimize-reduction-layout tunables, forwarded as
    # pass Options. The pass always runs at end of make_ttgir.
    red_ordering_strategy: env_str = env_str("TRITON_RED_ORDERING_STRATEGY", "ideal")
    red_ordering_min_underparallel: env_int = env_int("TRITON_RED_ORDERING_MIN_UNDERPARALLEL", 8)
    red_ordering_max_elems_per_thread: env_int = env_int("TRITON_RED_ORDERING_MAX_ELEMS_PER_THREAD", 256)


class amd_knobs(base_knobs):
    codegen_path: env_opt_str = env_opt_str("TRITON_AMD_CODEGEN_PATH")
    bitcode_path: env_opt_str = env_opt_str("TRITON_AMD_BITCODE_PATH")
    # use_buffer_ops is read once per tensor arg on the kernel launch critical path
    # avoid repeated reads from env-var by calling get directly
    use_buffer_ops: bool = env_bool("AMDGCN_USE_BUFFER_OPS", True).get()
    # Note: This requires use_buffer_ops be true to have any effect
    use_buffer_atomics: env_bool = env_bool("AMDGCN_USE_BUFFER_ATOMICS", True)
    # Note: This requires use_buffer_ops be true to have any effect
    buffer_ops_analyze_small_tensor_range: env_bool = env_bool("AMDGCN_ANALYZE_SMALL_TENSOR_RANGE", False)
    dump_amdgcn: env_bool = env_bool("AMDGCN_ENABLE_DUMP")
    libhip_path: env_opt_str = env_opt_str("TRITON_LIBHIP_PATH")

    # We use strs so that we can have a default value based on other runtime info
    use_block_pingpong: env_opt_bool = env_opt_bool("TRITON_HIP_USE_BLOCK_PINGPONG")
    use_in_thread_transpose: env_opt_bool = env_opt_bool("TRITON_HIP_USE_IN_THREAD_TRANSPOSE")
    use_async_copy: env_opt_bool = env_opt_bool("TRITON_HIP_USE_ASYNC_COPY")
    use_coexec_scheduler: env_opt_bool = env_opt_bool("TRITON_HIP_USE_COEXEC_SCHEDULER")
    use_expert_scheduling: env_opt_bool = env_opt_bool("TRITON_HIP_USE_EXPERT_SCHEDULING")
    # Experimental: default for HIPOptions.counter_padding when a kernel does not set it.
    counter_padding: env_opt_bool = env_opt_bool("TRITON_HIP_COUNTER_PADDING")
    enable_ttgir_schedule: env_bool = env_bool("TRITON_AMD_TTGIR_SCHEDULE")

    # Enable the anchor_lds_bases HIP option for every kernel.
    anchor_lds_bases: env_bool = env_bool("TRITON_HIP_ANCHOR_LDS_BASES")

    # Path to dump MIR files for debugging/analysis
    dump_mir: env_opt_str = env_opt_str("TRITON_DUMP_MIR")
    # Path to externally-provided MIR files to use instead of generated ones
    swap_mir: env_opt_str = env_opt_str("TRITON_SWAP_MIR")
    # Enable machine instruction scheduler in MIR swap mode
    swap_mir_enable_misched: env_bool = env_bool("TRITON_SWAP_MIR_ENABLE_MISCHED", False)


class proton_knobs(base_knobs):
    disable: env_bool = env_bool("TRITON_PROTON_DISABLE", False)
    cupti_lib_dir: env_str = env_str(
        "TRITON_CUPTI_LIB_PATH",
        str(pathlib.Path(__file__).parent.absolute() / "backends" / "nvidia" / "lib" / "cupti"),
    )
    cupti_lib_blackwell_dir: env_str = env_str(
        "TRITON_CUPTI_LIB_BLACKWELL_PATH",
        str(pathlib.Path(__file__).parent.absolute() / "backends" / "nvidia" / "lib" / "cupti-blackwell"),
    )
    hsa_runtime_path: env_opt_str = env_opt_str("TRITON_HSA_RUNTIME_PATH")
    hsa_runtime_library: env_opt_str = env_opt_str("TRITON_HSA_RUNTIME_LIBRARY")
    rocprofiler_sdk_include_path: env_opt_str = env_opt_str("TRITON_ROCPROFILER_SDK_INCLUDE_PATH")
    rocprofiler_sdk_lib_path: env_opt_str = env_opt_str("TRITON_ROCPROFILER_SDK_LIB_PATH")
    rocprofiler_sdk_library: env_opt_str = env_opt_str("TRITON_ROCPROFILER_SDK_LIBRARY")
    roctracer_lib_path: env_opt_str = env_opt_str("TRITON_ROCTRACER_LIB_PATH")
    roctracer_library: env_opt_str = env_opt_str("TRITON_ROCTRACER_LIBRARY")
    roctx_lib_path: env_opt_str = env_opt_str("TRITON_ROCTX_LIB_PATH")
    roctx_library: env_str = env_str("TRITON_ROCTX_LIBRARY", "libroctx64.so")
    profile_buffer_size: env_int = env_int("TRITON_PROFILE_BUFFER_SIZE", 64 * 1024 * 1024)
    profile_metric_buffer_size: env_int = env_int("TRITON_PROFILE_METRIC_BUFFER_SIZE", 64 * 1024 * 1024)
    enable_nvtx: env_bool = env_bool("TRITON_ENABLE_NVTX", True)
    # This knob is effective only on Blackwell+ GPUs.
    #
    # When enabled, the profiling session must start after CUDA driver
    # initialization but before the CUDA context is created.
    #
    # You can ensure this in one of the following ways:
    #
    # 1) Use the `proton` CLI tool to launch the Python script, e.g.:
    #    `TRITON_ENABLE_HW_TRACE=1 proton python my_script.py`
    #
    # 2) Call `proton.start()` immediately after importing Proton, e.g.:
    #    ```python
    #    import triton
    #    import triton.profiler as proton
    #    triton.knobs.proton.enable_hw_trace = True
    #    proton.start(hook="triton")
    #    ```
    enable_hw_trace: env_bool = env_bool("TRITON_ENABLE_HW_TRACE", False)


build = build_knobs()
redis = redis_knobs()
cache = cache_knobs()
compilation = compilation_knobs()
autotuning = autotuning_knobs()
runtime = runtime_knobs()
language = language_knobs()
nvidia = nvidia_knobs()
amd = amd_knobs()
proton = proton_knobs()


def refresh_knobs():
    runtime.debug = env_bool("TRITON_DEBUG").get()
    runtime.sanitize_overflow = env_bool("TRITON_SANITIZE_OVERFLOW").get()
    compilation.instrumentation_mode = env_str("TRITON_INSTRUMENTATION_MODE", "").get()
    amd.use_buffer_ops = env_bool("AMDGCN_USE_BUFFER_OPS", True).get()
