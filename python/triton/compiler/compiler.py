from __future__ import annotations

import copy
import functools
import hashlib
from contextlib import ExitStack
import json
import logging
import os
import re
import time
import warnings
import weakref
from pathlib import Path

from .. import __version__, knobs
from .._C.libtriton import get_cache_invalidating_env_vars, ir
from ..backends import backends
from ..backends.compiler import BaseBackend, GPUTarget, Language
from ..magnon.flags import apply_enabled as _compile_iq_apply_enabled, collect_enabled as _compile_iq_collect_enabled
from ..runtime.autotuner import OutOfResources
from ..runtime.cache import (
    FileCacheManager,
    get_cache_key,
    get_cache_manager,
    get_dump_manager,
    get_override_manager,
)
from ..runtime.driver import driver
from ..tools.disasm import get_sass

logger: logging.Logger = logging.getLogger(__name__)
# - ^\s*tt\.func\s+ : match the start of the string, any leading whitespace, the keyword func,
#    and any following whitespace
# - (public\s+)? : optionally match the keyword public and any following whitespace
# - (@\w+) : match an @ symbol followed by one or more word characters
#   (letters, digits, or underscores), and capture it as group 1 (the function name)
# - (\((?:%\w+: \S+(?: \{\S+ = \S+ : \S+\})?(?:, )?)*\)) : match a pair of parentheses enclosing
#   zero or more arguments separated by commas, and capture it as group 2 (the argument list)
# - (attributes \{[\S\s]+\})? : optionally match attributes enclosed in braces and capture it as group 3
ptx_prototype_pattern = r"\.(?:visible|extern)\s+\.(?:entry|func)\s+(\w+)\s*\(([^)]*)\)"
prototype_pattern = {
    "ptx": ptx_prototype_pattern,
}

ptx_arg_type_pattern = r"\.param\s+\.(\w+)"
arg_type_pattern = {
    "ptx": ptx_arg_type_pattern,
}


def _target_supports_triton_dispatcher(target) -> bool:
    return getattr(target, "backend", None) in ("cuda", "hip")


def convert_type_repr(x):
    # Currently we only capture the pointer type and assume the pointer is on global memory.
    # TODO: Capture and support shared memory space
    match = re.search(r'!tt\.ptr<([^,]+)', x)
    tma = re.search(r'tt.nv_tma_desc = 1', x)
    if tma is not None:
        return 'nvTmaDesc'
    x = re.sub(r' {[^}]+}', '', x)
    if match is not None:
        return '*' + convert_type_repr(match.group(1))
    return x


class ASTSource:

    def __init__(self, fn, signature, constexprs=None, attrs=None) -> None:
        self.fn = fn
        self.language = Language.TRITON
        self.ext = "ttir"
        self.name = fn.__name__
        self.signature = signature
        self.constants = dict()
        if constexprs is not None:
            for k, v in constexprs.items():
                k = (fn.arg_names.index(k), ) if isinstance(k, str) else k
                assert isinstance(k, tuple)
                self.constants[k] = v
        self.attrs = attrs or dict()
        for k in self.signature.keys():
            if not isinstance(k, str):
                raise TypeError("Signature keys must be string")

    def hash(self):
        sorted_sig = [v for k, v in sorted(self.signature.items())]
        get_key = lambda x: x.cache_key if hasattr(x, 'cache_key') else str(x)
        # Optional constexprs can have the same values at different argument
        # positions. Include their paths so omitted defaults cannot alias a
        # different specialization in the cache.
        constants_key = repr([(k, get_key(v)) for k, v in sorted(self.constants.items())])
        key = f"{self.fn.cache_key}-{str(self.attrs)}-{sorted_sig}-{constants_key}"
        return hashlib.sha256(key.encode("utf-8")).hexdigest()

    def make_ir(self, target: GPUTarget, options, codegen_fns, module_map, context):
        from .code_generator import ast_to_ttir
        src = self
        if getattr(options, "sr_mode", "") == "enabled":
            # The JIT reuses `attrs` after compilation, so launch values go on a copy.
            src = copy.copy(self)
            src.attrs = {path: list(specs) for path, specs in self.attrs.items()}
            for name, value in options.sr_launch:
                src.attrs.setdefault((self.fn.arg_names.index(name), ), []).append(("tt.sr_value", value))
        module = ast_to_ttir(self.fn, src, context=context, options=options, codegen_fns=codegen_fns,
                             module_map=module_map)
        if post_ast_lowering := codegen_fns.get("post_ast_lowering"):
            post_ast_lowering(module)
        return module

    def parse_options(self):
        return dict()


class IRSource:

    def __init__(self, path, context, backend):
        self.path = path
        path = Path(path)
        self.ext = path.suffix[1:]
        self.language = Language.GLUON if self.ext == "glir" else Language.TRITON
        self.src = path.read_text(encoding="utf-8")
        ir.load_dialects(context)
        backend.load_dialects(context)

        # We don't have a easy-to-use PTX parser that we can use, so keep that regex for now.
        # TODO - replace with a proper parser
        if self.ext == "ptx":
            match = re.search(prototype_pattern[self.ext], self.src, re.MULTILINE)
            self.name = match.group(1)
            signature = match.group(2)
            types = re.findall(arg_type_pattern[self.ext], signature)
            self.signature = {k: convert_type_repr(ty) for k, ty in enumerate(types)}
        else:
            self.module = ir.parse_mlir_module(self.path, context)
            fn_name = self.module.get_entry_func_name()
            self.name = "@" + fn_name
            funcOp = self.module.get_function(fn_name)
            func_ty = self.module.get_function_signature(funcOp)
            self.signature = {k: ty for k, ty in enumerate(func_ty)}

    def hash(self):
        return hashlib.sha256(f"{self.ext}-{self.src}".encode("utf-8")).hexdigest()

    def make_ir(self, target: GPUTarget, options, codegen_fns, module_map, context):
        self.module.context = context
        return self.module

    def parse_options(self):
        if self.ext in ("glir", "ttgir"):
            num_warps = self.module.get_int_attr("ttg.num-warps")
            assert num_warps is not None, "Unable to parse ttg.num-warps attribute"
            options = {'num_warps': num_warps}
            num_ctas = self.module.get_int_attr("ttg.num-ctas")
            if num_ctas is not None:
                options['num_ctas'] = num_ctas
            return options
        return dict()


@functools.lru_cache()
def _max_shared_mem(device, driver_utils):
    return driver_utils.get_device_properties(device)["max_shared_mem"]


def max_shared_mem(device):
    return _max_shared_mem(device, driver.active.utils)


def parse(full_name, ext, context):
    if ext == "ttir" or ext == "glir" or ext == "ttgir" or ext == "ttcir" or ext == "tttcir":
        module = ir.parse_mlir_module(full_name, context)
        module.context = context
        return module
    if ext == "llir" or ext == "ptx" or ext == "amdgcn" or ext == "asm":
        return Path(full_name).read_text(encoding="utf-8")
    if ext == "cubin" or ext == "hsaco" or ext == "so":
        return Path(full_name).read_bytes()


def filter_traceback(e: BaseException):
    """
    Removes code_generator.py and related files from tracebacks.

    These are uninteresting to the user -- "just show me *my* code!"
    """
    if knobs.compilation.front_end_debugging:
        return

    if e.__cause__ is not None:
        filter_traceback(e.__cause__)
    if e.__context__ is not None:
        filter_traceback(e.__context__)

    # If a user has a file that matches one of these, they're out of luck.
    BAD_FILES = [
        "/triton/compiler/code_generator.py",
        "/ast.py",
    ]
    BAD_FILES = [bad_file.replace("/", os.sep) for bad_file in BAD_FILES]

    tb = e.__traceback__
    frames = []
    while tb is not None:
        if not any(f for f in BAD_FILES if tb.tb_frame.f_code.co_filename.endswith(f)):
            frames.append(tb)
        tb = tb.tb_next

    for (cur_frame, next_frame) in zip(frames, frames[1:]):
        cur_frame.tb_next = next_frame

    if not frames:
        e.__traceback__ = None
    else:
        frames[-1].tb_next = None
        e.__traceback__ = frames[0]


class CompileTimer:

    def __init__(self) -> None:
        self.start: float = time.time()
        self.ir_initialization_end: float | None = None
        self.lowering_stage_ends: list[tuple[str, float]] = []
        self.store_results_end: float | None = None

    def finished_ir_initialization(self) -> None:
        self.ir_initialization_end = time.time()

    def stage_finished(self, stage_name: str) -> None:
        self.lowering_stage_ends.append((stage_name, time.time()))

    def end(self) -> knobs.CompileTimes:
        timestamp = time.time()
        if self.ir_initialization_end is None:
            self.ir_initialization_end = timestamp
        else:
            self.store_results_end = timestamp

        def delta(start: float, end: float | None) -> int:
            if end is None:
                return 0
            return int((end - start) * 1000000)

        lowering_stage_durations = []
        stage_start = self.ir_initialization_end
        for stage_name, stage_end in self.lowering_stage_ends:
            lowering_stage_durations.append((stage_name, delta(stage_start, stage_end)))
            stage_start = stage_end

        return knobs.CompileTimes(
            ir_initialization=delta(self.start, self.ir_initialization_end),
            lowering_stages=lowering_stage_durations,
            store_results=delta(stage_start, self.store_results_end),
        )


# Facebook begin T207797237
def _sanitize_extern_libs(options):
    options = dict(options)
    options["extern_libs"] = [name for name, path in options.get("extern_libs", [])]
    return options


# Facebook end T207797237


def _replace_ptx_line_info(ptx_text: str, ptx_file_path: str) -> str:
    lines = [line for line in ptx_text.split('\n') if not line.strip().startswith('.loc')]
    # replace ".file"
    for i in range(len(lines)):
        line = lines[i]
        if line.strip().startswith('.file'):
            lines[i] = line.split('"')[0] + f'"{ptx_file_path}"'

    i = 0
    while i < len(lines):
        # for iteration i, we're actually looking at file line i+1
        if any(x in lines[i] for x in ('bar', 'sync', 'wait')):
            # if i==1, insert ".loc\t1 3, 1" at file line 2, and original line 2 moves to line 3
            lines.insert(i, f".loc\t1 {i+2} 1")
            i += 2
            continue
        i += 1

    with open(ptx_file_path, 'w') as f:
        f.write('\n'.join(lines))
    return '\n'.join(lines)


def compile(src, target=None, options=None, _env_vars=None):
    with ExitStack() as build_stack:
        return _compile(src, target, options, _env_vars, build_stack)


def _compile(src, target, options, _env_vars, build_stack):
    compilation_listener = knobs.compilation.listener
    if compilation_listener:
        timer = CompileTimer()

    if target is None:
        target = driver.active.get_current_target()
    assert isinstance(target, GPUTarget), "target must be of GPUTarget type"
    backend = make_backend(target)
    ir_source = not isinstance(src, ASTSource)
    # create backend
    if ir_source:
        assert isinstance(src, str), "source must be either AST or a filepath"
        context = ir.context()
        src = IRSource(src, context, backend)

    extra_options = src.parse_options()
    options = backend.parse_options(dict(options or dict(), **extra_options))
    # create cache manager
    env_vars = get_cache_invalidating_env_vars() if _env_vars is None else _env_vars
    key = get_cache_key(src, backend, options, env_vars=env_vars)
    if knobs.runtime.add_stages_inspection_hook is not None:
        inspect_stages_key, inspect_stages_hash = knobs.runtime.add_stages_inspection_hook()
        key += inspect_stages_key
    hash = hashlib.sha256(key.encode("utf-8")).hexdigest()
    fn_cache_manager = get_cache_manager(hash)
    # For dumping/overriding only hash the source as we want it to be independent of triton
    # core changes to make it easier to track kernels by hash.
    enable_override = knobs.compilation.override
    enable_ir_dump = knobs.compilation.dump_ir
    store_only_binary = knobs.compilation.store_binary_only
    fn_override_manager = get_override_manager(src.hash()) if enable_override else None
    # For dumping, use fn.cache_key as base directory when autotuning (consistent across configs).
    # Otherwise use src.hash() to keep different constant values in separate directories.
    if enable_ir_dump and knobs.autotuning.print and not ir_source:
        dump_base_key = hashlib.sha256(src.fn.cache_key.encode("utf-8")).hexdigest()
    else:
        dump_base_key = src.hash()
    fn_dump_manager = get_dump_manager(dump_base_key) if enable_ir_dump else None
    if enable_ir_dump and knobs.autotuning.print:
        # Build readable config name from constants (block sizes) and options (warps, stages, ctas)
        config_parts = []
        if not ir_source:
            # Map constant indices back to arg names for readable output
            arg_names = src.fn.arg_names
            for idx, val in sorted(src.constants.items()):
                if isinstance(idx, tuple) and len(idx) == 1:
                    name = arg_names[idx[0]]
                    # Shorten common prefixes for brevity
                    short_name = name.replace("BLOCK_SIZE_", "B").replace("GROUP_SIZE_", "G")
                    config_parts.append(f"{short_name}_{val}")
        config_parts.append(f"warps{options.num_warps}")
        config_parts.append(f"stages{options.num_stages}")
        config_parts.append(f"ctas{options.num_ctas}")
        config_name = "_".join(config_parts)
        if len(config_name) > 240:
            config_name = config_name[:200] + "_" + hashlib.sha256(config_name.encode()).hexdigest()[:16]
        config_dump_dir = os.path.join(fn_dump_manager.cache_dir, config_name)
        os.makedirs(config_dump_dir, exist_ok=True)
        fn_dump_manager.cache_dir = config_dump_dir
        print(f"  IR dump dir: {config_dump_dir}", flush=True)
    # Pre-truncate the file name here to avoid hitting the 255 character limit on common platforms.
    # The final file name in the cache will have a format of f"{filename}.{ext}.tmp.pid_{pid}_{uuid}".
    # A PID string can be 5-character long. A UUID string has typically 36 characters. Let's truncate
    # the file name to 150 characters to be safe.
    file_name = src.name[:150]
    metadata_filename = f"{file_name}.json"
    metadata_group = fn_cache_manager.get_group(metadata_filename) or {}
    metadata_path = metadata_group.get(metadata_filename)
    always_compile = knobs.compilation.always_compile
    if (metadata_path is None and not always_compile and type(fn_cache_manager) is FileCacheManager
            and not enable_override and not enable_ir_dump and knobs.runtime.add_stages_inspection_hook is None):
        # Concurrent JIT callers can miss the same group before its owner has
        # published it. Recheck the exact group once the builder releases it.
        build_stack.enter_context(fn_cache_manager._lock_compile(metadata_filename))
        metadata_group = fn_cache_manager.get_group(metadata_filename) or {}
        metadata_path = metadata_group.get(metadata_filename)
    if not always_compile and metadata_path is not None:
        build_stack.close()
        # cache hit!
        res = _maybe_apply_compile_iq(CompiledKernel(src, metadata_group, hash))
        if compilation_listener:
            compilation_listener(
                src=src,
                metadata=res.metadata._asdict(),
                metadata_group=metadata_group,
                times=timer.end(),
                cache_hit=True,
            )
        return res

    # initialize metadata
    metadata = {
        "hash": hash,
        "target": target,
        **options.__dict__,
        **env_vars,
    }
    metadata["triton_version"] = __version__
    # run compilation pipeline  and populate metadata
    stages = dict()
    backend.add_stages(stages, options, src.language)
    first_stage = list(stages.keys()).index(src.ext)
    # when the source is an IR file, don't apply the passes related to this stage. This makes it easier to write IR level tests.
    if ir_source:
        first_stage += 1

    # For IRSource, we have already grabbed the context + called both
    # ir.load_dialects and backend.load_dialects.
    if not isinstance(src, IRSource):
        context = ir.context()
        ir.load_dialects(context)
        backend.load_dialects(context)

    codegen_fns = backend.get_codegen_implementation(options)
    module_map = backend.get_module_map()
    try:
        module = src.make_ir(target, options, codegen_fns, module_map, context)
        if not isinstance(module, str):
            module.validate_stochastic_rounding(target.backend)
    except Exception as e:
        filter_traceback(e)
        raise

    if ir_source:
        ir_filename = f"{file_name}.{src.ext}"
        metadata_group[ir_filename] = fn_cache_manager.put(module, ir_filename)
    else:
        ir_filename = f"{file_name}.source"
        metadata_group[ir_filename] = fn_cache_manager.put(module, ir_filename)

    use_ir_loc = knobs.compilation.use_ir_loc
    if ir_source and use_ir_loc:
        module.create_location_snapshot(src.path)
        print(f"Creating new locations for {src.path}")

    if compilation_listener:
        timer.finished_ir_initialization()
    for ext, compile_ir in list(stages.items())[first_stage:]:
        next_module = compile_ir(module, metadata)
        ir_filename = f"{file_name}.{ext}"
        if fn_override_manager is None:
            # Users can override kernels at scale by setting `ir_override` in autotune config
            # without TRITON_KERNEL_OVERRIDE
            if (ir_override := metadata.get("ir_override", None)) and ir_override.endswith(f".{ext}"):
                print(f"\nOverriding IR with filename set in triton config {src.constants}: {ir_override}")
                next_module = parse(ir_override, ext, context)
        elif full_name := fn_override_manager.get_file(ir_filename):
            print(f"\nOverriding kernel with file {full_name}")
            next_module = parse(full_name, ext, context)
        # If TRITON_STORE_BINARY_ONLY is 1, only store cubin/hsaco/json
        if (not store_only_binary) or (ext in ("cubin", "hsaco", "json")):
            metadata_group[ir_filename] = fn_cache_manager.put(next_module, ir_filename)

        if knobs.compilation.use_ptx_loc and ext == 'ptx':
            assert type(next_module) is str, f"expecting str ptx, but got {type(next_module)}"
            full_ptx_path = fn_cache_manager.get_file(ir_filename).replace('.ptx', '.modifiled.ptx')
            next_module = _replace_ptx_line_info(next_module, full_ptx_path)
        if fn_dump_manager is not None:
            fn_dump_manager.put(next_module, ir_filename)
            if ext == "cubin":
                sass = get_sass(next_module)
                fn_dump_manager.put(sass, file_name + ".sass")
        # use an env variable to parse ir from file
        if use_ir_loc == ext:
            ir_full_name = fn_cache_manager.get_file(ir_filename)
            next_module.create_location_snapshot(ir_full_name)
            print(f"Creating new locations for {ir_full_name}")
        module = next_module
        if compilation_listener:
            timer.stage_finished(ext)
    # write-back metadata
    # facebook begin T207797237
    # Sanitize the metadata; extern_libs comes in (name, path) pairs, but the path is
    # some semi-random temporary location that we do not want to write to cache.
    metadata = _sanitize_extern_libs(metadata)
    # facebook end T207797237
    metadata_group[metadata_filename] = fn_cache_manager.put(json.dumps(metadata, default=vars), metadata_filename,
                                                             binary=False)
    # Generate Level 0 launch metadata schema if the backend supports it.
    if hasattr(backend, "make_launch_metadata"):
        launch_metadata = backend.make_launch_metadata(metadata, src)
        launch_metadata_filename = f"{file_name}.launch_metadata"
        metadata_group[launch_metadata_filename] = fn_cache_manager.put(json.dumps(launch_metadata),
                                                                        launch_metadata_filename, binary=False)
    # Generate Level 1 standalone launcher C source if the backend supports it.
    if hasattr(backend, "make_launcher_src"):
        launcher_src = backend.make_launcher_src(metadata, src)
        launcher_src_filename = f"{file_name}.launcher_src"
        metadata_group[launcher_src_filename] = fn_cache_manager.put(launcher_src, launcher_src_filename, binary=False)
    fn_cache_manager.put_group(metadata_filename, metadata_group)
    build_stack.close()

    # notify any listener
    if compilation_listener:
        compilation_listener(src=src, metadata=metadata, metadata_group=metadata_group, times=timer.end(),
                             cache_hit=False)
    # return handle to compiled kernel
    return _maybe_apply_compile_iq(CompiledKernel(src, metadata_group, hash))


def make_backend(target: GPUTarget) -> BaseBackend:
    actives = [x.compiler for x in backends.values() if x.compiler.supports_target(target)]
    if len(actives) != 1:
        raise RuntimeError(
            f"{len(actives)} compatible backends for target ({target.backend}) ({actives}). There should only be one.")
    return actives[0](target)


def _maybe_apply_compile_iq(compiled_kernel):
    """compile_iq: apply a stored ACF in-memory (gated by TRITON_COMPILE_IQ_APPLY).

    Runs on BOTH the cache-hit and freshly-compiled paths.

    NO-ACF SASS in compilation cache is never overwritten
    """
    if not _compile_iq_apply_enabled():
        return compiled_kernel
    try:
        backend = make_backend(compiled_kernel.metadata.target)
        if hasattr(backend, "apply_compile_iq_acf"):
            backend.apply_compile_iq_acf(compiled_kernel)
    except Exception:
        pass
    return compiled_kernel


class LazyDict:

    def __init__(self, data):
        self.data = data
        self.extras = []

    def get(self):
        for func, args in self.extras:
            self.data = self.data | func(*args)
        self.extras.clear()
        return self.data

    def add(self, func, args):
        self.extras.append((func, args))


class AsmDict(dict):

    def __missing__(self, key):

        if key == "sass":
            value = get_sass(self["cubin"])
        else:
            raise KeyError("Unknown key: '%s'" % key)

        self[key] = value
        return value


def _raise_error(err_ref, *args, **kwargs):
    exc = err_ref()  # follow the weak ref
    if exc is None:
        raise RuntimeError("Original exception has been garbage-collected")
    raise exc


class CompiledKernel:

    def __init__(self, src, metadata_group, hash):
        from collections import namedtuple
        metadata_path = next((Path(p) for c, p in metadata_group.items() if c.endswith(".json")))
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata.get('ctas_per_cga') is not None:
            metadata['ctas_per_cga'] = tuple(metadata['ctas_per_cga'])
        if metadata.get('preferred_ctas_per_cga') is not None:
            metadata['preferred_ctas_per_cga'] = tuple(metadata['preferred_ctas_per_cga'])
        # JSON serialization dumps the target as a dict. Restore it to a GPUTarget.
        target = metadata['target']
        metadata['target'] = GPUTarget(target['backend'], target['arch'], target['warp_size'])
        KernelMetadata = namedtuple('KernelMetadata', sorted(list(metadata.keys())))
        self.metadata = KernelMetadata(**metadata)
        backend = make_backend(self.metadata.target)
        self.packed_metadata = backend.pack_metadata(self.metadata)
        self.src = src
        self.hash = hash
        self.name = self.metadata.name
        # stores the text of each level of IR that was generated during compilation
        asm_files = [Path(p) for c, p in metadata_group.items() if not c.endswith(".json")]
        binary_ext = backend.binary_ext
        self.asm = AsmDict({
            file.suffix[1:]:
            file.read_bytes() if file.suffix[1:] == binary_ext else file.read_text(encoding="utf-8")
            for file in asm_files
        })
        self.metadata_group = metadata_group
        self.kernel = self.asm[binary_ext]
        # binaries are lazily initialized
        # because it involves doing runtime things
        # (e.g., checking amount of shared memory on current device)
        self.module = None
        self._module_pid = None
        self.function = None
        self._run = None
        self._unload_module = None
        self._compile_iq_plain_module = None

    @property
    def launch_metadata_schema(self):
        """Return the Level 0 launch metadata schema as a parsed dict, or None."""
        raw = self.asm.get("launch_metadata")
        if raw is None:
            return None
        return json.loads(raw) if isinstance(raw, str) else raw

    def __del__(self):

        # Forked children inherit module handles that are still owned by the
        # parent's GPU runtime and must not unload them.
        if self.module is not None and self._module_pid == os.getpid():
            if knobs.runtime.kernel_unload_hook is not None:
                knobs.runtime.kernel_unload_hook(self.module, self.function, self.name, self.metadata_group, self.hash)

            if self._unload_module is not None:
                self._unload_module(self.module)
                # compile_iq: the plain module replaced by a winning ACF twin.
                plain_module = getattr(self, "_compile_iq_plain_module", None)
                if plain_module is not None:
                    self._unload_module(plain_module)
            self.module = None
            self._module_pid = None

    def _init_handles(self):
        if self.module is not None:
            return

        # Facebook begin
        # https://fb.workplace.com/groups/1405155842844877/permalink/26366525132947936/
        def raise_(err):
            self._run = functools.partial(_raise_error, weakref.ref(err))
            raise err

        # Facebook end

        active_driver = driver.active
        device = active_driver.get_current_device()
        utils = active_driver.utils
        # create launcher
        run = active_driver.launcher_cls(self.src, self.metadata)
        if hasattr(run, "launcher_bytes") and run.launcher_bytes is not None:
            # Used by external runtimes such as NativeRT.
            self.asm["launcher.so"] = run.launcher_bytes
        self._run = run
        # compile_iq: collect a task / resolve a pending ACF on the first launch through `run`. Gated
        # by TRITON_COMPILE_IQ_COLLECT / _APPLY; reaches kernels that bypass the JITFunction.run hooks.
        if _compile_iq_collect_enabled() or _compile_iq_apply_enabled():
            try:
                from triton.magnon.collector import wrap_launcher
                self._run = wrap_launcher(self, run)
            except ImportError:  # fail-open: launch unwrapped
                pass
        # Backends may reserve additional shared memory at launch time.
        # Read from the unwrapped launcher: the compile_iq wrapper is a plain
        # function without the launcher's attributes.
        shared = getattr(run, "shared", self.metadata.shared)
        # not enough shared memory to run the kernel
        max_shared = max_shared_mem(device)
        if shared > max_shared:
            raise_(
                OutOfResources(shared, max_shared, "shared memory",
                               getattr(self.metadata, "shared_memory_breakdown", None)))
        if hasattr(self.metadata, "tmem_size") and self.metadata.tmem_size is not None:
            # Use blackwell max tmem size for now, this should be moved in device properties
            max_tmem_size = 512  # tmem size in number of columns
            if self.metadata.target.arch == 107:
                max_tmem_size = 576
            if self.metadata.tmem_size > max_tmem_size:
                raise_(OutOfResources(self.metadata.tmem_size, max_tmem_size, "tensor memory"))
        if knobs.runtime.kernel_load_start_hook is not None:
            knobs.runtime.kernel_load_start_hook(self.module, self.function, self.name, self.metadata_group, self.hash)
        # TODO: n_regs, n_spills should be metadata generated when calling `ptxas`
        self._unload_module = utils.unload_module
        self.module, self.function, self.n_regs, self.n_spills, self.n_max_threads = utils.load_binary(
            self.name, self.kernel, shared, device)
        self._module_pid = os.getpid()
        warp_size = self.metadata.warp_size
        if self.metadata.num_warps * warp_size > self.n_max_threads:
            raise_(OutOfResources(self.metadata.num_warps * warp_size, self.n_max_threads, "threads"))
        if knobs.runtime.kernel_load_end_hook is not None:
            knobs.runtime.kernel_load_end_hook(self.module, self.function, self.name, self.metadata_group, self.hash)

        # Create C dispatcher if enabled and schema is available.
        self._launch_shared = shared
        self._build_dispatcher()

    def _build_dispatcher(self):
        # Create C dispatcher (if enabled and schema is available) for the current self.function.
        # Factored out so it can be rebuilt after the function handle is swapped (e.g. the compile_iq
        # free-win competition replacing the plain function with the ACF twin).
        self._dispatcher = None
        self._dispatch_arg_indices = None
        self._num_kernel_args = None
        self._dispatcher_launch = None
        if (knobs.runtime.use_triton_dispatcher and _target_supports_triton_dispatcher(self.metadata.target)
                and "launch_metadata" in self.asm):
            try:
                if self.metadata.target.backend == "hip":
                    from triton.backends.amd.triton_dispatcher_factory import make_triton_dispatcher
                else:
                    from triton.backends.nvidia.triton_dispatcher_factory import make_triton_dispatcher
                schema = json.loads(self.asm["launch_metadata"])
                # Build both values before assigning to self so that a failure
                # in either step leaves both attributes as None (atomic assignment).
                # Auto-TMA kernels carry compiler-synthesized descriptor params
                # that only the variadic CudaLauncher injects; skip the dispatcher
                # (fast path) for them so they fall back to the working launcher.
                # The dispatcher launches with the schema's static shared size, so a launcher
                # that reserves more at launch time (max_occupancy) keeps the launcher path.
                if schema.get("auto_tma_recipes") or getattr(self, "_launch_shared",
                                                             schema["shared_mem"]) != schema["shared_mem"]:
                    dispatcher = None
                else:
                    dispatcher = make_triton_dispatcher(schema, self.function)
                if dispatcher is not None:
                    indices = tuple(a["index"] for a in schema["args"])
                    self._dispatcher = dispatcher
                    self._dispatch_arg_indices = indices
                    self._num_kernel_args = len(schema["args"])
                    self._dispatcher_launch = getattr(self._run, "launch", None)
            except (KeyError, TypeError, ValueError, RuntimeError, json.JSONDecodeError) as e:
                logger.warning("Triton dispatcher creation failed for %s: %s", self.name, e)

    def _compile_iq_resolve(self, grid_0, grid_1, grid_2, stream, bound_args):
        """compile_iq free-win competition (one-shot, fail-open). A tuned ACF cubin candidate was
        stashed at consume (apply_compile_iq_acf); it is a launch-equivalent twin of the plain cubin.
        No regression: plain and ACF are benchmarked with the real launch args (autotuner benchmarker,
        min median) and only the winner is kept as the live function -- plain stays in the pool, so
        this can never be slower than baseline. In-memory only; the compile cache keeps its plain cubin.

        Idempotency: the A/B runs on copies of the launch args (magnon.consume.scratch_args), so
        in-place / accumulating kernels never touch the caller's buffers. When the args cannot be
        copied safely, the A/B is skipped and plain is kept.

        TODO(compile_iq): optional cross-process winner cache (key sha256(PTX) x arch x acf_sha ->
        plain|acf) so later processes skip re-benchmarking; today the winner is in-memory per process.
        TODO(compile_iq): ACF-wedge protection deferred to a separate PR -- the A/B piggybacks on
        Triton's benchmarker (no timeout/watchdog), same exposure as autotuning any config. A stored
        ACF was already screened out-of-process at the factory (spawn + per-candidate timeout +
        self-consistency), so it has run without wedging before reaching consume.
        """
        acf_cubin = getattr(self, "_compile_iq_acf_cubin", None)
        self._compile_iq_acf_cubin = None  # one-shot: resolve once, win or lose
        if acf_cubin is None:
            return
        acf_module = None  # set while the loaded twin is not the live module; unloaded on exit
        try:
            self._init_handles()  # ensure the plain function/module are loaded
            device = driver.active.get_current_device()
            plain_function = self.function
            acf_module, acf_function, _, _, _ = driver.active.utils.load_binary(self.name, acf_cubin,
                                                                                self.metadata.shared, device)
            # Force-apply knob (default off): install the ACF twin without running the plain-vs-ACF
            # competition. Production keeps the no-regression A/B; smoke tests set this so a store HIT
            # deterministically applies regardless of in-process measurement noise.
            if os.environ.get("TRITON_COMPILE_IQ_FORCE_APPLY"):
                self._compile_iq_adopt(acf_module, acf_function, acf_cubin)
                acf_module = None
                if os.environ.get("TRITON_COMPILE_IQ_DEBUG"):
                    print(f"[compile_iq.freewin] {self.name}: FORCE-APPLY -> kept acf "
                          "(competition skipped)", flush=True)
                return
            from triton.magnon.consume import scratch_args

            # Run the A/B on copies so in-place / accumulating kernels never touch the caller's buffers.
            bargs = scratch_args(bound_args.values())
            if bargs is None:
                return  # cannot copy safely: keep plain (the finally unloads the ACF module)

            def _call(func):
                self._run(grid_0, grid_1, grid_2, stream, func, self.packed_metadata, None, None, None, *bargs)

            benchmarker = driver.active.get_benchmarker()
            warmup, rep = knobs.autotuning.warmup, knobs.autotuning.rep
            plain_ms = benchmarker(lambda: _call(plain_function), warmup=warmup, rep=rep, quantiles=(0.5, 0.2, 0.8))[0]
            acf_ms = benchmarker(lambda: _call(acf_function), warmup=warmup, rep=rep, quantiles=(0.5, 0.2, 0.8))[0]
            winner = "acf" if acf_ms < plain_ms else "plain"
            if winner == "acf":
                # ACF wins -> make the twin the live kernel (in-memory only; compile cache untouched).
                self._compile_iq_adopt(acf_module, acf_function, acf_cubin)
                acf_module = None
            if os.environ.get("TRITON_COMPILE_IQ_DEBUG"):
                print(
                    f"[compile_iq.freewin] {self.name}: plain={plain_ms:.4f}ms acf={acf_ms:.4f}ms "
                    f"-> kept {winner}", flush=True)
        except Exception as e:  # never break the user's launch
            if os.environ.get("TRITON_COMPILE_IQ_DEBUG"):
                print(f"[compile_iq.freewin] {self.name}: error (fail-open, kept plain): "
                      f"{type(e).__name__}: {e}", flush=True)
        finally:
            if acf_module is not None and self._unload_module is not None:
                try:
                    self._unload_module(acf_module)
                except Exception:
                    pass

    def _compile_iq_adopt(self, module, function, cubin):
        """Make the ACF twin the live kernel. The plain module stays loaded until __del__, because
        callers may still hold its function handle (see magnon.collector.wrap_launcher)."""
        self._compile_iq_plain_module = self.module
        self.module, self.function, self.kernel = module, function, cubin
        self.asm["cubin"] = cubin
        self._build_dispatcher()  # rebuild the C dispatcher for the new function, if used

    @property
    def run(self):
        if self._run is None or self.module is None:
            self._init_handles()
        return self._run

    def launch_metadata(self, grid, stream, *args):
        if not knobs.runtime.launch_enter_hook:
            return None
        self._init_handles()
        ret = LazyDict({"name": self.name, "function": self.function, "stream": stream})
        if not isinstance(self.src, ASTSource) or self.src.fn.launch_metadata is None:
            return ret
        arg_dict = {name: arg for name, arg in zip(self.src.fn.arg_names, args)}
        ret.add(self.src.fn.launch_metadata, (grid, self.metadata, arg_dict))
        return ret

    def __getitem__(self, grid):
        self._init_handles()

        if self.metadata.target.backend == "hip":
            grid_tuple = tuple(grid) + (1, ) * (3 - len(grid))

            def runner(*args, stream=None):
                if stream is None:
                    device = driver.active.get_current_device()
                    stream = driver.active.get_current_stream(device)
                dispatcher = self._dispatcher
                if (knobs.runtime.use_triton_dispatcher and dispatcher is not None
                        and not knobs.runtime.launch_enter_hook and not knobs.runtime.launch_exit_hook
                        and len(args) == len(self.src.signature)):
                    dispatcher(*grid_tuple, stream, *(args[index] for index in self._dispatch_arg_indices))
                else:
                    launch_metadata = self.launch_metadata(grid_tuple, stream, *args)
                    self.run(*grid_tuple, stream, self.function, self.packed_metadata, launch_metadata,
                             knobs.runtime.launch_enter_hook, knobs.runtime.launch_exit_hook, *args)

            if knobs.runtime.use_triton_dispatcher and self._dispatcher is None:
                warnings.warn(
                    f"[Triton] TRITON_USE_C_DISPATCHER=1 but CompiledKernel '{self.name}' has no C dispatcher, "
                    f"falling back to Python runner",
                    stacklevel=2,
                )
            return runner

        dispatcher = getattr(self, '_dispatcher', None)
        # The dispatcher replicates launcher.launch; a replaced launch must not be bypassed.
        if (knobs.runtime.use_triton_dispatcher and dispatcher is not None and not callable(grid)
                and not knobs.runtime.launch_enter_hook and not knobs.runtime.launch_exit_hook
                and getattr(self._run, "launch", None) is self._dispatcher_launch):
            # Try to create a _TritonJITRunner for maximum speed
            try:
                from triton.backends.nvidia.triton_dispatcher_factory import _load_module
                mod = _load_module()
                grid_tuple = grid if isinstance(grid, tuple) else (grid, )
                while len(grid_tuple) < 3:
                    grid_tuple = grid_tuple + (1, )

                num_kernel_args = self._num_kernel_args

                def slow_path(*args, stream=None):
                    """Fallback: full Python dispatch on cache miss."""
                    if stream is None:
                        stream = driver.active.get_current_stream(driver.active.get_current_device())
                    gx, gy, gz = grid_tuple
                    dispatcher(gx, gy, gz, stream, *args)

                jit_runner = mod._TritonJITRunner(
                    dispatcher=dispatcher,
                    grid=grid_tuple,
                    get_stream_fn=driver.active.get_current_stream,
                    get_device_fn=driver.active.get_current_device,
                    slow_path_fn=slow_path,
                    num_kernel_args=num_kernel_args,
                )
                return jit_runner
            except (KeyError, TypeError, ValueError, RuntimeError, AttributeError) as e:
                logging.warning("_TritonJITRunner creation failed for %s, using fallback: %s", self.name, e)

            # Fallback: Python wrapper around dispatcher
            def runner(*args, stream=None):
                if stream is None:
                    device = driver.active.get_current_device()
                    stream = driver.active.get_current_stream(device)
                gx = grid[0]
                gy = grid[1] if len(grid) > 1 else 1
                gz = grid[2] if len(grid) > 2 else 1
                dispatcher(gx, gy, gz, stream, *args)

            return runner

        def runner(*args, stream=None):
            if stream is None:
                device = driver.active.get_current_device()
                stream = driver.active.get_current_stream(device)
            launch_metadata = self.launch_metadata(grid, stream, *args)
            self.run(grid[0], grid[1], grid[2], stream, self.function, self.packed_metadata, launch_metadata,
                     knobs.runtime.launch_enter_hook, knobs.runtime.launch_exit_hook, *args)

        if (knobs.runtime.use_triton_dispatcher and _target_supports_triton_dispatcher(self.metadata.target)
                and dispatcher is None):
            warnings.warn(
                f"[Triton] TRITON_USE_C_DISPATCHER=1 but CompiledKernel '{self.name}' has no C dispatcher, "
                f"falling back to Python runner",
                stacklevel=2,
            )
        return runner
