from triton.backends.compiler import BaseBackend, GPUTarget, Language
from triton.runtime.errors import attach_shared_memory_breakdown
from triton._C.libtriton import ir, passes, llvm, amd, tlx
from triton import knobs
from triton._instrumentation import instrument as _instrument, is_enabled
from dataclasses import dataclass
import ctypes
from typing import Any, Dict, Tuple
from types import ModuleType
import os
import sys
import hashlib
import tempfile
import re
import functools
import warnings
from pathlib import Path

MAX_INT_32 = 2**31 - 1

# Bump for local AMD LLVM changes that affect generated kernels.
_AMD_CODEGEN_CACHE_VERSION = 10


def get_amd_codegen_path() -> str:
    if knobs.amd.codegen_path is not None:
        return knobs.amd.codegen_path
    if os.name == "nt":
        library = "triton_amd_codegen.dll"
    elif sys.platform == "darwin":
        library = "libtriton_amd_codegen.dylib"
    else:
        library = "libtriton_amd_codegen.so"
    return str(Path(__file__).parent / "lib" / library)


def _triton_version() -> str:
    import triton
    return triton.__version__


def get_amd_bitcode_path(name: str) -> str:
    libdir = Path(knobs.amd.bitcode_path) if knobs.amd.bitcode_path else Path(__file__).parent / "lib"
    return str(libdir / f"{name}.bc")


class _AMDGPUCodegenOptions(ctypes.Structure):
    _fields_ = [
        ("abi_version", ctypes.c_uint32),
        ("triple", ctypes.c_char_p),
        ("processor", ctypes.c_char_p),
        ("features", ctypes.c_char_p),
        ("abi", ctypes.c_char_p),
        ("flags", ctypes.c_char_p),
        ("disabled_passes", ctypes.c_char_p),
        ("enable_fp_fusion", ctypes.c_uint8),
        ("disable_optimization", ctypes.c_uint8),
        ("canonicalize_gep", ctypes.c_uint8),
        ("dump_ir", ctypes.c_uint8),
        ("enable_timing", ctypes.c_uint8),
        # Read only by triton_amdgpu_translate_mir_to_asm.
        ("enable_misched", ctypes.c_uint8),
        ("emit_object", ctypes.c_uint8),
    ]


class _AMDGPUModuleOptions(ctypes.Structure):
    # Read only by triton_amdgpu_optimize_module. Lists are newline-separated.
    _fields_ = [
        ("extern_libraries", ctypes.c_char_p),
        ("kernel_attributes", ctypes.c_char_p),
        ("triton_version", ctypes.c_char_p),
        ("disable_slp_vectorizer", ctypes.c_uint8),
        ("disable_vector_combine", ctypes.c_uint8),
        ("enable_address_sanitizer", ctypes.c_uint8),
        ("expert_scheduling_mode", ctypes.c_uint8),
        ("anchor_lds_bases", ctypes.c_uint8),
        ("mfma_schedule", ctypes.c_uint8),
    ]


@functools.lru_cache()
def _load_amd_codegen(path: str):
    mode = getattr(os, "RTLD_LOCAL", 0) | getattr(os, "RTLD_NOW", 0)
    library = ctypes.CDLL(path, mode=mode)
    library.triton_amdgpu_compile.argtypes = [
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.POINTER(_AMDGPUCodegenOptions),
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.POINTER(ctypes.c_void_p),
    ]
    library.triton_amdgpu_compile.restype = ctypes.c_int
    library.triton_amdgpu_assemble.argtypes = [
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.POINTER(ctypes.c_void_p),
    ]
    library.triton_amdgpu_assemble.restype = ctypes.c_int
    library.triton_amdgpu_translate_to_mir.argtypes = [
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.POINTER(_AMDGPUCodegenOptions),
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.POINTER(ctypes.c_void_p),
    ]
    library.triton_amdgpu_translate_to_mir.restype = ctypes.c_int
    library.triton_amdgpu_translate_mir_to_asm.argtypes = [
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.POINTER(_AMDGPUCodegenOptions),
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.POINTER(ctypes.c_void_p),
    ]
    library.triton_amdgpu_translate_mir_to_asm.restype = ctypes.c_int
    library.triton_amdgpu_optimize_module.argtypes = [
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.POINTER(_AMDGPUCodegenOptions),
        ctypes.POINTER(_AMDGPUModuleOptions),
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.POINTER(ctypes.c_void_p),
    ]
    library.triton_amdgpu_optimize_module.restype = ctypes.c_int
    library.triton_amdgpu_link.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p)]
    library.triton_amdgpu_link.restype = ctypes.c_int
    library.triton_amdgpu_free.argtypes = [ctypes.c_void_p]
    library.triton_amdgpu_free.restype = None
    library.triton_amdgpu_revision.argtypes = []
    library.triton_amdgpu_revision.restype = ctypes.c_char_p
    return library


def get_amd_codegen_revision() -> str:
    return _load_amd_codegen(get_amd_codegen_path()).triton_amdgpu_revision().decode("utf-8")


_NAMED_BARRIER_INTRINSICS = (
    "llvm.amdgcn.s.barrier.init",
    "llvm.amdgcn.s.barrier.signal.var",
    "llvm.amdgcn.s.barrier.join",
    "llvm.amdgcn.s.wakeup.barrier",
    "llvm.amdgcn.s.get.named.barrier.state",
)


def _upgrade_legacy_named_barrier_address_spaces(src: str) -> str:
    upgraded = src.replace('addrspace(3) global target("amdgcn.named.barrier"',
                           'addrspace(15) global target("amdgcn.named.barrier"')
    for intrinsic in _NAMED_BARRIER_INTRINSICS:
        upgraded = upgraded.replace(f"@{intrinsic}(ptr addrspace(3)", f"@{intrinsic}(ptr addrspace(15)")
    return upgraded


def _serialize_from_core_llvm(src: str) -> bytes:
    """Hand LLVM IR printed by Triton's core LLVM to the AMD LLVM.

    The MLIR translation is the only LLVM step of an AMD compilation that runs
    on the core LLVM. Its output crosses over as bitcode: newer LLVMs read older
    bitcode, whereas textual IR has no backwards-compatibility guarantee.
    """
    upgraded_src = _upgrade_legacy_named_barrier_address_spaces(src)
    if upgraded_src == src:
        return llvm.to_bitcode(src, False)
    # LLVM commit 5bf967cb132b changed named-barrier intrinsic operands from
    # address space 3 to 15. The bitcode reader rejects the legacy signature
    # before the standalone code generator can upgrade the module, so send
    # the narrowly upgraded module as text.
    return upgraded_src.encode("utf-8")


def _encode_for_amd_codegen(src: str) -> bytes:
    """Hand the llir stage to the AMD LLVM that printed it.

    make_llir's output comes from triton_amdgpu_optimize_module, so it is text
    in the AMD LLVM's own syntax: the core LLVM must not parse it. Fusion
    permission is expressed in the IR by the code generator itself.
    """
    return _upgrade_legacy_named_barrier_address_spaces(src).encode("utf-8")


def _codegen_options(triple: str, processor: str, features: str, *, flags: list[str], enable_fp_fusion: bool,
                     disable_optimization: bool = False, canonicalize_gep: bool = False, disabled_passes: str = "",
                     dump_ir: bool = False, enable_timing: bool = False, enable_misched: bool = False,
                     emit_object: bool = False) -> _AMDGPUCodegenOptions:
    return _AMDGPUCodegenOptions(
        # Must match codegenABIVersion in
        # third_party/amd/backend/codegen/amdgpu_codegen.cc.
        3,
        triple.encode("utf-8"),
        processor.encode("utf-8"),
        features.encode("utf-8"),
        b"",
        ",".join(flags).encode("utf-8"),
        disabled_passes.encode("utf-8"),
        enable_fp_fusion,
        disable_optimization,
        canonicalize_gep,
        dump_ir,
        enable_timing,
        enable_misched,
        emit_object,
    )


def _raise_codegen_error(library, error: ctypes.c_void_p, fallback: str):
    message = ctypes.string_at(error).decode("utf-8") if error.value else fallback
    if error.value:
        library.triton_amdgpu_free(error)
    revision = library.triton_amdgpu_revision().decode("utf-8")
    raise RuntimeError(f"AMD LLVM {revision}: {message}")


def compile_amdgpu(src: str, triple: str, processor: str, features: str, *, flags: list[str], enable_fp_fusion: bool,
                   disable_optimization: bool, canonicalize_gep: bool, disabled_passes: str, dump_ir: bool,
                   enable_timing: bool) -> str:
    library = _load_amd_codegen(get_amd_codegen_path())
    llvm_ir = _encode_for_amd_codegen(src)
    options = _codegen_options(
        triple,
        processor,
        features,
        flags=flags,
        enable_fp_fusion=enable_fp_fusion,
        disable_optimization=disable_optimization,
        canonicalize_gep=canonicalize_gep,
        disabled_passes=disabled_passes,
        dump_ir=dump_ir,
        enable_timing=enable_timing,
    )
    assembly = ctypes.c_void_p()
    assembly_size = ctypes.c_size_t()
    error = ctypes.c_void_p()
    status = library.triton_amdgpu_compile(llvm_ir, len(llvm_ir), ctypes.byref(options), ctypes.byref(assembly),
                                           ctypes.byref(assembly_size), ctypes.byref(error))
    if status:
        _raise_codegen_error(library, error, "unknown AMD code-generation failure")
    try:
        return ctypes.string_at(assembly, assembly_size.value).decode("utf-8")
    finally:
        library.triton_amdgpu_free(assembly)


def optimize_amdgpu(src: str, triple: str, processor: str, *, flags: list[str], enable_fp_fusion: bool,
                    extern_libs: list[str], kernel_attributes, disable_optimization: bool, disabled_passes: str,
                    disable_slp_vectorizer: bool, disable_vector_combine: bool, enable_address_sanitizer: bool,
                    expert_scheduling_mode: bool, anchor_lds_bases: bool, mfma_schedule: bool, triton_version: str, dump_ir: bool,
                    enable_timing: bool) -> str:
    """Run every LLVM step before code generation on the AMD LLVM.

    `src` is the core LLVM's MLIR translation. The AMD code generator sets the
    data layout, links `extern_libs`, runs the O3 pipeline and the AMD fixups
    after it, and returns the optimized module as text: the llir stage.
    """
    library = _load_amd_codegen(get_amd_codegen_path())
    llvm_ir = _serialize_from_core_llvm(src)
    options = _codegen_options(
        triple,
        processor,
        "",
        flags=flags,
        enable_fp_fusion=enable_fp_fusion,
        disable_optimization=disable_optimization,
        disabled_passes=disabled_passes,
        dump_ir=dump_ir,
        enable_timing=enable_timing,
    )
    module_options = _AMDGPUModuleOptions(
        "\n".join(extern_libs).encode("utf-8"),
        "\n".join(f"{name}={value}" if value else name for name, value in kernel_attributes).encode("utf-8"),
        triton_version.encode("utf-8"),
        disable_slp_vectorizer,
        disable_vector_combine,
        enable_address_sanitizer,
        expert_scheduling_mode,
        anchor_lds_bases,
        mfma_schedule,
    )
    optimized = ctypes.c_void_p()
    optimized_size = ctypes.c_size_t()
    error = ctypes.c_void_p()
    status = library.triton_amdgpu_optimize_module(llvm_ir, len(llvm_ir), ctypes.byref(options),
                                                   ctypes.byref(module_options), ctypes.byref(optimized),
                                                   ctypes.byref(optimized_size), ctypes.byref(error))
    if status:
        _raise_codegen_error(library, error, "unknown AMD module optimization failure")
    try:
        return ctypes.string_at(optimized, optimized_size.value).decode("utf-8")
    finally:
        library.triton_amdgpu_free(optimized)


# triton_amdgpu_link returns this when the library was built without lld.
_AMD_LINK_UNAVAILABLE = 2


def link_amdgpu(object_path: str, output_path: str) -> None:
    """Link an assembled AMDGCN object into an HSACO with the AMD LLVM's lld."""
    library = _load_amd_codegen(get_amd_codegen_path())
    error = ctypes.c_void_p()
    status = library.triton_amdgpu_link(object_path.encode("utf-8"), output_path.encode("utf-8"), ctypes.byref(error))
    if status == _AMD_LINK_UNAVAILABLE:
        # A library built from an AMD LLVM SDK without lld (see
        # codegen/CMakeLists.txt). Link with the lld in Triton's core library.
        if error.value:
            library.triton_amdgpu_free(error)
        amd.link_hsaco(object_path, output_path)
        return
    if status:
        message = ctypes.string_at(error).decode("utf-8") if error.value else "unknown AMD link failure"
        if error.value:
            library.triton_amdgpu_free(error)
        revision = library.triton_amdgpu_revision().decode("utf-8")
        raise RuntimeError(f"AMD LLVM {revision}: LLD failed to link hsaco source {object_path} into object file "
                           f"{output_path} because {message}")


# Separates the MIR body from the scheduling DAG in a dumped MIR file. The
# marker is preceded by a bare `---`, which opens the YAML document the DAG text
# occupies; neither belongs to the MIR.
MIR_DAG_MARKER = "\n========== SCHEDULING DAG ==========\n"


def _strip_dag_section(text: str) -> str:
    """Return just the MIR body of a dumped MIR file."""
    body, sep, _ = text.partition(MIR_DAG_MARKER)
    if not sep:
        return text
    return body[:-len("---")] if body.endswith("---") else body


def translate_to_mir(src: str, triple: str, processor: str, features: str, flags: list[str], enable_fp_fusion: bool,
                     dump_file_id: str, dump_dir: str, disabled_passes: str, dump_ir: bool) -> str:
    """Dump the pre-machine-scheduler MIR and its scheduling DAG.

    Runs on the AMD code generator's LLVM, the same one that produces the
    shipped AMDGCN, so the dumped MIR describes what actually gets compiled.
    """
    library = _load_amd_codegen(get_amd_codegen_path())
    llvm_ir = _encode_for_amd_codegen(src)
    options = _codegen_options(triple, processor, features, flags=flags, enable_fp_fusion=enable_fp_fusion,
                               disabled_passes=disabled_passes, dump_ir=dump_ir)
    mir = ctypes.c_void_p()
    mir_size = ctypes.c_size_t()
    dag = ctypes.c_void_p()
    dag_size = ctypes.c_size_t()
    error = ctypes.c_void_p()
    status = library.triton_amdgpu_translate_to_mir(llvm_ir, len(llvm_ir), ctypes.byref(options), ctypes.byref(mir),
                                                    ctypes.byref(mir_size), ctypes.byref(dag), ctypes.byref(dag_size),
                                                    ctypes.byref(error))
    if status:
        _raise_codegen_error(library, error, "unknown AMD MIR translation failure")
    try:
        mir_text = ctypes.string_at(mir, mir_size.value).decode("utf-8")
        dag_text = ctypes.string_at(dag, dag_size.value).decode("utf-8")
    finally:
        library.triton_amdgpu_free(mir)
        library.triton_amdgpu_free(dag)

    dump_filename = os.path.join(dump_dir, dump_file_id + ".txt")
    try:
        os.makedirs(dump_dir, exist_ok=True)
        with open(dump_filename, "w") as dump_file:
            dump_file.write(mir_text)
            dump_file.write("---")
            dump_file.write(MIR_DAG_MARKER)
            dump_file.write(dag_text)
    except OSError as e:
        print(f"Warning: failed to dump MIR to {dump_filename}: {e}", file=sys.stderr)
        return mir_text
    print(f"MIR dumped to: {dump_filename}", file=sys.stderr)
    return mir_text


def translate_mir_to_asm(mir_path: str, triple: str, processor: str, features: str, flags: list[str],
                         enable_fp_fusion: bool, is_object: bool, enable_misched: bool, dump_ir: bool) -> str:
    """Resume code generation from a dumped (and possibly rescheduled) MIR file."""
    library = _load_amd_codegen(get_amd_codegen_path())
    with open(mir_path, "r") as mir_file:
        mir_text = mir_file.read()
    # Drop the scheduling DAG section translate_to_mir appended; it is our own
    # annotation, not MIR.
    source = _strip_dag_section(mir_text).encode("utf-8")
    options = _codegen_options(
        triple,
        processor,
        features,
        flags=flags,
        enable_fp_fusion=enable_fp_fusion,
        enable_misched=enable_misched,
        emit_object=is_object,
        dump_ir=dump_ir,
    )
    output = ctypes.c_void_p()
    output_size = ctypes.c_size_t()
    error = ctypes.c_void_p()
    status = library.triton_amdgpu_translate_mir_to_asm(source, len(source), ctypes.byref(options),
                                                        ctypes.byref(output), ctypes.byref(output_size),
                                                        ctypes.byref(error))
    if status:
        _raise_codegen_error(library, error, "unknown AMD MIR code-generation failure")
    try:
        return ctypes.string_at(output, output_size.value).decode("utf-8")
    finally:
        library.triton_amdgpu_free(output)


def assemble_amdgcn(assembly: str, processor: str, features: str) -> bytes:
    library = _load_amd_codegen(get_amd_codegen_path())
    source = assembly.encode("utf-8")
    object_file = ctypes.c_void_p()
    object_size = ctypes.c_size_t()
    error = ctypes.c_void_p()
    status = library.triton_amdgpu_assemble(
        source,
        len(source),
        amd.get_target_triple(processor).encode("utf-8"),
        processor.encode("utf-8"),
        features.encode("utf-8"),
        ctypes.byref(object_file),
        ctypes.byref(object_size),
        ctypes.byref(error),
    )
    if status:
        message = ctypes.string_at(error).decode("utf-8") if error.value else "unknown AMD assembly failure"
        if error.value:
            library.triton_amdgpu_free(error)
        revision = library.triton_amdgpu_revision().decode("utf-8")
        raise RuntimeError(f"AMD LLVM {revision}: {message}")
    try:
        return ctypes.string_at(object_file, object_size.value)
    finally:
        library.triton_amdgpu_free(object_file)


instrument = functools.partial(_instrument, backend="amd")


def get_min_dot_size(target: GPUTarget):
    # We fallback to use FMA and cast arguments if certain configurations is
    # not supported natively by matrix core units.
    return lambda lhs_type, rhs_type: (1, 1, 1)


def is_pingpong_schedule_enabled(arch, use_async_copy):
    return ((arch == "gfx942" or (arch == "gfx950" and use_async_copy is True))
            if knobs.amd.use_block_pingpong is None else knobs.amd.use_block_pingpong)


def is_in_thread_transpose_enabled(arch):
    return (arch == "gfx942" or "gfx110" in arch or "gfx115" in arch or "gfx117" in arch or "gfx120" in arch) \
        if knobs.amd.use_in_thread_transpose is None else knobs.amd.use_in_thread_transpose


def is_async_copy_enabled(base_arch):
    return (base_arch in ["gfx950", "gfx1250"]) if knobs.amd.use_async_copy is None else knobs.amd.use_async_copy


def is_coexec_scheduler_enabled(arch):
    if knobs.amd.use_coexec_scheduler is not None:
        return knobs.amd.use_coexec_scheduler
    return arch == "gfx1250"


def is_expert_scheduling_enabled(base_arch):
    if knobs.amd.use_expert_scheduling is not None:
        return knobs.amd.use_expert_scheduling
    return base_arch == "gfx1250"


def get_llvm_flags(options):
    """LLVM command line flags for every LLVM pipeline run of a compilation.

    Each flag is either a bare option name, which is set to true, or
    "name=value". These are process-wide LLVM options: compilations sharing a
    process can only run in parallel while they use identical flags. Prefer
    per-function LLVM attributes (see make_llir) whenever LLVM offers one.
    """
    flags = []
    # InstCombine folds an extractelement/insertelement chain into a single
    # shufflevector only if SimplifyDemandedVectorElts can walk the whole
    # chain, and its depth limit defaults to 10. 32 covers the chain without
    # deepening the recursion further than needed.
    flags.append("instcombine-simplify-vector-elts-depth=32")
    # LLVM has no per-function attribute for the AMDGPU register pressure
    # trackers yet.
    if options.arch in ["gfx942", "gfx950"]:
        flags.append("amdgpu-use-amdgpu-trackers")
    # Discourage VGPR reuse that creates VALU-to-DS WAR hazards and requires
    # s_wait_alu va_vdst waits in expert scheduling mode.
    if options.va_vdst_anti_hints and options.arch == "gfx1250" and is_expert_scheduling_enabled(options.arch):
        flags.append("amdgpu-anti-hints-for-va-vdst")
    # User-requested options come last so they override the defaults above.
    flags.extend(f"{name}={value}" for name, value in options.llvm_cl_opts)
    return flags


def is_fpsan_supported(base_arch):
    return base_arch in ["gfx942", "gfx950", "gfx1250"]


def is_consan_supported(base_arch):
    return base_arch == "gfx1250"


_MATRIX_INTRINSIC_RE = re.compile(r"@llvm\.amdgcn\.(?:mfma|smfmac|wmma)\.")


def get_amdgpu_codegen_features(arch, llvm_ir, disable_packed_fp32_ops=False):
    features = []
    if disable_packed_fp32_ops and arch in ("gfx942", "gfx950") and _MATRIX_INTRINSIC_RE.search(llvm_ir):
        features.append("-packed-fp32-ops")
    return ",".join(feature for feature in features if feature)


def _parse_llvm_key_values(attrs, bare_value=""):
    if not isinstance(attrs, str):
        return tuple(attrs)
    parsed = []
    for attr in attrs.split(","):
        name, sep, value = attr.partition("=")
        name = name.strip()
        if name:
            parsed.append((name, value.strip() if sep else bare_value))
    return tuple(parsed)


def _get_codegen_flags(options):
    flags = []
    if options.reverse_local_assignment:
        flags.append("greedy-reverse-local-assignment")
    if options.sink_insts_to_avoid_spills:
        flags.append("sink-insts-to-avoid-spills")
    if options.regclass_priority_trumps_globalness:
        flags.append("greedy-regclass-priority-trumps-globalness")
    if options.disable_unclustered_high_rp_reschedule:
        flags.append("amdgpu-disable-unclustered-high-rp-reschedule")
    if options.mfma_vgpr_form is not None:
        flags.append(f"amdgpu-mfma-vgpr-form={str(options.mfma_vgpr_form).lower()}")
    if options.combine_ds_read_b64 is not None:
        flags.append(f"amdgpu-combine-ds-read-b64={str(options.combine_ds_read_b64).lower()}")
    return flags


@functools.lru_cache(None)
def file_hash(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


@dataclass(frozen=True)
class HIPOptions:
    num_warps: int = 4
    waves_per_eu: int = 0
    num_stages: int = 2
    num_ctas: int = 1
    # Group independent program CTAs into an x-axis cluster.
    ctas_per_cga: Tuple[int, int, int] | None = None
    extern_libs: dict = None
    debug: bool = False
    sanitize_overflow: bool = False
    arch: str = None
    # We have native support for OCP fp8 variants since CDNA4/RDNA4. For earlier generations,
    # we software emulate the support for them.
    # UZ fp8 variants (fp8e4b8 and fp8e5b16) are natively supported for CDNA3. For other
    # architectures they are software emulated.
    supported_fp8_dtypes: Tuple[str] = ("fp8e4nv", "fp8e5", "fp8e5b16", "fp8e4b8")
    deprecated_fp8_dot_operand_dtypes: Tuple[str] = ()
    default_dot_input_precision: str = "ieee"
    allowed_dot_input_precisions: Tuple[str] = ("ieee", "bf16x3", "bf16x6")
    enable_fp_fusion: bool = True
    launch_cooperative_grid: bool = False
    launch_cluster: bool = False  # No-op placeholder
    multicast: bool = False  # No-op placeholder (TMA multicast is NVIDIA-only)
    enable_tree_reduction: bool = False
    enable_nvptx_v2i32: bool = False  # No-op placeholder (NVPTX-only)
    matrix_instr_nonkdim: int = 0
    kpack: int = 1
    allow_flush_denorm: bool = False
    max_num_imprecise_acc_default: int = 0
    backend_name: str = "hip"
    instrumentation_mode: str = ""
    fpsan_homomorphic_casts: bool = False
    disable_vector_combine: bool = False
    disable_packed_fp32_ops: bool = False

    # Experimental hint for how the AMD backend schedules a kernel's instructions. The only
    # recognized value is "mfma-schedule" (gfx942 and gfx950): run the MFMA scheduler on the optimized
    # LLVM IR. It interleaves the MFMAs of each hot loop with the memory operations that are
    # independent of them, keeping the matrix unit busy, and pins that order with
    # llvm.amdgcn.sched.barrier so LLVM's machine schedulers preserve it. Kernels without an
    # eligible loop are left untouched. MFMA accumulators pinned with `cd_regclass` keep their
    # pins next to the moved MFMAs.
    schedule_hint: str = ''

    # Experimental: intended for development and debugging; may change or be removed without notice.
    # Comma-separated LLVM function attributes; bare names are emitted as valueless attributes.
    # Example: llvm_fn_attrs="amdgpu-sched-strategy=iterative-ilp,noinline"
    llvm_fn_attrs: str | Tuple[Tuple[str, str], ...] = ""
    # Comma-separated LLVM command line options applied to every LLVM pipeline run of this kernel;
    # bare names are set to true. Option names omit the leading dash.
    # Example: llvm_cl_opts="amdgpu-use-amdgpu-trackers,unroll-threshold=150"
    llvm_cl_opts: str | Tuple[Tuple[str, str], ...] = ""

    # Cache-keyed LLVM register-pressure controls. Keeping these as explicit
    # backend options lets pressure-sensitive kernels opt in without changing
    # allocator behavior (or cache identity) for unrelated kernels.
    reverse_local_assignment: bool = False
    sink_insts_to_avoid_spills: bool = False
    regclass_priority_trumps_globalness: bool = False
    mfma_vgpr_form: bool | None = None
    # Whether LLVM may combine pairs of `ds_read_b64` into `ds_read2_b64` /
    # `ds_read2st64_b64` (`-amdgpu-combine-ds-read-b64`). None keeps the LLVM
    # default. The pass does not model LDS costs: on gfx950 the combined form
    # takes about twice as long as the two reads it replaces when neither conflicts,
    # so False often wins there, while combining can still reduce register use
    # or avoid a bank conflict. b32 pairs and single 16-byte loads are
    # unaffected either way. Cache-keyed and settable per autotune config
    # (`triton.Config(..., combine_ds_read_b64=False)`) or per launch, so a
    # shape's configs can disagree; compilations with different values
    # serialize in the code generator instead of sharing the option.
    combine_ds_read_b64: bool | None = None
    # Keep the pre-RA scheduler from replacing a pressure-sensitive schedule
    # with the generic unclustered high-RP strategy. This is cache-keyed and
    # per kernel so unrelated kernels retain the default pressure policy.
    disable_unclustered_high_rp_reschedule: bool = False
    # gfx1250 expert scheduling: hint the register allocator away from VGPR
    # reuse that would make a DS instruction wait for an in-flight VALU write
    # (s_wait_alu va_vdst). The hints can raise VGPR pressure enough to spill,
    # so kernels near the register limit can turn them off. No effect on other
    # targets.
    va_vdst_anti_hints: bool = True
    # Compute each LDS address whose constant offset is 64 KiB or more (too large
    # for the 16-bit DS immediate) once, outside loops, instead of with a VALU
    # add at every access. TRITON_HIP_ANCHOR_LDS_BASES enables it for every
    # kernel. Only tested on gfx1250.
    anchor_lds_bases: bool = False

    # Cache-keyed, per-kernel schedule-group-barrier planning. Keep this name
    # distinct from the pre-existing TTGIR dot-decomposition scheduler.
    enable_sched_group_barrier_scheduler: bool = False
    sched_group_barrier_mfma_per_dwordx4: int = 4
    sched_group_barrier_required_region_count: int = 0

    # gfx1250 SCHED_MODE[2]: queue WMMAs while scalar/memory work executes.
    # This controls hardware behavior, independently of LLVM scheduling.
    enable_wmma_queuing: bool = False

    # WGP/CU execution mode for gfx11 and gfx120x; ignored on other targets.
    wgp_cu_mode: str = "wgp"

    # Experimental: annotate conditional loads with rocdl.balance_waits. On supported targets,
    # LLVM can pad the opposite arm to keep partial waits exact on both paths.
    # Off by default; enable per kernel with
    # `kernel[grid](..., counter_padding=True)` (or `triton.Config(..., counter_padding=True)`), or
    # process-wide with TRITON_HIP_COUNTER_PADDING=1.
    counter_padding: bool = False

    def __post_init__(self):
        if self.wgp_cu_mode not in ("wgp", "cu"):
            raise ValueError("wgp_cu_mode must be 'wgp' or 'cu'")
        # The arch without the "-strict" suffix.
        base_arch = self.arch.removesuffix("-strict")
        object.__setattr__(self, 'base_arch', base_arch)
        gfx_major = int(base_arch[3:-2])  # Drop "gfx" prefix and minor/patch number
        warp_size = 32 if gfx_major >= 10 else 64
        object.__setattr__(self, "warp_size", warp_size)
        assert (self.num_warps > 0 and (self.num_warps & (self.num_warps - 1)) == 0), "num_warps must be a power of 2"

        if type(self.enable_wmma_queuing) is not bool:
            raise ValueError("enable_wmma_queuing must be a bool")
        if self.mfma_vgpr_form is not None and type(self.mfma_vgpr_form) is not bool:
            raise ValueError("mfma_vgpr_form must be a bool or None")
        if self.combine_ds_read_b64 is not None and type(self.combine_ds_read_b64) is not bool:
            raise ValueError("combine_ds_read_b64 must be a bool or None")
        if self.enable_wmma_queuing and self.arch != "gfx1250":
            raise ValueError("enable_wmma_queuing requires an AMD gfx1250 target")
        if type(self.va_vdst_anti_hints) is not bool:
            raise ValueError("va_vdst_anti_hints must be a bool")
        if type(self.anchor_lds_bases) is not bool:
            raise ValueError("anchor_lds_bases must be a bool")

        if self.ctas_per_cga is not None:
            dims = tuple(self.ctas_per_cga)
            if (len(dims) != 3 or any(type(dim) is not int for dim in dims) or dims[0] not in (1, 2, 4, 8, 16)
                    or dims[1:] != (1, 1)):
                raise ValueError("AMD ctas_per_cga must be (1|2|4|8|16, 1, 1)")
            if self.num_ctas != 1:
                raise ValueError("ctas_per_cga requires num_ctas=1: each CTA is an independent program")
            if dims[0] > 1 and not amd.supports_multi_cta_launch(self.arch):
                raise ValueError(f"ctas_per_cga > 1 not supported on {self.arch}")
            object.__setattr__(self, "ctas_per_cga", dims)

        if (self.arch == "gfx950") and (self.kpack != 1):
            warnings.warn(
                f"kpack is deprecated starting from gfx950 and will be removed in later releases. So for now kpack = {self.kpack} will be overwritten to 1 to make transitioning easier."
            )
            object.__setattr__(self, "kpack", 1)

        object.__setattr__(self, 'llvm_fn_attrs', _parse_llvm_key_values(self.llvm_fn_attrs))
        object.__setattr__(self, 'llvm_cl_opts', _parse_llvm_key_values(self.llvm_cl_opts, bare_value="true"))

        if self.sched_group_barrier_mfma_per_dwordx4 <= 0:
            raise ValueError("sched_group_barrier_mfma_per_dwordx4 must be positive")
        if self.sched_group_barrier_required_region_count < 0:
            raise ValueError("sched_group_barrier_required_region_count must be non-negative")

        extern_libs = {} if self.extern_libs is None else dict(self.extern_libs)
        for lib in ["ocml", "ockl"]:
            extern_libs[lib] = get_amd_bitcode_path(lib)
        object.__setattr__(self, 'extern_libs', tuple(extern_libs.items()))

    def hash(self):
        hash_dict = dict(self.__dict__)
        # Linking is order-sensitive when libraries provide overlapping symbols.
        hash_dict["extern_libs"] = tuple((k, file_hash(v)) for k, v in hash_dict["extern_libs"])
        key = "_".join([f"{name}-{val}" for name, val in sorted(hash_dict.items())])
        return hashlib.sha256(key.encode("utf-8")).hexdigest()


class HIPBackend(BaseBackend):
    supports_native_tensor_specialization = False

    @staticmethod
    def supports_target(target: GPUTarget):
        return target.backend == "hip"

    def __init__(self, target: GPUTarget) -> None:
        if not isinstance(target.warp_size, int):
            try:
                warp_size = int(target.warp_size)
            except ValueError:
                raise ValueError(f"HIP backend expects a numeric warp_size, got '{target.warp_size}'")
            target = GPUTarget(target.backend, target.arch, warp_size)

        super().__init__(target)
        assert isinstance(target.arch, str)
        self.binary_ext = "hsaco"

    def get_target_name(self, options) -> str:
        return f"hip:{options.arch}"

    def parse_options(self, opts) -> Any:
        # Keep device-side ConSan assertions through LLVM optimization.
        if is_enabled(opts, "consan"):
            opts["debug"] = True
            opts["sanitize_overflow"] = False

        args = {"arch": knobs.runtime.override_arch or self.target.arch}
        if opts.get("schedule_hint", "") not in ("", "mfma-schedule"):
            raise ValueError(f"schedule_hint: unknown value {opts['schedule_hint']!r}; supported: 'mfma-schedule'")

        if opts.get("num_ctas", 1) > 1 and not amd.supports_multi_cta_launch(self.target.arch):
            raise ValueError(f"num_ctas > 1 not supported on {self.target.arch}")

        # Enable XF32 (TF32) for CDNA3 GPUs
        if self.target.arch == "gfx942":
            allowed_dot_input_precisions = set(HIPOptions.allowed_dot_input_precisions)
            allowed_dot_input_precisions.update({"tf32"})
            args["allowed_dot_input_precisions"] = tuple(sorted(allowed_dot_input_precisions))

        if "supported_fp8_dtypes" not in opts:
            args["supported_fp8_dtypes"] = tuple(sorted(HIPOptions.supported_fp8_dtypes))

        if self.target.arch == "gfx950":
            deprecated_fp8_dot_operand_dtypes = set(HIPOptions.deprecated_fp8_dot_operand_dtypes)
            deprecated_fp8_dot_operand_dtypes.update({"fp8e5b16", "fp8e4b8"})
            args["deprecated_fp8_dot_operand_dtypes"] = tuple(sorted(deprecated_fp8_dot_operand_dtypes))

        if "enable_sched_group_barrier_scheduler" not in opts:
            # Keep the environment variable as an experimental default. An
            # explicit per-config value takes precedence so autotuning can
            # select the scheduler independently for each kernel variant.
            args["enable_sched_group_barrier_scheduler"] = knobs.amd.enable_ttgir_schedule
        if knobs.amd.counter_padding is not None:
            args["counter_padding"] = knobs.amd.counter_padding
        args.update({k: opts[k] for k in HIPOptions.__dataclass_fields__.keys() if k in opts and opts[k] is not None})
        args["enable_fp_fusion"] = knobs.language.fp_fusion_enabled(args.get("enable_fp_fusion"))
        return HIPOptions(**args)

    def pack_metadata(self, metadata):
        return (
            metadata.num_warps,
            metadata.ctas_per_cga[0] if metadata.ctas_per_cga is not None else metadata.num_ctas,
            metadata.shared,
        )

    def make_launch_metadata(self, metadata, src):
        """Describe the HIP launch contract without changing the regular launcher."""

        def get(key, default=None):
            return metadata.get(key, default) if isinstance(metadata, dict) else getattr(metadata, key, default)

        names = getattr(getattr(src, "fn", None), "arg_names", None)
        constants = getattr(src, "constants", {})
        constant_keys = set()
        for key in constants:
            if isinstance(key, str) and names is not None:
                key = names.index(key)
            constant_keys.add(key if isinstance(key, tuple) else (key, ))
        args = []
        for index, (key, ty) in enumerate(src.signature.items()):
            parameter_index = names.index(key) if names is not None and isinstance(key, str) else index
            if (parameter_index, ) in constant_keys or ty == "constexpr":
                continue
            name = key if isinstance(key, str) else names[index] if names else str(index)
            args.append({"name": name, "type": str(ty), "index": index})
        cluster = get("ctas_per_cga")
        return {
            "abi_version": 1,
            "backend": "hip",
            "entry_name": get("name", ""),
            "num_warps": get("num_warps"),
            "num_ctas": get("num_ctas", 1),
            "warp_size": get("warp_size", self.target.warp_size),
            "shared_mem": get("shared", 0),
            "ctas_per_cga": list(cluster) if cluster is not None else None,
            "launch_cooperative_grid": get("launch_cooperative_grid", False),
            "global_scratch_size": get("global_scratch_size", 0),
            "global_scratch_align": get("global_scratch_align", 128),
            "profile_scratch_size": get("profile_scratch_size", 0),
            "profile_scratch_align": get("profile_scratch_align", 1),
            "args": args,
        }

    def get_codegen_implementation(self, options):

        def post_ast_lowering(mod):
            cluster_dims = options.ctas_per_cga or (1, 1, 1)
            for axis, dim in zip("xyz", cluster_dims):
                mod.set_attr(f"ttg.cluster-dim-{axis}", ir.builder(mod.context).get_int32_attr(dim))
            pm = ir.pass_manager(mod.context)
            pm.enable_debug()
            tlx.tlx_passes.add_triton_tlx_fixup(
                pm,
                f"hip:{options.arch}",
                options.num_warps,
                options.warp_size,
                options.num_ctas,
                list(cluster_dims),
            )
            pm.run(mod, "post_ast_lowering")

        return {
            "min_dot_size": get_min_dot_size(self.target),
            "post_ast_lowering": post_ast_lowering,
        }

    def get_module_map(self) -> Dict[str, ModuleType]:
        from triton.language.extra.hip import libdevice

        return {"triton.language.extra.libdevice": libdevice}

    def load_dialects(self, ctx):
        amd.load_dialects(ctx)
        # TLX frontends can emit tlx.* view/alias ops while still targeting the
        # AMD backend, so register TLX IR before parsing user kernels.
        tlx.load_dialects(ctx)
        instrument(ctx, point="load-dialects")

    # is_within_2gb() needs to check for a torch subobject and this var tracks torch
    # availability state: None - not tested, True - torch is present. Anything else -
    # no torch available. First call to is_within_2gb() checks torch availability
    # and caches it.
    _torch_available: None | bool = None

    @staticmethod
    def is_within_2gb(arg):
        if HIPBackend._torch_available is None:
            try:
                import torch

                HIPBackend._torch_available = True
            except ImportError:
                HIPBackend._torch_available = False
        elif HIPBackend._torch_available:
            import torch

        if hasattr(arg, "ptr_range"):
            return arg.ptr_range() <= MAX_INT_32
        if (HIPBackend._torch_available and isinstance(arg, torch.Tensor) and hasattr(arg, "untyped_storage")):
            return arg.untyped_storage().size() <= MAX_INT_32
        return False

    def get_tensor_size_specialization_threshold(self):
        return MAX_INT_32 if knobs.amd.use_buffer_ops else None

    @staticmethod
    def parse_attr(desc):
        ret = BaseBackend.parse_attr(desc)
        if "S" in desc:
            ret += [["tt.pointer_range", 32]]
        return ret

    @staticmethod
    def get_tensor_specialization(arg, **kwargs):
        ret = BaseBackend.get_tensor_specialization(arg, **kwargs)
        if knobs.amd.use_buffer_ops and HIPBackend.is_within_2gb(arg):
            ret += "S"
        return ret

    @staticmethod
    def make_ttir(mod, metadata, options):
        pm = ir.pass_manager(mod.context)
        pm.enable_debug()
        # Record the loop that owns each TLX warp pipeline before
        # inlining/canonicalization can fold or unroll it. Single-trip
        # pipelines are made no-ops here because they cannot overlap loop
        # iterations.
        amd.passes.ttgpuir.add_preserve_warp_pipeline_owners(pm)
        passes.common.add_inliner(pm)
        if not amd.supports_tdm(options.arch):
            passes.ttir.add_rewrite_tensor_descriptor_to_pointer(pm)
        passes.common.add_canonicalizer(pm)
        passes.ttir.add_simplify_single_trip_while(pm)
        passes.ttir.add_combine(pm)
        passes.ttir.add_reorder_broadcast(pm)
        passes.common.add_cse(pm)
        passes.ttir.add_triton_licm(pm)
        passes.ttir.add_uplift_while_to_for(pm)
        passes.common.add_canonicalizer(pm)
        passes.common.add_symbol_dce(pm)
        passes.ttir.add_loop_unroll(pm)
        pm.run(mod, "make_ttir")
        return mod

    @staticmethod
    def make_ttgir(mod, metadata, options):
        for axis, dim in zip("xyz", options.ctas_per_cga or (1, 1, 1)):
            mod.set_attr(f"ttg.cluster-dim-{axis}", ir.builder(mod.context).get_int32_attr(dim))
        pm = ir.pass_manager(mod.context)
        pm.enable_debug()
        if knobs.language.allow_npot:
            passes.ttir.add_npot_pad(pm, options.num_warps, options.warp_size, options.num_ctas, f"hip:{options.arch}",
                                     options.matrix_instr_nonkdim, options.num_stages,
                                     is_async_copy_enabled(options.arch))
        passes.ttir.add_convert_to_ttgpuir(
            pm,
            f"hip:{options.arch}",
            options.num_warps,
            options.warp_size,
            options.num_ctas,
        )
        pm.run(mod, "make_ttgir_early")
        pm = ir.pass_manager(mod.context)
        pm.enable_debug()
        emuTF32 = False
        amd.passes.ttgpuir.add_coalesce(pm, options.arch, 128)
        if knobs.amd.use_buffer_ops:
            amd.passes.ttgpuir.add_coalesce_buffer_ops(pm)
            passes.ttgpuir.add_remove_layout_conversions(pm, 0)

        passes.ttgpuir.add_f32_dot_tc(pm, emuTF32)
        passes.ttgpuir.add_remove_layout_conversions(pm, 0)
        passes.ttgpuir.add_optimize_thread_locality(pm)
        amd.passes.ttgpuir.add_lower_barrier_ops(pm)

        # Maintain the order of the following three passes
        # for graphs with tlx.local_load -> tt.dot,
        # dot op specifics from add_accelerate_matmul are required
        # to create the require_layout before tlx.local_local.
        # This layout will then be propagated to the tlx.local_alloc
        amd.passes.ttgpuir.add_accelerate_matmul(pm, options.arch, options.matrix_instr_nonkdim, options.kpack)
        tlx.tlx_passes.add_tlx_insert_require_layout(pm)
        tlx.tlx_passes.add_tlx_propagate_layout(pm)
        tlx.tlx_passes.add_tlx_storage_alias_lowering(pm)
        tlx.tlx_passes.add_tlx_resolve_placeholder_layouts(pm)
        tlx.tlx_passes.add_tlx_rewrite_local_alias(pm)

        passes.ttgpuir.add_remove_layout_conversions(pm, 0)
        amd.passes.ttgpuir.add_optimize_epilogue(pm)
        amd.passes.ttgpuir.add_optimize_dot_operands(pm, options.arch)
        amd.passes.ttgpuir.add_hoist_layout_conversions(pm)
        amd.passes.ttgpuir.add_sink_layout_conversions(pm)

        passes.ttgpuir.add_fuse_nested_loops(pm)
        passes.common.add_canonicalizer(pm)
        passes.ttir.add_triton_licm(pm)
        passes.common.add_canonicalizer(pm)

        use_async_copy = is_async_copy_enabled(options.base_arch)
        use_block_pingpong = is_pingpong_schedule_enabled(options.arch, use_async_copy)
        amd.passes.ttgpuir.add_optimize_descriptor_encoding(pm)
        if amd.supports_tdm(options.arch):
            amd.passes.ttgpuir.add_expand_tdm_reduce(pm)

        # E4: when TRITON_ENABLE_AMD_MODULO is set, the AMD modulo scheduler
        # replaces schedule-loops — it builds the DDG (TritonGPUModuloCore) with
        # AMDLatencyModel and serializes a CoarseSchedule that add_pipeline then
        # consumes (multi-buffer + expansion). Needs TRITON_AMD_MODULO_SERIALIZE=1.
        if os.environ.get("TRITON_USE_MODULO_SCHEDULE"):
            # Modulo replaces ScheduleLoops only. The standard AMD pipeline
            # lowers the original loads, reconstructs buffered slots, and
            # expands the serialized two-stage schedule.
            amd.passes.ttgpuir.add_dot_decompose_and_schedule(pm, "modulo")
            # Fill only loops modulo could not serialize; ScheduleLoops preserves
            # every existing deserializable modulo schedule.
            amd.passes.ttgpuir.add_schedule_loops(pm, options.num_stages)
            amd.passes.ttgpuir.add_pipeline(pm, use_async_copy, use_block_pingpong)
        elif os.environ.get("TRITON_ENABLE_AMD_MODULO"):
            amd.passes.ttgpuir.add_dot_decompose_and_schedule(pm, "")
            amd.passes.ttgpuir.add_pipeline(pm, use_async_copy, use_block_pingpong)
        else:
            amd.passes.ttgpuir.add_schedule_loops(pm, options.num_stages)
            amd.passes.ttgpuir.add_pipeline(pm, use_async_copy, use_block_pingpong)
        amd.passes.ttgpuir.add_coalesce_async_copy(pm, options.arch, use_async_copy)
        amd.passes.ttgpuir.add_convert_to_tensor_ops(pm)
        # Phase 0 — opt-in TTGIR-level scheduler scaffold. No-ops unless
        # TRITON_ENABLE_TTGIR_SCHED=1 (also re-checked inside the pass).
        # Subsequent phases (M/N split + scheduling) will land behind the
        # same gate. See ~/AMD/triton/claude/llir_sched_at_ttgir_{design,plan}.md.
        if os.environ.get("TRITON_ENABLE_TTGIR_SCHED"):
            amd.passes.ttgpuir.add_dot_decompose_and_schedule(pm, "")
        passes.common.add_canonicalizer(pm)
        passes.ttgpuir.add_remove_layout_conversions(pm, 0)
        passes.ttgpuir.add_reduce_data_duplication(pm)
        if is_in_thread_transpose_enabled(options.arch):
            amd.passes.ttgpuir.add_in_thread_transpose(pm)
            passes.ttgpuir.add_remove_layout_conversions(pm, 0)
        # User-pinned register layouts (#tlx.user_layout) anchored the loads
        # through the layout-optimization passes above; retire the markers now.
        tlx.tlx_passes.add_tlx_finalize_user_layouts(pm)
        amd.passes.ttgpuir.add_move_up_prologue_loads(pm)
        if use_block_pingpong and options.num_stages > 1:
            amd.passes.ttgpuir.add_block_pingpong(pm, options.num_stages)

        if knobs.amd.use_buffer_ops:
            amd.passes.ttgpuir.add_canonicalize_pointers(pm)
            passes.common.add_canonicalizer(pm)
            amd.passes.ttgpuir.add_convert_to_buffer_ops(
                pm,
                options.arch,
                knobs.amd.use_buffer_atomics,
                knobs.amd.buffer_ops_analyze_small_tensor_range,
            )
            amd.passes.ttgpuir.add_optimize_buffer_op_ptr(pm)

        # Facebook begin
        # D79814483: Disable amd.passes.ttgpuir.add_fold_true_cmpi
        # based on two SEVs related to IMAs. We are not re-enabling
        # this pass until we get explicit reassurances from AMD
        # that it is more robust.
        # amd.passes.ttgpuir.add_fold_true_cmpi(pm)
        # Facebook end
        amd.passes.ttgpuir.add_prepare_if_combining(pm)
        passes.common.add_canonicalizer(pm)
        # Late AMD passes can reintroduce dot-operand layout conversions as
        # tensor local_alloc/local_load pairs. Run TLX propagation after
        # canonicalization so the final cleanup sees and folds those fallbacks.
        # Plain Triton keeps ReduceDataDuplication's staging, as legacy Triton
        # does: its swizzled read beats a shared-memory convert_layout.
        tlx.tlx_passes.add_tlx_propagate_layout(pm, only_hand_placed_lds=True)
        # The staging plain Triton keeps can overflow LDS.
        amd.passes.ttgpuir.add_fold_lds_staging_over_budget(pm, options.arch)
        passes.common.add_cse(pm)
        passes.common.add_symbol_dce(pm)
        # Consume paired tlx.warp_pipeline_stage markers for the TLX / triton.jit
        # path. The gluon path runs this in gluon_to_ttgir; make_llir runs the
        # conversion. Placed at the TTGIR stage (so it does not double-run for gluon
        # kernels) and as the last pass before pm.run so the cleanup passes above do
        # not strip the priority markers before the pipeliner consumes them.
        amd.passes.ttgpuir.add_normalize_warp_pipeline(pm)
        amd.passes.ttgpuir.add_warp_pipeline(pm)
        # Consume explicit tlx.warp_pipeline_stage(scope="intra_wave")
        # regions. This pass is
        # inert for kernels without those markers and deliberately does not
        # reuse the inter-wave cond_barrier lowering above.
        amd.passes.ttgpuir.add_intra_wave_pipeline(pm)
        if options.enable_sched_group_barrier_scheduler:
            amd.passes.ttgpuir.add_sched_group_barrier_scheduler(
                pm,
                options.sched_group_barrier_mfma_per_dwordx4,
                options.sched_group_barrier_required_region_count,
            )
        if is_enabled(options, "fpsan") and is_fpsan_supported(options.base_arch):
            amd.passes.ttgpuir.add_fp_sanitizer(pm)
            passes.ttgpuir.add_fp_sanitizer(pm, options.fpsan_homomorphic_casts)
        # Print final TTGIR layouts for tlx.dump_layout diagnostics, then erase
        # the ops. Runs last so the reported layouts reflect all optimizations.
        tlx.tlx_passes.add_tlx_dump_layout(pm)
        pm.run(mod, "make_ttgir")
        metadata["tensordesc_meta"] = mod.get_tensordesc_metadata()
        return mod

    @staticmethod
    def gluon_to_ttgir(src, metadata, options):
        mod = src
        pm = ir.pass_manager(mod.context)
        pm.enable_debug()

        passes.gluon.add_inliner(pm)
        passes.gluon.add_infer_coalesced_encodings(pm)
        passes.gluon.add_resolve_auto_encodings(pm)
        passes.common.add_sccp(pm)
        passes.ttir.add_loop_aware_cse(pm)
        passes.gluon.add_canonicalizer(pm)
        passes.ttir.add_loop_unroll(pm)
        passes.ttgpuir.add_combine_tensor_select_and_if(pm)
        amd.passes.ttgpuir.add_normalize_warp_pipeline(pm)
        if is_enabled(options, "fpsan") and is_fpsan_supported(options.base_arch):
            passes.common.add_symbol_dce(pm)
        amd.passes.ttgpuir.add_warp_pipeline(pm)
        passes.ttgpuir.add_allocate_warp_groups(pm)

        if is_enabled(options, "fpsan") and is_fpsan_supported(options.base_arch):
            amd.passes.ttgpuir.add_fp_sanitizer(pm)
            passes.ttgpuir.add_fp_sanitizer(pm, options.fpsan_homomorphic_casts)

        pm.run(mod, "gluon_to_ttgir")
        metadata["tensordesc_meta"] = mod.get_tensordesc_metadata()
        return mod

    @staticmethod
    def make_llir(src, metadata, options):
        mod = src
        if options.enable_wmma_queuing:
            amd.enable_wmma_queuing(mod.get_function(mod.get_entry_func_name()))
        # TritonGPU -> LLVM-IR (MLIR)
        pm = ir.pass_manager(mod.context)
        pm.enable_debug()
        amd.passes.ttgpuir.add_update_async_wait_count(pm, options.arch)
        # Print TTGIR to TLX mapping before final emission (for debugging/analysis)
        tlx_dump_dir = None
        tlx_saved_fd = None
        tlx_capture_file = None
        if knobs.compilation.dump_tlx_benchmark:
            from triton.tools.tlx_benchmark_gen import setup_tlx_dump

            tlx_dump_dir, tlx_saved_fd, tlx_capture_file = setup_tlx_dump(pm, tlx.tlx_passes)
        elif knobs.compilation.dump_ttgir_to_tlx:
            tlx.tlx_passes.add_tlx_print_ttgir_to_tlx(pm)
        amd.passes.ttgpuir.add_warp_pipeline_conversion(pm, options.arch)
        passes.convert.add_scf_to_cf(pm)
        passes.gluon.add_inliner(pm)
        passes.convert.add_index_to_llvmir(pm)

        # Reserve LDS space for ConSan captures before allocation computes offsets.
        if is_enabled(options, "consan") and is_consan_supported(options.base_arch):
            passes.ttgpuir.add_prepare_consan_captures(pm, "amd")
        amd.passes.ttgpuir.add_allocate_shared_memory(pm, options.arch)
        # Instrumentation point here so an extension can override IRs above (e.g., ttir and ttgir).
        instrument(pm, point="ttgpuir-to-llvmir", context=mod.context)
        amd.passes.ttgpuir.add_membar(pm, options.arch)
        if is_enabled(options, "consan") and is_consan_supported(options.base_arch):
            passes.ttgpuir.add_concurrency_sanitizer(pm)
            passes.gluon.add_canonicalizer(pm)
            passes.common.add_cse(pm)
        passes.ttgpuir.add_allocate_global_scratch_memory(pm)
        amd.passes.ttgpuir.add_lower_global_reduce(pm)
        ## __HIP_FTZ is used to control the denorm flushing behavior of exp2 op as follows:
        ## 1. If __HIP_FTZ = 1, exp2 flushes denorms in input and output regardless
        ##    of the value of kernel arg `allow_flush_denorm`.
        ## 2. If __HIP_FTZ = 0, whether exp2 flushes denorms in input and output
        ##    depends on the value of kernel arg `allow_flush_denorm`.
        ## 3. __HIP_FTZ is default to 1 and not exposed as a kernel argument.
        ##    For now it is used as a controller for developers only.
        __HIP_FTZ = True
        amd.passes.ttgpuir.add_to_llvmir(
            pm,
            options.arch,
            __HIP_FTZ,
            options.enable_tree_reduction,
            options.wgp_cu_mode == "cu",
            options.counter_padding,
        )
        # Lower Proton segment values before warp specialization captures partition operands.
        instrument(pm, point="llvmir-to-llvm", context=mod.context)
        amd.passes.ttgpuir.add_warp_specialize_to_llvm(pm, options.arch)
        passes.common.add_canonicalizer(pm)
        passes.common.add_cse(pm)

        passes.convert.add_cf_to_llvmir(pm)
        passes.convert.add_arith_to_llvmir(pm)
        passes.common.add_canonicalizer(pm)
        passes.common.add_cse(pm)
        passes.common.add_symbol_dce(pm)

        if (not knobs.compilation.disable_line_info and not knobs.compilation.dump_ir_extract_di_local_variables):
            passes.llvmir.add_di_scope(pm)

        amd.passes.ttgpuir.add_builtin_func_to_llvmir(pm, options.arch, __HIP_FTZ)
        passes.convert.add_reconcile_unrealized_casts(pm)
        # Share operand pins through CSE, then retain their ordering in LLVM.
        amd.passes.ttgpuir.add_finalize_scheduled_mfma_operands(pm)
        try:
            pm.run(mod, "make_llir")
        finally:
            # finalize_tlx_dump restores the stdout fd setup_tlx_dump redirected,
            # so it has to run even when the pipeline raises.
            if tlx_dump_dir is not None:
                from triton.tools.tlx_benchmark_gen import finalize_tlx_dump

                finalize_tlx_dump(tlx_dump_dir, tlx_saved_fd, tlx_capture_file, metadata)

        if knobs.compilation.dump_ir_extract_di_local_variables:
            # comments below on why separate it
            if not knobs.compilation.disable_line_info:
                pm = ir.pass_manager(mod.context)
                pm.enable_debug()
                passes.llvmir.add_di_scope(pm)
                pm.run(mod, "make_llir.disable_line_info")

            # insert dbg intrinsic with several DI Attribute including source
            # var name and type info note: unknown reason for now, but this
            # pass and add_di_scope has to be run separately, otherwise if we
            # put them into previous pipeline, it trigger a segmentfault without
            # any error message; could be due to a bug in mlir or pybind11
            pm = ir.pass_manager(mod.context)
            pm.enable_debug()
            passes.llvmir.add_di_local_variable(pm)
            pm.run(mod, "make_llir.dump_ir_extract_di_local_variables")

        # LLVM-IR (MLIR) -> LLVM-IR (LLVM). Translating MLIR is the only LLVM step
        # of an AMD compilation that runs on Triton's core LLVM; everything after
        # it (data layout, device libraries, O3, code generation, assembly and
        # the HSACO link) runs on the AMD LLVM in the standalone code generator.
        context = llvm.context()
        llvm_mod = llvm.to_module(mod, context)
        target_triple = amd.get_target_triple(options.arch)
        amd.attach_target_triple(llvm_mod, options.arch)

        # Set various control constants on the LLVM module so that device
        # libraries can resolve references to them.
        amd.set_isa_version(llvm_mod, options.arch)
        amd.set_abi_version(llvm_mod, 500)
        amd.set_bool_control_constant(llvm_mod, "__oclc_finite_only_opt", False)
        amd.set_bool_control_constant(llvm_mod, "__oclc_correctly_rounded_sqrt32", True)
        amd.set_bool_control_constant(llvm_mod, "__oclc_unsafe_math_opt", False)
        amd.set_bool_control_constant(llvm_mod, "__oclc_wavefrontsize64", options.warp_size == 64)

        # Set kernel attributes first given this may affect later optimizations.
        # The kernel is the only non-declaration function with external linkage;
        # instrumentation helpers (e.g. ConSan) use internal linkage.
        kernel_fn = next(
            (fn for fn in llvm_mod.get_functions() if not fn.is_declaration() and fn.is_external_linkage()), None)
        if not kernel_fn:
            raise RuntimeError("Could not find kernel function")
        kernel_fn.set_calling_conv(amd.CALLING_CONV_AMDGPU_KERNEL)
        cluster_dim = options.ctas_per_cga[0] if options.ctas_per_cga is not None else metadata["num_ctas"]
        kernel_fn.add_fn_attr("amdgpu-cluster-dims", f"{cluster_dim},1,1")
        # warp-specialization mutates num_warps
        total_warps_num = options.num_warps
        total_num_warps = src.get_int_attr("ttg.total-num-warps")
        if total_num_warps is not None:
            total_warps_num = total_num_warps
        kernel_fn.add_fn_attr("amdgpu-flat-work-group-size", f"1,{total_warps_num*options.warp_size}")
        kernel_fn.add_fn_attr("uniform-work-group-size", "true")
        # "amdgpu-waves-per-eu"="<min>[,<max>]" allows controlling the minimal and (optional)
        # maximal number of waves per SIMD. If <max> is omitted, then no restriction other than
        # whatever allowed by the hardware for occupancy.
        # Specifying "N,N" forces LLVM to focus on a single register budget, simplifies some
        # heuristics and may improve scheduling.
        if options.waves_per_eu != 0:
            kernel_fn.add_fn_attr("amdgpu-waves-per-eu", f"{options.waves_per_eu},{options.waves_per_eu}")

        if is_coexec_scheduler_enabled(options.arch) and options.num_warps <= 4:
            kernel_fn.add_fn_attr("amdgpu-sched-strategy", "coexec")

        denormal_mode = "preserve-sign" if options.allow_flush_denorm else "ieee"
        kernel_fn.add_fn_attr("denormal-fp-math-f32", denormal_mode)
        if knobs.compilation.enable_asan:
            kernel_fn.add_fn_target_feature("+xnack")
            kernel_fn.add_fn_asan_attr()
        for name, value in options.llvm_fn_attrs:
            kernel_fn.remove_fn_attr(name)
            kernel_fn.add_fn_attr(name, value)
        if options.wgp_cu_mode == "cu":
            if knobs.compilation.enable_asan:
                raise ValueError("wgp_cu_mode='cu' is not supported together with TRITON_ENABLE_ASAN")
            if any(name == "target-features" for name, _ in options.llvm_fn_attrs):
                raise ValueError("llvm_fn_attrs cannot override 'target-features' when wgp_cu_mode='cu'")
            kernel_fn.add_fn_target_feature("+cumode")

        # Hint the compiler that we'd like the firmware to set the kernel arguments
        # to user SGPRs so that the kernel does not need to s_load its arguments
        # from memory.
        amd.set_all_fn_arg_inreg(kernel_fn)

        extern_libs = []
        if knobs.compilation.enable_asan:
            extern_libs = [get_amd_bitcode_path(name) for name in ("asanrtl", "ocml", "ockl")]
        elif options.extern_libs:
            extern_libs = [path for (name, path) in options.extern_libs if amd.need_extern_lib(llvm_mod, name)]

        # Get some metadata
        metadata["num_warps"] = total_warps_num
        metadata["shared"] = src.get_int_attr("ttg.shared")
        metadata["global_scratch_size"] = src.get_int_attr("ttg.global_scratch_memory_size")
        metadata["global_scratch_align"] = src.get_int_attr("ttg.global_scratch_memory_alignment")
        metadata["profile_scratch_size"] = (src.get_int_attr("ttg.profile_scratch_memory_size") or 0)
        metadata["profile_scratch_align"] = (src.get_int_attr("ttg.profile_scratch_memory_alignment") or 1)
        attach_shared_memory_breakdown(src, metadata)

        if os.environ.get("LLVM_PASS_PLUGIN_PATH"):
            # The AMD code generator hides its LLVM, so no plugin can link
            # against it, and a plugin built for the core LLVM would not match.
            warnings.warn("LLVM_PASS_PLUGIN_PATH is ignored for AMD targets: their LLVM pipeline runs in the "
                          "standalone AMD code generator, which cannot load pass plugins")

        # The AMD code generator sets the data layout, links the device libraries
        # and applies, in this order: amdgpu-expert-scheduling-mode on every
        # defined function (so device-library definitions are covered), the user
        # attributes (pipeline-affecting ones such as amdgpu-sched-strategy must
        # be present while the optimizer runs), the O3 pipeline, the user
        # attributes again (so they overrule compiler-inferred ones), removal of
        # the amdgpu-no-workgroup-id-* attributes on targets with architected
        # SGPRs (a dispatch dimension can be used without a program_id() call),
        # the LDS-base anchoring and the opt-in MFMA scheduler when enabled, and the metadata and printf-inlining cleanup.
        disabled_passes = ""
        disable_llvm_opt = knobs.getenv_bool("DISABLE_LLVM_OPT", False)
        if not disable_llvm_opt:
            requested_passes = os.environ.get("DISABLE_LLVM_OPT", "")
            if requested_passes.lower() not in {"0", "false", "off"}:
                disabled_passes = requested_passes
        return optimize_amdgpu(
            str(llvm_mod),
            target_triple,
            options.arch,
            flags=get_llvm_flags(options),
            enable_fp_fusion=options.enable_fp_fusion,
            extern_libs=extern_libs,
            kernel_attributes=options.llvm_fn_attrs,
            disable_optimization=disable_llvm_opt,
            disabled_passes=disabled_passes,
            disable_slp_vectorizer=knobs.getenv_bool("TRITON_DISABLE_SLPVECTORIZATION", False),
            # Keep VectorCombine on by default for stable gfx950 BF16 and FP8 code generation.
            disable_vector_combine=options.disable_vector_combine or options.arch != "gfx950",
            enable_address_sanitizer=knobs.compilation.enable_asan,
            expert_scheduling_mode=is_expert_scheduling_enabled(options.base_arch),
            anchor_lds_bases=options.anchor_lds_bases or knobs.amd.anchor_lds_bases,
            # Opt-in MFMA scheduler, see the schedule_hint option (validated in parse_options).
            mfma_schedule=options.schedule_hint == "mfma-schedule" and options.arch in ("gfx942", "gfx950"),
            # Add Triton and LLVM versions to the dumped IR.
            triton_version=_triton_version() if knobs.compilation.dump_ir else "",
            dump_ir=knobs.getenv_bool("LLVM_IR_ENABLE_DUMP", False),
            enable_timing=knobs.getenv_bool("LLVM_ENABLE_TIMING", False),
        )

    @staticmethod
    def make_amdgcn(src, metadata, options):
        # Find kernel names (there should only be one)
        # We get the name at the last possible step to accommodate `triton.compile`
        # on user-provided LLVM
        names = re.findall(r"define amdgpu_kernel void @([a-zA-Z_][a-zA-Z0-9_]*)", src)
        assert len(names) == 1
        metadata["name"] = names[0]
        # llvm -> hsaco
        flags = _get_codegen_flags(options) + get_llvm_flags(options)
        if is_expert_scheduling_enabled(options.arch):
            flags.append("amdgpu-expert-scheduling-mode")
        features = get_amdgpu_codegen_features(options.arch, src, options.disable_packed_fp32_ops)
        target_triple = amd.get_target_triple(options.arch)
        ir_hash = hashlib.sha256(src.encode("utf-8")).hexdigest()
        dump_file_id = names[0] + "_" + ir_hash

        disable_llvm_opt = knobs.getenv_bool("DISABLE_LLVM_OPT", False)
        disabled_passes = ""
        if not disable_llvm_opt:
            requested_passes = os.environ.get("DISABLE_LLVM_OPT", "")
            if requested_passes.lower() not in {"0", "false", "off"}:
                disabled_passes = requested_passes
        dump_llvm_ir = knobs.getenv_bool("LLVM_IR_ENABLE_DUMP", False)
        if knobs.amd.dump_mir:
            # translate_to_mir dumps both the pre-machine-scheduler MIR and, built
            # from that same MachineFunction, the scheduling DAG (a (bb, position)
            # edge list appended after the SCHEDULING DAG marker).
            _ = translate_to_mir(src, target_triple, options.arch, features, flags, options.enable_fp_fusion,
                                 dump_file_id, knobs.amd.dump_mir, disabled_passes, dump_llvm_ir)
        if knobs.amd.swap_mir_enable_misched and not knobs.amd.swap_mir:
            raise ValueError("TRITON_SWAP_MIR_ENABLE_MISCHED requires TRITON_SWAP_MIR to be set")
        if knobs.amd.swap_mir:
            amdgcn = translate_mir_to_asm(os.path.join(knobs.amd.swap_mir, dump_file_id + ".txt"), target_triple,
                                          options.arch, features, flags, options.enable_fp_fusion, False,
                                          knobs.amd.swap_mir_enable_misched, dump_llvm_ir)
        else:
            amdgcn = compile_amdgpu(
                src,
                target_triple,
                options.arch,
                features,
                flags=flags,
                enable_fp_fusion=options.enable_fp_fusion,
                disable_optimization=disable_llvm_opt,
                canonicalize_gep=False,
                disabled_passes=disabled_passes,
                dump_ir=dump_llvm_ir,
                enable_timing=knobs.getenv_bool("LLVM_ENABLE_TIMING", False),
            )
        if knobs.amd.dump_amdgcn:
            print("// -----// AMDGCN Dump //----- //")
            print(amdgcn)
        return amdgcn

    @staticmethod
    def make_hsaco(src, metadata, options):
        target_features = []
        if knobs.compilation.enable_asan:
            target_features.append("+xnack")
        hsaco = assemble_amdgcn(src, options.arch, ",".join(target_features))
        with tempfile.NamedTemporaryFile() as tmp_out:
            with tempfile.NamedTemporaryFile() as tmp_in:
                with open(tmp_in.name, "wb") as fd_in:
                    fd_in.write(hsaco)
                link_amdgpu(tmp_in.name, tmp_out.name)
            with open(tmp_out.name, "rb") as fd_out:
                ret = fd_out.read()
        return ret

    def add_stages(self, stages, options, language):
        if language == Language.TRITON:
            stages["ttir"] = lambda src, metadata: self.make_ttir(src, metadata, options)
            stages["ttgir"] = lambda src, metadata: self.make_ttgir(src, metadata, options)
        elif language == Language.GLUON:
            stages["glir"] = lambda src, metadata: src
            stages["ttgir"] = lambda src, metadata: self.gluon_to_ttgir(src, metadata, options)
        stages["llir"] = lambda src, metadata: self.make_llir(src, metadata, options)
        stages["amdgcn"] = lambda src, metadata: self.make_amdgcn(src, metadata, options)
        stages["hsaco"] = lambda src, metadata: self.make_hsaco(src, metadata, options)
        if knobs.runtime.add_stages_inspection_hook is not None:
            knobs.runtime.add_stages_inspection_hook(self, stages, options, language, None)

    @functools.lru_cache()
    def hash(self):
        return f"{self.target}-{get_amd_codegen_revision()}-v{_AMD_CODEGEN_CACHE_VERSION}"
