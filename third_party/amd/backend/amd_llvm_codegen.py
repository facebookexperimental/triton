"""amd_llvm_codegen: the LLVM binding of AMD targets.

Every LLVM step of an AMD compilation after the MLIR translation runs here, in
the standalone ``libtriton_amd_codegen.so`` built against the AMD LLVM
(``llvm-project-amd-codegen`` in fbsource): data layout, device-library
linking, the O3 pipeline, code generation, assembly and the HSACO link. The
core LLVM in ``libtriton`` only translates MLIR to LLVM IR and hands the module
over as bitcode. NVIDIA targets use ``nvidia_llvm_codegen`` instead; each
backend's ``llvm_codegen`` attribute names its binding.
"""

import ctypes
import functools
import os
import sys
from pathlib import Path

from triton import knobs
from triton._C.libtriton import amd, llvm

# Bump for local AMD LLVM changes that affect generated kernels.
_AMD_CODEGEN_CACHE_VERSION = 11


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
                    expert_scheduling_mode: bool, anchor_lds_bases: bool, mfma_schedule: bool, triton_version: str,
                    dump_ir: bool, enable_timing: bool) -> str:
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
