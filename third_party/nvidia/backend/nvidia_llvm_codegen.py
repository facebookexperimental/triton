"""nvidia_llvm_codegen: the LLVM binding of NVIDIA targets.

Every LLVM step of an NVIDIA compilation after the MLIR translation runs here,
on the core LLVM linked into ``libtriton`` (``llvm-project`` in fbsource): data
layout, libdevice linking, the O3 pipeline and PTX generation. AMD targets use
``amd_llvm_codegen`` instead, which runs the same steps on the AMD LLVM; each
backend's ``llvm_codegen`` attribute names its binding.
"""

from triton._C.libtriton import llvm, nvidia

TRIPLE = "nvptx64-nvidia-cuda"


def optimize_nvptx(llvm_mod, processor: str, features: str, *, flags: list[str], enable_reflect_ftz: bool,
                   extern_libs: list[str], disable_slp_vectorizer: bool, nvptx_compute_capability: int, merge_nvptx_assert_blocks: bool,
                   add_version_info: bool) -> None:
    """Optimize an MLIR-translated module in place, ready for `compile_nvptx`."""
    llvm.init_targets()
    llvm.attach_datalayout(llvm_mod, TRIPLE, processor, features, flags, abi="shortptr")
    if enable_reflect_ftz:
        nvidia.set_nvvm_reflect_ftz(llvm_mod)
    if extern_libs and nvidia.has_extern_deps(llvm_mod):
        llvm.link_extern_libs(llvm_mod, extern_libs)
    llvm.optimize_module(
        llvm_mod,
        llvm.OPTIMIZE_O3,
        # Same LLVM flags as compile_nvptx: compilations sharing a process only
        # run in parallel while their flag sets are identical.
        flags=flags,
        disable_slp_vectorizer=disable_slp_vectorizer,
        expand_masked_div_rem=True,
        nvptx_compute_capability=nvptx_compute_capability,
        enable_nvptx_tti=True,
        merge_nvptx_assert_blocks=merge_nvptx_assert_blocks,
    )
    if add_version_info:
        llvm.add_version_info(llvm_mod)


def compile_nvptx(src: str, processor: str, features: str, *, flags: list[str], enable_fp_fusion: bool,
                  canonicalize_gep: bool, sched4reg: bool, enable_fpsan: bool, disable_lsr: bool) -> str:
    """Generate PTX from the optimized LLVM IR text."""
    return llvm.translate_to_asm(src, TRIPLE, processor, features, flags, enable_fp_fusion, False, canonicalize_gep,
                                 sched4reg=sched4reg, enable_fpsan=enable_fpsan, disable_lsr=disable_lsr,
                                 abi="shortptr")
