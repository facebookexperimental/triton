cmake_minimum_required(VERSION 3.20)

project(triton_amd_codegen LANGUAGES C CXX)

find_package(LLVM REQUIRED CONFIG)

set(TRITON_AMD_LLVM_REVISION "unknown" CACHE STRING
    "Independently pinned AMD LLVM revision and build number")

# This library runs every LLVM step of an AMD compilation after the MLIR
# translation (data layout, device-library linking, O3, code generation,
# assembly and the HSACO link), so the Triton sources those steps use are
# compiled here against this backend's LLVM, independently of the copies in
# Triton's core library. Each of them is listed in llvm-build.yml's path filter
# so editing it still retriggers the artifact build.
set(TRITON_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../../..")
add_library(triton_amd_codegen SHARED amdgpu_codegen.cc DAGBuilder.cpp
            "${TRITON_SOURCE_DIR}/lib/Tools/LLVMOptions.cpp"
            "${TRITON_SOURCE_DIR}/lib/Target/LLVMIR/LLVMIRBreakPhiStruct.cpp"
            "${TRITON_SOURCE_DIR}/third_party/amd/lib/Target/MFMASchedule/MFMASchedule.cpp"
            "${TRITON_SOURCE_DIR}/third_party/amd/lib/TritonAMDGPUToLLVM/AnchorLDSBases.cpp")
target_compile_features(triton_amd_codegen PRIVATE cxx_std_20)
target_include_directories(triton_amd_codegen PRIVATE
                           "${TRITON_SOURCE_DIR}/include"
                           "${TRITON_SOURCE_DIR}/lib/Target/LLVMIR"
                           "${TRITON_SOURCE_DIR}/third_party/amd/lib/Target/MFMASchedule"
                           "${TRITON_SOURCE_DIR}/third_party/amd/lib/TritonAMDGPUToLLVM")
target_include_directories(triton_amd_codegen SYSTEM PRIVATE
                           ${LLVM_INCLUDE_DIRS})
target_compile_definitions(triton_amd_codegen PRIVATE
    TRITON_AMD_LLVM_REVISION="${TRITON_AMD_LLVM_REVISION}")

# Keep this library's NDEBUG state identical to that of the LLVM it links.
# LLVM's headers gate data members on NDEBUG, so a mismatch means the two sides
# disagree about object layout; see LLVMABIGuard.h for what diverges and what
# it costs. This library is configured independently of LLVM, so neither
# direction is automatic. CMake's build-type flags define NDEBUG for Release,
# and target_compile_options land after CMAKE_CXX_FLAGS_<CONFIG>, so -UNDEBUG
# wins. LLVMABIGuard.h re-checks the result at compile time rather than
# trusting this to be right.
if(LLVM_ENABLE_ASSERTIONS)
  target_compile_options(triton_amd_codegen PRIVATE
      $<$<CXX_COMPILER_ID:MSVC>:/UNDEBUG>
      $<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-UNDEBUG>)
else()
  target_compile_definitions(triton_amd_codegen PRIVATE NDEBUG)
endif()

if(NOT LLVM_ENABLE_EH)
  target_compile_options(triton_amd_codegen PRIVATE
      $<$<CXX_COMPILER_ID:MSVC>:/EHs-c->
      $<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-fno-exceptions>)
endif()
if(NOT LLVM_ENABLE_RTTI)
  target_compile_options(triton_amd_codegen PRIVATE
      $<$<CXX_COMPILER_ID:MSVC>:/GR->
      $<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-fno-rtti>)
endif()

llvm_map_components_to_libnames(TRITON_AMD_LLVM_LIBRARIES
    AMDGPUCodeGen AMDGPUDesc AMDGPUInfo AMDGPUAsmParser AMDGPUUtils
    IRReader BitReader Linker Passes InstCombine Instrumentation IPO ScalarOpts
    TransformUtils Analysis CodeGen MIRParser Target Support)
target_link_libraries(triton_amd_codegen PRIVATE
                      ${TRITON_AMD_LLVM_LIBRARIES})

# The HSACO link uses lld from the same LLVM. An SDK built without lld (an AMD
# codegen bundle older than the one that added it) still produces a working
# library: triton_amdgpu_link then reports that it has no linker and the
# compiler falls back to the lld linked into Triton's core library.
find_package(LLD CONFIG QUIET HINTS "${LLVM_DIR}/../lld")
if(LLD_FOUND AND TARGET lldELF AND TARGET lldCommon)
  target_compile_definitions(triton_amd_codegen PRIVATE TRITON_AMD_HAS_LLD=1)
  target_include_directories(triton_amd_codegen SYSTEM PRIVATE
                             ${LLD_INCLUDE_DIRS})
  target_link_libraries(triton_amd_codegen PRIVATE lldELF lldCommon)
  list(APPEND TRITON_AMD_LLVM_LIBRARIES lldELF lldCommon)
else()
  message(STATUS "lld not found in the AMD LLVM SDK; building without the "
                 "HSACO linker")
endif()

foreach(llvm_library IN LISTS TRITON_AMD_LLVM_LIBRARIES)
  get_target_property(llvm_library_type ${llvm_library} TYPE)
  if(NOT llvm_library_type STREQUAL "STATIC_LIBRARY")
    message(FATAL_ERROR "Standalone AMD code generation requires static LLVM libraries: ${llvm_library}")
  endif()
endforeach()

set_target_properties(triton_amd_codegen PROPERTIES
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN YES
    POSITION_INDEPENDENT_CODE ON)

if(APPLE)
  set(TRITON_AMD_EXPORTS "${CMAKE_CURRENT_BINARY_DIR}/amd-codegen.exports")
  file(GENERATE OUTPUT "${TRITON_AMD_EXPORTS}" CONTENT
      "_triton_amdgpu_assemble\n_triton_amdgpu_compile\n_triton_amdgpu_free\n_triton_amdgpu_link\n_triton_amdgpu_optimize_module\n_triton_amdgpu_revision\n_triton_amdgpu_translate_mir_to_asm\n_triton_amdgpu_translate_to_mir\n")
  target_link_options(triton_amd_codegen PRIVATE
      "LINKER:-exported_symbols_list,${TRITON_AMD_EXPORTS}")
elseif(UNIX)
  # Shared with the Buck build (BUCK.template). Hiding every other symbol also
  # keeps the inline LLVM functions this library instantiates from being
  # interposed by another LLVM already loaded in the process.
  set(TRITON_AMD_EXPORTS "${CMAKE_CURRENT_SOURCE_DIR}/libtriton_amd_codegen.map")
  target_link_options(triton_amd_codegen PRIVATE
      "LINKER:--version-script,${TRITON_AMD_EXPORTS}"
      "LINKER:--exclude-libs,ALL"
      "LINKER:-z,defs")
endif()

install(TARGETS triton_amd_codegen
        LIBRARY DESTINATION lib
        RUNTIME DESTINATION lib)
