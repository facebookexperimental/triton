#ifndef TRITONAMDGPU_PASSES
#define TRITONAMDGPU_PASSES

include "mlir/Pass/PassBase.td"

def TritonAMDGPUScheduleLoops
    : Pass<"tritonamdgpu-schedule-loops", "mlir::ModuleOp"> {
  let summary = "Generate schedule for loops";

  let description = [{
    Create a schedule for loops that will be handed over to the pipeline expander to
    implement software pipelining
  }];

  let dependentDialects = ["mlir::triton::amdgpu::TritonAMDGPUDialect"];

  let options = [Option<"numStages", "num_stages", "int32_t", /*default*/ "2",
                        "Number of Pipeline stages">];
}

def TritonAMDGPUPipeline : Pass<"tritonamdgpu-pipeline", "mlir::ModuleOp"> {
  let summary = "pipeline";
  let description = [{
    Allocate LDS buffer, convert some loads to async loads, and expand loops
  }];

  let dependentDialects = ["mlir::triton::amdgpu::TritonAMDGPUDialect"];

  let options =
      [Option<"useAsyncCopy", "use_async_copy", "bool", /*default*/ "false",
              "Use AsyncCopyGlobalToLocal to directly load to shared memory">,
       Option<"usePingpong", "use_pingpong", "bool", /*default*/ "false",
              "Use schedules to enable block ping-pong">];
}

def TritonAMDGPUAccelerateMatmul
    : Pass<"tritonamdgpu-accelerate-matmul", "mlir::ModuleOp"> {
  let summary = "accelerate matmul";

  let description = [{
    Optimize the input/output layout of `dot` instruction to make them compatible hardware accelerators
    (e.g., AMD matrix cores)
  }];

  let dependentDialects = ["mlir::triton::amdgpu::TritonAMDGPUDialect",
                           "mlir::math::MathDialect"];

  let options =
      [Option<"gfxArch", "gfx-arch", "std::string", /*default=*/"std::string{}",
              "Specify the GFX architecture name, e.g., gfx942, gfx950, etc.">,
       Option<"matrixInstructionSize", "matrix-instruction-size", "int32_t",
              /*default*/ "0", "enforce matrix instruction MN size">,
       Option<"kPack", "kPack", "int32_t", /*default*/ "1", "KWidth / kBase">];
}

def TritonAMDGPUOptimizeEpilogue : Pass<"tritonamdgpu-optimize-epilogue", "mlir::ModuleOp"> {
  let summary = "Store MMA accumulators directly, avoiding shared memory";

  let description = [{
    For a tt.store whose value is converted from an MFMA/WMMA layout to a
    blocked layout, optionally followed by single-operand elementwise ops, this
    pass moves the layout conversion to the pointer and mask operands so that
    the value is stored directly from the MMA layout. This avoids the shared
    memory round trip of the layout conversion. When possible, the store layout
    is further adjusted to enable wide 128-bit global stores.
  }];

  let dependentDialects = [];
}

def TritonAMDGPUHoistLayoutConversions
    : Pass<"tritonamdgpu-hoist-layout-conversions", "mlir::triton::FuncOp"> {
  let summary = "Hoist layout conversions out of the loop";

  let description = [{
  This pass tries to hoist a convert_layout op out of the loop if 1) its dst is a tensor
  of dotOperand layout, and 2) its src is defined out of the loop.
  The rationale is as follows:
  1. When the defining op of the src is out of the loop, it means the src is loop-invariant.
     Then we can potentially hoist this convert_layout op, since it's also loop-invariant.
  2. The drawback of this LICM is higher register pressure. However, on AMD GPUs, we have
     a larger register file but smaller shared memory. It's beneficial to keep loop-invariant
     variables in registers rather than loading them from shared memory in the loop.
  }];
}

def TritonAMDGPUSinkLayoutConversions
    : Pass<"tritonamdgpu-sink-layout-conversions", "mlir::triton::FuncOp"> {
  let summary = "Sink layout conversions to reduce shared memory allocation";

  let description = [{
    This pass sinks layout conversions after the last dealloc but before the first use in their block.
    This helps to avoid unnecessary shared memory allocation.
    It also moves conversions between amdg.cond_barrier(p) and a following
    amdg.cond_barrier(~p) in the same block after the closing barrier, where both
    warp groups are back in phase. Barriers whose predicates are not provably
    complementary are left alone.
  }];

  let dependentDialects = [];
}

def TritonAMDGPUPrepareIfCombining
    : Pass<"tritonamdgpu-prepare-if-combining", "mlir::triton::FuncOp"> {
  let summary = "Move ops between scf.if pairs to enable combining";

  let description = [{
    Moves operations out from between scf.if pairs that share the same
    condition, enabling canonicalization to combine them.
  }];

  let dependentDialects = [];
}

def TritonAMDGPUCanonicalizePointers
    : Pass<"tritonamdgpu-canonicalize-pointers", "mlir::triton::FuncOp"> {
  let summary = "Canonicalize pointers: rewrite pointers passed to load/store "
                "operation as a `<basePtr, offset>` pair.";

  let description = [{
  This pass pushes all the constant pointer arithmetic on a scalar basePtr, while all the vector
  pointer arithmetic to a vector offset. I.e., if we consider the following IR:
  ```
    %v_ptr = tt.splat %s_ptr
    %c_offset = tt.splat %s_offset
    %v_offset0 = tt.make_range
    %v_offset1 = tt.make_range
    %v_ptr0 = tt.addptr %v_ptr, %c_offset
    %v_ptr1 = tt.addptr %v_ptr0, %v_offset0
    %v_ptr2 = tt.addptr %v_ptr0, %v_offset1
    %data = tt.load(%v_ptr2)
  ```
  We transform this into:
  ```
    %s_ptr0 = tt.addptr %s_ptr, %s_offset
    %v_offset = %zero
    %v_offset = arith.addi %v_offset, %v_offset0
    %v_offset = arith.addi %v_offset, %v_offset1
    %c_ptr = tt.splat %s_ptr0
    %v_ptr = tt.addptr %c_ptr, %v_offset
    %data = tt.load(%v_ptr)
  ```
  In the above IR:
  -  `v_` means "variable vector across the program"
  -  `c_` means "constant vector across the program"
  -  `s_` means "scalar"
  So we transform the IR such that the constant updates become scalar updates, and the variable updates happen on the offset. Note that
  when we have to load the data, we splat the scalar pointer, add the "variable" offset and then issue the load.
  }];

  let dependentDialects = [];

  let options = [Option<
      "enableLargeTensorPtrCanon", "enable-large-tensor-ptr-canon", "bool",
      /*default=*/"false",
      "Whether to enable canonicalization for pointers pointing to "
      "large-tensors (a specialization for tensors over 2GB)">];
}

def TritonAMDGPUMoveUpPrologueLoads
    : Pass<"tritonamdgpu-move-up-prologue-loads", "mlir::triton::FuncOp"> {
  let summary = "Move up global loads in prologue for better GEMM performance";

  let description =
      "This pass moves global load ops early to prefetch in the prologue. "
      "This may increase register pressure but it enables issuing global loads "
      "early.";

  let dependentDialects = [];
}

def TritonAMDGPULowerBarrierOps
    : Pass<"tritonamdgpu-lower-barrier-ops", "mlir::ModuleOp"> {
  let summary = "Lower barrier ops";

  let description = "This pass lowers TTNG barrier ops to AMDGPU Barrier ops";

  let dependentDialects =
      ["mlir::ROCDL::ROCDLDialect, mlir::triton::amdgpu::TritonAMDGPUDialect"];
}

def TritonAMDGPUConvertToBufferOps
    : Pass<"tritonamdgpu-convert-buffer-ops", "mlir::ModuleOp"> {
  let summary = "Convert memory operations to buffer operations";

  let description = [{
    This pass converts memory and atomic operations (e.g., tt.load/tt.store/
    tt.atomic_rmw) to amdgpu buffer operations, if possible.
  }];

  let dependentDialects = ["mlir::triton::amdgpu::TritonAMDGPUDialect"];

  let options = [
    Option<"gfxArch", "gfx-arch",
           "std::string", /*default=*/"std::string{}",
           "Specify the GFX architecture name, e.g., gfx942, gfx950, etc.">,
    Option<"allowBufferAtomics", "allow-buffer-atomics",
           "bool", /*default*/"true",
           "Allow buffer atomic operations when the hardware supports it.">,
    Option<"analyzeSmallTensorOfst", "analyze-small-tensor-ofst",
          "bool", /*default=*/"false",
           "Whether to still analyze index range for tensors whose base has "
           "tt.pointer_range = 32 specialization. If false load/store from "
           "such tensors will go down buffer ops without analyzing index "
           "range.">
  ];
}

def TritonAMDGPUOptimizeBufferOpPtr
    : Pass<"tritonamdgpu-optimize-buffer-op-ptr", "mlir::triton::FuncOp"> {
  let summary = "Optimize address operands of buffer operations";

  let description =
      "This pass optimizes address computation for buffer operations";

  let dependentDialects = ["mlir::triton::amdgpu::TritonAMDGPUDialect"];
}

def TritonAMDGPUBlockPingpong
    : Pass<"tritonamdgpu-block-pingpong", "mlir::ModuleOp"> {
  let summary = "Interleaving instructions from two warps on the same SIMD to "
                "better utilize matrix core";

  let description = [{
    This pass reorders instructions to interleave instructions from two warps
    on the same SIMD unit. We call this a ping-pong scheduling pattern, where
    two warps run concurrently in the synchronized fashion.
    This block ping-pong pattern could be beneficial under few conditions including
    occupancy and number of warps.
  }];

  let dependentDialects = ["mlir::ROCDL::ROCDLDialect",
                           "mlir::triton::amdgpu::TritonAMDGPUDialect"];

  let options = [Option<"numStages", "num-stages", "int32_t", /*default*/ "2",
                        "Number of Pipeline stages">,
  ];
}

def TritonAMDGPUInThreadTranspose
    : Pass<"tritonamdgpu-in-thread-transpose", "mlir::triton::FuncOp"> {
  let summary =
      "Extend global load sizePerThread to 2D shape and perform transpose "
      "within registers per thread before writing to shared memory";

  let description = [{
    Pass looks for inefficient load->local_store->local_load chains.
    In particular, this pass optimizes dot operand loading from shared memory
    in cases when operand is stored in global memory in non-K-contiguous way.

    ```
      #blocked = #ttg.blocked<{sizePerThread = [1, 8], ..., order = [1, 0]}>
      #shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
      #mma = #ttg.amd_mfma<{...}>

      // pass consider global loads are coalesced at this point
      %loaded_data = tt.load ... : tensor<#blocked>
      %local_data = ttg.local_alloc %loaded_data : (tensor<#blocked>) -> !ttg.memdesc<#shared>
      // following local_load is not vectorized because of different mma dot register order and memory order of shared layout
      %dot_operand = ttg.local_load %local_data : !ttg.memdesc<#shared> -> tensor<#ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 4}>>
    ```

    transforms it into code with vectorized local_loads and local_store with specialized shared layout to minimize bank conflicts:

    ```
      #blocked = #ttg.blocked<{sizePerThread = [1, 8], ..., order = [1, 0]}>
      #transposable_layout = #ttg.blocked<{sizePerThread = [4, 8], ..., order = [1, 0]}>
      // layout identical to #transposable_layout, but with transposed register values
      // transposition makes it possible to do vectorized shared memory stores
      #linear = #ttg.linear<{register = [[1, 0], [2, 0], [0, 1], [0, 2], [0, 4] ... }>
      // shared layout with order compatible with mma layout, so shared loads are vectorized
      #shared = #ttg.amd_rotating_shared<{vec = 4, perPhase = 1, maxPhase = 16, order = [0, 1]}>

      %loaded_data = tt.load ... : tensor<#transposable_layout>
      %tmp1 = ttg.convert_layout %loaded_data : tensor<#transposable_layout> -> tensor<#blocked>
      %tmp2 = ttg.convert_layout %tmp1 : tensor<#blocked> -> tensor<#transposable_layout>
      %transposed = amdg.in_thread_transpose %tmp2 : tensor<#transposable_layout> -> tensor<#linear>
      %local_data = ttg.local_alloc %transposed : tensor<#linear> -> !ttg.memdesc<#shared>
      %dot_operand = ttg.local_load %local_data : !ttg.memdesc<#shared> -> tensor<#ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 4}>>
    ```

    After transformation tt.load stays coalesced, because optimization do not change anything across fastest dimension.
    local_alloc is vectorized and uses swizzled memory, number of bank
    conflicts reduced.
    local_load is vectorized, because shared memory order matches destination layout register order.

    This pass introduces two ttg.convert_layouts to properly cover cases when between ttg.load and ttg.local_alloc/ttg.local_store
    exist more operations like scf or ttg.memdesc_index. These convert_layouts ops are optimized out by later passes.
  }];

  let dependentDialects = ["mlir::triton::amdgpu::TritonAMDGPUDialect",
                           "mlir::triton::gpu::TritonGPUDialect"];
}

def TritonAMDGPUCoalesceBufferOps
    : Pass<"tritonamdgpu-coalesce-buffer-ops", "mlir::ModuleOp"> {
  let summary = "Vectorize buffer load/store ops";

  let description = [{
    The generic TritonGPUCoalesce pass only handles tensor-of-pointer loads/stores
    and does not know about AMD buffer ops (which use a scalar base pointer +
    offset tensor). This pass fills that gap: it computes the contiguity of each
    BufferLoadOp and BufferStoreOp using axis-info analysis and rewrites their
    encoding to maximally vectorize the access (up to 128 bits / element).
  }];

  let dependentDialects = ["mlir::triton::amdgpu::TritonAMDGPUDialect",
                           "mlir::triton::gpu::TritonGPUDialect"];
}

def TritonAMDGPUCoalesceAsyncCopy
    : Pass<"tritonamdgpu-coalesce-async-copy", "mlir::ModuleOp"> {
  let summary = "Improve coalescing for async global to local copies";

  let description = [{
    GFX9:
      For AsyncCopyGlobalToLocal ops where the blocked encoding's sizePerThread is larger than the contiguity of the
      source or the supported load vector size we clip it to the largest supported size. This ensures we get coalesced writes to
      shared memory as required by the hardware. Does only work for non swizzled shared memory layouts
  }];

  let dependentDialects = [];

  let options =
      [Option<"gfxArch", "gfx-arch", "std::string", /*default=*/"std::string{}",
              "Specify the GFX architecture name, e.g., gfx942, gfx950, etc.">,
       Option<"useAsyncCopy", "use_async_copy", "bool", /*default=*/"true",
              "Whether the pipeline automatically generates async copies">,
  ];
}

def TritonAMDGPUFoldLDSStagingOverBudget
    : Pass<"tritonamdgpu-fold-lds-staging-over-budget", "mlir::ModuleOp"> {
  let summary = "Fold dot-operand LDS staging back to convert_layout when the "
                "kernel exceeds the LDS budget";

  let description = [{
    ReduceDataDuplication stages dot-operand conversions through LDS (an
    immutable local_alloc of a register tensor read back by local_loads).
    Plain Triton keeps that staging, because its swizzled read is cheaper than
    a generic shared-memory convert_layout. Staging buffers can have
    overlapping lifetimes, unlike convert_layout scratch. If the kernel no
    longer fits in LDS, this pass replaces every such staging with a
    convert_layout. It does nothing within budget, and skips TLX and
    warp-pipelined modules, whose staging late TLX layout propagation handles.
    The budget check is an estimate taken before the late scheduling passes.
  }];

  let dependentDialects = [];

  let options =
      [Option<"gfxArch", "gfx-arch", "std::string", /*default=*/"std::string{}",
              "GFX architecture name, e.g., gfx942, gfx950; defaults to the "
              "module's ttg.target">,
  ];
}

def TritonAMDGPUUpdateAsyncWaitCount
    : Pass<"tritonamdgpu-update-async-wait-count", "mlir::ModuleOp"> {
  let summary = "Lower async wait counts and infer completion scope";

  let description = [{
    Lower ordinary and TDM async waits to hardware instruction counts using
    token dependencies or outstanding operation counts. On asyncmark targets,
    preserve ordinary commit-group counts for LLVM lowering.

    Annotate waits with amdg.completion_scope for AMD Membar. Targets without
    async stores use Shared directly. Otherwise, track pending async global
    writes separately for ordinary and TDM queues through control flow. Full
    hardware waits clear their queue's state after classifying the wait;
    partial waits retain it. Unknown producers and unsupported control flow
    retain All scope.
  }];

  let dependentDialects = ["mlir::triton::amdgpu::TritonAMDGPUDialect"];

  let options =
      [Option<"gfxArch", "gfx-arch", "std::string", /*default=*/"std::string{}",
              "Specify the GFX architecture name, e.g., gfx942, gfx950, etc.">,
  ];
}

def TritonAMDFoldTrueCmpI
    : Pass<"tritonamdgpu-fold-true-cmpi", "mlir::ModuleOp"> {
  let summary = "Fold true arith.cmpi to %true";

  let description = [{
    Fold true arith.cmpi to %true. Useful for removing unnecessary predicated loads.
  }];
}

def TritonAMDGPUOptimizeDotOperands
    : Pass<"tritonamdgpu-optimize-dot-operands", "mlir::ModuleOp"> {
  let summary = "Optimize shared memory use for dot operands";

  let description = [{
    Perform transformations to promote shared memory reuse between matrix multiplication operands.
  }];

  let dependentDialects = ["mlir::triton::gpu::TritonGPUDialect",
                           "mlir::triton::amdgpu::TritonAMDGPUDialect",
                           "mlir::triton::TritonDialect"];
  let options = [Option<
      "gfxArch", "gfx-arch", "std::string", /*default=*/"std::string{}",
      "Specify the GFX architecture name, e.g., gfx942, gfx950, etc.">];
}

def TritonAMDGPUOptimizeDescriptorEncoding
    : Pass<"tritonamdgpu-optimize-descriptor-encoding", "mlir::ModuleOp"> {
  let summary = "Set encodings on tensor descriptor types";

  let description = [{
    Set shared memory encoding on tensor descriptors which determines the shared
    memory encodings for descriptor ops (e.g, load, store).
  }];

  let dependentDialects = ["mlir::triton::gpu::TritonGPUDialect",
                           "mlir::triton::amdgpu::TritonAMDGPUDialect",
                           "mlir::triton::TritonDialect"];
}

def TritonAMDGPUExpandTDMReduce : Pass<"tritonamdgpu-expand-tdm-reduce", "mlir::ModuleOp"> {
  let constructor = "mlir::createTritonAMDGPUExpandTDMReduce()";
  let summary = "Expand CDNA5 descriptor reductions into global reductions";
  let dependentDialects = ["mlir::triton::amdgpu::TritonAMDGPUDialect",
                           "mlir::triton::gpu::TritonGPUDialect",
                           "mlir::arith::ArithDialect"];
}

def TritonAMDGPULowerGlobalReduce : Pass<"tritonamdgpu-lower-global-reduce", "mlir::ModuleOp"> {
  let constructor = "mlir::createTritonAMDGPULowerGlobalReduce()";
  let summary = "Lower global reductions to ordered atomics";
  let dependentDialects = ["mlir::triton::amdgpu::TritonAMDGPUDialect",
                           "mlir::triton::gpu::TritonGPUDialect"];
}

def TritonAMDGPUConvertToTensorOps
    : Pass<"tritonamdgpu-convert-tensor-ops", "mlir::ModuleOp"> {
  let summary = "Lower descriptor load/store to TDM load/stores";

  let dependentDialects = ["mlir::triton::amdgpu::TritonAMDGPUDialect"];

  let description = [{
    This pass converts descriptor load/store into TDM load/stores; it also allocates LDS space;
    descriptor-load is converted to TDM-load into LDS, and descriptor-store is converted to
    TDM-store from LDS.
  }];
}

def TritonAMDGPUPreserveWarpPipelineOwners
    : Pass<"tritonamdgpu-preserve-warp-pipeline-owners", "mlir::ModuleOp"> {
  let summary = "Preserve warp-pipeline loop ownership across loop folding";

  let description = [{
    Add internal begin/end markers around loops that directly own warp-pipeline
    stage borders.  The markers survive loop folding and unrolling, allowing
    the late warp-pipeline pass to recover the original owner scope.  Stage
    borders on statically single-trip loops are removed because phase-shifting
    one iteration cannot overlap loop iterations.
  }];

  let dependentDialects = ["mlir::ROCDL::ROCDLDialect"];
}

def TritonAMDGPUNormalizeWarpPipeline
    : Pass<"tritonamdgpu-normalize-warp-pipeline", "mlir::ModuleOp"> {
  let summary = "Place compiler-generated inputs inside warp-pipeline stages";

  let description = [{
    Run after layout propagation and loop unrolling, before warp-pipeline
    stage construction. Keep operations inside explicit begin/end markers in
    their stages. Assign operations outside those markers to the latest stage
    that dominates every use. Move only pure scalar operations and layout
    conversions that need no shared memory. Keep operand order and stay in the
    same block and owner scope. Report an error if no legal stage exists.
  }];
}

def TritonAMDGPUWarpPipeline: Pass<"tritonamdgpu-warp-pipeline", "mlir::ModuleOp"> {
  let summary = "Partition loops into warp-pipeline stages";

  let description = [{
    This pass groups the operations between warp-pipeline border markers into
    pipeline stage clusters, each materialized as an scf.execute_region. The
    clusters are later lowered by the convert-warp-pipeline pass, which staggers
    warps across the stages with conditional barriers.
  }];

  let dependentDialects = ["mlir::ROCDL::ROCDLDialect",
                           "mlir::triton::amdgpu::TritonAMDGPUDialect"];
}

def TritonAMDGPUFpSanitizer
    : Pass<"tritonamdgpu-fp-sanitizer", "mlir::ModuleOp"> {
  let summary = "AMD-specific FP sanitizer patterns";
  let description = [{
    Extends the main FP sanitizer with patterns for AMD-specific ops.
  }];
  let dependentDialects = ["mlir::triton::amdgpu::TritonAMDGPUDialect"];
}

def TritonAMDGPUDotDecomposeAndSchedule
    : Pass<"tritonamdgpu-dot-decompose-and-schedule", "mlir::ModuleOp"> {
  let summary =
      "Decompose tt.dot into MFMA-tile-sized sub-dots and schedule them";

  let description = [{
    Phase 0 — no-op scaffold for the TTGIR-level replacement of the
    `TRITON_ENABLE_LLIR_SCHED` LLVM-IR scheduler (the latter lives on the
    matmul_4waves branch of ROCm/triton, not here). Walks `tt.FuncOp` /
    `scf.ForOp` and emits a remark counting the inner-loop `tt.dot` ops it
    found, but does not modify the IR. Subsequent phases will (1) split
    each candidate `tt.dot` along M then N down to MFMA-tile granularity,
    reusing the partition machinery from
    `nvidia/hopper/.../WSDataPartition.cpp` and the AMD shmem-subview
    helpers from `BlockPingpong.cpp::genLocalSlice`, then (2) reorder the
    resulting sub-dots and `ttg.local_load` ops with the 4-MFMA-per-GR /
    1-MFMA-per-LR recipe, inserting `triton_amdgpu.sched_barrier` markers
    that lower to `llvm.amdgcn.sched.barrier(0)` so the LLVM backend's
    misched can stay enabled.

    Opt-in behind `TRITON_ENABLE_TTGIR_SCHED=1`.
  }];

  let options =
      [Option<
           "mode", "mode", "std::string", /*default=*/"\"\"",
           "Explicit sub-mode that overrides env-var dispatch (so the same "
           "pass "
           "can be placed at multiple pipeline slots without colliding): "
           "''=env dispatch (default), 'early-lower', 'decompose', 'modulo'.">,
  ];

  let dependentDialects = ["mlir::triton::TritonDialect",
                           "mlir::triton::gpu::TritonGPUDialect",
                           "mlir::triton::amdgpu::TritonAMDGPUDialect",
                           "mlir::scf::SCFDialect",
                           "mlir::ROCDL::ROCDLDialect"];
}

def TritonAMDGPUSchedGroupBarrierScheduler
    : Pass<"tritonamdgpu-sched-group-barrier-scheduler", "mlir::ModuleOp"> {
  let summary = "Price TTGIR operations for AMD sched_group_barrier scheduling";

  let description = [{
    Runs at the end of the AMD TTGIR pipeline, after transformations that can
    change memory instruction classes or widths. The pass annotates relevant
    operations with their eventual AMD machine-instruction class and exact
    instruction count. It does not reorder TTGIR or emit LLVM IR.

    ConvertTritonAMDGPUToLLVM consumes the annotations immediately after
    ModuleMembarAnalysis, when the real LDS hazard regions are available, and
    materializes an anchor/cover sched_group_barrier program in each eligible
    region.
  }];

  let options =
      [Option<"mfmaPerDwordx4", "mfma-per-dwordx4", "unsigned", /*default=*/"4",
              "MFMA cover for a 128-bit VMEM read; narrower reads scale down.">,
       Option<"requiredRegionCount", "required-region-count", "unsigned",
              /*default=*/"0",
              "Schedule only blocks with this many Membar-delimited regions; "
              "zero accepts any region count.">,
  ];

  let dependentDialects = ["mlir::triton::TritonDialect",
                           "mlir::triton::gpu::TritonGPUDialect",
                           "mlir::triton::amdgpu::TritonAMDGPUDialect"];
}

def TritonAMDGPUIntraWavePipeline
    : Pass<"tritonamdgpu-intra-wave-pipeline", "mlir::ModuleOp"> {
  let summary =
      "Lower explicit TLX intra-wave regions to AMD scheduling groups";

  let description = [{
    Consumes either one unpaired mixed region or two adjacent regions with the
    same explicit pair emitted by
    tlx.warp_pipeline_stage(scope="intra_wave"). The source defines the
    complete memory/compute cover set; this pass validates or partitions the
    window, derives the machine-instruction counts represented by its TTGIR
    operations, and emits sched_group_barrier constraints. It does not split
    or phase-shift warp groups and does not add operations from outside the
    explicit regions.
  }];

  let dependentDialects = ["mlir::triton::TritonDialect",
                           "mlir::triton::gpu::TritonGPUDialect",
                           "mlir::triton::amdgpu::TritonAMDGPUDialect",
                           "mlir::ROCDL::ROCDLDialect"];
}

#endif
