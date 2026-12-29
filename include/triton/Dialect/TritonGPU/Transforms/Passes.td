#ifndef TRITONGPU_PASSES
#define TRITONGPU_PASSES

include "mlir/Pass/PassBase.td"

def TritonGPUOptimizeThreadRegions : Pass<"tritongpu-optimize-thread-regions", "mlir::ModuleOp"> {
  let summary = "Execute scalar protocols and their consumers on their owning threads";
  let dependentDialects = ["mlir::triton::gpu::TritonGPUDialect",
                           "mlir::triton::nvidia_gpu::TritonNvidiaGPUDialect",
                           "mlir::scf::SCFDialect", "mlir::arith::ArithDialect"];
}

def TritonGPUPipeline : Pass<"tritongpu-pipeline", "mlir::ModuleOp"> {
  let summary = "pipeline";

  let description = [{
    Applies software pipelining to loops in the module based on number of stages.
    This may convert some load into asynchronous loads, and multi-buffer the data.
  }];

  let dependentDialects = ["mlir::triton::gpu::TritonGPUDialect",
                           "mlir::triton::nvidia_gpu::TritonNvidiaGPUDialect",
                           "mlir::scf::SCFDialect",
                           "mlir::arith::ArithDialect"];

  let options = [
    Option<"numStages", "num-stages",
           "int32_t", /*default*/"3",
           "number of pipeline stages">,
    Option<"dumpIntermediateSteps", "dump-intermediate-steps",
           "bool", /*default*/"false",
           "Dump intermediate steps">,
    Option<"ptxVersion", "ptx-version",
           "int32_t", /*default*/"80",
           "PTX version">,
    Option<"useMetaNVWS", "use-meta-nvws", "bool", /*default*/"false",
           "pipeline the selected Meta-to-NVWS semaphore path">
  ];
}

def TritonGPUAssignLatencies : Pass<"tritongpu-assign-latencies", "mlir::ModuleOp"> {
  let summary = "assign latencies to interesting ops ahead of pipelining";

  let description = [{
    The `tritongpu-assign-latencies` pass assigns latencies to latency ops based
    on the number of stages.
  }];

  let options = [
    Option<"numStages", "num-stages", "int32_t", /*default*/"3",
           "number of pipeline stages">,
    Option<"useMetaWS", "use-meta-ws", "bool", /*default*/"false",
           "Which WS path to use">
  ];
}

def TritonGPUScheduleLoops : Pass<"tritongpu-schedule-loops", "mlir::ModuleOp"> {
  let summary = "software pipeline loop scheduling";

  let description = [{
    The `tritongpu-schedule-loops` pass performs scheduling for loop pipelining
    for loops with latency ops.
  }];

  let options = [
    Option<"numStages", "num-stages", "int32_t", /*default*/"3",
           "number of pipeline stages">,
    Option<"useMetaWS", "use-meta-ws", "bool", /*default*/"false",
           "Which WS path to use">
  ];
}

def TritonGPUHoistTMEMAlloc : Pass<"tritongpu-hoist-tmem-alloc", "mlir::ModuleOp"> {
  let summary = "Hoist TMEM allocations out of the loop. This is a preparation for the loop lowering.";

  let description = [{
    Hoist TMEM allocations out of the loop. Keep the values in the TMEM as much as possible.
  }];

  let dependentDialects = ["mlir::triton::gpu::TritonGPUDialect",
                           "mlir::triton::nvidia_gpu::TritonNvidiaGPUDialect",
                           "mlir::scf::SCFDialect",
                           "mlir::arith::ArithDialect"];
  let options = [
    Option<"postPipeline", "post-pipeline",
           "bool", /*default*/"false",
           "Hoist TMEM allocations out of if statements">
  ];
}

def TritonGPUTestPipelineLowerLoop : Pass<"tritongpu-test-pipeline-lower-loop", "mlir::ModuleOp"> {
  let summary = "test lowering a loop for software pipelining";

  let description = [{
    This is a test pass that tests `lowerLoop` method of `TritonGPUPipeline`.
  }];

  let dependentDialects = ["mlir::triton::gpu::TritonGPUDialect",
                           "mlir::triton::nvidia_gpu::TritonNvidiaGPUDialect",
                           "mlir::scf::SCFDialect",
                           "mlir::arith::ArithDialect"];
}

def TritonGPUFuseNestedLoops : Pass<"tritongpu-fuse-nested-loops", "mlir::ModuleOp"> {
  let summary = "fuse nested loops for pipelining";

  let description = [{
    The `tritongpu-fuse-nested-loops` pass will analyze loop nests in the module
    that need to be pipelined and fuse them into a single loop. This composes
    with the pipeliner to pipeline loop nests.
  }];

  let dependentDialects = [
    "mlir::triton::gpu::TritonGPUDialect",
    "mlir::arith::ArithDialect",
    "mlir::ub::UBDialect",
  ];
}

def TritonGPUAutomaticWarpSpecialization : Pass<"tritongpu-automatic-warp-specialization", "mlir::ModuleOp"> {
  let summary = "automatic warp specialization of loops";

  let description = [{
    The `tritongpu-automatic-warp-specialization` pass applies automatic
    warp specialization to eligible loops in the module. The pass will analyze
    the loops in the kernel and attempt to create a partition schedule, which
    if successful lowers the loop by duplicating it into `ttg.warp_specialize`
    partition regions.
  }];

  let dependentDialects = [
    "mlir::triton::gpu::TritonGPUDialect",
    "mlir::scf::SCFDialect",
    "mlir::arith::ArithDialect",
    "mlir::triton::nvidia_gpu::TritonNvidiaGPUDialect",
    "triton::nvws::NVWSDialect"
  ];

  let options = [
    Option<"numStages", "num-stages", "int32_t", /*default*/"3",
           "number of pipeline stages">,
    Option<"useSemaphores", "use-semaphores", "bool", /*default*/"false",
           "use NVWS semaphores instead of Aref synchronization">,
    Option<"useMetaPartitioner", "use-meta-partitioner", "bool",
           /*default*/"false",
           "use Meta planning with NVWS semaphore synchronization">,
    Option<"smemBudget", "smem-budget", "int32_t", /*default*/"0",
           "SMEM budget in bytes for Meta-to-NVWS memory planning">
  ];
}

def TritonGPUNormalizeWSWhileLoops : Pass<"tritongpu-normalize-ws-while-loops", "mlir::ModuleOp"> {
  let summary = "normalize while loops used by warp specialization";

  let description = [{
    For CLC `scf.while` operations, promotes `tt.warp_specialize` from one or
    more direct sibling `scf.for` operations to the enclosing loop. Then
    normalizes every `scf.while` nested in a warp-specialized loop to use
    matching state and result signatures.
  }];

  let dependentDialects = [
    "mlir::triton::TritonDialect",
    "mlir::triton::gpu::TritonGPUDialect",
    "mlir::triton::nvidia_gpu::TritonNvidiaGPUDialect",
    "mlir::scf::SCFDialect",
    "mlir::arith::ArithDialect"
  ];
}

def TritonGPUPartitionLoops : Pass<"tritongpu-partition-loops", "mlir::ModuleOp"> {
  let summary = "split scheduled loops into `ttg.warp_specialize`";

  let description = [{
    The `tritongpu-partition-loops` pass will analyze the loops in the module
    that have been scheduled for warp specialization and split them into
    `ttg.warp_specialize` partition regions. This requires no SSA dependencies
    between any of the partitions.
  }];

  let options = [
    Option<"useSemaphores", "use-semaphores", "bool", /*default*/"false",
           "preserve the semaphore pipeline's partition-local schedules">
  ];

  let dependentDialects = [
    "mlir::triton::gpu::TritonGPUDialect",
    "triton::nvws::NVWSDialect"
  ];
}

def TritonGPUOptimizePartitionWarps : Pass<"tritongpu-optimize-partition-warps", "mlir::ModuleOp"> {
  let summary = "optimize the number of warps assigned to partitions";

  let description = [{
    The `tritongpu-optimize-partition-warps` pass will analyze the partitions
    of `ttg.warp_specialize` ops and attempts to reduce the number of warps
    assigned to them and optimize the register usage of the partitions.
  }];
}

def TritonGPUPartitionScheduling : Pass<"tritongpu-partition-scheduling", "mlir::ModuleOp"> {
  let summary = "warp specialization partitioning pass";

  let description = [{
    The `tritongpu-partition-scheduling` analyzes the loads, MMAs, and other
    operations in a loop that is meant to be warp specialized and determines
    which partitions to assign to each operation.
  }];

  let options = [
    Option<"mergeEpilogueIntoComputation", "merge-epilogue-into-computation",
           "bool", /*default*/"false",
           "If true, merge epilogue stores into the computation partition "
           "instead of creating a separate epilogue partition">,
    Option<"useSemaphores", "use-semaphores", "bool", /*default*/"false",
           "allow regular load/store communication through NVWS semaphores">
  ];
}

def TritonGPULoadMMASpecialization : Pass<"tritongpu-load-mma-specialization", "mlir::ModuleOp"> {
  let summary = "load MMA specialization";

  let description = [{
    The `tritongpu-load-mma-specialization` pass looks for matmul loops in the
    module and attempts to create a partition schedule, separating async loads
    and async MMAs into separate partitions.
  }];

  let dependentDialects = ["mlir::triton::gpu::TritonGPUDialect",
                           "mlir::triton::nvidia_gpu::TritonNvidiaGPUDialect"];

  let options = [
    Option<"numStages", "num-stages", "int32_t", /*default*/"3",
           "number of pipeline stages">
  ];
}

def TritonGPUF32DotTC : Pass<"tritongpu-F32DotTC", "mlir::ModuleOp"> {
  let summary = "Emulate dot-product tensor core precision using TF32s or BF16s";

  let description = [{
      Generic pass to emulate/decompose f32 `DotOp` instructions.
    * Decompose fp32 `DotOp` instructions into 4 pointwise ops and 3 fp16 `DotOp`s
      to allow using TensorCores. See https://github.com/NVIDIA/cutlass/discussions/385.
    * Decompose fp32 `DotOp` instructions into BF16 operations.
      See https://arxiv.org/abs/1904.06376
  }];

  let dependentDialects = ["mlir::triton::gpu::TritonGPUDialect"];
  let options = [
    Option<"emuTF32", "emu-tf32",
           "bool", /*default*/"false",
           "whether to handle InputPrecision TF32xN for Nvidia GPUs">
  ];
}

def TritonGPUPrefetch : Pass<"tritongpu-prefetch", "mlir::ModuleOp"> {
  let summary = "prefetch";

  let description = [{
    This pass attempts to prefetch from shared memory the operands (A and B)
    of a `tt.dot`, when this operation is located in a loop.
    Decompose `DotOp` instructions in loops into several finer-grained `DotOp`
    that may have their operands constructed at the end of the previous
    iteration.
    Transformations are performed in five different places:
      1. The pass emits a prologue to the loop where the data for the first
         loop iteration are prefetched.
      2. The loop arguments are extended with the new prefetched values.
      3. The dotOp parameters is updated with the new args.
      4. The prefetch operations for the next iteration are added to the loop.
      5. The yieldOp is updated by adding the prefetched values for the next
         iteration.
  }];

  let dependentDialects = ["mlir::triton::gpu::TritonGPUDialect",
                           "mlir::scf::SCFDialect",
                           "mlir::arith::ArithDialect"];
}

def TritonGPUAccelerateMatmul : Pass<"tritongpu-accelerate-matmul", "mlir::ModuleOp"> {
  let summary = "accelerate matmul";

  let description = [{
    Optimize the input/output layout of `dot` instruction to make them compatible hardware accelerators
    (e.g., Nvidia tensor cores)
  }];

  let dependentDialects = ["mlir::triton::gpu::TritonGPUDialect",
                           "mlir::triton::nvidia_gpu::TritonNvidiaGPUDialect",
                           "mlir::triton::TritonDialect",
                           "mlir::math::MathDialect"];
}

def TritonGPUOptimizeDotOperands : Pass<"tritongpu-optimize-dot-operands", "mlir::ModuleOp"> {
  let summary = "fuse transpositions";

  let description = [{
    Re-arranged layouts of tensors used as matrix multiplication operands so as to promote the use of
    hardware-accelerated transpositions.
  }];

  let dependentDialects = ["mlir::triton::gpu::TritonGPUDialect",
                           "mlir::triton::nvidia_gpu::TritonNvidiaGPUDialect",
                           "mlir::triton::TritonDialect"];

  let options = [
    Option<"hoistLayoutConversion", "hoist-layout-conversion",
           "bool", /*default*/"true",
           "whether to move convert to dot operand earlier pass elementwise ops">
  ];
}

def TritonGPUCoalesce: Pass<"tritongpu-coalesce", "mlir::ModuleOp"> {
  let summary = "coalesce";

  let description = [{
    The pass analyses loads/stores with type `tensor<tt.ptr<>>` and replaces
    the layouts of these operations with
    coalesced layouts, i.e. cache friendly access patterns.
    Layout conversions are inserted before and after the load/store op
    to maintain consistency with the rest of the program.
  }];

  let dependentDialects = ["mlir::triton::gpu::TritonGPUDialect"];

  let options = [
    Option<"maxVecBits", "max-vec-bits", "unsigned", /*default*/"128",
           "Maximum vector width in bits for load/store coalescing">,
    Option<"sectorBytes", "sector-bytes", "unsigned", /*default*/"0",
           "Sector size in bytes for scalar coalescing (0 disables sector scoring)">
  ];
}


def TritonGPURemoveLayoutConversions : Pass<"tritongpu-remove-layout-conversions", "mlir::ModuleOp"> {
  let summary = "remove superfluous layout conversions";

  let description = [{
    The purpose of this pass is to rewrite the `ConvertLayoutOps` to reduce
    the number of operations and to prefer favorable layouts like
    `BlockedEncodingAttr` layout for "expensive" loads and stores
    (good for coalescing) and `NvidiaMmaEncodingAttr` otherwise
    (good for tensor ops).

    When `smemBudget` is nonzero, the pass additionally checks whether the
    chosen layout would produce a `convert_layout` whose scratch buffer
    causes total shared memory usage to exceed the budget. In that case it
    overrides the default heuristic and picks the layout that can be absorbed
    by a `local_load` or `local_store` without scratch.
  }];

  let dependentDialects = ["mlir::triton::gpu::TritonGPUDialect",
                           "mlir::triton::TritonDialect"];

  let options = [
    Option<"smemBudget", "smem-budget", "unsigned", /*default=*/"0",
           "When nonzero, override layout choices whose convert_layout "
           "scratch would push shared memory usage above this budget (bytes)">,
    Option<"disableRematSplitting", "disable-remat-splitting",
           "bool", /*default*/"false",
           "prevent rematerialization from splitting or duplicating "
           "convert-layout work">
  ];
}

def TritonGPUOptimizeThreadLocality : Pass<"tritongpu-optimize-thread-locality", "mlir::ModuleOp"> {
  let summary = "Reduce the cost of synchronization between threads in an SM";

  let description = [{
    The aim of this pass is to reduce cross-thread communication for certain
    operations, like reductions, reshapes, and gathers.

    For reduction operations, this pass attempts to adjust the reduction size
    (or layout) to avoid splitting the reduction operation between multiple
    threads. Currently, this pass only optimizes reduction yielded by loop to be
    thread-local until after the loop completes.

    For gathers, this pass will attempt to pick an optimized layout for gather
    operations in the module. This is determined based on the shapes of the
    gather operands as well as their existing layouts. The pass applies
    heuristics to determine when it is appropriate to assign specific layouts
    and trigger their respective codegen paths. For now, the pass only attempts
    to apply layouts that result in warp-synchronous gathers.
  }];

  let dependentDialects = ["mlir::triton::gpu::TritonGPUDialect",
                           "mlir::triton::TritonDialect"];
}

def TritonGPUOptimizeReductionLayout : Pass<"tritongpu-optimize-reduction-layout", "mlir::ModuleOp"> {
  let summary = "Pick a cheaper operand layout for inner_tree reductions";

  let description = [{
    An `inner_tree` reduction is layout-invariant by construction, so its operand
    data layout is a free performance knob. This pass rewrites the operand of such
    reduces to a layout with `warpsPerCTA[axis] = 1` (warps moved onto a kept
    dimension), which deletes the cross-warp shared-memory reduction stage. The
    reduction op, axis, extent and ordering are never changed, so the numeric
    result is bit-identical. Scope: within-CTA blocked-layout reductions.
  }];

  let options = [
    Option<"strategy", "strategy", "std::string", /*default=*/"\"ideal\"",
           "Relayout strategy: \"ideal\" builds the warp-synchronous reduce "
           "layout; \"off\" disables the rewrite (no-op).">,
    Option<"minUnderparallel", "min-underparallel", "int", /*default=*/"8",
           "Only relayout when the reduce axis is under-parallelized across the "
           "warp: axisExtent >= threadsPerWarp[axis] * this.">,
    Option<"maxElemsPerThread", "max-elems-per-thread", "int", /*default=*/"256",
           "Register-pressure cap: skip when tileElems/(warpSize*num_warps) "
           "exceeds this (the reduce-friendly layout carries the axis per thread).">
  ];

  let dependentDialects = ["mlir::triton::gpu::TritonGPUDialect",
                           "mlir::triton::TritonDialect"];
}

def TritonGPUReorderInstructions: Pass<"tritongpu-reorder-instructions", "mlir::ModuleOp"> {
  let summary = "Reorder instructions";

  let description = "This pass reorder instructions so as to (1) decrease register pressure (e.g., by moving "
                    "conversions from shared memory before their first use) and (2) promote LLVM instruction "
                    "order more friendly to `ptxas`.";

  let dependentDialects = ["mlir::triton::gpu::TritonGPUDialect",
                           "mlir::triton::TritonDialect"];
}

def TritonGPUReduceDataDuplication: Pass<"tritongpu-reduce-data-duplication", "mlir::ModuleOp"> {
  let summary = "Reduce data duplication in register by decomposing convert[distributed -> dotOperand] "
                "into convert[distributed -> shared -> dotOperand]";

  let description = "Decomposing conversions this way makes it possible to use CSE and reuse #shared tensors";

  let dependentDialects = ["mlir::triton::gpu::TritonGPUDialect",
                           "mlir::triton::TritonDialect"];
}

def TritonGPUCombineTensorSelectAndIf: Pass<"tritongpu-combine-tensor-select-and-if", "mlir::ModuleOp"> {
  let summary = "Combine tensor select and if";

  let description = "For select instruction that uses the same condition as the if instruction in the same block "
                    "this pass combines the select into the if instruction, making the select operands returned by the "
                    "then/else yields.";

  let dependentDialects = ["mlir::triton::gpu::TritonGPUDialect",
                           "mlir::triton::TritonDialect"];
}

def TritonGPUOptimizeAccumulatorInit: Pass<"tritongpu-optimize-accumulator-init", "mlir::ModuleOp"> {
  let summary = "Replace accumulator zero-initialization with the flag indicating first use of the accumulator";

  let description = "For the dot operations that support accumulator-use flag this pass replaces the zero-initialization "
                    "of the accumulator with the flag indicating the first use of the accumulator.";

  let dependentDialects = ["mlir::triton::gpu::TritonGPUDialect",
                           "mlir::triton::TritonDialect"];
}

def TritonGPUCoalesceAsyncCopy: Pass<"tritongpu-coalesce-async-copy", "mlir::ModuleOp"> {
  let summary = "Improve coalescing for async global to local copies";

  let description = "For AsyncCopyGlobalToLocal ops where the shared encoding's vec is less than "
                    "the blocked encoding's sizePerThread, this pass improves coalescing by clipping the "
                    "sizePerThread value";

  let dependentDialects = ["mlir::triton::gpu::TritonGPUDialect",
                           "mlir::triton::TritonDialect"];
}

#endif
