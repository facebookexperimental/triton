// Copyright (c) 2023 NVIDIA Corporation & Affiliates. All rights reserved.
//
// Permission is hereby granted, free of charge, to any person obtaining
// a copy of this software and associated documentation files
// (the "Software"), to deal in the Software without restriction,
// including without limitation the rights to use, copy, modify, merge,
// publish, distribute, sublicense, and/or sell copies of the Software,
// and to permit persons to whom the Software is furnished to do so,
// subject to the following conditions:
//
// The above copyright notice and this permission notice shall be
// included in all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
// EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
// MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
// IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY
// CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,
// TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE
// SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

#ifndef TRITONNVIDIAGPU_PASSES
#define TRITONNVIDIAGPU_PASSES

include "mlir/Pass/PassBase.td"

def TritonNvidiaGPUAssignCGALayoutsPass : Pass<"triton-nvidia-gpu-assign-cga-layouts", "mlir::ModuleOp"> {
  let summary = "Assign CGA layouts";

  let description = [{
    This pass computes and assigns optimized CGA layouts to anchor ops such as DotOp and ReduceOp
    operations.
  }];

  let dependentDialects = [
    "mlir::triton::gpu::TritonGPUDialect",
    "mlir::triton::nvidia_gpu::TritonNvidiaGPUDialect"
  ];
}

def TritonNvidiaGPUToCLCPass : Pass<"triton-nvidia-gpu-to-clc", "mlir::ModuleOp"> {
  let summary = "convert a Triton tile kernel to use Cluster Launch Control";

  let description = [{
    Wraps the root function of a kernel in the abstract Triton CLC scheduling
    protocol and replaces logical program-ID reads with CLC generated values.
  }];

  let dependentDialects = [
    "mlir::arith::ArithDialect",
    "mlir::scf::SCFDialect",
    "mlir::triton::TritonDialect",
    "mlir::triton::gpu::TritonGPUDialect",
    "mlir::triton::nvidia_gpu::TritonNvidiaGPUDialect"
  ];
}

def TritonNvidiaGPULowerCLCPass : Pass<"triton-nvidia-gpu-lower-clc", "mlir::ModuleOp"> {
  let summary = "materialize abstract Triton CLC operations";

  let description = [{
    Lowers the abstract Cluster Launch Control response and its local-allocation
    staging marker to the NVIDIA shared-memory response, mbarrier, and physical
    CLC operations. The pass also threads the mbarrier phase through the
    enclosing scf.while and retargets the existing raw response load.
  }];

  let dependentDialects = [
    "mlir::arith::ArithDialect",
    "mlir::scf::SCFDialect",
    "mlir::triton::TritonDialect",
    "mlir::triton::gpu::TritonGPUDialect",
    "mlir::triton::nvidia_gpu::TritonNvidiaGPUDialect"
  ];
}

def TritonNvidiaGPUOptimizeCTALocalityPass : Pass<"triton-nvidia-gpu-optimize-cta-locality", "mlir::ModuleOp"> {
  let summary = "Optimize CTA locality";

  let description = [{
    This pass removes cross-CTA layout conversions by making their source and destination the same CGA layout.
  }];

  let dependentDialects = [
    "mlir::triton::gpu::TritonGPUDialect",
    "mlir::triton::nvidia_gpu::TritonNvidiaGPUDialect"
  ];
}

def TritonGPUFenceInsertion : Pass<"triton-nvidia-gpu-fence-insertion", "mlir::ModuleOp"> {
  let summary = "Insert fences across generic and async proxy.";

  let description = [{
    This pass is to insert memory fences to ensure that memory operations are
    properly ordered across generic and async operations.
    This pass inserts fences at optimized location.
    There is a pass later to handle all the functional requirements
  }];

  let dependentDialects = [
    "mlir::triton::gpu::TritonGPUDialect",
    "mlir::triton::nvidia_gpu::TritonNvidiaGPUDialect"
  ];

  let options = [
    Option<"computeCapability", "compute-capability",
           "int32_t", /*default*/"90",
           "device compute capability">
  ];
}

def TritonGPUProxyFenceInsertion : Pass<"triton-nvidia-gpu-proxy-fence-insertion", "mlir::ModuleOp"> {
  let summary = "Insert fences across generic and async proxy";

  let description = [{
    Insert shared-memory fences between generic and asynchronous proxy
    operations using fine-grained physical buffer-region alias analysis.
  }];

  let dependentDialects = [
    "mlir::triton::gpu::TritonGPUDialect",
    "mlir::triton::nvidia_gpu::TritonNvidiaGPUDialect"
  ];

  let options = [
    Option<"computeCapability", "compute-capability",
           "int32_t", /*default*/"90",
           "device compute capability">
  ];
}

def TritonNvidiaGPUFuseTMEMLoadReducePass : Pass<"triton-nvidia-tmem-load-reduce", "mlir::ModuleOp"> {
  let summary = "Fuse tmem_load and reduce";

  let description = [{
    Fuse ttng.tmem_load followed by a row reduction into ttng.tmem_load with a
    reduction op, to generate tcgen05.ld.red.
  }];

  let dependentDialects = ["mlir::triton::gpu::TritonGPUDialect",
                           "mlir::triton::nvidia_gpu::TritonNvidiaGPUDialect",
                           "mlir::triton::TritonDialect"];
}

def TritonNvidiaGPUHoistMBarrierLifecyclePass : Pass<"triton-nvidia-gpu-hoist-mbarrier-lifecycle", "mlir::ModuleOp"> {
  let summary = "Hoist cross-CTA mbarrier lifecycles to function scope";

  let description = [{
    This pass moves cross-CTA mbarrier initialization to the beginning of the
    function and invalidation to function exits so cluster-visible mbarrier init
    fences can be inserted outside loops.
  }];

  let dependentDialects = [
    "mlir::arith::ArithDialect",
    "mlir::scf::SCFDialect",
    "mlir::triton::gpu::TritonGPUDialect",
    "mlir::triton::nvidia_gpu::TritonNvidiaGPUDialect"
  ];

  let options = [
    Option<"computeCapability", "compute-capability",
           "int32_t", /*default*/"90",
           "device compute capability">
  ];
}

def TritonNvidiaGPUOptimizeMBarrierArrivalsPass : Pass<"triton-nvidia-gpu-optimize-mbarrier-arrivals", "mlir::ModuleOp"> {
  let summary = "Finalize distributed mbarrier arrivals after synchronization";

  let description = [{
    Analyze the completed shared-memory and tensor-memory synchronization to
    remove redundant warp and CTA barriers and clear unnecessary per-warp
    flags, then scale closed barrier groups once.
    Run after both synchronization passes and before sanitizer insertion.
  }];

  let dependentDialects = [
    "mlir::triton::gpu::TritonGPUDialect",
    "mlir::triton::nvidia_gpu::TritonNvidiaGPUDialect"
  ];

  let options = [
    Option<"preserveCTABarriers", "preserve-cta-barriers", "bool", "false",
           "Keep CTA barriers visible to concurrency instrumentation">
  ];
}

def TritonNvidiaGPUTMemBarrierInsertionPass : Pass<"triton-nvidia-gpu-tmem-barrier-insertion", "mlir::ModuleOp"> {
  let summary = "Insert barriers to order tensor-memory reuse";

  let description = [{
    This pass inserts CTA barriers between tensor-memory accesses that reuse
    aliasing physical tensor-memory storage and require ordering across logical
    allocation lifetimes.
  }];

  let dependentDialects = [
    "mlir::triton::gpu::TritonGPUDialect",
    "mlir::triton::nvidia_gpu::TritonNvidiaGPUDialect"
  ];
}

def TritonNvidiaGPUClusterBarrierMbarAllocatorPass : Pass<"triton-nvidia-gpu-cluster-barrier-mbar-allocator", "mlir::ModuleOp"> {
  let summary = "Allocate mbarriers for warp-specialized cluster barriers";

  let dependentDialects = [
    "mlir::triton::gpu::TritonGPUDialect",
    "mlir::triton::nvidia_gpu::TritonNvidiaGPUDialect"
  ];
}

def TritonNvidiaGPUTMALoweringPass : Pass<"triton-nvidia-tma-lowering", "mlir::ModuleOp"> {
  let summary = "lower to TMA load/store operations";

  let description = [{
    Lower Triton descriptor load to TMA load/store operations in TritonNvidiaGPUDialect.
  }];

  let dependentDialects = [
    "mlir::triton::nvidia_gpu::TritonNvidiaGPUDialect"
  ];
}

def TritonNvidiaGPUTMAMulticastPass : Pass<"triton-nvidia-plan-tma-multicast", "mlir::ModuleOp"> {
  let summary = "Plan compiler-selected TMA multicast groups";
  let description = [{
    Annotates eligible descriptor loads with cluster axes across which their
    source tile is statically invariant.
  }];
}

def TritonNvidiaGPUTMAStoreBufferReusePass
    : Pass<"triton-nvidia-tma-store-buffer-reuse", "mlir::ModuleOp"> {
  let summary = "Reuse SMEM buffers across sequential TMA stores";
  let description = [{
    After TMA lowering, sequential descriptor stores each allocate their own
    shared memory buffer. When a tma_store_wait with pendings=0 guarantees
    the buffer is safe to reuse, this pass merges compatible allocations
    into a single mutable buffer with local_store writes.
  }];
  let dependentDialects = [
    "mlir::triton::nvidia_gpu::TritonNvidiaGPUDialect",
    "mlir::triton::gpu::TritonGPUDialect"
  ];
}

def TritonTensorMemoryAllocationPass : Pass<"triton-tensor-memory-allocation", "mlir::ModuleOp"> {
  let summary = "Assign tensor memory allocation";

  let description = [{
    Decide on tensor memory allocation and assign attributes to each allocation.
  }];

  let dependentDialects = [
    "mlir::triton::nvidia_gpu::TritonNvidiaGPUDialect"
  ];
}

def TritonNvidiaGPUMMALoweringPass : Pass<"triton-nvidia-mma-lowering", "mlir::ModuleOp"> {
  let summary = "lower mma operations if needed";

  let description = [{
    Lower MMA ops to prepare for conversion to LLVM.
  }];

  let dependentDialects = [
    "mlir::triton::nvidia_gpu::TritonNvidiaGPUDialect"
  ];
}

def TritonNvidiaGPUPromoteLHSToTMemPass : Pass<"tritongpu-promote-lhs-to-tmem", "mlir::ModuleOp"> {
  let summary = "Promote LHS operand of MMAv5 op to Tensor Memory";

  let description = [{
    Promote LHS operand of MMAv5 op to Tensor Memory.
  }];

  let dependentDialects = ["mlir::triton::gpu::TritonGPUDialect",
                           "mlir::triton::nvidia_gpu::TritonNvidiaGPUDialect",
                           "mlir::triton::TritonDialect"];
}

def TritonNvidiaGPUOptimizeDescriptorEncodingPass : Pass<"triton-nvidia-optimize-descriptor-encoding", "mlir::ModuleOp"> {
  let summary = "Set encodings on tensor descriptor types";

  let description = [{
    Set shared memory encoding on tensor descriptors, which decides the swizzling mode and message size of the tma descriptor.
  }];

  let dependentDialects = ["mlir::triton::gpu::TritonGPUDialect",
                           "mlir::triton::nvidia_gpu::TritonNvidiaGPUDialect",
                           "mlir::triton::TritonDialect"];
}

def TritonNvidiaGPUOptimizeTMemLayoutsPass : Pass<"triton-nvidia-optimize-tmem-layouts", "mlir::ModuleOp"> {
  let summary = "Optimize TMEM layouts.";

  let description = [{
    Optimize TMEM layouts by selecting a layouts to enable better subtiling,
    reduction performance, etc.
  }];

  let dependentDialects = ["mlir::triton::gpu::TritonGPUDialect",
                           "mlir::triton::nvidia_gpu::TritonNvidiaGPUDialect",
                           "mlir::triton::TritonDialect"];
}

def TritonNvidiaGPUInterleaveTMemPass : Pass<"triton-nvidia-interleave-tmem", "mlir::ModuleOp"> {
  let summary = "Interleave TMEM loads/stores.";

  let description = [{
    The `triton-nvidia-interleave-tmem` pass attempts to sink TMEM loads and
    hoist TMEM stores, and potentially interleave them, to reduce register
    pressure.
  }];
}

def TritonNvidiaGPUUnifyWSBarrierLocationsPass : Pass<"triton-nvidia-unify-ws-barrier-locations", "mlir::ModuleOp"> {
  let summary = "Co-locate related AutoWS waits around cheap load preparation.";

  let description = [{
    The `triton-nvidia-unify-ws-barrier-locations` pass raises a later
    AutoWS-generated wait next to an earlier wait when they guard a TMA load
    and a TMEM load feeding the same consumer, and only cheap preparation work
    separates them.
  }];

  let dependentDialects = ["mlir::triton::gpu::TritonGPUDialect",
                           "mlir::triton::nvidia_gpu::TritonNvidiaGPUDialect",
                           "mlir::triton::TritonDialect",
                           "mlir::arith::ArithDialect"];
}

def TritonNvidiaGPUTestGenerateSubtiledRegionPass
    : Pass<"triton-nvidia-gpu-test-generate-subtiled-region", "mlir::ModuleOp"> {
  let summary = "Test pass: generate subtiled_region ops from split patterns";

  let description = [{
    This pass finds the GEMM epilogue subtiling pattern:
      tmem_load -> reshape -> trans{[0,2,1]} -> split
    followed by per-tile code (truncf, convert_layout, TMA store), and wraps
    it in a `ttng.subtiled_region` op.

    The pass runs after the memory planner and before code partition in the WS
    pipeline. It captures the setup chain (tmem_load through split) in the
    setup region and the per-tile code in the tile region body.
  }];

  let dependentDialects = [
    "mlir::triton::nvidia_gpu::TritonNvidiaGPUDialect",
    "mlir::arith::ArithDialect"
  ];
}



def TritonNvidiaGPUMMACollectorReusePass : Pass<"triton-nvidia-mma-collector-reuse", "mlir::ModuleOp"> {
  let summary = "Share operand A or B across adjacent tcgen05 MMAs via the collector buffer";

  let description = [{
    Adjacent async tcgen05 MMAs that read the same shared-memory A operand
    (e.g. one A tile against several N pieces of B) are re-issued one K slice
    at a time with the MMAs inner, and tagged with `.collector::a::fill/use/
    lastuse`, so the TensorCore can read each A slice from shared memory once.
    On targets with B reuse (SM107), adjacent M=128 MMAs that share B instead
    (e.g. several M pieces of A against one B tile) are re-issued the same way
    and tagged with `.collector::b::*`. A sharing is preferred when both apply.
    Accumulation order per accumulator is unchanged.
  }];

  let dependentDialects = ["mlir::triton::gpu::TritonGPUDialect",
                           "mlir::triton::nvidia_gpu::TritonNvidiaGPUDialect",
                           "mlir::arith::ArithDialect"];
}

def TritonNvidiaGPURemoveTMEMTokensPass : Pass<"triton-nvidia-gpu-remove-tmem-tokens", "mlir::ModuleOp"> {
  let summary = "remove TMEM tokens";

  let description = [{
    The `triton-nvidia-gpu-remove-tmem-tokens` pass removes TMEM memory
    dependency tokens from the IR, after they are no longer needed.
  }];
}

def TritonNvidiaGPUPruneUnusedBarriersPass
    : Pass<"triton-nvidia-gpu-prune-unused-barriers", "mlir::ModuleOp"> {
  let summary = "Prune barriers with no wait uses after warp specialization";

  let description = [{
    After warp specialization materializes barriers for producer-consumer
    communication channels, some barriers may have no corresponding wait ops.
    This pass finds and removes such unused barriers and their associated
    init/arrive/expect/commit ops.
  }];

  let dependentDialects = [
    "mlir::triton::gpu::TritonGPUDialect",
    "mlir::triton::nvidia_gpu::TritonNvidiaGPUDialect"
  ];
}

def TritonNvidiaGPUPromoteMBarrierToNamedBarrierPass
    : Pass<"triton-nvidia-gpu-promote-mbarrier-to-named-barrier", "mlir::ModuleOp"> {
  let summary = "Promote eligible Triton mbarriers or report TLX barrier hotspots";

  let description = [{
    The default pass promotes eligible compiler-generated Triton mbarriers to
    named barriers. It skips modules marked triton.skip_generic_pipeline by
    TLX fixup. Promotion is opt-in with TRITON_PROMOTE_MBAR_TO_NAMED_BARRIER.

    With report-likely-barrier-perf-locations, the pass instead emits remarks
    at looped mbarrier and named-barrier waits in TLX-marked modules. This
    report-only mode never rewrites IR, allocates named-barrier IDs, or claims
    that replacing a wait is safe: mbarriers can track async memory completion
    and repeated phase observations, unlike named-barrier rendezvous. The
    NVIDIA pipeline enables it independently with TRITON_REPORT_BARRIER_HOTSPOTS.
  }];

  let options = [
    Option<"reportLikelyBarrierPerfLocations",
           "report-likely-barrier-perf-locations", "bool", "false",
           "Report looped TLX barrier waits without promoting them">
  ];

  let dependentDialects = [
    "mlir::arith::ArithDialect",
    "mlir::triton::gpu::TritonGPUDialect",
    "mlir::triton::nvidia_gpu::TritonNvidiaGPUDialect"
  ];
}

def TritonNvidiaGPUVerifyNamedBarrierCountsPass
    : Pass<"triton-nvidia-gpu-verify-named-barrier-counts", "mlir::ModuleOp"> {
  let summary = "Verify compiler-allocated named barrier participant counts";

  let description = [{
    Recomputes the expected participant count of every compiler-allocated
    named barrier from its arrive/wait use sites and the current task sizes,
    failing compilation on mismatch. Catches counts baked before partition
    warp sizes were final, which would otherwise deadlock at `bar.sync`.
    User-allocated barriers and dynamically selected handles are skipped.
  }];

  let dependentDialects = [
    "mlir::arith::ArithDialect",
    "mlir::triton::gpu::TritonGPUDialect",
    "mlir::triton::nvidia_gpu::TritonNvidiaGPUDialect"
  ];
}

def TritonNvidiaGPUCheckMatmulTwoCTAPass : Pass<"triton-nvidia-check-matmul-two-cta", "mlir::ModuleOp"> {
  let summary = "Verify legal and consistent two_ctas usage across matmuls";

  let description = [{
    Inspect all matmul operations and ensure they agree on the `two_ctas`
    setting. Propagate the chosen value to the module so later lowering steps
    can access it. Compilation fails if mixed configurations are detected, or if
    one 2-CTA `tt.dot` consumes a value derived from another 2-CTA `tt.dot`
    unless dependent chains are explicitly enabled.
  }];

  let options = [
    Option<"allowDependentChains", "allow-dependent-chains", "bool",
           /*default=*/"false",
           "Allow dependent 2-CTA matmul chains. This is an implementation "
           "gate for kernels whose later 2-CTA distribution passes make the "
           "dependent operands legal.">
  ];
}

def TritonNvidiaGPUCLCSplitPass : Pass<"triton-nvidia-gpu-clc-split", "mlir::ModuleOp"> {
  let summary = "Split ttng.clc_advance into the token form (clc_try_cancel_async + clc_read)";

  let description = [{
    Stage 1 of the CLC tile-scheduler lowering. Rewrites each `ttng.clc_advance`
    into `ttng.clc_try_cancel_async` (async issue -> !ttg.async.token) followed by
    `ttng.clc_read` (await the token -> decoded tile). No mbarrier/buffer is
    introduced; the token models the async dependency.
  }];

  let dependentDialects = [
    "mlir::triton::gpu::TritonGPUDialect",
    "mlir::triton::nvidia_gpu::TritonNvidiaGPUDialect"
  ];
}

def TritonNvidiaGPUCLCHoistPass : Pass<"triton-nvidia-gpu-clc-hoist", "mlir::ModuleOp"> {
  let summary = "Hoist ttng.clc_try_cancel_async to overlap CLC latency with compute";

  let description = [{
    Stage 2 of the CLC tile-scheduler lowering. Promotes each
    `ttng.clc_try_cancel_async` to the top of its block so the CLC round-trip
    overlaps the tile's compute before the paired `ttng.clc_read`.
  }];

  let dependentDialects = [
    "mlir::triton::nvidia_gpu::TritonNvidiaGPUDialect"
  ];
}

def TritonNvidiaGPUCLCMaterializePass : Pass<"triton-nvidia-gpu-clc-materialize", "mlir::ModuleOp"> {
  let summary = "Materialize the CLC token form into response and reuse barriers";

  let description = [{
    Stage 4 of the CLC tile-scheduler lowering. Materializes each
    `clc_try_cancel_async` / `clc_read` pair into a response buffer + completion
    mbarrier. Explicit clusters also get an empty-barrier rendezvous that
    prevents reuse until every CTA consumes the multicast. The issue becomes
    `barrier_expect` + `clc_try_cancel`, and the read
    becomes `wait_barrier` + `clc_load_result` + `clc_is_canceled` /
    `clc_get_program_id`, with a loop-carried, per-iteration-toggled phase.
    Supports single-CTA and explicit ctas_per_cga program-id semantics;
    Triton's num-ctas > 1 program-id model is rejected.
  }];

  let dependentDialects = [
    "mlir::triton::gpu::TritonGPUDialect",
    "mlir::triton::nvidia_gpu::TritonNvidiaGPUDialect",
    "mlir::triton::nvgpu::NVGPUDialect",
    "mlir::arith::ArithDialect",
    "mlir::scf::SCFDialect"
  ];
}

def TritonNvidiaGPUPromoteLoadToTMAPass : Pass<"triton-nvidia-promote-load-to-tma", "mlir::ModuleOp"> {
  let summary = "Auto-promote eligible tt.load to a real TMA descriptor_load";

  let description = [{
    Analyze pointer-arithmetic patterns in tt.load operations. When a masked,
    block-structured load is TMA-eligible (contiguous innermost dimension, rank
    1-5, supported element type, >= 16 byte inner dim, zero OOB fill), rewrite it
    into the explicit-TMA form -- tt.make_tensor_descriptor + tt.descriptor_load
    -- so the standard nvidia TMA lowering turns it into an asynchronous TMA copy
    on sm_90+. Non-eligible loads are left unchanged.
  }];

  let dependentDialects = [
    "mlir::triton::TritonDialect",
    "mlir::triton::nvidia_gpu::TritonNvidiaGPUDialect",
    "mlir::arith::ArithDialect"
  ];

  let options = [
    Option<"deviceMode", "device-mode", "bool", /*default=*/"false",
           "Emit device-side tt.make_tensor_descriptor + descriptor_load/store "
           "instead of host-side TMA recipes.">
  ];
}

#endif
