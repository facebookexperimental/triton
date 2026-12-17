#include "lib/Dialect/TritonGPU/Transforms/WarpSpecialization/PartitionAttrs.h"
#include "mlir/Analysis/SliceWalk.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/Passes.h"
#include "nvidia/hopper/include/Transforms/Passes.h"
#include "nvidia/hopper/lib/Transforms/WarpSpecialization/CodePartitionUtility.h"
#include "nvidia/hopper/lib/Transforms/WarpSpecialization/WarpSpecializationPipeline.h"
#include "nvidia/include/Dialect/NVGPU/IR/Dialect.h"
#include "nvidia/include/Dialect/NVWS/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/Transforms/Partition.h"
#include "triton/Dialect/TritonGPU/Transforms/Passes.h"
#include "triton/Dialect/TritonGPU/Transforms/PipeliningUtility.h"
#include "triton/Dialect/TritonGPU/Transforms/Schedule.h"
#include "triton/Dialect/TritonGPU/Transforms/Utility.h"
#include "triton/Dialect/TritonNvidiaGPU/IR/Dialect.h"
#include "triton/Dialect/TritonNvidiaGPU/Transforms/Passes.h"
#include "triton/Tools/Sys/Dump.h"
#include "llvm/Support/LogicalResult.h"

#define DEBUG_TYPE "nvgpu-warp-specialization"
#define DBGS() (llvm::dbgs() << "[" DEBUG_TYPE "]: ")
#define LDBG(X) LLVM_DEBUG(DBGS() << X << "\n")

namespace mlir {

// A GPU is Blackwell-class (sm_100+) when its major compute capability is >= 10
// (capability is encoded as major*10 + minor, e.g. 90 for Hopper, 100 for
// Blackwell).
static bool capabilityIsBlackwell(int capability) {
  return capability / 10 > 9;
}

// Warp-group split for warp specialization: one producer (load) group plus N
// consumer (compute) groups. Blackwell needs fewer groups than Hopper because
// its MMA is issued by a single warp.
static constexpr unsigned kNumWarpGroupsBlackwell = 2;
static constexpr unsigned kNumWarpGroupsHopper = 3;

// Helper to get printing flags with location info enabled
static OpPrintingFlags getOpPrintingFlagsWithLoc() {
  OpPrintingFlags flags;
  flags.enableDebugInfo();
  flags.printNameLocAsPrefix(true);
  return flags;
}

// Returns an MMAv5 accumulator user nested in a region of the MMA's scf.for
// (e.g. a flattened loop's epilogue tmem_load in an scf.if), or null.
// handleOperandD treats every non-direct-child user as coming after the loop.
static Operation *findNestedOperandDUser(triton::FuncOp funcOp) {
  namespace ttng = triton::nvidia_gpu;
  Operation *nestedUser = nullptr;
  funcOp.walk([&](ttng::MMAv5OpInterface mmaOp) {
    auto allocOp = mmaOp.getAccumulator().getDefiningOp<ttng::TMEMAllocOp>();
    auto forOp = mmaOp->getParentOfType<scf::ForOp>();
    if (!allocOp || !forOp)
      return WalkResult::advance();
    for (Operation *user : allocOp.getResult().getUsers()) {
      if (user->getParentOp() != forOp && forOp->isProperAncestor(user)) {
        nestedUser = user;
        return WalkResult::interrupt();
      }
    }
    return WalkResult::advance();
  });
  return nestedUser;
}

static Operation *findForOrWhileScope(Operation *op) {
  while (op && !isa<scf::ForOp, scf::WhileOp>(op))
    op = op->getParentOp();
  return op;
}

static Operation *requestedLoop(Operation *op) {
  for (auto *loop = findForOrWhileScope(op); loop;
       loop = findForOrWhileScope(loop->getParentOp()))
    if (loop->hasAttr(triton::kWarpSpecializeAttrName) ||
        triton::gpu::hasWarpSpecializeTag(loop))
      return loop;
  return nullptr;
}

static std::pair<bool, bool>
classifyWgmmaStaging(triton::nvidia_gpu::WarpGroupDotOp dot, Operation *scope) {
  namespace tt = triton;
  namespace ttg = triton::gpu;
  SmallVector<Value> pending;
  // Only initialized staging is visible before shared-memory rewriting.
  auto addInitializer = [&](Value memdesc) {
    if (auto alloc = getMemDescRoot(memdesc).getDefiningOp<ttg::LocalAllocOp>();
        alloc && alloc.getSrc())
      pending.push_back(alloc.getSrc());
  };
  if (isa<ttg::MemDescType>(dot.getA().getType()))
    addInitializer(dot.getA());
  addInitializer(dot.getB());
  DenseSet<Value> visited;
  bool pointer = false;
  while (!pending.empty()) {
    Value value = pending.pop_back_val();
    if (!scope->isAncestor(value.getParentBlock()->getParentOp()) ||
        !visited.insert(value).second)
      continue;
    auto *def = value.getDefiningOp();
    if (!def || isa<scf::IfOp, LoopLikeOpInterface>(def))
      if (auto inputs = getControlFlowPredecessors(value))
        llvm::append_range(pending, *inputs);
    if (!def)
      continue;
    // A descriptor feeding this dot exempts known-good mixed QK staging.
    if (isa<tt::DescriptorLoadOp, tt::DescriptorGatherOp>(def))
      return {pointer, true};
    pointer |= isa<tt::LoadOp>(def);
    if (auto load = dyn_cast<ttg::LocalLoadOp>(def))
      addInitializer(load.getSrc());
    if (isa<ttg::ConvertLayoutOp, tt::BroadcastOp, tt::ExpandDimsOp, tt::JoinOp,
            tt::SplitOp, tt::TransOp, tt::ReshapeOp>(def) ||
        def->hasTrait<OpTrait::Elementwise>())
      for (Value input : def->getOperands())
        if (isa<RankedTensorType>(input.getType()))
          pending.push_back(input);
  }
  return {pointer, false};
}

static bool reachesWgmma(Operation *scope, Value result, ValueRange roots) {
  SmallVector<Value> pending(roots.begin(), roots.end());
  DenseSet<Value> visited;
  while (!pending.empty()) {
    Value value = pending.pop_back_val();
    if (!scope->isAncestor(value.getParentBlock()->getParentOp()) ||
        !visited.insert(value).second)
      continue;
    if (value == result)
      return true;
    if (auto inputs = getControlFlowPredecessors(value))
      llvm::append_range(pending, *inputs);
    if (auto *def = value.getDefiningOp();
        def && !isa<LoopLikeOpInterface>(def))
      llvm::append_range(pending, def->getOperands());
  }
  return false;
}

/// Find the requested Hopper loop whose pointer-staged dot requires fallback.
static std::pair<Operation *, StringRef>
findPointerStagedWgmmaLoop(triton::FuncOp funcOp) {
  DenseSet<Operation *> descriptorScopes;
  SmallVector<triton::nvidia_gpu::WarpGroupDotOp> dots;
  SmallVector<Operation *> pointerScopes;
  funcOp.walk(
      [&](triton::nvidia_gpu::WarpGroupDotOp dot) { dots.push_back(dot); });
  for (auto dot : dots) {
    auto *scope = requestedLoop(dot);
    if (!scope)
      continue;
    auto [pointer, descriptor] = classifyWgmmaStaging(dot, scope);
    if (descriptor)
      descriptorScopes.insert(scope);
    if (descriptor || !pointer)
      continue;
    SmallVector<Value> roots{dot.getA(), dot.getB()};
    for (auto consumer : dots)
      if (consumer != dot && scope->isProperAncestor(consumer))
        llvm::append_range(roots, consumer->getOperands());
    if (reachesWgmma(scope, dot.getResult(), roots))
      return {scope, "a pointer-staged dot feeds a WGMMA operand"};
    roots.clear();
    auto seed = [&](Value value) {
      while (auto cvt = value.getDefiningOp<triton::gpu::ConvertLayoutOp>())
        value = cvt.getSrc();
      if (auto *def = value.getDefiningOp();
          def && !isa<triton::nvidia_gpu::WarpGroupDotOp>(def))
        roots.push_back(value);
    };
    for (auto *loop = findForOrWhileScope(dot); loop && scope->isAncestor(loop);
         loop = findForOrWhileScope(loop->getParentOp())) {
      llvm::for_each(getLoopYieldedValues(cast<LoopLikeOpInterface>(loop)),
                     seed);
      if (auto whileOp = dyn_cast<scf::WhileOp>(loop))
        llvm::for_each(whileOp.getConditionOp().getArgs(), seed);
    }
    if (reachesWgmma(scope, dot.getResult(), roots))
      return {scope, "a loop carry depends on a pointer-staged dot"};
    pointerScopes.push_back(scope);
  }
  for (auto *scope : pointerScopes)
    if (!descriptorScopes.contains(scope))
      return {scope, "the loop has no descriptor-fed WGMMA"};
  return {};
}

static LogicalResult cleanupWarpSpecializedLoops(Operation *op) {
  runDeadIterArgElimination(op);
  RewritePatternSet patterns(op->getContext());
  scf::ForOp::getCanonicalizationPatterns(patterns, op->getContext());
  scf::IfOp::getCanonicalizationPatterns(patterns, op->getContext());
  mlir::triton::gpu::WarpSpecializeOp::getCanonicalizationPatterns(
      patterns, op->getContext());
  return applyPatternsGreedily(op, std::move(patterns));
}

void doLowerSubtiledRegionsWithNVWSOps(triton::FuncOp funcOp) {
  namespace ttng = triton::nvidia_gpu;
  namespace nvws = triton::nvws;
  SmallVector<ttng::SubtiledRegionOp> toInline;
  funcOp.walk([&](ttng::SubtiledRegionOp op) {
    Block &tileBlock = op.getTileRegion().front();
    for (Operation &tileOp : tileBlock.without_terminator()) {
      if (isa<nvws::ProducerAcquireOp, nvws::ProducerCommitOp,
              nvws::ConsumerWaitOp, nvws::ConsumerReleaseOp>(&tileOp)) {
        toInline.push_back(op);
        break;
      }
    }
  });
  for (auto op : toInline)
    ttng::lowerSubtiledRegion(op);
}

void doLowerRemainingSubtiledRegions(triton::FuncOp funcOp) {
  namespace ttng = triton::nvidia_gpu;
  SmallVector<ttng::SubtiledRegionOp> remaining;
  funcOp.walk([&](ttng::SubtiledRegionOp op) { remaining.push_back(op); });
  for (auto op : remaining)
    ttng::lowerSubtiledRegion(op);
}

void doGenerateSubtiledRegion(triton::FuncOp funcOp) {
  auto moduleOp = funcOp->getParentOfType<ModuleOp>();
  PassManager pm(moduleOp.getContext());
  pm.addPass(triton::nvidia_gpu::
                 createTritonNvidiaGPUTestGenerateSubtiledRegionPass());
  // OptimizeTMemLayouts runs later via add_optimize_tmem_layouts in
  // compiler.py. This avoids transforming bare splits into tmem_subslice
  // ops that lack async_task_id and would crash createAllocChannel.
  (void)pm.run(moduleOp);
}

#define GEN_PASS_DEF_NVGPUWARPSPECIALIZATION
#include "nvidia/hopper/include/Transforms/Passes.h.inc"

class NVGPUWarpSpecializationPass
    : public impl::NVGPUWarpSpecializationBase<NVGPUWarpSpecializationPass> {
public:
  using impl::NVGPUWarpSpecializationBase<
      NVGPUWarpSpecializationPass>::NVGPUWarpSpecializationBase;

  // Reject warp specialization for this function: strip the WS metadata so the
  // downstream pipeline sees a plain, compilable non-WS kernel. This is the
  // single reject epilogue shared by the early-exit paths in runOnFuncOp; use
  // it as `return bailOut(funcOp);`. The canonical WS-metadata set lives in the
  // shared `removeWarpSpecMetadata` (CodePartitionUtility.h).
  void bailOut(triton::FuncOp funcOp) { removeWarpSpecMetadata(funcOp); }

  // Dump the whole module to llvm::dbgs() after a pipeline step, gated on the
  // `dump-intermediate-steps` pass option. Collapses the identical dump blocks
  // that otherwise dominate runOnFuncOp; the emitted text is unchanged.
  void dumpAfter(ModuleOp moduleOp, StringRef stepName) {
    if (!dumpIntermediateSteps)
      return;
    llvm::dbgs() << "// -----// WarpSpec internal IR Dump After: " << stepName
                 << "\n";
    moduleOp.print(llvm::dbgs(), getOpPrintingFlagsWithLoc());
    llvm::dbgs() << "\n\n\n";
  }

  void runOnFuncOp(triton::FuncOp funcOp) {
    if (!triton::isMetaWarpSpecializedFunc(funcOp))
      return;
    if (failed(verifyTilePrefetchDepths(funcOp)))
      return signalPassFailure();

    int numWarps = mlir::triton::gpu::lookupNumWarps(funcOp);
    if (numWarps < 4) {
      LDBG("Warp specialization requires at least 4 warps. Skipping.");
      return bailOut(funcOp);
    }

    OpBuilder builder(funcOp);
    auto moduleOp = funcOp->getParentOfType<ModuleOp>();
    // FIXME: skip data partitioning for Blackwell.
    bool isBlackwell = capabilityIsBlackwell(capability);
    unsigned numWarpGroups =
        isBlackwell ? kNumWarpGroupsBlackwell : kNumWarpGroupsHopper;

    if (capability / 10 == 9)
      if (auto [loop, reason] = findPointerStagedWgmmaLoop(funcOp); loop) {
        loop->emitWarning(
            "Hopper AutoWS does not support pointer-loaded shared "
            "WGMMA operands: ")
            << reason;
        return bailOut(funcOp);
      }

    // A loop that asked for warp specialization but got no partitions
    // (PartitionSchedulingMeta skipped it) next to one that did: task-id
    // propagation would give the skipped loop every task, so code partitioning
    // would clone it into every partition and each side effect in it (a TMA
    // reduce, an atomic) would run once per partition. Its ops cannot be safely
    // placed in one partition either, since nothing orders them after the
    // other partitions' writes. Leave the whole function unspecialized. This
    // must run before doTaskIdPropagate, which tags the skipped loop.
    auto hasPartitionTag = [](Operation *root) {
      return root
          ->walk([](Operation *op) {
            if (op->getAttrOfType<DenseI32ArrayAttr>(kAsyncTaskIdAttrName) ||
                op->getAttrOfType<DenseI32ArrayAttr>(
                    triton::gpu::kPartitionAttrName))
              return WalkResult::interrupt();
            return WalkResult::advance();
          })
          .wasInterrupted();
    };
    if (hasPartitionTag(funcOp)) {
      bool hasUnpartitionedWSLoop = false;
      funcOp->walk([&](Operation *op) {
        if (isa<scf::ForOp, scf::WhileOp>(op) &&
            op->hasAttr(mlir::triton::kWarpSpecializeAttrName) &&
            !hasPartitionTag(op)) {
          hasUnpartitionedWSLoop = true;
          return WalkResult::interrupt();
        }
        return WalkResult::advance();
      });
      if (hasUnpartitionedWSLoop) {
        LDBG("A warp-specialize loop has no partitions while another loop in "
             "the function does. Skipping.");
        return bailOut(funcOp);
      }
    }

    if (failed(doTaskIdPropagate(funcOp))) {
      signalPassFailure();
      return;
    }
    dumpAfter(moduleOp, "doTaskIdPropagate");

    // Final eligibility gate, and the last one before the pipeline starts
    // rewriting ops. The gate above only proves someone *asked* for warp
    // specialization (a `tt.warp_specialize` loop marker). Whether there is
    // anything to specialize is decided by the partitions, which
    // PartitionSchedulingMeta assigns as `ttg.partition` and doTaskIdPropagate
    // materializes as `async_task_id`. With none at all there is no partition
    // to place anything in, so doCodePartition creates no channels,
    // insertAsyncComm never calls optimizeTMALoads, and every subsequent step
    // is a no-op.
    //
    // That is not merely wasted work. doConvertDescriptorLoadsToNVWS below
    // rewrites every `tt.descriptor_load` into `nvws.descriptor_load`
    // unconditionally, and optimizeTMALoads (during code partitioning) is the
    // only thing that ever erases one -- there is no rollback path. Converting
    // a function we are not going to specialize therefore strands the NVWS op
    // in the IR, where it survives to LLVM translation and fails as
    // "LLVM Translation failed for operation:
    // builtin.unrealized_conversion_cast" on the backward casts feeding it.
    //
    // PartitionSchedulingMeta assigns no partitions when it finds no MMA to
    // build producer/consumer roles around -- e.g. a GEMM whose `tt.dot` is an
    // IEEE fp32 dot, which lowers to FMA rather than wgmma/tcgen5. Note this
    // gate is deliberately phrased as "no partitions" and not "no MMA": the
    // no-MMA reduction kernels (RMS norm / LayerNorm / softmax) DO get
    // partitions from PSM's no-MMA path and must keep specializing.
    if (getNestedAsyncTaskIds(funcOp).empty()) {
      LDBG("Warp specialization found no partitions to specialize. "
           "Skipping.");
      return bailOut(funcOp);
    }

    // A register-staged MMA operand is written and read asynchronously by the
    // MMA's own partition with no barrier between them.
    if (hasRegisterStagedMMAOperand(funcOp)) {
      LDBG("Warp specialization does not support register-staged MMA "
           "operands. Skipping.");
      return bailOut(funcOp);
    }

    // Code partitioning cannot yet place communication channels in both sides
    // of an IfOp. An IfOp whose complete then/else region belongs to one task
    // does not need such a channel, however, and specialization already knows
    // how to clone both regions and their yields. Check this after task ID
    // propagation so the decision uses the materialized nested task IDs.
    bool hasUnsupportedElse = false;
    funcOp->walk([&](scf::IfOp ifOp) {
      if (!ifOp.elseBlock() || hasUnsupportedElse)
        return;
      bool hasNonTrivialElse =
          llvm::any_of(ifOp.elseBlock()->getOperations(),
                       [](Operation &op) { return !isa<scf::YieldOp>(op); });
      if (!hasNonTrivialElse)
        return;
      SmallVector<AsyncTaskId> taskIds = getNestedAsyncTaskIds(ifOp);
      hasUnsupportedElse = taskIds.size() != 1;
    });
    if (hasUnsupportedElse) {
      LDBG("Warp specialization only supports else blocks contained in one "
           "task. Skipping.");
      return bailOut(funcOp);
    }

    if (Operation *nestedUser = findNestedOperandDUser(funcOp)) {
      nestedUser->emitWarning(
          "meta autoWS does not support an MMA accumulator used inside a "
          "nested region of its loop (e.g. a flattened persistent loop); "
          "compiling without warp specialization");
      return bailOut(funcOp);
    }

    if (Value src = findTensorChannelWithMixedConsumerTasks(funcOp)) {
      emitWarning(
          src.getLoc(),
          "meta autoWS does not support a register value used by consumers "
          "in different partitions (e.g. a bias folded into both "
          "data-partition halves' accumulator init); compiling without warp "
          "specialization");
      return bailOut(funcOp);
    }

    // Cross-partition run-once, loop-carried "claim the next tile" support for
    // dynamic-persistent kernels. Handles both the `tt.atomic_rmw` tile counter
    // and the CLC tile-scheduler fetch (`ttng.clc_read`) with the same idea:
    // run the claim once in the owner/producer partition and broadcast the
    // loop-carried result(s) to every partition through SMEM, or gracefully
    // bail out of warp specialization (unsupported shape). On a reject we strip
    // all WS metadata via removeWarpSpecMetadata (which also clears the
    // `async_task_id`s that doTaskIdPropagate materialized above) so downstream
    // sees a plain, compilable non-WS kernel. The broadcast channel depth comes
    // from the `tile-prefetch-depth` pass option (a Python knob), not an env
    // var.
    if (failed(doDynamicTileBroadcast(funcOp, tilePrefetchDepth))) {
      LDBG("Dynamic tile broadcast rejected warp specialization. Skipping.");
      return bailOut(funcOp);
    }
    dumpAfter(moduleOp, "doDynamicTileBroadcast");

    if (pingpongAutoWS) {
      doPingPongPrep(funcOp, numWarpGroups, capability, numStages);
      dumpAfter(moduleOp, "doPingPongPrep");
    }

    // Remove redundant TMEM zeroing stores before buffer allocation.
    // When a TMEMAllocOp is used as operand D of a TCGen5MMAOp with
    // useAccumulator=false (on the first iteration), any preceding
    // tmem_store of zeros is redundant — the MMA's useD=false already
    // zeros the accumulator. Removing the store prevents the autoWS
    // compiler from creating a cross-partition channel for it, which
    // would otherwise cause a race condition between the reduction
    // partition (zeroing) and the computation partition (reading) in
    // persistent kernels.
    removeRedundantTmemZeroStores(funcOp);

    // createAllocChannel (inside doCodePartition) cannot represent a buffer
    // written by more than one partition for a consumer in another one. By
    // then the descriptor-load rewrite below has already happened and there is
    // no way back, so detect it here, while bailing out is still clean.
    if (hasMultipleCrossPartitionProducers(funcOp)) {
      LDBG("Warp specialization found a buffer with multiple cross-partition "
           "producers. Skipping.");
      return bailOut(funcOp);
    }

    if (failed(doConvertDescriptorLoadsToNVWS(funcOp))) {
      signalPassFailure();
      return;
    }
    dumpAfter(moduleOp, "doConvertDescriptorLoadsToNVWS");

    // Canonicalize the SMEM/TEM buffers.
    // Create buffers for register channels.
    if (failed(doBufferAllocation(funcOp))) {
      signalPassFailure();
      return;
    }
    dumpAfter(moduleOp, "doBufferAllocation");

    doHoistLoopInvariantTMEMStore(funcOp);
    dumpAfter(moduleOp, "doHoistLoopInvariantTMEMStore");

    if (failed(doMemoryPlanner(funcOp, numStages, smemBudget))) {
      signalPassFailure();
      return;
    }
    dumpAfter(moduleOp, "doMemoryPlanner");

    if (generateSubtiledRegion) {
      doGenerateSubtiledRegion(funcOp);
      dumpAfter(moduleOp, "doGenerateSubtiledRegion");
    }

    if (tmaStorePipelining) {
      doAnnotateTMAStoreWaits(funcOp);
      dumpAfter(moduleOp, "doAnnotateTMAStoreWaits");

      doValidateTMAStoreAnnotations(funcOp);
      dumpAfter(moduleOp, "doValidateTMAStoreAnnotations");
    }

    if (failed(doCodePartition(funcOp, numStages))) {
      signalPassFailure();
      return;
    }
    dumpAfter(moduleOp, "doCodePartition");

    if (pingpongAutoWS) {
      doPingPongSync(funcOp, numWarpGroups, capability);
      dumpAfter(moduleOp, "doPingPongSync");
    }

    doLowerSubtiledRegionsWithNVWSOps(funcOp);
    // One producer (load) group; the remaining groups are consumers.
    unsigned numConsumerGroups = numWarpGroups - 1;
    doTokenLowering(funcOp, numConsumerGroups);
    invalidateWarpSpecializeBarriers(funcOp);
    dumpAfter(moduleOp, "doTokenLowering");

    triton::gpu::doLoopSchedulePreprocessing(moduleOp, builder);
    dumpAfter(moduleOp, "doLoopSchedulePreprocessing");

    triton::gpu::scheduleLoops(moduleOp, numStages, true);
    dumpAfter(moduleOp, "doLoopSchedule");

    doLowerRemainingSubtiledRegions(funcOp);
    if (failed(cleanupWarpSpecializedLoops(funcOp))) {
      signalPassFailure();
      return;
    }
    dumpAfter(moduleOp, "cleanupWarpSpecializedLoops");

    if (tmaStorePipelining) {
      doTMAStoreWaitReorder(funcOp);
      dumpAfter(moduleOp, "doTMAStoreWaitReorder");
    }
  }

  void runOnOperation() override {
    ModuleOp moduleOp = getOperation();
    if (numStages < 1) {
      moduleOp.emitError("nvgpu-warp-specialization requires num-stages >= 1; "
                         "use 1 for an unpipelined kernel");
      return signalPassFailure();
    }
    moduleOp.walk([&](triton::FuncOp funcOp) { runOnFuncOp(funcOp); });

    // Cleanup code generated by warp specialization.
    if (failed(cleanupWarpSpecializedLoops(moduleOp)))
      return signalPassFailure();
  }
};

} // namespace mlir
