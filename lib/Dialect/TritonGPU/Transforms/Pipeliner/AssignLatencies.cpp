#include "triton/Analysis/AxisInfo.h"
#include "triton/Dialect/Triton/IR/DiscardableAttributes.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/Transforms/MMAv5PipelineUtility.h"
#include "triton/Dialect/TritonGPU/Transforms/Passes.h"
#include "triton/Dialect/TritonGPU/Transforms/PipeliningUtility.h"
#include "triton/Dialect/TritonGPU/Transforms/Schedule.h"
#include "triton/Dialect/TritonGPU/Transforms/Utility.h"
#include "triton/Dialect/TritonNvidiaGPU/IR/Dialect.h"
#include "triton/Tools/Sys/GetEnv.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/JSON.h"

#define DEBUG_TYPE "triton-loop-pipeline"
#define DBGS() (llvm::dbgs() << "[" DEBUG_TYPE "]: ")
#define LDBG(X) LLVM_DEBUG(DBGS() << X << "\n")

using namespace mlir;
namespace tt = mlir::triton;
namespace ttg = mlir::triton::gpu;
namespace ttng = mlir::triton::nvidia_gpu;

namespace mlir::triton::gpu {
namespace {

// Return true when AutoWS will communicate the MMA result through an opndD
// channel.  That channel already carries MMA completion to the consumer and
// prevents the accumulator from being reused until the consumer releases it.
// In that case LowerLoops does not need a second, private completion pipeline
// for the MMA.
bool hasAutoWSOutputChannel(Operation *op) {
  auto attr = op->getAttrOfType<StringAttr>(tt::kAutoWSAnnotationAttrName);
  if (!attr)
    return false;
  auto parsed = llvm::json::parse(attr.getValue());
  if (!parsed) {
    llvm::consumeError(parsed.takeError());
    return false;
  }
  auto *object = parsed->getAsObject();
  auto *channels = object ? object->getArray(tt::kAutoWSChannelsKey) : nullptr;
  if (!channels)
    return false;
  const std::string operandDPrefix = (tt::kAutoWSOperandDTag + ",").str();
  return llvm::any_of(*channels, [&](const llvm::json::Value &channel) {
    auto value = channel.getAsString();
    return value && value->starts_with(operandDPrefix);
  });
}

//===----------------------------------------------------------------------===//
// assignLatencies
//===----------------------------------------------------------------------===//

bool hasLoopCarriedAccumulatorCycle(ttng::MMAv5OpInterface mma,
                                    scf::ForOp forOp) {
  Value start = mma.getAccDep();
  Value target = mma.getToken();
  if (!start || !target)
    return false;

  // Follow the accumulator dependency backwards, mapping loop block arguments
  // to their yielded values. A cross-MMA cycle is found when the recurrence
  // returns to this MMA through another MMA.
  SmallVector<std::pair<Value, bool>> worklist = {{start, false}};
  // Following all operands may reach the same value along paths that differ in
  // whether another MMA was crossed. Track those states separately so that a
  // visit before crossing another MMA does not suppress a visit after crossing
  // one.
  DenseSet<Value> seenBeforeAnotherMMA;
  DenseSet<Value> seenAfterAnotherMMA;
  while (!worklist.empty()) {
    auto [current, crossedAnotherMMA] = worklist.pop_back_val();
    DenseSet<Value> &seen =
        crossedAnotherMMA ? seenAfterAnotherMMA : seenBeforeAnotherMMA;
    if (!seen.insert(current).second)
      continue;
    if (current == target) {
      if (crossedAnotherMMA)
        return true;
      continue;
    }

    if (auto arg = dyn_cast<BlockArgument>(current)) {
      if (arg.getOwner() == forOp.getBody() && arg.getArgNumber() > 0)
        worklist.emplace_back(forOp.getYieldedValues()[arg.getArgNumber() - 1],
                              crossedAnotherMMA);
      continue;
    }

    Operation *def = current.getDefiningOp();
    if (!def || !forOp->isAncestor(def))
      continue;
    crossedAnotherMMA |=
        isa<ttng::MMAv5OpInterface>(def) && def != mma.getOperation();
    for (Value operand : getNestedOperands(def))
      worklist.emplace_back(operand, crossedAnotherMMA);
  }
  return false;
}

// Return true if the preconditions for pipelining the loop are met.
bool preCondition(scf::ForOp forOp) {
  // Skip loop with distance > 1 for now.
  // TODO: relax the constraint in the expander.
  if (loopHasDistGreaterThanOne(forOp))
    return false;
  // Don't pipeline outer loops.
  if (isOuterLoop(forOp))
    return false;
  return true;
}

bool hasLatenciesAssigned(scf::ForOp forOp) {
  auto helper = TritonDialect::getLoaded(forOp)->getLatencyAttrHelper();
  for (auto &op : forOp.getBody()->without_terminator()) {
    if (helper.getAttr(&op))
      return true;
  }
  return false;
}

// Return if we can take the user provided latencies into account and
// derive the latencies for the rest of the operations. Currently we only
// support this if the user provides latency=0 to all operations in the
// loop.
bool assignUserProvidedLatencies(scf::ForOp forOp,
                                 DenseMap<Operation *, int> &opLatency) {
  auto helper = TritonDialect::getLoaded(forOp)->getLatencyAttrHelper();
  bool canFuseWithCompiler = true;
  for (auto &op : forOp.getBody()->without_terminator()) {
    if (auto latencyAttr = helper.getAttr(&op)) {
      auto latencyValue = latencyAttr.getInt();
      if (latencyValue != 0) {
        canFuseWithCompiler = false;
      }
      opLatency[&op] = latencyValue;
    }
  }
  return canFuseWithCompiler;
}

class AssignLoadLatencies {
public:
  AssignLoadLatencies(scf::ForOp forOp, int numStages,
                      DenseMap<Operation *, int> &opLatency, bool useMetaWS)
      : forOp(forOp), numStages(numStages), opLatency(opLatency),
        useMetaWS(useMetaWS) {};

  void run() {
    bool pipelineWithoutDot = forOp->hasAttr(mlir::triton::kNumStagesAttrName);
    ModuleOp moduleOp = forOp->getParentOfType<ModuleOp>();
    tt::ModuleAxisInfoAnalysis axisInfoAnalysis(moduleOp);

    // Under Meta autoWS the memory planner sizes TMA landing buffers (an
    // unaligned slot stays single-buffered). Leaving an unaligned load
    // unpipelined puts it behind its partition's prefetched loads: deadlock.
    bool allowUnalignedTMA = useMetaWS && isUnderWarpSpecialize(forOp);
    llvm::MapVector<Operation *, std::pair<int, Operation *>> loadOpToIndLevel =
        loadOpsToIndirectionLevel(forOp, pipelineWithoutDot, axisInfoAnalysis,
                                  numStages, opLatency, /*filterSmall=*/true,
                                  allowUnalignedTMA);
    if (loadOpToIndLevel.empty())
      return;

    // Calculate the stage distance between applicable loads.
    int maxIndirectionLevel = 0;
    for (auto &[loadOp, info] : loadOpToIndLevel)
      maxIndirectionLevel = std::max(maxIndirectionLevel, info.first);
    unsigned loadLatency = (numStages - 1) / (maxIndirectionLevel + 1);

    for (auto [loadOp, dist] : loadOpToIndLevel) {
      opLatency[loadOp] = loadLatency;
    }
  }

private:
  static bool isUnderWarpSpecialize(scf::ForOp forOp) {
    for (Operation *op = forOp; op; op = op->getParentOp())
      if (op->hasAttr(mlir::triton::kWarpSpecializeAttrName))
        return true;
    return false;
  }

  scf::ForOp forOp;
  int numStages;
  DenseMap<Operation *, int> &opLatency;
  bool useMetaWS;

public:
  static bool canHaveSharedEncoding(tt::LoadOp op) {
    if (!canPipelineInSharedMemory(op))
      return false;
    // If used by an user with DotOp encoding, all the uses must be compatible.
    bool incompatible = false;
    getSharedEncIfAllUsersAreDotEnc(op.getResult(), incompatible);
    return !incompatible;
  }

  static bool
  isPipeliningBeneficial(Operation *op, Operation *finalUser,
                         tt::ModuleAxisInfoAnalysis &axisInfoAnalysis,
                         bool filterSmall, bool allowUnalignedTMA) {
    if (auto loadOp = dyn_cast<tt::LoadOp>(op)) {
      if (filterSmall && !canBeConvertedToAsyncLoad(loadOp, axisInfoAnalysis)) {
        LDBG("Load " << *loadOp << " is too small for pipelining");
        return false;
      }
    }
    if (auto loadOp = dyn_cast<tt::DescriptorLoadLikeOpInterface>(op)) {
      auto descTy = cast<tt::TensorDescType>(loadOp.getDesc().getType());
      if (descTy.getSharedLayout() && !allowUnalignedTMA &&
          !canPipelineTMALoad(op)) {
        LDBG("TMA load " << *op
                         << " has a per-stage allocation that is not aligned "
                            "for pipelining");
        return false;
      }
      return true;
    }
    if (!canHaveSharedEncoding(cast<tt::LoadOp>(op))) {
      LDBG("Load " << *op << " cannot have shared encoding");
      return false;
    }

    ttg::SharedEncodingTrait localAllocEnc;
    if (llvm::any_of(op->getUsers(), [&](Operation *user) {
          return isa<ttg::LocalAllocOp>(user);
        })) {
      for (auto user : op->getUsers()) {
        auto localAlloc = dyn_cast<ttg::LocalAllocOp>(user);
        if (!localAlloc)
          continue;
        auto enc = mlir::cast<ttg::SharedEncodingTrait>(
            localAlloc.getType().getEncoding());
        if (!localAllocEnc) {
          localAllocEnc = enc;
        }
        if (enc != localAllocEnc) {
          // If the load is used by a LocalAllocOp, all the users need to have
          // the same encoding.
          return false;
        }
      }
    }

    if (localAllocEnc) {
      auto registerTy = cast<RankedTensorType>(op->getResultTypes()[0]);
      auto vecBytes = getCopyVecBytes(registerTy, localAllocEnc);
      if (filterSmall && vecBytes < 4) {
        // At least 4 bytes need to be consecutive for cp.async
        return false;
      }
    }

    return true;
  }
};

static void
collectDescriptorLoads(Value value, scf::ForOp forOp, DenseSet<Value> &visited,
                       SmallVectorImpl<tt::DescriptorLoadOp> &loads) {
  if (!visited.insert(value).second)
    return;
  Operation *def = value.getDefiningOp();
  if (!def || !forOp->isAncestor(def))
    return;
  if (auto load = dyn_cast<tt::DescriptorLoadOp>(def)) {
    loads.push_back(load);
    return;
  }
  for (Value operand : getNestedOperands(def))
    collectDescriptorLoads(operand, forOp, visited, loads);
}

static LogicalResult
assignOperandBufferDepths(scf::ForOp forOp, int numStages, bool useMetaWS,
                          DenseMap<Operation *, int> &opLatency) {
  auto lhsDepth =
      forOp->getAttrOfType<IntegerAttr>(tt::kLhsBufferDepthAttrName);
  auto rhsDepth =
      forOp->getAttrOfType<IntegerAttr>(tt::kRhsBufferDepthAttrName);
  if (!lhsDepth && !rhsDepth)
    return success();
  if (!lhsDepth || !rhsDepth)
    return forOp.emitError(
        "lhs_buffer_depth and rhs_buffer_depth must be specified together");
  if (!useMetaWS)
    return forOp.emitError(
        "operand buffer depths require Meta warp specialization");

  int64_t depths[] = {lhsDepth.getInt(), rhsDepth.getInt()};
  for (int64_t depth : depths) {
    if (depth <= 0)
      return forOp.emitError("operand buffer depths must be positive");
    if (depth > numStages)
      return forOp.emitError("operand buffer depth ")
             << depth << " exceeds num_stages=" << numStages;
  }

  SmallVector<ttng::MMAv5OpInterface> mmas;
  for (Operation &op : forOp.getBody()->without_terminator())
    if (auto mma = dyn_cast<ttng::MMAv5OpInterface>(&op))
      mmas.push_back(mma);
  if (mmas.size() != 1)
    return forOp.emitError("operand buffer depths require exactly one MMA in "
                           "the annotated loop; found ")
           << mmas.size();

  SmallVector<tt::DescriptorLoadOp> operandLoads[2];
  Value operands[] = {mmas.front().getA(), mmas.front().getB()};
  for (unsigned operand = 0; operand < 2; ++operand) {
    DenseSet<Value> visited;
    collectDescriptorLoads(operands[operand], forOp, visited,
                           operandLoads[operand]);
    if (operandLoads[operand].size() != 1)
      return forOp.emitError("could not resolve exactly one descriptor-backed "
                             "SMEM channel for MMA ")
             << (operand == 0 ? "lhs" : "rhs") << "; found "
             << operandLoads[operand].size() << " descriptor loads";
  }
  if (operandLoads[0].front() == operandLoads[1].front())
    return forOp.emitError(
        "MMA lhs and rhs resolve to the same descriptor-backed SMEM channel");

  auto i32 = IntegerType::get(forOp.getContext(), 32);
  for (unsigned operand = 0; operand < 2; ++operand) {
    auto load = operandLoads[operand].front();
    load->setAttr(tt::kRequestedBufferDepthAttrName,
                  IntegerAttr::get(i32, depths[operand]));
    opLatency[load] = depths[operand] - 1;
  }
  return success();
}

class AssignMMALatencies {
public:
  AssignMMALatencies(scf::ForOp forOp, DenseMap<Operation *, int> &opLatency,
                     bool useMetaWS)
      : forOp(forOp), opLatency(opLatency), useMetaWS(useMetaWS) {};

  void run() {
    DenseMap<Operation *, int> mmaSelfLatency;
    // Check if the load op (mma operand) is pipelineable.
    auto isLoadToBePipelined = [&](Operation *op) {
      return opLatency.contains(op) && opLatency[op] > 0;
    };
    for (auto &op : forOp.getBody()->without_terminator()) {
      // If the acc can not be multibuffered, do not pipeline the uses of
      // the MMA to later stages.
      if (auto mma = dyn_cast<ttng::MMAv5OpInterface>(&op)) {
        // Try to push out the wait by one stage even if the operands are not
        // pipelineable, but we know where the loads are scheduled, so we can
        // place the wait right before the loads.

        if (hasSyncDots(forOp)) {
          // Skip pipelining MMA in the loops where sync dots are used. This
          // is a dirty heuristic for performance drops in kernels where we
          // would rather want to have last iteration peeled instead of having a
          // full iteration of masked operations only to execute single wait.
          continue;
        }
        auto pipeHelper = ttng::MMAv5PipelineableOperandsHelper(
            mma, forOp, isLoadToBePipelined);
        if (pipeHelper.isPipelineable ||
            (pipeHelper.isOperandsStateDetermined &&
             !ttng::hasLoadsAfterMMA(mma, forOp))) {
          // MMA can be overlapped with itself
          mmaSelfLatency[mma] = 1;
          // WS does not have this problem because the MMA is placed in
          // a different partition than the MMA, so we can correctly set the
          // latency.
          if (isWarpSpecialized(forOp)) {
            if (ttng::hasAccReadModifyWrite(mma, forOp))
              opLatency.erase(&op); // can't pipeline the MMA
          }
          // Only update the MMA latency if it wasn't set to 0 by the user.
          // TODO: Support values other than 0.
          if (!opLatency.count(&op)) {
            // Check if all users of the MMA results are loop-carried
            // outputs (yield) or outside the loop body.
            bool allUsersAreLoopCarried =
                llvm::all_of(op.getUsers(), [&](Operation *user) {
                  return isa<scf::YieldOp>(user) || !forOp->isAncestor(user);
                });
            if (useMetaWS && allUsersAreLoopCarried) {
              // All users are loop-carried outputs, so we don't need to
              // push users to a later stage.
              opLatency[&op] = 0;
              // A loop-carried WS accumulator (e.g. bwd dv/dk) is drained after
              // the loop; a self_latency=1 here only raises the shared loop's
              // maxStage, dragging the stage-0 load-fed dots into a deeper
              // (2-part) prologue peel. Zero it to keep the schedule shallow.
              mmaSelfLatency[mma] = 0;
              continue;
            } else if (!ttng::requiresAccMultiBuffering(mma, forOp) ||
                       (ttng::isAccMultibufferingPossible(mma, forOp) &&
                        !getDisallowAccMultiBuffer(forOp))) {
              // MMA's users can be pushed to the next stage
              opLatency[&op] = 1;
            }
            // HACK: A pipelined MMA's latency should equal the number of
            // buffers for the accumulator, but when the user is in an `scf.if`
            // in SWP, the `scf.if` is pushed to the end of the loop rather than
            // peeled before the MMA op, requiring an extra buffer due to
            // liverange overlap. WS does not have this problem because the MMA
            // is placed in a different partition than the MMA, so we can
            // correctly set the latency.
            if (isWarpSpecialized(forOp)) {
              if (ttng::hasAccReadModifyWrite(mma, forOp))
                opLatency.erase(&op); // can't pipeline the MMA
              else
                opLatency[&op] += 1;
              // If all inputs to the MMA are warp specialized, set the self
              // latency to 0 since the MMA won't need to wait on itself.
              auto cantWarpSpec = [](Operation *op) { return isa<LoadOp>(op); };
              auto warpSpecHelper = ttng::MMAv5PipelineableOperandsHelper(
                  mma, forOp, [&](Operation *op) {
                    return isLoadToBePipelined(op) && !cantWarpSpec(op);
                  });
              if (warpSpecHelper.isPipelineable ||
                  (warpSpecHelper.isOperandsStateDetermined &&
                   llvm::none_of(warpSpecHelper.unpipelineableOperandDefs,
                                 cantWarpSpec)))
                mmaSelfLatency[mma] = 0;
            }
            if (hasLoopCarriedAccumulatorCycle(mma, forOp))
              opLatency.erase(&op);
          }
        }
        // An AutoWS opndD channel already synchronizes MMA completion and
        // accumulator reuse.  Keeping self_latency=1 would make LowerLoops
        // add a redundant completion wait one stage after the MMA.  For an
        // MMA in the last scheduled stage that wait alone deepens the whole
        // software pipeline and duplicates the compute prologue.  Record zero
        // explicitly even when the generic MMA-pipelining heuristic declines
        // the op so LowerLoops cannot infer a private completion pipeline.
        //
        // TODO: this states the conclusion (no self latency) rather than the
        // reason (the accumulator's completion is already owned by a channel).
        // The durable fix is for LowerLoops to ask who synchronizes the
        // accumulator instead of inferring it from self_latency, so the
        // annotation and the WS channel state cannot disagree.
        if (useMetaWS && hasAutoWSOutputChannel(&op))
          mmaSelfLatency[mma] = 0;
      }
    }
    serializeSelfLatencies(forOp->getParentOfType<ModuleOp>(), mmaSelfLatency);
  }

private:
  scf::ForOp forOp;
  DenseMap<Operation *, int> &opLatency;
  bool useMetaWS;

  bool hasSyncDots(scf::ForOp forOp) {
    for (auto &op : forOp.getBody()->without_terminator()) {
      if (isa<mlir::triton::DotOp>(op))
        return true;
    }
    return false;
  }

  bool isWarpSpecialized(scf::ForOp forOp) {
    // Automatic warp specialization is disabled for two-CTA kernels.
    if (ttng::getModuleTwoCTAs(forOp))
      return false;
    scf::ForOp current = forOp;
    do {
      if (current->hasAttr(kWarpSpecializeAttrName)) {
        return true;
      }
      current = current->getParentOfType<scf::ForOp>();
    } while (current);
    return false;
  };
};

// Discover operations that should become async and assign latencies to them
// based on the numStages value provided by the user.
//
// Look for load ops that directly or indirectly feed into dot ops. Based on the
// requested number of stages assign the latencies in a way that cover all the
// stages with the sum of latencies in the chain from the first load to the
// final dot op.
LogicalResult assignLatencies(ModuleOp moduleOp, int defaultNumStages,
                              bool useMetaWS) {
  SmallVector<scf::ForOp> loops;
  moduleOp->walk([&](scf::ForOp forOp) {
    // Bail out for loops with num_stage <= 1.
    if (preCondition(forOp) &&
        getNumStagesOrDefault(forOp, defaultNumStages) > 1)
      loops.push_back(forOp);
  });
  if (loops.empty())
    return success();

  DenseMap<Operation *, int> opLatency;
  for (auto forOp : loops) {
    if (hasLatenciesAssigned(forOp)) {
      bool deriveLatencies = assignUserProvidedLatencies(forOp, opLatency);
      // FB Change: Support Latency analysis when users set
      // latency=0 for some operations.
      if (!deriveLatencies)
        continue;
    }
    int numStages = getNumStagesOrDefault(forOp, defaultNumStages);
    AssignLoadLatencies(forOp, numStages, opLatency, useMetaWS).run();
    if (failed(
            assignOperandBufferDepths(forOp, numStages, useMetaWS, opLatency)))
      return failure();
    AssignMMALatencies(forOp, opLatency, useMetaWS).run();
  }
  serializeLatencies(moduleOp, opLatency);
  return success();
}

} // namespace

// Create a map from load ops to their indirection level and the
// final use of the load op (another load op, or a dot op).
// Indirection level is "0" for the load op directly used by the dot op,
// "1" for the load op used by the load op used by the dot op, and so on.
llvm::MapVector<Operation *, std::pair<int, Operation *>>
loadOpsToIndirectionLevel(scf::ForOp forOp, bool pipelineWithoutDot,
                          tt::ModuleAxisInfoAnalysis &axisInfoAnalysis,
                          int numStages, DenseMap<Operation *, int> &opLatency,
                          bool filterSmall, bool allowUnalignedTMA) {
  llvm::MapVector<Operation *, std::pair<int, Operation *>> loadOpToIndLevel;
  DenseSet<Operation *> seen;
  DenseSet<Operation *> excluded;

  std::function<void(Operation *, Operation *, int)> dfs =
      [&](Operation *op, Operation *finalUser, int distance) {
        if (!seen.insert(op).second || excluded.contains(op))
          return;
        if (isa<tt::LoadOp, tt::DescriptorLoadLikeOpInterface>(op)) {
          if (!AssignLoadLatencies::isPipeliningBeneficial(
                  op, finalUser, axisInfoAnalysis, filterSmall,
                  allowUnalignedTMA))
            return;
          // FB Change: Skip the load if the user provided latency is 0.
          // TODO: Support user provided non-zero latency for loads.
          if (opLatency.count(op))
            return;
          if (loadOpToIndLevel.contains(op)) {
            int level = loadOpToIndLevel[op].first;
            if (level != distance) {
              // If we have multiple uses at different distances, we don't
              // know which one to pick.
              LDBG("Load " << *op
                           << " has multiple uses at different distances:"
                           << level << " and " << distance);
              loadOpToIndLevel.erase(op);
              excluded.insert(op);
              return;
            }
          } else {
            LDBG("Load " << *op << " considered for pipelining with distance "
                         << distance);
            loadOpToIndLevel[op] = {distance, finalUser};
          }
          finalUser = op;
          distance++;
        }
        for (Value operand : getNestedOperands(op)) {
          if (isa<mlir::triton::DotOpInterface>(op)) {
            // Heuristic: only pipeline A and B operands of the dot op.
            if (operand == op->getOperand(2))
              continue;
          }
          Value v = operand;
          Operation *defOp = v.getDefiningOp();
          if (defOp && defOp->getBlock() == op->getBlock()) {
            dfs(defOp, finalUser, distance);
          }
        }
      };

  for (Operation &op : forOp.getBody()->without_terminator()) {
    // Arbitrary heuristic. TMEMStoreOp is included to keep logic consistent
    // with legacy code when we weren't hoisting tmem allocas.
    if (!isa<mlir::triton::DotOpInterface, ttng::TMEMStoreOp>(op))
      continue;
    seen.clear();
    dfs(&op, &op, 0);
  }

  // If the loop has numStages attribute, also consider pipelining other loads
  // that are not directly used by dot ops.
  if (pipelineWithoutDot) {
    for (Operation &op : forOp.getBody()->without_terminator()) {
      if (!isa<tt::LoadOp, tt::DescriptorLoadLikeOpInterface>(op))
        dfs(&op, &op, 0);
    }
  }

  // We assume loads with different dist are assigned to different stages.
  // If numStages is 2, we will have no stage available for indirect loads
  // with dist >= 1. In general, when dist is equal to numStages - 1, we
  // should not pipeline it.
  for (auto iter = loadOpToIndLevel.begin(); iter != loadOpToIndLevel.end();) {
    if (iter->second.first >= numStages - 1)
      iter = loadOpToIndLevel.erase(iter);
    else
      ++iter;
  }

  return loadOpToIndLevel;
}

//===----------------------------------------------------------------------===//
// Pass Definition
//===----------------------------------------------------------------------===//

#define GEN_PASS_DEF_TRITONGPUASSIGNLATENCIES
#include "triton/Dialect/TritonGPU/Transforms/Passes.h.inc"

struct AssignLatencies
    : public impl::TritonGPUAssignLatenciesBase<AssignLatencies> {
  using TritonGPUAssignLatenciesBase::TritonGPUAssignLatenciesBase;

  void runOnOperation() override {
    if (failed(assignLatencies(getOperation(), numStages, useMetaWS)))
      signalPassFailure();
  }
};

} // namespace mlir::triton::gpu
