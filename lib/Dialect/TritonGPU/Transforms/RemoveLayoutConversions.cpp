#include "mlir/Analysis/SliceAnalysis.h"
#include "mlir/Analysis/TopologicalSortUtils.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/OperationSupport.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Interfaces/InferTypeOpInterface.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "mlir/Transforms/Passes.h"
#include "mlir/Transforms/RegionUtils.h"
#include "triton/Analysis/Allocation.h"
#include "triton/Analysis/AxisInfo.h"
#include "triton/Analysis/Utility.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/Triton/IR/Utility.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/TritonGPUInterfaces.h"
#include "triton/Dialect/TritonGPU/Transforms/Passes.h"
#include "triton/Dialect/TritonGPU/Transforms/PipeliningUtility.h"
#include "triton/Dialect/TritonGPU/Transforms/TritonGPUConversion.h"
#include "triton/Dialect/TritonGPU/Transforms/Utility.h"
#include <deque>
#include <functional>

namespace mlir::triton::gpu {

#define GEN_PASS_DEF_TRITONGPUREMOVELAYOUTCONVERSIONS
#include "triton/Dialect/TritonGPU/Transforms/Passes.h.inc"

#define DEBUG_TYPE "tritongpu-remove-layout-conversions"
#define DBGS() (llvm::dbgs() << "[" DEBUG_TYPE "]: ")
#define LDBG(X) LLVM_DEBUG(DBGS() << X << "\n")

namespace {

static bool hasPinnedEncoding(Type type) {
  if (auto tensorType = dyn_cast<RankedTensorType>(type))
    return containsPinnedEncoding(tensorType.getEncoding());
  return false;
}

static bool hasDeferredTlxEncoding(Type type) {
  auto tensorType = dyn_cast<RankedTensorType>(type);
  return tensorType &&
         (hasPinnedEncoding(type) ||
          triton::encodingContainsTlxNoVerifyLayout(tensorType.getEncoding()));
}

static bool isEffectivelyWaveUniform(WarpPredicateOp predicateOp) {
  if (!predicateOp.getWaveUniform().value_or(false))
    return false;
  for (Operation *parent = predicateOp->getParentOp(); parent;
       parent = parent->getParentOp()) {
    if (auto enclosing = dyn_cast<WarpPredicateOp>(parent);
        enclosing && !enclosing.getWaveUniform().value_or(false))
      return false;
  }
  return true;
}

static bool isPinnedConvertLayout(ConvertLayoutOp op) {
  return hasPinnedEncoding(op.getType());
}

static bool isCoordinateRematerializationBoundary(ConvertLayoutOp op) {
  return op.getSrc().getType() == op.getType() &&
         (op->hasAttr("tlx.rematerialize_coordinates") ||
          op->hasAttr("tlx.rematerialize_coordinates_group"));
}

// A layout conversion requested at the source level can acquire a short
// elementwise/conversion suffix when pinned layouts are materialized.  Layout
// propagation may then eliminate the marked conversion and retain a later
// conversion from that suffix.  Mark those downstream conversions as part of
// the same transfer so the late coordinate-rematerialization request follows
// the conversion that survives.
static void propagateCoordinateRematerialization(FuncOp funcOp) {
  SmallVector<Value> worklist;
  DenseSet<Value> visited;
  funcOp.walk([&](ConvertLayoutOp op) {
    if (op->hasAttr("tlx.rematerialize_coordinates"))
      worklist.push_back(op.getResult());
  });

  while (!worklist.empty()) {
    Value value = worklist.pop_back_val();
    if (!visited.insert(value).second)
      continue;
    for (Operation *user : value.getUsers()) {
      if (user->getNumResults() != 1)
        continue;
      if (auto convert = dyn_cast<ConvertLayoutOp>(user)) {
        convert->setAttr("tlx.rematerialize_coordinates",
                         UnitAttr::get(funcOp.getContext()));
        worklist.push_back(convert.getResult());
        continue;
      }
      if (user->hasTrait<OpTrait::Elementwise>())
        worklist.push_back(user->getResult(0));
    }
  }
}

// -----------------------------------------------------------------------------
//
// -----------------------------------------------------------------------------

// The current algorithm works by analyzing the IR and doing a one-shot rewrite
// based on the analysis. The algorithm is as follows.
//
// 1. Find all the anchor ops. These are ops that have a layout we want to
//    preserve.
//
// 2. For each anchor, propagate its layout to all its descendants.
//    An op can have multiple ancestors that are anchors, so at this stage an op
//    may have multiple layouts associated with it.
//
// 3. Resolve conflicts by deciding which of the multiple layouts the op should
//    keep, inserting convert-layout ops to resolve conflicts.  After this
//    stage, each value has only one layout associated with it.
//
// 4. Rewrite the IR by walking the function in dominance order. Since we
//    assume the IR is structured we just need to process the regions in the
//    correct order. For each op, rewrite it using the layout decided by the
//    analysis phase.
static Attribute getEffectiveLayoutEncoding(Attribute encoding) {
  return triton::unwrapTlxWrappers(encoding);
}

static bool conversionNeedsSharedMemory(RankedTensorType srcType,
                                        RankedTensorType dstType) {
  Attribute srcEncoding = getEffectiveLayoutEncoding(srcType.getEncoding());
  Attribute dstEncoding = getEffectiveLayoutEncoding(dstType.getEncoding());
  if (!srcEncoding || !dstEncoding ||
      !isa<DistributedEncodingTrait>(srcEncoding) ||
      !isa<DistributedEncodingTrait>(dstEncoding))
    return false;
  return cvtNeedsSharedMemory(srcType.cloneWithEncoding(srcEncoding),
                              dstType.cloneWithEncoding(dstEncoding));
}

static bool hasSameEffectiveLayout(Attribute lhs, Attribute rhs) {
  return getEffectiveLayoutEncoding(lhs) == getEffectiveLayoutEncoding(rhs);
}

class LayoutPropagation {
public:
  // Structure to keep track of the layout associated to a value.
  struct LayoutInfo {
    LayoutInfo(Attribute encoding) { insertEncoding(encoding); }
    LayoutInfo() {}

    bool insertEncoding(Attribute encoding) {
      for (Attribute existing : encodings) {
        if (!hasSameEffectiveLayout(existing, encoding))
          continue;
        // Preserve pin provenance when two candidates describe the same
        // physical layout.
        if (!containsPinnedEncoding(existing) &&
            containsPinnedEncoding(encoding)) {
          encodings.remove(existing);
          encodings.insert(encoding);
          return true;
        }
        return false;
      }
      return encodings.insert(encoding);
    }

    llvm::SmallSetVector<Attribute, 8> encodings;
  };
  LayoutPropagation(FuncOp F, unsigned smemBudget = 0)
      : funcOp(F), smemBudget(smemBudget) {}
  // Find the anchor ops and set their layout in the data structure.
  void initAnchorLayout();
  // Recursively Propagate the layout to all the users of the anchor ops until
  // we reach a fix point.
  void propagateLayout();
  // Add layouts given in `Info` to the uses of `value`.
  SmallVector<Value> propagateToUsers(Value value, LayoutInfo &info);
  // Set the encoding to all the values and fill out the values with new layout
  // in `changed`.
  void setEncoding(ValueRange values, LayoutInfo &info,
                   SmallVector<Value> &changed, Operation *op);
  // Resolve layout constraints that must hold across warp_predicate regions.
  LogicalResult resolveWarpPredicateIslands();
  // Resolve cases where a value has multiple layouts associated to it.
  void resolveConflicts();
  // Rewrite the IR for the full module.
  void rewrite();
  // Rewrite the IR for a region.
  void rewriteRegion(Region &R);
  // Rewrite an op based on the layout picked by the analysis.
  void rewriteOp(Operation *op);
  // Rewrite a for op based on the layout picked by the analysis.
  void rewriteForOp(scf::ForOp forOp);
  void rewriteWhileOp(scf::WhileOp whileOp);
  void rewriteIfOp(scf::IfOp ifOp);
  void rewriteWarpPredicateOp(WarpPredicateOp predicateOp);
  void rewriteRequireLayoutOp(RequireLayoutOp requireOp);
  void rewriteReleaseLayoutOp(ReleaseLayoutOp releaseOp);
  void rewriteYieldOp(scf::YieldOp yieldOp);
  void rewritePredicateYieldOp(PredicateYieldOp yieldOp);
  void rewriteConditionOp(scf::ConditionOp conditionOp);
  void rewriteReduceToScalar(Operation *reduceOp);
  void rewriteAssertOp(AssertOp assertOp);
  bool storeFollowsValue(StoreOp store);
  Attribute getEncodingBeforeRewrite(Value value) const;
  void setEncodingInPlace(Value value, Attribute encoding);
  void rewriteGenericOpInPlace(Operation *op, Attribute encoding);
  // Return the mapped value in the given encoding. This will insert a convert
  // if the encoding is different than the encoding decided at resolve time.
  Value getValueAs(Value value, Attribute encoding);
  // Dump the current stage of layout information.
  void dump();

private:
  // map from value to layout information.
  llvm::MapVector<Value, LayoutInfo> layouts;
  // Encodings selected atomically for values inside warp_predicate islands.
  DenseMap<Value, Attribute> forcedWarpPredicateEncodings;
  DenseMap<Operation *, Attribute> forcedWarpPredicatePredicates;
  DenseMap<Operation *, SmallVector<std::pair<ConvertLayoutOp, Attribute>>>
      hoistedWarpPredicateConversions;
  // original encodings of tensor values rewritten in place.
  DenseMap<Value, Attribute> originalEncodings;
  FuncOp funcOp;
  unsigned smemBudget;
  // Whether the function has, or will get, a TMEM accumulator (set by
  // resolveConflicts).
  bool tmemKernel = false;
  std::unique_ptr<ModuleAxisInfoAnalysis> storeAxisInfo;
};

class LayoutRematerialization {
public:
  LayoutRematerialization(FuncOp F) : funcOp(F) {}
  ~LayoutRematerialization();

  // Map the original value to the remat'ed one.
  void addRematValue(Value old, Attribute encoding, Value newV);
  // Get the remat'ed value in the given encoding, if one already exists and
  // is different then the layout conversion root.
  Value getRematValue(Value value, Attribute encoding) const {
    return rematMapping.lookup(value).lookup(encoding);
  }

  bool backwardRematerialization(bool disableRematSplitting);

  /// Rematerialize the backward slice leading up to \p convertOp to produce the
  /// result layout directly if it is possible and profitable to do so.
  /// \return true if \p convertOp was eliminated, false otherwise.
  bool backwardRematerialization(ConvertLayoutOp convertOp,
                                 bool disableRematSplitting);

  void runHoistConvertPass(std::function<bool(ConvertLayoutOp)> tryHoist);
  void hoistConvertDotOperand();
  void hoistConvertOnTopOfExtOrBroadcast(
      const DenseSet<Operation *> *forceHoists = nullptr);
  void hoistConvertOnTopOfExtOrBroadcast(bool disableRematSplitting);
  void hoistConvertIntoConditionals();

  /// Attempt to hoist \p convertOp above operations that make the tensor larger
  /// and costlier to convert (e.g. ExtFOp and BroadcastOp). If this is
  /// possible, rematerialize the slice between the convert and that operation
  /// and hoist the convert above it.
  /// \return true if \p convertOp was hoisted, false otherwise.
  bool hoistConvertOnTopOfExtOrBroadcast(ConvertLayoutOp convertOp,
                                         bool forceHoist = false,
                                         bool disableRematSplitting = false);

  /// Attempt to hoist \p convertOp into conditionals so the conversion is only
  /// conditionally executed. If this is possible, rematerialize the slice
  /// between the convert and the conditional and move the convert inside.
  /// \return true if \p convertOp was hoisted, false otherwise.
  bool hoistConvertIntoConditionals(ConvertLayoutOp convertOp);

  bool hoistConvertDotOperand(ConvertLayoutOp convertOp);

  void rewriteSlice(
      SetVector<Value> &slice, DenseMap<Value, Attribute> &layout,
      const DenseMap<std::pair<Value, Attribute>, Value> &existingRemats,
      ConvertLayoutOp convertOp, IRMapping &mapping);
  void rewriteSlice(
      SetVector<Value> &slice, DenseMap<Value, Attribute> &layout,
      const DenseMap<std::pair<Value, Attribute>, Value> &existingRemats,
      ConvertLayoutOp convertOp);

  /// Invokes the utility function getConvertBackwardSlice with a callback for
  /// checking whether a rematerialization for a particular value already
  /// exists. Any value that has an existing rematerialization for all of its
  /// uses will have that rematerialization inserted in \p existingRemats, and
  /// will not have its operands traversed for inclusion in \p slice.
  LogicalResult getConvertBackwardSlice(
      OpOperand &root, Attribute rootEncoding, SetVector<Value> &slice,
      DenseMap<Value, Attribute> &layout,
      DenseMap<std::pair<Value, Attribute>, Value> &existingRemats,
      std::function<bool(Operation *)> stopPropagation);

  LogicalResult getRematerializableSlice(
      OpOperand &root, Attribute rootEncoding, SetVector<Value> &slice,
      DenseMap<Value, Attribute> &layout,
      DenseMap<std::pair<Value, Attribute>, Value> &existingRemats,
      std::function<bool(Operation *)> stopPropagation = nullptr);

private:
  Value getExistingConversion(
      OpOperand &value, Attribute encoding,
      DenseMap<std::pair<Value, Attribute>, Value> &existingRemats) const;
  void updateRematMapping(SmallVector<std::tuple<Value, Value>> &values);
  // Map values to their rematerializations for a given encoding. We have to be
  // careful about what we put in this map because updateRematMapping only
  // updates keys, and doesn't search for rematerialized values that may be
  // replaced. This means it is only safe to add something to the map as a value
  // if it is either guaranteed to outlive the map, or if it is mapped to some
  // key that we know will always be replaced at the same time (e.g. different
  // block args or results of an scf op).
  DenseMap<Value, DenseMap<Attribute, Value>> rematMapping;
  FuncOp funcOp;
  DominanceInfo domInfo;
  PostDominanceInfo postDomInfo;
};

LayoutRematerialization::~LayoutRematerialization() {
#ifndef NDEBUG
  DenseSet<Value> live;
  funcOp.walk([&](Block *block) {
    live.insert(block->args_begin(), block->args_end());
    for (Operation &op : *block)
      live.insert(op.result_begin(), op.result_end());
  });
  for (const auto &[key, remats] : rematMapping) {
    assert(live.contains(key) && "remat mapping: key not present");
    for (const auto &[encoding, remat] : remats)
      assert(live.contains(remat) && "remat mapping: value not present");
  }
#endif
}

void LayoutRematerialization::addRematValue(Value old, Attribute encoding,
                                            Value newV) {
  LDBG("addRematValue " << old << " encoding " << encoding << " " << newV);
  rematMapping[old][encoding] = newV;
}

// Facebook begin
// Look ahead to at the transitive uses and see if there is a convert to mma
// operations.
static bool hasConvertToMMATransisitiveUse(Operation *op, Attribute encoding) {
  SmallVector<Value> queue = {op->getResult(0)};
  SetVector<Operation *> forwardSlice;
  llvm::SmallDenseSet<Value> seen;
  while (!queue.empty()) {
    Value currentValue = queue.back();
    queue.pop_back();
    getForwardSlice(currentValue, &forwardSlice);
    for (Operation *op : forwardSlice) {
      // HACK: Stop propagation if the ReduceOp is using mma layout but is
      // producing tensor smaller than the layout we would like to propagate.
      // This is to avoid stepping into the known bug.
      if (isa<mlir::triton::ReduceOp>(op)) {
        auto tensorType =
            dyn_cast<RankedTensorType>(op->getOperand(0).getType());
        if (tensorType && isa<NvidiaMmaEncodingAttr>(getEffectiveLayoutEncoding(
                              tensorType.getEncoding()))) {
          auto mmaInstrShape =
              cast<NvidiaMmaEncodingAttr>(encoding).getInstrShape();
          if (tensorType.getShape()[tensorType.getRank() - 2] <
                  mmaInstrShape[0] ||
              tensorType.getShape()[tensorType.getRank() - 1] <
                  mmaInstrShape[1]) {
            return false;
          }
        }
      }

      if (auto convertOp = dyn_cast<ConvertLayoutOp>(op)) {
        Attribute dstEncoding =
            getEffectiveLayoutEncoding(convertOp.getType().getEncoding());
        if (auto mmaLayout = dyn_cast<NvidiaMmaEncodingAttr>(dstEncoding))
          return (mmaLayout.getVersionMajor() > 1) ? true
                                                   : mmaLayout == encoding;
        if (isa<triton::gpu::AMDMfmaEncodingAttr,
                triton::gpu::AMDWmmaEncodingAttr>(dstEncoding))
          return true;
        if (isa<triton::gpu::DotOperandEncodingAttr>(dstEncoding)) {
          if (auto mmaLayout = dyn_cast<NvidiaMmaEncodingAttr>(encoding)) {
            return mmaLayout.getVersionMajor() > 1;
          } else {
            assert((mlir::isa<triton::gpu::AMDMfmaEncodingAttr,
                              triton::gpu::AMDWmmaEncodingAttr>(encoding)));
            return true;
          }
        }
      }
      bool isMMAV3 =
          isa<NvidiaMmaEncodingAttr>(encoding) &&
          cast<NvidiaMmaEncodingAttr>(encoding).getVersionMajor() == 3;
      bool isAMDMMA = isa<AMDMfmaEncodingAttr, AMDWmmaEncodingAttr>(encoding);
      // A terminal local memory store accepts any register layout. Keep AMD MMA
      // producers anchored as well, avoiding a needless conversion before an
      // elementwise epilogue and LDS store. An initialized local_alloc lowers
      // through the same local-store path as local_store.
      if ((isMMAV3 || isAMDMMA) && isa<LocalAllocOp, LocalStoreOp>(op))
        return true;

      // A warp_predicate result is the lane-wise merge of its corresponding
      // init and yielded value. Follow those per-result carrier edges when
      // looking for a later conversion back to the MFMA accumulator layout.
      if (auto predicateOp = dyn_cast<WarpPredicateOp>(op)) {
        for (auto [init, result] :
             llvm::zip(predicateOp.getInits(), predicateOp.getResults())) {
          Operation *def = init.getDefiningOp();
          if ((init == currentValue || (def && forwardSlice.count(def))) &&
              seen.insert(result).second)
            queue.push_back(result);
        }
      }
      if (auto predicateYield = dyn_cast<PredicateYieldOp>(op)) {
        auto predicateOp = cast<WarpPredicateOp>(predicateYield->getParentOp());
        for (OpOperand &operand : predicateYield->getOpOperands()) {
          Operation *def = operand.get().getDefiningOp();
          Value result = predicateOp.getResult(operand.getOperandNumber());
          if ((operand.get() == currentValue ||
               (def && forwardSlice.count(def))) &&
              seen.insert(result).second)
            queue.push_back(result);
        }
      }

      auto yield = dyn_cast<scf::YieldOp>(op);
      if (!yield)
        continue;
      if (auto ifOp = dyn_cast<scf::IfOp>(yield->getParentOp())) {
        for (OpOperand &operand : yield->getOpOperands()) {
          Operation *def = operand.get().getDefiningOp();
          if (def &&
              (forwardSlice.count(def) || operand.get() == currentValue) &&
              (seen.insert(operand.get()).second == true))
            queue.push_back(ifOp.getResult(operand.getOperandNumber()));
        }
      }
      auto forOp = dyn_cast<scf::ForOp>(yield.getOperation()->getParentOp());
      if (!forOp)
        continue;
      for (OpOperand &operand : yield->getOpOperands()) {
        Operation *def = operand.get().getDefiningOp();
        if (def && (forwardSlice.count(def) || operand.get() == currentValue) &&
            (seen.insert(operand.get()).second == true))
          queue.push_back(forOp.getRegionIterArg(operand.getOperandNumber()));
      }
    }
  }
  return false;
}
// Facebook end

// Return true if the op is an op with a layout we don't want to change. We will
// propagate the layout starting from anchor ops.
bool isLayoutAnchor(Operation *op) {
  // Some frontend operations carry a layout-dependent semantic promise (for
  // example, a trusted per-thread vector-contiguity width). Retagging such an
  // operation would invalidate that promise.
  if (op->hasAttr("tlx.preserve_layout"))
    return true;

  // A user-pinned result (an encoding carrying PinnedEncodingTrait, e.g. TLX's
  // #tlx.user_layout) is a hard anchor regardless of the producing op: the user
  // explicitly chose that layout, so layout optimization must not rewrite it.
  for (Value result : op->getResults())
    if (auto rankedTy = dyn_cast<RankedTensorType>(result.getType()))
      if (containsPinnedEncoding(rankedTy.getEncoding()))
        return true;

  // Require is a hard user-selected layout boundary; release ends that
  // region and starts a new compiler-selected layout domain.
  if (isa<RequireLayoutOp, ReleaseLayoutOp>(op))
    return true;

  if (isa<DescriptorOpInterface>(op))
    return true;
  if (isa<LoadOp, StoreOp>(op))
    return isExpensiveLoadOrStore(op);
  // local_load is expensive as it reads from shared memory with specific layout
  if (isa<triton::gpu::LocalLoadOp>(op))
    return isExpensiveLocalLoad(op);
  if (isa<DotOp, DotScaledOp, nvidia_gpu::WarpGroupDotOp, AtomicOpInterface,
          triton::nvidia_gpu::TMEMLoadOp>(op) ||
      op->getName().getStringRef() == "tti.dot_i8")
    return true;
  if (hasEfficientLayout(op))
    return true;

  return false;
}

void LayoutPropagation::initAnchorLayout() {
  auto addAnchor = [&](Value v) {
    if (auto tensorType = dyn_cast<RankedTensorType>(v.getType())) {
      // Explicit requirements and legacy pinned encodings are unconditional
      // anchors. Do not let the ordinary MMA profitability heuristic suppress
      // a semantic constraint.
      if ((v.getDefiningOp() && isa<RequireLayoutOp>(v.getDefiningOp())) ||
          containsPinnedEncoding(tensorType.getEncoding())) {
        layouts.insert({v, LayoutInfo(tensorType.getEncoding())});
        return;
      }
      // Facebook begin
      // Workaround, don't popagate MMA layout unless there is a convert
      // back to mma further down to avoid generating reduction with MMA
      // layout that may have lower performance.
      // This can be improved with more aggressive backward propagation.
      Attribute physicalEncoding =
          getEffectiveLayoutEncoding(tensorType.getEncoding());
      if (isa<MmaEncodingTrait>(physicalEncoding) && v.getDefiningOp() &&
          !hasConvertToMMATransisitiveUse(v.getDefiningOp(),
                                          physicalEncoding)) {
        return;
      }
      // Facebook end
      layouts.insert({v, LayoutInfo(tensorType.getEncoding())});
    }
  };

  // Consider function args as anchors.  This makes it easier to write tests --
  // you can pass a tensor with an encoding as an arg, instead of explicitly
  // calling tt.load.
  for (auto arg : funcOp.getArguments()) {
    addAnchor(arg);
  }

  funcOp.walk([&](Operation *op) {
    if (isLayoutAnchor(op)) {
      for (auto result : op->getResults())
        addAnchor(result);
    }
  });
}

void LayoutPropagation::setEncoding(ValueRange values, LayoutInfo &info,
                                    SmallVector<Value> &changed,
                                    Operation *op) {
  for (Value value : values) {
    if (!isa<RankedTensorType>(value.getType()))
      continue;
    bool hasChanged = false;
    for (Attribute encoding : info.encodings) {
      // Wrappers describe the anchor's semantic constraint. Downstream layout
      // inference operates on the physical layout so the pin does not turn
      // every reached value into a new hard anchor.
      Attribute physicalEncoding = getEffectiveLayoutEncoding(encoding);
      Attribute dstEncoding;
      if (auto convertOp = dyn_cast<ConvertLayoutOp>(op);
          convertOp && !isPinnedConvertLayout(convertOp)) {
        // Try to remove the convert by making the dst encoding match the source
        // encoding.
        dstEncoding = physicalEncoding;
      } else {
        dstEncoding = inferDstEncoding(op, physicalEncoding);
      }
      if (dstEncoding)
        hasChanged |= layouts[value].insertEncoding(dstEncoding);
    }
    if (hasChanged)
      changed.push_back(value);
  }
}

SmallVector<Value> LayoutPropagation::propagateToUsers(Value value,
                                                       LayoutInfo &info) {
  SmallVector<Value> changed;
  auto propagateSameEncoding = [&](Value target) {
    if (!isa<RankedTensorType>(target.getType()))
      return;
    bool hasChanged = false;
    for (Attribute encoding : info.encodings)
      hasChanged |=
          layouts[target].insertEncoding(getEffectiveLayoutEncoding(encoding));
    if (hasChanged)
      changed.push_back(target);
  };
  for (OpOperand &use : value.getUses()) {
    Operation *user = use.getOwner();
    if (auto forOp = dyn_cast<scf::ForOp>(user)) {
      Value arg = forOp.getTiedLoopRegionIterArg(&use);
      Value result = forOp.getTiedLoopResult(&use);
      setEncoding({arg, result}, info, changed, user);
      continue;
    }
    if (auto whileOp = dyn_cast<scf::WhileOp>(user)) {
      Value arg = whileOp.getBeforeArguments()[use.getOperandNumber()];
      setEncoding({arg}, info, changed, user);
      continue;
    }
    if (auto yieldOp = dyn_cast<scf::YieldOp>(user)) {
      auto parent = yieldOp->getParentOp();
      SmallVector<Value> valuesToPropagate;
      // For scf.ForOp / scf.IfOp the yield's operand i corresponds 1:1 to
      // the parent's result i, so we can propagate directly.
      // For scf.WhileOp, the do-region yield feeds the before-block args
      // (handled via `whileOp.getBeforeArguments()[i]` below), NOT the
      // parent results. The parent result mapping is determined by
      // scf.condition and is handled correctly via the scf::ConditionOp
      // branch later in this function. Indexing parent results by the yield
      // operand number is incorrect for WhileOp: the index can be OOB (init
      // count > result count when scf.condition drops operands), and even
      // when in-bounds it may point to the wrong result because scf.condition
      // can drop/reorder operands relative to the before-arg order.
      if (isa<scf::ForOp, scf::IfOp>(parent))
        valuesToPropagate.push_back(parent->getResult(use.getOperandNumber()));
      if (auto forOp = dyn_cast<scf::ForOp>(parent))
        valuesToPropagate.push_back(
            forOp.getRegionIterArg(use.getOperandNumber()));
      if (auto whileOp = dyn_cast<scf::WhileOp>(parent))
        valuesToPropagate.push_back(
            whileOp.getBeforeArguments()[use.getOperandNumber()]);
      if (isa<scf::ForOp, scf::IfOp, scf::WhileOp>(parent))
        setEncoding(valuesToPropagate, info, changed, user);
      continue;
    }
    if (auto conditionOp = dyn_cast<scf::ConditionOp>(user)) {
      auto whileOp = cast<scf::WhileOp>(conditionOp->getParentOp());
      // Skip arg 0 as it is the condition.
      unsigned argIndex = use.getOperandNumber() - 1;
      Value afterArg = whileOp.getAfterArguments()[argIndex];
      Value result = whileOp->getResult(argIndex);
      setEncoding({afterArg, result}, info, changed, user);
      continue;
    }
    if (auto predicateOp = dyn_cast<WarpPredicateOp>(user)) {
      unsigned operandNumber = use.getOperandNumber();
      // Operand zero is the predicate; every later operand is an init tied to
      // the result at the preceding index.
      if (operandNumber > 0 && operandNumber - 1 < predicateOp.getNumResults())
        propagateSameEncoding(predicateOp.getResult(operandNumber - 1));
      continue;
    }
    if (auto predicateYield = dyn_cast<PredicateYieldOp>(user)) {
      auto predicateOp = cast<WarpPredicateOp>(predicateYield->getParentOp());
      unsigned operandNumber = use.getOperandNumber();
      if (operandNumber < predicateOp.getNumResults())
        propagateSameEncoding(predicateOp.getResult(operandNumber));
      continue;
    }
    if (auto dotWaitOp = dyn_cast<nvidia_gpu::WarpGroupDotWaitOp>(user)) {
      unsigned opIndex = use.getOperandNumber();
      Value result = dotWaitOp->getResult(opIndex);
      setEncoding(result, info, changed, user);
      continue;
    }
    if (auto gatherOp = dyn_cast<GatherOp>(user)) {
      // Propagate the layout through the indices only, and if the layout does
      // not have an efficient layout set.
      if (!gatherOp.getEfficientLayout() &&
          &use == &gatherOp.getIndicesMutable()) {
        setEncoding(gatherOp.getResult(), info, changed, user);
        continue;
      }
    }
    if (auto reshapeOp = dyn_cast<ReshapeOp>(user);
        reshapeOp && reshapeOp.getEfficientLayout())
      continue;
    if (isa<RequireLayoutOp, ReleaseLayoutOp>(user))
      continue;
    if (auto convertOp = dyn_cast<ConvertLayoutOp>(user)) {
      if (!isPinnedConvertLayout(convertOp))
        setEncoding(user->getResults(), info, changed, user);
      continue;
    }
    if (user->hasTrait<OpTrait::SameOperandsAndResultEncoding>() ||
        user->hasTrait<OpTrait::Elementwise>() ||
        isa<BroadcastOp, ReduceOp, ExpandDimsOp, ReshapeOp, TransOp, JoinOp,
            SplitOp>(user)) {
      setEncoding(user->getResults(), info, changed, user);
      continue;
    }
  }
  return changed;
}

void LayoutPropagation::propagateLayout() {
  SmallVector<Value> queue;
  for (auto it : layouts) {
    queue.push_back(it.first);
  }
  while (!queue.empty()) {
    Value currentValue = queue.back();
    LayoutInfo info = layouts[currentValue];
    queue.pop_back();
    SmallVector<Value> changed = propagateToUsers(currentValue, info);

    LLVM_DEBUG({
      DBGS() << "propagateLayout considering " << currentValue << ", which has "
             << info.encodings.size() << " candidate encoding(s):\n";
      for (Attribute encoding : info.encodings)
        DBGS() << "  " << encoding << "\n";
      DBGS() << "changed: " << changed.size() << "\n";
    });

    queue.insert(queue.end(), changed.begin(), changed.end());
  }
}

static unsigned estimateConvertScratchCost(Value value, Attribute encoding) {
  Operation *op = value.getDefiningOp();
  if (!op)
    return 0;
  Attribute physicalEncoding = getEffectiveLayoutEncoding(encoding);
  auto encTrait = dyn_cast<LayoutEncodingTrait>(physicalEncoding);
  unsigned cost = 0;
  for (Value operand : op->getOperands()) {
    auto srcTy = dyn_cast<RankedTensorType>(operand.getType());
    if (!srcTy)
      continue;
    Attribute srcEnc = getEffectiveLayoutEncoding(srcTy.getEncoding());
    if (!srcEnc || srcEnc == physicalEncoding)
      continue;
    if (encTrait && srcTy.getRank() != encTrait.getRank())
      continue;
    srcTy = srcTy.cloneWithEncoding(srcEnc);
    auto dstTy = srcTy.cloneWithEncoding(physicalEncoding);
    // Leave force_shuffle absent so this detached op models the default path.
    OperationState state(op->getLoc(), ConvertLayoutOp::getOperationName());
    state.addOperands(operand);
    state.addTypes(dstTy);
    Operation *hypotheticalOp = Operation::create(state);
    auto cvt = cast<ConvertLayoutOp>(hypotheticalOp);
    // A mixed-radix convert is sized by its plan, as the allocator sizes it.
    if (auto bytes = getMixedRadixConversionScratchBytes(cvt)) {
      hypotheticalOp->destroy();
      cost += *bytes;
      continue;
    }
    bool needsSharedMemory = cvtNeedsSharedMemory(cvt);
    hypotheticalOp->destroy();
    if (needsSharedMemory) {
      unsigned elems = getNumScratchElemsSwizzledCvt(srcTy, dstTy);
      cost += elems * getElementBitWidth(srcTy) / 8;
    }
  }
  return cost;
}

// Compute a score for a layout to guide conflict resolution.
// Based on per-thread contiguity (vectorization) for both blocked and linear
// encodings. Higher score is preferred — layouts with more contiguous elements
// per thread allow better vectorized memory access (ld.shared, st.shared).
static int64_t getLayoutScore(Attribute encoding) {
  encoding = getEffectiveLayoutEncoding(encoding);
  SmallVector<unsigned> sizePerThread;
  if (auto blocked = dyn_cast<BlockedEncodingAttr>(encoding)) {
    sizePerThread = SmallVector<unsigned>(blocked.getSizePerThread());
  } else if (auto linear = dyn_cast<LinearEncodingAttr>(encoding)) {
    // Not getSizePerThread(): it canonicalizes away any trailing register
    // bases that tile a whole tensor dimension, treating them as reps. A
    // tmem_load layout holding a full 128-wide row per thread therefore
    // reports [1, 1] and loses to a narrow blocked layout, which is the
    // opposite of what this heuristic wants.
    sizePerThread = linear.getContigPerThread();
  }
  if (sizePerThread.empty())
    return 0;
  int64_t score = 1;
  for (auto size : sizePerThread) {
    score *= size;
  }
  return score;
}

// Estimate the number of contiguous atomic elements for a candidate layout.
// AxisInfo is multidimensional, so evaluate it along the candidate layout's
// register-contiguous dimension instead of treating sizePerThread as a scalar.
static int64_t
getAccessContiguousWidth(Value ptr, Value mask, Attribute encoding,
                         ModuleAxisInfoAnalysis &axisInfoAnalysis);

static int64_t
getAtomicContiguousWidth(Value value, Attribute encoding,
                         ModuleAxisInfoAnalysis &axisInfoAnalysis) {
  Operation *op = value.getDefiningOp();
  if (!op || !isa<AtomicRMWOp, AtomicCASOp>(op))
    return 0;
  if (auto atomicRmw = dyn_cast<AtomicRMWOp>(op))
    return getAccessContiguousWidth(atomicRmw.getPtr(), atomicRmw.getMask(),
                                    encoding, axisInfoAnalysis);
  return getAccessContiguousWidth(cast<AtomicCASOp>(op).getPtr(), Value(),
                                  encoding, axisInfoAnalysis);
}

// The vector width, in elements, of a memory access through `ptr` (and
// `mask`) if the access is made in `encoding`.
static int64_t
getAccessContiguousWidth(Value ptr, Value mask, Attribute encoding,
                         ModuleAxisInfoAnalysis &axisInfoAnalysis) {
  encoding = getEffectiveLayoutEncoding(encoding);
  auto ptrTy = dyn_cast<RankedTensorType>(ptr.getType());
  auto *ptrAxisInfo = axisInfoAnalysis.getAxisInfo(ptr);
  if (!ptrTy || !ptrAxisInfo)
    return 0;

  ptrTy =
      ptrTy.cloneWithEncoding(getEffectiveLayoutEncoding(ptrTy.getEncoding()));
  auto candidateTy = ptrTy.cloneWithEncoding(encoding);
  auto order = getOrder(candidateTy);
  auto contigPerThread = getContigPerThread(candidateTy);
  if (order.empty() || order[0] >= contigPerThread.size() ||
      order[0] >= static_cast<unsigned>(ptrAxisInfo->getRank()))
    return 0;

  unsigned contiguousDim = order[0];
  Type elemTy = ptrTy.getElementType();
  if (auto pointerTy = dyn_cast<PointerType>(elemTy))
    elemTy = pointerTy.getPointeeType();
  unsigned elemBitWidth = elemTy.getIntOrFloatBitWidth();
  unsigned elemBytes = std::max<unsigned>(elemBitWidth / 8, 1);
  int64_t ptrAlignment = std::max<int64_t>(
      ptrAxisInfo->getDivisibility(contiguousDim) / elemBytes, 1);
  int64_t width = std::min<int64_t>(
      contigPerThread[contiguousDim],
      std::min(ptrAxisInfo->getContiguity(contiguousDim), ptrAlignment));

  if (mask) {
    auto *maskAxisInfo = axisInfoAnalysis.getAxisInfo(mask);
    if (!maskAxisInfo ||
        contiguousDim >= static_cast<unsigned>(maskAxisInfo->getRank()))
      return 1;
    width = std::min<int64_t>(
        width, std::max<int64_t>(maskAxisInfo->getConstancy(contiguousDim), 1));
  }
  int64_t maxVectorWidth = std::max<unsigned>(128 / elemBitWidth, 1);
  return std::min(std::max<int64_t>(width, 1), maxVectorWidth);
}

// The first component captures operation-specific vectorization and the second
// preserves the existing total-elements-per-thread heuristic as a tiebreaker.
static std::pair<int64_t, int64_t>
getLayoutScore(Value value, Attribute encoding,
               ModuleAxisInfoAnalysis *axisInfoAnalysis) {
  int64_t elementsPerThread = getLayoutScore(encoding);
  if (axisInfoAnalysis && value.getDefiningOp() &&
      isa<AtomicRMWOp, AtomicCASOp>(value.getDefiningOp()))
    return {getAtomicContiguousWidth(value, encoding, *axisInfoAnalysis),
            elementsPerThread};
  return {elementsPerThread, 0};
}

// Bytes of a tensor value, or 0 if it is not a tensor. getElementBitWidth, not
// getElementTypeBitWidth: !tt.ptr is neither int nor float, so asking a pointer
// tensor for its element bit width is UB. Rounds up so a sub-byte tensor is
// never mistaken for one that needs no relayout at all.
static int64_t tensorBytes(Value v) {
  auto ty = dyn_cast<RankedTensorType>(v.getType());
  if (!ty)
    return 0;
  int64_t elems = 1;
  for (int64_t d : ty.getShape())
    elems *= d;
  return (elems * getElementBitWidth(ty) + 7) / 8;
}

// Does `op` carry no layout preference of its own -- i.e. will it accept
// whatever encoding its neighbours settle on? Same op set
// `canPropagateSrcEncodingThroughUsers` propagates through.
static bool isLayoutTransparent(Operation *op) {
  if (!op)
    return false;
  return op->hasTrait<OpTrait::Elementwise>() ||
         isa<arith::ExtFOp, arith::TruncFOp, arith::ExtUIOp, arith::ExtSIOp,
             arith::TruncIOp, arith::SIToFPOp, arith::FPToSIOp,
             arith::BitcastOp>(op);
}

// A descriptor load lowers to a TMA copy into shared memory followed by a
// local_load, and that local_load can read the buffer into any distributed
// layout. A convert_layout of the load's result therefore folds into the
// local_load and costs no relayout. The same holds through the ext / broadcast
// / expand_dims ops that hoistConvertOnTopOfExtOrBroadcast moves a convert
// above. Backward rematerialization cannot rebuild a descriptor load in a new
// layout, so the convert does not reach the load through any other op.
static bool isHoistableExtOrBroadcast(Operation *op) {
  if (isa<arith::ExtSIOp, arith::ExtUIOp, arith::ExtFOp, BroadcastOp,
          ExpandDimsOp>(op))
    return true;
  if (auto fpToFp = dyn_cast<FpToFpOp>(op))
    return getElementBitWidth(
               cast<RankedTensorType>(fpToFp.getSrc().getType())) <
           getElementBitWidth(cast<RankedTensorType>(fpToFp.getType()));
  return false;
}

static bool isRelayoutFreeDescriptorLoad(Value v, Attribute encoding) {
  if (!isa<DistributedEncodingTrait>(getEffectiveLayoutEncoding(encoding)))
    return false;
  while (Operation *def = v.getDefiningOp()) {
    if (isa<DescriptorLoadOp>(def))
      return true;
    if (auto cvt = dyn_cast<ConvertLayoutOp>(def)) {
      if (isPinnedConvertLayout(cvt))
        return false;
      v = cvt.getSrc();
      continue;
    }
    if (!isHoistableExtOrBroadcast(def))
      return false;
    v = def->getOperand(0);
  }
  return false;
}

// Bytes a convert of `v` moves once hoistConvertOnTopOfExtOrBroadcast has moved
// it above the ext / broadcast / expand_dims that produced `v`: a broadcast row
// or column is charged its own size, and a widened value its narrow source.
// Splats of a scalar or a constant are rematerialized where they are needed.
// Like isRelayoutFreeDescriptorLoad, this assumes the hoist happens; when it
// declines, the convert stays below the op and moves all of `v`.
static int64_t relayoutBytes(Value v) {
  while (Operation *def = v.getDefiningOp()) {
    if (isa<SplatOp>(def))
      return 0;
    if (auto cst = dyn_cast<arith::ConstantOp>(def))
      if (isa<SplatElementsAttr>(cst.getValue()))
        return 0;
    if (!isHoistableExtOrBroadcast(def))
      break;
    v = def->getOperand(0);
  }
  return tensorBytes(v);
}

// Estimate the relayout traffic from committing `value` to `encoding`: every
// neighbour that cannot supply `encoding` needs a convert_layout.
//
// Returns {peak, total}. Peak distinguishes one oversized relayout (an f32
// accumulator held live across a convert, which spills) from many small ones,
// which total alone cannot.
//
// `candidates` must be a snapshot taken before any conflict is resolved.
// Neighbour types still carry the anchor layout mid-propagation, and the live
// map collapses to a singleton as each value is resolved, so reading either
// would make the result depend on iteration order. `resolved` holds the
// encodings already chosen for values resolved earlier; resolveConflicts fills
// it, in program order, only in TMEM kernels.
//
// A user is judged to accept `encoding` when one of its results can supply it.
// That is exact for elementwise chains and approximate elsewhere -- notably a
// user with no tensor results always charges `value`. That charge does not vary
// with `encoding`, so it can push a peak comparison into a tie but cannot
// reorder candidates.
// Does `value` combine a tile with a broadcast operand at least 4x smaller,
// e.g. a [M, N] tile scaled by a broadcast [1, N] row? The original cost model
// treats the tile's elementwise chain as free to move, so it converts the
// whole tile to the row's layout instead of converting the row.
static bool combinesTileWithSmallBroadcast(Value value) {
  Operation *def = value.getDefiningOp();
  auto type = dyn_cast<RankedTensorType>(value.getType());
  if (!def || !type)
    return false;
  for (Value operand : def->getOperands()) {
    Value v = operand;
    while (Operation *producer = v.getDefiningOp()) {
      if (auto broadcast = dyn_cast<BroadcastOp>(producer)) {
        if (broadcast.getSrc().getType().getNumElements() * 4 <=
            type.getNumElements())
          return true;
        break;
      }
      if (!isa<ConvertLayoutOp>(producer) &&
          !isHoistableExtOrBroadcast(producer))
        break;
      v = producer->getOperand(0);
    }
  }
  return false;
}

static std::pair<int64_t, int64_t> estimateRelayout(
    Value value, Attribute encoding,
    const llvm::DenseMap<Value, llvm::SmallSetVector<Attribute, 8>> &candidates,
    const llvm::DenseMap<Value, Attribute> &resolved) {
  llvm::DenseMap<Value, bool> memo;
  bool depthCut = false;
  std::function<bool(Value, unsigned)> canSupply = [&](Value v,
                                                       unsigned depth) {
    // Only a direct neighbour's convert can be folded into a descriptor load:
    // a chain computed from the load is rematerialized from the load, which
    // backward rematerialization cannot do.
    if (depth == 0 && isRelayoutFreeDescriptorLoad(v, encoding))
      return true;
    // A neighbour whose conflict is already resolved supplies only the
    // encoding it was resolved to.
    if (auto r = resolved.find(v); r != resolved.end())
      return hasSameEffectiveLayout(r->second, encoding);
    auto it = candidates.find(v);
    if (it == candidates.end()) {
      auto ty = dyn_cast<RankedTensorType>(v.getType());
      return ty && hasSameEffectiveLayout(ty.getEncoding(), encoding);
    }
    if (llvm::any_of(it->second, [&](Attribute candidate) {
          return hasSameEffectiveLayout(candidate, encoding);
        }))
      return true;
    // A single-candidate neighbour holds one encoding only because
    // propagation reached it once, not because it needs that one. If it is
    // layout-transparent, the convert next to it can be rematerialized up the
    // chain, so it is not a wall. That only works if every operand of the
    // chain can be rematerialized too: a chain rooted at an anchor (a
    // tmem_load, a load, a descriptor load) still needs a convert, just
    // further up. Operands propagation never reached (index math, constants)
    // carry no anchored layout and are rematerialized.
    Operation *def = v.getDefiningOp();
    if (it->second.size() != 1 || !isLayoutTransparent(def))
      return false;
    if (depth >= 16) {
      depthCut = true;
      return false;
    }
    if (auto m = memo.find(v); m != memo.end())
      return m->second;
    bool ok = llvm::all_of(def->getOperands(), [&](Value operand) {
      if (!isa<RankedTensorType>(operand.getType()) ||
          !candidates.count(operand))
        return true;
      return canSupply(operand, depth + 1);
    });
    if (ok || !depthCut)
      memo[v] = ok;
    return ok;
  };

  int64_t peak = 0, total = 0;
  auto account = [&](Value v) {
    int64_t b = relayoutBytes(v);
    peak = std::max(peak, b);
    total += b;
  };

  if (Operation *def = value.getDefiningOp())
    for (Value operand : def->getOperands())
      if (isa<RankedTensorType>(operand.getType()) && !canSupply(operand, 0))
        account(operand);

  // One convert of `value` serves every user that wants a different layout.
  auto userCanSupply = [&](Value r) {
    if (resolved.count(r))
      return hasSameEffectiveLayout(resolved.lookup(r), encoding);
    return canSupply(r, 0);
  };
  for (Operation *user : value.getUsers()) {
    // A reduction takes its operand's layout: its result is the slice of it.
    if (isa<ReduceOp>(user))
      continue;
    if (llvm::any_of(user->getResults(), userCanSupply))
      continue;
    account(value);
    break;
  }
  return {peak, total};
}

// The cost model used for kernels without a TMEM accumulator.
static std::pair<int64_t, int64_t> estimateRelayoutLegacy(
    Value value, Attribute encoding,
    const llvm::DenseMap<Value, llvm::SmallSetVector<Attribute, 8>>
        &candidates) {
  auto canSupply = [&](Value v) {
    auto it = candidates.find(v);
    if (it != candidates.end()) {
      if (llvm::any_of(it->second, [&](Attribute candidate) {
            return hasSameEffectiveLayout(candidate, encoding);
          }))
        return true;
      // A single-candidate neighbour holds one encoding only because
      // propagation reached it once, not because it needs that one. If it is
      // layout-transparent it will follow whatever its neighbours settle on, so
      // charging it is a convert that never materializes -- and, worse, it
      // walls the chain off at an arbitrary point. An anchor (a load, a
      // tmem_load, a dot) genuinely is fixed and must still be charged.
      return it->second.size() == 1 && isLayoutTransparent(v.getDefiningOp());
    }
    auto ty = dyn_cast<RankedTensorType>(v.getType());
    return ty && hasSameEffectiveLayout(ty.getEncoding(), encoding);
  };

  int64_t peak = 0, total = 0;
  auto account = [&](Value v) {
    int64_t b = tensorBytes(v);
    peak = std::max(peak, b);
    total += b;
  };

  if (Operation *def = value.getDefiningOp())
    for (Value operand : def->getOperands())
      if (isa<RankedTensorType>(operand.getType()) && !canSupply(operand))
        account(operand);

  // One convert of `value` serves every user that wants a different layout.
  for (Operation *user : value.getUsers()) {
    if (llvm::any_of(user->getResults(), [&](Value r) { return canSupply(r); }))
      continue;
    account(value);
    break;
  }
  return {peak, total};
}

static bool isMmaFamilyEncoding(Attribute encoding) {
  encoding = getEffectiveLayoutEncoding(encoding);
  if (isa<MmaEncodingTrait>(encoding))
    return true;
  if (auto slice = dyn_cast<SliceEncodingAttr>(encoding))
    return isMmaFamilyEncoding(slice.getParent());
  if (auto dot = dyn_cast<DotOperandEncodingAttr>(encoding))
    return isMmaFamilyEncoding(dot.getParent());
  return false;
}

static FailureOr<Attribute>
projectToPredicateEncoding(RankedTensorType valueType,
                           RankedTensorType predicateType) {
  if (valueType.getRank() < predicateType.getRank() ||
      !llvm::equal(predicateType.getShape(),
                   valueType.getShape().take_front(predicateType.getRank())))
    return failure();

  Attribute encoding = getEffectiveLayoutEncoding(valueType.getEncoding());
  if (!isa<DistributedEncodingTrait>(encoding))
    return failure();
  for (int rank = valueType.getRank(); rank > predicateType.getRank(); --rank)
    encoding = SliceEncodingAttr::get(valueType.getContext(), rank - 1,
                                      cast<DistributedEncodingTrait>(encoding));
  return encoding;
}

// A non-wave-uniform warp_predicate restricts AMD EXEC while its body runs.
// Any layout conversion that communicates across lanes may lower through LDS
// and a CTA barrier, so choosing layouts independently for values in the body
// can create an illegal conversion after otherwise valid local decisions.
//
// Resolve each predicate as one layout island before ordinary conflict
// ranking: choose body-native encodings for the carried groups, project their
// lane ownership to the tensor predicate, force the transparent body slices to
// those encodings, and record the boundary types used during rewriting.  The
// rewrite then converts captures before EXEC is restricted and restores
// externally required result layouts after reconvergence.
LogicalResult LayoutPropagation::resolveWarpPredicateIslands() {
  WalkResult walkResult = funcOp.walk([&](WarpPredicateOp predicateOp) {
    bool effectivelyWaveUniform = isEffectivelyWaveUniform(predicateOp);
    if (effectivelyWaveUniform && lookupNumWarps(predicateOp) == 1)
      return WalkResult::advance();
    if (effectivelyWaveUniform) {
      // Wave-uniform EXEC makes warp shuffles safe, but waves may still take
      // different paths. Resolve boundaries that need CTA-wide shared-memory
      // communication instead of leaving a barrier under the predicate.
      bool needsIsland = false;
      predicateOp.getRegion().walk<WalkOrder::PreOrder>([&](Operation *nested) {
        if (nested != predicateOp.getOperation() &&
            isa<WarpPredicateOp>(nested))
          return WalkResult::skip();
        if (auto convert = dyn_cast<ConvertLayoutOp>(nested)) {
          auto srcType = cast<RankedTensorType>(convert.getSrc().getType());
          auto dstType = cast<RankedTensorType>(convert.getType());
          needsIsland |= conversionNeedsSharedMemory(srcType, dstType);
        } else if (auto require = dyn_cast<RequireLayoutOp>(nested)) {
          auto srcType = cast<RankedTensorType>(require.getSrc().getType());
          auto dstType = cast<RankedTensorType>(require.getType());
          needsIsland |= conversionNeedsSharedMemory(srcType, dstType);
        } else if (auto release = dyn_cast<ReleaseLayoutOp>(nested)) {
          auto srcType = cast<RankedTensorType>(release.getSrc().getType());
          auto dstType = cast<RankedTensorType>(release.getType());
          needsIsland |= conversionNeedsSharedMemory(srcType, dstType);
        } else if (auto reshape = dyn_cast<ReshapeOp>(nested);
                   reshape &&
                   (hasDeferredTlxEncoding(reshape.getSrc().getType()) ||
                    hasDeferredTlxEncoding(reshape.getType()))) {
          auto srcType = cast<RankedTensorType>(reshape.getSrc().getType());
          auto dstType = cast<RankedTensorType>(reshape.getType());
          Attribute srcEncoding =
              getEffectiveLayoutEncoding(srcType.getEncoding());
          Attribute inferred = inferDstEncoding(reshape, srcEncoding);
          if (inferred) {
            auto inferredType = dstType.cloneWithEncoding(inferred);
            needsIsland |= conversionNeedsSharedMemory(inferredType, dstType);
          }
        }
        return needsIsland ? WalkResult::interrupt() : WalkResult::advance();
      });
      if (!needsIsland)
        return WalkResult::advance();
    }

    auto yieldOp = dyn_cast<PredicateYieldOp>(
        predicateOp.getRegion().front().getTerminator());
    if (!yieldOp)
      return WalkResult::advance();

    // Forcing a wave-uniform island is an optimization: ordinary RLC may handle
    // a complex body better, and final AMD lowering rejects any shared-memory
    // conversion that remains under divergent waves. Keep the attempt
    // transactional so a conflict can fall back without leaking constraints.
    std::optional<decltype(layouts)> savedLayouts;
    std::optional<decltype(forcedWarpPredicateEncodings)> savedForcedEncodings;
    std::optional<decltype(forcedWarpPredicatePredicates)>
        savedForcedPredicates;
    if (effectivelyWaveUniform) {
      savedLayouts.emplace(layouts);
      savedForcedEncodings.emplace(forcedWarpPredicateEncodings);
      savedForcedPredicates.emplace(forcedWarpPredicatePredicates);
    }

    auto predicateType =
        dyn_cast<RankedTensorType>(predicateOp.getPredicate().getType());
    SmallVector<Value> bodyRoots;
    SmallVector<Attribute> bodyEncodings;
    SmallVector<std::optional<Attribute>> projectedEncodings;

    // Prefer structural MMA-family ownership already present in the body or
    // result candidates.  Falling back to the body's current encoding avoids
    // inventing a new ownership solely for the predicate boundary.
    auto chooseBodyEncoding = [&](Value bodyRoot, Value result) {
      auto chooseFromCandidates = [&](Value value) -> Attribute {
        auto it = layouts.find(value);
        if (it == layouts.end())
          return {};
        for (Attribute candidate : it->second.encodings)
          if (isMmaFamilyEncoding(candidate))
            return getEffectiveLayoutEncoding(candidate);
        return {};
      };
      if (Attribute encoding = chooseFromCandidates(bodyRoot))
        return encoding;
      if (Attribute encoding = chooseFromCandidates(result))
        return encoding;
      return getEffectiveLayoutEncoding(
          cast<RankedTensorType>(bodyRoot.getType()).getEncoding());
    };

    for (auto [result, yielded] :
         llvm::zip(predicateOp.getResults(), yieldOp.getValues())) {
      auto resultType = dyn_cast<RankedTensorType>(result.getType());
      auto yieldedType = dyn_cast<RankedTensorType>(yielded.getType());
      if (!resultType || !yieldedType) {
        bodyRoots.push_back(yielded);
        bodyEncodings.push_back({});
        projectedEncodings.push_back(std::nullopt);
        continue;
      }

      // A one-use conversion directly yielded by the region is a restoration
      // boundary, not body computation.  Select the island from its source so
      // the conversion can be recreated after waves reconverge.
      Value bodyRoot = yielded;
      if (auto boundary = yielded.getDefiningOp<ConvertLayoutOp>();
          boundary && boundary->hasOneUse()) {
        bodyRoot = boundary.getSrc();
      } else if (auto release = yielded.getDefiningOp<ReleaseLayoutOp>();
                 release && release->hasOneUse()) {
        // Finalization lowers a non-identity release to convert_layout. Treat a
        // yielded release as that future boundary now, while RLC can still move
        // the conversion after EXEC reconverges.
        bodyRoot = release.getSrc();
      }
      auto bodyRootType = cast<RankedTensorType>(bodyRoot.getType());
      Attribute bodyEncoding = chooseBodyEncoding(bodyRoot, result);
      bodyRoots.push_back(bodyRoot);
      bodyEncodings.push_back(bodyEncoding);

      std::optional<Attribute> projected;
      if (predicateType) {
        auto nativeType = bodyRootType.cloneWithEncoding(bodyEncoding);
        if (FailureOr<Attribute> encoding =
                projectToPredicateEncoding(nativeType, predicateType);
            succeeded(encoding))
          projected = *encoding;
      }
      projectedEncodings.push_back(projected);
    }

    auto isInsideRestrictedExec = [](Value value) {
      Operation *scope = value.getDefiningOp();
      scope =
          scope ? scope->getParentOp() : value.getParentBlock()->getParentOp();
      for (Operation *op = scope; op; op = op->getParentOp()) {
        if (auto predicate = dyn_cast<WarpPredicateOp>(op);
            predicate && !predicate.getWaveUniform().value_or(false))
          return true;
      }
      return false;
    };

    auto layoutsAreEquivalent = [](RankedTensorType type, Attribute lhs,
                                   Attribute rhs, bool ignoreRegisterOrder) {
      auto withEncoding = [&](Attribute encoding) {
        return type.cloneWithEncoding(getEffectiveLayoutEncoding(encoding));
      };
      LinearLayout lhsLayout = toLinearLayout(withEncoding(lhs));
      LinearLayout rhsLayout = toLinearLayout(withEncoding(rhs));
      return ignoreRegisterOrder
                 ? isLayoutEquivalentIgnoringRegisterOrder(lhsLayout, rhsLayout)
                 : lhsLayout == rhsLayout;
    };

    auto isUnsafeAtDefinition = [&](Value value, Attribute requested) {
      auto valueType = cast<RankedTensorType>(value.getType());
      Attribute current = getEffectiveLayoutEncoding(valueType.getEncoding());
      requested = getEffectiveLayoutEncoding(requested);
      auto sourceType = valueType.cloneWithEncoding(current);
      auto resultType = valueType.cloneWithEncoding(requested);
      Operation *scope = value.getDefiningOp();
      scope =
          scope ? scope->getParentOp() : value.getParentBlock()->getParentOp();
      for (Operation *op = scope; op; op = op->getParentOp()) {
        auto enclosing = dyn_cast<WarpPredicateOp>(op);
        if (!enclosing)
          continue;
        if (!isEffectivelyWaveUniform(enclosing) ||
            (lookupNumWarps(enclosing) > 1 &&
             conversionNeedsSharedMemory(sourceType, resultType)))
          return true;
      }
      return false;
    };

    auto recordForcedEncoding =
        [&](Value value, Attribute requested, bool ignoreRegisterOrder,
            bool preferRequested = false) -> FailureOr<Attribute> {
      auto type = cast<RankedTensorType>(value.getType());
      requested = getEffectiveLayoutEncoding(requested);
      if (auto forced = forcedWarpPredicateEncodings.find(value);
          forced != forcedWarpPredicateEncodings.end()) {
        if (!layoutsAreEquivalent(type, forced->second, requested,
                                  ignoreRegisterOrder))
          return failure();
        Attribute selected = preferRequested ? requested : forced->second;
        forced->second = selected;
        layouts[value].insertEncoding(selected);
        return selected;
      }
      forcedWarpPredicateEncodings[value] = requested;
      layouts[value].insertEncoding(requested);
      return requested;
    };

    bool conflict = false;
    std::function<FailureOr<Attribute>(Value, Attribute, bool)> forceSlice =
        [&](Value value, Attribute requested,
            bool ignoreRegisterOrder) -> FailureOr<Attribute> {
      auto valueType = dyn_cast<RankedTensorType>(value.getType());
      if (!valueType)
        return requested;
      requested = getEffectiveLayoutEncoding(requested);

      // Captures outside restricted EXEC are island inputs: rewriting can
      // materialize their encoding before entering the region. A predicate
      // produced inside an enclosing non-wave-uniform island cannot be
      // converted there, so force its transparent producer slice instead.
      Region *valueRegion = value.getParentRegion();
      bool captured = valueRegion != &predicateOp.getRegion() &&
                      !predicateOp.getRegion().isAncestor(valueRegion);
      if (captured && !isUnsafeAtDefinition(value, requested))
        return requested;

      Attribute current = getEffectiveLayoutEncoding(valueType.getEncoding());
      Operation *producer = value.getDefiningOp();
      if (producer && producer->hasAttr("tlx.preserve_layout")) {
        if (!layoutsAreEquivalent(valueType, current, requested,
                                  /*ignoreRegisterOrder=*/false))
          return failure();
        return recordForcedEncoding(value, current,
                                    /*ignoreRegisterOrder=*/false,
                                    /*preferRequested=*/true);
      }

      Attribute candidate = requested;
      if (ignoreRegisterOrder &&
          layoutsAreEquivalent(valueType, current, requested,
                               /*ignoreRegisterOrder=*/true))
        candidate = current;
      bool pinned = containsPinnedEncoding(valueType.getEncoding());
      if (pinned) {
        if (!layoutsAreEquivalent(valueType, current, requested,
                                  ignoreRegisterOrder))
          return failure();
        candidate = current;
      }

      FailureOr<Attribute> selected =
          recordForcedEncoding(value, candidate, ignoreRegisterOrder,
                               /*preferRequested=*/pinned);
      if (failed(selected))
        return failure();

      // Finalization turns a non-identity release into convert_layout after the
      // last RLC pass. Under restricted EXEC, force its source to the selected
      // result encoding now so the release finalizes to an identity.
      if (auto release = dyn_cast_or_null<ReleaseLayoutOp>(producer)) {
        if (failed(forceSlice(release.getSrc(), *selected,
                              /*ignoreRegisterOrder=*/false)))
          return failure();
        return *selected;
      }

      // A deferred wrapper or its early-resolved require boundary can expose a
      // reshape inference mismatch. Force the inverse source encoding now so
      // that repair does not create a conversion under restricted EXEC.
      if (auto reshape = dyn_cast_or_null<ReshapeOp>(producer)) {
        Attribute operandEncoding = inferSrcEncoding(reshape, *selected);
        if (!operandEncoding ||
            failed(forceSlice(reshape.getSrc(), operandEncoding,
                              /*ignoreRegisterOrder=*/false)))
          return failure();
        return *selected;
      }

      if (layoutsAreEquivalent(valueType, current, *selected,
                               /*ignoreRegisterOrder=*/false))
        return *selected;

      // Only recurse through operations whose layout can be changed without
      // changing ownership-sensitive semantics. Structural and shape-changing
      // operations stop the slice unless they already have the selected layout.
      auto convert = dyn_cast_or_null<ConvertLayoutOp>(producer);
      bool transparent =
          producer && (producer->hasTrait<OpTrait::Elementwise>() ||
                       (convert && !isPinnedConvertLayout(convert)));
      if (producer && !transparent)
        return failure();
      if (!transparent)
        return *selected;

      Attribute operandEncoding =
          convert ? *selected : inferSrcEncoding(producer, *selected);
      if (!operandEncoding)
        return failure();
      for (Value operand : producer->getOperands()) {
        if (!isa<RankedTensorType>(operand.getType()))
          continue;
        if (failed(forceSlice(operand, operandEncoding, ignoreRegisterOrder)))
          return failure();
      }
      return *selected;
    };

    auto synchronizeBoundaryEncoding =
        [&](Value value, Attribute requested) -> LogicalResult {
      auto type = cast<RankedTensorType>(value.getType());
      requested = getEffectiveLayoutEncoding(requested);
      if (auto forced = forcedWarpPredicateEncodings.find(value);
          forced != forcedWarpPredicateEncodings.end() &&
          !layoutsAreEquivalent(type, forced->second, requested,
                                /*ignoreRegisterOrder=*/false))
        return failure();
      forcedWarpPredicateEncodings[value] = requested;
      layouts[value].insertEncoding(requested);
      return success();
    };

    // Internal layout boundaries may not feed a carried result, so seed their
    // producer slices explicitly. Otherwise a side-effect-only body can retain
    // an unsafe conversion even though the pre-scan selected it as an island.
    struct PendingHoist {
      Operation *before;
      ConvertLayoutOp convert;
      Attribute encoding;
    };
    SmallVector<Operation *> internalBoundaries;
    SmallVector<PendingHoist> pendingHoists;
    predicateOp.getRegion().walk<WalkOrder::PreOrder>([&](Operation *nested) {
      if (nested != predicateOp.getOperation() && isa<WarpPredicateOp>(nested))
        return WalkResult::skip();
      if (isa<RequireLayoutOp, ConvertLayoutOp>(nested))
        internalBoundaries.push_back(nested);
      return WalkResult::advance();
    });

    // Consumer boundaries decide the island encoding. Process them backwards
    // so an unpinned A -> B -> C chain is forced to C instead of treating B as
    // a competing constraint.
    for (Operation *boundary : llvm::reverse(internalBoundaries)) {
      Value source;
      Value result;
      if (auto require = dyn_cast<RequireLayoutOp>(boundary)) {
        source = require.getSrc();
        result = require.getResult();
      } else {
        auto convert = cast<ConvertLayoutOp>(boundary);
        // A one-use conversion yielded directly from the predicate is a
        // restoration boundary handled by carrier resolution below.
        if (convert->hasOneUse() &&
            *convert->getUsers().begin() == yieldOp.getOperation())
          continue;
        source = convert.getSrc();
        result = convert.getResult();
      }

      auto sourceType = cast<RankedTensorType>(source.getType());
      auto resultType = cast<RankedTensorType>(result.getType());
      bool changesLayout = !layoutsAreEquivalent(
          sourceType, sourceType.getEncoding(), resultType.getEncoding(),
          /*ignoreRegisterOrder=*/false);
      bool needsRoot = changesLayout &&
                       (!effectivelyWaveUniform ||
                        conversionNeedsSharedMemory(sourceType, resultType));
      if (!needsRoot)
        continue;

      Attribute encoding = getEffectiveLayoutEncoding(resultType.getEncoding());
      if (auto forced = forcedWarpPredicateEncodings.find(result);
          forced != forcedWarpPredicateEncodings.end())
        encoding = forced->second;
      FailureOr<Attribute> selected =
          forceSlice(source, encoding, /*ignoreRegisterOrder=*/false);
      if (failed(selected) ||
          failed(synchronizeBoundaryEncoding(result, *selected))) {
        conflict = true;
        break;
      }

      Region *sourceRegion = source.getParentRegion();
      bool captured = sourceRegion != &predicateOp.getRegion() &&
                      !predicateOp.getRegion().isAncestor(sourceRegion);
      if (auto convert = dyn_cast<ConvertLayoutOp>(boundary);
          convert && captured && !isUnsafeAtDefinition(source, *selected)) {
        Operation *hoistBefore = predicateOp;
        for (Operation *parent = predicateOp->getParentOp(); parent;
             parent = parent->getParentOp()) {
          auto enclosing = dyn_cast<WarpPredicateOp>(parent);
          if (!enclosing)
            continue;
          bool capturedByEnclosing =
              sourceRegion != &enclosing.getRegion() &&
              !enclosing.getRegion().isAncestor(sourceRegion);
          if (!capturedByEnclosing)
            break;
          hoistBefore = enclosing;
        }
        pendingHoists.push_back({hoistBefore, convert, *selected});
      }
    }

    // Boundary roots can select a better body encoding than the original
    // carried value. Re-project those selections before fixing the predicate
    // and carrier encodings.
    for (auto [index, bodyRoot] : llvm::enumerate(bodyRoots)) {
      auto forced = forcedWarpPredicateEncodings.find(bodyRoot);
      if (forced == forcedWarpPredicateEncodings.end() || !bodyEncodings[index])
        continue;
      bodyEncodings[index] = forced->second;
      if (!predicateType)
        continue;
      auto bodyRootType = cast<RankedTensorType>(bodyRoot.getType());
      auto nativeType = bodyRootType.cloneWithEncoding(forced->second);
      if (FailureOr<Attribute> encoding =
              projectToPredicateEncoding(nativeType, predicateType);
          succeeded(encoding))
        projectedEncodings[index] = *encoding;
      else
        projectedEncodings[index] = std::nullopt;
    }

    // EXEC is controlled per lane, so every carried group must project to the
    // same lane/warp ownership on the predicate shape. Prefer an MMA-derived
    // projection when available; register enumeration is checked separately
    // below and is allowed to differ.
    std::optional<Attribute> predicateEncoding;
    bool skipCarrierResolution = false;
    if (predicateType) {
      for (std::optional<Attribute> candidate : projectedEncodings) {
        if (!candidate)
          continue;
        if (!predicateEncoding || (isMmaFamilyEncoding(*candidate) &&
                                   !isMmaFamilyEncoding(*predicateEncoding)))
          predicateEncoding = *candidate;
      }
      bool hasTensorCarrier = llvm::any_of(
          bodyEncodings, [](Attribute encoding) { return bool(encoding); });
      skipCarrierResolution = !predicateEncoding && hasTensorCarrier;
    }

    if (predicateEncoding) {
      FailureOr<Attribute> selectedPredicate =
          forceSlice(predicateOp.getPredicate(), *predicateEncoding,
                     /*ignoreRegisterOrder=*/true);
      if (failed(selectedPredicate))
        conflict = true;
      else
        predicateEncoding = *selectedPredicate;
    }

    for (auto [index, result, yielded, bodyRoot] : llvm::enumerate(
             predicateOp.getResults(), yieldOp.getValues(), bodyRoots)) {
      if (skipCarrierResolution)
        break;
      auto resultType = dyn_cast<RankedTensorType>(result.getType());
      if (!resultType || !bodyEncodings[index])
        continue;

      Attribute bodyEncoding = getEffectiveLayoutEncoding(bodyEncodings[index]);
      Value init = predicateOp.getInits()[index];
      bool forceInit = isInsideRestrictedExec(init);
      SmallVector<Value, 4> carrierValues = {result, yielded, bodyRoot};
      if (forceInit)
        carrierValues.push_back(init);

      // Select a single spelling before updating any member. Hard anchors win,
      // followed by an encoding already selected by a nested island.
      bool selectedHardAnchor = false;
      for (Value value : carrierValues) {
        auto type = cast<RankedTensorType>(value.getType());
        Operation *producer = value.getDefiningOp();
        bool hardAnchor =
            containsPinnedEncoding(type.getEncoding()) ||
            (producer && producer->hasAttr("tlx.preserve_layout"));
        if (!hardAnchor)
          continue;
        Attribute current = getEffectiveLayoutEncoding(type.getEncoding());
        if (!layoutsAreEquivalent(type, current, bodyEncoding,
                                  /*ignoreRegisterOrder=*/false)) {
          conflict = true;
          break;
        }
        if (!selectedHardAnchor) {
          bodyEncoding = current;
          selectedHardAnchor = true;
        }
      }
      if (conflict)
        break;

      bool selectedExisting = false;
      for (Value value : carrierValues) {
        auto forced = forcedWarpPredicateEncodings.find(value);
        if (forced == forcedWarpPredicateEncodings.end())
          continue;
        auto type = cast<RankedTensorType>(value.getType());
        if (!layoutsAreEquivalent(type, forced->second, bodyEncoding,
                                  /*ignoreRegisterOrder=*/false)) {
          conflict = true;
          break;
        }
        if (!selectedHardAnchor && !selectedExisting) {
          bodyEncoding = forced->second;
          selectedExisting = true;
        }
      }
      if (conflict)
        break;

      if (failed(synchronizeBoundaryEncoding(result, bodyEncoding)) ||
          failed(synchronizeBoundaryEncoding(yielded, bodyEncoding))) {
        conflict = true;
        break;
      }
      if (forcedWarpPredicateEncodings.count(bodyRoot) &&
          failed(synchronizeBoundaryEncoding(bodyRoot, bodyEncoding))) {
        conflict = true;
        break;
      }
      if (failed(forceSlice(bodyRoot, bodyEncoding,
                            /*ignoreRegisterOrder=*/false)) ||
          (forceInit && failed(forceSlice(init, bodyEncoding,
                                          /*ignoreRegisterOrder=*/false)))) {
        conflict = true;
        break;
      }

      if (predicateType) {
        // Different register order is harmless because EXEC masks lanes, not
        // individual registers. Any lane, warp, or block ownership mismatch
        // would make one shared tensor predicate invalid for this carried
        // group.
        auto nativeType = resultType.cloneWithEncoding(bodyEncoding);
        FailureOr<Attribute> projected =
            projectToPredicateEncoding(nativeType, predicateType);
        if (failed(projected)) {
          conflict = true;
          break;
        }
        auto selectedType = RankedTensorType::get(
            predicateType.getShape(), predicateType.getElementType(),
            *predicateEncoding);
        auto candidateType =
            RankedTensorType::get(predicateType.getShape(),
                                  predicateType.getElementType(), *projected);
        if (!isLayoutEquivalentIgnoringRegisterOrder(
                toLinearLayout(selectedType), toLinearLayout(candidateType))) {
          conflict = true;
          break;
        }
      }
    }

    // Release is a propagation fence, but finalization also treats a
    // non-identity release as a latent convert_layout. Account for every such
    // boundary in this restricted region, including releases that do not feed
    // a carried result, so finalization cannot introduce a cross-lane op after
    // the last RLC pass.
    predicateOp.getRegion().walk([&](ReleaseLayoutOp releaseOp) {
      if (conflict)
        return WalkResult::interrupt();
      auto resultType = cast<RankedTensorType>(releaseOp.getType());
      Attribute encoding = getEffectiveLayoutEncoding(resultType.getEncoding());
      if (auto forced =
              forcedWarpPredicateEncodings.find(releaseOp.getResult());
          forced != forcedWarpPredicateEncodings.end())
        encoding = forced->second;
      if (failed(forceSlice(releaseOp.getResult(), encoding,
                            /*ignoreRegisterOrder=*/false))) {
        conflict = true;
        return WalkResult::interrupt();
      }
      return WalkResult::advance();
    });

    // Wrapper removal can expose a reshape inference mismatch and repair it
    // with a require-layout boundary. Resolve both the deferred wrapper form
    // and its early-resolved reshape -> require form while conversions can
    // still be placed outside restricted EXEC.
    predicateOp.getRegion().walk([&](ReshapeOp reshapeOp) {
      if (conflict)
        return WalkResult::interrupt();
      // Wait for placeholder resolution to turn a deferred wave-uniform
      // reshape mismatch into a concrete require boundary. Forcing through the
      // wrapper would duplicate TLX inference and can select an encoding that
      // RLC cannot apply to the unresolved tlx.require_layout producer.
      bool hasDeferredEncoding =
          !effectivelyWaveUniform &&
          (hasDeferredTlxEncoding(reshapeOp.getSrc().getType()) ||
           hasDeferredTlxEncoding(reshapeOp.getType()));
      RequireLayoutOp repairBoundary;
      if (reshapeOp.getResult().hasOneUse())
        repairBoundary = dyn_cast<RequireLayoutOp>(
            *reshapeOp.getResult().getUsers().begin());
      if (!hasDeferredEncoding && !repairBoundary)
        return WalkResult::advance();
      auto resultType = cast<RankedTensorType>(
          repairBoundary ? repairBoundary.getType() : reshapeOp.getType());
      Attribute encoding = getEffectiveLayoutEncoding(resultType.getEncoding());
      if (auto forced =
              forcedWarpPredicateEncodings.find(reshapeOp.getResult());
          forced != forcedWarpPredicateEncodings.end())
        encoding = forced->second;
      if (failed(forceSlice(reshapeOp.getResult(), encoding,
                            /*ignoreRegisterOrder=*/false))) {
        conflict = true;
        return WalkResult::interrupt();
      }
      return WalkResult::advance();
    });

    if (conflict) {
      if (effectivelyWaveUniform) {
        layouts = std::move(*savedLayouts);
        forcedWarpPredicateEncodings = std::move(*savedForcedEncodings);
        forcedWarpPredicatePredicates = std::move(*savedForcedPredicates);
        return WalkResult::advance();
      }
      predicateOp.emitError(
          "cannot form a cross-lane-free warp_predicate layout island");
      return WalkResult::interrupt();
    }
    // resolveConflicts consumes the forced value encodings before ordinary
    // per-value ranking.  rewriteWarpPredicateOp consumes this predicate entry
    // to insert its conversion outside the restricted-EXEC region.
    if (predicateEncoding)
      forcedWarpPredicatePredicates[predicateOp.getOperation()] =
          *predicateEncoding;
    for (auto [before, convert, encoding] : pendingHoists)
      hoistedWarpPredicateConversions[before].emplace_back(convert, encoding);
    return WalkResult::advance();
  });
  return failure(walkResult.wasInterrupted());
}

// The values the epilogue cost model ranks: everything computed from a TMEM
// accumulator (a tmem_load, or a dot that AccelerateMatmul lowers to a tcgen05
// MMA, not e.g. an MMAv2 fallback), and everything those values are computed
// with. Scoped to these chains, not the function, so an unrelated chain in the
// same kernel (e.g. a looped reduction) keeps the original cost model.
static DenseSet<Value> getTmemAccumulatorChains(Operation *funcOp) {
  int computeCapability = 0;
  auto module = funcOp->getParentOfType<ModuleOp>();
  auto target =
      module ? module->getAttrOfType<StringAttr>(AttrTargetName) : StringAttr();
  if (target) {
    StringRef targetName = target.getValue();
    if (!targetName.consume_front("cuda:") ||
        targetName.getAsInteger(10, computeCapability))
      computeCapability = 0;
  }
  SmallVector<Value> worklist;
  funcOp->walk([&](Operation *op) {
    if (isa<nvidia_gpu::TMEMLoadOp>(op) ||
        (isa<DotOp, DotScaledOp>(op) &&
         lowersToTcgen05MMA(op, computeCapability)))
      worklist.push_back(op->getResult(0));
  });
  DenseSet<Value> chains;
  SmallVector<Value> operands;
  while (!worklist.empty()) {
    Value v = worklist.pop_back_val();
    if (!chains.insert(v).second)
      continue;
    for (OpOperand &use : v.getUses()) {
      Operation *user = use.getOwner();
      unsigned i = use.getOperandNumber();
      if (auto forOp = dyn_cast<scf::ForOp>(user)) {
        if (Value arg = forOp.getTiedLoopRegionIterArg(&use)) {
          worklist.push_back(arg);
          worklist.push_back(forOp.getTiedLoopResult(&use));
        }
        continue;
      }
      if (isa<scf::YieldOp>(user)) {
        Operation *parent = user->getParentOp();
        if (auto forOp = dyn_cast<scf::ForOp>(parent)) {
          worklist.push_back(forOp.getRegionIterArg(i));
          worklist.push_back(forOp.getResult(i));
        } else {
          llvm::append_range(worklist, parent->getResults());
        }
        continue;
      }
      llvm::append_range(operands, user->getOperands());
      llvm::append_range(worklist, user->getResults());
    }
  }
  while (!operands.empty()) {
    Value v = operands.pop_back_val();
    if (!chains.insert(v).second)
      continue;
    if (Operation *def = v.getDefiningOp())
      llvm::append_range(operands, def->getOperands());
  }
  return chains;
}

void LayoutPropagation::resolveConflicts() {
  for (auto [value, encoding] : forcedWarpPredicateEncodings) {
    (void)encoding;
    assert(layouts.count(value) &&
           "forced warp-predicate value must be in the layout lattice");
  }

  std::unique_ptr<ModuleAxisInfoAnalysis> axisInfoAnalysis;
  std::optional<size_t> smemFootprint;
  // Snapshot: the loop below collapses each entry to a single encoding.
  llvm::DenseMap<Value, llvm::SmallSetVector<Attribute, 8>> candidates;
  for (auto &it : layouts)
    candidates[it.first] = it.second.encodings;
  // Values in a TMEM accumulator chain use the epilogue cost model
  // (estimateRelayout): in it, a value whose operands were already resolved is
  // ranked against the encodings they were given, not against their candidate
  // sets. Otherwise one value of an epilogue chain can pick the layout of a
  // broadcast row while its operand picks the accumulator's, which converts the
  // whole accumulator tile in the middle of the chain. Other values keep the
  // original cost model (estimateRelayoutLegacy), except for values that
  // combine a tile with a much smaller broadcast operand (see
  // combinesTileWithSmallBroadcast).
  //
  // The first run of this pass comes before AccelerateMatmul, so a kernel whose
  // dot will become a tcgen05 MMA has no tmem_load yet. The layouts chosen
  // there persist, so such a kernel uses the epilogue cost model too.
  DenseSet<Value> tmemChains = getTmemAccumulatorChains(funcOp.getOperation());
  tmemKernel = !tmemChains.empty();
  // In those kernels, resolve conflicts in program order (a loop-carried value
  // at its loop), so a value is decided after the operands that feed it. The
  // original cost model reads only the snapshot, so the order does not change
  // its choices. Other kernels keep the propagation order of the layout map.
  SmallVector<std::pair<Value, LayoutInfo> *> ordered;
  for (auto &it : layouts)
    ordered.push_back(&it);
  if (tmemKernel) {
    llvm::DenseMap<Operation *, unsigned> opOrder;
    funcOp->walk<WalkOrder::PreOrder>(
        [&](Operation *op) { opOrder.try_emplace(op, opOrder.size()); });
    // Ties (results of one op, a loop's block args and its results) break by
    // block args first, then region/arg or result number, not map order.
    auto orderKey = [&](Value v) {
      if (auto arg = dyn_cast<BlockArgument>(v)) {
        Block *block = arg.getOwner();
        return std::make_tuple(opOrder.lookup(block->getParentOp()), 0u,
                               block->getParent()->getRegionNumber(),
                               arg.getArgNumber());
      }
      return std::make_tuple(opOrder.lookup(v.getDefiningOp()), 1u, 0u,
                             cast<OpResult>(v).getResultNumber());
    };
    llvm::stable_sort(ordered, [&](auto *a, auto *b) {
      return orderKey(a->first) < orderKey(b->first);
    });
  }
  llvm::DenseMap<Value, Attribute> resolved;
  for (auto *itPtr : ordered) {
    auto &it = *itPtr;
    Operation *op = it.first.getDefiningOp();
    LayoutInfo &info = it.second;
    auto originalType = cast<RankedTensorType>(it.first.getType());
    if (auto forced = forcedWarpPredicateEncodings.find(it.first);
        forced != forcedWarpPredicateEncodings.end()) {
      info.encodings.clear();
      info.encodings.insert(forced->second);
      if (tmemKernel)
        resolved[it.first] = forced->second;
      continue;
    }
    if (info.encodings.size() <= 1)
      continue;
    if ((op &&
         (isa<RequireLayoutOp>(op) || op->hasAttr("tlx.preserve_layout"))) ||
        containsPinnedEncoding(originalType.getEncoding())) {
      // An explicit requirement is an invariant, not merely another
      // profitable anchor. Legacy pinned wrappers follow the same rule until
      // their frontend lowers them to a require-layout boundary.
      info.encodings.clear();
      info.encodings.insert(originalType.getEncoding());
      if (tmemKernel)
        resolved[it.first] = originalType.getEncoding();
      continue;
    }
    Attribute encoding = *info.encodings.begin();
    bool isLoadOrStore = op && isa<LoadOp, StoreOp, AtomicOpInterface>(op);
    if (op && isa<AtomicOpInterface>(op) && !axisInfoAnalysis)
      axisInfoAnalysis = std::make_unique<ModuleAxisInfoAnalysis>(
          funcOp->getParentOfType<ModuleOp>());
    // Rank lexicographically: widest single relayout, then total relayout
    // bytes, then the vectorization score. Score alone rates a candidate in
    // isolation and so always prefers the widest layout, which drags whole
    // elementwise chains -- and the loads feeding them -- into a TMEM layout.
    // The cost terms bound that; score still decides when nothing has to move.
    //
    // Cost only ranks where the layout is a free choice. MMA, dot-operand and
    // slice encodings are structural requirements of the ops around them.
    // Atomics are excluded for a different reason: score.first is the vector
    // width the hardware will actually issue, and cost will trade it away --
    // see @atomic_vector_width_beats_relayout_cost.
    bool costRankable = !(op && isa<AtomicOpInterface>(op)) &&
                        llvm::none_of(info.encodings, [](Attribute e) {
                          e = getEffectiveLayoutEncoding(e);
                          return isa<MmaEncodingTrait, DotOperandEncodingAttr,
                                     SliceEncodingAttr>(e);
                        });
    auto rank = [&](Attribute e, std::pair<int64_t, int64_t> score) {
      if (!costRankable)
        return std::make_tuple(int64_t{0}, int64_t{0}, -score.first,
                               -score.second);
      auto [peak, total] =
          tmemChains.contains(it.first) ||
                  combinesTileWithSmallBroadcast(it.first)
              ? estimateRelayout(it.first, e, candidates, resolved)
              : estimateRelayoutLegacy(it.first, e, candidates);
      return std::make_tuple(peak, total, -score.first, -score.second);
    };
    const std::pair<int64_t, int64_t> unvectorized{0, 0};
    auto score = getLayoutScore(it.first, encoding, axisInfoAnalysis.get());
    auto bestRank = rank(encoding, score);
    bool anyVectorized = score != unvectorized;
    LLVM_DEBUG({
      DBGS() << "resolveConflicts " << it.first << "\n";
      for (Attribute e : info.encodings) {
        auto r = rank(e, getLayoutScore(it.first, e, axisInfoAnalysis.get()));
        DBGS() << "  rank(" << std::get<0>(r) << ", " << std::get<1>(r) << ", "
               << std::get<2>(r) << ") " << e << "\n";
      }
    });
    for (Attribute e : llvm::drop_begin(info.encodings)) {
      score = getLayoutScore(it.first, e, axisInfoAnalysis.get());
      anyVectorized |= score != unvectorized;
      if (auto r = rank(e, score); r < bestRank) {
        bestRank = r;
        encoding = e;
      }
    }
    // Keyed on the whole candidate set, not on the winner: cost is ranked ahead
    // of score, so the winner can score zero while a vectorizable candidate
    // exists, and this fallback must not undo that choice. Under the old
    // score-only ranking the two were equivalent.
    if (!anyVectorized) {
      for (Attribute e : info.encodings) {
        Attribute physicalEncoding = getEffectiveLayoutEncoding(e);
        if ((isLoadOrStore && isa<BlockedEncodingAttr>(physicalEncoding)) ||
            (!isLoadOrStore && isa<MmaEncodingTrait>(physicalEncoding))) {
          encoding = e;
          break;
        }
      }
    }
    // Budget-aware override: if the chosen encoding would introduce a
    // convert_layout whose scratch buffer pushes SMEM over budget, pick the
    // candidate with the lowest scratch cost instead.
    if (smemBudget > 0 && !smemFootprint)
      smemFootprint =
          ModuleAllocation(funcOp->getParentOfType<ModuleOp>())
              .getSharedMemorySize(cast<FunctionOpInterface>(*funcOp));
    if (smemBudget > 0 && *smemFootprint > smemBudget) {
      unsigned scratchCost = estimateConvertScratchCost(it.first, encoding);
      LDBG("Budget override: footprint=" << *smemFootprint
                                         << " scratch=" << scratchCost
                                         << " budget=" << smemBudget);
      // Try each candidate and pick the one with lowest scratch cost.
      Attribute bestEncoding = encoding;
      unsigned bestScratchCost = scratchCost;
      for (Attribute e : info.encodings) {
        unsigned cost = estimateConvertScratchCost(it.first, e);
        if (cost < bestScratchCost) {
          bestScratchCost = cost;
          bestEncoding = e;
        }
      }
      if (bestEncoding != encoding) {
        LDBG("  Overriding to encoding with scratch=" << bestScratchCost);
        encoding = bestEncoding;
      }
    }

    info.encodings.clear();
    info.encodings.insert(encoding);
    if (tmemKernel)
      resolved[it.first] = encoding;
  }
}

void LayoutPropagation::dump() {
  for (auto it : layouts) {
    llvm::errs() << "Value: ";
    OpPrintingFlags flags;
    flags.skipRegions();
    it.first.print(llvm::errs(), flags);
    llvm::errs() << " \n encoding:\n";
    for (auto encoding : it.second.encodings) {
      encoding.print(llvm::errs());
      llvm::errs() << "\n";
    }
    llvm::errs() << "--\n";
  }
}

void LayoutPropagation::rewrite() { rewriteRegion(funcOp->getRegion(0)); }

bool reduceToScalar(Operation *op) {
  // For reductions returning a scalar we can change the src encoding without
  // affecting the output.
  return isa<ReduceOp>(op) && !isa<RankedTensorType>(op->getResultTypes()[0]);
}

void LayoutPropagation::rewriteRegion(Region &region) {
  std::deque<Region *> queue = {&region};
  while (!queue.empty()) {
    Region *currentRegion = queue.front();
    queue.pop_front();
    for (Operation &op : currentRegion->getOps()) {
      bool needRewrite = false;
      SmallVector<Value> results = op.getResults();
      for (Value result : results) {
        auto it = layouts.find(result);
        // If we haven't mapped this value skip.
        if (it == layouts.end())
          continue;
        LayoutInfo &info = it->second;
        assert(info.encodings.size() == 1 &&
               "we should have resolved to a single encoding");
        auto encoding = cast<RankedTensorType>(result.getType()).getEncoding();
        // If the encoding is already what we want skip.
        if (encoding == *info.encodings.begin())
          continue;
        needRewrite = true;
      }
      if (isa<WarpPredicateOp>(op) &&
          (forcedWarpPredicatePredicates.count(&op) ||
           hoistedWarpPredicateConversions.count(&op)))
        needRewrite = true;
      if (needRewrite) {
        rewriteOp(&op);
        for (Region &R : op.getRegions())
          queue.push_back(&R);
      } else if (auto requireOp = dyn_cast<RequireLayoutOp>(&op)) {
        rewriteRequireLayoutOp(requireOp);
      } else if (auto releaseOp = dyn_cast<ReleaseLayoutOp>(&op)) {
        rewriteReleaseLayoutOp(releaseOp);
      } else if (auto yieldOp = dyn_cast<scf::YieldOp>(&op)) {
        rewriteYieldOp(yieldOp);
      } else if (auto yieldOp = dyn_cast<PredicateYieldOp>(&op)) {
        rewritePredicateYieldOp(yieldOp);
      } else if (auto conditionOp = dyn_cast<scf::ConditionOp>(&op)) {
        rewriteConditionOp(conditionOp);
      } else if (reduceToScalar(&op)) {
        rewriteReduceToScalar(&op);
      } else if (auto assertOp = dyn_cast<AssertOp>(&op)) {
        rewriteAssertOp(assertOp);
      } else if (auto store = dyn_cast<StoreOp>(&op);
                 store && storeFollowsValue(store)) {
        // Store in the layout the value was given; the pointer and mask are
        // index math and rematerialize, the value would move through SMEM.
        Attribute enc = *layouts[store.getValue()].encodings.begin();
        store.getPtrMutable().assign(getValueAs(store.getPtr(), enc));
        if (store.getMask())
          store.getMaskMutable().assign(getValueAs(store.getMask(), enc));
        store.getValueMutable().assign(getValueAs(store.getValue(), enc));
      } else {
        // If we don't need to rewrite the op we still need to remap the
        // operands.
        for (OpOperand &operand : op.getOpOperands()) {
          if (!layouts.contains(operand.get()))
            continue;
          Attribute encoding = getEncodingBeforeRewrite(operand.get());
          Value newOperand = getValueAs(operand.get(), encoding);
          op.setOperand(operand.getOperandNumber(), newOperand);
        }
        for (Region &R : op.getRegions())
          queue.push_back(&R);
      }
    }
  }
}

// Whether `root` is computed only from scalars, splats, ranges and constants,
// so a convert of it is rematerialized away instead of moving data. Each value
// is visited once; the walk gives up past a fixed number of values.
static bool isRematerializableIndexMath(Value root) {
  SmallVector<Value> worklist{root};
  DenseSet<Value> seen;
  while (!worklist.empty()) {
    Value v = worklist.pop_back_val();
    if (!isa<RankedTensorType>(v.getType()) || !seen.insert(v).second)
      continue;
    if (seen.size() > 256)
      return false;
    Operation *def = v.getDefiningOp();
    if (!def)
      return false;
    if (isa<SplatOp, MakeRangeOp, arith::ConstantOp>(def))
      continue;
    if (!isa<ExpandDimsOp, BroadcastOp, AddPtrOp, ConvertLayoutOp>(def) &&
        !(isMemoryEffectFree(def) && def->getNumRegions() == 0 &&
          def->getDialect()->getNamespace() == "arith"))
      return false;
    llvm::append_range(worklist, def->getOperands());
  }
  return true;
}

// A store of a loop-carried tensor (a persistent epilogue's batch-sum
// accumulator) whose value was given a linear layout -- the tmem_load layout of
// a GEMM accumulator -- stores in that layout instead of converting the value
// through shared memory on every iteration. Only when the pointer and mask are
// index math that rematerializes away and the store stays at least as
// vectorized; other stores keep their coalesced layout.
bool LayoutPropagation::storeFollowsValue(StoreOp store) {
  if (!tmemKernel)
    return false;
  Value value = store.getValue();
  auto it = layouts.find(value);
  if (it == layouts.end() || tensorBytes(value) < 16384)
    return false;
  Attribute enc = *it->second.encodings.begin();
  if (!isa<LinearEncodingAttr>(getEffectiveLayoutEncoding(enc)))
    return false;
  Value carried = value;
  while (auto cvt = carried.getDefiningOp<ConvertLayoutOp>())
    carried = cvt.getSrc();
  auto forOp = store->getParentOfType<scf::ForOp>();
  if (!forOp || !llvm::is_contained(
                    forOp.getBody()->getTerminator()->getOperands(), carried))
    return false;
  auto ptrTy = dyn_cast<RankedTensorType>(store.getPtr().getType());
  if (!ptrTy || hasSameEffectiveLayout(ptrTy.getEncoding(), enc))
    return false;
  if (!isRematerializableIndexMath(store.getPtr()) ||
      (store.getMask() && !isRematerializableIndexMath(store.getMask())))
    return false;
  if (!storeAxisInfo)
    storeAxisInfo = std::make_unique<ModuleAxisInfoAnalysis>(
        funcOp->getParentOfType<ModuleOp>());
  int64_t newWidth = getAccessContiguousWidth(store.getPtr(), store.getMask(),
                                              enc, *storeAxisInfo);
  int64_t oldWidth = getAccessContiguousWidth(
      store.getPtr(), store.getMask(), ptrTy.getEncoding(), *storeAxisInfo);
  return newWidth > 0 && newWidth >= oldWidth;
}

Value LayoutPropagation::getValueAs(Value value, Attribute encoding) {
  if (auto tensorType = dyn_cast<RankedTensorType>(value.getType())) {
    if (cast<RankedTensorType>(value.getType()).getEncoding() == encoding)
      return value;
    OpBuilder rewriter(value.getContext());
    rewriter.setInsertionPointAfterValue(value);
    auto tmpType = tensorType.cloneWithEncoding(encoding);
    Value converted =
        ConvertLayoutOp::create(rewriter, value.getLoc(), tmpType, value);
    // TODO: we could cache the conversion.
    return converted;
  }
  return value;
}

Attribute LayoutPropagation::getEncodingBeforeRewrite(Value value) const {
  auto tensorType = dyn_cast<RankedTensorType>(value.getType());
  if (!tensorType)
    return {};
  if (auto it = originalEncodings.find(value); it != originalEncodings.end())
    return it->second;
  return tensorType.getEncoding();
}

void LayoutPropagation::setEncodingInPlace(Value value, Attribute encoding) {
  auto tensorType = cast<RankedTensorType>(value.getType());
  if (!originalEncodings.contains(value))
    originalEncodings[value] = tensorType.getEncoding();
  value.setType(tensorType.cloneWithEncoding(encoding));
}

void LayoutPropagation::rewriteGenericOpInPlace(Operation *op,
                                                Attribute encoding) {
  Attribute operandEnc;
  if (op->getNumOperands() > 0) {
    for (Value operand : op->getOperands()) {
      auto it = layouts.find(operand);
      if (it == layouts.end())
        continue;
      Attribute enc = it->second.encodings[0];
      if (inferDstEncoding(op, enc) == encoding) {
        operandEnc = enc;
        break;
      }
    }
    if (!operandEnc)
      operandEnc = inferSrcEncoding(op, encoding);
    assert(operandEnc);
  }
  for (OpOperand &operand : op->getOpOperands()) {
    op->setOperand(operand.getOperandNumber(),
                   getValueAs(operand.get(), operandEnc));
  }
  for (Value result : op->getResults()) {
    auto tensorType = dyn_cast<RankedTensorType>(result.getType());
    if (!tensorType)
      continue;
    setEncodingInPlace(result, encoding);
  }
}

void LayoutPropagation::rewriteForOp(scf::ForOp forOp) {
  for (auto [i, operand, result, regionArg] :
       llvm::enumerate(forOp.getInitArgs(), forOp.getResults(),
                       forOp.getRegionIterArgs())) {
    auto resultTy = dyn_cast<RankedTensorType>(result.getType());
    if (!resultTy)
      continue;
    auto it = layouts.find(result);
    if (it == layouts.end())
      continue;
    Attribute encoding = it->second.encodings[0];
    Value convertedOperand = getValueAs(operand, encoding);
    forOp.getInitArgsMutable()[i].assign(convertedOperand);
    setEncodingInPlace(result, encoding);
    setEncodingInPlace(regionArg, encoding);
  }
}

void LayoutPropagation::rewriteWhileOp(scf::WhileOp whileOp) {
  for (auto [i, operand, beforeArg] :
       llvm::enumerate(whileOp->getOperands(), whileOp.getBeforeArguments())) {
    auto it = layouts.find(beforeArg);
    if (it == layouts.end())
      continue;
    Attribute encoding = it->second.encodings[0];
    Value convertedOperand = getValueAs(operand, encoding);
    whileOp->setOperand(i, convertedOperand);
    setEncodingInPlace(beforeArg, encoding);
  }

  for (auto [result, afterArg] :
       llvm::zip(whileOp.getResults(), whileOp.getAfterArguments())) {
    auto it = layouts.find(result);
    if (it == layouts.end())
      continue;
    Attribute encoding = it->second.encodings[0];
    setEncodingInPlace(result, encoding);
    setEncodingInPlace(afterArg, encoding);
  }
}

void LayoutPropagation::rewriteIfOp(scf::IfOp ifOp) {
  for (unsigned i = 0, e = ifOp->getNumResults(); i < e; ++i) {
    auto it = layouts.find(ifOp.getResult(i));
    if (it == layouts.end())
      continue;
    Attribute encoding = *(it->second.encodings.begin());
    setEncodingInPlace(ifOp.getResult(i), encoding);
  }
}

void LayoutPropagation::rewriteWarpPredicateOp(WarpPredicateOp predicateOp) {
  if (auto hoists =
          hoistedWarpPredicateConversions.find(predicateOp.getOperation());
      hoists != hoistedWarpPredicateConversions.end()) {
    for (auto [convert, encoding] : hoists->second) {
      setEncodingInPlace(convert.getResult(), encoding);
      convert->moveBefore(predicateOp);
    }
  }

  if (auto forced =
          forcedWarpPredicatePredicates.find(predicateOp.getOperation());
      forced != forcedWarpPredicatePredicates.end())
    predicateOp->setOperand(
        0, getValueAs(predicateOp.getPredicate(), forced->second));

  for (auto [index, init, result] :
       llvm::enumerate(predicateOp.getInits(), predicateOp.getResults())) {
    auto it = layouts.find(result);
    if (it == layouts.end())
      continue;
    Attribute encoding = *it->second.encodings.begin();
    predicateOp->setOperand(index + 1, getValueAs(init, encoding));
    setEncodingInPlace(result, encoding);
  }
}

void LayoutPropagation::rewriteYieldOp(scf::YieldOp yieldOp) {
  Operation *parentOp = yieldOp->getParentOp();
  for (OpOperand &operand : yieldOp->getOpOperands()) {
    Type yieldType = operand.get().getType();
    if (isa<scf::ForOp, scf::IfOp>(parentOp))
      yieldType = parentOp->getResult(operand.getOperandNumber()).getType();
    if (auto whileOp = dyn_cast<scf::WhileOp>(parentOp))
      yieldType =
          whileOp.getBeforeArguments()[operand.getOperandNumber()].getType();
    auto tensorType = dyn_cast<RankedTensorType>(yieldType);
    if (!tensorType)
      continue;
    Value newOperand = getValueAs(operand.get(), tensorType.getEncoding());
    yieldOp->setOperand(operand.getOperandNumber(), newOperand);
  }
}

void LayoutPropagation::rewritePredicateYieldOp(PredicateYieldOp yieldOp) {
  auto predicateOp = cast<WarpPredicateOp>(yieldOp->getParentOp());
  for (OpOperand &operand : yieldOp->getOpOperands()) {
    auto resultType = dyn_cast<RankedTensorType>(
        predicateOp.getResult(operand.getOperandNumber()).getType());
    if (!resultType)
      continue;
    yieldOp->setOperand(operand.getOperandNumber(),
                        getValueAs(operand.get(), resultType.getEncoding()));
  }
}

void LayoutPropagation::rewriteConditionOp(scf::ConditionOp conditionOp) {
  scf::WhileOp whileOp = cast<scf::WhileOp>(conditionOp->getParentOp());
  for (unsigned i = 1; i < conditionOp->getNumOperands(); ++i) {
    OpOperand &operand = conditionOp->getOpOperand(i);
    Type argType = whileOp->getResult(operand.getOperandNumber() - 1).getType();
    auto tensorType = dyn_cast<RankedTensorType>(argType);
    if (!tensorType)
      continue;
    Value newOperand = getValueAs(operand.get(), tensorType.getEncoding());
    conditionOp->setOperand(operand.getOperandNumber(), newOperand);
  }
}

void LayoutPropagation::rewriteReduceToScalar(Operation *reduceOp) {
  OpBuilder rewriter(reduceOp);
  Attribute srcEncoding;
  // Since all the operands need to have the same encoding pick the first one
  // and use it for all the operands.
  for (Value operand : reduceOp->getOperands()) {
    auto it = layouts.find(operand);
    if (it != layouts.end()) {
      srcEncoding = it->second.encodings[0];
      break;
    }
  }
  if (!srcEncoding)
    return;
  for (OpOperand &operand : reduceOp->getOpOperands()) {
    Value newOperand = getValueAs(operand.get(), srcEncoding);
    reduceOp->setOperand(operand.getOperandNumber(), newOperand);
  }
}

void LayoutPropagation::rewriteAssertOp(AssertOp assertOp) {
  Attribute srcEncoding;
  // Only need to deal with the first operand which is the condition tensor.
  Value operand = assertOp->getOperand(0);
  auto it = layouts.find(operand);
  if (it == layouts.end())
    return;
  srcEncoding = it->second.encodings[0];
  Value newOperand = getValueAs(operand, srcEncoding);
  assertOp->setOperand(0, newOperand);
}

void LayoutPropagation::rewriteOp(Operation *op) {
  if (auto forOp = dyn_cast<scf::ForOp>(op))
    rewriteForOp(forOp);
  else if (auto whileOp = dyn_cast<scf::WhileOp>(op))
    rewriteWhileOp(whileOp);
  else if (auto ifOp = dyn_cast<scf::IfOp>(op))
    rewriteIfOp(ifOp);
  else if (auto predicateOp = dyn_cast<WarpPredicateOp>(op))
    rewriteWarpPredicateOp(predicateOp);
  else if (auto requireOp = dyn_cast<RequireLayoutOp>(op))
    rewriteRequireLayoutOp(requireOp);
  else if (auto releaseOp = dyn_cast<ReleaseLayoutOp>(op))
    rewriteReleaseLayoutOp(releaseOp);
  else {
    Attribute encoding = *layouts[op->getResult(0)].encodings.begin();
    if (canUseResultEncoding(op, getEffectiveLayoutEncoding(encoding))) {
      setEncodingInPlace(op->getResult(0), encoding);
    } else if (op->hasTrait<OpTrait::SameOperandsAndResultEncoding>() ||
               op->hasTrait<OpTrait::Elementwise>() ||
               isa<BroadcastOp, ReduceOp, ExpandDimsOp, ReshapeOp, TransOp,
                   JoinOp, SplitOp, GatherOp, ConvertLayoutOp,
                   nvidia_gpu::WarpGroupDotWaitOp>(op)) {
      rewriteGenericOpInPlace(op, encoding);
    } else {
      llvm::report_fatal_error("unexpected op in rewrite");
    }
  }
}

void LayoutPropagation::rewriteRequireLayoutOp(RequireLayoutOp requireOp) {
  auto resultType = cast<RankedTensorType>(requireOp.getType());
  requireOp.getSrcMutable().assign(
      getValueAs(requireOp.getSrc(), resultType.getEncoding()));
}

void LayoutPropagation::rewriteReleaseLayoutOp(ReleaseLayoutOp releaseOp) {
  auto forced = forcedWarpPredicateEncodings.find(releaseOp.getResult());
  if (forced == forcedWarpPredicateEncodings.end())
    return;
  releaseOp.getSrcMutable().assign(
      getValueAs(releaseOp.getSrc(), forced->second));
  setEncodingInPlace(releaseOp.getResult(), forced->second);
}

void LayoutRematerialization::updateRematMapping(
    SmallVector<std::tuple<Value, Value>> &values) {
  for (auto [old, newV] : values) {
    auto it = rematMapping.find(old);
    if (it == rematMapping.end())
      continue;
    auto remats = std::move(it->second);
    rematMapping.erase(it);
    auto &newRemats = rematMapping[newV];
    for (auto [encoding, replacedValue] : remats) {
      // Loop through the replacement value to find the new version of remat
      // value. This should be okay as the number of values should be small.
      for (auto [before, after] : values) {
        if (before == replacedValue) {
          replacedValue = after;
          break;
        }
      }
      newRemats[encoding] = replacedValue;
    }
  }
}

void LayoutRematerialization::rewriteSlice(
    SetVector<Value> &slice, DenseMap<Value, Attribute> &layout,
    const DenseMap<std::pair<Value, Attribute>, Value> &existingRemats,
    ConvertLayoutOp convertOp, IRMapping &mapping) {
  for (const auto &[value, encoding] : layout) {
    if (Value remat = existingRemats.lookup({value, encoding}))
      mapping.map(value, remat);
  }

  SetVector<Operation *> opsToRewrite;
  // Keep track of yield operands that need to be duplicated.
  DenseMap<Operation *, SmallVector<int>> yieldOperandsMap;
  for (Value v : slice) {
    if (v.getDefiningOp()) {
      opsToRewrite.insert(v.getDefiningOp());
      if (auto ifOp = v.getDefiningOp<scf::IfOp>()) {
        unsigned operandIdx = cast<OpResult>(v).getResultNumber();
        opsToRewrite.insert(ifOp.thenYield().getOperation());
        yieldOperandsMap[ifOp.thenYield()].push_back(operandIdx);
        opsToRewrite.insert(ifOp.elseYield().getOperation());
        yieldOperandsMap[ifOp.elseYield()].push_back(operandIdx);
      }
    } else {
      BlockArgument blockArg = cast<BlockArgument>(v);
      Operation *parentOp = blockArg.getOwner()->getParentOp();
      if (auto loopOp = cast<LoopLikeOpInterface>(parentOp)) {
        opsToRewrite.insert(loopOp.getOperation());
        OpOperand *operand = loopOp.getTiedLoopYieldedValue(blockArg);
        auto yieldOp = blockArg.getOwner()->getTerminator();
        yieldOperandsMap[yieldOp].push_back(operand->getOperandNumber());
        opsToRewrite.insert(yieldOp);
      }
    }
  }
  opsToRewrite = mlir::topologicalSort(opsToRewrite);

  // replaceAllUsesWith calls delayed until after initial rewrite.
  // This is required for slice.contains(value) to work mid rewrite.
  SmallVector<std::tuple<Value, Value>> replacements;

  SmallVector<Operation *> deadOps;
  IRRewriter builder(convertOp.getContext());
  for (Operation *op : opsToRewrite) {
    if (auto forOp = dyn_cast<scf::ForOp>(op)) {
      // Keep a mapping of the operands index to the new operands index.
      SmallVector<std::pair<size_t, size_t>> argMapping;
      SmallVector<Value> newOperands;
      for (auto arg : forOp.getRegionIterArgs()) {
        if (slice.contains(arg)) {
          OpOperand &initVal = *forOp.getTiedLoopInit(arg);
          argMapping.push_back(std::make_pair(
              forOp.getTiedLoopResult(&initVal).getResultNumber(),
              forOp.getInitArgs().size() + newOperands.size()));
          newOperands.push_back(mapping.lookup(initVal.get()));
        }
      }
      // Create a new for loop with the new operands.
      scf::ForOp newForOp = replaceForOpWithNewSignature(
          builder, forOp, newOperands, replacements);
      deadOps.push_back(forOp.getOperation());
      Block &loopBody = *newForOp.getBody();
      for (auto m : argMapping) {
        mapping.map(forOp.getResult(m.first), newForOp.getResult(m.second));
        int numIndVars = newForOp.getNumInductionVars();
        mapping.map(loopBody.getArgument(m.first + numIndVars),
                    loopBody.getArgument(m.second + numIndVars));
        LLVM_DEBUG({
          DBGS() << "mapping forOp "
                 << loopBody.getArgument(m.first + numIndVars) << " to "
                 << loopBody.getArgument(m.second + numIndVars) << '\n';
        });
        // The result is not in the layout/slice, the argument is.
        Value oldArg = loopBody.getArgument(m.first + numIndVars);
        addRematValue(newForOp.getResult(m.first), layout[oldArg],
                      newForOp.getResult(m.second));
        addRematValue(oldArg, layout[oldArg],
                      loopBody.getArgument(m.second + numIndVars));
      }
      continue;
    }
    if (auto ifOp = dyn_cast<scf::IfOp>(op)) {
      SmallVector<Type> newTypes;
      for (auto res : ifOp.getResults()) {
        if (slice.contains(res)) {
          auto it = layout.find(res);
          assert(it != layout.end());

          auto oldType = cast<RankedTensorType>(res.getType());
          auto newType = oldType.cloneWithEncoding(it->second);
          newTypes.push_back(newType);
        }
      }
      scf::IfOp newIfOp =
          replaceIfOpWithNewSignature(builder, ifOp, newTypes, replacements);
      unsigned oldIdx = 0;
      unsigned newIdx = ifOp.getNumResults();
      for (auto res : ifOp.getResults()) {
        if (slice.contains(res)) {
          // Why can't we use res instead of ifOp.getResult(oldIdx)?
          mapping.map(ifOp.getResult(oldIdx), newIfOp.getResult(newIdx));
          addRematValue(ifOp.getResult(oldIdx), layout[res],
                        newIfOp.getResult(newIdx));
          ++newIdx;
        }
        ++oldIdx;
      }
      deadOps.push_back(ifOp.getOperation());
      continue;
    }
    builder.setInsertionPoint(op);
    if (auto yieldOp = dyn_cast<scf::YieldOp>(op)) {
      auto yieldOperands = llvm::to_vector(yieldOp.getOperands());
      SmallVector<int> operandsToRewrite = yieldOperandsMap[op];
      // Sort so that operands are added in the same order as the new scf
      // results/arguments.
      std::sort(operandsToRewrite.begin(), operandsToRewrite.end());
      for (int operandIdx : operandsToRewrite) {
        yieldOperands.push_back(mapping.lookup(yieldOp.getOperand(operandIdx)));
      }
      scf::YieldOp::create(builder, op->getLoc(), yieldOperands);
      op->erase();
      continue;
    }
    if (auto constant = dyn_cast<arith::ConstantOp>(op)) {
      auto tensorType = cast<RankedTensorType>(constant.getType());
      auto newType = tensorType.cloneWithEncoding(layout[constant.getResult()]);
      auto value =
          cast<DenseElementsAttr>(constant.getValue()).reshape(newType);
      auto newOp = arith::ConstantOp::create(builder, op->getLoc(), value);
      mapping.map(constant.getResult(), newOp.getResult());
      addRematValue(constant.getResult(), layout[constant.getResult()],
                    newOp.getResult());
      continue;
    }
    Operation *newOp = builder.clone(*op, mapping);
    for (auto [old, newV] : llvm::zip(op->getResults(), newOp->getResults())) {
      auto it = layout.find(old);
      if (it == layout.end())
        continue;
      auto newType =
          cast<RankedTensorType>(old.getType()).cloneWithEncoding(it->second);
      newV.setType(newType);
      addRematValue(old, it->second, newV);
    }
  }
  // Add the rewritten convert to the replacements so it is removed from the
  // remat maps and has its uses replaced like the other ops we delete.
  // A source already in the target encoding has no mapping.
  replacements.emplace_back(convertOp.getResult(),
                            mapping.lookupOrDefault(convertOp.getSrc()));

  updateRematMapping(replacements);
  for (auto &kv : replacements) {
    builder.replaceAllUsesWith(std::get<0>(kv), std::get<1>(kv));
  }

  convertOp->erase();
  for (Operation *op : deadOps)
    op->erase();
}

void LayoutRematerialization::rewriteSlice(
    SetVector<Value> &slice, DenseMap<Value, Attribute> &layout,
    const DenseMap<std::pair<Value, Attribute>, Value> &existingRemats,
    ConvertLayoutOp convertOp) {
  IRMapping mapping;
  rewriteSlice(slice, layout, existingRemats, convertOp, mapping);
}

Value LayoutRematerialization::getExistingConversion(
    OpOperand &value, Attribute encoding,
    DenseMap<std::pair<Value, Attribute>, Value> &existingRemats) const {
  Value remat = getRematValue(value.get(), encoding);
  if (!remat)
    return Value();
  // `value` can be replaced with an existing rematerialization if it
  // dominates the current use of value.
  Operation *user = value.getOwner();
  if (domInfo.properlyDominates(remat, user)) {
    existingRemats.try_emplace({value.get(), encoding}, remat);
    return remat;
  }
  // FIXME: If the current user is a conversion, then we know it will become
  // a no-op when its operand is replaced with `remat`, but we need to check
  // that its users are all dominated by `remat` so the IR is valid.
  // if (isa<ConvertLayoutOp>(user) && remat.getDefiningOp() &&
  //     domInfo.properlyDominates(user, remat.getDefiningOp())) {
  //   for (Operation *op : user->getUsers()) {
  //     if (!domInfo.dominates(remat, op))
  //       return Value();
  //   }
  //   return remat;
  // }

  // There is an existing rematerialization, but it doesn't dominate all the
  // uses we care about, so ensure it isn't used.
  existingRemats[{value.get(), encoding}] = Value();
  return Value();
}

LogicalResult LayoutRematerialization::getConvertBackwardSlice(
    OpOperand &root, Attribute rootEncoding, SetVector<Value> &slice,
    DenseMap<Value, Attribute> &layout,
    DenseMap<std::pair<Value, Attribute>, Value> &existingRemats,
    std::function<bool(Operation *)> stopPropagation) {
  auto getExistingConversion = std::bind(
      &LayoutRematerialization::getExistingConversion, this,
      std::placeholders::_1, std::placeholders::_2, std::ref(existingRemats));
  return mlir::getConvertBackwardSlice(root, slice, rootEncoding, layout,
                                       stopPropagation, getExistingConversion);
}

LogicalResult LayoutRematerialization::getRematerializableSlice(
    OpOperand &root, Attribute rootEncoding, SetVector<Value> &sliceArg,
    DenseMap<Value, Attribute> &layoutArg,
    DenseMap<std::pair<Value, Attribute>, Value> &existingRematsArg,
    std::function<bool(Operation *)> stopPropagation) {
  auto existingRemats = existingRematsArg;
  auto getExistingConversion = std::bind(
      &LayoutRematerialization::getExistingConversion, this,
      std::placeholders::_1, std::placeholders::_2, std::ref(existingRemats));
  LogicalResult result =
      mlir::getRematerializableSlice(root, sliceArg, rootEncoding, layoutArg,
                                     stopPropagation, getExistingConversion);
  if (succeeded(result))
    existingRematsArg = std::move(existingRemats);
  return result;
}

bool LayoutRematerialization::backwardRematerialization(
    bool disableRematSplitting) {
  bool changed = false;
  // Go through each ConvertLayoutOp.
  SmallVector<ConvertLayoutOp> convertOps;
  funcOp.walk(
      [&](ConvertLayoutOp convertOp) { convertOps.push_back(convertOp); });
  for (ConvertLayoutOp convertOp : convertOps) {
    if (!backwardRematerialization(convertOp, disableRematSplitting)) {
      // If the conversion didn't get removed, consider it for reuse in future
      // backward slices.
      addRematValue(convertOp.getSrc(), convertOp.getType().getEncoding(),
                    convertOp.getResult());
    } else {
      changed = true;
    }
  }
  return changed;
}

void LayoutRematerialization::runHoistConvertPass(
    std::function<bool(ConvertLayoutOp)> tryHoist) {
  SmallVector<ConvertLayoutOp> convertOps;
  funcOp.walk(
      [&](ConvertLayoutOp convertOp) { convertOps.push_back(convertOp); });
  for (ConvertLayoutOp convertOp : convertOps) {
    if (!tryHoist(convertOp)) {
      // If the conversion didn't get removed, consider it for reuse in future
      // backward slices.
      addRematValue(convertOp.getSrc(), convertOp.getType().getEncoding(),
                    convertOp.getResult());
    }
  }
}

void LayoutRematerialization::hoistConvertOnTopOfExtOrBroadcast(
    bool disableRematSplitting) {
  runHoistConvertPass([&](ConvertLayoutOp convertOp) {
    return hoistConvertOnTopOfExtOrBroadcast(convertOp, /*forceHoist=*/false,
                                             disableRematSplitting);
  });
}

void LayoutRematerialization::hoistConvertOnTopOfExtOrBroadcast(
    const DenseSet<Operation *> *forceHoists) {
  runHoistConvertPass([&](ConvertLayoutOp convertOp) {
    bool forceHoist =
        forceHoists && forceHoists->contains(convertOp.getOperation());
    return hoistConvertOnTopOfExtOrBroadcast(convertOp, forceHoist);
  });
}
void LayoutRematerialization::hoistConvertIntoConditionals() {
  runHoistConvertPass([&](ConvertLayoutOp convertOp) {
    return hoistConvertIntoConditionals(convertOp);
  });
}

static bool isExpensiveMathOp(Operation *op) {
  // These operations are either multiple instructions or have throughput
  // lower than 16 according to the arithmetic instructions table in:
  // https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#arithmetic-instructions
  return isa<arith::DivFOp, math::ErfcOp, math::SinhOp, math::CoshOp,
             math::TanhOp, math::AsinhOp, math::AcoshOp, math::AtanhOp,
             math::CtPopOp, math::CountLeadingZerosOp,
             math::CountTrailingZerosOp, math::ExpOp, math::Exp2Op,
             math::ExpM1Op, math::LogOp, math::Log2Op, math::Log10Op,
             math::Log1pOp, math::SinOp, math::CosOp, math::TanOp, math::AsinOp,
             math::AcosOp, math::AtanOp, math::Atan2Op, math::PowFOp,
             math::SqrtOp, math::RsqrtOp, math::ErfOp, math::CbrtOp>(op);
}

static int64_t getByteCount(Value result, int64_t minElementCount = 0,
                            int64_t minBitWidth = 0) {
  int64_t elementCount = 0;
  int64_t dtypeBitWidth = 0;
  if (auto tensorTy = dyn_cast<RankedTensorType>(result.getType())) {
    elementCount = tensorTy.getNumElements();
    auto elemType = tensorTy.getElementType();
    if (!isa<PointerType>(elemType)) {
      dtypeBitWidth = getIntOrFloatOrPtrBitWidth(elemType);
    }
  }
  if (elementCount < minElementCount) {
    elementCount = minElementCount;
  }
  if (dtypeBitWidth < minBitWidth) {
    dtypeBitWidth = minBitWidth;
  }
  return (elementCount * dtypeBitWidth) >> 3;
}

/// Compute the cost of a ConvertLayoutOp with source \p convertSrc and result
/// encoding \p resultEncoding.
int64_t getConvertCost(Value convertSrc, Attribute resultEncoding) {
  auto srcType = cast<RankedTensorType>(convertSrc.getType());
  auto resultType = srcType.cloneWithEncoding(resultEncoding);
  if (cvtReordersRegisters(srcType, resultType))
    return 0;

  // Measure the number of bytes that we're manipulating with the
  // ConvertLayoutOp. We pessimistically assume that we round-trip
  // through shared memory and that we cannot vectorise sub-register
  // loads/stores, so we set a minimum element count of 32 (the warp
  // size and number of shared memory banks) and minimum bitwidth of
  // 32 (the width per bank of the shared memory load/store unit).
  auto convertLayoutBytes = getByteCount(convertSrc, 32, 32);
  // We measure costs in standardised milli-SM-cycles. The smem load
  // and store each cost 8 * convertLayoutBytes, and then we double
  // it to account for extra cost due to synchronisation.
  return 32 * convertLayoutBytes;
}

static unsigned getCostFactor(Value result, Attribute rematEncoding) {
  auto tensorType = cast<RankedTensorType>(result.getType());
  unsigned oldElemsPerThread = getUniqueElemsPerThread(tensorType);
  unsigned newElemsPerThread =
      getUniqueElemsPerThread(rematEncoding, tensorType.getShape());
  return std::max(1u, newElemsPerThread / oldElemsPerThread);
}

/// Determine whether rematerializing \p slice is beneficial given that it will
/// eliminate \p convertOp and require creating new convert ops with cost \p
/// newCvtCost.
bool isRematBeneficial(ConvertLayoutOp convertOp, const SetVector<Value> &slice,
                       const DenseMap<Value, Attribute> &layout,
                       int64_t newCvtCost, bool disableRematSplitting) {
  // Identify all operations in the slice
  SetVector<Operation *> sliceOps;
  for (Value v : slice) {
    if (Operation *op = v.getDefiningOp()) {
      sliceOps.insert(op);
    }
  }

  // Determine which values used by operations outside the slice. We can use
  // this to determine whether they will actually survive and therefore need to
  // contribute to the cost.
  SetVector<Value> nonSliceOnlyValues;

  // Identify values that directly have uses outside the slice.
  for (Value v : slice) {
    for (auto &use : v.getUses()) {
      auto *user = use.getOwner();
      if (user == convertOp || sliceOps.contains(user))
        continue;
      // For region branch ops, check whether the values they flow into are in
      // the slice or unused instead.
      if (isa<RegionBranchTerminatorOpInterface>(user))
        user = user->getParentOp();
      if (auto rbi = dyn_cast<RegionBranchOpInterface>(user)) {
        RegionBranchSuccessorMapping mapping;
        rbi.getSuccessorOperandInputMapping(mapping);
        auto it = mapping.find(&use);
        if (it != mapping.end()) {
          // We have found the values this use flows into, check if they are
          // used outside the slice.
          bool isSliceOnly = llvm::all_of(it->second, [&](Value v) {
            return slice.contains(v) || v.use_empty();
          });
          if (isSliceOnly)
            continue;
        }
      }
      nonSliceOnlyValues.insert(v);
      break;
    }
  }

  // Expand the set to all transitive operands in the slice.
  for (size_t i = 0; i < nonSliceOnlyValues.size(); ++i) {
    Value v = nonSliceOnlyValues[i];
    auto *op = v.getDefiningOp();
    // If the operand is a block argument, get the enclosing op.
    op = op ? op : v.getParentBlock()->getParentOp();
    if (auto rbi = dyn_cast<RegionBranchOpInterface>(op)) {
      // Try to determine the operands that flow into this value, and mark them
      // as being used outside the slice.
      RegionBranchInverseSuccessorMapping mapping;
      rbi.getSuccessorInputOperandMapping(mapping);
      auto it = mapping.find(v);
      if (it != mapping.end()) {
        for (auto tiedOperand : it->second)
          if (slice.contains(tiedOperand->get()))
            nonSliceOnlyValues.insert(tiedOperand->get());
        continue;
      }
    }
    // In the general case, propagate to all operands of the op.
    for (auto operand : op->getOperands())
      if (slice.contains(operand))
        nonSliceOnlyValues.insert(operand);
  }

  if (disableRematSplitting && !nonSliceOnlyValues.empty()) {
    LDBG("  skipped rematerialization because it would split the slice");
    return false;
  }

  int64_t convertLayoutCost =
      getConvertCost(convertOp.getSrc(), convertOp.getType().getEncoding());
  int64_t rematerialisationCost = newCvtCost;

  // Evaluate single-use status for every operation in slice
  for (Operation *op : sliceOps) {
    auto dialect = op->getDialect();
    bool isOpUsedOutsideSlice = llvm::any_of(op->getResults(), [&](Value v) {
      return nonSliceOnlyValues.contains(v);
    });

    if (isa<arith::ConstantOp>(op)) {
      // special-case: arith.constant has zero cost
      continue;
    } else if (isa<arith::ArithDialect, math::MathDialect>(dialect)) {
      // this is an arithmetic operation; we distinguish between cheap
      // operations (such as floating point add/mul which can be fused
      // as halves of a single-cycle FMA instruction) and expensive
      // operations which use the special function unit and/or involve
      // multiple instructions.
      int64_t multiplier = isExpensiveMathOp(op) ? 8 : 1;
      for (Value result : op->getResults()) {
        Attribute rematEncoding = layout.lookup(result);
        int64_t cost = multiplier * getByteCount(result);
        // If the new layout increases the amount of work that needs to happen
        // on each thread, account for that.
        unsigned factor = getCostFactor(result, rematEncoding);
        if (!isOpUsedOutsideSlice)
          factor -= 1;
        rematerialisationCost += cost * factor;
      }
      continue;
    }

    // If all of the results of the op are only used within the slice, when we
    // rematerialise, this operation does not get duplicated so it does not
    // contribute to our cost model.
    if (!isOpUsedOutsideSlice)
      continue;

    if (isa<LoadOp>(op) || isa<LocalLoadOp>(op)) {
      // optimistically assume L1-cached:
      for (Value result : op->getResults()) {
        rematerialisationCost += 8 * getByteCount(result);
      }
    } else if (isa<ReduceOp>(op)) {
      // Reduce op introduce much cost.
      auto reduceOp = dyn_cast<ReduceOp>(op);
      ReduceOpHelper helper(reduceOp);
      if (!helper.isAssociative()) {
        // We shouldn't rematerialize a non-associative reduce op if it has
        // multiple use chains.
        LDBG("  skipped rematerialization due to non-associative reduce in the "
             "slice");
        return false;
      }
      rematerialisationCost += helper.getIntraWarpSizeWithUniqueData();
      rematerialisationCost += 8 * helper.getInterWarpSizeWithUniqueData();
    }
  }

  LLVM_DEBUG({
    DBGS() << "  convert layout cost: " << convertLayoutCost << "\n";
    DBGS() << "  rematerialisation cost: " << rematerialisationCost << "\n";
  });

  return convertLayoutCost >= rematerialisationCost;
}

bool LayoutRematerialization::backwardRematerialization(
    ConvertLayoutOp convertOp, bool disableRematSplitting) {
  // Identity conversions with coordinate-rematerialization metadata are
  // semantic backend boundaries. In particular, a block-argument source has
  // no producer for rewriteSlice to clone or map.
  if (isCoordinateRematerializationBoundary(convertOp))
    return false;

  RankedTensorType targetType = convertOp.getType();
  if (isa<DotOperandEncodingAttr>(targetType.getEncoding())) {
    // DotOperand is hoisted by hoistDotOperand for pipelining purposes.
    if (auto parentForOp = convertOp->getParentOfType<scf::ForOp>()) {
      if (getNumStagesOrDefault(parentForOp, 3) > 1) {
        return false;
      }
    }
  }
  Value oldV = convertOp.getSrc();
  LDBG("check backward remat with source " << oldV << " encoding "
                                           << targetType.getEncoding());
  // 1. Take a backward slice of all the tensor dependencies that can be
  // rematerialized.
  SetVector<Value> slice;
  DenseMap<Value, Attribute> layout;
  DenseMap<std::pair<Value, Attribute>, Value> existingRemats;
  LogicalResult result = getRematerializableSlice(
      convertOp.getSrcMutable(), targetType.getEncoding(), slice, layout,
      existingRemats);
  if (result.failed()) {
    LDBG("  getRematerializableSlice failed");
    return false;
  }

  // 2. Determine whether rematerialisation is beneficial.
  if (!isRematBeneficial(convertOp, slice, layout, /*newCvtCost=*/0,
                         disableRematSplitting)) {
    LDBG("  skipped rematerialization because it is not beneficial");
    return false;
  }

  LLVM_DEBUG({
    DBGS() << "  remat convert op " << convertOp << '\n';
    for (Value v : slice)
      DBGS() << "    " << v << '\n';
  });

  // 3. Rewrite the slice.
  rewriteSlice(slice, layout, existingRemats, convertOp);
  return true;
}

void LayoutRematerialization::hoistConvertDotOperand() {
  runHoistConvertPass([&](ConvertLayoutOp convertOp) {
    return hoistConvertDotOperand(convertOp);
  });
}

bool LayoutRematerialization::hoistConvertDotOperand(
    ConvertLayoutOp convertOp) {
  auto targetType = convertOp.getType();
  // The pass is targeted to MMA dot operands

  auto canBePipelined = [&](ConvertLayoutOp convertOp) {
    // FIXME: Check that the parent is a for loop
    auto parent = convertOp->getParentOp();
    if (!parent)
      return false;

    // Find all the dot-like ops in the for loop that have a dot operand
    // encoding on the lhs and check if any of them post-dominates the load +
    // cvt
    SmallVector<Operation *> dotLikeOps;
    parent->walk([&](Operation *op) {
      if (!isa<mlir::triton::DotOpInterface>(op))
        return;
      auto opType = dyn_cast<RankedTensorType>(op->getOperand(0).getType());
      if (!opType)
        return;
      auto dotEnc = dyn_cast<DotOperandEncodingAttr>(opType.getEncoding());
      if (!dotEnc)
        return;
      if (isa<MmaEncodingTrait>(dotEnc.getParent()))
        dotLikeOps.push_back(op);
    });
    if (dotLikeOps.empty())
      return false;
    return llvm::any_of(dotLikeOps, [&](Operation *dot) {
      return postDomInfo.postDominates(dot, convertOp);
    });
  };

  // We move convert #dot_operand next to their loads. This is done
  // so that it's then easy to pipeline these loads
  if (!canBePipelined(convertOp))
    return false;

  // We hoist over any operation that can be done without data movement between
  // threads We do views and elementwise pure ops for now
  auto noDataMovement = [](Operation *op) {
    return (op->hasTrait<OpTrait::Elementwise>() && isMemoryEffectFree(op)) ||
           isa<BroadcastOp, Fp4ToFpOp, ConvertLayoutOp, CastFpOpInterface>(
               op) ||
           isView(op);
  };
  // Stop the slice as soon as we find an operation that cannot be done without
  // data movement between threads
  auto stop = std::not_fn(noDataMovement);

  SetVector<Value> slice;
  DenseMap<Value, Attribute> layout;
  DenseMap<std::pair<Value, Attribute>, Value> existingRemats;
  // Set-up the conversion "cache"
  LogicalResult result = getConvertBackwardSlice(
      convertOp.getSrcMutable(), targetType.getEncoding(), slice, layout,
      existingRemats, stop);
  if (result.failed())
    return false;

  IRMapping mapping;
  OpBuilder builder(convertOp.getContext());
  SetVector<Value> innerSlice;
  for (Value v : slice) {
    if (!v.getDefiningOp()) {
      LLVM_DEBUG(
          { DBGS() << "  Block arguments not supported. Got " << v << "\n"; });
      return false;
    }

    // We expect the leaves of the slice to be Load, descriptor load-like ops,
    // or arith::Constant. This could be generalised if necessary.
    if (!isa<LoadOp, DescriptorLoadLikeOpInterface>(v.getDefiningOp())) {
      auto op = v.getDefiningOp();
      if (isa<arith::ConstantOp>(op) || noDataMovement(op)) {
        innerSlice.insert(v);
        continue;
      } else {
        LLVM_DEBUG({
          DBGS() << "  Leaves must be Load, descriptor load-like ops, or "
                    "Constant. Got "
                 << v << "\n";
        });
        return false;
      }
    }
    Operation *loadOp = v.getDefiningOp();
    builder.setInsertionPointAfter(loadOp);
    auto type = dyn_cast<RankedTensorType>(loadOp->getResult(0).getType());
    if (!type)
      continue;
    // If there is nothing to remat between the leaf op and the convert, we are
    // done.
    if (innerSlice.empty())
      return false;
    auto newType = type.cloneWithEncoding(layout[loadOp->getResult(0)]);
    auto newConvertOp = ConvertLayoutOp::create(builder, convertOp.getLoc(),
                                                newType, loadOp->getResult(0));
    mapping.map(loadOp->getResult(0), newConvertOp.getResult());
  }

  LLVM_DEBUG({
    DBGS() << "  Hoisting " << convertOp << '\n';
    for (Value v : innerSlice)
      DBGS() << "    " << v << '\n';
  });

  rewriteSlice(innerSlice, layout, existingRemats, convertOp, mapping);
  return true;
}

// For convert left we try to hoist them above type extension to reduce the cost
// of the convert.
bool LayoutRematerialization::hoistConvertOnTopOfExtOrBroadcast(
    ConvertLayoutOp convertOp, bool forceHoist, bool disableRematSplitting) {
  // DotOperand is hoisted by hoistDotOperand
  RankedTensorType targetType = convertOp.getType();
  if (isa<DotOperandEncodingAttr>(targetType.getEncoding()))
    return false;

  auto isExtOrBroadcastOp = [](Operation *op) {
    if (isa<arith::ExtSIOp, arith::ExtUIOp, arith::ExtFOp, BroadcastOp,
            ExpandDimsOp>(op)) {
      return true;
    }
    if (auto fpToFpOp = dyn_cast<FpToFpOp>(op)) {
      auto srcType = cast<RankedTensorType>(fpToFpOp.getSrc().getType());
      return getElementBitWidth(srcType) <
             getElementBitWidth(cast<RankedTensorType>(fpToFpOp.getType()));
    }
    return false;
  };
  // 1. Take a backward slice of all the tensor dependencies.
  SetVector<Value> slice;
  DenseMap<Value, Attribute> layout;
  DenseMap<std::pair<Value, Attribute>, Value> existingRemats;
  LogicalResult result = getRematerializableSlice(
      convertOp.getSrcMutable(), targetType.getEncoding(), slice, layout,
      existingRemats, isExtOrBroadcastOp);
  if (result.failed())
    return false;

  SmallVector<std::pair<Operation *, Attribute>> extOrBroadcastOps;
  int64_t newCvtCost = 0;
  unsigned sliceSize = slice.size();
  for (unsigned i = 0; i < sliceSize; i++) {
    Value v = slice[i];
    Operation *op = v.getDefiningOp();
    if (!op || !isExtOrBroadcastOp(op))
      continue;

    Attribute srcEncoding = inferSrcEncoding(op, layout[v]);
    if (!srcEncoding)
      return false;

    // If we can rematerialize the rest of the ext slice we can ignore this ext
    // as it won't need a convert.
    if (succeeded(getRematerializableSlice(op->getOpOperand(0), srcEncoding,
                                           slice, layout, existingRemats)))
      continue;

    extOrBroadcastOps.emplace_back(op, srcEncoding);
    newCvtCost += getConvertCost(op->getOperand(0), srcEncoding);
  }

  if (extOrBroadcastOps.empty())
    return false;
  // Eliminating an over-budget convert-layout scratch allocation takes
  // priority over the upstream perf-cost heuristic (#9194).
  if (!forceHoist) {
    if (!isRematBeneficial(convertOp, slice, layout, newCvtCost,
                           /*disableRematSplitting=*/disableRematSplitting))
      return false;
  }
  IRMapping mapping;
  for (auto [op, srcEncoding] : extOrBroadcastOps) {
    OpBuilder builder(op);
    auto tensorType = cast<RankedTensorType>(op->getOperand(0).getType());
    auto newType = tensorType.cloneWithEncoding(srcEncoding);
    auto newConvertOp = ConvertLayoutOp::create(builder, convertOp.getLoc(),
                                                newType, op->getOperand(0));
    Operation *newOp = builder.clone(*op);
    newOp->setOperand(0, newConvertOp.getResult());
    auto oldType = cast<RankedTensorType>(op->getResult(0).getType());
    newOp->getResult(0).setType(
        oldType.cloneWithEncoding(layout[op->getResult(0)]));
    mapping.map(op->getResult(0), newOp->getResult(0));
    slice.remove(op->getResult(0));
  }
  // 3. Rewrite the slice.
  rewriteSlice(slice, layout, existingRemats, convertOp, mapping);
  return true;
}

bool LayoutRematerialization::hoistConvertIntoConditionals(
    ConvertLayoutOp convertOp) {
  // Take the backward slice of tensor dependencies rooted at the conversion,
  // stopping at conditionals. This subslice is used to initialize the analysis.
  SetVector<Value> slice;
  DenseMap<Value, Attribute> layout;
  DenseMap<std::pair<Value, Attribute>, Value> existingRemats;
  auto isIfOp = [](Operation *op) { return isa<scf::IfOp>(op); };
  if (failed(getRematerializableSlice(convertOp.getSrcMutable(),
                                      convertOp.getType().getEncoding(), slice,
                                      layout, existingRemats, isIfOp)))
    return false;

  // These are the conditional edges above which conversions should be hoisted.
  // The value represents the `scf.if` op result and the operand represents the
  // edge into one of the branches.
  SmallVector<std::pair<Value, OpOperand *>> hoistAbove;

  // The list of `scf.if` op results in the slice that are not rematerializable.
  // Hoisting is terminated at these values.
  SmallVector<OpResult> terminals;

  // This loop recurses through the subslices of the backwards dependencies, so
  // re-query the size of `slice`.
  for (unsigned i = 0; i != slice.size(); ++i) {
    Value v = slice[i];
    auto ifOp = v.getDefiningOp<scf::IfOp>();
    if (!ifOp)
      continue;

    Attribute rootLayout = layout.at(v);
    unsigned resIdx = cast<OpResult>(v).getResultNumber();

    // Take the backward slice along each branch.
    auto thenYield =
        cast<scf::YieldOp>(ifOp.getThenRegion().front().getTerminator());
    auto elseYield =
        cast<scf::YieldOp>(ifOp.getElseRegion().front().getTerminator());

    OpOperand &thenRes = thenYield.getResultsMutable()[resIdx];
    OpOperand &elseRes = elseYield.getResultsMutable()[resIdx];

    auto newSlice = slice;
    auto newLayout = layout;
    auto newExistingRemats = existingRemats;

    LogicalResult thenResult = getRematerializableSlice(
        thenRes, rootLayout, newSlice, newLayout, newExistingRemats, isIfOp);
    LogicalResult elseResult = getRematerializableSlice(
        elseRes, rootLayout, newSlice, newLayout, newExistingRemats, isIfOp);

    // If propagation across both edges of this conditional succeeded, then we
    // don't need to hoist across it. Merge into the current slice.
    if (succeeded(thenResult) && succeeded(elseResult)) {
      slice = std::move(newSlice);
      layout = std::move(newLayout);
      existingRemats = std::move(newExistingRemats);
      continue;
    }

    // If propagation across both edges failed, then this conditional
    // terminates backwards rematerialization.
    if (failed(thenResult) && failed(elseResult)) {
      terminals.push_back(cast<OpResult>(v));
      continue;
    }

    // Only hoist into conditionals inside loops. The assumption is that an if
    // inside a loop executes fewer than the total number of loop iterations,
    // making this hoist profitable.
    if (!isa<scf::ForOp>(ifOp->getParentOp())) {
      terminals.push_back(cast<OpResult>(v));
      continue;
    }

    slice = std::move(newSlice);
    layout = std::move(newLayout);
    existingRemats = std::move(newExistingRemats);
    // The layout conversion can be rematerialized along one edge but not the
    // other. We can hoist the conversion into the other branch. Push this
    // into the subslice list for analysis.
    if (succeeded(thenResult)) {
      hoistAbove.emplace_back(v, &elseRes);
    } else {
      hoistAbove.emplace_back(v, &thenRes);
    }
  }

  // Exit early if there is nothing to do.
  if (hoistAbove.empty())
    return false;

  // Rematerialize failed hoists right before the condtional, and hoist those
  // that succeeded into the branch and then rewrite the slice.
  IRMapping mapping;
  auto hoistRemat = [&](OpBuilder &b, Value v, Attribute encoding) {
    auto tensorType = cast<RankedTensorType>(v.getType());
    auto newType = tensorType.cloneWithEncoding(encoding);
    Value newCvt = ConvertLayoutOp::create(b, convertOp.getLoc(), newType, v);

    mapping.map(v, newCvt);
    slice.remove(v);
  };
  for (Value v : terminals) {
    OpBuilder b(v.getContext());
    b.setInsertionPointAfter(v.getDefiningOp());
    hoistRemat(b, v, layout.at(v));
  }
  for (auto [result, edge] : hoistAbove) {
    OpBuilder b(edge->getOwner());
    hoistRemat(b, edge->get(), layout.at(result));
  }
  rewriteSlice(slice, layout, existingRemats, convertOp, mapping);
  return true;
}

bool backwardRematerialization(ModuleOp module, bool disableRematSplitting) {
  bool changed = false;
  module.walk([&](FuncOp funcOp) {
    LayoutRematerialization layoutRemat(funcOp);
    changed |= layoutRemat.backwardRematerialization(disableRematSplitting);
  });
  return changed;
}

void hoistConvert(ModuleOp module,
                  const DenseSet<Operation *> *forceHoists = nullptr) {
  module.walk([forceHoists](FuncOp funcOp) {
    {
      LayoutRematerialization layoutRemat(funcOp);
      layoutRemat.hoistConvertOnTopOfExtOrBroadcast(forceHoists);
    }
    {
      LayoutRematerialization layoutRemat(funcOp);
      layoutRemat.hoistConvertIntoConditionals();
    }
    {
      LayoutRematerialization layoutRemat(funcOp);
      layoutRemat.hoistConvertDotOperand();
    }
  });
}

void hoistConvert(ModuleOp module, bool disableRematSplitting) {
  module.walk([&](FuncOp funcOp) {
    LayoutRematerialization(funcOp).hoistConvertOnTopOfExtOrBroadcast(
        disableRematSplitting);
    if (disableRematSplitting)
      return;

    LayoutRematerialization(funcOp).hoistConvertIntoConditionals();
    LayoutRematerialization(funcOp).hoistConvertDotOperand();
  });
}

// Prune a store-only layout conversion through a non-reordering reshape:
//
//   local_store(reshape(convert_layout(x)), dst)
//
// becomes:
//
//   local_store(reshape(x), dst)
//
// This is intentionally narrow and runs after layout decisions have already
// been made. The rewrite relies on local_store being a layout-flexible sink:
// the source register encoding may change, but the destination memdesc still
// defines the logical memory layout.
struct PruneLocalStoreOfReshapeConvert : public OpRewritePattern<LocalStoreOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(LocalStoreOp store,
                                PatternRewriter &rewriter) const override {
    auto reshape = store.getSrc().getDefiningOp<ReshapeOp>();
    if (!reshape || reshape.getAllowReorder())
      return failure();
    if (!reshape.getResult().hasOneUse())
      return failure();

    auto convert = reshape.getSrc().getDefiningOp<ConvertLayoutOp>();
    if (!convert || !convert.getResult().hasOneUse())
      return failure();

    auto srcType = dyn_cast<RankedTensorType>(convert.getSrc().getType());
    auto storeSrcType = dyn_cast<RankedTensorType>(store.getSrc().getType());
    if (!srcType || !storeSrcType || !srcType.getEncoding())
      return failure();
    if (srcType.getElementType() != storeSrcType.getElementType())
      return failure();
    if (srcType.getNumElements() != storeSrcType.getNumElements())
      return failure();

    Attribute reshapeEncoding;
    auto *layoutInterface = dyn_cast<DialectInferLayoutInterface>(
        &srcType.getEncoding().getDialect());
    if (!layoutInterface)
      return failure();
    if (failed(layoutInterface->inferReshapeOpEncoding(
            srcType.getShape(), srcType.getEncoding(), storeSrcType.getShape(),
            reshapeEncoding, /*allowReorder=*/false, /*loc=*/std::nullopt)))
      return failure();

    auto reshapeType =
        RankedTensorType::get(storeSrcType.getShape(),
                              storeSrcType.getElementType(), reshapeEncoding);
    rewriter.setInsertionPoint(store);
    auto newReshape = ReshapeOp::create(
        rewriter, reshape.getLoc(), reshapeType, convert.getSrc(),
        reshape.getAllowReorder(), reshape.getEfficientLayout());
    auto newStore = LocalStoreOp::create(
        rewriter, store.getLoc(), newReshape.getResult(), store.getDst());
    newStore->setAttrs(store->getAttrs());
    rewriter.eraseOp(store);
    rewriter.eraseOp(reshape);
    rewriter.eraseOp(convert);
    return success();
  }
};
} // namespace

class TritonGPURemoveLayoutConversionsPass
    : public impl::TritonGPURemoveLayoutConversionsBase<
          TritonGPURemoveLayoutConversionsPass> {
public:
  using Base = impl::TritonGPURemoveLayoutConversionsBase<
      TritonGPURemoveLayoutConversionsPass>;
  using Base::Base;
  // Cleanup convert ops.
  void cleanupConvertOps() {
    MLIRContext *context = &getContext();
    ModuleOp m = getOperation();
    RewritePatternSet cleanUpPatterns(context);
    ConvertLayoutOp::getCanonicalizationPatterns(cleanUpPatterns, context);
    if (applyPatternsGreedily(m, std::move(cleanUpPatterns)).failed()) {
      signalPassFailure();
    }

    LLVM_DEBUG({
      DBGS() << "Module after canonicalizing:\n";
      m.dump();
    });
  }

  void runOnOperation() override {
    MLIRContext *context = &getContext();
    ModuleOp m = getOperation();

    // 1. Propagate layout forward starting from "anchor" ops.
    WalkResult propagation = m.walk([this](FuncOp funcOp) {
      propagateCoordinateRematerialization(funcOp);
      LayoutPropagation layoutPropagation(funcOp, smemBudget);
      layoutPropagation.initAnchorLayout();
      layoutPropagation.propagateLayout();
      if (failed(layoutPropagation.resolveWarpPredicateIslands()))
        return WalkResult::interrupt();
      layoutPropagation.resolveConflicts();
      layoutPropagation.rewrite();
      return WalkResult::advance();
    });
    if (propagation.wasInterrupted())
      return signalPassFailure();

    LLVM_DEBUG({
      DBGS() << "Module after propagating layouts forward:\n";
      m.dump();
    });

    cleanupConvertOps();

    bool changed = false;
    int numIterations = 0;
    do {
      changed = false;
      // 2. For remaining convert ops, try to rematerialize the slice of
      // producer operation to avoid having to convert.
      changed = backwardRematerialization(m, disableRematSplitting);
      LLVM_DEBUG({
        DBGS() << "Module after backward remat:\n";
        m.dump();
      });

      // Cleanup dummy converts created during backward remat.
      cleanupConvertOps();
    } while (changed && ++numIterations < 20);

    // 3. For remaining converts, try to hoist them above cast generating
    // larger size types in order to reduce the cost of the convert op.
    hoistConvert(m, disableRematSplitting);
    LLVM_DEBUG({
      DBGS() << "Module after hoisting converts:\n";
      m.dump();
    });

    // 4. Prepare dead iter args to be cleaned up by dead code elimination in
    // the pattern rewriter below.
    runDeadIterArgElimination(m);

    // 5. Apply clean up patterns to remove dead convert and dead code generated
    // by the previous transformations.
    RewritePatternSet convertCleanup(context);
    ConvertLayoutOp::getCanonicalizationPatterns(convertCleanup, context);
    convertCleanup.add<PruneLocalStoreOfReshapeConvert>(context);
    if (applyPatternsGreedily(m, std::move(convertCleanup)).failed()) {
      signalPassFailure();
    }

    RewritePatternSet scfCleanup(context);
    scf::ForOp::getCanonicalizationPatterns(scfCleanup, context);
    scf::IfOp::getCanonicalizationPatterns(scfCleanup, context);
    if (applyPatternsGreedily(m, std::move(scfCleanup)).failed()) {
      LLVM_DEBUG(DBGS() << "scf cleanup did not converge\n");
    }

    LLVM_DEBUG({
      DBGS() << "Module after final cleanups:\n";
      m.dump();
    });

    // 5. Budget-aware convert elimination. If smemBudget is set, find remaining
    // convert_layout ops whose scratch would push SMEM over budget, and try to
    // eliminate them by propagating the source encoding through their users.
    if (smemBudget > 0) {
      DenseSet<Operation *> forcedHoists = eliminateOverBudgetConverts(m);
      hoistConvert(m, &forcedHoists);
      cleanupConvertOps();
    }
  }

  // Find convert_layout ops that need SMEM scratch and would push total SMEM
  // over budget. For each such convert, if the source is an anchor (like
  // tmem_load) and the users are elementwise ops feeding into local_store/
  // local_load (which can accept any layout), propagate the source layout
  // through the convert's users and erase the convert.
  DenseSet<Operation *> eliminateOverBudgetConverts(ModuleOp m) {
    DenseSet<Operation *> forcedHoists;
    ModuleAllocation allocation(m);
    m.walk([&](FuncOp funcOp) {
      if (allocation.getSharedMemorySize(funcOp) <= smemBudget)
        return;

      // Collect converts whose scratch would push SMEM over budget.
      SmallVector<ConvertLayoutOp> candidates;
      funcOp->walk([&](ConvertLayoutOp cvt) {
        if (!cvtNeedsSharedMemory(cvt))
          return;
        candidates.push_back(cvt);
      });

      for (ConvertLayoutOp cvt : candidates) {
        Attribute srcEnc = cvt.getSrc().getType().getEncoding();
        if (canPropagateSrcEncodingThroughUsers(cvt, srcEnc)) {
          propagateSrcEncodingAndErase(cvt, srcEnc);
        } else {
          forcedHoists.insert(cvt.getOperation());
        }
      }
    });
    return forcedHoists;
  }

  // Check whether we can propagate srcEnc through all transitive users of the
  // convert result until we hit local_store or local_load (which accept any
  // layout) or the value dies. Returns false if any user requires a specific
  // layout that doesn't match srcEnc.
  bool canPropagateSrcEncodingThroughUsers(ConvertLayoutOp cvt,
                                           Attribute srcEnc) {
    unsigned srcEncRank = 0;
    if (auto encTrait = dyn_cast<LayoutEncodingTrait>(srcEnc))
      srcEncRank = encTrait.getRank();

    SmallVector<Value> worklist;
    worklist.push_back(cvt.getResult());
    DenseSet<Value> visited;

    while (!worklist.empty()) {
      Value v = worklist.pop_back_val();
      if (!visited.insert(v).second)
        continue;

      for (OpOperand &use : v.getUses()) {
        Operation *user = use.getOwner();
        // A release is a durable layout fence, never a transparent user.
        if (isa<ReleaseLayoutOp>(user))
          return false;
        // local_store accepts any register layout — it's a sink.
        if (isa<LocalStoreOp>(user))
          continue;
        // Elementwise ops are layout-transparent — propagate through them.
        if (isLayoutTransparent(user)) {
          for (Value result : user->getResults()) {
            auto rtt = dyn_cast<RankedTensorType>(result.getType());
            if (!rtt)
              continue;
            if (srcEncRank > 0 && rtt.getRank() != srcEncRank)
              return false;
            worklist.push_back(result);
          }
          continue;
        }
        // scf.yield passes values through to the parent op's results.
        // For ForOp/WhileOp, the parent results are tied to block arguments
        // and init operands via loop-carried dependencies — in-place type
        // rewriting cannot safely update all of them, so block propagation.
        // For IfOp, the results are simple branches with no loop-carried
        // deps, so propagation is safe if we also follow the IfOp results.
        if (auto yieldOp = dyn_cast<scf::YieldOp>(user)) {
          Operation *parent = yieldOp->getParentOp();
          if (isa<scf::ForOp, scf::WhileOp>(parent))
            return false;
          if (auto ifOp = dyn_cast<scf::IfOp>(parent)) {
            for (Value result : ifOp.getResults()) {
              if (isa<RankedTensorType>(result.getType()))
                worklist.push_back(result);
            }
            continue;
          }
          return false;
        }
        // Any other user (dot, reduce, another convert, etc.) blocks
        // propagation.
        return false;
      }
    }
    return true;
  }

  // Propagate the source encoding through all users of the convert result,
  // rewriting types in place, then erase the convert. For elementwise ops
  // whose other operands have a different encoding, change their local_load
  // to produce the new encoding directly (local_load can produce any layout).
  // If a non-local_load operand has a mismatched encoding, insert a
  // convert_layout on it.
  void propagateSrcEncodingAndErase(ConvertLayoutOp cvt, Attribute srcEnc) {
    IRRewriter rewriter(cvt.getContext());
    Value src = cvt.getSrc();
    Value dst = cvt.getResult();

    // Collect all ops that need type rewriting (forward from convert users).
    SmallVector<Operation *> opsToRewrite;
    SetVector<Operation *> ifOpsToRewrite;
    SmallVector<Value> worklist = {dst};
    DenseSet<Value> visited;

    while (!worklist.empty()) {
      Value v = worklist.pop_back_val();
      if (!visited.insert(v).second)
        continue;
      for (OpOperand &use : v.getUses()) {
        Operation *user = use.getOwner();
        if (isa<LocalStoreOp>(user))
          continue;
        // For scf.yield under scf.if, follow through to the IfOp results.
        // ForOp/WhileOp yields are blocked by
        // canPropagateSrcEncodingThroughUsers.
        if (auto yieldOp = dyn_cast<scf::YieldOp>(user)) {
          if (auto ifOp = dyn_cast<scf::IfOp>(yieldOp->getParentOp())) {
            ifOpsToRewrite.insert(ifOp.getOperation());
            for (Value result : ifOp.getResults()) {
              if (isa<RankedTensorType>(result.getType()))
                worklist.push_back(result);
            }
          }
          continue;
        }
        opsToRewrite.push_back(user);
        for (Value result : user->getResults()) {
          if (isa<RankedTensorType>(result.getType()))
            worklist.push_back(result);
        }
      }
    }

    // Build a set of ops being rewritten for fast lookup.
    DenseSet<Operation *> rewriteSet(opsToRewrite.begin(), opsToRewrite.end());

    // For each op we're rewriting, fix up any operands that aren't in srcEnc.
    // When an operand comes through a chain of elementwise ops from a
    // local_load, rewrite the entire chain to srcEnc.
    for (Operation *op : opsToRewrite) {
      for (OpOperand &operand : op->getOpOperands()) {
        auto ty = dyn_cast<RankedTensorType>(operand.get().getType());
        if (!ty || ty.getEncoding() == srcEnc)
          continue;
        // Walk backward through elementwise ops to find a local_load.
        // Rewrite each op's result type along the way.
        SmallVector<Operation *> backwardChain;
        Value current = operand.get();
        bool foundLocalLoad = false;
        while (auto defOp = current.getDefiningOp()) {
          if (auto localLoad = dyn_cast<LocalLoadOp>(defOp)) {
            foundLocalLoad = true;
            break;
          }
          if (defOp->hasTrait<OpTrait::Elementwise>() ||
              isa<arith::ExtFOp, arith::TruncFOp, arith::ExtUIOp,
                  arith::ExtSIOp, arith::TruncIOp>(defOp)) {
            backwardChain.push_back(defOp);
            // Elementwise ops have one primary input.
            current = defOp->getOperand(0);
            continue;
          }
          break;
        }
        if (foundLocalLoad) {
          // Before mutating types in place, verify that every value in the
          // backward chain (and the local_load) is only used by ops that
          // are also being rewritten or are in the backward chain itself.
          // If a value has users outside this set, in-place mutation would
          // create an encoding mismatch for those external users.
          bool safeToMutate = true;
          auto isSafeUser = [&](Operation *user) {
            return rewriteSet.contains(user) ||
                   llvm::is_contained(backwardChain, user);
          };
          // Check the local_load's result.
          for (Operation *user : current.getUsers()) {
            if (!isSafeUser(user)) {
              safeToMutate = false;
              break;
            }
          }
          // Check each op in the backward chain.
          if (safeToMutate) {
            for (Operation *chainOp : backwardChain) {
              for (Value result : chainOp->getResults()) {
                for (Operation *user : result.getUsers()) {
                  if (!isSafeUser(user)) {
                    safeToMutate = false;
                    break;
                  }
                }
                if (!safeToMutate)
                  break;
              }
              if (!safeToMutate)
                break;
            }
          }
          if (safeToMutate) {
            // Safe: mutate the local_load and chain in place.
            current.setType(cast<RankedTensorType>(current.getType())
                                .cloneWithEncoding(srcEnc));
            for (Operation *chainOp : backwardChain) {
              for (Value result : chainOp->getResults()) {
                if (auto rty = dyn_cast<RankedTensorType>(result.getType()))
                  result.setType(rty.cloneWithEncoding(srcEnc));
              }
            }
          } else {
            // Unsafe: fall back to inserting a convert on this operand.
            rewriter.setInsertionPoint(op);
            auto newTy = ty.cloneWithEncoding(srcEnc);
            auto newCvt = ConvertLayoutOp::create(rewriter, op->getLoc(), newTy,
                                                  operand.get());
            operand.set(newCvt);
          }
        } else {
          // Fallback: insert a convert_layout on this operand.
          rewriter.setInsertionPoint(op);
          auto newTy = ty.cloneWithEncoding(srcEnc);
          auto newCvt = ConvertLayoutOp::create(rewriter, op->getLoc(), newTy,
                                                operand.get());
          operand.set(newCvt);
        }
      }
    }

    // Rewrite result types to use srcEnc.
    unsigned srcEncRank = 0;
    if (auto encTrait = dyn_cast<LayoutEncodingTrait>(srcEnc))
      srcEncRank = encTrait.getRank();
    for (Operation *op : opsToRewrite) {
      for (Value result : op->getResults()) {
        if (auto ty = dyn_cast<RankedTensorType>(result.getType())) {
          if (srcEncRank > 0 && ty.getRank() != srcEncRank)
            continue;
          result.setType(ty.cloneWithEncoding(srcEnc));
        }
      }
    }
    // Rewrite IfOp result types that we propagated through.
    for (Operation *op : ifOpsToRewrite) {
      for (Value result : op->getResults()) {
        if (auto ty = dyn_cast<RankedTensorType>(result.getType())) {
          result.setType(ty.cloneWithEncoding(srcEnc));
        }
      }
    }

    // Replace all uses of the convert result with the convert source.
    dst.replaceAllUsesWith(src);
    cvt.erase();

    LLVM_DEBUG({
      DBGS() << "Eliminated over-budget convert_layout, propagated " << srcEnc
             << " through " << opsToRewrite.size() << " ops\n";
    });
  }
};

} // namespace mlir::triton::gpu
