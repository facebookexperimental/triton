#include "lib/Dialect/TritonGPU/Transforms/WarpSpecialization/PartitionAttrs.h"
#include "mlir/Analysis/SliceAnalysis.h"
#include "mlir/Analysis/TopologicalSortUtils.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Iterators.h"
#include "mlir/Pass/Pass.h"
#include "nvidia/hopper/include/Transforms/Passes.h"
#include "nvidia/hopper/lib/Transforms/WarpSpecialization/CodePartitionUtility.h"
#include "nvidia/hopper/lib/Transforms/WarpSpecialization/Utility.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/Transforms/MMAv5PipelineUtility.h"
#include "triton/Dialect/TritonGPU/Transforms/Partition.h"
#include "triton/Dialect/TritonGPU/Transforms/PipeliningUtility.h"
#include "triton/Dialect/TritonGPU/Transforms/Utility.h"
#include "triton/Dialect/TritonNvidiaGPU/IR/Dialect.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/raw_ostream.h"
#include <cstdlib>

using namespace mlir;
using namespace triton;
using namespace triton::gpu;

// Safe wrapper around getPartitionIds that handles ops without partition attrs.
static SetVector<int> safeGetPartitionIds(Operation *op) {
  if (!op->hasAttr(kPartitionAttrName))
    return {};
  return getPartitionIds(op);
}

namespace ttng = triton::nvidia_gpu;

#define DEBUG_TYPE "tritongpu-partition-scheduling"
#define DBGS() (llvm::dbgs() << "[" DEBUG_TYPE "]: ")
#define LDBG(X) LLVM_DEBUG(DBGS() << X << "\n")
namespace {

inline bool isEpilogueStoreOp(Operation *op) {
  return isa<DescriptorStoreOp, ttng::AsyncTMACopyLocalToGlobalOp,
             ttng::TMAStoreTokenWaitOp>(op);
}

// A TMAStoreTokenWaitOp that waits on an async_tma_reduce / descriptor_reduce.
// Such a wait must live in the SAME partition as its reduce (usually the
// reduction partition), not the epilogue-store partition: otherwise
// doCodePartition clones the reduce into the store partition to satisfy the
// mis-placed wait, reducing e.g. reduce_dq into global twice (double-count /
// stale-staging garbage). See T279388065.
inline bool isReduceTokenWait(Operation *op) {
  if (!isa<ttng::TMAStoreTokenWaitOp>(op))
    return false;
  for (Value v : op->getOperands())
    if (Operation *d = v.getDefiningOp())
      if (isa<DescriptorReduceOp, ttng::AsyncTMAReduceOp>(d))
        return true;
  return false;
}

/// Check if an operation is an MMA-like operation (MMAv5 or WarpGroupDot).
/// Used for backward slice analysis and data partition detection.
inline bool isMMAOp(Operation *op) {
  return isa<ttng::MMAv5OpInterface>(op) || isa<ttng::WarpGroupDotOp>(op);
}

/// Return a stable identity for an MMAv5 op's accumulator buffer: the backing
/// tensor-memory allocation (tracing through memdesc view/index ops), or null
/// for non-MMAv5 ops (e.g. Hopper WarpGroupDot, whose accumulator lives in
/// registers). Two MMAv5 ops that resolve to the same buffer share a
/// tensor-memory accumulator and therefore form a serial reduction chain
/// (e.g. dq += K0^T·dS0 then dq += K1^T·dS1 into one dq tile). Such MMAs must
/// not be placed in different warp-specialization partitions: concurrent
/// accumulating MMAs into one accumulator race on the shared tile.
inline Operation *getAccumulatorBuffer(Operation *op) {
  auto mma = dyn_cast<ttng::MMAv5OpInterface>(op);
  if (!mma)
    return nullptr;
  Value acc = mma.getAccumulator();
  while (acc) {
    Operation *def = acc.getDefiningOp();
    if (!def)
      return nullptr; // block/iter arg — no static buffer identity here
    if (isa<ttng::TMEMAllocOp>(def))
      return def; // backing allocation: canonical buffer identity
    // Trace ONLY through region-preserving, metadata-only views (same tile,
    // same offset), so the identity is stable across them. Restrict to the
    // known view ops instead of "any op whose operand 0 is a memdesc": an op
    // with several memdesc inputs would otherwise be traversed by blindly
    // following operand 0 and yield a wrong identity.
    if (isa<triton::gpu::MemDescTransOp, triton::gpu::MemDescReinterpretOp>(
            def)) {
      acc = def->getOperand(0);
      continue;
    }
    // Offset-selecting views (memdesc_index) alias the SAME allocation at a
    // DIFFERENT offset: two such views are DISJOINT sub-tiles, not one shared
    // accumulator. Do NOT trace to the backing alloc — that would collapse
    // distinct offsets and falsely group (or hard-error in the Layer-2
    // backstop) independent sub-accumulators. Use the view op itself as the
    // identity: the same view value => the same tile; different offset ops =>
    // different identities.
    if (isa<triton::gpu::MemDescIndexOp>(def))
      return def;
    // Unrecognized producer: do NOT guess an identity. A wrong guess could
    // fabricate an aliasing pair (false backstop error) or, if two distinct
    // ops alias the same tile, silently miss a real one. Bail conservatively
    // (no known buffer) and log so the shape can be handled explicitly.
    LDBG("getAccumulatorBuffer: unrecognized accumulator producer, no buffer "
         "identity: "
         << *def);
    return nullptr;
  }
  return nullptr;
}

static bool isScalarOp(Operation *op);

static void dropWarpSpec(LoopLikeOpInterface loop) {
  loop->removeAttr(triton::kWarpSpecializeAttrName);
  loop->removeAttr(kPartitionStagesAttrName);
  loop->removeAttr(kPartitionTypesAttrName);
  loop->removeAttr(kWarpSpecializeTagAttrName);
  loop->walk([](Operation *op) {
    op->removeAttr(kPartitionAttrName);
    op->removeAttr(kPartitionOutputsAttrName);
  });
}

static LoopLikeOpInterface getEnclosingSupportedLoop(Operation *op) {
  auto loop = op->getParentOfType<LoopLikeOpInterface>();
  if (loop && isa<scf::ForOp, scf::WhileOp>(loop.getOperation()))
    return loop;
  return {};
}

//===----------------------------------------------------------------------===//
// Op Categories and Scheduling Template Infrastructure
//===----------------------------------------------------------------------===//
//
// This section defines the categorization framework for partition scheduling.
// The goal is to categorize ops first, then apply templated scheduling rules.
// Currently this is used for analysis/logging only - the actual scheduling
// logic is unchanged.

/// Categories of operations for partition scheduling.
enum class OpCategory {
  Load,          // TMA loads
  MMA,           // MMA operations
  MemDescView,   // Memory descriptor views
  EpilogueStore, // Descriptor stores
  TMAReduction,  // TMA reduction operations
  Relay,         // One-warp 2-CTA DSMEM completion relay
  DataPartition, // Ops exclusive to one MMA's slice
  Correction,    // Cross-iteration MMA users
  Default        // Everything else
};

/// Sentinel value for ops shared across multiple data partition groups.
static constexpr unsigned SHARED_DPID = UINT_MAX;

/// Get a string representation of an OpCategory.
static llvm::StringRef toString(OpCategory category) {
  switch (category) {
  case OpCategory::Load:
    return "Load";
  case OpCategory::MMA:
    return "MMA";
  case OpCategory::MemDescView:
    return "MemDescView";
  case OpCategory::EpilogueStore:
    return "EpilogueStore";
  case OpCategory::TMAReduction:
    return "TMAReduction";
  case OpCategory::Relay:
    return "Relay";
  case OpCategory::Correction:
    return "Correction";
  case OpCategory::DataPartition:
    return "DataPartition";
  case OpCategory::Default:
    return "Default";
  }
  llvm_unreachable("Unknown OpCategory");
}

//===----------------------------------------------------------------------===//
// Data Partition Detection
//===----------------------------------------------------------------------===//

/// Collect backward slice for an MMA operation.
/// Enhanced to enter scf.if regions: when an scf.if op is in the slice,
/// follow yield operands in the then/else blocks backward. This captures
/// ops like tmem_load QK and mulf(QK*scale) in flex attention that feed
/// into scf.if yield operands but are missed by standard getBackwardSlice.
static SetVector<Operation *> collectMMABackwardSlice(LoopLikeOpInterface loop,
                                                      Operation *mmaOp) {
  SetVector<Operation *> slice;
  BackwardSliceOptions options;
  options.omitBlockArguments = true;
  options.inclusive = false;
  options.filter = [&](Operation *op) {
    return loop->isAncestor(op) && !isMMAOp(op);
  };
  for (Value operand : mmaOp->getOperands()) {
    (void)getBackwardSlice(operand, &slice, options);
  }

  // Enter scf.if regions: follow yield operands backward until fixpoint.
  // getBackwardSlice adds scf.if ops to the slice but does NOT enter their
  // regions. Only follow yield operands that correspond to scf.if results
  // actually consumed by ops already in the slice. This prevents pulling in
  // ops from other data partitions (e.g., in flex attention, scf.if yields
  // values for both dp0 and dp1 — we only want the one used by this MMA).
  DenseSet<Operation *> visitedIfs;
  bool changed = true;
  while (changed) {
    changed = false;
    for (Operation *op : llvm::to_vector(slice)) {
      auto ifOp = dyn_cast<scf::IfOp>(op);
      if (!ifOp || !visitedIfs.insert(ifOp).second)
        continue;
      // Find which scf.if results are actually used by ops in the slice.
      DenseSet<unsigned> usedResultIndices;
      for (unsigned i = 0; i < ifOp.getNumResults(); ++i) {
        for (Operation *user : ifOp.getResult(i).getUsers()) {
          if (slice.contains(user) ||
              llvm::any_of(mmaOp->getOperands(), [&](Value v) {
                return v.getDefiningOp() == user;
              })) {
            usedResultIndices.insert(i);
            break;
          }
        }
      }
      // Follow only the yield operands for used results.
      for (Region *region : {&ifOp.getThenRegion(), &ifOp.getElseRegion()}) {
        if (region->empty())
          continue;
        auto *yieldOp = region->front().getTerminator();
        for (unsigned idx : usedResultIndices) {
          if (idx < yieldOp->getNumOperands()) {
            unsigned prevSize = slice.size();
            (void)getBackwardSlice(yieldOp->getOperand(idx), &slice, options);
            if (slice.size() > prevSize)
              changed = true;
          }
        }
      }
    }
  }

  return slice;
}

//===----------------------------------------------------------------------===//
// Debug Utilities
//==-----------------------------------------------------------------====//

/// Get the loop depth of an operation.
static unsigned getLoopDepth(Operation *op) {
  unsigned depth = 0;
  Operation *parent = op->getParentOp();
  while (parent) {
    if (isa<scf::ForOp, scf::WhileOp>(parent))
      depth++;
    parent = parent->getParentOp();
  }
  return depth;
}

/// Get a one-line pretty representation of an operation for debug printing.
/// Format: "op_name <shape> (depth=N)"
static std::string prettyOp(Operation *op) {
  std::string result;
  llvm::raw_string_ostream os(result);

  // Op name (short form without dialect prefix)
  StringRef opName = op->getName().getStringRef();
  size_t dotPos = opName.rfind('.');
  if (dotPos != StringRef::npos)
    os << opName.substr(dotPos + 1);
  else
    os << opName;

  // Result type info (shape + element type for tensors/memdescs)
  if (op->getNumResults() > 0) {
    SmallVector<std::string> typeStrs;
    for (Value r : op->getResults()) {
      Type ty = r.getType();
      std::string ts;
      llvm::raw_string_ostream tos(ts);
      if (auto tensorTy = dyn_cast<RankedTensorType>(ty)) {
        tos << "<";
        for (unsigned d = 0; d < tensorTy.getRank(); d++) {
          if (d > 0)
            tos << "x";
          tos << tensorTy.getDimSize(d);
        }
        tos << "x" << tensorTy.getElementType() << ">";
      } else if (auto memDescTy = dyn_cast<MemDescType>(ty)) {
        tos << "<memdesc ";
        for (unsigned d = 0; d < memDescTy.getRank(); d++) {
          if (d > 0)
            tos << "x";
          tos << memDescTy.getShape()[d];
        }
        tos << ">";
      }
      if (!ts.empty())
        typeStrs.push_back(std::move(ts));
    }
    if (!typeStrs.empty()) {
      os << " ";
      for (unsigned i = 0; i < typeStrs.size(); i++) {
        if (i > 0)
          os << ", ";
        os << typeStrs[i];
      }
    }
  }

  os << " (depth=" << getLoopDepth(op) << ")";
  return result;
}

//===----------------------------------------------------------------------===//
// Scheduling Options and Partition Layout
//===----------------------------------------------------------------------===//
//
// Tuning knobs control how categories map to partitions.
// The partition layout is determined by the categorizer results + options.

/// Tuning knobs for partition scheduling.
struct SchedulingOptions {
  bool mergeCorrection = false;
  bool mergeEpilogue = false;
  bool mergeEpilogueToComputation = false;
  bool mergeReduction = false;
  bool separateEpilogueStore = false;
};

/// Holds all partition pointers created by createPartitionLayout.
struct PartitionLayout {
  Partition *correctionPartition = nullptr;
  Partition *reductionPartition = nullptr;
  Partition *gemmPartition = nullptr;
  Partition *loadPartition = nullptr;
  Partition *epiloguePartition = nullptr;
  Partition *epilogueStorePartition = nullptr;
  Partition *relayPartition = nullptr;
  Partition *defaultPartition = nullptr; // computed alias
  SmallVector<Partition *, 2> computationPartitions;

  /// Fallback: correction -> reduction -> epilogue -> first computation.
  Partition *getDefaultPartition() const {
    if (correctionPartition)
      return correctionPartition;
    if (reductionPartition)
      return reductionPartition;
    if (epiloguePartition)
      return epiloguePartition;
    if (!computationPartitions.empty())
      return computationPartitions.back();
    return nullptr;
  }

  bool hasGemm() const { return gemmPartition != nullptr; }

  /// Create a computation partition and set it as the default.
  /// Used by the WarpGroupDotOp data partition fallback to ensure
  /// computation partitions get lower indices than the load partition,
  /// making one of them the default (index 0) warp group.
  Partition *makeDefaultPartition(PartitionSet &schedule) {
    auto *part = schedule.addPartition(0);
    part->setType("computation");
    computationPartitions.push_back(part);
    if (!defaultPartition)
      defaultPartition = part;
    return part;
  }

  /// Promote an existing partition to index 0 (default warp group) by
  /// swapping it with whatever is currently at index 0. Call after ops
  /// have been assigned so that op annotations are updated correctly.
  void makeDefaultPartition(PartitionSet &schedule, Partition *part,
                            LoopLikeOpInterface loop) {
    if (!part || part->getIndex() == 0)
      return;
    schedule.swapPartitions(0, part->getIndex(), loop);
    defaultPartition = part;
  }
};

//===----------------------------------------------------------------------===//
// OpCategorizer - Categorizes operations for scheduling
//===----------------------------------------------------------------------===//

/// Information about a categorized operation.
struct CategorizedOp {
  Operation *op;
  OpCategory category;
  unsigned dataPartitionId = 0;
  Operation *parentMMA = nullptr;
};

/// Categorizes operations in a loop for partition scheduling.
class OpCategorizer {
public:
  OpCategorizer(LoopLikeOpInterface mainLoop, ArrayRef<Operation *> mmaOps)
      : mainLoop(mainLoop), mmas(mmaOps.begin(), mmaOps.end()) {
    // Keep the same nearest-loop traversal used by getInitialSchedule so
    // collective control flow does not hide an immediately nested loop.
    getLoopBodyRegion(mainLoop).walk([&](scf::ForOp nestedLoop) {
      if (getEnclosingSupportedLoop(nestedLoop) == mainLoop)
        loops.push_back(cast<LoopLikeOpInterface>(nestedLoop.getOperation()));
    });
    loops.push_back(mainLoop);
  }

  /// Categorize all operations in the loop.
  void categorize() {
    collectMMABackwardSlices();
    categorizeLoads();
    categorizeMMAs();
    categorizeEpilogueStores();
    categorizeTMAReductions();
    categorizeRelays();
    categorizeCorrectionOps(); // Before DataPartition to prevent stealing
    categorizeDataPartitionOps();
  }

  /// Get operations in a specific category.
  SmallVector<CategorizedOp> getOpsInCategory(OpCategory cat) const {
    SmallVector<CategorizedOp> result;
    for (Operation *op : opCategoryOrder) {
      const CategorizedOp &catOp = opCategories.at(op);
      if (catOp.category == cat)
        result.push_back(catOp);
    }
    return result;
  }

  /// Get the detected data partition factor.
  unsigned getDataPartitionFactor() const { return dataPartitionFactor; }

  /// Get all MMAs.
  ArrayRef<Operation *> getMMAs() const { return mmas; }

  /// Check if any MMAs are MMAv5 (Blackwell).
  bool hasMMAv5() const {
    return llvm::any_of(
        mmas, [](Operation *op) { return isa<ttng::MMAv5OpInterface>(op); });
  }

  /// True when the WS loop nest contains a register tt.dot (e.g. mma.sync at
  /// BLOCK_M=32) and no MMA that `mmas` tracks (MMAv5 / WarpGroupDot).
  bool hasUntrackedRegisterDot() const {
    if (!mmas.empty())
      return false;
    // Copy the lightweight op handle: walk() is non-const but this method is.
    LoopLikeOpInterface loop = mainLoop;
    return loop->walk([](triton::DotOp) { return WalkResult::interrupt(); })
        .wasInterrupted();
  }

  /// True when the WS loop has no MMA but contains an in-register reduction
  /// (tt.reduce). This anchors the no-MMA reduction-kernel path (RMS norm,
  /// LayerNorm, softmax-only) where there is neither an MMA nor a TMA-atomic
  /// reduce to drive a compute partition. Any triton::ReduceOp
  /// (tl.sum/max/min/argmax/...) counts; the walk covers nested loops.
  ///
  /// A register tt.dot is an MMA that `mmas` does not track. When a separate
  /// epilogue partition will be created (`createsEpiloguePartition`), the
  /// reduction layout would put the dot in "reduction" but the K loop carrying
  /// its accumulator in "epilogue", so the anchor is off and the kernel gets
  /// the plain register-GEMM layout. Without an epilogue partition the
  /// reduction partition holds the dot, its K loop and the epilogue together,
  /// which is coherent, so the anchor stays on.
  bool hasComputeAnchorNoMMA(bool createsEpiloguePartition) const {
    if (!mmas.empty())
      return false;
    if (createsEpiloguePartition && hasUntrackedRegisterDot())
      return false;
    // Copy the lightweight op handle: walk() is non-const but this method is.
    LoopLikeOpInterface loop = mainLoop;
    return loop->walk([](triton::ReduceOp) { return WalkResult::interrupt(); })
        .wasInterrupted();
  }

  /// True when a tmem_load after the main loop reads a TMEM value it produced.
  bool hasPostLoopTMemRead() const {
    // Copy the lightweight op handle: getOperation() is non-const.
    LoopLikeOpInterface loop = mainLoop;
    Operation *loopOp = loop.getOperation();
    for (Operation *op = loopOp->getNextNode(); op; op = op->getNextNode()) {
      WalkResult found = op->walk([&](ttng::TMEMLoadOp load) {
        Value dep = load.getDep();
        return dep && dep.getDefiningOp() == loopOp ? WalkResult::interrupt()
                                                    : WalkResult::advance();
      });
      if (found.wasInterrupted())
        return true;
    }
    return false;
  }

  /// Get the shared ops (ops appearing in multiple MMA backward slices).
  const DenseSet<Operation *> &getSharedOps() const { return sharedOps; }

  /// Get the dpId for an op. Returns SHARED_DPID if the op is shared across
  /// groups, or 0 if the op has no dpId assigned.
  unsigned getDpId(Operation *op) const {
    auto it = opToDpId.find(op);
    return it != opToDpId.end() ? it->second : 0;
  }

  const DenseMap<Operation *, unsigned> &getOpToDpIdMap() const {
    return opToDpId;
  }

  /// Pretty-print all categorized ops grouped by category.
  void printCategorizedOps(llvm::raw_ostream &os) const {
    os << "=== OpCategorizer Results ===\n";
    os << "  Loops: " << loops.size() << ", MMAs: " << mmas.size()
       << ", dpFactor: " << dataPartitionFactor << "\n";

    // Group ops by category in deterministic order
    constexpr OpCategory categoryOrder[] = {
        OpCategory::MMA,          OpCategory::Load,
        OpCategory::MemDescView,  OpCategory::EpilogueStore,
        OpCategory::TMAReduction, OpCategory::Correction,
        OpCategory::Relay,        OpCategory::DataPartition,
        OpCategory::Default};

    for (OpCategory cat : categoryOrder) {
      SmallVector<const CategorizedOp *> ops;
      for (Operation *op : opCategoryOrder) {
        const CategorizedOp &catOp = opCategories.at(op);
        if (catOp.category == cat)
          ops.push_back(&catOp);
      }
      if (ops.empty())
        continue;

      os << "  [" << toString(cat) << "] (" << ops.size() << " ops):\n";
      for (const auto *catOp : ops) {
        os << "    " << prettyOp(catOp->op);
        if (catOp->dataPartitionId > 0 ||
            catOp->category == OpCategory::DataPartition)
          os << " [dp=" << catOp->dataPartitionId << "]";
        os << "\n";
      }
    }
  }

private:
  void collectMMABackwardSlices() {
    // Only process innermost loop's MMAs for data partitioning
    LoopLikeOpInterface innermostLoop = loops.empty() ? mainLoop : loops[0];

    SmallVector<Operation *> loopMmas;
    for (auto mmaOp : mmas) {
      // Collective control flow, such as a per-tile bounds guard, does not
      // introduce a new scheduling scope.  Select MMAs by their nearest
      // enclosing loop so MMAs nested in an scf.if still participate in the
      // enclosing loop's data partitioning, while MMAs in a nested loop do
      // not.
      if (getEnclosingSupportedLoop(mmaOp) == innermostLoop)
        loopMmas.push_back(mmaOp);
    }

    if (loopMmas.size() < 2) {
      dataPartitionFactor = 1;
      return;
    }

    // Collect backward slice for each MMA
    for (auto mmaOp : loopMmas) {
      mmaToSlice[mmaOp] = collectMMABackwardSlice(innermostLoop, mmaOp);
    }

    // Group dependent MMAs using union-find.
    // MMA B depends on MMA A if A's result feeds (directly or via iter args
    // and intermediate ops) into B's operands.
    // Strategy: For each MMA, collect its forward user set (excluding other
    // MMAs). If that forward set overlaps with another MMA's backward slice,
    // they are dependent.
    unsigned n = loopMmas.size();
    SmallVector<unsigned> parent(n);
    std::iota(parent.begin(), parent.end(), 0);
    std::function<unsigned(unsigned)> find = [&](unsigned x) -> unsigned {
      return parent[x] == x ? x : parent[x] = find(parent[x]);
    };
    auto unite = [&](unsigned a, unsigned b) { parent[find(a)] = find(b); };

    // Build forward reachability from each MMA result (through iter args too)
    for (unsigned i = 0; i < n; ++i) {
      Operation *mmaOp = loopMmas[i];
      // Collect all ops reachable from this MMA's results
      DenseSet<Operation *> forwardSet;
      SmallVector<Value> worklist;
      for (Value result : mmaOp->getResults())
        worklist.push_back(result);

      // Also follow cross-iteration paths: MMA result → yield → iter arg
      for (OpOperand &use : mmaOp->getUses()) {
        if (use.getOwner() == getLoopBodyTerminator(innermostLoop)) {
          if (BlockArgument arg =
                  getLoopCarriedBodyArg(innermostLoop, use.getOperandNumber()))
            worklist.push_back(arg);
        }
      }

      while (!worklist.empty()) {
        Value val = worklist.pop_back_val();
        for (Operation *user : val.getUsers()) {
          if (!innermostLoop->isAncestor(user))
            continue;
          if (isMMAOp(user))
            continue; // Don't traverse through other MMAs
          if (!forwardSet.insert(user).second)
            continue; // Already visited
          for (Value result : user->getResults())
            worklist.push_back(result);
          // When the forward walk enters an scf.if region and hits
          // scf.yield, continue from the corresponding scf.if result
          // so the forward set escapes the region. Only follow the
          // specific result index matching the yield operand to avoid
          // merging both data partitions' forward sets through a
          // shared multi-result scf.if.
          if (auto yieldOp = dyn_cast<scf::YieldOp>(user)) {
            if (auto ifOp = dyn_cast<scf::IfOp>(user->getParentOp())) {
              for (OpOperand &operand : yieldOp->getOpOperands()) {
                if (operand.get() == val) {
                  unsigned idx = operand.getOperandNumber();
                  if (idx < ifOp.getNumResults())
                    worklist.push_back(ifOp.getResult(idx));
                }
              }
            }
          }
        }
      }

      // Check if any other MMA's backward slice overlaps with this forward set
      for (unsigned j = 0; j < n; ++j) {
        if (i == j || find(i) == find(j))
          continue;
        auto &slice = mmaToSlice[loopMmas[j]];
        for (Operation *op : slice) {
          if (forwardSet.contains(op)) {
            unite(i, j);
            break;
          }
        }
      }
    }

    // Accumulator-chained MMAs must share a data-partition group. Two MMAs
    // whose accumulators alias the same tensor-memory buffer form a serial
    // reduction (e.g. dq += K0^T·dS0 then dq += K1^T·dS1 into one dq tile).
    // The forward walk above stops at MMAs and never sees this dependency (it
    // flows through the accumulator memdesc/token, not an SSA result operand),
    // so without this the two dq dots would be counted as independent groups
    // and split across partitions, racing on the shared accumulator. Union
    // MMAs that write the same accumulator buffer so they stay together.
    DenseMap<Operation *, unsigned> accBufToMma;
    for (unsigned i = 0; i < n; ++i) {
      Operation *buf = getAccumulatorBuffer(loopMmas[i]);
      if (!buf)
        continue;
      auto it = accBufToMma.find(buf);
      if (it == accBufToMma.end())
        accBufToMma[buf] = i;
      else
        unite(i, it->second);
    }

    // An op is shared only when it feeds MMAs in different dependency groups.
    // Counting raw MMA slices incorrectly marks common producers of a serial
    // MMA chain as shared. For example, two K-sliced PV MMAs consume the same
    // softmax P tile and accumulate into the same output; their P chain must
    // remain local to that compute group rather than being moved to the
    // default/correction partition and staged back through SMEM.
    DenseMap<Operation *, unsigned> opToFirstGroup;
    for (unsigned i = 0; i < n; ++i) {
      unsigned group = find(i);
      for (Operation *op : mmaToSlice[loopMmas[i]]) {
        auto [it, inserted] = opToFirstGroup.try_emplace(op, group);
        if (!inserted && it->second != group)
          sharedOps.insert(op);
      }
    }

    // Count distinct groups that have exclusive (non-shared) ops
    DenseSet<unsigned> groupsWithExclusiveOps;
    for (unsigned i = 0; i < n; ++i) {
      auto &slice = mmaToSlice[loopMmas[i]];
      for (Operation *op : slice) {
        if (!sharedOps.contains(op) && !isa<arith::ConstantOp>(op)) {
          groupsWithExclusiveOps.insert(find(i));
          break;
        }
      }
    }

    dataPartitionFactor =
        groupsWithExclusiveOps.size() > 1 ? groupsWithExclusiveOps.size() : 1;

    LLVM_DEBUG(llvm::dbgs() << "[data-partition] " << n << " MMAs → "
                            << groupsWithExclusiveOps.size()
                            << " independent groups (dpFactor="
                            << dataPartitionFactor << ")\n");

    // Build opToDpId map for ALL ops reachable from MMAs.
    // This is the single source of truth for data partition ID assignment.
    if (dataPartitionFactor > 1) {
      // Normalize group IDs to contiguous 0..dpFactor-1 range.
      DenseMap<unsigned, unsigned> rootToGroupId;
      unsigned nextGroupId = 0;
      for (unsigned i = 0; i < n; ++i) {
        unsigned root = find(i);
        if (!rootToGroupId.count(root))
          rootToGroupId[root] = nextGroupId++;
      }

      // Assign dpId to MMAs themselves.
      for (unsigned i = 0; i < n; ++i) {
        unsigned groupId = rootToGroupId[find(i)];
        opToDpId[loopMmas[i]] = groupId;
      }

      // Assign dpId to all backward slice ops.
      for (unsigned i = 0; i < n; ++i) {
        unsigned groupId = rootToGroupId[find(i)];
        for (Operation *op : mmaToSlice[loopMmas[i]]) {
          auto it = opToDpId.find(op);
          if (it == opToDpId.end()) {
            opToDpId[op] = groupId;
          } else if (it->second != groupId) {
            it->second = SHARED_DPID;
          }
        }
      }

      // Assign dpId to pre-loop ops: follow MMA operands backward across
      // the loop boundary. Ops defined outside the innermost loop that
      // feed exclusively into one MMA group get that group's dpId.
      for (unsigned i = 0; i < n; ++i) {
        unsigned groupId = rootToGroupId[find(i)];
        Operation *mmaOp = loopMmas[i];
        SmallVector<Operation *> worklist;
        for (Value operand : mmaOp->getOperands()) {
          if (auto *defOp = operand.getDefiningOp()) {
            if (!innermostLoop->isAncestor(defOp))
              worklist.push_back(defOp);
          }
        }
        // Also follow pre-loop ops from the backward slice.
        for (Operation *op : mmaToSlice[mmaOp]) {
          for (Value operand : op->getOperands()) {
            if (auto *defOp = operand.getDefiningOp()) {
              if (!innermostLoop->isAncestor(defOp) &&
                  mainLoop->isAncestor(defOp))
                worklist.push_back(defOp);
            }
          }
        }
        DenseSet<Operation *> visited;
        while (!worklist.empty()) {
          Operation *op = worklist.pop_back_val();
          if (!visited.insert(op).second)
            continue;
          auto it = opToDpId.find(op);
          if (it == opToDpId.end()) {
            opToDpId[op] = groupId;
          } else if (it->second != groupId) {
            it->second = SHARED_DPID;
          }
          for (Value operand : op->getOperands()) {
            if (auto *defOp = operand.getDefiningOp()) {
              if (mainLoop->isAncestor(defOp) &&
                  !innermostLoop->isAncestor(defOp))
                worklist.push_back(defOp);
            }
          }
        }
      }

      // Assign dpId to post-loop ops: follow loop results forward.
      // Each loop result traces back to a specific MMA group's yield.
      auto yieldOp = getLoopBodyTerminator(innermostLoop);
      // Helper: find dpId for an in-loop op by walking backward through its
      // operand chain until we find an op in opToDpId. This handles ops like
      // l_i0 (softmax sum accumulation) that are not in any MMA's backward
      // slice but whose operands (e.g., alpha from the correction chain) are.
      auto findDpIdBackward = [&](Operation *startOp) -> unsigned {
        SmallVector<Operation *> bwWorklist;
        DenseSet<Operation *> bwVisited;
        bwWorklist.push_back(startOp);
        while (!bwWorklist.empty()) {
          Operation *op = bwWorklist.pop_back_val();
          if (!bwVisited.insert(op).second)
            continue;
          auto foundIt = opToDpId.find(op);
          if (foundIt != opToDpId.end())
            return foundIt->second;
          for (Value operand : op->getOperands())
            if (auto *defOp = operand.getDefiningOp())
              if (innermostLoop->isAncestor(defOp))
                bwWorklist.push_back(defOp);
        }
        return SHARED_DPID;
      };
      for (unsigned argIdx = 0; argIdx < innermostLoop->getNumResults();
           ++argIdx) {
        Value yieldVal = yieldOp->getOperand(argIdx);
        Operation *yieldDef = yieldVal.getDefiningOp();
        if (!yieldDef)
          continue;
        auto it = opToDpId.find(yieldDef);
        // If the yield def is not directly in opToDpId (e.g., softmax sum
        // accumulation ops that don't feed any MMA), walk backward through
        // its operand chain to find an ancestor with a known dpId.
        if (it == opToDpId.end()) {
          unsigned backwardDpId = findDpIdBackward(yieldDef);
          if (backwardDpId == SHARED_DPID)
            continue;
          opToDpId[yieldDef] = backwardDpId;
          it = opToDpId.find(yieldDef);
        }
        unsigned yieldDpId = it->second;
        if (yieldDpId == SHARED_DPID)
          continue;
        // Follow the loop result to post-loop consumers.
        Value loopResult = innermostLoop->getResult(argIdx);
        SmallVector<Operation *> postWorklist;
        for (Operation *user : loopResult.getUsers())
          postWorklist.push_back(user);
        DenseSet<Operation *> postVisited;
        while (!postWorklist.empty()) {
          Operation *op = postWorklist.pop_back_val();
          if (!postVisited.insert(op).second)
            continue;
          if (innermostLoop->isAncestor(op))
            continue;
          auto pit = opToDpId.find(op);
          if (pit == opToDpId.end()) {
            opToDpId[op] = yieldDpId;
          } else if (pit->second != yieldDpId) {
            pit->second = SHARED_DPID;
          }
          for (Value result : op->getResults())
            for (Operation *user : result.getUsers())
              postWorklist.push_back(user);
        }
      }

      LLVM_DEBUG({
        llvm::dbgs() << "[data-partition] opToDpId map (" << opToDpId.size()
                     << " entries):\n";
        unsigned sharedCount = 0;
        for (auto &[op, dpId] : opToDpId) {
          if (dpId == SHARED_DPID)
            sharedCount++;
        }
        llvm::dbgs() << "  shared ops: " << sharedCount << "\n";
      });
    }
  }

  void categorizeLoads() {
    for (auto loop : loops) {
      for (Operation &op : *getLoopBodyBlock(loop)) {
        if (!isa<DescriptorLoadOp, DescriptorGatherOp>(op))
          continue;

        addCategorizedOp(&op, OpCategory::Load);
      }
    }
  }

  void categorizeMMAs() {
    for (auto mmaOp : mmas) {
      unsigned dpId = getDpId(mmaOp);
      addCategorizedOp(mmaOp, OpCategory::MMA, dpId, mmaOp);

      // Categorize memory descriptor views feeding into MMA
      SmallVector<Operation *> worklist;
      for (Value operand : mmaOp->getOperands()) {
        if (Operation *defOp = operand.getDefiningOp())
          worklist.push_back(defOp);
      }
      while (!worklist.empty()) {
        Operation *op = worklist.pop_back_val();
        if (!op->hasTrait<OpTrait::MemDescViewTrait>())
          continue;
        if (opCategories.contains(op))
          continue;
        addCategorizedOp(op, OpCategory::MemDescView, getDpId(op), mmaOp);
        if (Operation *defOp = op->getOperand(0).getDefiningOp())
          worklist.push_back(defOp);
      }
    }
  }

  // Pick the category for an epilogue-store-like op. A TMAStoreTokenWaitOp must
  // be co-located with the store/reduce it waits on: when it waits on an
  // async_tma_reduce/descriptor_reduce (categorized TMAReduction -> reduction
  // partition, e.g. the reduce_dq store_reduce), categorize it TMAReduction
  // too. Otherwise it is routed to the epilogue-store partition while the
  // reduce stays in the reduction partition; doCodePartition then CLONES
  // the reduce into the store partition to satisfy the mis-placed wait, so the
  // dq is reduced into global twice (double-count / stale-staging garbage).
  // T279388065.
  static OpCategory epilogueStoreCategoryFor(Operation *op) {
    return isReduceTokenWait(op) ? OpCategory::TMAReduction
                                 : OpCategory::EpilogueStore;
  }

  void categorizeEpilogueStores() {
    // Collect stores inside the loops.
    for (auto loop : loops) {
      getLoopBodyRegion(loop).walk([&](Operation *op) {
        if (isEpilogueStoreOp(op))
          addCategorizedOp(op, epilogueStoreCategoryFor(op));
      });
    }
    // Also collect stores AFTER the main loop in the parent block (e.g., bwd
    // epilogue stores that write gradients after the loop completes).
    Operation *loopOp = mainLoop.getOperation();
    Block *parentBlock = loopOp->getBlock();
    if (!parentBlock)
      return;
    bool afterLoop = false;
    for (Operation &op : *parentBlock) {
      if (&op == loopOp) {
        afterLoop = true;
        continue;
      }
      if (afterLoop && isEpilogueStoreOp(&op)) {
        addCategorizedOp(&op, epilogueStoreCategoryFor(&op));
      }
    }
  }

  void categorizeDataPartitionOps() {
    if (dataPartitionFactor <= 1)
      return;

    // Map exclusive ops to their MMA group's dpId using opToDpId.
    for (auto &[mma, slice] : mmaToSlice) {
      for (Operation *op : slice) {
        if (!sharedOps.contains(op) && !opCategories.contains(op) &&
            !isa<arith::ConstantOp>(op)) {
          unsigned dpId = getDpId(op);
          if (dpId != SHARED_DPID)
            addCategorizedOp(op, OpCategory::DataPartition, dpId, mma);
        }
      }
    }
  }

  void categorizeCorrectionOps() {
    for (auto mmaOp : mmas) {
      LoopLikeOpInterface loop = getEnclosingSupportedLoop(mmaOp);
      unsigned dpId = getDpId(mmaOp);
      for (OpOperand &use : mmaOp->getUses()) {
        if (use.getOwner() != getLoopBodyTerminator(loop))
          continue;
        // MMA result is yielded - find users in next iteration
        BlockArgument arg = getLoopCarriedBodyArg(loop, use.getOperandNumber());
        if (!arg)
          continue;
        for (OpOperand &iterUse : arg.getUses()) {
          Operation *user = iterUse.getOwner();
          if (!opCategories.contains(user)) {
            addCategorizedOp(user, OpCategory::Correction, dpId, mmaOp);
          }
        }
        break;
      }
    }
  }

  /// Categorize TMA reduction operations (descriptor_reduce and
  /// async_tma_reduce).
  void categorizeTMAReductions() {
    auto isReductionOp = [](Operation *op) {
      return isa<DescriptorReduceOp, ttng::AsyncTMAReduceOp>(op);
    };
    for (LoopLikeOpInterface loop : loops) {
      getLoopBodyRegion(loop).walk([&](Operation *op) {
        if (isReductionOp(op))
          addCategorizedOp(op, OpCategory::TMAReduction);
      });
    }
    // Also check the main loop if not in loops
    if (loops.empty()) {
      getLoopBodyRegion(mainLoop).walk([&](Operation *op) {
        if (isReductionOp(op))
          addCategorizedOp(op, OpCategory::TMAReduction);
      });
    }
  }

  void categorizeRelays() {
    getLoopBodyRegion(mainLoop).walk([&](ttng::TwoCTAPeerRelayOp relay) {
      addCategorizedOp(relay, OpCategory::Relay);
    });
  }

  void addCategorizedOp(Operation *op, OpCategory cat,
                        unsigned dataPartitionId = 0,
                        Operation *parentMMA = nullptr) {
    // If no explicit dpId provided, look up from opToDpId map.
    if (dataPartitionId == 0) {
      auto it = opToDpId.find(op);
      if (it != opToDpId.end() && it->second != SHARED_DPID)
        dataPartitionId = it->second;
    }
    if (!opCategories.contains(op))
      opCategoryOrder.insert(op);
    opCategories[op] = CategorizedOp{op, cat, dataPartitionId, parentMMA};
  }

  LoopLikeOpInterface mainLoop;
  SmallVector<LoopLikeOpInterface> loops;
  SmallVector<Operation *> mmas;
  DenseMap<Operation *, CategorizedOp> opCategories;
  SetVector<Operation *> opCategoryOrder;
  DenseMap<Operation *, SetVector<Operation *>> mmaToSlice;
  DenseSet<Operation *> sharedOps;
  DenseMap<Operation *, unsigned> opToDpId;
  unsigned dataPartitionFactor = 1;
};

/// True when createPartitionLayout will create a separate (non-store)
/// "epilogue" partition for this loop.
static bool createsEpiloguePartition(const OpCategorizer &categorizer,
                                     const SchedulingOptions &options) {
  if (options.mergeEpilogue || options.mergeEpilogueToComputation)
    return false;
  bool hasEpilogue =
      !categorizer.getOpsInCategory(OpCategory::EpilogueStore).empty();
  // A post-loop TMEM read with nothing else to take it needs an epilogue
  // partition; left unscheduled it lands in the gemm task. No compute-anchor
  // check is needed: hasComputeAnchorNoMMA() is false whenever hasMMAv5().
  bool hasPostLoopTMemEpilogue =
      !hasEpilogue &&
      categorizer.getOpsInCategory(OpCategory::Correction).empty() &&
      categorizer.getOpsInCategory(OpCategory::TMAReduction).empty() &&
      categorizer.hasMMAv5() && categorizer.hasPostLoopTMemRead();
  return hasEpilogue || hasPostLoopTMemEpilogue;
}

/// Create partitions based on the categorizer results and scheduling options.
/// This replaces the old template system (UnifiedFATemplate, GEMMTemplate,
/// selectTemplate).
static PartitionLayout createPartitionLayout(PartitionSet &schedule,
                                             const OpCategorizer &categorizer,
                                             const SchedulingOptions &options,
                                             bool deferLoadPartition = false) {
  PartitionLayout layout;
  unsigned dpFactor = categorizer.getDataPartitionFactor();
  bool hasCorrection =
      !categorizer.getOpsInCategory(OpCategory::Correction).empty();
  bool hasReduction =
      !categorizer.getOpsInCategory(OpCategory::TMAReduction).empty();
  bool hasEpilogue =
      !categorizer.getOpsInCategory(OpCategory::EpilogueStore).empty();
  bool hasRelay = !categorizer.getOpsInCategory(OpCategory::Relay).empty();
  bool hasMMAv5 = categorizer.hasMMAv5();
  // No-MMA reduction kernels (RMS norm / LayerNorm / softmax-only): no MMA and
  // no TMA-atomic reduce, but an in-register tt.reduce. These need a reduction
  // (default) partition to hold the tensor compute. Gated to the no-MMA case so
  // MMA kernels are unaffected.
  bool hasComputeAnchor = categorizer.hasComputeAnchorNoMMA(
      createsEpiloguePartition(categorizer, options));

  LLVM_DEBUG(llvm::dbgs() << "[partition-layout] dpFactor=" << dpFactor
                          << ", hasCorrection=" << hasCorrection
                          << ", hasReduction=" << hasReduction
                          << ", hasEpilogue=" << hasEpilogue
                          << ", hasMMAv5=" << hasMMAv5
                          << ", hasComputeAnchor=" << hasComputeAnchor << "\n");

  // Correction partition: needed when we have correction ops and not merging.
  if (hasCorrection && !options.mergeCorrection) {
    layout.correctionPartition = schedule.addPartition(0);
    layout.correctionPartition->setType("correction");
  }

  // Reduction partition: for bwd TMA-reduce kernels, OR no-MMA in-register
  // reduction kernels. Created first so it gets index 0 (the default 4-warp
  // group), which is where the heavy tensor compute belongs.
  if ((hasReduction || hasComputeAnchor) && !options.mergeReduction) {
    layout.reductionPartition = schedule.addPartition(0);
    layout.reductionPartition->setType("reduction");
  }

  // Gemm partition: only when MMAv5 ops exist.
  if (hasMMAv5) {
    layout.gemmPartition = schedule.addPartition(1);
    layout.gemmPartition->setType("gemm");
  }

  // Epilogue partition: for non-store epilogue ops when not merging.
  if (createsEpiloguePartition(categorizer, options)) {
    layout.epiloguePartition = schedule.addPartition(0);
    layout.epiloguePartition->setType("epilogue");
  }

  // Epilogue store partition: dedicated 1-warp partition for epilogue stores.
  // When deferLoadPartition is true, defer creation so computation
  // partitions get lower indices (= default region).
  if (options.separateEpilogueStore && hasEpilogue && !deferLoadPartition) {
    layout.epilogueStorePartition = schedule.addPartition(0);
    layout.epilogueStorePartition->setType("epilogue_store");
  }

  if (hasRelay) {
    layout.relayPartition = schedule.addPartition(0);
    layout.relayPartition->setType("relay");
  }

  // Load partition: created last so it gets the highest partition index,
  // which maps to the default (producer) warp group at runtime.
  // When deferLoadPartition is true, the caller creates it after
  // computation partitions so they get lower indices (= default region).
  if (!deferLoadPartition) {
    layout.loadPartition = schedule.addPartition(0);
    layout.loadPartition->setType("load");
  }

  // Set default partition alias using fallback chain.
  layout.defaultPartition = layout.getDefaultPartition();

  LLVM_DEBUG({
    llvm::dbgs() << "[partition-layout] Created partitions:";
    for (Partition &p : schedule.getPartitions())
      llvm::dbgs() << " " << p.getType() << "(" << p.getIndex() << ")";
    llvm::dbgs() << "\n";
  });

  return layout;
}

} // namespace

//===----------------------------------------------------------------------===//
// assignPartitions
//===----------------------------------------------------------------------===//

static Operation *findDefOpInLoop(LoopLikeOpInterface loop, Value value,
                                  int distance = 0) {
  if (auto arg = dyn_cast<BlockArgument>(value)) {
    if (arg.getParentBlock() != getLoopBodyBlock(loop) ||
        arg == getLoopInductionVar(loop))
      return {};
    // Don't look back more than distance 1.
    if (distance == 1)
      return {};
    Value yielded = getLoopCarriedYieldedValue(loop, arg);
    if (!yielded)
      return {};
    return findDefOpInLoop(loop, yielded, distance + 1);
  }
  Operation *defOp = value.getDefiningOp();
  if (!defOp || !getLoopBodyRegion(loop).isAncestor(defOp->getParentRegion()))
    return {};
  return defOp;
}

// For `op`, invoke `callback` on all the definitions of its inputs from within
// `loop`, which might not be in the same iteration.
static void iterateDefs(LoopLikeOpInterface loop, Operation *op,
                        function_ref<void(OpResult)> callback) {
  Block *body = getLoopBodyBlock(loop);
  visitNestedOperands(op, [&](OpOperand &operand) {
    Value value = operand.get();
    if (value.getParentBlock() != body)
      return;
    auto arg = dyn_cast<BlockArgument>(value);
    if (arg == getLoopInductionVar(loop))
      return;
    auto [def, distance] = getLoopDefinitionAndDistance(loop, operand.get());
    if (def && def.getParentBlock() == body)
      callback(def);
  });
}

// For `op`, invoke `callback` on all its transitive users within `loop`, which
// may be in a future iteration.
static void iterateUsers(LoopLikeOpInterface loop, Operation *op,
                         function_ref<void(Operation *)> callback) {
  Block *body = getLoopBodyBlock(loop);
  SmallVector<OpOperand *> uses;
  DenseSet<OpOperand *> visited;
  for (OpOperand &use : op->getUses())
    uses.push_back(&use);
  while (!uses.empty()) {
    OpOperand *use = uses.pop_back_val();
    if (!visited.insert(use).second)
      continue;
    Operation *owner = body->findAncestorOpInBlock(*use->getOwner());
    if (auto nestedFor = dyn_cast<scf::ForOp>(owner)) {
      // For captured values used inside nested loops, walk the use
      // chain inside the loop to find partitioned consumers.
      SmallVector<Operation *> innerWorklist;
      DenseSet<Operation *> innerVisited;
      for (OpOperand &innerUse : use->get().getUses())
        if (nestedFor->isAncestor(innerUse.getOwner()))
          innerWorklist.push_back(innerUse.getOwner());
      while (!innerWorklist.empty()) {
        Operation *innerOp = innerWorklist.pop_back_val();
        if (!innerVisited.insert(innerOp).second)
          continue;
        if (hasPartition(innerOp)) {
          callback(innerOp);
        } else {
          for (Value result : innerOp->getResults())
            for (OpOperand &u : result.getUses())
              if (nestedFor->isAncestor(u.getOwner()))
                innerWorklist.push_back(u.getOwner());
        }
      }
      continue;
    }
    if (owner != getLoopBodyTerminator(loop)) {
      callback(owner);
      continue;
    }
    BlockArgument arg = getLoopCarriedBodyArg(loop, use->getOperandNumber());
    if (!arg)
      continue;
    for (OpOperand &use : arg.getUses())
      uses.emplace_back(&use);
  }
}

// Helper: schedule an operation to a partition if it is not already scheduled.
// Current scheduling phase name for debug logging.
static const char *currentPhase = "";

static void scheduleOp(Partition *partition, Operation *op) {
  LDBG("[" << currentPhase << "] " << partition->getIndex() << "("
           << partition->getType() << ") <- " << prettyOp(op));
  setPartition(op, partition);
}

static bool tryScheduleOp(Partition *partition, Operation *op) {
  if (hasPartition(op))
    return false;
  scheduleOp(partition, op);
  return true;
}

// Check if any of the inputs to `op` are reachable from a non-null partition.
static bool hasDefPartition(LoopLikeOpInterface loop, Operation *op,
                            PartitionSet &schedule) {
  SmallVector<Operation *> worklist{op};
  DenseSet<Operation *> seen;
  while (!worklist.empty()) {
    Operation *op = worklist.pop_back_val();
    if (!seen.insert(op).second)
      continue;
    if (hasPartition(op))
      return true;
    iterateDefs(loop, op,
                [&](OpResult def) { worklist.push_back(def.getDefiningOp()); });
  }
  return false;
}

// Recursively schedule the users of an operation, stopping when
// encountering an operation that is already assigned.
// If \p partition is null, a new partition will be created if needed.
static Partition *scheduleUsers(LoopLikeOpInterface loop,
                                PartitionSet &schedule, Partition *partition,
                                Operation *op) {
  SmallVector<OpOperand *> uses;
  for (OpOperand &use : op->getUses())
    uses.push_back(&use);
  while (!uses.empty()) {
    OpOperand *use = uses.pop_back_val();
    Operation *user =
        getLoopBodyBlock(loop)->findAncestorOpInBlock(*use->getOwner());

    if (user == getLoopBodyTerminator(loop)) {
      BlockArgument arg = getLoopCarriedBodyArg(loop, use->getOperandNumber());
      if (!arg)
        continue;
      for (OpOperand &use : arg.getUses())
        uses.push_back(&use);
      continue;
    }

    if (hasPartition(user))
      continue;
    if (!partition) {
      partition = schedule.addPartition(/* stage is unused */ 0);
      partition->setType("computation");
    }
    tryScheduleOp(partition, user);
    for (OpOperand &use : user->getUses())
      uses.push_back(&use);
  }
  return partition;
}

// Collect the register chain that computes the source of `alloc`, a
// tmem_alloc/local_alloc in `body` that holds an MMAv5 operand, when that
// chain is fed only by pointer tt.loads: the loads, the ops between them and
// the alloc, then the alloc itself. Address operands of the loads and values
// defined outside `body` are not followed. Fails (returns false) if the chain
// reaches an MMA, a tmem_load, a descriptor load or a local_load (the operand
// is then derived from data that is already pipelined, e.g. attention's P), an
// already-scheduled op, or an op with regions (e.g. an scf.if yielding the
// loaded value); and if a chain op has a user outside the chain, so scheduling
// it cannot move a value someone else uses.
static bool collectPtrLoadOperandChain(Block *body, Operation *alloc,
                                       SmallVectorImpl<Operation *> &chain) {
  SetVector<Operation *> ops;
  bool sawPtrLoad = false;
  SmallVector<Value> worklist{alloc->getOperand(0)};
  while (!worklist.empty()) {
    Operation *def = worklist.pop_back_val().getDefiningOp();
    if (!def || def->getBlock() != body)
      continue;
    if (ops.contains(def))
      continue;
    if (hasPartition(def) || def->getNumRegions() != 0 || isMMAOp(def) ||
        isa<ttng::TMEMLoadOp, DescriptorLoadOp, DescriptorGatherOp,
            LocalLoadOp>(def))
      return false;
    ops.insert(def);
    if (isa<LoadOp>(def)) {
      sawPtrLoad = true;
      continue;
    }
    for (Value operand : def->getOperands())
      worklist.push_back(operand);
  }
  if (!sawPtrLoad)
    return false;
  for (Operation *op : ops) {
    for (Operation *user : op->getUsers()) {
      Operation *ancestor = body->findAncestorOpInBlock(*user);
      if (ancestor != alloc && !ops.contains(ancestor))
        return false;
    }
  }
  chain.assign(ops.begin(), ops.end());
  chain.push_back(alloc);
  return true;
}

// The partition of a tmem_load of `mma`'s accumulator that is not the MMA's own
// partition, or null. Only views of the accumulator itself are followed: the
// walk does not go up through a memdesc_index, so a sibling slot of the same
// allocation (another MMA's accumulator) is never consulted.
static Partition *getAccumulatorConsumerPartition(ttng::MMAv5OpInterface mma,
                                                  PartitionSet &schedule) {
  SetVector<int> mmaIds = safeGetPartitionIds(mma);
  SmallVector<Value> worklist{mma.getAccumulator()};
  while (Operation *def = worklist.back().getDefiningOp()) {
    if (!isa<MemDescReinterpretOp, MemDescTransOp>(def))
      break;
    worklist.back() = def->getOperand(0);
  }
  DenseSet<Value> seen;
  while (!worklist.empty()) {
    Value v = worklist.pop_back_val();
    if (!seen.insert(v).second)
      continue;
    for (Operation *user : v.getUsers()) {
      if (isa<MemDescIndexOp, MemDescReinterpretOp, MemDescTransOp>(user)) {
        worklist.push_back(user->getResult(0));
        continue;
      }
      if (!isa<ttng::TMEMLoadOp>(user))
        continue;
      SetVector<int> ids = safeGetPartitionIds(user);
      if (ids.size() == 1 && !mmaIds.contains(ids.front()) &&
          ids.front() >= 0 &&
          static_cast<unsigned>(ids.front()) < schedule.getNumPartitions())
        return schedule.getPartition(ids.front());
    }
  }
  return nullptr;
}

// A pointer tt.load that feeds an MMAv5 A/B operand through a tmem_alloc or
// local_alloc of its (converted) result is not a TMA producer, so no phase
// schedules it, and task-id propagation would put the load, its conversion and
// the operand alloc in the MMA's partition. The async MMA would then read a
// same-partition buffer that the next iteration rewrites with nothing ordering
// the write after the read, and the TMEM planner finds no channel for it.
// Schedule such a chain with the partition that consumes the MMA's
// accumulator (falling back to the default partition), so the operand reaches
// the MMA through a channel.
static void schedulePtrLoadOperandChains(LoopLikeOpInterface mainLoop,
                                         PartitionSet &schedule,
                                         Partition *defaultPartition) {
  SmallVector<ttng::MMAv5OpInterface> mmas;
  mainLoop->walk([&](ttng::MMAv5OpInterface mma) { mmas.push_back(mma); });
  for (ttng::MMAv5OpInterface mma : mmas) {
    Block *body = mma->getBlock();
    if (!isa<LoopLikeOpInterface>(body->getParentOp()))
      continue;
    SetVector<int> mmaIds = safeGetPartitionIds(mma);
    if (mmaIds.size() != 1)
      continue;
    Partition *target = getAccumulatorConsumerPartition(mma, schedule);
    if (!target && defaultPartition &&
        !mmaIds.contains(defaultPartition->getIndex()))
      target = defaultPartition;
    if (!target)
      continue;
    for (Value operand : {mma.getA(), mma.getB()}) {
      Operation *alloc = operand.getDefiningOp();
      while (isa_and_nonnull<MemDescTransOp, MemDescReshapeOp,
                             MemDescReinterpretOp>(alloc))
        alloc = alloc->getOperand(0).getDefiningOp();
      if (!alloc || alloc->getBlock() != body || hasPartition(alloc))
        continue;
      bool regToMem =
          (isa<ttng::TMEMAllocOp>(alloc) &&
           cast<ttng::TMEMAllocOp>(alloc).getSrc()) ||
          (isa<LocalAllocOp>(alloc) && cast<LocalAllocOp>(alloc).getSrc());
      SmallVector<Operation *> chain;
      if (!regToMem || !collectPtrLoadOperandChain(body, alloc, chain))
        continue;
      for (Operation *chainOp : chain)
        tryScheduleOp(target, chainOp);
    }
  }
}

// Schedule post-loop operations (operations outside and after the loop) into
// the appropriate partition. Epilogue store ops and their transitive users
// (e.g., TMAStoreTokenWaitOp) go to the epilogue partition, except that a TMA
// reduce's token wait goes to its reduce's partition. All other post-loop
// ops (e.g., tmem_load for accumulator reads, arithmetic for normalization) go
// to the default partition. This prevents TMEM ops from landing in the
// epilogue, which would force it to use 4 warps (TMEM lane coverage
// requires full warp group).

static void
schedulePostLoopOps(LoopLikeOpInterface loop, PartitionSet &schedule,
                    const PartitionLayout &layout,
                    const SchedulingOptions &options,
                    const DenseMap<Operation *, unsigned> &opToDpId,
                    const DenseMap<unsigned, Partition *> &dpIdToPartition) {
  auto findDpId = [&](Operation *op) -> unsigned {
    auto it = opToDpId.find(op);
    if (it != opToDpId.end())
      return it->second;
    for (Value operand : op->getOperands()) {
      if (auto *defOp = operand.getDefiningOp()) {
        auto defIt = opToDpId.find(defOp);
        if (defIt != opToDpId.end())
          return defIt->second;
      }
    }
    return SHARED_DPID;
  };

  // Deterministic fallback: pick the partition with the smallest dpId key.
  // DenseMap iteration order is non-deterministic, so .begin() can return
  // different entries across builds. Use min_element on the key instead.
  auto dpIdFallbackPartition = [&]() -> Partition * {
    if (dpIdToPartition.empty())
      return nullptr;
    auto minIt = std::min_element(
        dpIdToPartition.begin(), dpIdToPartition.end(),
        [](const auto &a, const auto &b) { return a.first < b.first; });
    return minIt->second;
  };

  auto getEpilogueTarget = [&](Operation *op) -> Partition * {
    if (options.mergeEpilogueToComputation) {
      unsigned dpId = findDpId(op);
      if (dpId != SHARED_DPID) {
        auto it = dpIdToPartition.find(dpId);
        if (it != dpIdToPartition.end())
          return it->second;
      }
      if (auto *p = dpIdFallbackPartition())
        return p;
    }
    if (options.mergeEpilogue) {
      if (layout.correctionPartition)
        return layout.correctionPartition;
      if (layout.reductionPartition)
        return layout.reductionPartition;
      // When no correction/reduction partition exists (e.g., mergeCorrection +
      // mergeEpilogue on Hopper), route epilogue ops to their dpId-based
      // computation partition so each data partition's epilogue stays local.
      unsigned dpId = findDpId(op);
      if (dpId != SHARED_DPID) {
        auto it = dpIdToPartition.find(dpId);
        if (it != dpIdToPartition.end())
          return it->second;
      }
      if (auto *p = dpIdFallbackPartition())
        return p;
    }
    if (layout.epiloguePartition)
      return layout.epiloguePartition;
    return layout.defaultPartition;
  };

  auto getStoreTarget = [&](Operation *op) -> Partition * {
    if (layout.epilogueStorePartition)
      return layout.epilogueStorePartition;
    return getEpilogueTarget(op);
  };

  SmallVector<OpOperand *> uses;
  // For persistent kernels, seed from nested inner loop results.
  getLoopBodyRegion(loop).walk([&](scf::ForOp innerLoop) {
    if (getEnclosingSupportedLoop(innerLoop) == loop)
      for (OpResult result : innerLoop.getResults())
        for (OpOperand &use : result.getUses())
          uses.push_back(&use);
  });
  for (OpResult result : loop->getResults())
    for (OpOperand &use : result.getUses())
      uses.push_back(&use);

  DenseSet<Operation *> visited;
  while (!uses.empty()) {
    OpOperand *use = uses.pop_back_val();
    Operation *user = use->getOwner();
    if (!visited.insert(user).second)
      continue;
    // Skip ops inside loops nested deeper than `loop`. Ops directly in
    // `loop`'s body, in an enclosing loop (persistent tile loop), or at
    // function level are all valid post-loop epilogue candidates.
    if (auto parentLoop = user->getParentOfType<LoopLikeOpInterface>())
      if (loop->isProperAncestor(parentLoop.getOperation()))
        continue;

    { // Schedule post-loop op (override earlier phase assignments)
      Partition *target = nullptr;
      if (isReduceTokenWait(user)) {
        // Keep a reduce's token_wait with its reduce (see isReduceTokenWait);
        // this walk has already scheduled the reduce.
        auto ids = safeGetPartitionIds(user->getOperand(0).getDefiningOp());
        target = ids.size() == 1 ? schedule.getPartition(ids[0])
                                 : getEpilogueTarget(user);
      } else if (isEpilogueStoreOp(user)) {
        target = getStoreTarget(user);
      } else {
        bool hasStoreInput = false;
        if (layout.epilogueStorePartition) {
          hasStoreInput = llvm::any_of(user->getOperands(), [&](Value v) {
            if (auto *defOp = v.getDefiningOp()) {
              auto ids = safeGetPartitionIds(defOp);
              return !ids.empty() &&
                     llvm::is_contained(
                         ids, layout.epilogueStorePartition->getIndex());
            }
            return false;
          });
        }
        if (hasStoreInput)
          target = layout.epilogueStorePartition;
        else
          target = getEpilogueTarget(user);
      }
      if (target)
        scheduleOp(target, user);
    }

    for (OpResult result : user->getResults())
      for (OpOperand &nextUse : result.getUses())
        uses.push_back(&nextUse);
  }
}
// Result of getInitialSchedule.
struct ScheduleResult {
  PartitionSet schedule;
  PartitionLayout layout;
  SchedulingOptions options;
  DenseMap<Operation *, unsigned> opToDpId;
  DenseMap<unsigned, Partition *> dpIdToPartition;
  bool createComputePartitions;
  // True for no-MMA in-register reduction kernels (RMS/LayerNorm). Enables the
  // scalar-offset partition fixup in runOnOperation.
  bool noMMACompute = false;
};

// Pre-schedule DataPartition-categorized ops and shared ops to their
// respective partitions. Loads and allocs are skipped (Phase 3 handles them).
// Shared ops go to the default partition unless on the Hopper DP schedule
// path where Phase 3/4 handles routing.
static void
preScheduleDpOps(SmallVector<CategorizedOp> &dpOps,
                 DenseMap<unsigned, Partition *> &dpIdToPartition,
                 DenseMap<Operation *, Partition *> &mmaToPreassignedPartition,
                 PartitionLayout &layout, const OpCategorizer &categorizer,
                 bool useHopperDpSchedule) {
  for (const auto &catOp : dpOps) {
    if (isa<DescriptorLoadOp, DescriptorGatherOp, LocalAllocOp>(catOp.op))
      continue;
    unsigned dpId = catOp.dataPartitionId;
    auto it = dpIdToPartition.find(dpId);
    if (it != dpIdToPartition.end()) {
      tryScheduleOp(it->second, catOp.op);
      if (catOp.parentMMA)
        mmaToPreassignedPartition[catOp.parentMMA] = it->second;
    }
  }

  if (layout.defaultPartition && !dpOps.empty() && !useHopperDpSchedule) {
    for (Operation *sharedOp : categorizer.getSharedOps()) {
      if (!isa<arith::ConstantOp>(sharedOp))
        tryScheduleOp(layout.defaultPartition, sharedOp);
    }
  }
}

// Given a partitioning scheme, determine an initial schedule by performing a
// first-order partition assignment to the operations in the scheme and its
// users and/or dependencies. This sets up the initial partitioning of the ops.
static std::optional<ScheduleResult>
getInitialSchedule(LoopLikeOpInterface mainLoop,
                   const SchedulingOptions &schedOpts) {
  // A bare tt.warp_specialize marks a request for PSM to create a schedule;
  // only stages + tag identify an already serialized schedule. Do not call
  // fromLoop (and its strict verifier) on the expected unpartitioned input IR.
  if (mainLoop->hasAttr(kPartitionStagesAttrName) &&
      mainLoop->hasAttr(kWarpSpecializeTagAttrName)) {
    if (FailureOr<PartitionSet> scheduleOr = PartitionSet::fromLoop(mainLoop);
        succeeded(scheduleOr))
      // Deserialized schedule: layout/options unknown, use defaults.
      return ScheduleResult{std::move(*scheduleOr),
                            PartitionLayout{},
                            schedOpts,
                            DenseMap<Operation *, unsigned>(),
                            DenseMap<unsigned, Partition *>(),
                            /*createComputePartitions=*/true};
  }

  // Modulo path is authoritative for partitioning. If the loop was modulo-
  // scheduled (carries tt.modulo_ii) but fromLoop() above found no honorable
  // preset schedule, FAIL rather than re-deriving partitions below — a
  // re-derivation would silently override modulo's decisions, which is exactly
  // what TRITON_USE_MODULO_SCHEDULE must prevent. The caller turns this
  // nullopt into a pass failure for modulo loops.
  if (mainLoop->hasAttr("tt.modulo_ii")) {
    mainLoop->emitError(
        "modulo-scheduled loop has no honorable partition schedule "
        "(missing/invalid ttg.partition.stages or ttg.warp_specialize.tag); "
        "refusing to re-derive partitions under the modulo path");
    return std::nullopt;
  }

  // Collect loops immediately nested in the main scheduling scope, including
  // loops wrapped in collective control flow such as a per-tile bounds guard.
  // Use nearest-loop ownership so loops nested in another loop are still
  // handled only by that loop's schedule.
  SmallVector<LoopLikeOpInterface> loops;
  getLoopBodyRegion(mainLoop).walk([&](scf::ForOp nestedLoop) {
    if (getEnclosingSupportedLoop(nestedLoop) == mainLoop)
      loops.push_back(cast<LoopLikeOpInterface>(nestedLoop.getOperation()));
  });
  loops.push_back(mainLoop);

  // Collect all MMAs
  SmallVector<Operation *> mmas;
  for (auto loop : loops) {
    for (auto &op : *getLoopBodyBlock(loop)) {
      if (isMMAOp(&op))
        mmas.push_back(&op);
    }
  }

  //===--------------------------------------------------------------------===//
  // Phase 1: Categorize all operations using OpCategorizer
  //===--------------------------------------------------------------------===//
  OpCategorizer categorizer(mainLoop, mmas);
  categorizer.categorize();

  LLVM_DEBUG(categorizer.printCategorizedOps(llvm::dbgs()));

  unsigned dataPartitionFactor = categorizer.getDataPartitionFactor();
  LLVM_DEBUG(
      llvm::dbgs() << "[tritongpu-partition-scheduling] Scheduling with data "
                      "partition factor: "
                   << dataPartitionFactor << "\n");

  int cc = getNVIDIAComputeCapability(mainLoop->getParentOfType<ModuleOp>());
  bool isHopper = cc / 10 == 9;

  // For Hopper data-partitioned GEMM with WarpGroupDotOps, the epilogue
  // must be merged into the computation partitions so each can store its
  // own MMA result directly, and computation partitions must be created
  // before Phase 3/4 to prevent load-user propagation from claiming MMAs.
  bool useHopperDpSchedule =
      dataPartitionFactor > 1 &&
      categorizer.getOpsInCategory(OpCategory::Correction).empty() &&
      llvm::all_of(mmas,
                   [](Operation *op) { return isa<ttng::WarpGroupDotOp>(op); });
  SchedulingOptions localSchedOpts = schedOpts;
  if (useHopperDpSchedule)
    localSchedOpts.mergeEpilogueToComputation = true;

  // A TMA reduce creates the reduction partition by itself (`hasReduction`),
  // so with a register tt.dot and a separate epilogue partition the dot and
  // its K loop land in "reduction" while the epilogue reading the accumulator
  // lands in "epilogue", and code partitioning has no channel for that loop
  // result. Leave such a loop unspecialized. Without an epilogue partition
  // (merge_epilogue / merge_epilogue_to_computation, or a pointer tt.store
  // epilogue) "reduction" holds all of it and the loop still specializes.
  //
  // Returning nullopt leaves the loop without partitions. That is only a clean
  // bail-out while this is the function's only WS loop: the no-partition gate
  // in WarpSpecialization.cpp (partition-scheduler bug #22) checks the whole
  // function, so it does not fire when another WS loop in the same function
  // did get partitions.
  bool createsEpilogue = createsEpiloguePartition(categorizer, localSchedOpts);
  if (!categorizer.getOpsInCategory(OpCategory::TMAReduction).empty() &&
      createsEpilogue && categorizer.hasUntrackedRegisterDot()) {
    LLVM_DEBUG(llvm::dbgs() << "[tritongpu-partition-scheduling] register "
                               "tt.dot with a TMA reduce and an epilogue "
                               "partition: not specializing\n");
    return std::nullopt;
  }

  //===--------------------------------------------------------------------===//
  // Phase 2: Create partition layout using tuning knobs
  //===--------------------------------------------------------------------===//
  PartitionSet schedule;
  PartitionLayout layout = createPartitionLayout(
      schedule, categorizer, localSchedOpts, useHopperDpSchedule);

  //===--------------------------------------------------------------------===//
  // Phase 2b: Pre-create per-dpId computation partitions and pre-schedule
  // WarpGroupDotOps when data partitioning is active. This must run before
  // Phase 3/4 so that load-user propagation doesn't pull the MMA ops into
  // the default partition.
  //===--------------------------------------------------------------------===//
  DenseMap<unsigned, Partition *> dpIdToPartition;
  DenseMap<Operation *, Partition *> mmaToPreassignedPartition;
  if (dataPartitionFactor > 1) {
    auto dpOps = categorizer.getOpsInCategory(OpCategory::DataPartition);

    DenseSet<unsigned> usedDpIds;
    for (const auto &catOp : dpOps)
      usedDpIds.insert(catOp.dataPartitionId);

    // For Hopper WarpGroupDotOps: also collect dpIds from the MMA ops
    // directly, since backward slices may miss exclusive ops due to
    // inclusive=false or prior categorization.
    if (useHopperDpSchedule) {
      for (auto mmaOp : mmas) {
        if (!isa<ttng::WarpGroupDotOp>(mmaOp))
          continue;
        unsigned dpId = categorizer.getDpId(mmaOp);
        if (dpId != SHARED_DPID)
          usedDpIds.insert(dpId);
      }

      // Create computation partitions first via makeDefaultPartition so
      // they get lower indices than load (= default warp group).
      SmallVector<unsigned> sortedDpIds(usedDpIds.begin(), usedDpIds.end());
      llvm::sort(sortedDpIds, std::greater<unsigned>());
      for (unsigned dpId : sortedDpIds)
        dpIdToPartition[dpId] = layout.makeDefaultPartition(schedule);

      // Create epilogue_store after computation partitions so it doesn't
      // become the default. Mirror the hasEpilogue guard from
      // createPartitionLayout to avoid creating a stray partition.
      bool hasEpilogue =
          !categorizer.getOpsInCategory(OpCategory::EpilogueStore).empty();
      if (localSchedOpts.separateEpilogueStore && hasEpilogue) {
        layout.epilogueStorePartition = schedule.addPartition(0);
        layout.epilogueStorePartition->setType("epilogue_store");
      }

      // Create the load partition last so it gets the highest index
      // (producer warp group).
      layout.loadPartition = schedule.addPartition(0);
      layout.loadPartition->setType("load");

      // Pre-schedule MMA ops into their computation partitions so
      // Phase 3/4 load-user propagation doesn't claim them.
      for (auto mmaOp : mmas) {
        if (!isa<ttng::WarpGroupDotOp>(mmaOp))
          continue;
        unsigned dpId = categorizer.getDpId(mmaOp);
        if (dpId != SHARED_DPID) {
          auto it = dpIdToPartition.find(dpId);
          if (it != dpIdToPartition.end()) {
            mmaToPreassignedPartition[mmaOp] = it->second;
            tryScheduleOp(it->second, mmaOp);
          }
        }
      }
    } else {
      SmallVector<unsigned> sortedDpIds(usedDpIds.begin(), usedDpIds.end());
      llvm::sort(sortedDpIds, std::greater<unsigned>());
      for (unsigned dpId : sortedDpIds) {
        dpIdToPartition[dpId] = schedule.addPartition(0);
        dpIdToPartition[dpId]->setType("computation");
      }
    }

    // On Hopper (sm_9x), schedule dpOps now (Phase 2b) since MMA ops
    // are already pre-scheduled and won't be stolen by Phase 4.
    // On Blackwell (sm_10x+), defer to Phase 5 so correction scheduling
    // in Phase 4 gets first pick of rescaling ops (acc * alpha).
    if (isHopper)
      preScheduleDpOps(dpOps, dpIdToPartition, mmaToPreassignedPartition,
                       layout, categorizer, useHopperDpSchedule);
  }

  // Extract partition references from layout (after Phase 2b which may
  // create computation and load partitions for the wgmma fallback path).
  Partition *defaultPartition = layout.defaultPartition;
  Partition *mmaPartition = layout.gemmPartition;
  Partition *loadPartition = layout.loadPartition;
  Partition *epiloguePartition = layout.epiloguePartition;
  Partition *correctionPartition = layout.correctionPartition;
  Partition *reductionPartition = layout.reductionPartition;

  for (const auto &catOp : categorizer.getOpsInCategory(OpCategory::Relay))
    tryScheduleOp(layout.relayPartition, catOp.op);

  // For backward compatibility: use default as fallback
  if (!correctionPartition)
    correctionPartition = defaultPartition;
  if (!reductionPartition)
    reductionPartition = defaultPartition;

  //===--------------------------------------------------------------------===//
  // Phase 3: Schedule anchor ops (loads, epilogue stores, MMAs)
  currentPhase = "phase3";
  //===--------------------------------------------------------------------===//

  // Schedule loads and their associated allocs (both in-loop and pre-loop)
  SmallVector<Operation *> loadsAndAllocs;

  // Pre-loop descriptor_loads (e.g., k and v loads in bwd attention)
  if (!loops.empty()) {
    Operation *loopOp = loops[0].getOperation();
    for (Operation &op : *loopOp->getBlock()) {
      if (&op == loopOp)
        break; // Stop at the loop itself.
      if (!isa<DescriptorLoadOp, DescriptorGatherOp>(op))
        continue;
      tryScheduleOp(loadPartition, &op);
      loadsAndAllocs.push_back(&op);
      // Local alloc users of the load with matching encoding
      SharedEncodingTrait sharedEnc = getSharedEncoding(&op);
      for (Operation *user : op.getUsers()) {
        if (auto alloc = dyn_cast<LocalAllocOp>(user)) {
          if (sharedEnc == alloc.getType().getEncoding()) {
            tryScheduleOp(loadPartition, alloc);
            loadsAndAllocs.push_back(alloc);
          }
        } else if (isa<ttng::TMEMAllocOp>(user)) {
          tryScheduleOp(loadPartition, user);
          loadsAndAllocs.push_back(user);
        }
      }
    }

    // For BWD (hasReduction): tag pre-loop TMEMStoreOp with the reduction
    // partition index. These ops initialize accumulators (e.g., zeroing dK/dV)
    // before the loop. Without explicit assignment, they would get pulled
    // into the gemm partition via token chains to the in-loop MMA, causing
    // gemm to require >=4 warps (TMEM ops need 4 warps).
    // We set the attribute directly rather than using schedule.trySchedule
    // because pre-loop ops must not be added to the partition's ops list
    // (optimizeSchedule only handles in-loop ops).
    if (reductionPartition != nullptr) {
      for (Operation &op : *loopOp->getBlock()) {
        if (&op == loopOp)
          break;
        if (isa<ttng::TMEMStoreOp>(op))
          setPartition(&op, ArrayRef<int>{static_cast<int>(
                                reductionPartition->getIndex())});
      }
    }
  }

  // In-loop loads
  for (auto loop : loops) {
    for (Operation &op : *getLoopBodyBlock(loop)) {
      if (!isa<DescriptorLoadOp, DescriptorGatherOp>(op))
        continue;
      tryScheduleOp(loadPartition, &op);
      loadsAndAllocs.push_back(&op);

      // Local alloc users of the load with matching encoding
      SharedEncodingTrait sharedEnc = getSharedEncoding(&op);
      for (Operation *user : op.getUsers()) {
        if (auto alloc = dyn_cast<LocalAllocOp>(user)) {
          if (sharedEnc == alloc.getType().getEncoding()) {
            tryScheduleOp(loadPartition, alloc);
            loadsAndAllocs.push_back(alloc);
          }
        } else if (isa<ttng::TMEMAllocOp>(user)) {
          tryScheduleOp(loadPartition, user);
          loadsAndAllocs.push_back(user);
        }
      }
    }
  }

  // Schedule epilogue stores (both inside loops AND post-loop stores)
  // Also schedule the backward slice of post-loop epilogue stores (tmem_load,
  // truncf, etc.)
  if (epiloguePartition) {
    // Stores inside loops (both pre-lowering DescriptorStoreOp and
    // post-lowering AsyncTMACopyLocalToGlobalOp)
    for (auto loop : loops) {
      getLoopBodyRegion(loop).walk([&](Operation *op) {
        // A reduce's token_wait belongs in the reduction partition with its
        // reduce (see isReduceTokenWait); do NOT pull it into the epilogue
        // partition here, or doCodePartition clones the reduce into the
        // epilogue to satisfy the wait -> double reduce (T279388065). Phase 5's
        // TMAReduction scheduling places it in the reduction partition.
        if (isEpilogueStoreOp(op) && !isReduceTokenWait(op))
          tryScheduleOp(epiloguePartition, op);
      });
    }

    // Also schedule categorized epilogue stores (includes post-loop stores for
    // bwd) and their backward slice (tmem_load, truncf that feed into them)
    auto epilogueStoreOps =
        categorizer.getOpsInCategory(OpCategory::EpilogueStore);
    for (const auto &catOp : epilogueStoreOps) {
      tryScheduleOp(epiloguePartition, catOp.op);

      // Only schedule backward slice for post-loop stores (not inside any loop)
      // This captures ops like tmem_load, truncf that prepare data for storing
      bool isPostLoop = !mainLoop->isAncestor(catOp.op);
      if (isPostLoop) {
        SetVector<Operation *> slice;
        BackwardSliceOptions options;
        options.omitBlockArguments = true;
        // Only include ops in the same block AND that are not loops or
        // scheduled
        options.filter = [&](Operation *op) {
          // Must be in the same block as the store (post-loop region)
          if (op->getBlock() != catOp.op->getBlock())
            return false;
          // Skip scf.for and other control flow - we only want data-producing
          // ops
          if (isa<scf::ForOp, scf::IfOp, scf::WhileOp>(op))
            return false;
          // Skip ops that are already scheduled
          if (hasPartition(op))
            return false;
          return true;
        };
        (void)getBackwardSlice(catOp.op, &slice, options);
        for (Operation *op : slice) {
          // Skip constants - they can be shared across partitions
          if (isa<arith::ConstantOp>(op))
            continue;
          tryScheduleOp(epiloguePartition, op);
        }
      }
    }

    // Schedule regular StoreOps to epilogue only when the epilogue partition
    // is otherwise empty (no DescriptorStoreOps or categorized epilogue stores
    // were scheduled above). When epilogue already has stores (e.g., FA kernels
    // with TMA output stores), additional StoreOps should stay in the
    // computation partition to avoid cross-partition TMEM overhead.
    if (epiloguePartition->getOps().empty()) {
      for (auto loop : loops)
        for (StoreOp op : getLoopBodyBlock(loop)->getOps<StoreOp>())
          tryScheduleOp(epiloguePartition, op);
    }
  }

  // No-MMA reduction kernels (RMS/LayerNorm) have only an epilogue_store
  // partition (merge_epilogue=true suppresses the non-store epilogue). The
  // anchoring above keys on epiloguePartition, so the in-loop TMA store would
  // otherwise be left for the relaxed Phase 4 load-user walk and pulled into
  // the reduction partition. Anchor in-loop epilogue store ops to
  // epilogue_store here (before Phase 4) so scheduleUsers stops at them; the
  // staging local_alloc stays in reduction, forming the reduction->store SMEM
  // channel. Gated to the no-MMA case so MMA kernels are untouched.
  if (mmas.empty() && layout.epilogueStorePartition) {
    for (auto loop : loops) {
      getLoopBodyRegion(loop).walk([&](Operation *op) {
        // A reduce's token_wait stays with its reduce (isReduceTokenWait).
        if (isEpilogueStoreOp(op) && !isReduceTokenWait(op))
          tryScheduleOp(layout.epilogueStorePartition, op);
      });
    }
  }

  // Schedule MMAs and their associated stores
  for (auto loop : loops) {
    for (auto &op : *getLoopBodyBlock(loop)) {
      if (!isMMAOp(&op))
        continue;
      if (mmaPartition)
        tryScheduleOp(mmaPartition, &op);

      // For MMAv5: if the store is unrelated to the use of the MMA, place
      // in MMA partition. Exception: in BWD (hasReduction), keep TMEMStoreOp
      // out of the gemm partition so that gemm can run with fewer warps.
      if (auto mmaOp = dyn_cast<ttng::MMAv5OpInterface>(&op)) {
        auto storeOp = dyn_cast_or_null<ttng::TMEMStoreOp>(
            findDefOpInLoop(loop, mmaOp.getAccDep()));
        auto forLoop = dyn_cast<scf::ForOp>(loop.getOperation());
        // MMAs in a scheduled while live in its nested K-loop. Conservatively
        // skip this scf.for-specific hoist for MMAs directly in a while body.
        if (mmaPartition && reductionPartition == nullptr && forLoop &&
            !ttng::hasAccReadModifyWrite(mmaOp, forLoop) && storeOp &&
            loop.isDefinedOutsideOfLoop(storeOp.getSrc()))
          tryScheduleOp(mmaPartition, storeOp);
      }
    }
  }

  // Schedule memory descriptor views feeding into MMAs (MMAv5 only —
  // memdesc views are a Blackwell TMEM concept, not used on Hopper).
  if (mmaPartition) {
    for (auto loop : loops) {
      for (auto &mmaOp : *getLoopBodyBlock(loop)) {
        if (!isMMAOp(&mmaOp))
          continue;
        SmallVector<Operation *> operandViews;
        for (Value operand : mmaOp.getOperands()) {
          if (Operation *defOp = operand.getDefiningOp())
            operandViews.push_back(defOp);
        }
        while (!operandViews.empty()) {
          Operation *op = operandViews.pop_back_val();
          if (!op->hasTrait<OpTrait::MemDescViewTrait>())
            continue;

          // Duplicate the op if necessary to ensure MMA partition is only user
          if (!llvm::all_of(op->getUsers(), [&](Operation *user) {
                auto ids = safeGetPartitionIds(user);
                return !ids.empty() && ids.contains(mmaPartition->getIndex());
              })) {
            Operation *newOp = OpBuilder(op).clone(*op);
            op->replaceUsesWithIf(newOp->getResults(), [&](OpOperand &use) {
              auto ids = safeGetPartitionIds(use.getOwner());
              return !ids.empty() && ids.contains(mmaPartition->getIndex());
            });
            op = newOp;
          }

          tryScheduleOp(mmaPartition, op);
          if (Operation *defOp = op->getOperand(0).getDefiningOp())
            operandViews.push_back(defOp);
        }
      }
    }
  } // if (mmaPartition)

  // If there are no loads or MMAs, don't warp specialize.
  if (loadsAndAllocs.empty() && mmas.empty())
    return std::nullopt;

  //===--------------------------------------------------------------------===//
  // Phase 4: Propagate users (load users, correction, reductions)
  //===--------------------------------------------------------------------===//
  currentPhase = "phase4";

  // Load users go to default partition (shared computation).
  // When default is absent or equals the reduction partition (e.g., bwd),
  // skip — MMA user propagation in Phase 5 will capture these ops through
  // the use chain. Without this guard, load-user scheduling from
  // descriptor_load (m/Di metadata) transitively pulls the entire softmax
  // chain into the reduction partition.
  // Exception: no-MMA reduction kernels (mmas.empty()) have no Phase 5 to fall
  // back on, so the load-user walk is exactly how the reduction (default)
  // partition gets its tensor compute — run it even when default==reduction.
  SmallVector<
      std::tuple<Operation *, LoopLikeOpInterface, SetVector<Operation *>>>
      nonMMALoads;
  bool scheduleLoadUsers =
      defaultPartition &&
      (!layout.reductionPartition || defaultPartition != reductionPartition ||
       mmas.empty());
  // Without a default partition (e.g. a persistent GEMM laid out as gemm, load
  // and computation) load users are left to propagatePartitions, but non-MMA
  // loads are still recorded for the accumulator join below.
  if (scheduleLoadUsers || (!defaultPartition && !mmas.empty())) {
    for (Operation *loadOrAlloc : loadsAndAllocs) {
      LoopLikeOpInterface parentLoop = getEnclosingSupportedLoop(loadOrAlloc);
      if (!parentLoop) {
        // Skip pre-loop ops that don't have a parent loop
        continue;
      }
      // A load that never reaches an MMA (e.g. a per-tile epilogue input) may
      // be combined with the accumulator. Defer its users until after Phase 5
      // so they can stay with the accumulator instead of forcing an
      // accumulator handoff into the default partition. tmem_copy has no
      // results, so a scale load feeding a scaled MMA through it counts as
      // reaching the MMA.
      if (!mmas.empty()) {
        SetVector<Operation *> slice;
        getForwardSlice(loadOrAlloc, &slice);
        if (llvm::none_of(slice, [](Operation *op) {
              return isMMAOp(op) || isa<ttng::TMEMCopyOp>(op);
            })) {
          nonMMALoads.push_back({loadOrAlloc, parentLoop, std::move(slice)});
          continue;
        }
      }
      if (scheduleLoadUsers)
        scheduleUsers(parentLoop, schedule, defaultPartition, loadOrAlloc);
    }
  }

  // Correction ops (cross-iteration MMA users) normally go to the correction
  // partition (which is aliased to default for fwd). When ordinary correction
  // merging is requested for data-partitioned attention, keep each correction
  // chain with the computation partition that owns its accumulator. Routing
  // every chain through a single fallback partition both serializes independent
  // DP groups and makes all of their full accumulator tiles live at once.
  Partition *sharedCorrDest =
      correctionPartition ? correctionPartition : defaultPartition;
  for (auto mmaOp : mmas) {
    Partition *corrDest = sharedCorrDest;
    if (localSchedOpts.mergeCorrection && dataPartitionFactor > 1) {
      unsigned dpId = categorizer.getDpId(mmaOp);
      if (dpId != SHARED_DPID) {
        auto it = dpIdToPartition.find(dpId);
        if (it != dpIdToPartition.end())
          corrDest = it->second;
      }
    }
    if (!corrDest)
      continue;
    for (OpOperand &mmaUse : mmaOp->getUses()) {
      auto loop = getEnclosingSupportedLoop(mmaOp);
      if (mmaUse.getOwner() != getLoopBodyTerminator(loop))
        continue;
      BlockArgument arg =
          getLoopCarriedBodyArg(loop, mmaUse.getOperandNumber());
      if (!arg)
        continue;
      for (OpOperand &argUse : arg.getUses()) {
        tryScheduleOp(corrDest, argUse.getOwner());
        scheduleUsers(loop, schedule, corrDest, argUse.getOwner());
      }
      break;
    }
  }

  // TMA reduction ops go to reduction partition, along with their producers
  // (e.g., tmem_load, mulf that compute the value being reduced).
  Partition *reductionDest =
      reductionPartition ? reductionPartition : defaultPartition;
  auto tmaReductionOps = categorizer.getOpsInCategory(OpCategory::TMAReduction);
  for (const auto &catOp : tmaReductionOps) {
    tryScheduleOp(reductionDest, catOp.op);
    // Also schedule the backward slice (producers) of the reduction value.
    // The reduction op typically has operands: descriptor, indices, value.
    // We want to schedule the ops that produce the value being reduced.
    for (Value operand : catOp.op->getOperands()) {
      if (Operation *defOp = operand.getDefiningOp()) {
        // Walk backward through the def chain to schedule producers.
        SmallVector<Operation *> worklist;
        worklist.push_back(defOp);
        DenseSet<Operation *> visited;
        while (!worklist.empty()) {
          Operation *op = worklist.pop_back_val();
          if (!visited.insert(op).second)
            continue;
          // Skip ops that are already scheduled to a different partition
          // (like MMA ops in gemm partition).
          if (hasPartition(op))
            continue;
          // Skip ops outside the loop.
          if (!mainLoop->isAncestor(op))
            continue;
          tryScheduleOp(reductionDest, op);
          // Add operand definitions to worklist.
          for (Value opnd : op->getOperands()) {
            if (Operation *def = opnd.getDefiningOp())
              worklist.push_back(def);
          }
        }
      }
    }
  }

  //===--------------------------------------------------------------------===//
  currentPhase = "phase5";
  // Phase 5: Create per-MMA computation partitions
  //===--------------------------------------------------------------------===//
  // MMA users create computation partitions. This runs AFTER correction/load
  // user propagation so that shared ops are already claimed, leaving only
  // per-MMA-exclusive ops for the computation partitions.
  //
  // When dpFactor > 1 (fwd): each independent MMA group gets its own
  //   dynamic partition via scheduleUsers(nullptr).
  // When dpFactor == 1 (bwd): all MMA users share a single computation
  //   partition to avoid creating too many partitions.

  DenseMap<Operation *, Partition *> mmaToPartition;
  SmallVector<Operation *> inFirstLoop;

  // For dpFactor==1, pre-create a single shared computation partition.
  // For dpFactor>1, let scheduleUsers(nullptr) create per-group partitions.
  // (sharedComputePartition tracks the BWD computation partition.)
  Partition *sharedComputePartition = nullptr;

  // On Blackwell, schedule dpOps here (Phase 5, after Phase 4 correction)
  // so correction scheduling gets first pick of rescaling ops.
  if (dataPartitionFactor > 1 && !isHopper) {
    auto dpOps = categorizer.getOpsInCategory(OpCategory::DataPartition);
    preScheduleDpOps(dpOps, dpIdToPartition, mmaToPreassignedPartition, layout,
                     categorizer, useHopperDpSchedule);
  }

  for (auto mmaOp : llvm::reverse(mmas)) {
    if (getEnclosingSupportedLoop(mmaOp) == loops[0]) {
      Partition *targetPart = nullptr;
      LDBG("[phase5] Processing MMA: "
           << prettyOp(mmaOp) << " dpId=" << categorizer.getDpId(mmaOp)
           << " inPreassigned=" << mmaToPreassignedPartition.count(mmaOp));
      if (dataPartitionFactor > 1) {
        // Check if this MMA has a pre-assigned partition (flex path).
        auto it = mmaToPreassignedPartition.find(mmaOp);
        if (it != mmaToPreassignedPartition.end()) {
          targetPart = it->second;
        } else {
          // This MMA (e.g., a QK MMA) has no pre-assigned partition, but
          // its users may already be pre-assigned to a computation partition
          // (e.g., tmem_load and mulf(QK*scale) are DataPartition ops).
          // Use that existing partition to avoid creating extra computation
          // partitions that inflate TMEM channel count.
          for (OpOperand &use : mmaOp->getUses()) {
            Operation *user = use.getOwner();
            {
              auto ids = safeGetPartitionIds(user);
              for (int id : ids) {
                Partition *p = schedule.getPartition(id);
                if (p && p->getType() == "computation") {
                  targetPart = p;
                  break;
                }
              }
            }
            if (targetPart)
              break;
          }
          // If no user has a computation partition, look up the MMA's dpId
          // and use the corresponding pre-created computation partition.
          // This handles the case where the MMA itself has a dpId but its
          // users aren't pre-assigned (e.g., Hopper QK MMA whose users are
          // softmax ops that will be scheduled later by scheduleUsers).
          if (!targetPart) {
            unsigned dpId = categorizer.getDpId(mmaOp);
            LDBG("[phase5]   dpId fallback: dpId="
                 << dpId
                 << " dpIdToPartition.count=" << dpIdToPartition.count(dpId));
            if (dpId != SHARED_DPID) {
              auto it = dpIdToPartition.find(dpId);
              if (it != dpIdToPartition.end())
                targetPart = it->second;
            }
          }
          LDBG("[phase5]   targetPart after fallback: "
               << (targetPart ? targetPart->getType() : "null"));
          // If we found a pre-assigned computation partition, skip
          // scheduleUsers entirely — all MMA users are already pre-assigned
          // and calling scheduleUsers would create extra partitions from
          // unscheduled transitive users (yield ops, loop-carried args).
          if (targetPart) {
            // For non-MMAv5 ops without a gemm partition, also schedule the
            // MMA op itself into the computation partition.
            if (!mmaPartition)
              tryScheduleOp(targetPart, mmaOp);
            mmaToPartition[mmaOp] = targetPart;
            inFirstLoop.push_back(mmaOp);
            continue;
          }
        }
        // Otherwise nullptr → scheduleUsers creates a new partition (FA
        // path).
      } else {
        // bwd: all MMA users share one partition
        targetPart = sharedComputePartition;
      }
      auto part = scheduleUsers(getEnclosingSupportedLoop(mmaOp), schedule,
                                targetPart, mmaOp);
      if (dataPartitionFactor <= 1 && !sharedComputePartition)
        sharedComputePartition = part;
      if (!part)
        part = targetPart;
      // For non-MMAv5 ops without a gemm partition, also schedule the
      // MMA op itself into the computation partition.
      if (!mmaPartition && part)
        tryScheduleOp(part, mmaOp);
      mmaToPartition[mmaOp] = part;
      inFirstLoop.push_back(mmaOp);
    }
  }

  // For dpFactor<=1 (BWD), populate dpIdToPartition so
  // schedulePostLoopOps can route via mergeEpilogueToComputation.
  if (dataPartitionFactor <= 1 && dpIdToPartition.empty()) {
    if (sharedComputePartition) {
      dpIdToPartition[0] = sharedComputePartition;
    } else {
      // Fallback: find any computation partition in the schedule.
      for (Partition &p : schedule.getPartitions()) {
        if (p.getType() == "computation") {
          dpIdToPartition[0] = &p;
          break;
        }
      }
    }
  }

  // For causal attention with 3 loops, match MMAs in second loop to first
  // loop
  unsigned Idx = 0;
  for (auto mmaOp : llvm::reverse(mmas)) {
    if (loops.size() == 3 && getEnclosingSupportedLoop(mmaOp) == loops[1]) {
      auto *part = mmaToPartition[inFirstLoop[Idx]];
      scheduleUsers(getEnclosingSupportedLoop(mmaOp), schedule, part, mmaOp);
      ++Idx;
    }
  }

  // Assign remaining unscheduled inner-loop ops using their dpId.
  // Only assign to computation partitions that already exist in
  // dpIdToPartition (don't create new ones).
  // For ops not in opToDpId (e.g., l_i update chain: l_i*alpha, l_i+l_ij),
  // trace through operands to find the dpId from an operand that IS in
  // opToDpId.
  if (dataPartitionFactor > 1 && !dpIdToPartition.empty()) {
    // Helper to find dpId by tracing operands.
    auto findDpIdFromOperands = [&](Operation *op) -> unsigned {
      unsigned dpId = categorizer.getDpId(op);
      if (dpId != 0 && dpId != SHARED_DPID)
        return dpId;
      // Trace through operands to find a non-zero dpId.
      SmallVector<Operation *> worklist;
      DenseSet<Operation *> visited;
      for (Value operand : op->getOperands()) {
        if (auto *defOp = operand.getDefiningOp())
          worklist.push_back(defOp);
      }
      while (!worklist.empty()) {
        Operation *curr = worklist.pop_back_val();
        if (!visited.insert(curr).second)
          continue;
        unsigned currDpId = categorizer.getDpId(curr);
        if (currDpId != 0 && currDpId != SHARED_DPID)
          return currDpId;
        // Also check if the op has a partition assignment that maps to
        // a computation partition.
        {
          auto ids = safeGetPartitionIds(curr);
          if (!ids.empty())
            for (int id : ids) {
              Partition *p = schedule.getPartition(id);
              if (p && p->getType() == "computation") {
                // Find which dpId maps to this partition.
                for (auto &[did, part] : dpIdToPartition) {
                  if (part == p)
                    return did;
                }
              }
            }
        }
        for (Value operand : curr->getOperands()) {
          if (auto *defOp = operand.getDefiningOp())
            worklist.push_back(defOp);
        }
      }
      return dpId; // fallback to original (may be 0)
    };

    LoopLikeOpInterface innermostLoop = loops[0];
    for (Operation &op : *getLoopBodyBlock(innermostLoop)) {
      if (hasPartition(&op))
        continue;
      if (isa<arith::ConstantOp, scf::YieldOp>(&op))
        continue;
      // Skip loop counter increment ops (scalar integer arithmetic that
      // feeds the yield). These are loop-control ops, not data-partition
      // computation ops.
      if (op.getNumResults() == 1 && op.getResult(0).getType().isIntOrIndex() &&
          !isa<RankedTensorType>(op.getResult(0).getType()))
        continue;
      unsigned dpId = findDpIdFromOperands(&op);
      if (dpId != SHARED_DPID) {
        auto it = dpIdToPartition.find(dpId);
        if (it != dpIdToPartition.end())
          tryScheduleOp(it->second, &op);
      }
    }
  }

  // Users of the deferred non-MMA loads join the partition that combines the
  // input with an accumulator: a scheduled op in the load's slice that also
  // uses an accumulator read (tmem_load, or a WarpGroupDot result). If no such
  // op exists, or the input meets accumulators in more than one partition
  // (data partitioning), the users keep the default route. With no default
  // partition, an input that meets the unplaced ops of exactly one
  // accumulator joins that accumulator's ops in a computation partition.
  if (!nonMMALoads.empty()) {
    // One forward slice per accumulator read; getForwardSlice drops its root,
    // so add the read after it. A Hopper warp_group_dot sits in the K loop and
    // its slice ends at the inner scf.yield, so outer-loop epilogue inputs
    // never meet it there.
    SmallVector<SetVector<Operation *>> accSlices;
    SetVector<Operation *> accSlice;
    mainLoop->walk([&](Operation *op) {
      if (isa<ttng::TMEMLoadOp, ttng::WarpGroupDotOp>(op)) {
        SetVector<Operation *> &readSlice = accSlices.emplace_back();
        getForwardSlice(op, &readSlice);
        readSlice.insert(op);
        accSlice.insert(readSlice.begin(), readSlice.end());
      }
    });
    DenseMap<unsigned, Partition *> unplacedAccPartitions;
    for (auto &[load, loop, slice] : nonMMALoads) {
      SetVector<Partition *> dests;
      // Accumulators whose unplaced, non-scalar ops the input reaches. A
      // terminator has no results, so isScalarOp alone would count the loop's
      // yield, which every loop-carried value reaches.
      SetVector<unsigned> unplacedAccs;
      for (Operation *op : slice) {
        // A TMA store of the combined value sits in the epilogue store
        // partition, which says nothing about where the combine runs.
        if (!accSlice.contains(op) || isEpilogueStoreOp(op))
          continue;
        auto ids = safeGetPartitionIds(op);
        // Count only ops the join below can place (same block as the load).
        if (ids.empty() && !isScalarOp(op) &&
            !op->hasTrait<OpTrait::IsTerminator>() && loop->isAncestor(op) &&
            op->getParentRegion() == load->getParentRegion())
          for (auto [i, readSlice] : llvm::enumerate(accSlices))
            if (readSlice.contains(op))
              unplacedAccs.insert(i);
        if (ids.size() != 1)
          continue;
        Partition *p = schedule.getPartition(ids.front());
        if (p && p != layout.loadPartition)
          dests.insert(p);
      }
      // Left alone, propagatePartitions gives these users to the load partition
      // (their only def), which forces an fp32 accumulator handoff (plus a
      // transposed copy for column reductions) through SMEM every tile.
      if (!defaultPartition && dests.empty() && unplacedAccs.size() == 1) {
        unsigned acc = unplacedAccs.front();
        Partition *&accPartition = unplacedAccPartitions[acc];
        if (!accPartition) {
          accPartition = schedule.addPartition(0);
          accPartition->setType("computation");
        }
        for (Operation *op : accSlices[acc])
          if (!op->hasTrait<OpTrait::IsTerminator>() && loop->isAncestor(op) &&
              op->getParentRegion() == load->getParentRegion())
            tryScheduleOp(accPartition, op);
        dests.insert(accPartition);
      }
      if (dests.size() != 1) {
        // With no default partition, leave them to propagatePartitions.
        if (defaultPartition)
          scheduleUsers(loop, schedule, defaultPartition, load);
        continue;
      }
      for (Operation *op : slice)
        if (!op->hasTrait<OpTrait::IsTerminator>() && loop->isAncestor(op) &&
            op->getParentRegion() == load->getParentRegion())
          tryScheduleOp(dests.front(), op);
    }
  }

  currentPhase = "post-loop";
  // Pre-schedule post-loop ops before propagatePartitions claims them.
  schedulePostLoopOps(mainLoop, schedule, layout, localSchedOpts,
                      categorizer.getOpToDpIdMap(), dpIdToPartition);

  // Match the explicit TLX backward layout for dependent 2-CTA attention.
  // The eight-warp base group owns computation/epilogue, while the TMEM/TMA
  // reduction is a specialized four-warp group. Selecting computation as the
  // default here lets memory planning see the final role placement; changing a
  // four-warp computation partition to eight warps after planning introduces a
  // full-tile relayout buffer and can exceed the Blackwell SMEM limit.
  ModuleOp module = mainLoop->getParentOfType<ModuleOp>();
  bool preferComputationDefault =
      module && module->hasAttr(ttng::AttrTwoCTAsName) &&
      layout.relayPartition && layout.reductionPartition &&
      dataPartitionFactor == 1 && localSchedOpts.mergeEpilogueToComputation &&
      sharedComputePartition;
  if (preferComputationDefault) {
    layout.makeDefaultPartition(schedule, sharedComputePartition, mainLoop);
    // Match TLX's specialized task order as well: reduction, GEMM, load,
    // relay. Besides making IR comparison direct, this keeps warp-group and
    // requested-register arrays role-aligned in downstream passes.
    schedule.swapPartitions(1, layout.reductionPartition->getIndex(), mainLoop);
    schedule.swapPartitions(2, layout.gemmPartition->getIndex(), mainLoop);
  }

  // Update the fallback default after computation partitions are created.
  // makeDefaultPartition already set the deliberate 2-CTA default above.
  if (!preferComputationDefault)
    layout.defaultPartition = layout.getDefaultPartition();

  // Scan partitions for one that requires 4 warps (TMEM or WarpGroupDot
  // ops) and promote it to index 0 so it becomes the default warp group.
  // Skip if partition 0 already contains 4-warp ops.
  auto needs4Warps = [](Partition &p) {
    return llvm::any_of(p.getOps(), [](Operation *op) {
      return isa<ttng::TMEMLoadOp, ttng::TMEMStoreOp, ttng::TMEMAllocOp,
                 ttng::WarpGroupDotOp>(op);
    });
  };
  bool defaultNeeds4Warps = false;
  for (Partition &p : schedule.getPartitions()) {
    if (p.getIndex() == 0) {
      defaultNeeds4Warps = needs4Warps(p);
      break;
    }
  }
  if (!defaultNeeds4Warps) {
    for (Partition &p : schedule.getPartitions()) {
      if (p.getIndex() == 0)
        continue;
      if (needs4Warps(p)) {
        layout.makeDefaultPartition(schedule, &p, mainLoop);
        break;
      }
    }
  }

  bool createComputePartitions =
      (layout.correctionPartition != nullptr ||
       layout.reductionPartition != nullptr || dataPartitionFactor > 1) &&
      layout.defaultPartition != nullptr;

  return ScheduleResult{std::move(schedule),
                        layout,
                        localSchedOpts,
                        categorizer.getOpToDpIdMap(),
                        std::move(dpIdToPartition),
                        createComputePartitions,
                        categorizer.hasComputeAnchorNoMMA(createsEpilogue)};
}

namespace {
// This data structure represents a cluster of operations that have not been
// assigned to a stage. Operations form a cluster when:
//
// - they are adjacent in the SSA use def graph
// - they are not already assigned to a partition
// - at least one of their inputs is reachable from a definition partition
//
struct OpCluster {
  // These are the operations in the cluster.
  SetVector<Operation *> ops;
  // The definition partitions are the partitions from which inputs of the
  // operation are reachable. When the cluster is fully formed, the defining
  // op in the loop of any input to any operation in the cluster is either in
  // the root partition or one of these partitions.
  SetVector<Partition *> defPartitions;
  // The sink partitions which consume the outputs of operations in this
  // cluster. When the cluster is fully formed, all uses in the loop of
  // outputs of any operation in the cluster belong to one of these
  // partitions.
  SetVector<Partition *> sinkPartitions;
};

// Owning class for a bunch of clusters. This class manages the lifetimes of
// the clusters and has some helper functions.
struct OpClusters : public llvm::MapVector<Operation *, OpCluster *> {
  using MapVector::MapVector;

  // Create a new cluster that contains only the given operation, a return a
  // cluster that already contains the operation.
  OpCluster *getOrCreate(Operation *op) {
    OpCluster *&cluster = (*this)[op];
    if (!cluster) {
      cluster = clusters.emplace_back(new OpCluster).get();
      cluster->ops.insert(op);
    }
    return cluster;
  }
  // Merge two clusters by merging their sets and clearing the other cluster,
  // marking it as dead.
  void merge(OpCluster *dst, OpCluster *src) {
    dst->ops.insert_range(src->ops);
    dst->defPartitions.insert_range(src->defPartitions);
    dst->sinkPartitions.insert_range(src->sinkPartitions);
    for (Operation *op : src->ops)
      (*this)[op] = dst;
    src->ops.clear();
    src->defPartitions.clear();
    src->sinkPartitions.clear();
  }

  SmallVector<std::unique_ptr<OpCluster>> clusters;
};
} // namespace

namespace {

// Operations that require partition assignment are those reachable from an
// operation in a partition. This function propagates partitions by first
// forming contiguous clusters from the unassigned operations and then
// deciding what to do with the operations in that cluster.
// Check if an op produces only scalar results (can be rematerialized).
static bool isScalarOp(Operation *op) {
  if (op->getNumResults() == 0)
    return false;
  return llvm::all_of(op->getResults(), [](Value v) {
    return !isa<RankedTensorType, triton::gpu::MemDescType>(v.getType());
  });
}

// A primitive scalar value can be cloned into multiple async tasks without a
// communication buffer.  Keep this deliberately narrower than isScalarOp:
// descriptor, token, and other opaque results are not ranked tensors either,
// but duplicating their task ownership changes synchronization semantics.
static bool isRematerializablePrimitiveScalarOp(Operation *op) {
  if (op->getNumResults() == 0 || op->getNumRegions() != 0)
    return false;
  return llvm::all_of(op->getResults(), [](Value value) {
    Type type = value.getType();
    return type.isIntOrIndexOrFloat() || isa<triton::PointerType>(type);
  });
}

void propagatePartitions(LoopLikeOpInterface loop, PartitionSet &schedule,
                         bool createComputePartitions,
                         Partition *defaultPartition) {
  OpClusters opClusters;

  for (Partition &partition : schedule.getPartitions()) {
    // For each partition, check if any of their inputs are reachable from
    // another partition and spawn a single cluster at that operation.
    auto defCallback = [&](OpResult result, unsigned distance) {
      Operation *defOp = result.getDefiningOp();
      if (!hasPartition(defOp) && hasDefPartition(loop, defOp, schedule)) {
        // Add the current partition as a sink to the cluster.
        opClusters.getOrCreate(defOp)->sinkPartitions.insert(&partition);
      }
    };
    partition.iterateDefs(loop, defCallback);

    // For each partition, place users of its outputs in a cluster if it is
    // not already assigned to a partition.
    auto useCallback = [&](OpResult result, OpOperand &use, unsigned distance) {
      Operation *user =
          getLoopBodyBlock(loop)->findAncestorOpInBlock(*use.getOwner());
      // Skip users outside the loop — they are handled by
      // schedulePostLoopOps.
      if (!user)
        return;
      if (!hasPartition(user)) {
        // Add the current partition as a def to the cluster.
        opClusters.getOrCreate(user)->defPartitions.insert(&partition);
      }
    };
    partition.iterateUses(loop, useCallback);
  }

  // Now we have a pile of single-operation clusters directly adjacent to the
  // operations in a partition. Grow the clusters by adding adjacent
  // operations clusters and merging clusters when possible.
  SmallVector<Operation *> worklist =
      llvm::to_vector(llvm::make_first_range(opClusters));
  while (!worklist.empty()) {
    // Grab an op off the worklist. We know it has a cluster already.
    Operation *op = worklist.pop_back_val();
    OpCluster *cluster = opClusters.find(op)->second;
    // Look at the definitions directly feeding into this operation.
    iterateDefs(loop, op, [&](OpResult def) {
      Operation *defOp = def.getDefiningOp();
      if (hasPartition(defOp)) {
        // The input originates from an operation already assigned to a
        // partition. Add this as a def partition.
        for (auto id : safeGetPartitionIds(defOp)) {
          cluster->defPartitions.insert(schedule.getPartition(id));
        }
      } else {
        // If the input is not reachable from a partition, ignore it.
        if (!hasDefPartition(loop, defOp, schedule))
          return;
        // This operation is not assigned to a partition.
        OpCluster *&defCluster = opClusters[defOp];
        if (!defCluster) {
          // This operation has not yet been added to a cluster. Add it to the
          // current cluster and recurse on it.
          defCluster = cluster;
          cluster->ops.insert(defOp);
          worklist.push_back(defOp);
        } else if (defCluster != cluster) {
          // This operation is part of another cluster. Merge the two clusters
          // together and continue.
          opClusters.merge(cluster, defCluster);
        }
      }
    });
    // Check the users of the operation.
    iterateUsers(loop, op, [&](Operation *user) {
      if (hasPartition(user)) {
        // If the user is already assigned to a partition, add that partition
        // as one of the sink partitions.
        for (auto id : safeGetPartitionIds(user)) {
          cluster->sinkPartitions.insert(schedule.getPartition(id));
        }
        return;
      }
      // If the user does not already have a cluster, add it to the current
      // cluster. We don't have to handle merging here because when the user
      // visits the current op, it will trigger the merge.
      OpCluster *&userCluster = opClusters[user];
      if (userCluster)
        return;
      userCluster = cluster;
      cluster->ops.insert(user);
      worklist.push_back(user);
    });
  }

  // We have clustered unassigned ops in the liveouts of ops in assigned
  // partitions and in the critical paths between ops in different partitions.
  // Ops that are next to each other are placed in the same cluster. Now the
  // task is to figure out how to assign partitions to the ops in each cluster
  // based on the def and sink partitions, which is very non-trivial.
  for (OpCluster &cluster : llvm::make_pointee_range(opClusters.clusters)) {
    // Skip dead clusters.
    if (cluster.ops.empty())
      continue;
    // Skip clusters with no def partitions (all scalar ops).
    if (cluster.defPartitions.empty())
      continue;
    assert(llvm::all_of(cluster.ops,
                        [&](Operation *op) { return !hasPartition(op); }));

    // If there are multiple def or sink partitions, don't know what to do.
    // Assign the whole cluster to its own partition.
    if (cluster.defPartitions.size() > 1 || cluster.sinkPartitions.size() > 1) {
      // For BWD-like kernels (has reduction partition, no epilogue
      // partition), avoid creating extra partitions which can split
      // pointer-typed ops across partitions and crash createLocalAlloc. Reuse
      // the existing computation partition instead.
      Partition *existingComputation = nullptr;
      bool hasReduction = false;
      bool hasEpilogue = false;
      for (Partition &p : schedule.getPartitions()) {
        if (p.getType() == "reduction")
          hasReduction = true;
        if (p.getType() == "epilogue")
          hasEpilogue = true;
        if (p.getType() == "computation")
          existingComputation = &p;
      }
      if (hasReduction && !hasEpilogue && existingComputation) {
        for (Operation *op : cluster.ops) {
          if (isScalarOp(op))
            continue;
          scheduleOp(existingComputation, op);
        }
        continue;
      }
      // For GEMM with data partitioning, merge into the default partition
      // instead of creating a separate computation partition.
      // TODO: Fix issues with DataPartitioning.
      if (!createComputePartitions) {
        Partition *fallbackPartition = nullptr;
        for (Partition &p : schedule.getPartitions()) {
          if (p.getType() == "default") {
            fallbackPartition = &p;
            break;
          }
        }
        // When no default partition exists (e.g., Hopper with all categories
        // merged), use the first computation partition as fallback.
        if (!fallbackPartition) {
          for (Partition &p : schedule.getPartitions()) {
            if (p.getType() == "computation") {
              fallbackPartition = &p;
              break;
            }
          }
        }
        // Partition types describe semantic roles, so the logical default may
        // be named "epilogue", "correction", or "reduction".
        if (!fallbackPartition)
          fallbackPartition = defaultPartition;
        if (fallbackPartition) {
          for (Operation *op : cluster.ops) {
            if (isScalarOp(op))
              continue;
            scheduleOp(fallbackPartition, op);
          }
          continue;
        }
      }
      // For data-partitioned kernels: if a single computation partition is
      // in the sinks, assign the cluster there instead of creating extra
      // computation partitions. This prevents partition inflation (e.g., 4
      // computation partitions instead of 2) when intermediate ops between
      // the gemm and computation partitions form a cluster.
      if (cluster.sinkPartitions.size() == 1 &&
          cluster.sinkPartitions.front()->getType() == "computation") {
        for (Operation *op : cluster.ops) {
          if (isScalarOp(op))
            continue;
          scheduleOp(cluster.sinkPartitions.front(), op);
        }
        continue;
      }

      // A persistent outer loop can contain an inner loop whose body is
      // already partitioned across all worker roles.  The wrapper then has
      // multiple defining and sink partitions, but giving it a new partition
      // only creates a wrapper-only task.  Code partitioning clones the inner
      // loop into its body partitions and leaves that task empty; the empty
      // task still consumes a barrier slot and a warp.  Co-own the wrapper by
      // the partitions already present in its body instead.
      Operation *nestedLoopOp = nullptr;
      bool hasOtherNonScalarOp = false;
      for (Operation *op : cluster.ops) {
        if (isScalarOp(op) || op->hasTrait<OpTrait::IsTerminator>())
          continue;
        if (isa<LoopLikeOpInterface>(op) && !nestedLoopOp) {
          nestedLoopOp = op;
          continue;
        }
        hasOtherNonScalarOp = true;
        break;
      }
      if (nestedLoopOp && !hasOtherNonScalarOp) {
        SetVector<Partition *> bodyPartitions;
        nestedLoopOp->walk([&](Operation *nestedOp) {
          if (nestedOp == nestedLoopOp)
            return;
          for (int id : safeGetPartitionIds(nestedOp))
            if (Partition *partition = schedule.getPartition(id))
              bodyPartitions.insert(partition);
        });
        if (bodyPartitions.size() > 1) {
          setPartition(nestedLoopOp, bodyPartitions);
          continue;
        }
      }

      Partition *newPartition = schedule.addPartition(0);
      newPartition->setType("computation");
      for (Operation *op : cluster.ops) {
        if (isScalarOp(op))
          continue;
        scheduleOp(newPartition, op);
      }
      continue;
    }

    // If there is no sink partition, this means there is a backedge
    // somewhere, for now assign the cluster to the def partition.
    Partition *defPartition = cluster.defPartitions.front();
    if (cluster.sinkPartitions.empty()) {
      for (Operation *op : cluster.ops) {
        if (isScalarOp(op))
          continue;
        scheduleOp(defPartition, op);
      }
      continue;
    }

    // Find the critical path between the def partition and sink partition.
    Partition *sinkPartition = cluster.sinkPartitions.front();
    SetVector<Operation *> critPath;
    DenseSet<Operation *> opsInCluster(cluster.ops.begin(), cluster.ops.end());
    auto callback = [&](OpResult result, unsigned distance) {
      Operation *defOp = result.getDefiningOp();
      if (opsInCluster.contains(defOp))
        critPath.insert(defOp);
    };
    sinkPartition->iterateDefs(loop, callback);
    for (unsigned i = 0; i < critPath.size(); ++i) {
      Operation *op = critPath[i];
      iterateDefs(loop, op, [&](OpResult def) {
        Operation *defOp = def.getDefiningOp();
        if (opsInCluster.contains(defOp))
          critPath.insert(defOp);
      });
    }

    // If all ops are on the critical path, assign them to the def partition.
    if (critPath.size() == cluster.ops.size()) {
      for (Operation *op : cluster.ops) {
        if (isScalarOp(op))
          continue;
        scheduleOp(defPartition, op);
      }
      continue;
    }

    // Some ops are on the critical path, and there is also a backedge.
    // Rematerialize the critical path ops into the sink partition. Leave the
    // rest in the def partition and rely on DCE to remove them.
    critPath = topologicalSort(critPath);
    DenseSet<Operation *> sinkOps(sinkPartition->getOps().begin(),
                                  sinkPartition->getOps().end());
    for (Operation *op : llvm::reverse(critPath)) {
      OpBuilder b(op);
      Operation *clone = b.clone(*op);
      op->replaceUsesWithIf(clone->getResults(), [&](OpOperand &use) {
        return sinkOps.contains(use.getOwner());
      });
      sinkOps.insert(clone);
      scheduleOp(sinkPartition, clone);
    }
    for (Operation *op : cluster.ops) {
      if (isScalarOp(op))
        continue;
      scheduleOp(defPartition, op);
    }
  }
}

// An op is cheap enough to rematerialize into a consumer partition (instead of
// routing its value through a cross-partition channel) if it is a
// layout/metadata rearrangement or a pure integer index/mask computation.
// Restricting the arithmetic to integer/index results excludes float compute
// (softmax/SiLU) and reductions, which must stay channeled (cloning those would
// cascade expensive work into compute partitions and break channel invariants).
static bool isRematerializableForClone(Operation *defOp) {
  if (isa<ConvertLayoutOp, BroadcastOp, ExpandDimsOp, MakeRangeOp, SplatOp>(
          defOp))
    return true;
  if (defOp->getDialect() && defOp->getDialect()->getNamespace() == "arith") {
    for (Value res : defOp->getResults()) {
      Type t = res.getType();
      if (auto tt = dyn_cast<RankedTensorType>(t))
        t = tt.getElementType();
      if (!t.isIntOrIndex())
        return false;
    }
    return true;
  }
  return false;
}

/// Walk over \p loop and clone cheap ops into each partition that uses them,
/// rematerializing metadata-only or layout-only values instead of routing
/// them through a cross-partition memory channel.
///
/// Cloneable: MemDescTransOp (metadata-only SMEM-layout reinterpretation),
/// cheap integer index arithmetic, and ConvertLayoutOp/BroadcastOp/
/// ExpandDimsOp/MakeRangeOp/SplatOp (cheap element rearrangement or index
/// construction).
/// LocalAllocOp is NOT cloned: a shared SMEM buffer (e.g. K/V in FA) is one
/// producer feeding N consumer partitions, so cloning would duplicate the
/// buffer. separateLocalAllocWithSrc instead tags the local_store with the
/// source op's single task ID, letting createAllocChannel build a 1→N channel.
///
/// When a ConvertLayoutOp sits between an ExpandDimsOp/BroadcastOp and its
/// consumer (e.g., due to upstream layout choices producing different
/// encodings), also walk backward and clone the operand chain
/// (ConvertLayoutOp, ExpandDimsOp, BroadcastOp) to avoid creating an
/// unintended cross-partition boundary.
void optimizeSchedule(LoopLikeOpInterface loop, PartitionSet &schedule) {
  // Helper to get partition for an op, returning null if unscheduled.
  auto getPartition = [&](Operation *op) -> Partition * {
    if (!hasPartition(op))
      return nullptr;
    auto ids = safeGetPartitionIds(op);
    if (ids.size() != 1)
      return nullptr;
    return schedule.getPartition(static_cast<unsigned>(ids[0]));
  };

  // After cloning a BroadcastOp/ExpandDimsOp/MemDescTransOp into a user
  // partition, walk backward through the cloned op's operand chain and also
  // clone any ConvertLayoutOp/BroadcastOp/ExpandDimsOp that feeds it from
  // a different partition. This handles the pattern where upstream layout
  // passes insert a ConvertLayoutOp between ExpandDimsOp and BroadcastOp,
  // which would otherwise break the cloning chain and create a
  // cross-partition boundary.
  // Walk backward from a cloned op and rematerialize its cross-partition cheap
  // operand producers into the user partition. A worklist (not a single linear
  // chain) is used so multi-operand index ops (e.g. arith.addi of a make_range
  // and a splat, as in a causal-mask column-index chain) are fully pulled in;
  // otherwise the un-pulled operand stays cross-partition and forces a register
  // channel whose layout transfer can break downstream expand_dims inference.
  auto cloneOperandChain = [&](Operation *clonedOp, Partition *userPartition) {
    SmallVector<Operation *> worklist{clonedOp};
    while (!worklist.empty()) {
      Operation *current = worklist.pop_back_val();
      for (auto [idx, operand] : llvm::enumerate(current->getOperands())) {
        auto *defOp = operand.getDefiningOp();
        if (!defOp)
          continue;
        Partition *defPartition = getPartition(defOp);
        if (!defPartition || defPartition == userPartition)
          continue;
        if (!isRematerializableForClone(defOp))
          continue;
        Operation *pullClone = OpBuilder(defOp).clone(*defOp);
        setPartition(pullClone, userPartition);
        // Rewire to the SAME result the operand referred to. Every op accepted
        // by isRematerializableForClone is single-result today, but keying off
        // the original result number keeps this correct if a multi-result op
        // is ever added to the cloneable set instead of silently substituting
        // result 0.
        current->setOperand(
            idx,
            pullClone->getResult(cast<OpResult>(operand).getResultNumber()));
        worklist.push_back(pullClone);
      }
    }
  };

  // Walk everything in reverse so that operations are visited before their
  // operands.
  getLoopBodyRegion(loop).walk<WalkOrder::PostOrder, ReverseIterator>(
      [&](Operation *op) {
        if (!isa<MemDescTransOp>(op) && !isRematerializableForClone(op))
          return;

        Partition *partition = getPartition(op);
        if (!partition)
          return;

        // Record all the other partitions in which we have users.
        llvm::SmallDenseSet<Partition *, 2> userPartitions;
        for (OpOperand &use : op->getUses()) {
          Partition *userPartition = getPartition(use.getOwner());
          if (!userPartition || userPartition == partition)
            continue;
          userPartitions.insert(userPartition);
        }

        for (auto *userPartition : userPartitions) {
          // Clone the instruction into each user partition.
          Operation *clone = OpBuilder(op).clone(*op);
          scheduleOp(userPartition, clone);
          // Replace all users in that partition with the clone.
          op->replaceUsesWithIf(clone->getResults(), [&](OpOperand &otherUse) {
            return getPartition(otherUse.getOwner()) == userPartition;
          });
          // Walk backward and clone any cheap layout ops feeding the clone.
          cloneOperandChain(clone, userPartition);
        }
      });
}

/// Split scf.if ops whose results feed different computation partitions
/// into separate per-partition scf.if ops. This is needed for
/// data-partitioned kernels (like flex attention) where an scf.if for masking
/// returns both data partitions' results as a tuple. Without splitting, the
/// downstream WSCodePartition pass creates channels from the single scf.if
/// producer to consumers in different tasks, violating the "channels sharing
/// the same producer must be in the same task" invariant.
///
/// Before:
///   %r:2 = scf.if %cond -> (T, T) {
///     yield %a, %b          // %a for dp0, %b for dp1
///   } else {
///     yield %c, %d          // %c for dp0, %d for dp1
///   } {ttg.partition = [0]}  // default partition
///   use(%r#0) {ttg.partition = [3]}  // computation partition dp0
///   use(%r#1) {ttg.partition = [4]}  // computation partition dp1
///
/// After:
///   %r0 = scf.if %cond -> (T) {
///     yield %a
///   } else {
///     yield %c
///   } {ttg.partition = [3]}  // dp0 computation partition
///   %r1 = scf.if %cond -> (T) {
///     yield %b
///   } else {
///     yield %d
///   } {ttg.partition = [4]}  // dp1 computation partition
///   use(%r0) {ttg.partition = [3]}
///   use(%r1) {ttg.partition = [4]}
void splitDataPartitionedIfOps(LoopLikeOpInterface loop,
                               PartitionSet &schedule) {
  SmallVector<scf::IfOp> ifsToSplit;

  getLoopBodyRegion(loop).walk([&](scf::IfOp ifOp) {
    if (ifOp.getNumResults() < 2)
      return;

    // Check if results feed different partitions.
    DenseSet<int> resultPartitions;
    for (OpResult result : ifOp.getResults()) {
      for (Operation *user : result.getUsers()) {
        auto ids = safeGetPartitionIds(user);
        for (int id : ids)
          resultPartitions.insert(id);
      }
    }
    // Only split if results feed more than one computation partition.
    unsigned computationCount = 0;
    for (Partition &p : schedule.getPartitions()) {
      if (p.getType() == "computation" &&
          resultPartitions.contains(p.getIndex()))
        computationCount++;
    }
    if (computationCount >= 2)
      ifsToSplit.push_back(ifOp);
  });

  for (scf::IfOp ifOp : ifsToSplit) {
    unsigned numResults = ifOp.getNumResults();
    OpBuilder builder(ifOp);

    // For each result, determine which computation partition its users belong
    // to, then find which yield operands in the then/else blocks map to it.
    // Group results by their consumer partition.
    DenseMap<int, SmallVector<unsigned>> partitionToResultIndices;
    for (unsigned i = 0; i < numResults; i++) {
      int partId = -1;
      for (Operation *user : ifOp.getResult(i).getUsers()) {
        auto ids = safeGetPartitionIds(user);
        if (!ids.empty()) {
          // Find a computation partition among the user's partitions.
          for (int id : ids) {
            Partition *p = schedule.getPartition(id);
            if (p && p->getType() == "computation") {
              partId = id;
              break;
            }
          }
        }
        if (partId >= 0)
          break;
      }
      if (partId >= 0)
        partitionToResultIndices[partId].push_back(i);
    }

    // Only split if we have at least 2 groups.
    if (partitionToResultIndices.size() < 2)
      continue;

    // Create one scf.if per partition group.
    for (auto &entry : partitionToResultIndices) {
      auto &partId = entry.first;
      auto &resultIndices = entry.second;
      auto *origThenBlock = ifOp.thenBlock();
      auto *origElseBlock = ifOp.elseBlock();
      auto *origThenYield = origThenBlock->getTerminator();
      auto *origElseYield =
          origElseBlock ? origElseBlock->getTerminator() : nullptr;

      // Collect needed ops via backward reachability from yield operands.
      auto collectNeededOps = [](Block *block, Operation *yieldOp,
                                 ArrayRef<unsigned> indices) {
        DenseSet<Operation *> needed;
        for (unsigned idx : indices) {
          SmallVector<Operation *> worklist;
          if (auto *def = yieldOp->getOperand(idx).getDefiningOp())
            worklist.push_back(def);
          while (!worklist.empty()) {
            Operation *curr = worklist.pop_back_val();
            if (!curr || curr->getBlock() != block)
              continue;
            if (!needed.insert(curr).second)
              continue;
            for (Value operand : curr->getOperands())
              if (auto *def = operand.getDefiningOp())
                worklist.push_back(def);
          }
        }
        return needed;
      };

      DenseSet<Operation *> neededThenOps =
          collectNeededOps(origThenBlock, origThenYield, resultIndices);
      DenseSet<Operation *> neededElseOps;
      if (origElseBlock)
        neededElseOps =
            collectNeededOps(origElseBlock, origElseYield, resultIndices);

      // Build result types for this split.
      SmallVector<Type> splitResultTypes;
      for (unsigned idx : resultIndices)
        splitResultTypes.push_back(ifOp.getResult(idx).getType());

      // Use the callback-based builder to populate then/else blocks.
      auto thenBuilder = [&](OpBuilder &b, Location loc) {
        IRMapping mapping;
        for (Operation &op : origThenBlock->without_terminator()) {
          if (neededThenOps.contains(&op))
            b.clone(op, mapping);
        }
        SmallVector<Value> yieldVals;
        for (unsigned idx : resultIndices)
          yieldVals.push_back(
              mapping.lookupOrDefault(origThenYield->getOperand(idx)));
        scf::YieldOp::create(b, loc, yieldVals);
      };

      auto elseBuilder = [&](OpBuilder &b, Location loc) {
        IRMapping mapping;
        for (Operation &op : origElseBlock->without_terminator()) {
          if (neededElseOps.contains(&op))
            b.clone(op, mapping);
        }
        SmallVector<Value> yieldVals;
        for (unsigned idx : resultIndices)
          yieldVals.push_back(
              mapping.lookupOrDefault(origElseYield->getOperand(idx)));
        scf::YieldOp::create(b, loc, yieldVals);
      };

      auto newIf = scf::IfOp::create(
          builder, ifOp.getLoc(), ifOp.getCondition(), thenBuilder,
          origElseBlock
              ? elseBuilder
              : static_cast<function_ref<void(OpBuilder &, Location)>>(
                    nullptr));

      // Assign the new scf.if and all ops inside it to this computation
      // partition. Without this, cloned ops inside the then/else blocks
      // keep stale partition assignments from the originals, causing the
      // downstream code partition pass to miss them when building this
      // partition's code.
      auto *targetPartition = schedule.getPartition(partId);
      newIf->walk([&](Operation *op) { setPartition(op, targetPartition); });

      // Copy loop scheduling attributes (loop.stage, loop.cluster) from
      // the original scf.if to the new one. Without these, the downstream
      // pipeliner can't schedule ops derived from the split scf.if (e.g.
      // local_store channel ops created by code partition).
      if (auto attr = ifOp->getAttr("loop.stage"))
        newIf->setAttr("loop.stage", attr);
      if (auto attr = ifOp->getAttr("loop.cluster"))
        newIf->setAttr("loop.cluster", attr);

      // Replace uses of the original results with the new scf.if results.
      for (unsigned i = 0; i < resultIndices.size(); i++) {
        ifOp.getResult(resultIndices[i]).replaceAllUsesWith(newIf.getResult(i));
      }
    }

    // Remove stale partition assignments from ops outside the scf.if that
    // were pulled into partition 0 because the original scf.if was shared.
    // This includes the condition and yield operands defined outside the
    // scf.if (e.g. convert_layout ops cloned by optimizeSchedule). Leaving
    // them in partition 0 causes doTaskIdPropagate to expand the split
    // scf.if's task set, creating cross-partition SMEM channels that
    // overflow shared memory.
    auto removeStalePartition = [&](Value v) {
      if (auto *op = v.getDefiningOp())
        if (op->getParentOp() == ifOp->getParentOp())
          op->removeAttr(kPartitionAttrName);
    };
    removeStalePartition(ifOp.getCondition());
    for (auto *block : {ifOp.thenBlock(), ifOp.elseBlock()}) {
      if (!block)
        continue;
      for (Value operand : block->getTerminator()->getOperands())
        removeStalePartition(operand);
    }

    // Erase the original scf.if (all uses should be replaced).
    ifOp.erase();
  }
}

} // namespace

namespace mlir {
#define GEN_PASS_DEF_NVGPUPARTITIONSCHEDULINGMETA
#include "nvidia/hopper/include/Transforms/Passes.h.inc"
} // namespace mlir

namespace {
struct PartitionSchedulingMeta
    : public mlir::impl::NVGPUPartitionSchedulingMetaBase<
          PartitionSchedulingMeta> {
  using NVGPUPartitionSchedulingMetaBase::NVGPUPartitionSchedulingMetaBase;

  void runOnOperation() override;
};
} // namespace

void PartitionSchedulingMeta::runOnOperation() {
  SmallVector<LoopLikeOpInterface> loops;
  getOperation().walk([&](LoopLikeOpInterface loop) {
    if (!isa<scf::ForOp, scf::WhileOp>(loop.getOperation()) ||
        !loop->hasAttr(kWarpSpecializeAttrName))
      return;
    if (!hasSupportedLoopCarry(loop)) {
      LDBG("Skipping unsupported scf.while carry mapping at " << loop.getLoc());
      dropWarpSpec(loop);
      return;
    }
    loops.push_back(loop);
  });
  for (auto it : llvm::enumerate(loops)) {
    auto idx = it.index();
    LoopLikeOpInterface loop = it.value();
    // Build SchedulingOptions from pass options and per-loop attributes.
    SchedulingOptions schedOpts;
    schedOpts.mergeEpilogue = mergeEpilogue;
    schedOpts.mergeEpilogueToComputation = mergeEpilogueToComputation;
    schedOpts.mergeCorrection = mergeCorrection;
    schedOpts.mergeReduction = mergeReduction;
    schedOpts.separateEpilogueStore = separateEpilogueStore;

    // Per-loop tt.merge_epilogue_to_computation overrides pass option.
    if (auto attr =
            loop->getAttrOfType<BoolAttr>("tt.merge_epilogue_to_computation"))
      schedOpts.mergeEpilogueToComputation = attr.getValue();

    // Per-loop tt.separate_epilogue_store overrides pass option.
    if (auto attr = loop->getAttrOfType<BoolAttr>("tt.separate_epilogue_store"))
      schedOpts.separateEpilogueStore = attr.getValue();

    // Per-loop tt.merge_correction overrides pass option.
    if (auto attr = loop->getAttrOfType<BoolAttr>("tt.merge_correction"))
      schedOpts.mergeCorrection = attr.getValue();

    // Per-loop tt.merge_epilogue overrides pass option.
    if (auto attr2 = loop->getAttrOfType<BoolAttr>("tt.merge_epilogue"))
      schedOpts.mergeEpilogue = attr2.getValue();

    std::optional<ScheduleResult> result = getInitialSchedule(loop, schedOpts);
    if (!result) {
      // getInitialSchedule emits a diagnostic and returns nullopt for a
      // modulo-scheduled loop with no honorable preset partition schedule.
      // Under the modulo path partitions are authoritative, so fail the pass
      // instead of silently re-deriving or dropping WS. For non-modulo loops,
      // nullopt just means "nothing to specialize" — skip as before.
      if (loop->hasAttr("tt.modulo_ii"))
        return signalPassFailure();
      continue;
    }
    {
      PartitionSet &schedule = result->schedule;
      // Scalar index/offset ops are rematerializable, so propagatePartitions
      // skips them. No-MMA reductions have no MMA slice to anchor them. Assign
      // each still-unannotated value-producing op the union of its partitioned
      // users' ids, iterating to a fixpoint so chains
      // (muli -> addi -> descriptor_load) resolve.
      auto fixupScalarPartitions = [&]() {
        if (!result->noMMACompute)
          return;
        bool changed = true;
        while (changed) {
          changed = false;
          getLoopBodyRegion(loop).walk([&](Operation *op) {
            if (op->getNumResults() == 0 || hasPartition(op))
              return;
            SetVector<int> unionIds;
            for (Operation *user : op->getUsers()) {
              SetVector<int> userIds = safeGetPartitionIds(user);
              unionIds.insert(userIds.begin(), userIds.end());
            }
            if (!unionIds.empty()) {
              setPartition(op, unionIds);
              changed = true;
            }
          });
        }
      };
      fixupScalarPartitions();

      currentPhase = "propagate";
      propagatePartitions(loop, schedule, result->createComputePartitions,
                          result->layout.defaultPartition);
      fixupScalarPartitions();
      // Runs after propagation so the accumulator's tmem_load has its
      // partition even when no default partition exists (merge_epilogue).
      schedulePtrLoadOperandChains(loop, schedule,
                                   result->layout.defaultPartition);

      // A store whose operands are not reachable from any partition (e.g. an
      // epilogue store of a pointer-loaded value that does not depend on the
      // accumulator) forms a cluster with no def partitions, which
      // propagatePartitions skips. Left unscheduled, doTaskIdPropagate never
      // tags its operand chain: the store is dropped, or, when it inherits a
      // task through a shared mask, its hoisted pointer splat is captured into
      // ttg.warp_specialize as a tensor (8-byte slot, full register struct
      // written -> shared-memory overrun). Schedule such stores with the
      // loop's other stores so task-id propagation reaches their operands.
      Partition *storePartition = result->layout.defaultPartition;
      getLoopBodyRegion(loop).walk([&](StoreOp store) {
        SetVector<int> ids = safeGetPartitionIds(store);
        if (ids.size() != 1)
          return WalkResult::advance();
        storePartition = schedule.getPartition(ids.front());
        return WalkResult::interrupt();
      });
      if (storePartition) {
        // Atomics are left alone: a tile-claim atomic must keep the full
        // partition union (or make autoWS bail out). An unscheduled store,
        // scalar or not, is dropped.
        getLoopBodyRegion(loop).walk(
            [&](StoreOp store) { tryScheduleOp(storePartition, store); });
      }

      // Assign partition to TMAStoreTokenWaitOp ops that have no partition.
      // These arise from early TMA reduce lowering: the wait's token comes
      // from AsyncTMAReduceOp which was categorized as TMAReduction, but
      // the wait itself wasn't categorized or propagated. Copy the partition
      // from the token's defining op.
      getLoopBodyRegion(loop).walk([&](ttng::TMAStoreTokenWaitOp waitOp) {
        if (hasPartition(waitOp))
          return;
        Value token = waitOp.getToken();
        if (auto *defOp = token.getDefiningOp()) {
          if (hasPartition(defOp)) {
            auto ids = getPartitionIds(defOp);
            setPartition(waitOp, ids);
          }
        }
      });

      currentPhase = "optimize";
      optimizeSchedule(loop, schedule);

      // Split scf.if ops whose results feed different computation partitions.
      // This must run after all partition assignments are finalized (after
      // propagatePartitions + optimizeSchedule) but before serialization.
      splitDataPartitionedIfOps(loop, schedule);

      fixupScalarPartitions();

      // A predicated TMEM read-modify-write becomes an scf.if only after code
      // specialization. Until then, keep its predicate chain in the same
      // partition as the store: code partitioning does not materialize scalar
      // channels. Also pull tensor elementwise ops feeding the scalar chain
      // into the store partition. The op may have any number of users, as long
      // as every one of them is already in the store's partition -- otherwise
      // moving it would drag a value across a partition boundary. FA forward
      // uses this to compute `alpha < 1` beside the alpha channel load instead
      // of creating a second tensor channel for the predicate. Its tensor
      // operands remain ordinary channel boundaries.
      getLoopBodyRegion(loop).walk([&](ttng::TMEMStoreOp store) {
        if (!store.getPred().getType().isInteger(1))
          return;
        if (store.getPred().getDefiningOp<arith::ConstantOp>())
          return;
        SetVector<int> storeIds = safeGetPartitionIds(store);
        if (storeIds.size() != 1)
          return;
        SmallVector<Operation *> worklist;
        if (Operation *def = store.getPred().getDefiningOp())
          worklist.push_back(def);
        DenseSet<Operation *> seen;
        while (!worklist.empty()) {
          Operation *op = worklist.pop_back_val();
          if (!seen.insert(op).second ||
              op->getParentRegion() != store->getParentRegion())
            continue;
          bool hasTensorResult =
              llvm::any_of(op->getResults(), [](Value result) {
                return isa<RankedTensorType>(result.getType());
              });
          if (hasTensorResult) {
            if (!op->hasTrait<OpTrait::Elementwise>() ||
                llvm::any_of(op->getUsers(), [&](Operation *user) {
                  return safeGetPartitionIds(user) != storeIds;
                }))
              continue;
          }
          op->walk([&](Operation *nested) { setPartition(nested, storeIds); });
          for (Value operand : op->getOperands()) {
            if (hasTensorResult && isa<RankedTensorType>(operand.getType()))
              continue;
            if (Operation *def = operand.getDefiningOp())
              worklist.push_back(def);
          }
        }
      });

      // Scalar values are rematerializable and must not become cross-partition
      // channels: WS buffer allocation only materializes ranked tensor values.
      // This matters for persistent jagged kernels where a scalar seq-offset
      // load is initially anchored in the load partition but its length/offset
      // users span reduction, GEMM, load, and computation tasks. Expand scalar
      // producers to the union of their users' partitions so specialization
      // clones the scalar chain into each consuming task.
      bool scalarPartitionsChanged = true;
      while (scalarPartitionsChanged) {
        scalarPartitionsChanged = false;
        getLoopBodyRegion(loop).walk([&](Operation *op) {
          if (!isRematerializablePrimitiveScalarOp(op))
            return;
          SetVector<int> unionIds;
          SetVector<int> currentIds = safeGetPartitionIds(op);
          unionIds.insert(currentIds.begin(), currentIds.end());
          for (Operation *user : op->getUsers()) {
            SetVector<int> userIds = safeGetPartitionIds(user);
            unionIds.insert(userIds.begin(), userIds.end());
          }
          if (unionIds.empty() || unionIds.size() == currentIds.size())
            return;
          setPartition(op, unionIds);
          scalarPartitionsChanged = true;
        });
      }

      auto idsToStr = [](const SetVector<int> &ids) {
        std::string s;
        llvm::raw_string_ostream os(s);
        llvm::interleaveComma(ids, os);
        return os.str();
      };

      // Backstop: the closure above must leave every scalar producer owning at
      // least the partitions of all its consumers, i.e. no scalar value is a
      // cross-partition channel. Buffer allocation only materializes ranked
      // tensor channels, so a surviving scalar edge either crashes channel
      // creation or silently drops the value in the consuming task. The
      // closure runs to a fixpoint immediately above, so this can only fire if
      // it stops converging or a later phase re-partitions scalars — make that
      // a hard compile error here (checkable by any lit test that runs the
      // pass) instead of an unattributable failure much further downstream.
      WalkResult scalarVr =
          getLoopBodyRegion(loop).walk([&](Operation *op) -> WalkResult {
            if (!isRematerializablePrimitiveScalarOp(op))
              return WalkResult::advance();
            SetVector<int> defIds = safeGetPartitionIds(op);
            if (defIds.empty())
              return WalkResult::advance();
            for (Operation *user : op->getUsers()) {
              SetVector<int> userIds = safeGetPartitionIds(user);
              for (int id : userIds) {
                if (defIds.contains(id))
                  continue;
                InFlightDiagnostic diag =
                    op->emitError()
                    << "warp specialization left a scalar value crossing a "
                       "partition boundary: this op owns partitions {"
                    << idsToStr(defIds) << "} but a consumer runs in partition "
                    << id
                    << ". Scalars are rematerialized per task, not routed "
                       "through a channel, so the scalar closure must expand "
                       "the producer to the union of its consumers' "
                       "partitions.";
                diag.attachNote(user->getLoc())
                    << "consumed here, in partitions {" << idsToStr(userIds)
                    << "}";
                return WalkResult::interrupt();
              }
            }
            return WalkResult::advance();
          });
      if (scalarVr.wasInterrupted())
        return signalPassFailure();

      // Backstop: verify no two accumulator-chained MMAs were assigned to
      // partitions that cannot be co-located. The data-partition grouping
      // (Layer 1) should keep them together, but any other assignment path
      // (preassignment/flex) that splits a shared tensor-memory accumulator
      // would silently corrupt the reduction — concurrent accumulating MMAs
      // race on the shared tile. Turn that into a hard compile error.
      //
      // All MMAs that write one accumulator are co-locatable iff a SINGLE
      // partition is common to every one of them, i.e. the intersection of all
      // their partition-id sets is non-empty. Comparing each MMA only against
      // the first-seen set is both unsound and over-eager for chains of 3+:
      // e.g. {0,1},{0,2},{0,3} share partition 0 (fine) but pairwise-vs-first
      // would need care, while {0,1},{0,2},{2,3} has empty overall intersection
      // (no common partition) yet every pair overlaps. So track the RUNNING
      // intersection across all MMAs writing the same buffer and error the
      // moment it empties. Store the first writer to point the diagnostic at
      // it.
      DenseMap<Operation *, std::pair<Operation *, SetVector<int>>> accOwner;
      WalkResult vr = loop.walk([&](Operation *op) -> WalkResult {
        Operation *buf = getAccumulatorBuffer(op);
        if (!buf)
          return WalkResult::advance();
        SetVector<int> ids = safeGetPartitionIds(op);
        if (ids.empty())
          return WalkResult::advance();
        auto it = accOwner.find(buf);
        if (it == accOwner.end()) {
          accOwner[buf] = {op, ids};
          return WalkResult::advance();
        }
        Operation *firstWriter = it->second.first;
        SetVector<int> &running = it->second.second;
        // Narrow the running intersection by this MMA's partition set.
        SetVector<int> next;
        for (int id : running)
          if (ids.contains(id))
            next.insert(id);
        if (next.empty()) {
          InFlightDiagnostic diag =
              op->emitError()
              << "warp specialization assigned accumulator-chained MMAs with "
                 "no "
                 "common partition (running intersection {"
              << idsToStr(running) << "} does not meet this MMA's {"
              << idsToStr(ids)
              << "}): they all accumulate into the same tensor-memory tile. "
                 "Concurrent accumulating MMAs into one accumulator race and "
                 "produce incorrect results. Co-locate them in a single "
                 "partition (lower data_partition_factor) or give each "
                 "partition its own accumulator and reduce at the end.";
          diag.attachNote(firstWriter->getLoc())
              << "first accumulator-chained MMA writing this tensor-memory "
                 "tile "
                 "is here";
          return WalkResult::interrupt();
        }
        running = std::move(next);
        return WalkResult::advance();
      });
      if (vr.wasInterrupted())
        return signalPassFailure();

      // Estimate total warps for the WS schedule. If the estimate exceeds
      // the hardware warp limit, skip WS for the entire function.
      constexpr int kMaxWarps = 16;
      int defaultNumWarps = triton::gpu::lookupNumWarps(getOperation());
      unsigned numPartitions = schedule.getNumPartitions();

      // Map partition ID → minimum warps. Default partition (id 0) gets
      // the module's num_warps; all others start at 1.
      DenseMap<int, int> partitionWarps;
      partitionWarps[0] = defaultNumWarps;
      for (unsigned i = 1; i < numPartitions; ++i)
        partitionWarps[i] = 1;

      // Walk all ops (including pre/post-loop) and update each partition's
      // min warps based on its anchor ops.
      auto funcOp = loop->getParentOfType<triton::FuncOp>();
      funcOp->walk([&](Operation *op) {
        int opWarps = ttng::getMinWarpsForOp(op);
        if (opWarps <= 1)
          return;
        for (int id : safeGetPartitionIds(op)) {
          if (partitionWarps.count(id))
            partitionWarps[id] = std::max(partitionWarps[id], opWarps);
        }
      });

      int estimatedTotal = 0;
      for (auto [id, warps] : partitionWarps)
        estimatedTotal += warps;

      LDBG("Warp budget estimate: " << estimatedTotal << " / " << kMaxWarps
                                    << " (numPartitions=" << numPartitions
                                    << ", defaultNumWarps=" << defaultNumWarps
                                    << ")");
      for (auto [id, warps] : partitionWarps)
        LDBG("  [budget] partition " << id << " warps=" << warps);

      if (estimatedTotal > kMaxWarps) {
        LDBG("Warp budget exceeded. Skipping warp specialization.");
        loop->emitWarning()
            << "skipping warp specialization: the partition schedule needs an "
               "estimated "
            << estimatedTotal << " warps (" << numPartitions
            << " partitions, default partition " << defaultNumWarps
            << " warps), above the limit of " << kMaxWarps
            << "; the kernel is compiled without warp specialization";
        removeWarpSpecMetadata(funcOp);
        return;
      }

      schedule.serialize(loop);
      loop->setAttr(
          kWarpSpecializeTagAttrName,
          IntegerAttr::get(IntegerType::get(loop->getContext(), 32), idx));
      // Clean ops left with no users after optimizeSchedule, waiting until
      // after serialize() so we don't invalidate pointers held by the
      // schedule. LocalAllocOp is impure but a use-empty alloc is dead, so
      // it is erased explicitly alongside the pure ops.
      getLoopBodyRegion(loop).walk<WalkOrder::PostOrder, ReverseIterator>(
          [](Operation *op) {
            // By default, the walk is in postorder so it is safe to delete ops
            // while we walk.
            if (op->use_empty() && op->getNumResults() == 1 &&
                !isa<scf::YieldOp, scf::ForOp, scf::WhileOp, scf::IfOp>(op) &&
                (isPure(op) || isa<LocalAllocOp>(op)))
              op->erase();
          });
    }
  }
}
