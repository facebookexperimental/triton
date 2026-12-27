#include "../ModuloScheduling/LatencyModel.h"
#include "CodePartitionUtility.h"
#include "WSMemoryPlanSearch.h"
#include "WarpSpecializationPipeline.h"
#include "mlir/Analysis/Liveness.h"
#include "mlir/Analysis/SliceAnalysis.h"
#include "mlir/Interfaces/LoopLikeInterface.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/Passes.h"
#include "nvidia/hopper/include/Transforms/Passes.h"
#include "nvidia/include/Dialect/NVWS/IR/Dialect.h"
#include "nvidia/lib/TritonNVIDIAGPUToLLVM/Allocation.h"
#include "nvidia/lib/TritonNVIDIAGPUToLLVM/TargetInfo.h"
#include "triton/Analysis/Allocation.h"
#include "triton/Dialect/Triton/IR/DiscardableAttributes.h"
#include "triton/Dialect/Triton/IR/Utility.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/Transforms/Utility.h"
#include "triton/Dialect/TritonNvidiaGPU/IR/Dialect.h"
#include "triton/Dialect/TritonNvidiaGPU/Transforms/TMAUtilities.h"
#include "triton/Dialect/TritonNvidiaGPU/Transforms/Utility.h"
#include "triton/Tools/Sys/GetEnv.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/Format.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/raw_ostream.h"
#include <atomic>
#include <cstdlib>
#include <fstream>
#include <sstream>

#include "llvm/Support/raw_os_ostream.h"

#define DEBUG_TYPE "nvgpu-ws-memory-planner"
#define DBGS() (llvm::dbgs() << "[" DEBUG_TYPE "]: ")
#define LDBG(X) LLVM_DEBUG(DBGS() << X << "\n")

namespace ttnvws = mlir::triton::nvws;

// Environment variable to dump DOT files: TRITON_DUMP_WS_GRAPHS
// When set to a directory path, dumps visualization files there.
// Example: TRITON_DUMP_WS_GRAPHS=/tmp/graphs
static std::optional<std::string> getGraphDumpDir() {
  if (const char *env = std::getenv("TRITON_DUMP_WS_GRAPHS")) {
    return std::string(env);
  }
  return std::nullopt;
}

// Counter for unique file names when multiple kernels are compiled
static std::atomic<int> graphDumpCounter{0};

namespace tt = mlir::triton;
namespace ttg = mlir::triton::gpu;
namespace ttng = ::mlir::triton::nvidia_gpu;
namespace mlir {

using OperationListT = std::vector<Operation *>;

//===----------------------------------------------------------------------===//
// MemoryPlannerBase - Abstract base class for memory planners
//===----------------------------------------------------------------------===//

/// Abstract base class for memory planners in warp-specialized kernels.
/// Provides common functionality for both SMEM and TMEM memory planning,
/// including operation ID mapping, channel lookup, and liveness computation.
/// Subclasses implement memory-type-specific allocation strategies.
class MemoryPlannerBase {
public:
  MemoryPlannerBase(Operation *operation, Allocation *allocation,
                    SmallVector<Channel *> *channels)
      : operation(operation), allocation(allocation), channels(channels) {}

  virtual ~MemoryPlannerBase() = default;

  /// Run the memory planner with the given number of buffers.
  /// @param numBuffers Number of buffers for multi-buffering (SMEM) or
  ///                   starting buffer ID (TMEM)
  /// @return LogicalResult indicating success or failure.
  virtual LogicalResult run(unsigned numBuffers) = 0;

protected:
  Operation *operation;
  Allocation *allocation;
  SmallVector<Channel *> *channels;
  DenseMap<Operation *, size_t> operationId;

  /// Build the operation ID map by walking the operation tree.
  /// Assigns monotonically increasing IDs to operations in post-order.
  void buildOperationIdMap() {
    operation->walk<WalkOrder::PostOrder>([&](Operation *op) {
      LLVM_DEBUG(
          op->setAttr("operation_id",
                      IntegerAttr::get(IntegerType::get(op->getContext(), 32),
                                       operationId.size())));
      operationId[op] = operationId.size();
    });
  }

  /// Get the channel kind this planner handles.
  /// @return DataChannelKind::SMEMAlloc or DataChannelKind::TMEMAlloc
  virtual DataChannelKind getChannelKind() const = 0;

  /// Compute the liveness interval for a value.
  /// @param value The allocation value to compute liveness for
  /// @return Interval representing the live range in operation IDs
  virtual Interval<size_t> computeLivenessInterval(Value value) = 0;

  /// Compute the interval for the liveness operations.
  /// @param liveOps The vector of live operations
  /// @return Interval representing the live range in operation IDs
  Interval<size_t> computeIntervalFromOps(const OperationListT &liveOps) {
    if (liveOps.empty()) {
      return Interval<size_t>(0, 0);
    }
    auto minId = std::numeric_limits<size_t>::max();
    auto maxId = std::numeric_limits<size_t>::min();
    for (Operation *liveOp : liveOps) {
      if (operationId[liveOp] < minId) {
        minId = operationId[liveOp];
      }
      if ((operationId[liveOp] + 1) > maxId) {
        maxId = operationId[liveOp] + 1;
      }
    }
    return Interval(minId, maxId);
  }

  /// Get the interval for a control operation (ForOp).
  /// @param ctrlOp The control operation (typically a scf::ForOp)
  /// @return Interval from first instruction to the control op
  Interval<size_t> getIntervalForCtrlOp(Operation *ctrlOp) {
    Block *body = nullptr;
    if (auto forOp = dyn_cast<scf::ForOp>(ctrlOp))
      body = forOp.getBody();
    else if (auto whileOp = dyn_cast<scf::WhileOp>(ctrlOp))
      body = whileOp.getAfterBody();
    if (!body) {
      return Interval<size_t>(0, 0);
    }
    for (Operation &op : body->without_terminator()) {
      return Interval(operationId[&op], operationId[ctrlOp]);
    }
    return Interval(operationId[ctrlOp], operationId[ctrlOp]);
  }
};

/// Check if a ForOp is an innermost loop (contains no nested ForOps).
/// @param forOp The loop operation to check
/// @return true if the loop has no nested ForOp, false otherwise
static bool isInnermostLoop(scf::ForOp forOp) {
  for (Operation &nestedOp : forOp.getBody()->getOperations()) {
    if (isa<scf::ForOp>(nestedOp)) {
      return false;
    }
  }
  return true;
}

/// Given a value, walk backwards through the SSA def-use chain, passing
/// through "transparent" ops that don't generate new data (split, reshape,
/// trans, type casts, layout conversions), and return the root tmem_load
/// operation that originally produced the data. Returns nullptr if the chain
/// doesn't trace back to a tmem_load (e.g., block arguments or other sources).
///
/// This is used to identify SMEM buffers that originate from the same
/// tmem_load (e.g., its result is split into multiple sub-tiles, each
/// stored to a separate SMEM buffer). Such buffers are candidates for
/// buffer ID sharing when they have disjoint liveness.
static Operation *findOriginalLoadOp(Value value) {
  Operation *op = value.getDefiningOp();
  // Currently we only support TMEMLoadOp.
  while (op && !isa<ttng::TMEMLoadOp>(op)) {
    // TODO: Generalize to support addmm.
    // The SubtileOperator should hopefully simplify this work.
    // Transparent ops: trace through to their single tensor input.
    if (isa<tt::SplitOp, tt::ReshapeOp, tt::TransOp, ttg::ConvertLayoutOp,
            arith::TruncFOp, arith::ExtFOp, arith::SIToFPOp, arith::FPToSIOp,
            arith::UIToFPOp, arith::FPToUIOp, arith::TruncIOp, arith::ExtSIOp,
            arith::ExtUIOp, arith::BitcastOp>(op)) {
      op = op->getOperand(0).getDefiningOp();
    } else {
      // Unknown op — Don't support
      op = nullptr;
    }
  }
  return op;
}

/// Given a channel, find the original load operation that produced the data
/// stored into the channel's SMEM buffer. Returns nullptr if the channel has
/// no valid source or the source can't be traced to a load.
static Operation *findOriginalLoadForChannel(Channel *ch) {
  if (!ch || ch->channelKind != DataChannelKind::SMEMAlloc)
    return nullptr;
  Operation *srcOp = ch->getSrcOp();
  if (!srcOp)
    return nullptr;
  if (isa<ttnvws::DescriptorLoadOp>(srcOp))
    return srcOp;
  if (auto storeOp = dyn_cast<ttg::LocalStoreOp>(srcOp))
    return findOriginalLoadOp(storeOp.getSrc());
  return nullptr;
}

/// Check if a group of alloc ops all have the same element type and SMEM size.
static bool allAllocsCompatible(ArrayRef<Operation *> allocs,
                                ArrayRef<unsigned> sizes) {
  assert(allocs.size() == sizes.size());
  auto firstAlloc = cast<ttg::LocalAllocOp>(allocs[0]);
  auto firstElemType = firstAlloc.getType().getElementType();
  unsigned firstSize = sizes[0];
  for (unsigned i = 1; i < allocs.size(); ++i) {
    auto alloc = cast<ttg::LocalAllocOp>(allocs[i]);
    if (alloc.getType().getElementType() != firstElemType ||
        sizes[i] != firstSize)
      return false;
  }
  return true;
}

/// Find the channel associated with a given allocation operation.
/// @param op The operation to find a channel for (typically an allocation op)
/// @param channels The list of channels to search through
/// @return Pointer to the matching Channel, or nullptr if not found
static Channel *findChannelForOp(Operation *op,
                                 SmallVector<Channel *> &channels) {
  Channel *TheCh = nullptr;
  for (auto *ch : channels) {
    Operation *alloc = ch->getAllocOp();
    if (alloc == op) {
      // Skip guard channels (isSameIterGuard) — they are auxiliary
      // synchronization channels and should not influence memory planning.
      if (ch->channelKind == DataChannelKind::TMEMAlloc) {
        auto *tmemCh = static_cast<ttng::TmemAllocChannel *>(ch);
        if (tmemCh->isSameIterGuard)
          continue;
      }
      TheCh = ch;
      break;
    }
  }
  return TheCh;
}

/// Return the logical producer for a channel. For SMEM post channels created
/// from a tensor value, the channel source is a local_store; use the value
/// stored into SMEM so tie-breaking follows the original load/program order.
static Operation *getLogicalProducerOp(Channel *ch) {
  if (!ch)
    return nullptr;

  Operation *srcOp = ch->getSrcOp();
  if (!srcOp)
    return nullptr;

  if (auto storeOp = dyn_cast<ttg::LocalStoreOp>(srcOp)) {
    if (Operation *defOp = storeOp.getSrc().getDefiningOp())
      return defOp;
  }

  return srcOp;
}

/// Find the channel associated with a value's defining allocation operation.
/// Convenience wrapper around findChannelForOp.
/// @param value The value whose defining operation to find a channel for
/// @param channels The list of channels to search through
/// @return Pointer to the matching Channel, or nullptr if not found
static Channel *findChannelForAlloc(Value value,
                                    SmallVector<Channel *> &channels) {
  return findChannelForOp(value.getDefiningOp(), channels);
}

/// Collect all actual users (consumers) of a channel.
/// For a channel, this includes the source operation and the actual consumers
/// derived from the destination operations.
/// @param TheCh The channel to get users for (may be nullptr)
/// @param users Output set to collect all user operations
/// @param alloc Optional allocation operation for validation
/// @return success() if users were collected, failure() if validation failed
static LogicalResult getAllAcutalUsersForChannel(Channel *TheCh,
                                                 DenseSet<Operation *> &users,
                                                 Operation *alloc = nullptr) {
  // Skip null channels
  if (!TheCh) {
    // Allocations inside loops should have associated channels
    // For outside loop ops, channels are not created when there is
    // no valid producer or outside loop op has no task IDs (e.g., store)
    if (alloc && alloc->getParentOfType<scf::ForOp>()) {
      return alloc->emitError(
          "getAllAcutalUsersForChannel: expected channel for allocation "
          "inside loop");
    }
    return success();
  }
  Operation *src = TheCh->getSrcOp();
  // Skip channels without valid source operations (e.g., allocations outside
  // loops)
  if (!src)
    return success();
  SmallVector<Operation *> dsts;
  TheCh->getDstOps(dsts);
  users.insert(src);
  for (auto *op : dsts) {
    auto actual = getActualConsumers(op);
    for (auto *tOp : actual)
      users.insert(tOp);
  }
  return success();
}

/// Find the lowest common ancestor scope that contains both operations.
/// Walks up the parent hierarchy of operation 'a' to collect all ancestor
/// scopes, then walks up 'b' until it finds a matching scope.
/// @param a The first operation to find common scope for
/// @param b The second operation to lift until it reaches the common scope
/// @return The common ancestor Operation, or nullptr if no common scope found
///         (other than FuncOp which is not returned)
static Operation *getLiftedScope(Operation *a, Operation *b) {
  DenseSet<Operation *> parentScopes;
  Operation *op = a;
  while (!isa<triton::FuncOp>(op)) {
    parentScopes.insert(op);
    op = op->getParentOp();
  }
  op = b;
  while (!isa<triton::FuncOp>(op)) {
    if (parentScopes.count(op))
      return op;
    op = op->getParentOp();
  }
  return nullptr;
}

/// Normalize a set of user operations to be at the same scope level.
/// Takes a set of user operations that may be at different nesting levels
/// and lifts them to be direct children of their lowest common ancestor scope.
/// This ensures all operations can be compared in program order within a block.
/// @param users Input set of user operations to normalize
/// @param userScopes Output set of operations lifted to the same scope level
/// @return success() if normalization succeeded, failure() otherwise
static LogicalResult getUserScopes(DenseSet<Operation *> &users,
                                   DenseSet<Operation *> &userScopes) {
  // Skip if users is empty (e.g., channels without valid operations)
  if (users.empty())
    return success();

  bool first = true;
  for (auto user : users) {
    if (first) {
      userScopes.insert(user);
    } else {
      // We may need to lift the scopes in userScopes.
      auto *scope = *(userScopes.begin());
      // If we can reach the same scope when lifting up "scope", return the
      // lifted "scope". Otherwise, we can lift up "user" to be in the same
      // scope as "scope", return scope.
      auto *sameLevel = getSameLevelOp(user, scope);
      if (sameLevel && sameLevel != scope) {
        // user stays unchanged, scope gets lifted to sameLevel.
        userScopes.clear();
        userScopes.insert(sameLevel);
        userScopes.insert(user);
      } else if (sameLevel) {
        // scope stays unchanged, user gets lifted.
        userScopes.insert(getSameLevelOp(scope, user));
      } else { // user and scope in different blocks, lift both.
        // find the parent scope that include both scope and user
        auto *parentScope = getLiftedScope(scope, user);
        userScopes.clear();
        if (!parentScope) {
          return failure();
        }
        Operation *op = user;
        Operation *liftedUser = nullptr;
        while (!isa<triton::FuncOp>(op)) {
          if (op->getParentOp() == parentScope) {
            liftedUser = op;
            break;
          }
          op = op->getParentOp();
        }
        if (!liftedUser) {
          return failure();
        }
        userScopes.insert(liftedUser);
        op = scope;
        Operation *liftedScope = nullptr;
        while (!isa<triton::FuncOp>(op)) {
          if (op->getParentOp() == parentScope) {
            liftedScope = op;
            break;
          }
          op = op->getParentOp();
        }
        if (!liftedScope) {
          return failure();
        }
        userScopes.insert(liftedScope);
      }
    }
    first = false;
  }
  return success();
}

/// Collect all live operations between the first and last user operations.
/// First normalizes users to the same scope level, then walks through all
/// operations (including nested ones) between the first and last user in
/// program order.
/// @param users Set of user operations to find live range for
/// @param liveOps Output vector to collect all live operations
/// @return success() if live ops were collected, failure() otherwise
static LogicalResult updateLiveOpsAcrossScopes(DenseSet<Operation *> &users,
                                               OperationListT &liveOps) {
  DenseSet<Operation *> userScopes;
  if (failed(getUserScopes(users, userScopes))) {
    return failure();
  }
  // Return early if no user scopes (e.g., when users is empty)
  if (userScopes.empty())
    return success();
  // Find the block that contains all users
  bool foundStart = false;
  auto *scope = *(userScopes.begin());
  if (!scope || !scope->getBlock()) {
    return success();
  }
  Operation *lastDst = nullptr;
  for (auto &op : scope->getBlock()->getOperations()) {
    if (userScopes.count(&op)) {
      lastDst = &op;
    }
  }
  for (auto &op : scope->getBlock()->getOperations()) {
    if (userScopes.count(&op) || foundStart) {
      foundStart = true;
      // Goes through nested regions.
      op.walk<WalkOrder::PostOrder>(
          [&](Operation *nestedOp) { liveOps.push_back(nestedOp); });
    }
    if (&op == lastDst) {
      break;
    }
  }
  return success();
}

namespace triton {

/// Memory planner for shared memory (SMEM) allocations in warp-specialized
/// kernels. Analyzes liveness of SMEM buffers based on channel producer/
/// consumer relationships and assigns buffer IDs and copy counts for
/// multi-buffering optimization. Buffers used in innermost loops with 2D+
/// shapes are candidates for multi-buffering with the specified numBuffers.
class MemoryPlanner : public MemoryPlannerBase {
public:
  MemoryPlanner(Operation *operation, Allocation *allocation,
                SmallVector<Channel *> *channels)
      : MemoryPlannerBase(operation, allocation, channels), lastBufferId(0) {}

  /// Get the next available buffer ID after running the planner.
  unsigned getLastBufferId() const { return lastBufferId; }

protected:
  DataChannelKind getChannelKind() const override {
    return DataChannelKind::SMEMAlloc;
  }

  Interval<size_t> computeLivenessInterval(Value value) override {
    auto liveOps = livenessForSmemChannel(value);
    if (liveOps.empty()) {
      return Interval<size_t>(0, 0);
    }
    return computeIntervalFromOps(liveOps);
  }

private:
  bool usersInInnermostLoop(Operation *alloc) {
    Channel *ch = findChannelForOp(alloc, *channels);
    if (!ch || ch->channelKind != getChannelKind()) {
      return false;
    }
    DenseSet<Operation *> users;
    (void)getAllAcutalUsersForChannel(ch, users, alloc);
    if (users.empty())
      return false;
    auto *first = *(users.begin());
    for (auto *user : users) {
      if (user->getBlock() != first->getBlock())
        return false;
    }
    auto parentLoop = first->getParentOfType<scf::ForOp>();
    if (!parentLoop)
      return false;
    return isInnermostLoop(parentLoop);
  }

  void getExplicitValueSize(Operation *op) {
    auto alloc = dyn_cast<ttg::LocalAllocOp>(op);
    if (!alloc || !alloc.isSharedMemoryAlloc())
      return;
    auto allocType = alloc.getType();
    int64_t numElems =
        ttg::getAllocationElems(allocType.getEncoding(), allocType.getShape(),
                                allocType.getAllocShape());
    if (auto padded = ttg::getPaddedEncoding(allocType.getEncoding()))
      numElems = padded.getPaddedSize({numElems});
    int64_t bytes = numElems * allocType.getElementTypeBitWidth() / 8;

    auto alignment = alloc.getAlignmentOrDefault();
    allocation->addBuffer<BufferT::BufferKind::Explicit>(alloc, bytes,
                                                         alignment);
  }

  void getValuesAndSizes() {
    operation->walk<WalkOrder::PreOrder>(
        [&](Operation *op) { getExplicitValueSize(op); });
  }

  void resolveExplicitBufferLiveness(
      function_ref<Interval<size_t>(Value value)> getLiveness) {
    for (auto valueBufferIter : allocation->valueBuffer) {
      auto value = valueBufferIter.first;
      // After #9314 a value can map to multiple buffers (partitioned tensors).
      for (auto *buffer : valueBufferIter.second) {
        bufferRange[buffer] = getLiveness(value);
        LLVM_DEBUG({
          llvm::dbgs() << "-- buffer " << buffer->id << "; value: ";
          value.dump();
        });
      }
    }
  }

  OperationListT livenessForSmemChannel(Value value) {
    Operation *alloc = value.getDefiningOp();
    Channel *ch = findChannelForAlloc(value, *channels);
    AllocChannel *TheCh = nullptr;
    if (ch && ch->channelKind == DataChannelKind::SMEMAlloc) {
      TheCh = static_cast<AllocChannel *>(ch);
    }
    std::vector<Operation *> liveOps;
    DenseSet<Operation *> users;
    (void)getAllAcutalUsersForChannel(TheCh, users, alloc);
    (void)updateLiveOpsAcrossScopes(users, liveOps);
    return liveOps;
  }

  void resolveLiveness() {
    buildOperationIdMap();

    Liveness liveness(operation);
    auto getValueLivenessRange = [&](Value value) {
      Operation *defOp = value.getDefiningOp();
      LLVM_DEBUG({
        llvm::dbgs() << "-- getValueLivenessRange \n";
        value.dump();
      });
      auto liveOperations = livenessForSmemChannel(value);

      if (liveOperations.empty()) {
        return Interval<size_t>(0, 0);
      }

      auto minId = std::numeric_limits<size_t>::max();
      auto maxId = std::numeric_limits<size_t>::min();
      llvm::for_each(liveOperations, [&](Operation *liveOp) {
        LLVM_DEBUG(llvm::dbgs()
                   << "---- liveOp " << operationId[liveOp] << "\n");
        if (defOp && isa<mlir::triton::gpu::WarpSpecializeOp>(defOp)) {
          minId = 0;
          maxId = operationId.size();
          return;
        }
        if (operationId[liveOp] < minId) {
          minId = operationId[liveOp];
        }
        if ((operationId[liveOp] + 1) > maxId) {
          maxId = operationId[liveOp] + 1;
        }
      });
      return Interval(minId, maxId);
    };

    resolveExplicitBufferLiveness(getValueLivenessRange);
  }

public:
  LogicalResult run(unsigned numBuffers) override {
    getValuesAndSizes();
    resolveLiveness();

    // Dump SMEM buffer liveness using pre-calculated intervals
    // Create public data structures from private bufferRange
    llvm::MapVector<Allocation::BufferId, std::pair<Interval<size_t>, size_t>>
        bufferInfo;
    DenseMap<Allocation::BufferId, Operation *> bufferOwners;
    for (auto &bufferIter : bufferRange) {
      auto *buffer = bufferIter.first;
      auto &interval = bufferIter.second;
      bufferInfo[buffer->id] = std::make_pair(interval, buffer->size);
      bufferOwners[buffer->id] = buffer->owner;
    }

    LLVM_DEBUG({
      llvm::dbgs() << "\n[MemoryPlanner] SMEM buffer liveness:\n";
      dumpSmemBufferLiveness(bufferInfo, bufferOwners, *channels, llvm::dbgs());
    });

    // Dump to file if TRITON_DUMP_WS_GRAPHS is set
    if (auto dumpDir = getGraphDumpDir()) {
      int id = graphDumpCounter++;
      std::string filename =
          *dumpDir + "/smem_liveness_" + std::to_string(id) + ".dot";
      std::ofstream ofs(filename);
      if (ofs.is_open()) {
        llvm::raw_os_ostream os(ofs);
        dumpSmemBufferLiveness(bufferInfo, bufferOwners, *channels, os);
        llvm::errs() << "Dumped SMEM liveness to: " << filename << "\n";
      }
    }

    unsigned bufferId = 0;
    int bufferIdInnermost = -1;

    DenseMap<int, Type> idTypes;
    for (auto bufferIter : bufferRange) {
      Operation *owner = bufferIter.first->owner;
      auto sAlloc = cast<ttg::LocalAllocOp>(owner);
      auto aType = sAlloc.getType();
      auto allocDescType = cast<triton::gpu::MemDescType>(aType);
      auto elemType = aType.getElementType();
      unsigned numD = 0;
      for (int shape : allocDescType.getShape()) {
        if (shape > 1)
          ++numD;
      }
      if (usersInInnermostLoop(owner) && numD >= 2) {
        if (bufferIdInnermost < 0) {
          bufferIdInnermost = bufferId;
          ++bufferId;
        }
        if (idTypes.count(bufferIdInnermost) == 0) {
          idTypes[bufferIdInnermost] = elemType;
        }
        if (idTypes[bufferIdInnermost] != elemType) {
          bufferIdInnermost = bufferId;
          idTypes[bufferIdInnermost] = elemType;
          ++bufferId;
        }
        owner->setAttr(
            "buffer.id",
            IntegerAttr::get(IntegerType::get(owner->getContext(), 32),
                             bufferIdInnermost));
        owner->setAttr(
            "buffer.copy",
            IntegerAttr::get(IntegerType::get(owner->getContext(), 32),
                             numBuffers));
      } else {
        if (idTypes.count(bufferId) == 0) {
          idTypes[bufferId] = elemType;
        }
        owner->setAttr(
            "buffer.id",
            IntegerAttr::get(IntegerType::get(owner->getContext(), 32),
                             bufferId));
        owner->setAttr(
            "buffer.copy",
            IntegerAttr::get(IntegerType::get(owner->getContext(), 32), 1));
        ++bufferId;
      }
    }

    // Enforce minimum buffer.copy >= number of entries sharing each
    // buffer.id. When buffers are shared (e.g. Data Partition) they
    // must be completely disjoin based on the barrier handling. Rather
    // than enforce/optimize that, we ensure we can store 1 of each
    // buffer.
    enforceMinBufferCopy();

    // Phase 2: Merge non-innermost-loop buffers with disjoint liveness
    // and shared data generation step (same original load op).
    // This handles epilogue buffers that come from splitting a single
    // tmem_load result into multiple sub-tiles stored to separate SMEM
    // buffers. Since they are used sequentially, their liveness is disjoint
    // and they can share the same buffer.id to save SMEM.
    //
    // Note: This doesn't yet provide the ability to increase the buffer count
    // in the epilogue.
    fuseEpilogueBuffers();

    lastBufferId = bufferId;
    return success();
  }

  /// Group non-innermost-loop buffers by their original load op and assign
  /// the same buffer.id to buffers within each group that have compatible
  /// types/sizes and pairwise disjoint liveness intervals.
  void enforceMinBufferCopy() {
    DenseMap<int, unsigned> idCounts;
    for (auto bufferIter : bufferRange) {
      Operation *owner = bufferIter.first->owner;
      if (auto id = owner->getAttrOfType<IntegerAttr>("buffer.id"))
        idCounts[id.getInt()]++;
    }
    for (auto bufferIter : bufferRange) {
      Operation *owner = bufferIter.first->owner;
      auto id = owner->getAttrOfType<IntegerAttr>("buffer.id");
      auto copy = owner->getAttrOfType<IntegerAttr>("buffer.copy");
      if (id && copy) {
        unsigned minCopy = idCounts[id.getInt()];
        if (static_cast<unsigned>(copy.getInt()) < minCopy) {
          owner->setAttr(
              "buffer.copy",
              IntegerAttr::get(IntegerType::get(owner->getContext(), 32),
                               minCopy));
        }
      }
    }
  }

  void fuseEpilogueBuffers() {
    DenseMap<Operation *, SmallVector<BufferT *>> loadGroups;
    for (auto &bufferIter : bufferRange) {
      BufferT *buffer = bufferIter.first;
      Operation *owner = buffer->owner;
      if (usersInInnermostLoop(owner))
        continue;
      Channel *ch = findChannelForOp(owner, *channels);
      Operation *origLoad = findOriginalLoadForChannel(ch);
      if (!origLoad)
        continue;
      loadGroups[origLoad].push_back(buffer);
    }

    for (auto &[origLoad, group] : loadGroups) {
      if (group.size() < 2)
        continue;

      SmallVector<Operation *> allocs;
      SmallVector<unsigned> sizes;
      for (auto *buf : group) {
        allocs.push_back(buf->owner);
        sizes.push_back(buf->size);
      }
      if (!allAllocsCompatible(allocs, sizes))
        continue;

      // Sort by liveness start for greedy interval packing.
      llvm::sort(group, [&](BufferT *a, BufferT *b) {
        return bufferRange[a].start() < bufferRange[b].start();
      });

      // Verify all liveness intervals are pairwise disjoint.
      bool disjoint = true;
      for (unsigned i = 0; i < group.size() && disjoint; ++i) {
        for (unsigned j = i + 1; j < group.size(); ++j) {
          if (bufferRange[group[i]].intersects(bufferRange[group[j]])) {
            disjoint = false;
            break;
          }
        }
      }
      if (!disjoint)
        continue;

      // All buffers share the first buffer's ID.
      auto firstId = group[0]->owner->getAttrOfType<IntegerAttr>("buffer.id");
      if (!firstId)
        continue;
      unsigned sharedId = firstId.getValue().getZExtValue();
      auto i32Type = IntegerType::get(group[0]->owner->getContext(), 32);
      for (unsigned i = 1; i < group.size(); ++i) {
        group[i]->owner->setAttr("buffer.id",
                                 IntegerAttr::get(i32Type, sharedId));
      }
      LDBG("Phase 2 (epilogue fusion): merged "
           << group.size() << " buffers into buffer.id=" << sharedId);
    }
  }

  void dumpBuffers() const {
    LDBG("Dump bufferRange: id size offset ---------");
    for (auto bufferIter : bufferRange) {
      llvm::dbgs() << "-- " << bufferIter.first->id << " "
                   << bufferIter.first->size << " " << bufferIter.first->offset;
      llvm::dbgs() << " interval " << bufferIter.second.start() << " "
                   << bufferIter.second.end() << "\n";
      bufferIter.first->owner->dump();
    }
  }

private:
  using BufferT = Allocation::BufferT;
  using BufferRangeMapT = llvm::MapVector<BufferT *, Interval<size_t>>;

  BufferRangeMapT bufferRange;
  unsigned lastBufferId;
};
} // namespace triton

//===----------------------------------------------------------------------===//
// New SMEM Allocation — WSBuffer-based approach (Phases 1–3)
//===----------------------------------------------------------------------===//

namespace {

/// Extract a human-readable name from an op's location.
/// Walks NameLoc, CallSiteLoc(NameLoc(...)), and FusedLoc chains.
/// Falls back to "file:line" from FileLineColLoc if no NameLoc is found.
static std::string getLocName(Operation *op) {
  if (!op)
    return "";
  // First try to find a NameLoc.
  auto walkName = [](Location loc, auto &self) -> std::string {
    if (auto nameLoc = dyn_cast<NameLoc>(loc))
      return nameLoc.getName().str();
    if (auto callSiteLoc = dyn_cast<CallSiteLoc>(loc))
      return self(callSiteLoc.getCallee(), self);
    if (auto fusedLoc = dyn_cast<FusedLoc>(loc))
      for (Location sub : fusedLoc.getLocations()) {
        auto s = self(sub, self);
        if (!s.empty())
          return s;
      }
    return "";
  };
  std::string name = walkName(op->getLoc(), walkName);
  if (!name.empty())
    return name;
  // Fallback: extract file:line from FileLineColLoc.
  auto walkFile = [](Location loc, auto &self) -> std::string {
    if (auto fileLoc = dyn_cast<FileLineColLoc>(loc)) {
      std::string filename = fileLoc.getFilename().str();
      size_t lastSlash = filename.rfind('/');
      if (lastSlash != std::string::npos)
        filename = filename.substr(lastSlash + 1);
      return filename + ":" + std::to_string(fileLoc.getLine());
    }
    if (auto callSiteLoc = dyn_cast<CallSiteLoc>(loc))
      return self(callSiteLoc.getCallee(), self);
    if (auto fusedLoc = dyn_cast<FusedLoc>(loc))
      for (Location sub : fusedLoc.getLocations()) {
        auto s = self(sub, self);
        if (!s.empty())
          return s;
      }
    return "";
  };
  return walkFile(op->getLoc(), walkFile);
}

/// Priority levels for SMEM multi-buffering candidates.
enum class WSBufferPriority {
  P0_ComputedMMAOperand = 0, // computed SMEM tile consumed by an MMA
  P1_InnermostTMA,           // innermost loop + TMA channel
  P2_InnermostNonTMA,        // innermost loop, non-TMA
  P3_InnerTMAStaging, // TMA staging buffer inside the innermost loop (e.g. dq)
  P4_OuterTMAStaging, // TMA staging buffer outside loops (e.g. dk, dv)
  P5_Other,           // outside loop / non-innermost (regular epilogue)
};

/// A wrapper around one ttg.local_alloc op for the new SMEM allocation.
struct WSBuffer {
  Operation *allocOp;
  unsigned sizeBytes;
  Interval<size_t> liveness;
  bool isInnermost;
  bool isTMA;
  bool isCrossStage;
  unsigned bufferId;
  unsigned numCopies;
  unsigned minCopies = 1; // Enforced correctness floor (cross-stage depth).
                          // numCopies must never drop below this.
  WSBufferPriority priority;
  bool isPinned = false; // Set by user annotation; skips heuristic phases.
  unsigned tmaStaging =
      0; // 0=normal, 1=TMA store staging, 2=TMA reduce staging
  bool isAllocated =
      false; // Has dedicated SMEM; false = reuses another buffer.
  int reuseTargetBufferId = -1; // bufferId of the reuse target, -1 = no reuse.
};

struct TMAStagingGroup {
  Value desc;
  Operation *origLoad = nullptr;
  int producerTask = -1;
  Block *producerBlock = nullptr;
  SmallVector<unsigned> indices;
};

static unsigned
getWSBufferUsageOrder(const WSBuffer &buf, SmallVector<Channel *> &channels,
                      const DenseMap<Operation *, unsigned> &opOrder) {
  if (Channel *ch = findChannelForOp(buf.allocOp, channels)) {
    if (Operation *producer = getLogicalProducerOp(ch)) {
      auto it = opOrder.find(producer);
      if (it != opOrder.end())
        return it->second;
    }
  }

  auto it = opOrder.find(buf.allocOp);
  if (it != opOrder.end())
    return it->second;

  return std::numeric_limits<unsigned>::max();
}

/// Parsed channel annotation from tt.autows JSON on an MMA op.
/// Two forms:
///   "opndA,smem,2,0"  → full pin: memType=smem, numCopies=2, bufferId=0.
///   "opndA,tmem,1,0,64" → full pin with an explicit TMEM column offset.
///   "opndA,smem"      → memtype-only: mark the operand's memory space
///   (consumed
///                       by PromoteLHSToTMem for opndA promotion) and let the
///                       memory planner decide copies/id/grouping. hasBufferPin
///                       is false and numCopies/bufferId are unset.
struct ChannelAnnotation {
  std::string operand;    // "opndA", "opndB", "opndD", or scaled-MMA scales
  std::string memType;    // "smem", "tmem"
  unsigned numCopies = 0; // valid only if hasBufferPin
  unsigned bufferId = 0;  // valid only if hasBufferPin
  std::optional<unsigned> bufferOffset; // optional TMEM column offset
  bool hasBufferPin = true; // false for memtype-only ("opndA,smem") annotations
};

static std::optional<unsigned> parseUnsignedAnnotationField(StringRef field) {
  unsigned value = 0;
  field = field.trim();
  if (field.empty() || field.getAsInteger(10, value))
    return std::nullopt;
  return value;
}

static std::optional<unsigned> getChannelAnnotationOperandIdx(StringRef name) {
  if (name == "opndA")
    return 0;
  if (name == "opndB")
    return 1;
  if (name == tt::kAutoWSOperandDTag)
    return 2;
  // In TCGen5MMAScaledOp, acc_dep is operand 3, so scales are operands 4/5.
  if (name == "opndAScale" || name == "opndA_scale")
    return 4;
  if (name == "opndBScale" || name == "opndB_scale")
    return 5;
  return std::nullopt;
}

/// Parse tt.autows channel annotations from all MMA ops in parentOp.
/// Returns a map from (mmaOp, operandIdx) → ChannelAnnotation, where
/// operandIdx is the actual MMA operand index: 0=opndA, 1=opndB, 2=opndD,
/// and for scaled MMA only 4=opndAScale, 5=opndBScale.
/// Detects and warns about conflicting annotations.
static std::map<std::pair<Operation *, unsigned>, ChannelAnnotation>
parseChannelAnnotations(Operation *parentOp) {
  std::map<std::pair<Operation *, unsigned>, ChannelAnnotation> result;
  // Track bufferId → (numCopies, sourceOp) for cross-MMA consistency checks.
  std::map<unsigned, std::pair<unsigned, Operation *>> bufferIdToInfo;

  parentOp->walk([&](Operation *op) {
    if (!op->hasAttr(tt::kAutoWSAnnotationAttrName))
      return;
    auto attr = op->getAttrOfType<StringAttr>(tt::kAutoWSAnnotationAttrName);
    if (!attr)
      return;
    auto parsed = llvm::json::parse(attr.getValue());
    if (!parsed) {
      llvm::consumeError(parsed.takeError());
      return;
    }
    auto *obj = parsed->getAsObject();
    if (!obj)
      return;
    auto *channelsArr = obj->getArray(tt::kAutoWSChannelsKey);
    if (!channelsArr)
      return;
    for (auto &elem : *channelsArr) {
      auto str = elem.getAsString();
      if (!str)
        continue;
      SmallVector<StringRef, 5> parts;
      StringRef(*str).split(parts, ',');
      // Three accepted forms: full pin "opnd,mem,copies,id" (4 fields),
      // full TMEM pin with column offset (5 fields), or memtype-only
      // "opnd,mem" (2 fields — planner decides copies/id).
      if (parts.size() != 5 && parts.size() != 4 && parts.size() != 2)
        continue;
      ChannelAnnotation ann;
      ann.operand = parts[0].str();
      ann.memType = parts[1].str();
      ann.hasBufferPin = (parts.size() >= 4);
      if (ann.hasBufferPin) {
        std::optional<unsigned> numCopies =
            parseUnsignedAnnotationField(parts[2]);
        std::optional<unsigned> bufferId =
            parseUnsignedAnnotationField(parts[3]);
        if (!numCopies || !bufferId) {
          LDBG("WARNING: invalid numeric field in channel annotation '" << *str
                                                                        << "'");
          continue;
        }
        ann.numCopies = *numCopies;
        ann.bufferId = *bufferId;
        if (parts.size() == 5) {
          ann.bufferOffset = parseUnsignedAnnotationField(parts[4]);
          if (!ann.bufferOffset) {
            LDBG("WARNING: invalid buffer offset in channel annotation '"
                 << *str << "'");
            continue;
          }
        }
      }

      // Validate operand name.
      auto opIdx = getChannelAnnotationOperandIdx(ann.operand);
      if (!opIdx) {
        LDBG("WARNING: invalid operand name '"
             << ann.operand << "' in channel annotation, skipping");
        continue;
      }
      // Validate memType.
      if (ann.memType != "smem" && ann.memType != "tmem") {
        LDBG("WARNING: invalid memType '"
             << ann.memType << "' in channel annotation, skipping");
        continue;
      }

      // Check for duplicate operand annotation on the same MMA.
      auto key = std::make_pair(op, *opIdx);
      auto dupIt = result.find(key);
      if (dupIt != result.end()) {
        auto &prev = dupIt->second;
        LDBG("WARNING: duplicate annotation for "
             << ann.operand << " on same MMA op — overwriting " << prev.memType
             << "," << prev.numCopies << "," << prev.bufferId << " with "
             << ann.memType << "," << ann.numCopies << "," << ann.bufferId);
      }

      // Check for same bufferId with conflicting numCopies across all MMA ops
      // (only for pinned annotations — memtype-only ones carry no bufferId).
      if (ann.hasBufferPin) {
        auto bufIt = bufferIdToInfo.find(ann.bufferId);
        if (bufIt != bufferIdToInfo.end()) {
          if (bufIt->second.first != ann.numCopies) {
            LDBG("WARNING: bufferId="
                 << ann.bufferId
                 << " has conflicting numCopies: " << bufIt->second.first
                 << " vs " << ann.numCopies << " — using max("
                 << bufIt->second.first << ", " << ann.numCopies << ")");
            unsigned maxCopies = std::max(bufIt->second.first, ann.numCopies);
            ann.numCopies = maxCopies;
            bufIt->second.first = maxCopies;
          }
        } else {
          bufferIdToInfo[ann.bufferId] = {ann.numCopies, op};
        }
      }

      // Check for operand D annotated as SMEM (always TMEM).
      if (StringRef(ann.operand) == tt::kAutoWSOperandDTag &&
          ann.memType != "tmem") {
        LDBG("WARNING: opndD must be tmem, got '" << ann.memType
                                                  << "' — correcting to tmem");
        ann.memType = "tmem";
      }

      result[key] = ann;
      LDBG("parseChannelAnnotations: MMA op has annotation: "
           << ann.operand << "," << ann.memType << "," << ann.numCopies << ","
           << ann.bufferId);
    }
  });
  return result;
}

/// Trace an MMA operand value back to its defining alloc op (local_alloc or
/// tmem_alloc), following through memdesc_trans, MemDescIndex, etc.
static Operation *traceBackToAlloc(Value v) {
  DenseSet<Value> visited;
  SmallVector<Value> worklist = {v};
  while (!worklist.empty()) {
    Value cur = worklist.pop_back_val();
    if (!visited.insert(cur).second)
      continue;
    Operation *defOp = cur.getDefiningOp();
    if (!defOp)
      continue;
    if (isa<ttg::LocalAllocOp>(defOp) || isa<ttng::TMEMAllocOp>(defOp))
      return defOp;
    // Follow through memdesc_trans, MemDescIndex, memdesc_reinterpret, etc.
    for (auto operand : defOp->getOperands())
      worklist.push_back(operand);
  }
  return nullptr;
}

/// Build a mapping from alloc ops → ChannelAnnotation using a top-down
/// approach: iterate over annotated MMA ops, trace each operand back to its
/// defining alloc op, and associate the annotation.
///
/// This is more robust than the old bottom-up approach (alloc → trace users →
/// find MMA) because it directly uses the MMA's operand accessors (getA(),
/// getB(), getD()) to identify which alloc feeds which operand.
///
/// Detects and warns about conflicting annotations:
///   - Duplicate allocOp mapping (same alloc gets annotations from multiple
///   MMAs)
///   - memType mismatch (SMEM alloc annotated as tmem, or vice versa)
static DenseMap<Operation *, ChannelAnnotation> buildAllocToAnnotationMap(
    SmallVector<Channel *> &channels,
    const std::map<std::pair<Operation *, unsigned>, ChannelAnnotation>
        &annotations) {
  DenseMap<Operation *, ChannelAnnotation> result;

  if (annotations.empty())
    return result;

  for (auto &[key, ann] : annotations) {
    // Memtype-only annotations ("opndA,smem") carry no buffer.id/copies to pin;
    // they only steer promotion (PromoteLHSToTMem). Leave the buffer to the
    // planner.
    if (!ann.hasBufferPin)
      continue;
    auto [mmaOp, opIdx] = key;
    auto mma = dyn_cast<ttng::MMAv5OpInterface>(mmaOp);
    if (!mma)
      continue;

    // Get the MMA operand value for this annotation.
    Value operandVal;
    if (opIdx == 0)
      operandVal = mma.getA();
    else if (opIdx == 1)
      operandVal = mma.getB();
    else if (opIdx == 2)
      operandVal = mma.getAccumulator();
    else if (auto scaledMma = dyn_cast<ttng::TCGen5MMAScaledOp>(mmaOp)) {
      if (opIdx == 4)
        operandVal = scaledMma.getAScale();
      else if (opIdx == 5)
        operandVal = scaledMma.getBScale();
    }
    if (!operandVal)
      continue;

    // Trace back to the defining alloc op.
    Operation *allocOp = traceBackToAlloc(operandVal);
    if (!allocOp) {
      LDBG("buildAllocToAnnotationMap: could not trace "
           << ann.operand << " back to alloc op, skipping");
      continue;
    }

    // Validate memType matches the actual alloc type.
    bool isSmemAlloc = isa<ttg::LocalAllocOp>(allocOp);
    bool isTmemAlloc = isa<ttng::TMEMAllocOp>(allocOp);
    if (isSmemAlloc && ann.memType != "smem") {
      LDBG("WARNING: SMEM alloc annotated with memType='"
           << ann.memType << "' — expected 'smem', skipping annotation for "
           << ann.operand);
      continue;
    }
    if (isTmemAlloc && ann.memType != "tmem") {
      LDBG("WARNING: TMEM alloc annotated with memType='"
           << ann.memType << "' — expected 'tmem', skipping annotation for "
           << ann.operand);
      continue;
    }

    // Check for duplicate allocOp mapping.
    auto dupIt = result.find(allocOp);
    if (dupIt != result.end()) {
      auto &prev = dupIt->second;
      if (prev.bufferId != ann.bufferId || prev.numCopies != ann.numCopies) {
        LDBG("WARNING: allocOp has conflicting annotations: "
             << prev.operand << "," << prev.memType << "," << prev.numCopies
             << "," << prev.bufferId << " vs " << ann.operand << ","
             << ann.memType << "," << ann.numCopies << "," << ann.bufferId
             << " — using earlier annotation");
      }
      continue;
    }

    result[allocOp] = ann;
    LDBG("buildAllocToAnnotationMap: " << ann.operand << "," << ann.memType
                                       << "," << ann.numCopies << ","
                                       << ann.bufferId);
  }
  return result;
}

/// Check if all users of a channel are in the same innermost loop and the
/// alloc type has at least 2 non-trivial dimensions.
static bool isInnermostSmemChannel(Operation *alloc,
                                   SmallVector<Channel *> &channels) {
  Channel *ch = findChannelForOp(alloc, channels);
  if (!ch || ch->channelKind != DataChannelKind::SMEMAlloc) {
    LDBG("isInnermostSmemChannel: alloc has no SMEMAlloc channel");
    LLVM_DEBUG(alloc->dump());
    return false;
  }
  DenseSet<Operation *> users;
  (void)getAllAcutalUsersForChannel(ch, users, alloc);
  if (users.empty()) {
    LDBG("isInnermostSmemChannel: no actual users");
    return false;
  }
  auto *first = *(users.begin());
  for (auto *user : users) {
    if (user->getBlock() != first->getBlock()) {
      LDBG("isInnermostSmemChannel: users in different blocks");
      return false;
    }
  }
  auto parentLoop = first->getParentOfType<scf::ForOp>();
  if (!parentLoop) {
    LDBG("isInnermostSmemChannel: user not in a loop");
    return false;
  }
  if (!isInnermostLoop(parentLoop)) {
    LDBG("isInnermostSmemChannel: user not in innermost loop");
    return false;
  }

  // Check that the alloc has a non-trivial shape (at least one dim > 1).
  auto sAlloc = cast<ttg::LocalAllocOp>(alloc);
  auto allocDescType = cast<ttg::MemDescType>(sAlloc.getType());
  unsigned numD = 0;
  for (int64_t shape : allocDescType.getShape()) {
    if (shape > 1)
      ++numD;
  }
  if (numD < 1) {
    LDBG("isInnermostSmemChannel: shape is scalar (need >= 1D), " << "shape=[");
    LLVM_DEBUG({
      for (int64_t s : allocDescType.getShape())
        llvm::dbgs() << s << " ";
      llvm::dbgs() << "] ";
      alloc->dump();
    });
  }
  return numD >= 1;
}

/// Whether every user of an SMEM channel sits in one top-level,
/// warp-specialized loop that has no inner loop, e.g. a persistent tile loop
/// whose K loop folded away.
static bool isInLoopWithoutInnerLoop(Operation *alloc,
                                     SmallVector<Channel *> &channels) {
  Channel *ch = findChannelForOp(alloc, channels);
  if (!ch)
    return false;
  DenseSet<Operation *> users;
  (void)getAllAcutalUsersForChannel(ch, users, alloc);
  scf::ForOp loop;
  for (Operation *user : users) {
    auto userLoop = user->getParentOfType<scf::ForOp>();
    if (!userLoop || (loop && userLoop != loop))
      return false;
    loop = userLoop;
  }
  if (!loop || loop->getParentOfType<scf::ForOp>() ||
      loop->getParentOfType<scf::WhileOp>() ||
      !loop->hasAttr(tt::kWarpSpecializeAttrName))
    return false;
  bool hasInnerLoop = false;
  loop->walk([&](LoopLikeOpInterface inner) {
    hasInnerLoop |= inner.getOperation() != loop.getOperation();
  });
  return !hasInnerLoop;
}

/// Check if a channel's producer is a TMA operation.
static bool isSmemTMAChannel(Operation *alloc,
                             SmallVector<Channel *> &channels) {
  Channel *ch = findChannelForOp(alloc, channels);
  if (!ch || ch->channelKind != DataChannelKind::SMEMAlloc)
    return false;
  auto *chAlloc = static_cast<AllocChannel *>(ch);
  Operation *srcOp = chAlloc->getSrcOp();
  if (!srcOp)
    return false;
  if (isa<ttng::AsyncTMACopyGlobalToLocalOp>(srcOp))
    return true;
  return isa<ttnvws::DescriptorLoadOp>(srcOp);
}

/// True for an SMEM channel holding a computed, descriptor-fed MMA operand.
/// Buffering it hides the computation and source loads at the narrow tile size.
static bool
isDescriptorFedComputedMMAOperandChannel(Operation *alloc,
                                         SmallVector<Channel *> &channels) {
  if (isSmemTMAChannel(alloc, channels))
    return false;
  Channel *ch = findChannelForOp(alloc, channels);
  if (!ch || ch->channelKind != DataChannelKind::SMEMAlloc)
    return false;
  DenseSet<Operation *> consumers;
  (void)getAllAcutalUsersForChannel(ch, consumers, alloc);
  if (!llvm::any_of(consumers, [](Operation *op) {
        return isa<ttng::MMAv5OpInterface>(op);
      }))
    return false;

  Operation *producer = ch->getSrcOp();
  if (!producer)
    return false;
  SmallVector<Value> worklist(producer->getOperands());
  DenseSet<Value> seen;
  while (!worklist.empty()) {
    Value value = worklist.pop_back_val();
    if (!seen.insert(value).second)
      continue;
    if (auto localLoad = value.getDefiningOp<ttg::LocalLoadOp>()) {
      if (Operation *sourceAlloc = localLoad.getSrc().getDefiningOp();
          sourceAlloc && isSmemTMAChannel(sourceAlloc, channels))
        return true;
    }
    if (Operation *def = value.getDefiningOp())
      llvm::append_range(worklist, def->getOperands());
  }
  return false;
}

/// Return the MMAs consuming a TMA-fed SMEM channel (the operand ring of a GEMM
/// main loop); empty if there are none.
static SmallVector<Operation *>
getTMAFedMMAOperandConsumers(Operation *alloc,
                             SmallVector<Channel *> &channels) {
  SmallVector<Operation *> mmas;
  if (!isSmemTMAChannel(alloc, channels))
    return mmas;
  Channel *ch = findChannelForOp(alloc, channels);
  if (!ch)
    return mmas;
  DenseSet<Operation *> consumers;
  (void)getAllAcutalUsersForChannel(ch, consumers, alloc);
  for (Operation *op : consumers)
    if (isa<ttng::MMAv5OpInterface>(op))
      mmas.push_back(op);
  return mmas;
}

/// Helper to read the loop.stage attribute from an op. Returns -1 if absent.
static int getLoopStage(Operation *op) {
  auto attr = op->getAttrOfType<IntegerAttr>(tt::kLoopStageAttrName);
  return attr ? attr.getValue().getSExtValue() : -1;
}

static unsigned getSmemCrossStageDepth(Operation *alloc,
                                       SmallVector<Channel *> &channels);

static int getLoopCluster(Operation *op) {
  auto attr = op->getAttrOfType<IntegerAttr>(tt::kLoopClusterAttrName);
  return attr ? attr.getValue().getSExtValue() : -1;
}

/// Check if a channel's actual consumers are in different loop.stage values.
/// This is derived from the computed cross-stage depth so depth and boolean
/// classification cannot drift.
static bool isSmemCrossStage(Operation *alloc,
                             SmallVector<Channel *> &channels) {
  return getSmemCrossStageDepth(alloc, channels) > 1;
}

/// Compute the cross-stage depth required for an SMEM buffer: the number of
/// pipeline stages its live range spans, i.e.
///   max(maxConsumerStage - minConsumerStage + 1, 1).
/// A genuine cross-stage buffer (consumers in >=2 distinct stages) yields >=2;
/// everything else yields 1. Only buffers updated inside the innermost loop
/// (srcOp has loop.stage) can be cross-stage, so a producer outside the loop
/// yields depth 1. Consumers without loop.stage do not contribute to the span:
/// an in-loop producer with only post-loop or otherwise un-staged consumers has
/// no in-loop consumer/release cycle that requires multiple live slots, so its
/// correctness depth is 1.
static unsigned getSmemCrossStageDepth(Operation *alloc,
                                       SmallVector<Channel *> &channels) {
  Channel *ch = findChannelForOp(alloc, channels);
  if (!ch || ch->channelKind != DataChannelKind::SMEMAlloc)
    return 1;

  Operation *srcOp = ch->getSrcOp();
  if (!srcOp || getLoopStage(srcOp) < 0)
    return 1;

  SmallVector<Operation *> dstOps;
  ch->getDstOps(dstOps);
  if (dstOps.empty()) {
    if (Operation *dst = ch->getDstOp())
      dstOps.push_back(dst);
  }

  int minStage = INT_MAX, maxStage = -1;
  for (Operation *dstOp : dstOps) {
    for (Operation *consumer : getActualConsumers(dstOp)) {
      int stage = getLoopStage(consumer);
      if (stage >= 0) {
        minStage = std::min(minStage, stage);
        maxStage = std::max(maxStage, stage);
      }
    }
  }
  if (maxStage < 0 || minStage == INT_MAX || maxStage == minStage)
    return 1;
  return static_cast<unsigned>(maxStage - minStage + 1);
}

/// Derive the minimum ring depth for which every statically visible consumer
/// releases generation g before the producer can reuse its slot. Stage span
/// proves the ordinary case. A data-partitioned MMAv5 loop with a single
/// accumulator generation deliberately overlaps all configured pipeline
/// generations, so its TMA operands require the full configured depth.
///
/// This is a schedule/topology proof only. In particular, modulo II and
/// latency estimates must not influence this correctness floor.
static unsigned getStaticSmemCopySafetyFloor(Operation *alloc,
                                             SmallVector<Channel *> &channels,
                                             unsigned configuredDepth) {
  unsigned floor = getSmemCrossStageDepth(alloc, channels);
  if (!isSmemTMAChannel(alloc, channels))
    return floor;

  Channel *ch = findChannelForOp(alloc, channels);
  if (!ch)
    return floor;
  DenseSet<Operation *> consumers;
  (void)getAllAcutalUsersForChannel(ch, consumers, alloc);
  for (Operation *consumer : consumers) {
    if (!isa<ttng::MMAv5OpInterface>(consumer))
      continue;
    for (Operation *parent = consumer->getParentOp(); parent;
         parent = parent->getParentOp()) {
      auto factor =
          parent->getAttrOfType<IntegerAttr>(tt::kDataPartitionFactorAttrName);
      if (factor && factor.getInt() > 1 &&
          parent->hasAttr(tt::kDisallowAccMultiBufferAttrName))
        return std::max(floor, configuredDepth);
    }
  }
  return floor;
}

/// Returns true if any actual consumer of the buffer is inside the pipelined
/// inner loop (has loop.stage). Such a buffer (e.g. an operand loaded once per
/// outer iteration and read every inner iteration) is live across the whole
/// inner loop, so aliasing its SMEM onto another buffer for reuse is unsafe.
/// TMA-staging buffers, in contrast, are written then stored then dead, so
/// they are NOT flagged by this and remain reuse-eligible.
static bool isSmemLiveAcrossInnerLoop(Operation *alloc,
                                      SmallVector<Channel *> &channels) {
  Channel *ch = findChannelForOp(alloc, channels);
  if (!ch || ch->channelKind != DataChannelKind::SMEMAlloc)
    return false;

  SmallVector<Operation *> dstOps;
  ch->getDstOps(dstOps);
  if (dstOps.empty()) {
    if (Operation *dst = ch->getDstOp())
      dstOps.push_back(dst);
  }
  for (Operation *dstOp : dstOps)
    for (Operation *consumer : getActualConsumers(dstOp))
      if (getLoopStage(consumer) >= 0)
        return true;
  return false;
}

/// Compute the byte size for a local_alloc op.
static unsigned getSmemAllocSizeBytes(ttg::LocalAllocOp alloc) {
  auto allocType = alloc.getType();
  int64_t numElems = ttg::getAllocationElems(
      allocType.getEncoding(), allocType.getShape(), allocType.getAllocShape());
  if (auto padded = ttg::getPaddedEncoding(allocType.getEncoding()))
    numElems = padded.getPaddedSize({numElems});
  return static_cast<unsigned>(numElems * allocType.getElementTypeBitWidth() /
                               8);
}

/// Copy i of a multi-buffered alloc starts at base + i * size. A TMA landing
/// buffer must start at its encoding's alignment (128 bytes, or the swizzle
/// period for a swizzled layout), so one whose size is not a multiple of that
/// (e.g. a 1-D bias tile of 32 bf16 = 64 bytes) must stay single-buffered:
/// every odd copy would fault with a misaligned address or land in the wrong
/// swizzle phase.
static bool isUnalignedTMALoadSlot(Operation *allocOp, unsigned sizeBytes,
                                   SmallVector<Channel *> &channels) {
  auto alloc = cast<ttg::LocalAllocOp>(allocOp);
  return sizeBytes % alloc.getAlignmentOrDefault() != 0 &&
         isSmemTMAChannel(allocOp, channels);
}

/// Compute total SMEM usage in bytes across all WSBuffers.
/// Buffers sharing the same buffer.id (reuse group) contribute
/// max(sizes) * copies instead of sum(sizes) * copies.
static unsigned computeTotalSmem(const SmallVector<WSBuffer> &wsBuffers) {
  DenseMap<unsigned, std::pair<unsigned, unsigned>>
      idInfo; // id -> (maxSize, copies)
  for (const auto &buf : wsBuffers) {
    if (!buf.isAllocated)
      continue;
    auto it = idInfo.find(buf.bufferId);
    if (it == idInfo.end()) {
      idInfo[buf.bufferId] = {buf.sizeBytes, buf.numCopies};
    } else {
      it->second.first = std::max(it->second.first, buf.sizeBytes);
      it->second.second = std::max(it->second.second, buf.numCopies);
    }
  }
  unsigned total = 0;
  for (auto &kv : idInfo)
    total += kv.second.first * kv.second.second;
  return total;
}

/// Group P5_Other WSBuffers by their original load op (or by compatible
/// type/size for TMA store staging buffers) and assign the same buffer.id
/// to buffers within each group.
static void fuseEpilogueWSBuffers(SmallVector<WSBuffer> &wsBuffers,
                                  SmallVector<Channel *> &channels) {
  DenseMap<Operation *, SmallVector<unsigned>> loadGroups;
  // TMA staging buffers: group per (descriptor, original load, producer block)
  // so dk slices
  // share one id, dv slices another, dq reduce slices a third, etc. The
  // original-load component (the source tmem_load / accumulator, reached via
  // findOriginalLoadForChannel — the same discriminator the loadGroups path
  // below uses) keeps the two data partitions of a data-partitioned epilogue
  // separate: both store to the SAME descriptor but trace back to different
  // accumulators, so they must NOT share one physical staging buffer (doing so
  // makes the two concurrent partitions alias one slot/barrier -> corrupt
  // output + deadlock). Hopper register accumulators cannot currently be traced
  // to a tmem_load, so fall back to the producer task instead of collapsing all
  // untraceable sources for a descriptor into one group. Same-task epilogue
  // subtiles still fuse, while different data partitions remain separate.
  SmallVector<TMAStagingGroup> tmaStagingGroups;
  for (unsigned i = 0; i < wsBuffers.size(); ++i) {
    auto &buf = wsBuffers[i];
    // TMA staging buffers: group per (descriptor, original load) regardless of
    // priority.
    if (buf.tmaStaging > 0) {
      Value desc;
      for (auto user : buf.allocOp->getUsers()) {
        if (auto storeOp = dyn_cast<ttng::AsyncTMACopyLocalToGlobalOp>(user)) {
          desc = storeOp.getDesc();
          break;
        }
        if (auto reduceOp = dyn_cast<ttng::AsyncTMAReduceOp>(user)) {
          desc = reduceOp.getDesc();
          break;
        }
      }
      if (desc) {
        Channel *channel = findChannelForOp(buf.allocOp, channels);
        Operation *origLoad = findOriginalLoadForChannel(channel);
        int producerTask = origLoad || !channel ? -1 : channel->relation.first;
        Operation *producer = channel ? channel->getSrcOp() : nullptr;
        Block *producerBlock = producer ? producer->getBlock() : nullptr;
        auto it = llvm::find_if(tmaStagingGroups, [&](const auto &group) {
          return group.desc == desc && group.origLoad == origLoad &&
                 group.producerTask == producerTask &&
                 group.producerBlock == producerBlock;
        });
        if (it == tmaStagingGroups.end()) {
          tmaStagingGroups.emplace_back();
          it = std::prev(tmaStagingGroups.end());
          it->desc = desc;
          it->origLoad = origLoad;
          it->producerTask = producerTask;
          it->producerBlock = producerBlock;
        }
        it->indices.push_back(i);
      }
      continue;
    }
    if (buf.priority != WSBufferPriority::P5_Other)
      continue;
    Channel *ch = findChannelForOp(buf.allocOp, channels);
    Operation *origLoad = findOriginalLoadForChannel(ch);
    if (!origLoad)
      continue;
    loadGroups[origLoad].push_back(i);
  }

  auto mergeGroup = [&](ArrayRef<unsigned> indices, const char *label) {
    if (indices.size() < 2)
      return;
    SmallVector<Operation *> allocs;
    SmallVector<unsigned> sizes;
    for (unsigned idx : indices) {
      allocs.push_back(wsBuffers[idx].allocOp);
      sizes.push_back(wsBuffers[idx].sizeBytes);
    }
    if (!allAllocsCompatible(allocs, sizes))
      return;
    unsigned sharedId = wsBuffers[indices[0]].bufferId;
    for (unsigned k = 1; k < indices.size(); ++k)
      wsBuffers[indices[k]].bufferId = sharedId;
    LDBG("Phase 3.5 (" << label << "): merged " << indices.size()
                       << " buffers into bufferId=" << sharedId);
  };

  for (auto &[origLoad, indices] : loadGroups)
    mergeGroup(indices, "epilogue fusion");

  for (auto &group : tmaStagingGroups)
    mergeGroup(group.indices,
               "TMA staging per-(descriptor,load-or-task,block) fusion");
}

/// Phase 3.7: Iterative copy increase for fused P5_Other groups.
/// Epilogue buffers merged in Phase 3.5 share a single bufferId but are
/// left at numCopies=1 by Phase 4. Increase copies uniformly for each
/// fused group while staying within the SMEM budget.
/// Phase 3.7: Iterative copy increase for fused groups eligible for epilogue-
/// style budget bumping. Inner-loop TMA staging is tried first (highest pay-
/// off per slot), then outer-loop TMA staging, then regular P5_Other groups.
// Optional cap on the fused TMA-staging pipeline depth, exposing staging copies
// as a search/autotune axis. TRITON_WS_STAGING_COPIES=K bounds Phase 3.7's bump
// target to min(numBuffers, K); the K|S divisibility and budget checks still
// apply, so a harness sweeping K over {1,2,4,...} explores only legal staging
// depths (the copy actually applied is the largest K|S-valid depth <= this cap
// that fits). 0/unset = no cap (current max-depth behavior).
static unsigned getStagingCopiesCap() {
  auto v = triton::tools::getStrEnv("TRITON_WS_STAGING_COPIES");
  if (v.empty())
    return 0;
  int n = std::atoi(v.c_str());
  return n < 1 ? 0u : static_cast<unsigned>(n);
}

// Optional copy target for TMA-reduce staging. Unlike the general
// staging cap, this may exceed the loop pipeline depth: the output reduction
// ring is drained by TMA store waits independently of the GEMM pipeline.
static unsigned getTmaReduceStagingCopies() {
  auto v = triton::tools::getStrEnv("TRITON_WS_TMA_REDUCE_STAGING_COPIES");
  if (v.empty())
    return 0;
  int n = std::atoi(v.c_str());
  return n < 1 ? 0u : static_cast<unsigned>(n);
}

static void increaseFusedEpilogueCopies(SmallVector<WSBuffer> &wsBuffers,
                                        SmallVector<Channel *> &channels,
                                        triton::FuncOp funcOp,
                                        unsigned numBuffers,
                                        unsigned smemBudget,
                                        unsigned outerSmemBudget) {
  // Staging-depth search axis: cap the bump target (K|S/budget still enforced).
  if (unsigned cap = getStagingCopiesCap())
    numBuffers = std::min(numBuffers, cap);
  unsigned tmaReduceNumBuffers = numBuffers;
  if (unsigned copies = getTmaReduceStagingCopies())
    tmaReduceNumBuffers = copies;
  // Eligible priority tiers, in the order Phase 3.7 should try to bump them.
  static const WSBufferPriority kPhase45Order[] = {
      WSBufferPriority::P3_InnerTMAStaging, // dq \u2014 highest payoff per slot
      WSBufferPriority::P4_OuterTMAStaging, // dk / dv
      WSBufferPriority::P5_Other,           // regular epilogue / non-innermost
  };
  auto isEligible = [&](WSBufferPriority p) {
    for (auto q : kPhase45Order)
      if (p == q)
        return true;
    return false;
  };
  bool twoCTAs = false;
  if (auto module = funcOp->getParentOfType<ModuleOp>())
    if (auto attr = module->getAttrOfType<BoolAttr>("ttng.two-ctas"))
      twoCTAs = attr.getValue();

  LDBG("Phase 3.7: enter \u2014 numBuffers="
       << numBuffers << " smemBudget=" << smemBudget
       << " totalBuffers=" << wsBuffers.size()
       << " currentTotalSmem=" << computeTotalSmem(wsBuffers));

  // Collect eligible groups by bufferId and remember each group's priority.
  DenseMap<unsigned, SmallVector<unsigned>> epilogueGroups;
  DenseMap<unsigned, WSBufferPriority> groupPriority;
  unsigned skippedPinned = 0, skippedPriority = 0;
  for (unsigned i = 0; i < wsBuffers.size(); ++i) {
    auto &buf = wsBuffers[i];
    if (buf.isPinned) {
      ++skippedPinned;
      LDBG("Phase 3.7: skip WSBuffer["
           << i << "] bufferId=" << buf.bufferId << " \u2014 isPinned (copies="
           << buf.numCopies << ", tmaStaging=" << buf.tmaStaging << ")");
      continue;
    }
    if (!isEligible(buf.priority)) {
      ++skippedPriority;
      LDBG("Phase 3.7: skip WSBuffer["
           << i << "] bufferId=" << buf.bufferId << " \u2014 priority="
           << static_cast<int>(buf.priority) << " (not eligible)"
           << " copies=" << buf.numCopies << " tmaStaging=" << buf.tmaStaging);
      continue;
    }
    epilogueGroups[buf.bufferId].push_back(i);
    groupPriority[buf.bufferId] = buf.priority;
  }

  LDBG("Phase 3.7: collected "
       << epilogueGroups.size() << " eligible groups (skippedPinned="
       << skippedPinned << " skippedPriority=" << skippedPriority << ")");

  // Walk tiers in priority order, and within each tier sort by bufferId for
  // determinism (DenseMap iteration is otherwise non-deterministic).
  for (auto pri : kPhase45Order) {
    SmallVector<unsigned> ids;
    for (auto &kv : epilogueGroups)
      if (groupPriority.lookup(kv.first) == pri)
        ids.push_back(kv.first);
    llvm::sort(ids);
    LDBG("Phase 3.7: tier=P" << static_cast<int>(pri)
                             << " groups=" << ids.size());

    for (unsigned bufferId : ids) {
      auto &indices = epilogueGroups[bufferId];
      // Ordinary 2CTA TMA stores have one completion phase per paired-CTA
      // tile, not one cluster-aware phase per circular staging slot. Restrict
      // every such group, including a single-subtile group, to one copy.
      if (twoCTAs && wsBuffers[indices.front()].tmaStaging == 1) {
        unsigned requiredCopies = 1;
        for (unsigned idx : indices) {
          requiredCopies = std::max(requiredCopies, wsBuffers[idx].numCopies);
          requiredCopies = std::max(requiredCopies, wsBuffers[idx].minCopies);
        }
        if (requiredCopies > 1) {
          funcOp->setAttr("ttg.ws_memory_plan_invalid",
                          UnitAttr::get(funcOp.getContext()));
          funcOp.emitError()
              << "2CTA ordinary TMA output staging requires one copy; "
              << "the correctness floor requires " << requiredCopies;
          return;
        }
        LDBG("Phase 3.7:   bufferId="
             << bufferId
             << " kept at one copy for 2CTA ordinary output staging");
        continue;
      }
      if (indices.size() < 2) {
        LDBG("Phase 3.7: bufferId=" << bufferId << " \u2014 only "
                                    << indices.size()
                                    << " buffer(s) in group, skipping");
        continue;
      }

      // A fully reused group has no independently allocated footprint in
      // computeTotalSmem, so increasing its copy count appears free. Track
      // whether it is reused so each candidate depth can also be checked
      // against the physical capacity of its Phase 3.6 host.
      bool fullyReused = llvm::none_of(
          indices, [&](unsigned idx) { return wsBuffers[idx].isAllocated; });
      auto reusedGroupFitsHosts = [&](unsigned copies) {
        if (!fullyReused)
          return true;
        for (unsigned idx : indices) {
          const auto &buf = wsBuffers[idx];
          unsigned hostBytes = 0;
          for (const auto &host : wsBuffers) {
            if (!host.isAllocated || host.bufferId != buf.reuseTargetBufferId)
              continue;
            hostBytes = std::max(hostBytes, host.sizeBytes * host.numCopies);
          }
          if (hostBytes < buf.sizeBytes * copies)
            return false;
        }
        return true;
      };

      unsigned currentCopies = wsBuffers[indices[0]].numCopies;
      unsigned firstSize = wsBuffers[indices[0]].sizeBytes;
      unsigned firstTmaStaging = wsBuffers[indices[0]].tmaStaging;
      unsigned targetNumBuffers =
          firstTmaStaging == 2 ? tmaReduceNumBuffers : numBuffers;

      // Defensive K | S cap for same-partition (wait_group-drained) TMA
      // staging. Such staging rotates S = indices.size() subtiles through K =
      // numCopies slots of one circular buffer, drained by a fixed
      // in-flight-count TMA store-wait (cp.async.bulk.wait_group K-1).
      // Correctness requires same-slot stores to be exactly K apart in issue
      // order, i.e. K | S; a non-dividing K makes a store clobber a slot before
      // it drains (T277224987). Cross- partition staging (producer task !=
      // consumer task, e.g. FA-fwd desc_o) uses a continuous-accumCnt
      // producer/consumer mbarrier rotation (getStaggeredAccumCnt) that
      // tolerates any K, so it is exempt.
      unsigned subtileCount = indices.size();
      bool sameTaskStaging = false;
      if (firstTmaStaging > 0) {
        if (Channel *ch =
                findChannelForOp(wsBuffers[indices[0]].allocOp, channels)) {
          Operation *prodOp = ch->getSrcOp();
          Operation *consOp = ch->getDstOp();
          if (prodOp && consOp)
            sameTaskStaging =
                (getAsyncTaskIds(prodOp) == getAsyncTaskIds(consOp));
        }
      }

      // Respect the enforced cross-stage floor from Phase 2 (the real stage
      // span via WSBuffer::minCopies, not a hardcoded 2). Phase 3.7 copy
      // bumps must never undercut this floor.
      unsigned minCopies = currentCopies;
      bool anyCrossStage = false;
      for (unsigned idx : indices) {
        if (wsBuffers[idx].isCrossStage)
          anyCrossStage = true;
        minCopies = std::max(minCopies, wsBuffers[idx].minCopies);
      }
      if (minCopies > currentCopies)
        currentCopies = minCopies;

      LDBG("Phase 3.7:   bufferId="
           << bufferId << " priority=P" << static_cast<int>(pri)
           << " groupSize=" << indices.size() << " perAllocSize=" << firstSize
           << " tmaStaging=" << firstTmaStaging << " currentCopies="
           << currentCopies << " anyCrossStage=" << anyCrossStage
           << " \u2014 will try bumping to numBuffers=" << targetNumBuffers);

      if (currentCopies >= targetNumBuffers) {
        LDBG("Phase 3.7:   bufferId="
             << bufferId << " currentCopies=" << currentCopies
             << " already >= numBuffers=" << targetNumBuffers
             << " \u2014 no room to bump");
        continue;
      }

      // The cross-stage floor is a hard correctness floor; if it already
      // violates K | S for a wait_group ring there is nothing Phase 3.7 can do
      // (it must not drop below the floor) — warn so the condition is visible.
      if (sameTaskStaging && currentCopies > 1 &&
          (subtileCount % currentCopies != 0))
        LDBG("Phase 3.7: WARNING bufferId="
             << bufferId << " floor copies=" << currentCopies
             << " does not divide subtileCount=" << subtileCount
             << " — wait_group rotation may be unsafe");

      unsigned tryCopies = currentCopies + 1;
      while (tryCopies <= targetNumBuffers) {
        if (!reusedGroupFitsHosts(tryCopies)) {
          LDBG("Phase 3.7:     bufferId="
               << bufferId << " copies=" << tryCopies
               << " exceeds reuse-host capacity — kept at copies="
               << currentCopies);
          break;
        }
        // For same-partition (wait_group-drained) staging, only depths that
        // divide the subtile count keep the fixed-count rotation correct
        // (K | S); skip the rest. Cross-partition staging is unconstrained.
        if (sameTaskStaging && (subtileCount % tryCopies != 0)) {
          LDBG("Phase 3.7:     bufferId="
               << bufferId << " skip copies=" << tryCopies
               << " (does not divide subtileCount=" << subtileCount
               << " for same-task wait_group staging)");
          tryCopies++;
          continue;
        }
        SmallVector<unsigned> saved;
        for (unsigned idx : indices)
          saved.push_back(wsBuffers[idx].numCopies);

        for (unsigned idx : indices)
          wsBuffers[idx].numCopies = tryCopies;

        unsigned totalSmem = computeTotalSmem(wsBuffers);
        unsigned tierBudget = pri == WSBufferPriority::P3_InnerTMAStaging
                                  ? smemBudget
                                  : outerSmemBudget;
        if (totalSmem <= tierBudget) {
          LDBG("Phase 3.7:     bufferId=" << bufferId << " copies=" << tryCopies
                                          << " totalSmem=" << totalSmem
                                          << " \u2264 " << tierBudget
                                          << " \u2014 kept");
          tryCopies++;
        } else {
          for (unsigned k = 0; k < indices.size(); ++k)
            wsBuffers[indices[k]].numCopies = saved[k];
          LDBG("Phase 3.7:     bufferId="
               << bufferId << " copies=" << tryCopies
               << " totalSmem=" << totalSmem << " > " << tierBudget
               << " \u2014 budget exhausted, reverted to copies=" << saved[0]);
          break;
        }
      }

      LDBG("Phase 3.7:   bufferId=" << bufferId << " final copies="
                                    << wsBuffers[indices[0]].numCopies);
    }
  }

  LDBG("Phase 3.7: exit \u2014 finalTotalSmem=" << computeTotalSmem(wsBuffers));
}

/// Get the maximum linearized order among a buffer's consumers via its channel.
/// Linearized order = stage * numClusters + cluster, providing finer-grained
/// ordering than stage alone.
///
/// To distinguish consumers within the same (stage, cluster), we track the
/// latest program position (isBeforeInBlock) as a tiebreaker. When comparing
/// two buffers with the same linearized order, the one whose last consumer
/// appears later in program order is considered "later" (higher order).
///
/// Returns -1 if the buffer has no channel or consumers have no loop.stage.
///
/// The returned order encodes both the linearized order and within-block
/// position. We use a pair-based comparison in findReuseCandidate instead.
struct ConsumerOrder {
  int linearOrder = -1;
  Operation *lastOp =
      nullptr; // latest consumer in program order at linearOrder
};

static ConsumerOrder getLastConsumerOrderDetailed(
    const WSBuffer &buf, SmallVector<Channel *> &channels, int numClusters) {
  Channel *ch = findChannelForOp(buf.allocOp, channels);
  if (!ch) {
    LDBG("  getLastConsumerOrder: bufferId=" << buf.bufferId
                                             << " — no channel found");
    return {};
  }

  SmallVector<Operation *> dstOps;
  ch->getDstOps(dstOps);
  if (dstOps.empty()) {
    if (Operation *dst = ch->getDstOp())
      dstOps.push_back(dst);
  }
  LDBG("  getLastConsumerOrder: bufferId=" << buf.bufferId
                                           << " numDstOps=" << dstOps.size()
                                           << " numClusters=" << numClusters);

  ConsumerOrder result;
  for (Operation *dstOp : dstOps) {
    auto consumers = getActualConsumers(dstOp);
    for (auto *consumer : consumers) {
      int stage = getLoopStage(consumer);
      int cluster = getLoopCluster(consumer);
      if (stage >= 0) {
        int order = stage * numClusters + std::max(cluster, 0);
        LDBG("    consumer: stage=" << stage << " cluster=" << cluster
                                    << " order=" << order << " ");
        LLVM_DEBUG(consumer->dump());
        if (order > result.linearOrder) {
          result.linearOrder = order;
          result.lastOp = consumer;
        } else if (order == result.linearOrder && result.lastOp &&
                   consumer->getBlock() == result.lastOp->getBlock() &&
                   result.lastOp->isBeforeInBlock(consumer)) {
          // Same (stage, cluster) but later in program order.
          result.lastOp = consumer;
        }
      } else {
        LDBG("    consumer: no loop.stage ");
        LLVM_DEBUG(consumer->dump());
      }
    }
  }
  LDBG("  getLastConsumerOrder: bufferId=" << buf.bufferId << " maxOrder="
                                           << result.linearOrder);
  return result;
}

/// Wrapper that returns just the int order for backward compatibility.
static int getLastConsumerOrder(const WSBuffer &buf,
                                SmallVector<Channel *> &channels,
                                int numClusters) {
  return getLastConsumerOrderDetailed(buf, channels, numClusters).linearOrder;
}

/// Phase 3.6 reuse is realized later (mergeStagingReuseIntoHost) by viewing a
/// single backing alloc through one memdesc_reinterpret per alias, which is
/// only sound when the candidate and target share an identical SMEM encoding,
/// memory space, and element type (mirrors areEncodingsCompatibleForReuse in
/// WSCodePartition.cpp). Marking an encoding-incompatible reuse here would let
/// computeTotalSmem exclude the candidate (it looks reused) while realization
/// silently drops it and emits the buffer standalone — under-counting the real
/// footprint and surfacing as an OutOfResources at codegen (T277224987, e.g. a
/// 128x32 swizzle=64 dk/dv store-staging vs a 128x128 swizzle=128 operand).
static bool areReuseEncodingsCompatible(const WSBuffer &candidate,
                                        const WSBuffer &target) {
  auto candAlloc = dyn_cast_or_null<ttg::LocalAllocOp>(candidate.allocOp);
  auto tgtAlloc = dyn_cast_or_null<ttg::LocalAllocOp>(target.allocOp);
  if (!candAlloc || !tgtAlloc)
    return true; // non-SMEM allocs: leave existing behavior unchanged
  auto candTy = candAlloc.getType();
  auto tgtTy = tgtAlloc.getType();
  return candTy.getEncoding() == tgtTy.getEncoding() &&
         candTy.getMemorySpace() == tgtTy.getMemorySpace() &&
         candTy.getElementType() == tgtTy.getElementType();
}

static bool isDataDependent(Operation *srcOp, Operation *dstOp) {
  return dependsThroughMemory(srcOp, dstOp);
}

static bool isOrderedDescriptorReuseTarget(const WSBuffer &candidate,
                                           const WSBuffer &target,
                                           SmallVector<Channel *> &channels) {
  if (candidate.tmaStaging == 0)
    return false;

  Channel *targetChannel = findChannelForOp(target.allocOp, channels);
  Channel *candidateChannel = findChannelForOp(candidate.allocOp, channels);
  if (!targetChannel || !candidateChannel ||
      !isa<tt::DescriptorLoadOp, ttnvws::DescriptorLoadOp>(
          targetChannel->getSrcOp()))
    return false;

  Operation *candidateProducer = getLogicalProducerOp(candidateChannel);
  if (!candidateProducer)
    return false;

  SmallVector<Operation *> targetConsumers;
  targetChannel->getDstOps(targetConsumers);
  if (targetConsumers.empty()) {
    if (Operation *consumer = targetChannel->getDstOp())
      targetConsumers.push_back(consumer);
  }
  // Every reader must precede the staging write, not just one of them.
  bool sawConsumer = false;
  for (Operation *consumer : targetConsumers) {
    for (Operation *actualConsumer : getActualConsumers(consumer)) {
      if (!isDataDependent(actualConsumer, candidateProducer))
        return false;
      sawConsumer = true;
    }
  }
  return sawConsumer;
}

/// Whether TMA store staging in a loop without an inner loop may alias
/// \p target. Only data flow orders the staging write after the target's last
/// read in the same iteration, so the target must be loaded in that loop and
/// every reader of it must feed the staging (operand -> MMA -> accumulator ->
/// staging); the other data partition's MMA, for one, does not. Across tiles,
/// code partitioning orders the reuse with one WAR token that the load task
/// acquires before a tile's loads and the drained-store task releases after
/// its stores. In a software-pipelined loop that deadlocks if another task
/// waits on a different task's data at a stage below its last one (e.g. an
/// epilogue reading a TMA-loaded bias a stage ahead of its stores), so refuse
/// that here, before this plan spends the freed SMEM.
static bool
canStagingReuseInLoopWithoutInnerLoop(const WSBuffer &candidate,
                                      const WSBuffer &target,
                                      SmallVector<Channel *> &channels) {
  Channel *targetChannel = findChannelForOp(target.allocOp, channels);
  Channel *candidateChannel = findChannelForOp(candidate.allocOp, channels);
  if (!targetChannel || !candidateChannel ||
      !isa<tt::DescriptorLoadOp, ttnvws::DescriptorLoadOp>(
          targetChannel->getSrcOp()))
    return false;
  Operation *candidateProducer = getLogicalProducerOp(candidateChannel);
  if (!candidateProducer)
    return false;
  auto loop = candidateProducer->getParentOfType<scf::ForOp>();
  if (!loop || targetChannel->getSrcOp()->getParentOfType<scf::ForOp>() != loop)
    return false;

  auto readersOf = [](Channel *ch) {
    // getDstOps asserts on operand-D TMEM channels, which have one consumer.
    SmallVector<Operation *> dstOps;
    if (ch->channelKind == DataChannelKind::SMEMAlloc)
      ch->getDstOps(dstOps);
    if (dstOps.empty() && ch->getDstOp())
      dstOps.push_back(ch->getDstOp());
    return dstOps;
  };
  bool anyReader = false;
  for (Operation *consumer : readersOf(targetChannel)) {
    for (Operation *actualConsumer : getActualConsumers(consumer)) {
      if (!isDataDependent(actualConsumer, candidateProducer))
        return false;
      anyReader = true;
    }
  }

  // One token covers all the loop's staging, so one task must drain every
  // TMA store in the loop (not, e.g., one per data partition).
  auto loadTasks = getAsyncTaskIds(targetChannel->getSrcOp());
  SmallVector<AsyncTaskId> storeTasks;
  loop->walk([&](ttng::AsyncTMACopyLocalToGlobalOp store) {
    llvm::append_range(storeTasks, getAsyncTaskIds(store));
  });
  if (!anyReader || loadTasks.size() != 1 || storeTasks.empty() ||
      !llvm::all_equal(storeTasks) || storeTasks.front() == loadTasks.front())
    return false;
  if (!loop->hasAttr(tt::kScheduledMaxStageAttrName))
    return true;

  // The acquire takes the load task's stage, so that task must not be skewed
  // itself: a later-stage load would be for an older tile and come after the
  // next tile's acquire, which waits for that older tile's release.
  Block *body = loop.getBody();
  DenseMap<AsyncTaskId, int> maxStage;
  int minLoadStage = INT_MAX;
  for (Operation &op : body->without_terminator()) {
    int stage = getLoopStage(&op);
    if (stage < 0)
      continue;
    for (AsyncTaskId task : getAsyncTaskIds(&op)) {
      maxStage[task] = std::max(maxStage.lookup(task), stage);
      if (task == loadTasks.front())
        minLoadStage = std::min(minLoadStage, stage);
    }
  }
  if (minLoadStage != maxStage.lookup(loadTasks.front()))
    return false;
  for (Channel *ch : channels) {
    if (!ch->getSrcOp())
      continue;
    auto srcTasks = getAsyncTaskIds(ch->getSrcOp());
    for (Operation *dst : readersOf(ch)) {
      // A nested reader runs at the stage of its top-level ancestor.
      Operation *top = body->findAncestorOpInBlock(*dst);
      if (!top)
        continue;
      for (AsyncTaskId task : getAsyncTaskIds(dst))
        if (task != loadTasks.front() && !llvm::is_contained(srcTasks, task) &&
            getLoopStage(top) < maxStage.lookup(task))
          return false;
    }
  }
  return true;
}

/// Find an allocated buffer that a non-innermost candidate can reuse.
/// The candidate must NOT be innermost (partition-unaware liveness is
/// inaccurate within the inner loop). Can scan allocated innermost buffers
/// as reuse targets — later passes insert synchronization as needed.
///
/// claimedTargets maps target bufferId → claiming candidate bufferId.
/// A target already claimed by a different bufferId is skipped to prevent
/// co-live epilogue buffers (e.g., dK and dV staging) from aliasing.
/// Returns null if no suitable target found.
static WSBuffer *
findReuseCandidate(WSBuffer &candidate, SmallVector<WSBuffer> &wsBuffers,
                   SmallVector<Channel *> &channels, int numClusters,
                   DenseMap<unsigned, unsigned> &claimedTargets) {
  // Innermost buffers cannot be reuse candidates — they're live during
  // the inner loop and would conflict with the reuse target.
  if (candidate.isInnermost) {
    LDBG("  findReuseCandidate: candidate bufferId="
         << candidate.bufferId << " is innermost — skipping");
    return nullptr;
  }

  bool inLoopWithoutInnerLoop =
      candidate.tmaStaging == 1 &&
      isInLoopWithoutInnerLoop(candidate.allocOp, channels);

  WSBuffer *best = nullptr;
  ConsumerOrder bestOrder;
  bestOrder.linearOrder = INT_MAX;

  for (auto &buf : wsBuffers) {
    if (&buf == &candidate) {
      LDBG("  findReuseCandidate: target bufferId="
           << buf.bufferId << " is the candidate itself — skip");
      continue;
    }
    if (!buf.isAllocated) {
      LDBG("  findReuseCandidate: target bufferId=" << buf.bufferId
                                                    << " not allocated — skip");
      continue;
    }
    if (buf.sizeBytes * buf.numCopies < candidate.sizeBytes) {
      LDBG("  findReuseCandidate: target bufferId="
           << buf.bufferId << " too small (" << buf.sizeBytes << "*"
           << buf.numCopies << "=" << buf.sizeBytes * buf.numCopies << " < "
           << candidate.sizeBytes << ") — skip");
      continue;
    }

    // Reuse must be realizable: the candidate and target SMEM encodings must
    // match, or mergeStagingReuseIntoHost will drop the reuse and emit the
    // candidate standalone, leaving computeTotalSmem under-counting
    // (T277224987).
    if (!areReuseEncodingsCompatible(candidate, buf)) {
      LDBG("  findReuseCandidate: target bufferId="
           << buf.bufferId
           << " encoding/elem-type incompatible with candidate bufferId="
           << candidate.bufferId << " — skip");
      continue;
    }

    // Landing on a host that stays live across the inner loop is restricted to
    // TMA staging reusing a descriptor-loaded operand. Step 7.5 protects this
    // producer/consumer pattern across persistent-loop iterations. It does not
    // make arbitrary inner-loop scratch safe to reuse; for example, dV staging
    // must not overwrite dS while later dK/dQ MMAs still read it.
    Channel *targetChannel = findChannelForOp(buf.allocOp, channels);
    bool isDescriptorOperand =
        targetChannel && isa<tt::DescriptorLoadOp, ttnvws::DescriptorLoadOp>(
                             targetChannel->getSrcOp());
    if ((buf.isInnermost || isSmemLiveAcrossInnerLoop(buf.allocOp, channels)) &&
        (candidate.tmaStaging == 0 || !isDescriptorOperand)) {
      LDBG("  findReuseCandidate: target bufferId="
           << buf.bufferId
           << " is live across the inner loop but is not a descriptor operand "
              "eligible for TMA-staging reuse by candidate bufferId="
           << candidate.bufferId << " — skip");
      continue;
    }

    // Skip targets already claimed by a different buffer group to prevent
    // co-live epilogue buffers from aliasing the same SMEM.
    auto it = claimedTargets.find(buf.bufferId);
    if (it != claimedTargets.end() && it->second != candidate.bufferId) {
      LDBG("  findReuseCandidate: target bufferId="
           << buf.bufferId << " already claimed by bufferId=" << it->second
           << " (candidate=" << candidate.bufferId << ") — skip");
      continue;
    }

    if (inLoopWithoutInnerLoop &&
        !canStagingReuseInLoopWithoutInnerLoop(candidate, buf, channels)) {
      LDBG("  findReuseCandidate: target bufferId="
           << buf.bufferId << " cannot be ordered with candidate bufferId="
           << candidate.bufferId << " in a loop without an inner loop — skip");
      continue;
    }

    auto order = getLastConsumerOrderDetailed(buf, channels, numClusters);
    int effectiveOrder = order.linearOrder;
    if (effectiveOrder < 0) {
      if (!isOrderedDescriptorReuseTarget(candidate, buf, channels))
        effectiveOrder = INT_MAX;
      else
        // Sort a dependency-ordered, unstaged descriptor target after every
        // target with an explicit pipeline order, but keep it selectable.
        effectiveOrder = INT_MAX - 1;
    }
    LDBG("  findReuseCandidate: target bufferId="
         << buf.bufferId << " size=" << buf.sizeBytes << "*" << buf.numCopies
         << " lastConsumerOrder=" << order.linearOrder
         << " innermost=" << buf.isInnermost);

    // Pick the target with the lowest order (earliest last consumer).
    // Tiebreak: within the same linearOrder, prefer the target whose last
    // consumer appears earlier in program order (its SMEM is free sooner).
    // Seed an unknown-order search only for TMA store staging.  Its consumers
    // are outside the pipelined inner loop and therefore intentionally have no
    // loop.stage; the code partitioner supplies the cross-tile WAR edge needed
    // by allocation.reuseTarget.  Ordinary buffers still require a known
    // order: allowing them through this fallback can create unsynchronized
    // reuse chains and make the planner under-count their physical storage.
    bool isBetter = best == nullptr &&
                    (effectiveOrder != INT_MAX || candidate.tmaStaging != 0);
    if (!isBetter && effectiveOrder < bestOrder.linearOrder) {
      isBetter = true;
    } else if (!isBetter && effectiveOrder == bestOrder.linearOrder &&
               bestOrder.linearOrder != INT_MAX && order.lastOp &&
               bestOrder.lastOp &&
               order.lastOp->getBlock() == bestOrder.lastOp->getBlock() &&
               bestOrder.lastOp->isBeforeInBlock(order.lastOp) == false &&
               order.lastOp->isBeforeInBlock(bestOrder.lastOp)) {
      // order.lastOp is before bestOrder.lastOp → order finishes earlier
      isBetter = true;
    }

    if (isBetter) {
      best = &buf;
      bestOrder = {effectiveOrder, order.lastOp};
    }
  }
  if (best) {
    LDBG("  findReuseCandidate: best target bufferId="
         << best->bufferId << " order=" << bestOrder.linearOrder);
    claimedTargets[best->bufferId] = candidate.bufferId;
  }
  return best;
}

/// Give back copy-safety floor depth until the plan fits `smemBudget`.
///
/// The static copy-safety floor (getStaticSmemCopySafetyFloor) is a schedule
/// proof, not a hardware constraint like the cross-stage floor: it asks for the
/// full configured depth so a data-partitioned MMA never overlaps a slot. When
/// honoring it pushes the base plan past the budget, the only currency Phase
/// 3.6 has is aliasing an allocated buffer -- and the only targets big enough
/// are typically the operands the inner loop is reading. That trade is not
/// worth making: it turns a *potential* overlap into silently wrong results
/// (the DP=2 subtiled-epilogue addmm regression). Give the floor back instead,
/// one copy at a time and largest buffer first so the plan keeps as much of the
/// floor as the budget can pay for; Phase 4 then re-bumps whatever the budget
/// actually allows, which is what the planner did before the floor existed.
///
/// `preSafetyFloorCopies` maps a wsBuffers index to the depth that buffer had
/// before the floor raised it -- the lower bound for giving depth back.
static void relaxCopySafetyFloorToBudget(
    SmallVector<WSBuffer> &wsBuffers,
    const DenseMap<unsigned, unsigned> &preSafetyFloorCopies,
    unsigned smemBudget) {
  if (preSafetyFloorCopies.empty() || computeTotalSmem(wsBuffers) <= smemBudget)
    return;

  SmallVector<unsigned> relaxOrder;
  for (auto &entry : preSafetyFloorCopies)
    relaxOrder.push_back(entry.first);
  llvm::sort(relaxOrder, [&](unsigned a, unsigned b) {
    if (wsBuffers[a].sizeBytes != wsBuffers[b].sizeBytes)
      return wsBuffers[a].sizeBytes > wsBuffers[b].sizeBytes;
    return a < b;
  });

  bool relaxed = true;
  while (computeTotalSmem(wsBuffers) > smemBudget && relaxed) {
    relaxed = false;
    for (unsigned idx : relaxOrder) {
      if (computeTotalSmem(wsBuffers) <= smemBudget)
        break;
      auto &buf = wsBuffers[idx];
      if (buf.numCopies <= std::max(preSafetyFloorCopies.lookup(idx), 1u))
        continue;
      LDBG("copy-safety floor on WSBuffer["
           << buf.bufferId << "] does not fit the budget — relaxing "
           << buf.numCopies << " -> " << buf.numCopies - 1);
      --buf.numCopies;
      buf.minCopies = std::min(buf.minCopies, buf.numCopies);
      relaxed = true;
    }
  }
}

/// New SMEM allocation: Phases 1–5.
///
/// Phase 1: Create one WSBuffer per local_alloc, all copy=1, unique IDs.
/// Phase 2: Enforce computed cross-stage correctness floors.
/// Phase 3: Classify into priority levels P0/P1/P2.
/// Phase 4: Iterative copy increase within SMEM budget.
/// Phase 5: Emit buffer.id and buffer.copy attributes.
///
/// Returns the next available buffer ID after the SMEM allocations.
//===----------------------------------------------------------------------===//
// SMEM BufferModel builder (plan-space search — docs §5.1, Step 1 builder)
//===----------------------------------------------------------------------===//
//
// Adapts the SMEM `local_alloc`s + channels into the wsplan::BufferModel the
// plan-space search consumes. Reuses the existing fact helpers
// (getSmemAllocSizeBytes, isSmemCrossStage/Depth, isSmemTMAChannel, ...) and
// gets producer latency on demand from ttg::NVLatencyModel (docs §4 / Step 0
// revised). Liveness is computed here from op order, since the SMEM allocation
// path does not populate WSBuffer::liveness.
//
// Dead code until the search is wired into doMemoryPlanner (Step 9). First-cut
// approximations are marked TODO and MUST be resolved before enabling:
// `entries` (data-partition slot count) and `freq` (loop trip count) are
// correctness- and ranking-relevant respectively.
namespace {

class SmemBufferModel : public wsplan::BufferModel {
public:
  SmemBufferModel(triton::FuncOp funcOp, SmallVector<Channel *> &channels,
                  unsigned configuredDepth) {
    DenseMap<Operation *, unsigned> opOrder;
    unsigned next = 0;
    funcOp->walk<WalkOrder::PreOrder>(
        [&](Operation *op) { opOrder[op] = next++; });

    ttg::NVLatencyModel latencyModel;

    funcOp->walk<WalkOrder::PreOrder>([&](ttg::LocalAllocOp alloc) {
      if (!alloc.isSharedMemoryAlloc())
        return;
      Record r;
      r.allocOp = alloc.getOperation();
      r.footprint.bytes = getSmemAllocSizeBytes(alloc);

      // Liveness [firstUser, lastUser+1) in op-order space.
      size_t lo = opOrder.lookup(r.allocOp), hi = lo;
      for (Operation *user : r.allocOp->getUsers()) {
        auto it = opOrder.find(user);
        if (it == opOrder.end())
          continue;
        lo = std::min<size_t>(lo, it->second);
        hi = std::max<size_t>(hi, it->second);
      }
      r.liveness = Interval<size_t>(lo, hi + 1);

      r.stageSpan =
          getStaticSmemCopySafetyFloor(alloc, channels, configuredDepth);
      r.entries = 1; // TODO(step9): data-partition expansion count.
      r.freq = 1.0;  // TODO(step9): enclosing-loop trip count.

      auto memTy = alloc.getType();
      r.encoding = {memTy.getElementType(), memTy.getEncoding()};

      // Kind classification.
      bool staging = false;
      for (Operation *user : r.allocOp->getUsers()) {
        if (isa<ttng::AsyncTMACopyLocalToGlobalOp, ttng::AsyncTMAReduceOp>(
                user)) {
          staging = true;
          break;
        }
      }
      if (staging)
        r.kind = wsplan::BufferKind::Staging;
      else if (isInnermostSmemChannel(alloc, channels) &&
               isSmemTMAChannel(alloc, channels))
        r.kind = wsplan::BufferKind::TMALoad;
      else
        r.kind = wsplan::BufferKind::Operand;

      // Producer op + latency (issue-to-result, the hideable latency).
      r.producer = nullptr;
      if (Channel *ch = findChannelForOp(r.allocOp, channels))
        r.producer = getLogicalProducerOp(ch);
      r.latency =
          r.producer ? latencyModel.getLatency(r.producer).latency : 0.0;

      records.push_back(std::move(r));
    });

    // Reuse scopes: a multi-buffered reuse group needs all its logical buffers'
    // producers/consumers in one basic block (verifyReuseGroup1). Assign a
    // shared scope id to buffers whose alloc users all live in one block; give
    // a unique (ungroupable) scope to any buffer whose users span blocks.
    DenseMap<Block *, unsigned> blockScope;
    unsigned nextScope = 0;
    for (Record &r : records) {
      SmallPtrSet<Block *, 4> blocks;
      for (Operation *user : r.allocOp->getUsers())
        blocks.insert(user->getBlock());
      if (blocks.size() == 1) {
        Block *blk = *blocks.begin();
        auto it = blockScope.find(blk);
        r.scope = it != blockScope.end() ? it->second
                                         : (blockScope[blk] = nextScope++);
      } else {
        r.scope = nextScope++; // spans blocks (or none) -> ungroupable
      }
    }

    ids.reserve(records.size());
    for (unsigned i = 0; i < records.size(); ++i)
      ids.push_back(i);
  }

  ArrayRef<wsplan::BufferId> buffers() const override { return ids; }
  wsplan::Footprint size(wsplan::BufferId b) const override {
    return records[b].footprint;
  }
  Interval<size_t> liveness(wsplan::BufferId b) const override {
    return records[b].liveness;
  }
  unsigned stageSpan(wsplan::BufferId b) const override {
    return records[b].stageSpan;
  }
  unsigned entries(wsplan::BufferId b) const override {
    return records[b].entries;
  }
  wsplan::EncodingKey encoding(wsplan::BufferId b) const override {
    return records[b].encoding;
  }
  wsplan::BufferKind kind(wsplan::BufferId b) const override {
    return records[b].kind;
  }
  unsigned reuseScope(wsplan::BufferId b) const override {
    return records[b].scope;
  }
  double latency(wsplan::BufferId b) const override {
    return records[b].latency;
  }
  double freq(wsplan::BufferId b) const override { return records[b].freq; }

  // Concrete accessor (not part of the abstract interface): maps a BufferId
  // back to its local_alloc so the Step-9 translation can stamp attributes.
  Operation *allocOpFor(wsplan::BufferId b) const { return records[b].allocOp; }

  bool dependsOn(wsplan::BufferId a, wsplan::BufferId b) const override {
    Operation *from = records[a].producer, *to = records[b].producer;
    if (!from || !to || from == to)
      return false;
    // "a depends on b" == b's producer is in the backward slice of a's producer
    // == a's producer is in the forward slice of b's producer. Delegate to the
    // shared dependsThroughMemory so this matches the proven reuse predicate
    // (isDataDependent / hasPotentialReuse): it follows SSA results AND memory
    // (store -> buffer -> load), which a plain operand walk misses for values
    // that flow between buffers through SMEM/TMEM (e.g. FA-bwd dsT -> dq).
    return dependsThroughMemory(to, from);
  }

private:
  struct Record {
    Operation *allocOp = nullptr;
    Operation *producer = nullptr;
    wsplan::Footprint footprint;
    Interval<size_t> liveness;
    unsigned stageSpan = 1;
    unsigned entries = 1;
    wsplan::EncodingKey encoding;
    wsplan::BufferKind kind = wsplan::BufferKind::Other;
    unsigned scope = 0;
    double latency = 0.0;
    double freq = 1.0;
  };
  SmallVector<Record> records;
  SmallVector<wsplan::BufferId> ids;
};

} // namespace

// Read the modulo initiation interval (tt.modulo_ii) from any annotated loop;
// defaults to 1 when absent (the cost model then hides latency one slot at a
// time, and the numBuffers cap below bounds the copy count).
static double getModuloII(triton::FuncOp funcOp) {
  double ii = 1.0;
  funcOp->walk([&](Operation *op) {
    if (auto attr = op->getAttrOfType<IntegerAttr>("tt.modulo_ii"))
      ii = std::max(ii, static_cast<double>(attr.getInt()));
  });
  return ii;
}

// Top-K / pick knobs for the plan-space search, mirroring the list/modulo
// schedulers (TRITON_LIST_SCHEDULE_TOPK/PICK, TRITON_MODULO_TOPK/PICK):
// generate K ranked plans and apply rank `pick` (0 = cost-best). An external
// harness sets TOPK=K and sweeps PICK over 0..K-1, compiling and timing each,
// since the cost model only ranks (it may be inaccurate). One PICK applies to
// both pools, clamped to each pool's plan count.
static unsigned getMemPlanTopK() {
  auto v = triton::tools::getStrEnv("TRITON_WS_MEM_PLAN_TOPK");
  if (v.empty())
    return 1;
  int n = std::atoi(v.c_str());
  return n < 1 ? 1u : static_cast<unsigned>(n);
}
// Which ranked plan to apply. Autotune-native path first: a `tt.mem_plan_pick`
// attr on any op (set from the tl.range mem_plan_pick constexpr, mirroring
// tt.list_schedule_pick) — part of the compilation key so @triton.autotune can
// sweep it. Falls back to TRITON_WS_MEM_PLAN_PICK, then 0 (cost-best).
static unsigned getMemPlanPick(triton::FuncOp funcOp) {
  std::optional<unsigned> attrPick;
  funcOp->walk([&](Operation *op) {
    if (attrPick)
      return;
    if (auto a = op->getAttrOfType<IntegerAttr>("tt.mem_plan_pick"))
      attrPick = static_cast<unsigned>(std::max<int64_t>(0, a.getInt()));
  });
  if (attrPick)
    return *attrPick;
  auto v = triton::tools::getStrEnv("TRITON_WS_MEM_PLAN_PICK");
  if (v.empty())
    return 0;
  int n = std::atoi(v.c_str());
  return n < 0 ? 0u : static_cast<unsigned>(n);
}

// Append the top-K plans (one JSON object per plan: rank, cost score, per-block
// id/copy/member-count) to TRITON_WS_MEM_PLAN_TOPK_DUMP so a harness can see
// what each PICK rank does. `pool` is "smem" or "tmem".
static void dumpMemPlans(ArrayRef<wsplan::Plan> plans, StringRef pool,
                         unsigned firstId) {
  auto path = triton::tools::getStrEnv("TRITON_WS_MEM_PLAN_TOPK_DUMP");
  if (path.empty() || plans.empty())
    return;
  std::error_code ec;
  llvm::raw_fd_ostream os(path, ec, llvm::sys::fs::OF_Append);
  if (ec)
    return;
  for (unsigned r = 0; r < plans.size(); ++r) {
    const wsplan::Plan &p = plans[r];
    os << "{\"pool\": \"" << pool << "\", \"rank\": " << r
       << ", \"score\": " << llvm::format("%.3f", p.score) << ", \"blocks\": [";
    for (unsigned bi = 0; bi < p.blocks.size(); ++bi) {
      const wsplan::Block &blk = p.blocks[bi];
      os << (bi ? ", " : "") << "{\"id\": " << (firstId + blk.id)
         << ", \"copy\": " << blk.copies
         << ", \"members\": " << blk.members.size() << "}";
    }
    os << "]}\n";
  }
}

// Step 9 (docs §6): SMEM allocation via the plan-space search. Runs the beam
// search (SmemBufferModel + SmemPacker + latency cost + greedy copies), then
// stamps buffer.id/buffer.copy from the top plan. Discretionary copies are
// capped at numBuffers; correctness floors (cross-stage depth, per-id entry
// count) are re-applied as a safety net so the search output can never drop
// below the proven floors (docs §2.2 / Algo-0 hazard). Returns nextBufferId.
//
// Falls back to the heuristic allocateSmemBuffers when the kernel uses features
// the search does not yet model (annotation/atomic-broadcast pins, subtiled
// regions, TMA-staging buffers) or when the search yields no plan.
static unsigned allocateSmemBuffers(
    triton::FuncOp funcOp, SmallVector<Channel *> &channels,
    unsigned numBuffers, unsigned smemBudget, bool smemCircularReuse,
    bool smemOperandRingFirst,
    const DenseMap<Operation *, ChannelAnnotation> &allocToAnnotation,
    unsigned annotationMaxId);

static unsigned allocateSmemBuffersViaSearch(
    triton::FuncOp funcOp, SmallVector<Channel *> &channels,
    unsigned numBuffers, unsigned smemBudget, bool smemCircularReuse,
    bool smemOperandRingFirst,
    const DenseMap<Operation *, ChannelAnnotation> &allocToAnnotation,
    unsigned annotationMaxId) {
  // Safety fallback: the search does not yet model (a) annotation /
  // atomic-broadcast pins, (b) subtiled-region groups, or (c) *multi-store*
  // TMA-staging buffers (S>1 subtiles rotating through the buffer, which carry
  // a K|S constraint the search does not model). A *single-store* staging
  // buffer (S=1) is fine: the search keeps it in its own block at its floor
  // copy count (copy=1 for S=1), never reuse-grouping it (SmemPacker rejects
  // Staging joins). This lets the search engage on Flash Attention, whose
  // output-store staging is single-store, instead of deferring the whole
  // kernel.
  bool needsFallback = !allocToAnnotation.empty();
  Operation *unalignedTMALoadSlot = nullptr;
  funcOp->walk([&](Operation *op) {
    if (isa<ttng::SubtiledRegionOp>(op))
      needsFallback = true;
    if (auto alloc = dyn_cast<ttg::LocalAllocOp>(op)) {
      if (alloc->hasAttr(kAtomicBroadcastCopiesAttrName))
        needsFallback = true;
      unsigned storeUsers = 0;
      for (Operation *user : alloc->getUsers())
        if (isa<ttng::AsyncTMACopyLocalToGlobalOp, ttng::AsyncTMAReduceOp>(
                user))
          ++storeUsers;
      if (storeUsers > 1)
        needsFallback = true; // subtiled staging (K|S) unmodeled
      // A TMA landing buffer that is not a multiple of 128 bytes must stay
      // single-buffered (see isUnalignedTMALoadSlot); the search does not
      // model that cap.
      if (!unalignedTMALoadSlot &&
          isUnalignedTMALoadSlot(alloc, getSmemAllocSizeBytes(alloc),
                                 channels)) {
        unalignedTMALoadSlot = alloc;
        needsFallback = true;
      }
    }
  });
  // This disables the search for the whole kernel, not just this buffer, so
  // say so instead of changing the plan quietly.
  if (unalignedTMALoadSlot)
    unalignedTMALoadSlot->emitRemark()
        << "SMEM plan-search: TMA landing buffer \""
        << getLocName(unalignedTMALoadSlot) << "\" ("
        << getSmemAllocSizeBytes(cast<ttg::LocalAllocOp>(unalignedTMALoadSlot))
        << "B) is not a multiple of its TMA alignment and stays "
           "single-buffered; using the heuristic planner for this kernel";
  if (needsFallback) {
    LDBG("SMEM plan-search: unmodeled feature present, falling back to "
         "heuristic");
    return allocateSmemBuffers(funcOp, channels, numBuffers, smemBudget,
                               smemCircularReuse, smemOperandRingFirst,
                               allocToAnnotation, annotationMaxId);
  }

  SmemBufferModel model(funcOp, channels, numBuffers);
  if (model.buffers().empty())
    return annotationMaxId;

  auto ordering = wsplan::createOrderingPolicy("liveness");
  auto packer = wsplan::createSmemPacker(model);
  auto cost = wsplan::createLatencyCostModel(model, getModuloII(funcOp));
  auto copies = wsplan::createGreedyCopySolver();
  auto validator = wsplan::createStaticCopySafetyValidator();
  wsplan::Budget budget;
  budget.smemBytes = smemBudget;

  unsigned topK = getMemPlanTopK();
  auto plans =
      wsplan::beamSearch(model, *ordering, *packer, *cost, *copies, *validator,
                         budget, /*W=*/std::max(16u, topK), /*K=*/topK);
  if (plans.empty()) {
    LDBG("SMEM plan-search: no plan found, falling back to heuristic");
    return allocateSmemBuffers(funcOp, channels, numBuffers, smemBudget,
                               smemCircularReuse, smemOperandRingFirst,
                               allocToAnnotation, annotationMaxId);
  }
  if (smemOperandRingFirst)
    funcOp.emitRemark()
        << "tt.smem_operand_ring_first is ignored by the SMEM plan search";

  // Normalize each plan's block copies to the value that will actually be
  // emitted, so the dump reflects reality (not the raw CopySolver count) and
  // emission just reads blk.copies. Floors (cross-stage depth, per-id entry
  // count) may exceed the numBuffers cap; staging blocks are pinned to floor.
  for (wsplan::Plan &p : plans) {
    for (wsplan::Block &blk : p.blocks) {
      unsigned crossStageFloor = 1, entryFloor = blk.members.size();
      bool isStaging = false;
      for (wsplan::BufferId m : blk.members) {
        Operation *alloc = model.allocOpFor(m);
        crossStageFloor =
            std::max(crossStageFloor,
                     getStaticSmemCopySafetyFloor(alloc, channels, numBuffers));
        if (model.kind(m) == wsplan::BufferKind::Staging)
          isStaging = true;
      }
      unsigned floor = std::max(crossStageFloor, entryFloor);
      blk.copies =
          isStaging ? floor : std::max(floor, std::min(blk.copies, numBuffers));
    }
  }

  dumpMemPlans(plans, "smem", annotationMaxId);
  const wsplan::Plan &plan =
      plans[std::min<size_t>(getMemPlanPick(funcOp), plans.size() - 1)];
  auto *ctx = funcOp.getContext();
  auto i32 = IntegerType::get(ctx, 32);
  unsigned nextId = annotationMaxId;

  for (const wsplan::Block &blk : plan.blocks) {
    unsigned id = nextId++;
    for (wsplan::BufferId m : blk.members) {
      Operation *alloc = model.allocOpFor(m);
      alloc->setAttr("buffer.id", IntegerAttr::get(i32, id));
      alloc->setAttr("buffer.copy", IntegerAttr::get(i32, blk.copies));
    }
    LDBG("SMEM plan-search: block id="
         << id << " members=" << blk.members.size() << " copy=" << blk.copies);
  }
  return nextId;
}

// doConvertDescriptorLoadsToNVWS always runs before the memory planner, so a
// value fed by a TMA descriptor load is no longer a `tt.descriptor_load`
// result: when the load has more than one use it becomes a local_load of the
// SMEM buffer written by an `nvws.descriptor_load`. Match that shape so
// descriptor-load staging buffers are still recognized for hoisting.
static bool isFedByDescriptorLoad(Value stored) {
  auto localLoad = stored.getDefiningOp<ttg::LocalLoadOp>();
  if (!localLoad)
    return false;
  return llvm::any_of(localLoad.getSrc().getUsers(), [](Operation *user) {
    return isa<ttnvws::DescriptorLoadOp>(user);
  });
}

static std::optional<unsigned>
getRequestedDescriptorBufferDepth(ttg::LocalAllocOp alloc) {
  SmallVector<Value> worklist = {alloc.getResult()};
  DenseSet<Value> visited;
  std::optional<unsigned> requestedDepth;
  while (!worklist.empty()) {
    Value value = worklist.pop_back_val();
    if (!visited.insert(value).second)
      continue;
    for (Operation *user : value.getUsers()) {
      if (auto load = dyn_cast<ttnvws::DescriptorLoadOp>(user)) {
        auto depth =
            load->getAttrOfType<IntegerAttr>(tt::kRequestedBufferDepthAttrName);
        if (depth)
          requestedDepth = static_cast<unsigned>(depth.getInt());
        continue;
      }
      if (user->hasTrait<OpTrait::MemDescViewTrait>())
        for (Value result : user->getResults())
          if (isa<ttg::MemDescType>(result.getType()))
            worklist.push_back(result);
    }
  }
  return requestedDepth;
}

static unsigned allocateSmemBuffers(
    triton::FuncOp funcOp, SmallVector<Channel *> &channels,
    unsigned numBuffers, unsigned smemBudget, bool smemCircularReuse,
    bool smemOperandRingFirst,
    const DenseMap<Operation *, ChannelAnnotation> &allocToAnnotation,
    unsigned annotationMaxId = 0) {
  // ── Phase 1: Create WSBuffers ───────────────────────────────────────
  SmallVector<WSBuffer> wsBuffers;
  // Start non-pinned buffer IDs past all annotation IDs (SMEM + TMEM)
  // to avoid collisions with any annotated buffer in either namespace.
  unsigned nextBufferId = annotationMaxId;

  funcOp->walk<WalkOrder::PreOrder>([&](ttg::LocalAllocOp alloc) {
    if (!alloc.isSharedMemoryAlloc())
      return;

    WSBuffer buf;
    buf.allocOp = alloc;
    buf.sizeBytes = getSmemAllocSizeBytes(alloc);
    buf.isInnermost = isInnermostSmemChannel(alloc, channels);
    buf.isTMA = buf.isInnermost && isSmemTMAChannel(alloc, channels);
    buf.isCrossStage = isSmemCrossStage(alloc, channels);
    buf.bufferId = nextBufferId++;
    buf.numCopies = 1;
    buf.priority = WSBufferPriority::P5_Other;
    buf.isAllocated = true; // default: every buffer gets dedicated SMEM

    // Check for annotation-based pre-assignment.
    auto it = allocToAnnotation.find(alloc.getOperation());
    if (it != allocToAnnotation.end() && it->second.memType == "smem") {
      buf.bufferId = it->second.bufferId;
      buf.numCopies = it->second.numCopies;
      // Explicit annotation counts act as a never-reduce floor too.
      buf.minCopies = it->second.numCopies;
      buf.isPinned = true;
      LDBG("Phase 1: WSBuffer pinned by annotation: bufferId="
           << buf.bufferId << " numCopies=" << buf.numCopies);
    } else if (auto copies = alloc->getAttrOfType<IntegerAttr>(
                   kAtomicBroadcastCopiesAttrName)) {
      // Cross-partition atomic broadcast slot (dynamic-persistent tile id):
      // WSAtomicBroadcast stamped the requested tile-prefetch depth on the
      // alloc. Pin the buffer to it so the planner honors the depth exactly and
      // accounts for the extra copies against the SMEM budget, instead of
      // leaving this non-innermost (P5_Other) channel single-buffered.
      buf.numCopies = copies.getInt();
      buf.minCopies = copies.getInt();
      buf.isPinned = true;
      LDBG("Phase 1: WSBuffer pinned by atomic-broadcast depth: numCopies="
           << buf.numCopies);
    } else if (auto depth = getRequestedDescriptorBufferDepth(alloc)) {
      buf.numCopies = *depth;
      buf.minCopies = *depth;
      buf.isPinned = true;
      LDBG("Phase 1: WSBuffer pinned by operand depth: numCopies="
           << buf.numCopies);
    }

    // Detect TMA staging buffers: allocs whose users include
    // AsyncTMACopyLocalToGlobalOp (store staging, type 1) or
    // AsyncTMAReduceOp (reduce staging, type 2).
    for (auto user : alloc->getUsers()) {
      if (isa<ttng::AsyncTMACopyLocalToGlobalOp>(user)) {
        buf.tmaStaging = 1;
        break;
      }
      if (isa<ttng::AsyncTMAReduceOp>(user)) {
        buf.tmaStaging = 2;
        break;
      }
    }
    // TMA store staging in a loop without an inner loop (a persistent tile
    // loop whose K loop folded away) is classified as it would be with a K
    // loop: outside the innermost loop. Operands stay innermost and keep their
    // multi-buffering.
    if (buf.tmaStaging == 1 && buf.isInnermost &&
        isInLoopWithoutInnerLoop(alloc, channels))
      buf.isInnermost = false;

    wsBuffers.push_back(buf);

    LDBG("Phase 1: WSBuffer["
         << buf.bufferId << "] " << buf.sizeBytes << " bytes"
         << " innermost=" << buf.isInnermost << " TMA=" << buf.isTMA
         << " crossStage=" << buf.isCrossStage << " pinned=" << buf.isPinned
         << " tmaStaging=" << buf.tmaStaging);
  });

  if (wsBuffers.empty())
    return nextBufferId;

  DenseMap<Operation *, unsigned> opOrder;
  unsigned nextOpOrder = 0;
  funcOp->walk<WalkOrder::PreOrder>(
      [&](Operation *op) { opOrder[op] = nextOpOrder++; });

  // Ensure nextBufferId is past all pinned SMEM IDs too.
  for (auto &buf : wsBuffers)
    if (buf.isPinned)
      nextBufferId = std::max(nextBufferId, buf.bufferId + 1);

  // Buffers whose depth was raised only by the static copy-safety floor, and
  // the depth they had before that raise. Unlike the cross-stage floor, this
  // one can be given back if it does not fit (see the relaxation before
  // Phase 3.6).
  DenseMap<unsigned, unsigned> preSafetyFloorCopies;

  // ── Phase 2: Enforce cross-stage minimum (FIRST, unconditionally) ────
  // The cross-stage depth is a correctness floor dictated by the schedule: a
  // buffer whose consumers span N pipeline stages needs N copies so the
  // producer cannot overwrite a slot a later-stage consumer still reads.
  // We reserve this floor FIRST, before any reuse/copy-increase step, and we
  // NEVER revert it for budget. Budget is reconciled later by reclaiming
  // discretionary (TMA-staging) space (Phase 3.6); if it still does not fit,
  // we ship the floored allocation anyway (codegen's hardware-limit check is
  // the backstop) rather than silently downgrading to a deadlocking depth 1.
  for (auto &buf : wsBuffers) {
    if (buf.isPinned) {
      unsigned depth = getSmemCrossStageDepth(buf.allocOp, channels);
      if (buf.numCopies < depth) {
        buf.allocOp->emitWarning()
            << "annotated cross-stage SMEM buffer has buffer.copy="
            << buf.numCopies << ", below required cross-stage depth=" << depth
            << "; preserving the annotation";
        LDBG("WARNING: pinned WSBuffer["
             << buf.bufferId << "] has numCopies=" << buf.numCopies
             << " below required cross-stage depth=" << depth
             << " - preserving annotation");
      }
      continue;
    }
    if (buf.isCrossStage) {
      // floor = span of pipeline stages the buffer is live across (>=2 for a
      // genuine cross-stage buffer; max(span, 1) otherwise). This is a
      // correctness floor, so it is enforced even if it exceeds the
      // user-requested numBuffers cap for discretionary buffering.
      unsigned depth = getSmemCrossStageDepth(buf.allocOp, channels);
      unsigned floor = depth;
      if (floor > numBuffers) {
        buf.allocOp->emitWarning()
            << "cross-stage SMEM buffer requires buffer.copy=" << floor
            << ", exceeding configured num-buffers=" << numBuffers
            << "; enforcing the correctness floor";
        LDBG("WARNING: WSBuffer["
             << buf.bufferId << "] cross-stage floor " << floor
             << " exceeds configured numBuffers=" << numBuffers
             << " - enforcing correctness floor");
      }
      buf.minCopies = std::max(buf.minCopies, floor);
      buf.numCopies = std::max(buf.numCopies, buf.minCopies);
    }

    unsigned safetyFloor =
        getStaticSmemCopySafetyFloor(buf.allocOp, channels, numBuffers);
    if (buf.numCopies < safetyFloor) {
      LDBG("CopySafetyValidator: repair buffer "
           << buf.bufferId << " from " << buf.numCopies << " to " << safetyFloor
           << " (missing release -> overwrite ordering)");
      preSafetyFloorCopies[&buf - wsBuffers.data()] = buf.numCopies;
      buf.minCopies = std::max(buf.minCopies, safetyFloor);
      buf.numCopies = buf.minCopies;
    }
  }

  // ── Phase 3: Classify and prioritize ────────────────────────────────
  // TMA staging buffers (buf.tmaStaging > 0) behave like rotating epilogue
  // slots regardless of innermost-ness: their `numCopies` controls pipeline
  // overlap between successive store / reduce iterations rather than channel
  // depth. They are split into inner vs outer tiers so Phase 3.7 can bump the
  // inner-loop ones first — those pay the per-iteration cost and have the
  // higher payoff from one more rotating slot.
  for (auto &buf : wsBuffers) {
    if (buf.isPinned)
      continue;
    if (buf.tmaStaging > 0) {
      buf.priority = buf.isInnermost ? WSBufferPriority::P3_InnerTMAStaging
                                     : WSBufferPriority::P4_OuterTMAStaging;
    } else if (buf.isInnermost && isDescriptorFedComputedMMAOperandChannel(
                                      buf.allocOp, channels)) {
      buf.priority = WSBufferPriority::P0_ComputedMMAOperand;
    } else if (buf.isInnermost && buf.isTMA) {
      buf.priority = WSBufferPriority::P1_InnermostTMA;
    } else if (buf.isInnermost) {
      buf.priority = WSBufferPriority::P2_InnermostNonTMA;
    } else {
      buf.priority = WSBufferPriority::P5_Other;
    }
    LDBG("Phase 3: WSBuffer["
         << buf.bufferId << "] priority=" << static_cast<int>(buf.priority)
         << " innermost=" << buf.isInnermost << " TMA=" << buf.isTMA
         << " tmaStaging=" << buf.tmaStaging << " size=" << buf.sizeBytes
         << " ");
    LLVM_DEBUG(buf.allocOp->dump());
  }

  // ── Phase 3.5: Merge P5_Other buffers from the same original load ───
  // Epilogue buffers (e.g., from splitting a tmem_load result into sub-tiles
  // stored to separate SMEM buffers) have disjoint liveness and can share
  // the same buffer.id to reduce SMEM usage before the copy increase pass.
  fuseEpilogueWSBuffers(wsBuffers, channels);

  // Compute numClusters from the max loop.cluster across all WSBuffer ops.
  int numClusters = 1;
  for (auto &buf : wsBuffers) {
    int cluster = getLoopCluster(buf.allocOp);
    if (cluster >= 0)
      numClusters = std::max(numClusters, cluster + 1);
    for (auto user : buf.allocOp->getUsers()) {
      cluster = getLoopCluster(user);
      if (cluster >= 0)
        numClusters = std::max(numClusters, cluster + 1);
    }
  }

  // Reclaim depth the copy-safety floor asked for but the budget cannot pay
  // for, before Phase 3.6 starts aliasing live buffers to make room.
  relaxCopySafetyFloorToBudget(wsBuffers, preSafetyFloorCopies, smemBudget);

  // ── Phase 3.6: Reuse allocated buffers when base total exceeds budget ──
  // Non-innermost buffers and TMA staging buffers can reuse the SMEM of
  // allocated buffers. Process epilogue (largest) buffers first to maximize
  // the SMEM savings.
  {
    unsigned baseTotal = computeTotalSmem(wsBuffers);
    if (baseTotal > smemBudget) {
      LDBG("Phase 3.6: base SMEM " << baseTotal << " > budget " << smemBudget
                                   << " — trying buffer reuse");

      // Collect indices of reuse candidates, ordered by size (largest first)
      // to maximize savings from each reuse.
      SmallVector<unsigned> reuseIndices;
      for (unsigned i = 0; i < wsBuffers.size(); ++i) {
        auto &buf = wsBuffers[i];
        if (buf.isPinned)
          continue;
        if (buf.isInnermost)
          continue;
        // Only reclaim genuinely discretionary space. Skip non-staging buffers
        // that are read across the inner loop (e.g. operand buffers like q/k/v
        // loaded once per outer iter and consumed every inner iteration): they
        // are co-live with the whole loop, so aliasing them is unsafe. This is
        // what lets the cross-stage floor be honored by reclaiming TMA-staging
        // space rather than by clobbering live operands.
        if (buf.tmaStaging == 0 &&
            isSmemLiveAcrossInnerLoop(buf.allocOp, channels))
          continue;
        reuseIndices.push_back(i);
      }
      // Sort by size descending — reuse largest buffers first.
      llvm::sort(reuseIndices, [&](unsigned a, unsigned b) {
        return wsBuffers[a].sizeBytes > wsBuffers[b].sizeBytes;
      });

      // Track which targets are claimed by which buffer group (bufferId).
      // This prevents co-live epilogue buffers (e.g., dK staging and dV
      // staging) from aliasing the same physical SMEM.
      DenseMap<unsigned, unsigned> claimedTargets;

      for (unsigned idx : reuseIndices) {
        auto &buf = wsBuffers[idx];
        LDBG("Phase 3.6: considering WSBuffer["
             << idx << "] bufferId=" << buf.bufferId
             << " size=" << buf.sizeBytes << " innermost=" << buf.isInnermost
             << " tmaStaging=" << buf.tmaStaging << " allocated="
             << buf.isAllocated << " pinned=" << buf.isPinned << " ");
        LLVM_DEBUG(buf.allocOp->dump());
        auto *target = findReuseCandidate(buf, wsBuffers, channels, numClusters,
                                          claimedTargets);
        if (target) {
          buf.isAllocated = false;
          buf.reuseTargetBufferId = target->bufferId;
          LDBG("Phase 3.6: WSBuffer[" << idx << "] (" << buf.sizeBytes
                                      << "B) reuses WSBuffer["
                                      << target->bufferId << "]");
        } else {
          LDBG("Phase 3.6: WSBuffer[" << idx << "] — no reuse candidate found");
        }
      }
      LDBG("Phase 3.6: new total " << computeTotalSmem(wsBuffers));
    }
  }

  // Note: the cross-stage floors reserved in Phase 2 are intentionally NOT
  // reverted here even if the post-reuse total still exceeds the (soft) budget
  // — dropping a floor reintroduces the producer/consumer slot collision that
  // deadlocks at runtime. The hardware SMEM limit (an OutOfResources at
  // codegen) is the backstop.
  unsigned postReuseTotal = computeTotalSmem(wsBuffers);
  if (postReuseTotal > smemBudget) {
    funcOp.emitWarning()
        << "SMEM allocation requires " << postReuseTotal
        << " bytes after discretionary reuse, exceeding configured "
           "smem-budget="
        << smemBudget
        << "; preserving cross-stage correctness floors and leaving the "
           "hardware SMEM limit as the final backstop";
    LDBG("WARNING: post-reuse SMEM " << postReuseTotal << " exceeds budget "
                                     << smemBudget
                                     << " - preserving correctness floors");
  }

  // ── Phase 3.7: Reserve fused epilogue staging depth ─────────────────
  // TMA store/reduce staging is on the output critical path. Reserve its
  // legal copy depth before discretionary P0/P1 operand buffering consumes
  // the remaining budget (notably FA-bwd dQ versus the small m/Di buffers).
  // Reserve the bytes for computed MMA operands' full depth first: they sit on
  // every MMA's input path, so staging must not take their slots.
  unsigned epilogueBudget = smemBudget;
  for (const auto &buf : wsBuffers) {
    if (buf.isPinned ||
        buf.priority != WSBufferPriority::P0_ComputedMMAOperand ||
        buf.numCopies >= numBuffers)
      continue;
    uint64_t reserve =
        uint64_t(numBuffers - buf.numCopies) * uint64_t(buf.sizeBytes);
    epilogueBudget = reserve < epilogueBudget
                         ? epilogueBudget - static_cast<unsigned>(reserve)
                         : 0;
  }
  // Outer-loop staging (a persistent GEMM's epilogue ring) stores once per
  // tile, while the TMA operand ring feeds every K step. When a loop requests
  // it (`tt.smem_operand_ring_first`), also build a plan where outer staging
  // only grows from the budget left after
  // the TMA-fed MMA operands reach the requested depth, and keep it if it
  // deepens the shallowest operand ring (e.g. an fp32 epilogue ring taking 4
  // slots and leaving A/B at 1).
  unsigned outerEpilogueBudget = epilogueBudget;
  // A ring deeper than its K loop's trip count buys little, so each operand's
  // goal is capped by that loop (e.g. K = 2 * BLOCK_K keeps the deeper
  // epilogue ring).
  SmallVector<unsigned> mmaOperandIdx;
  SmallVector<unsigned> operandDepthGoal;
  for (unsigned i = 0; i < wsBuffers.size(); ++i) {
    const auto &buf = wsBuffers[i];
    if (buf.isPinned || buf.priority != WSBufferPriority::P1_InnermostTMA)
      continue;
    SmallVector<Operation *> mmas =
        getTMAFedMMAOperandConsumers(buf.allocOp, channels);
    if (mmas.empty() ||
        isUnalignedTMALoadSlot(buf.allocOp, buf.sizeBytes, channels))
      continue;
    // With several MMA consumers, take the largest per-loop cap so the goal
    // does not depend on the consumer set's iteration order.
    unsigned goal = 0;
    for (Operation *mma : mmas) {
      unsigned cap = numBuffers;
      if (auto forOp = mma->getParentOfType<scf::ForOp>())
        if (auto tripCount = forOp.getStaticTripCount())
          cap = std::min<uint64_t>(
              cap, std::max<uint64_t>(1, tripCount->getZExtValue()));
      goal = std::max(goal, cap);
    }
    mmaOperandIdx.push_back(i);
    operandDepthGoal.push_back(goal);
  }
  for (auto [i, goal] : llvm::zip(mmaOperandIdx, operandDepthGoal)) {
    const auto &buf = wsBuffers[i];
    if (buf.numCopies >= goal)
      continue;
    uint64_t reserve = uint64_t(goal - buf.numCopies) * uint64_t(buf.sizeBytes);
    outerEpilogueBudget =
        reserve < outerEpilogueBudget
            ? outerEpilogueBudget - static_cast<unsigned>(reserve)
            : 0;
  }
  // Shallowest operand depth, each capped at its goal; the operand-first plan
  // is tried only while this is below the smallest goal. Operands in one
  // circular reuse group share its copies: a group of 2N-1 copies gives each
  // of two members N slots.
  auto minMMAOperandCopies = [&]() {
    unsigned m = std::numeric_limits<unsigned>::max();
    for (auto [i, goal] : llvm::zip(mmaOperandIdx, operandDepthGoal)) {
      unsigned sharers = llvm::count_if(wsBuffers, [&](const WSBuffer &b) {
        return !b.isPinned && b.bufferId == wsBuffers[i].bufferId;
      });
      // Defensive: operands here are never pinned, so they count themselves.
      sharers = std::max(1u, sharers);
      unsigned depth = (wsBuffers[i].numCopies + sharers - 1) / sharers;
      m = std::min(m, std::min(depth, goal));
    }
    return m;
  };
  auto runCopyPhases = [&](unsigned outerStagingBudget) {
    increaseFusedEpilogueCopies(wsBuffers, channels, funcOp, numBuffers,
                                epilogueBudget, outerStagingBudget);

    LDBG("Phase 3.7 epilogue copies complete: totalSmem="
         << computeTotalSmem(wsBuffers));

    // ── Phase 4: Iterative copy increase ────────────────────────────────
    // Computed MMA tiles first: they are narrower than their descriptor
    // sources.
    for (auto priority : {WSBufferPriority::P0_ComputedMMAOperand,
                          WSBufferPriority::P1_InnermostTMA,
                          WSBufferPriority::P2_InnermostNonTMA}) {
      // Collect candidate indices at this priority.
      SmallVector<unsigned> candidateIndices;
      // Candidates before dropping unaligned TMA landing buffers. Grouping is
      // decided on this count so that dropping such a buffer never turns a
      // three-buffer set into the two-buffer circular reuse group.
      unsigned numCandidates = 0;
      for (unsigned i = 0; i < wsBuffers.size(); ++i) {
        if (wsBuffers[i].isPinned || wsBuffers[i].priority != priority)
          continue;
        ++numCandidates;
        if (isUnalignedTMALoadSlot(wsBuffers[i].allocOp, wsBuffers[i].sizeBytes,
                                   channels)) {
          LDBG("Phase 4: WSBuffer["
               << wsBuffers[i].bufferId << "] is a TMA landing buffer of "
               << wsBuffers[i].sizeBytes << " bytes; keeping its copy count");
          continue;
        }
        candidateIndices.push_back(i);
      }
      if (candidateIndices.empty())
        continue;

      llvm::stable_sort(candidateIndices, [&](unsigned a, unsigned b) {
        unsigned orderA =
            getWSBufferUsageOrder(wsBuffers[a], channels, opOrder);
        unsigned orderB =
            getWSBufferUsageOrder(wsBuffers[b], channels, opOrder);
        if (orderA != orderB)
          return orderA < orderB;
        return a < b;
      });

      LDBG("Phase 4: processing priority="
           << static_cast<int>(priority) << " with " << candidateIndices.size()
           << " candidates");

      // Step 0: Decide grouping upfront.
      bool isReuseGroup = false;
      if (smemCircularReuse && numCandidates == 2 &&
          candidateIndices.size() == 2) {
        isReuseGroup = true;
        auto &bufA = wsBuffers[candidateIndices[0]];
        auto &bufB = wsBuffers[candidateIndices[1]];

        // B shares A's buffer.id.
        bufB.bufferId = bufA.bufferId;

        // Compute starting copies for the group from the already-enforced
        // per-buffer floors. A reuse group with a member needing N individual
        // copies needs 2*N-1 group copies so that member still has N effective
        // slots after interleaving with its partner.
        unsigned maxMinCopies = std::max(bufA.minCopies, bufB.minCopies);
        unsigned groupStart = maxMinCopies >= 2 ? (2 * maxMinCopies - 1) : 1;
        if (groupStart > numBuffers) {
          bufA.allocOp->emitWarning()
              << "cross-stage SMEM reuse group requires buffer.copy="
              << groupStart
              << ", exceeding configured num-buffers=" << numBuffers
              << "; enforcing the correctness floor";
          LDBG("WARNING: reuse group ["
               << bufA.bufferId << "] cross-stage floor " << groupStart
               << " exceeds configured numBuffers=" << numBuffers
               << " - enforcing correctness floor");
        }

        bufA.numCopies = groupStart;
        bufB.numCopies = groupStart;

        LDBG("Phase 4: formed reuse group ["
             << bufA.bufferId << "] with startCopies=" << groupStart
             << " (maxMinCopies=" << maxMinCopies << ")");
      }

      // Step 1: Incremental loop.
      unsigned currentGroupCopies;
      if (isReuseGroup) {
        currentGroupCopies = wsBuffers[candidateIndices[0]].numCopies;
      } else {
        // Start at the minimum numCopies across candidates (may be > 1
        // after Phase 2 cross-stage enforcement).
        currentGroupCopies = numBuffers; // will be lowered
        for (unsigned idx : candidateIndices)
          currentGroupCopies =
              std::min(currentGroupCopies, wsBuffers[idx].numCopies);
      }

      bool foundValidSolution = false;

      while (currentGroupCopies <= numBuffers) {
        if (isReuseGroup) {
          // Reuse group path: set group copies and check budget.
          auto &bufA = wsBuffers[candidateIndices[0]];
          auto &bufB = wsBuffers[candidateIndices[1]];
          unsigned savedA = bufA.numCopies, savedB = bufB.numCopies;
          bufA.numCopies = currentGroupCopies;
          bufB.numCopies = currentGroupCopies;

          unsigned totalSmem = computeTotalSmem(wsBuffers);
          if (totalSmem <= smemBudget) {
            foundValidSolution = true;
            LDBG("Phase 4: reuse group copies=" << currentGroupCopies
                                                << " totalSmem=" << totalSmem
                                                << " ≤ " << smemBudget);
            currentGroupCopies++;
          } else {
            bufA.numCopies = savedA;
            bufB.numCopies = savedB;
            LDBG("Phase 4: reuse group copies="
                 << currentGroupCopies << " totalSmem=" << totalSmem << " > "
                 << smemBudget << " — budget exhausted");
            break;
          }
        } else {
          // Individual path: bring each pending candidate to
          // currentGroupCopies.
          SmallVector<unsigned> pending;
          for (unsigned idx : candidateIndices) {
            if (wsBuffers[idx].numCopies < currentGroupCopies)
              pending.push_back(idx);
          }

          if (pending.empty()) {
            currentGroupCopies++;
            continue;
          }

          bool advancedAny = false;
          for (unsigned idx : pending) {
            auto &buf = wsBuffers[idx];
            unsigned saved = buf.numCopies;
            buf.numCopies = currentGroupCopies;
            buf.isAllocated = true;

            unsigned totalSmem = computeTotalSmem(wsBuffers);
            if (totalSmem <= smemBudget) {
              advancedAny = true;
              foundValidSolution = true;
              LDBG("Phase 4: WSBuffer["
                   << buf.bufferId << "] copies=" << currentGroupCopies
                   << " totalSmem=" << totalSmem << " ≤ " << smemBudget);
            } else {
              // Never drop below the enforced cross-stage floor.
              buf.numCopies = std::max(saved, buf.minCopies);
              // Try reusing an already-allocated buffer instead.
              DenseMap<unsigned, unsigned> phase4Claimed;
              if (auto *target = findReuseCandidate(
                      buf, wsBuffers, channels, numClusters, phase4Claimed)) {
                buf.isAllocated = false;
                foundValidSolution = true;
                LDBG("Phase 4: WSBuffer["
                     << idx << "] reuses WSBuffer[" << target->bufferId
                     << "] (size=" << target->sizeBytes << ")");
              } else {
                buf.isAllocated = true;
                LDBG("Phase 4: WSBuffer["
                     << buf.bufferId << "] copies=" << currentGroupCopies
                     << " totalSmem=" << totalSmem << " > " << smemBudget
                     << " — skipped");
              }
            }
          }

          if (!advancedAny)
            break;

          currentGroupCopies++;
        }
      }

      // Step 2: Finalize reuse decision.
      // If final copies is even, split the group back — but never below either
      // member's enforced cross-stage floor.
      if (isReuseGroup) {
        auto &bufA = wsBuffers[candidateIndices[0]];
        auto &bufB = wsBuffers[candidateIndices[1]];
        unsigned half = bufA.numCopies / 2;
        if (bufA.numCopies % 2 == 0 && half >= bufA.minCopies &&
            half >= bufB.minCopies) {
          bufA.numCopies = half;
          bufB.numCopies = half;
          bufB.bufferId = nextBufferId++;
          isReuseGroup = false;
          LDBG("Phase 4: split reuse group — even copies="
               << (half * 2) << " → each gets " << half);
        }
      }

      // Step 3: Validate.
      if (!foundValidSolution) {
        LDBG("Phase 4: WARNING — no valid SMEM allocation found for priority="
             << static_cast<int>(priority));
      }
    }

    LDBG("Phase 4 complete: totalSmem=" << computeTotalSmem(wsBuffers));
  };

  SmallVector<WSBuffer> preCopyBuffers = wsBuffers;
  unsigned preCopyNextBufferId = nextBufferId;
  runCopyPhases(epilogueBudget);
  if (smemOperandRingFirst && mmaOperandIdx.empty())
    funcOp.emitRemark() << "tt.smem_operand_ring_first is ignored: no unpinned "
                           "TMA-fed MMAv5 operand ring";
  unsigned defaultMin = minMMAOperandCopies();
  if (smemOperandRingFirst && outerEpilogueBudget < epilogueBudget &&
      !mmaOperandIdx.empty() &&
      defaultMin < *llvm::min_element(operandDepthGoal) &&
      !funcOp->hasAttr("ttg.ws_memory_plan_invalid")) {
    SmallVector<WSBuffer> defaultPlan = wsBuffers;
    unsigned defaultNextBufferId = nextBufferId;
    wsBuffers = preCopyBuffers;
    nextBufferId = preCopyNextBufferId;
    runCopyPhases(outerEpilogueBudget);
    // Give outer-loop staging whatever the operand ring could not use.
    increaseFusedEpilogueCopies(wsBuffers, channels, funcOp, numBuffers,
                                epilogueBudget, smemBudget);
    unsigned operandFirstMin = minMMAOperandCopies();
    LDBG("Phase 4: min MMA operand copies default="
         << defaultMin << " operand-first=" << operandFirstMin);
    if (operandFirstMin <= defaultMin) {
      wsBuffers = defaultPlan;
      nextBufferId = defaultNextBufferId;
    }
  }

  // ── Phase 5: Emit buffer.id and buffer.copy attributes ──────────────
  auto i32Type = IntegerType::get(funcOp.getContext(), 32);
  for (auto &buf : wsBuffers) {
    buf.allocOp->setAttr("buffer.id", IntegerAttr::get(i32Type, buf.bufferId));
    buf.allocOp->setAttr("buffer.copy",
                         IntegerAttr::get(i32Type, buf.numCopies));
    if (!buf.isAllocated) {
      buf.allocOp->setAttr("allocation.shareGroup",
                           IntegerAttr::get(i32Type, buf.bufferId));
      buf.allocOp->setAttr("allocation.reuseTarget",
                           IntegerAttr::get(i32Type, buf.reuseTargetBufferId));
      // Find the target buffer's name for the remark.
      std::string targetName;
      for (auto &other : wsBuffers) {
        if ((int)other.bufferId == buf.reuseTargetBufferId) {
          targetName = getLocName(other.allocOp);
          break;
        }
      }
      std::string bufName = getLocName(buf.allocOp);
      auto diag = buf.allocOp->emitRemark()
                  << "SMEM buffer \"" << bufName
                  << "\" (buffer.id=" << buf.bufferId << ", " << buf.sizeBytes
                  << "B) reuses \"" << targetName
                  << "\" (buffer.id=" << buf.reuseTargetBufferId << ")";
    }
    if (buf.tmaStaging > 0) {
      buf.allocOp->setAttr("buffer.tmaStaging",
                           IntegerAttr::get(i32Type, buf.tmaStaging));
    }
    LDBG("Phase 5: WSBuffer[" << buf.bufferId << "] buffer.id=" << buf.bufferId
                              << " buffer.copy=" << buf.numCopies
                              << " allocated=" << buf.isAllocated
                              << " tmaStaging=" << buf.tmaStaging);
  }

  // Hoist TMA store, reduce, and descriptor-load staging allocations so
  // pipelining can rotate them. Their operands must be loop invariant.
  for (auto &buf : wsBuffers) {
    auto allocOp = buf.allocOp;
    if (auto forOp = allocOp->getParentOfType<scf::ForOp>()) {
      bool feedsTMA = false;
      SmallVector<Value> worklist = {allocOp->getResult(0)};
      DenseSet<Value> visited;
      while (!worklist.empty() && !feedsTMA) {
        Value value = worklist.pop_back_val();
        if (!visited.insert(value).second)
          continue;
        for (Operation *user : value.getUsers()) {
          if (auto store = dyn_cast<ttg::LocalStoreOp>(user)) {
            if (isFedByDescriptorLoad(store.getSrc())) {
              feedsTMA = true;
              break;
            }
          }
          if (isa<ttnvws::DescriptorLoadOp>(user)) {
            feedsTMA = true;
            break;
          }
          if (isa<ttng::AsyncTMACopyLocalToGlobalOp, ttng::AsyncTMAReduceOp>(
                  user)) {
            feedsTMA = true;
            break;
          }
          if (user->hasTrait<OpTrait::MemDescViewTrait>())
            for (Value result : user->getResults())
              if (isa<triton::gpu::MemDescType>(result.getType()))
                worklist.push_back(result);
        }
      }
      if (feedsTMA) {
        auto outermost = forOp;
        while (auto parent = outermost->getParentOfType<scf::ForOp>())
          outermost = parent;
        // Hoist only when every operand is loop invariant.
        bool operandsAreLoopInvariant = true;
        for (Value operand : allocOp->getOperands()) {
          if (outermost.getBodyRegion().isAncestor(operand.getParentRegion())) {
            operandsAreLoopInvariant = false;
            break;
          }
        }
        if (!operandsAreLoopInvariant) {
          LDBG("Phase 6: skipping hoist of WSBuffer["
               << buf.bufferId << "] — operand defined inside the target loop");
          continue;
        }
        allocOp->moveBefore(outermost);
        LDBG("Phase 6: hoisted WSBuffer[" << buf.bufferId
                                          << "] before outermost loop");
      }
    }
  }

  return nextBufferId;
}

} // anonymous namespace

/// Collect all users of a TMEM allocation from its channel.
/// For operand D allocations (accumulator), collects all direct users.
/// For other allocations, delegates to getAllAcutalUsersForChannel.
/// @param TheCh The TMEM data channel post to get users for
/// @param users Output set to collect all user operations
/// @return success() if users were collected, failure() if TheCh is null
static LogicalResult getAllTmemUsers(ttng::TmemAllocChannel *TheCh,
                                     DenseSet<Operation *> &users) {
  if (!TheCh) {
    return failure();
  }
  auto *allocOp = TheCh->getAllocOp();
  if (!allocOp) {
    return failure();
  }
  auto tmemAllocOp = llvm::dyn_cast<ttng::TMEMAllocOp>(allocOp);
  if (!tmemAllocOp) {
    return failure();
  }
  if (TheCh->isOperandD) {
    for (auto user : tmemAllocOp.getResult().getUsers()) {
      users.insert(user);
    }
  } else {
    if (failed(getAllAcutalUsersForChannel(TheCh, users))) {
      return failure();
    }
  }
  return success();
}

/// Compute the list of operations where a TMEM value is live.
/// Uses the channel's producer/consumer information to determine the live
/// range, which spans from the first user to the last user in program order.
/// @param value The TMEM allocation value to compute liveness for
/// @param channels The list of channels to search for the allocation's channel
/// @return Vector of operations where the value is live (empty on failure)
OperationListT livenessForTmemChannel(Value value,
                                      SmallVector<Channel *> &channels) {
  std::vector<Operation *> liveOps;
  // Find the channel for value in channels.
  Channel *ch = findChannelForAlloc(value, channels);
  if (!ch || ch->channelKind != DataChannelKind::TMEMAlloc) {
    return liveOps;
  }
  ttng::TmemAllocChannel *TheCh = static_cast<ttng::TmemAllocChannel *>(ch);
  DenseSet<Operation *> users;
  if (failed(getAllTmemUsers(TheCh, users))) {
    return liveOps;
  }
  (void)updateLiveOpsAcrossScopes(users, liveOps);

  return liveOps;
}

//===----------------------------------------------------------------------===//
// TMEM BufferModel builder (plan-space search — docs §5.4, Step 8)
//===----------------------------------------------------------------------===//
//
// Adapts TMEM allocs into the wsplan::BufferModel, reusing the TMEM fact
// helpers (getTmemAllocSizes, livenessForTmemChannel, findChannelForAlloc,
// TmemAllocChannel::isOperandD). Footprint is rows x cols (bytes unused).
// Latency comes on demand from ttg::NVLatencyModel.
//
// Dead code until a TmemPacker + wiring land (Steps 7/9). First-cut
// approximations (stageSpan/entries/freq = 1) are marked and must be resolved
// before enabling; TMEM copies > 1 are additionally gated downstream (only
// loop-carried accumulators support them — docs §8).
namespace {

class TmemBufferModel : public wsplan::BufferModel {
public:
  TmemBufferModel(triton::FuncOp funcOp, SmallVector<Channel *> &channels) {
    DenseMap<Operation *, unsigned> opOrder;
    unsigned next = 0;
    funcOp->walk<WalkOrder::PreOrder>(
        [&](Operation *op) { opOrder[op] = next++; });

    ttg::NVLatencyModel latencyModel;

    funcOp->walk<WalkOrder::PreOrder>([&](ttng::TMEMAllocOp alloc) {
      Record r;
      r.allocOp = alloc.getOperation();
      auto sz = ttng::getTmemAllocSizes(alloc.getType());
      r.footprint.rows = sz.numRows;
      r.footprint.cols = sz.numCols;

      // Liveness [firstUser, lastUser+1) over the channel's users.
      auto liveOps = livenessForTmemChannel(alloc.getResult(), channels);
      size_t lo = opOrder.lookup(r.allocOp), hi = lo;
      bool any = false;
      for (Operation *op : liveOps) {
        auto it = opOrder.find(op);
        if (it == opOrder.end())
          continue;
        if (!any) {
          lo = hi = it->second;
          any = true;
        } else {
          lo = std::min<size_t>(lo, it->second);
          hi = std::max<size_t>(hi, it->second);
        }
      }
      r.liveness = Interval<size_t>(lo, hi + 1);

      r.stageSpan = 1; // TODO(step7/9): TMEM cross-stage floor.
      r.entries = 1;   // TODO(step7/9): data-partition expansion count.
      r.freq = 1.0;    // TODO(step7/9): enclosing-loop trip count.

      auto memTy = alloc.getType();
      r.encoding = {memTy.getElementType(), memTy.getEncoding()};

      bool isOperandD = false;
      Operation *producer = nullptr;
      if (Channel *ch = findChannelForAlloc(alloc.getResult(), channels)) {
        if (ch->channelKind == DataChannelKind::TMEMAlloc)
          isOperandD = static_cast<ttng::TmemAllocChannel *>(ch)->isOperandD;
        producer = getLogicalProducerOp(ch);
      }
      r.kind = isOperandD ? wsplan::BufferKind::Accumulator
                          : wsplan::BufferKind::Operand;
      r.producer = producer;
      r.latency = producer ? latencyModel.getLatency(producer).latency : 0.0;

      records.push_back(std::move(r));
    });

    ids.reserve(records.size());
    for (unsigned i = 0; i < records.size(); ++i)
      ids.push_back(i);
  }

  ArrayRef<wsplan::BufferId> buffers() const override { return ids; }
  wsplan::Footprint size(wsplan::BufferId b) const override {
    return records[b].footprint;
  }
  Interval<size_t> liveness(wsplan::BufferId b) const override {
    return records[b].liveness;
  }
  unsigned stageSpan(wsplan::BufferId b) const override {
    return records[b].stageSpan;
  }
  unsigned entries(wsplan::BufferId b) const override {
    return records[b].entries;
  }
  wsplan::EncodingKey encoding(wsplan::BufferId b) const override {
    return records[b].encoding;
  }
  wsplan::BufferKind kind(wsplan::BufferId b) const override {
    return records[b].kind;
  }
  // TMEM reuse is column-subslicing by liveness/dependency (handled by a future
  // TmemPacker), not SMEM-style circular grouping, so give each buffer a unique
  // scope — the SMEM reuseScope gate never groups TMEM buffers.
  unsigned reuseScope(wsplan::BufferId b) const override { return b; }
  double latency(wsplan::BufferId b) const override {
    return records[b].latency;
  }
  double freq(wsplan::BufferId b) const override { return records[b].freq; }

  Operation *allocOpFor(wsplan::BufferId b) const { return records[b].allocOp; }

  bool dependsOn(wsplan::BufferId a, wsplan::BufferId b) const override {
    Operation *from = records[a].producer, *to = records[b].producer;
    if (!from || !to || from == to)
      return false;
    // See SmemBufferModel::dependsOn: delegate to the shared memory-aware
    // predicate so the TMEM reuse-legality gate (TmemPacker::legalJoin) accepts
    // sibling reuse whose dependency flows through a buffer, not only via SSA.
    return dependsThroughMemory(to, from);
  }

private:
  struct Record {
    Operation *allocOp = nullptr;
    Operation *producer = nullptr;
    wsplan::Footprint footprint;
    Interval<size_t> liveness;
    unsigned stageSpan = 1;
    unsigned entries = 1;
    wsplan::EncodingKey encoding;
    wsplan::BufferKind kind = wsplan::BufferKind::Other;
    double latency = 0.0;
    double freq = 1.0;
  };
  SmallVector<Record> records;
  SmallVector<wsplan::BufferId> ids;
};

} // namespace

namespace triton {

/// Memory planner for tensor memory (TMEM) allocations in warp-specialized
/// kernels. Handles allocation of TMEM buffers used for Blackwell TCGen5MMA
/// operations. Computes liveness intervals based on channel relationships
/// and performs memory reuse optimization by allowing non-interfering buffers
/// to share TMEM space. Prioritizes operand D (accumulator) allocations and
/// larger buffers when assigning memory locations.
struct TMemAllocInfo {
  ttng::TMEMAllocOp alloc;
  unsigned baseCols;
  unsigned copy;
};

class MemoryPlannerTmem : public MemoryPlannerBase {
public:
  MemoryPlannerTmem(Operation *operation, Allocation *allocation,
                    SmallVector<Channel *> *channels)
      : MemoryPlannerBase(operation, allocation, channels) {}

protected:
  DataChannelKind getChannelKind() const override {
    return DataChannelKind::TMEMAlloc;
  }

  Interval<size_t> computeLivenessInterval(Value value) override {
    auto liveOps = livenessForTmemChannel(value, *channels);
    if (liveOps.empty()) {
      return Interval<size_t>(0, 0);
    }
    return computeIntervalFromOps(liveOps);
  }

private:
  using BufferT = Allocation::BufferT;
  using BufferRangeMapT = llvm::MapVector<BufferT *, Interval<size_t>>;
  using GraphT = DenseMap<BufferT *, DenseSet<BufferT *>>;

  BufferRangeMapT bufferRange;

  SmallVector<BufferT *> buffers;
  DenseMap<Operation *, ttng::TmemAllocChannel *> allocToChannel;

  /// Check whether dstOp is in the forward SSA slice of srcOp, i.e. dstOp
  /// transitively uses a result of srcOp.  Also follows memory dependencies
  /// (local_store, tmem_store).  Delegates to the shared `dependsThroughMemory`
  /// (CodePartitionUtility) so the planner and code partitioning use one source
  /// of truth for reuse-chain data dependencies.
  static bool isDataDependent(Operation *srcOp, Operation *dstOp) {
    return dependsThroughMemory(srcOp, dstOp);
  }

  /// Look up the BufferT for a given alloc operation.
  BufferT *getBuffer(Operation *candAlloc) {
    for (auto *alloc : buffers) {
      if (alloc->owner == candAlloc)
        return alloc;
    }
    return nullptr;
  }

  Interval<size_t> getLiveIntervals(Value value, Liveness &liveness,
                                    DenseMap<Operation *, size_t> &opId,
                                    SmallVector<Channel *> &chans) {
    auto liveOperations = livenessForTmemChannel(value, chans);
    SmallVector<Operation *> users(value.getUsers());
    while (!users.empty()) {
      Operation *user = users.pop_back_val();
      if (!isa<ttg::MemDescIndexOp, ttg::MemDescReinterpretOp>(user))
        continue;
      auto usersLivness = livenessForTmemChannel(user->getResult(0), chans);
      liveOperations.insert(liveOperations.end(), usersLivness.begin(),
                            usersLivness.end());
      users.append(user->getResult(0).getUsers().begin(),
                   user->getResult(0).getUsers().end());
    }
    auto minId = std::numeric_limits<size_t>::max();
    auto maxId = std::numeric_limits<size_t>::min();
    std::for_each(liveOperations.begin(), liveOperations.end(),
                  [&](Operation *liveOp) {
                    if (opId[liveOp] < minId) {
                      minId = opId[liveOp];
                    }
                    if ((opId[liveOp] + 1) > maxId) {
                      maxId = opId[liveOp] + 1;
                    }
                  });
    return Interval(minId, maxId);
  }

  unsigned getLoopDepth(Operation *op) {
    unsigned depth = 0;
    auto pOp = op->getParentOfType<scf::ForOp>();
    while (pOp) {
      ++depth;
      pOp = pOp->getParentOfType<scf::ForOp>();
    }
    return depth;
  }

  static unsigned getFutureScaleTmemCols(Value scale, int64_t rows) {
    auto scaleType = dyn_cast<ttg::MemDescType>(scale.getType());
    if (!scaleType ||
        !isa<ttg::SharedMemorySpaceAttr>(scaleType.getMemorySpace()))
      return 0;

    auto *ctx = scale.getContext();
    Attribute tensorMemorySpace = ttng::TensorMemorySpaceAttr::get(ctx);
    Type elemType = scaleType.getElementType();
    ttg::CGAEncodingAttr cgaLayout = ttg::getCGALayout(scaleType.getEncoding());
    auto scaleEncoding =
        ttng::TensorMemoryScalesEncodingAttr::get(ctx, cgaLayout);
    SmallVector<int64_t> shape = {
        rows, ceil<int64_t>(product(scaleType.getShape()), rows)};
    auto futureType =
        ttg::MemDescType::get(shape, elemType, scaleEncoding, tensorMemorySpace,
                              /*mutableMemory=*/true);
    return ttng::getTmemAllocSizes(futureType).numCols;
  }

  unsigned getMinFutureScaleTmemCols() {
    unsigned cols = 0;
    operation->walk([&](ttng::TCGen5MMAScaledOp op) {
      unsigned opCols = getFutureScaleTmemCols(op.getAScale(), op.getBlockM()) +
                        getFutureScaleTmemCols(op.getBScale(), op.getBlockN());
      cols = std::max(cols, opCols);
    });
    return cols;
  }

public:
  LogicalResult run(unsigned bufferId) override {
    Operation *parentOp = operation;
    SmallVector<triton::nvidia_gpu::TMEMAllocOp> allocs;
    buildOperationIdMap();
    parentOp->walk<WalkOrder::PreOrder>([&](Operation *op) {
      if (auto alloc = dyn_cast<triton::nvidia_gpu::TMEMAllocOp>(op)) {
        allocs.push_back(alloc);
      }
    });
    Liveness liveness(parentOp);
    DenseMap<Operation *, Interval<size_t>> allocToIntervals;
    DenseMap<Operation *, ttng::TMemAllocation> allocToSize;
    allocToChannel.clear();
    for (auto it = allocs.begin(), e = allocs.end(); it != e; ++it) {
      ttng::TMEMAllocOp alloc = *it;
      Interval<size_t> liveInterval =
          getLiveIntervals(alloc, liveness, operationId, *channels);
      auto memDescType = alloc.getType();
      ttng::TMemAllocation allocSize = ttng::getTmemAllocSizes(memDescType);
      LLVM_DEBUG(alloc.dump());
      LDBG("tmem liveness: " << liveInterval.start() << " "
                             << liveInterval.end());
      LDBG("tmem allocSize: " << allocSize.numCols << " " << allocSize.numRows);

      ttng::TmemAllocChannel *TheCh = nullptr;
      Channel *chBase = findChannelForAlloc(alloc, *channels);
      if (chBase && chBase->channelKind == DataChannelKind::TMEMAlloc) {
        TheCh = static_cast<ttng::TmemAllocChannel *>(chBase);
      }
      allocToIntervals[alloc.getOperation()] = liveInterval;
      allocToSize.insert(
          {alloc.getOperation(),
           ttng::TMemAllocation(allocSize.numRows, allocSize.numCols)});
      allocToChannel[alloc.getOperation()] = TheCh;
    }
    // Sort allocs according to isOperandD, size, live interval.
    // This can be adjusted later on.
    sort(allocs, [&](ttng::TMEMAllocOp a, ttng::TMEMAllocOp b) {
      Channel *aChBase = findChannelForAlloc(a, *channels);
      Channel *bChBase = findChannelForAlloc(b, *channels);
      ttng::TmemAllocChannel *aCh = nullptr;
      ttng::TmemAllocChannel *bCh = nullptr;
      if (aChBase && aChBase->channelKind == DataChannelKind::TMEMAlloc) {
        aCh = static_cast<ttng::TmemAllocChannel *>(aChBase);
      }
      if (bChBase && bChBase->channelKind == DataChannelKind::TMEMAlloc) {
        bCh = static_cast<ttng::TmemAllocChannel *>(bChBase);
      }
      // Handle null channels - put them at the end
      if (!aCh && !bCh)
        return false;
      if (!aCh)
        return false;
      if (!bCh)
        return true;
      if (aCh->isOperandD && !bCh->isOperandD)
        return true;
      if (bCh->isOperandD && !aCh->isOperandD)
        return false;
      auto iter1 = allocToSize.find(a.getOperation());
      auto iter2 = allocToSize.find(b.getOperation());
      if (iter1 == allocToSize.end() || iter2 == allocToSize.end())
        return false;
      if (iter1->second.numRows == iter2->second.numRows &&
          iter1->second.numCols == iter2->second.numCols) {
        // check live interval length and offset.
        auto intv1 = allocToIntervals[a.getOperation()];
        auto intv2 = allocToIntervals[b.getOperation()];
#if 0
        // larger interval has higher priority
        if (intv1.size() > intv2.size())
          return true;
        if (intv1.size() < intv2.size())
          return false;
#endif
        // early interval has higher priority
        if (intv1.start() < intv2.start())
          return true;
        if (intv1.start() > intv2.start())
          return false;
        // Equal intervals - maintain stable sort
        return false;
      }
      if (iter1->second.numRows == iter2->second.numRows)
        return iter1->second.numCols > iter2->second.numCols;
      if (iter1->second.numCols == iter2->second.numCols)
        return iter1->second.numRows > iter2->second.numRows;
      // Default comparison by total size
      return (iter1->second.numRows * iter1->second.numCols) >
             (iter2->second.numRows * iter2->second.numCols);
    });
    Allocation allocation;
    this->buffers.clear();
    for (auto alloc : allocs) {
      // size is 0, alignment is default, offset is default
      allocation.addBuffer<BufferT::BufferKind::Explicit>(alloc, 0);
      // addBuffer maps the value to a single explicit buffer; take it. (After
      // #9314 valueBuffer maps to a SmallVector<BufferT *>.)
      BufferT *tBuf = allocation.valueBuffer[alloc].back();
      auto iter1 = allocToSize.find(alloc.getOperation());
      tBuf->rowSize = iter1->second.numRows;
      tBuf->colSize = iter1->second.numCols;
      tBuf->rowOffset = std::numeric_limits<size_t>::max();
      tBuf->colOffset = std::numeric_limits<size_t>::max();
      tBuf->isOwnerOfSpace = false;
      tBuf->reuseOwner = nullptr;
      buffers.emplace_back(tBuf);
    }

    // Dump TMEM buffer liveness using pre-calculated intervals
    LLVM_DEBUG({
      llvm::dbgs() << "\n[MemoryPlannerTmem] TMEM buffer liveness:\n";
      dumpTmemBufferLiveness(allocs, allocToIntervals, allocToSize,
                             allocToChannel, *channels, llvm::dbgs());
    });

    // Dump to file if TRITON_DUMP_WS_GRAPHS is set
    if (auto dumpDir = getGraphDumpDir()) {
      int id = graphDumpCounter++;
      std::string filename =
          *dumpDir + "/tmem_liveness_" + std::to_string(id) + ".dot";
      std::ofstream ofs(filename);
      if (ofs.is_open()) {
        llvm::raw_os_ostream os(ofs);
        dumpTmemBufferLiveness(allocs, allocToIntervals, allocToSize,
                               allocToChannel, *channels, os);
        llvm::errs() << "Dumped TMEM liveness to: " << filename << "\n";
      }
    }

    for (auto valueBufferIter : allocation.valueBuffer) {
      // valueBuffer maps a value to its BufferT(s). After #9314 a value can map
      // to multiple buffers (partitioned tensors), so iterate over all of them.
      Operation *alloc = valueBufferIter.first.getDefiningOp();
      // bufferRange maps BufferT to interval
      for (auto *buffer : valueBufferIter.second) {
        bufferRange[buffer] = allocToIntervals[alloc];
      }
    }
    // For each innermost loop according to program order (via
    // getIntervalForCtrlOp)
    //   Go through all buffers that are live in the loop
    //   Start with buffers with longest span within the loop
    //   For each buffer
    //     either allocate new space (owner of a set of rows)
    //     or reuse an existing buffer's space
    //     if this buffer interferes with all allocated buffers, allocate new
    //     space if this buffer is along the dependency chain, reuse space if
    //     there is enough space, allocate new space otherwise, reuse space

    // Use BufferT to track rowSize/colSize/rowOffset etc, use bufferRange to
    // track intervals.
    SmallVector<Operation *> innermostLoops;
    parentOp->walk([&](Operation *subOp) {
      if (auto theForOp = dyn_cast<scf::ForOp>(subOp))
        if (isInnermostLoop(theForOp))
          innermostLoops.push_back(subOp);
      // A warp-specialized CLC tile loop whose single-tile K loop folded away
      // is the innermost loop the TMEM allocs live in.
      if (auto whileOp = dyn_cast<scf::WhileOp>(subOp)) {
        Block *body = whileOp.getAfterBody();
        bool holdsMMA = llvm::any_of(body->getOperations(), [](Operation &op) {
          return isa<ttng::MMAv5OpInterface>(op);
        });
        bool hasNestedLoop = false;
        whileOp.getAfter().walk([&](Operation *op) {
          if (isa<scf::ForOp, scf::WhileOp>(op))
            hasNestedLoop = true;
        });
        if (whileOp->hasAttr(tt::kWarpSpecializeAttrName) && holdsMMA &&
            !hasNestedLoop)
          innermostLoops.push_back(subOp);
      }
    });
    DenseSet<Operation *> handledAllocs;
    unsigned ctrlIdx = 0;

    // ── Pre-assignment: parse annotations and partition annotated TMEM allocs.
    auto annotations = parseChannelAnnotations(parentOp);
    DenseMap<Operation *, ChannelAnnotation> tmemAllocAnnotations;
    if (!annotations.empty())
      tmemAllocAnnotations = buildAllocToAnnotationMap(*channels, annotations);
    // Filter to only tmem annotations.
    DenseMap<Operation *, ChannelAnnotation> tmemAnnotations;
    for (auto &[op, ann] : tmemAllocAnnotations) {
      if (ann.memType == "tmem")
        tmemAnnotations[op] = ann;
    }

    // Pre-assign annotated TMEM allocs before heuristic.
    if (!tmemAnnotations.empty()) {
      auto i32Type = IntegerType::get(parentOp->getContext(), 32);

      // Group annotated allocs by bufferId.
      std::map<unsigned, SmallVector<ttng::TMEMAllocOp>> annotatedGroups;
      for (auto alloc : allocs) {
        auto it = tmemAnnotations.find(alloc.getOperation());
        if (it != tmemAnnotations.end())
          annotatedGroups[it->second.bufferId].push_back(alloc);
      }

      // For each group: first alloc is owner, rest are reusers.
      // Validate reuse legality and compute buffer.offset.
      size_t preAssignRowOffset = 0;
      for (auto &[bid, group] : annotatedGroups) {
        // Owner: first alloc in the group.
        auto ownerAlloc = group[0];
        auto *ownerBuf = getBuffer(ownerAlloc.getOperation());
        ownerBuf->rowOffset = preAssignRowOffset;
        ownerBuf->colOffset = 0;
        ownerBuf->isOwnerOfSpace = true;
        ownerBuf->reuseOwner = ownerBuf;
        ownerAlloc->setAttr("buffer.id", IntegerAttr::get(i32Type, bid));
        ownerAlloc->setAttr("buffer.copy", IntegerAttr::get(i32Type, 1));
        preAssignRowOffset += ownerBuf->rowSize;
        handledAllocs.insert(ownerAlloc.getOperation());
        LDBG("TMEM pre-assign: owner alloc buffer.id="
             << bid << " rows=" << ownerBuf->rowSize << "x"
             << ownerBuf->colSize);

        // Reusers: subsequent allocs in the group.
        for (size_t i = 1; i < group.size(); ++i) {
          auto reuserAlloc = group[i];
          auto *reuserBuf = getBuffer(reuserAlloc.getOperation());

          auto annotation = tmemAnnotations.find(reuserAlloc.getOperation());
          assert(annotation != tmemAnnotations.end());
          size_t colOffset = annotation->second.bufferOffset.value_or(0);

          // Validate: reuser columns at the requested offset must fit in owner.
          if (colOffset + reuserBuf->colSize > ownerBuf->colSize) {
            LDBG("WARNING: annotated TMEM reuse buffer.id="
                 << bid << " reuser colSize=" << reuserBuf->colSize
                 << " at offset=" << colOffset
                 << " exceeds owner colSize=" << ownerBuf->colSize
                 << " — skipping reuse, treating as separate owner");
            reuserBuf->rowOffset = preAssignRowOffset;
            reuserBuf->colOffset = 0;
            reuserBuf->isOwnerOfSpace = true;
            reuserBuf->reuseOwner = reuserBuf;
            reuserAlloc->setAttr("buffer.id", IntegerAttr::get(i32Type, bid));
            reuserAlloc->setAttr("buffer.copy", IntegerAttr::get(i32Type, 1));
            preAssignRowOffset += reuserBuf->rowSize;
            handledAllocs.insert(reuserAlloc.getOperation());
            continue;
          }

          // Validate: liveness non-overlap.
          if (bufferRange[ownerBuf].intersects(bufferRange[reuserBuf])) {
            LDBG("WARNING: annotated TMEM reuse buffer.id="
                 << bid << " has overlapping liveness between owner and reuser"
                 << " — skipping reuse, treating as separate owner");
            reuserBuf->rowOffset = preAssignRowOffset;
            reuserBuf->colOffset = 0;
            reuserBuf->isOwnerOfSpace = true;
            reuserBuf->reuseOwner = reuserBuf;
            reuserAlloc->setAttr("buffer.id", IntegerAttr::get(i32Type, bid));
            reuserAlloc->setAttr("buffer.copy", IntegerAttr::get(i32Type, 1));
            preAssignRowOffset += reuserBuf->rowSize;
            handledAllocs.insert(reuserAlloc.getOperation());
            continue;
          }

          // Assign the reuser at its explicit offset, or at the legacy
          // temporal-reuse offset zero when no offset was specified.
          reuserBuf->rowOffset = ownerBuf->rowOffset;
          reuserBuf->colOffset = colOffset;
          reuserBuf->isOwnerOfSpace = false;
          reuserBuf->reuseOwner = ownerBuf;
          reuserAlloc->setAttr("buffer.id", IntegerAttr::get(i32Type, bid));
          reuserAlloc->setAttr("buffer.copy", IntegerAttr::get(i32Type, 1));
          reuserAlloc->setAttr("buffer.offset",
                               IntegerAttr::get(i32Type, colOffset));
          handledAllocs.insert(reuserAlloc.getOperation());
          LDBG("TMEM pre-assign: reuser \""
               << getLocName(reuserAlloc.getOperation())
               << "\" buffer.id=" << bid << " reuses owner \""
               << getLocName(ownerAlloc.getOperation())
               << "\" colOffset=" << colOffset << " size=" << reuserBuf->rowSize
               << "x" << reuserBuf->colSize);
        }
      }

      // Ensure heuristic buffer IDs don't collide with annotated IDs.
      for (auto &[bid, _] : annotatedGroups)
        bufferId = std::max(bufferId, bid + 1);
    }

    for (auto *ctrlOp : innermostLoops) {
      SmallVector<triton::nvidia_gpu::TMEMAllocOp> allocsForThisLoop;
      unsigned allocIdx = 0;
      auto ctrlInt = getIntervalForCtrlOp(ctrlOp);
      for (auto alloc : allocs) {
        auto allocInt = bufferRange.lookup(buffers[allocIdx]);
        ++allocIdx;
        if (!handledAllocs.count(alloc.getOperation()) &&
            (ctrlInt.intersects(allocInt) ||
             ctrlIdx == innermostLoops.size() - 1)) {
          allocsForThisLoop.push_back(alloc);
          handledAllocs.insert(alloc.getOperation());
        }
      }
      LDBG("run allocation on innermost loop "
           << allocsForThisLoop.size() << " allocs " << ctrlInt.start() << " "
           << ctrlInt.end());
      for (auto t : allocsForThisLoop)
        LLVM_DEBUG(t.getOperation()->dump());

      // ---- Test-only: run the unified group-level reuse predicate
      // (orderReuseGroupChain) over EVERY candidate pair/triple of this loop's
      // TMEM allocs and emit one CHECK-able verdict line each. This changes NO
      // planning decision (observation only) — it is the fast-iteration harness
      // for wiring the shared predicate into the planner (step 1 of the N-way
      // reuse-grouping plan). Gated by TRITON_WS_MEM_PLAN_VERIFY_GROUPS so the
      // default path is byte-identical (no regression by construction).
      if (::getenv("TRITON_WS_MEM_PLAN_VERIFY_GROUPS")) {
        // This loop's allocs that carry a TMEM channel, in a stable (index)
        // order, each with a readable name for the verdict line. Scan by
        // liveness interval rather than `allocsForThisLoop` so PRE-ASSIGNED
        // (annotation-pinned) allocs — which are already in `handledAllocs` and
        // thus dropped from `allocsForThisLoop` — are still observed. The
        // hand-pinned {dpT,dsT,dq} fixtures pin every alloc, so without this
        // the harness would see nothing there.
        SmallVector<std::pair<Channel *, std::string>> members;
        unsigned vIdx = 0;
        for (auto alloc : allocs) {
          auto allocInt = bufferRange.lookup(buffers[vIdx]);
          ++vIdx;
          bool inLoop = ctrlInt.intersects(allocInt) ||
                        ctrlIdx == innermostLoops.size() - 1;
          if (!inLoop)
            continue;
          auto it = allocToChannel.find(alloc.getOperation());
          if (it == allocToChannel.end() || !it->second)
            continue;
          members.push_back({it->second, getLocName(alloc.getOperation())});
        }
        auto emit = [&](ArrayRef<unsigned> idxs) {
          ReuseGroup g;
          std::string names;
          for (unsigned k : idxs) {
            g.channels.push_back(members[k].first);
            names += (names.empty() ? "" : ",") + members[k].second;
          }
          // Sound group-FORMATION gate: drop cross-partition program order so
          // data-independent cross-partition siblings are not spuriously
          // ordered (see hasDependencyChain / orderReuseGroupChain).
          auto order =
              orderReuseGroupChain(&g, /*crossPartitionProgOrder=*/false);
          llvm::errs() << "[ws-mem-plan-verify] group {" << names << "} => ";
          if (order.empty()) {
            llvm::errs() << "REJECT (no unique dependency-chain order)\n";
          } else {
            std::string ord;
            for (auto *ch : order)
              ord += (ord.empty() ? "" : "->") + getLocName(ch->getAllocOp());
            llvm::errs() << "ACCEPT order=" << ord << "\n";
          }
        };
        unsigned m = members.size();
        for (unsigned i = 0; i < m; ++i)
          for (unsigned j = i + 1; j < m; ++j) {
            emit(SmallVector<unsigned, 3>{i, j});
            for (unsigned k = j + 1; k < m; ++k)
              emit(SmallVector<unsigned, 3>{i, j, k});
          }
      }

      // Check for per-loop tt.tmem_alloc_algo attribute on the forOp
      // or its parent ForOps (e.g., the WS loop wrapping the innermost
      // scheduled loop in persistent kernels).
      // 1 = greedy (allocateTMemAllocs), 2 = backtracking
      // (allocateTMemAllocs2). Default is 1 (greedy).
      int tmemAllocAlgo = 1;
      if (auto attr = ctrlOp->getAttrOfType<IntegerAttr>("tt.tmem_alloc_algo"))
        tmemAllocAlgo = attr.getInt();
      // Walk parent ForOps: outermost sets the default, innermost wins.
      for (auto parent = ctrlOp->getParentOfType<scf::ForOp>(); parent;
           parent = parent->getParentOfType<scf::ForOp>()) {
        if (auto attr =
                parent->getAttrOfType<IntegerAttr>("tt.tmem_alloc_algo")) {
          // Only override if the innermost (ctrlOp) didn't set it.
          if (!ctrlOp->getAttrOfType<IntegerAttr>("tt.tmem_alloc_algo"))
            tmemAllocAlgo = attr.getInt();
        }
      }

      FailureOr<unsigned> result;
      if (tmemAllocAlgo == 1) {
        LDBG("using tmem allocation algorithm 1 (greedy)");
        result = allocateTMemAllocs(allocsForThisLoop, buffers, allocToChannel,
                                    operationId, ctrlOp, bufferId);
      } else {
        LDBG("using tmem allocation algorithm 2 (backtracking)");
        // Build initial state from pre-assigned allocs whose liveness
        // intersects this loop, so un-annotated allocs can reuse them.
        AllocationState initialState;
        size_t seedColStart = 0;
        for (auto alloc : allocs) {
          if (!handledAllocs.count(alloc.getOperation()))
            continue;
          auto *buf = getBuffer(alloc.getOperation());
          auto allocInt = bufferRange.lookup(buf);
          if (!ctrlInt.intersects(allocInt))
            continue;
          if (buf->isOwnerOfSpace) {
            int rowGroup =
                (buf->rowSize == 2 * kRowGroupSize) ? -1 : 0; // default rg0
            OwnerPlacement placement{seedColStart, rowGroup};
            addOwnerToState(initialState, buf, placement);
            seedColStart += buf->colSize;
            LDBG("seeding owner [" << allocInt.start() << "-" << allocInt.end()
                                   << ") at col " << placement.colStart
                                   << " rowGroup " << rowGroup << " size "
                                   << buf->rowSize << "x" << buf->colSize);
          } else {
            initialState.assignment[buf] = {buf->reuseOwner, buf->colOffset};
          }
        }
        result =
            allocateTMemAllocs2(allocsForThisLoop, buffers, allocToChannel,
                                operationId, ctrlOp, bufferId, initialState);
      }
      if (failed(result))
        return failure();
      bufferId = *result;
      ++ctrlIdx;
    }
    SmallVector<triton::nvidia_gpu::TMEMAllocOp> lastAllocs;
    for (auto alloc : allocs) {
      if (!handledAllocs.count(alloc)) {
        LDBG("Warning: allocation not handled in any innermost loop");
      }
    }
    if (!lastAllocs.empty()) {
      auto result = allocateTMemAllocs(lastAllocs, buffers, // allocToIntervals,
                                       /*allocToSize,*/ allocToChannel,
                                       operationId, nullptr, bufferId);
      if (failed(result))
        return failure();
      bufferId = *result;
    }
    // TODO: Remove this when the memory planner has the logic for allocating
    // multi-buffer TMEM fully working.
    // Post-processing: maximize TMEM utilization by increasing buffer.copy
    // for TMEM allocs in round-robin until we approach the 512-column limit.
    // Reserve the minimum scale TMEM footprint that MMALowering will introduce
    // for scaled MMA ops whose scale operands are still in SMEM at this point.
    // TODO: Extract scale TMEM allocs earlier so scales can participate in
    // TMEM multi-buffering instead of conservatively reserving space here.
    // Only applies to persistent kernels where CTAs process multiple tiles.
    constexpr unsigned tmemColLimit = 512;
    unsigned reservedScaleCols = getMinFutureScaleTmemCols();
    unsigned tmemCopyLimit = reservedScaleCols >= tmemColLimit
                                 ? 0
                                 : tmemColLimit - reservedScaleCols;

    SmallVector<TMemAllocInfo> allocInfos;

    unsigned totalCols = 0;
    for (auto alloc : allocs) {
      // Skip reusers — their columns are already counted via their owner
      if (alloc->hasAttr("buffer.offset"))
        continue;
      ttng::TMemAllocation allocSize = ttng::getTmemAllocSizes(alloc.getType());
      unsigned baseCols = allocSize.numCols;
      unsigned copy = 1;
      if (auto copyAttr = alloc->getAttrOfType<IntegerAttr>("buffer.copy"))
        copy = copyAttr.getInt();
      totalCols += baseCols * copy;
      // TODO: Remove this restriction once buffer index constraints are
      // tested for TMEM allocs that are not loop-carried MMA accumulators.
      // Currently only allocs with a loop-carried acc token have correct
      // multi-buffer index logic in createBufferForAllocs.
      bool hasLoopCarriedMMA = false;
      for (auto *user : alloc.getResult().getUsers()) {
        if (auto forOp = user->getParentOfType<scf::ForOp>()) {
          if (hasLoopCarriedAccToken(alloc, forOp)) {
            hasLoopCarriedMMA = true;
            break;
          }
          // A per-iteration accumulator (MMA directly in the loop body,
          // not loop-carried, e.g. k_tiles == 1) needs a slot per in-flight
          // iteration too, since the loop scheduler can put its init and its
          // epilogue load in different stages; createBufferForAllocs already
          // rotates these by the loop's accumCnt. Only accept accumulators
          // whose value is dead across iterations: a tmem_store in the body
          // writes them before any other access in the body.
          auto mma = dyn_cast<ttng::MMAv5OpInterface>(user);
          if (mma && user->getParentOp() == forOp.getOperation() &&
              mma.getAccumulator() == alloc.getResult()) {
            Block *body = forOp.getBody();
            Operation *first = nullptr;
            for (auto *other : alloc.getResult().getUsers()) {
              Operation *anc = body->findAncestorOpInBlock(*other);
              if (anc && (!first || anc->isBeforeInBlock(first)))
                first = anc;
            }
            if (first && isa<ttng::TMEMStoreOp>(first)) {
              hasLoopCarriedMMA = true;
              break;
            }
          }
        }
      }
      if (!hasLoopCarriedMMA)
        continue;
      allocInfos.push_back({alloc, baseCols, copy});
    }

    while (totalCols < tmemCopyLimit && !allocInfos.empty()) {
      bool added = false;
      for (unsigned idx = 0; idx < allocInfos.size(); idx++) {
        auto &info = allocInfos[idx];
        if (totalCols + info.baseCols <= tmemCopyLimit) {
          info.copy += 1;
          totalCols += info.baseCols;
          added = true;
        }
      }
      if (!added)
        break;
    }

    for (auto &info : allocInfos) {
      info.alloc->setAttr(
          "buffer.copy",
          IntegerAttr::get(IntegerType::get(info.alloc->getContext(), 32),
                           info.copy));
    }

    LLVM_DEBUG({
      DBGS() << "TMEM multi-buffering post-processing: totalCols = "
             << totalCols << " / " << tmemCopyLimit
             << " reservedScaleCols=" << reservedScaleCols << "\n";
      for (auto &info : allocInfos) {
        DBGS() << "  baseCols=" << info.baseCols << " copy=" << info.copy
               << ": ";
        info.alloc->dump();
      }
    });

    return success();
  }

  // ---------------------------------------------------------------
  // allocateTMemAllocs2 — backtracking search allocation algorithm.
  // ---------------------------------------------------------------
  // TMEM has 128 physical rows (2 row groups of 64 each) × 512 columns.
  // A 128-row alloc occupies both row groups. A 64-row alloc occupies one.
  // Two 64-row allocs in different row groups can co-use the same columns.

  static constexpr size_t kMaxTMemCols = 512;
  static constexpr size_t kColAlignment = 4;
  static constexpr int kNumRowGroups = 2;
  static constexpr size_t kRowGroupSize = 64;

  /// 2D placement for an owner buffer in the TMEM grid.
  struct OwnerPlacement {
    size_t colStart; // starting column
    int rowGroup;    // 0, 1, or -1 meaning "both" (128-row owner)
  };

  /// State for backtracking search with 2D TMEM model.
  struct AllocationState {
    /// For each reuser buffer, stores (reuseOwner, colOffset).
    DenseMap<BufferT *, std::pair<BufferT *, size_t>> assignment;
    /// Owners with their 2D placement.
    DenseMap<BufferT *, OwnerPlacement> owners;
    /// Column intervals occupied per row group, sorted by start.
    /// rowGroupCols[0] = row group 0 (rows 0-63)
    /// rowGroupCols[1] = row group 1 (rows 64-127)
    SmallVector<std::pair<size_t, size_t>, 8> rowGroupCols[kNumRowGroups];

    bool containsOwner(BufferT *buf) const { return owners.count(buf); }
  };

  /// Add an owner with its placement to the state, updating rowGroupCols.
  void addOwnerToState(AllocationState &state, BufferT *buf,
                       OwnerPlacement placement) const {
    state.owners[buf] = placement;
    auto interval =
        std::make_pair(placement.colStart, placement.colStart + buf->colSize);
    auto insertSorted = [](SmallVectorImpl<std::pair<size_t, size_t>> &vec,
                           std::pair<size_t, size_t> iv) {
      auto it = llvm::lower_bound(
          vec, iv,
          [](const std::pair<size_t, size_t> &a,
             const std::pair<size_t, size_t> &b) { return a.first < b.first; });
      vec.insert(it, iv);
    };
    if (placement.rowGroup == -1) {
      // 128-row: occupies both row groups
      insertSorted(state.rowGroupCols[0], interval);
      insertSorted(state.rowGroupCols[1], interval);
    } else {
      insertSorted(state.rowGroupCols[placement.rowGroup], interval);
    }
  }

  /// Find the first gap of at least `size` columns (with alignment) in a
  /// sorted interval list, not exceeding maxCol.
  std::optional<size_t>
  findFirstGap(const SmallVectorImpl<std::pair<size_t, size_t>> &intervals,
               size_t size, size_t maxCol) const {
    size_t candidate = 0;
    for (auto &[start, end] : intervals) {
      // Align candidate
      if (candidate % kColAlignment != 0)
        candidate = (candidate / kColAlignment + 1) * kColAlignment;
      if (candidate + size <= start)
        return (candidate + size <= maxCol) ? std::optional(candidate)
                                            : std::nullopt;
      candidate = std::max(candidate, end);
    }
    // Check after the last interval
    if (candidate % kColAlignment != 0)
      candidate = (candidate / kColAlignment + 1) * kColAlignment;
    if (candidate + size <= maxCol)
      return candidate;
    return std::nullopt;
  }

  /// Find valid 2D placements for a new owner in the TMEM grid.
  /// Returns a list of OwnerPlacement sorted by colStart (tightest first).
  SmallVector<OwnerPlacement, 4> findPlacements(BufferT *buf,
                                                const AllocationState &state,
                                                size_t maxCols) const {
    SmallVector<OwnerPlacement, 4> result;

    if (buf->rowSize == 2 * kRowGroupSize) {
      // 128-row: needs both row groups free at the same column range.
      // Merge intervals from both groups and find a gap in the union.
      SmallVector<std::pair<size_t, size_t>, 16> merged;
      merged.append(state.rowGroupCols[0].begin(), state.rowGroupCols[0].end());
      merged.append(state.rowGroupCols[1].begin(), state.rowGroupCols[1].end());
      llvm::sort(merged, [](const auto &a, const auto &b) {
        return a.first < b.first;
      });
      // Merge overlapping intervals
      SmallVector<std::pair<size_t, size_t>, 16> mergedUnion;
      for (auto &iv : merged) {
        if (!mergedUnion.empty() && iv.first <= mergedUnion.back().second) {
          mergedUnion.back().second =
              std::max(mergedUnion.back().second, iv.second);
        } else {
          mergedUnion.push_back(iv);
        }
      }
      if (auto col = findFirstGap(mergedUnion, buf->colSize, maxCols))
        result.push_back({*col, -1});
    } else {
      // 64-row: try each row group
      for (int rg = 0; rg < kNumRowGroups; ++rg) {
        if (auto col =
                findFirstGap(state.rowGroupCols[rg], buf->colSize, maxCols))
          result.push_back({*col, rg});
      }
      // Sort by colStart so we prefer tighter packing
      llvm::sort(result, [](const auto &a, const auto &b) {
        return a.colStart < b.colStart;
      });
    }
    return result;
  }

  /// Check if candidate can potentially reuse owner's space.
  /// Returns priority: 0 = cannot reuse, 1 = can reuse, 2 = exact size match.
  /// Uses bidirectional data dependency via SSA def-use chain walk (primary),
  /// with samePartition fallback for cross-loop buffers where SSA chains may
  /// be broken by loop-carried values.
  int hasPotentialReuse(BufferT *owner, BufferT *candidate, Operation *ctrlOp) {
    // Size check: candidate must fit in owner's columns
    if (candidate->colSize > owner->colSize)
      return 0;

    // Liveness check: must not overlap (would need same space at same time)
    if (bufferRange[owner].intersects(bufferRange[candidate]))
      return 0;

    // Bidirectional data dependency check via channels (SSA def-use walk).
    auto *srcCh = allocToChannel[owner->owner];
    auto *dstCh = allocToChannel[candidate->owner];
    auto hasDependency = [&]() -> bool {
      if (!srcCh || !dstCh)
        return false;
      if (isDataDependent(srcCh->getDstOp(), dstCh->getSrcOp()) ||
          isDataDependent(dstCh->getDstOp(), srcCh->getSrcOp()))
        return true;
      return false;
    };

    if (!hasDependency())
      return 0;

    // Priority: prefer exact size matches
    if (candidate->colSize == owner->colSize)
      return 2;
    return 1;
  }

  /// Compute column offset for candidate in owner's reuse group.
  /// Returns INVALID (max size_t) if can't fit.
  /// Uses hasPotentialReuse to determine if buffers can share columns.
  size_t computeColOffset(BufferT *candidate, BufferT *owner,
                          const AllocationState &state, Operation *ctrlOp) {
    size_t maxColOffset = 0;

    // Check compatibility with existing reusers using hasPotentialReuse.
    // If hasPotentialReuse returns > 0 in either direction, they can share
    // the same column space. Otherwise, they need different columns.
    for (auto &[reuser, assignment] : state.assignment) {
      auto [reuseOwner, reuserColOffset] = assignment;
      if (reuseOwner != owner)
        continue;

      // Check if reuser and candidate can share columns
      bool canShareColumns =
          (hasPotentialReuse(reuser, candidate, ctrlOp) > 0 ||
           hasPotentialReuse(candidate, reuser, ctrlOp) > 0);
      if (!canShareColumns) {
        // They can't share - place candidate after reuser's column range
        maxColOffset =
            std::max(maxColOffset, reuserColOffset + reuser->colSize);
      }
    }

    // Check if candidate fits
    if (maxColOffset + candidate->colSize > owner->colSize)
      return std::numeric_limits<size_t>::max();

    return maxColOffset;
  }

  /// N-way group formation: can `candidate` join `owner`'s reuse group as a
  /// time-multiplexed (offset 0) member even without a pairwise data dependency
  /// to any current member? This is the case for common-ancestor siblings like
  /// FA-bwd {dpT,dsT,dq} (dq reads dsT from SMEM, dk from TMEM, so dq<->dsT
  /// have no direct producer->consumer edge), which hasPotentialReuse cannot
  /// form.
  ///
  /// Accept only when the WHOLE prospective group admits a unique dependency-
  /// chain order under BOTH edge policies. Chain order is a happens-before, so
  /// the members are not co-live and time-multiplexing the shared slot is safe.
  /// Requires >=3 members (pairwise is handled by hasPotentialReuse) and that
  /// candidate fits the owner's columns.
  ///
  /// Two gates, both required:
  ///   (1) crossPartitionProgOrder=false (SOUND formation gate): refuses to
  ///       order data-independent cross-partition siblings, so we never form a
  ///       spurious group.
  ///   (2) crossPartitionProgOrder=true (code partitioning's edge policy): the
  ///       loose gate has MORE edges than the strict one, so a strict-orderable
  ///       group is NOT guaranteed loose-orderable -- an added cross-partition
  ///       program-order edge can create a cycle. If it does, insertAsyncComm
  ///       (WSCodePartition) would later reject this very group and fail the
  ///       pass. Requiring loose-orderability here refuses such a group
  ///       up front so a repair can never manufacture a group code partitioning
  ///       then rejects.
  ///
  /// Called only by repairUnsafeReuseGroups, which runs on the default path but
  /// is INERT unless first-fit produced an unorderable (>=3) group, so packings
  /// first-fit already gets right never reach here (default compiles
  /// unchanged).
  bool canJoinReuseGroupChain(BufferT *owner, BufferT *candidate,
                              const AllocationState &state) {
    if (candidate->colSize > owner->colSize)
      return false;
    if (bufferRange[owner].intersects(bufferRange[candidate]))
      return false;
    ReuseGroup g;
    SmallVector<BufferT *, 4> members{owner};
    for (auto &[reuser, asg] : state.assignment)
      if (asg.first == owner)
        members.push_back(reuser);
    members.push_back(candidate);
    if (members.size() < 3)
      return false;
    for (auto *m : members) {
      auto *ch = allocToChannel.lookup(m->owner);
      if (!ch)
        return false;
      g.channels.push_back(ch);
    }
    return !orderReuseGroupChain(&g, /*crossPartitionProgOrder=*/false)
                .empty() &&
           !orderReuseGroupChain(&g, /*crossPartitionProgOrder=*/true).empty();
  }

  /// Post-pass repair: first-fit builds reuse groups incrementally in buffer
  /// order, which cannot assemble a common-ancestor sibling group whose bridge
  /// member sorts last -- FA-bwd BM128 lands dsT in {qkT,ppT,dsT} (ppT<->dsT
  /// make it unorderable) instead of {dpT,dsT,dq}. This order-independent pass
  /// repairs it: for each unorderable group, relocate a reuser to another group
  /// where it forms a chain-orderable slot, provided the source group is left
  /// orderable too. One relocation per call; the caller loops to a fixpoint
  /// (each move takes a member from an unsafe group to a safe one, so it
  /// terminates).
  ///
  /// INERT unless first-fit produced an unorderable (>=3, single-copy) group,
  /// so packings first-fit already gets right are byte-identical (no
  /// regression).
  bool repairUnsafeReuseGroups(SmallVectorImpl<ttng::TMEMAllocOp> &allocs,
                               AllocationState &state) {
    auto membersOf = [&](BufferT *owner) {
      SmallVector<BufferT *, 4> m{owner};
      for (auto &[r, a] : state.assignment)
        if (a.first == owner)
          m.push_back(r);
      return m;
    };
    auto orderable = [&](ArrayRef<BufferT *> mem) -> bool {
      if (mem.size() < 3)
        return true; // 2-way is covered by pairwise legality at formation
      ReuseGroup g;
      for (auto *b : mem) {
        auto *c = allocToChannel.lookup(b->owner);
        if (!c)
          return false;
        g.channels.push_back(c);
      }
      // Require BOTH the sound formation gate AND the loose (code-partition)
      // gate: a group that is strict-orderable but loose-unorderable would
      // still be rejected by insertAsyncComm (failing the pass), so the
      // residual left after a relocation must be orderable under both (mirrors
      // canJoinReuseGroupChain).
      return !orderReuseGroupChain(&g, /*crossPartitionProgOrder=*/false)
                  .empty() &&
             !orderReuseGroupChain(&g, /*crossPartitionProgOrder=*/true)
                  .empty();
    };
    // Iterate owners in a stable order: state.owners is a DenseMap (pointer
    // order), so which relocation the repair picks must not depend on heap
    // layout -- the same Heisenbug class fixed for tryAllocate. Sort by the
    // owner's liveness start for a deterministic total order.
    SmallVector<BufferT *, 8> ownerOrder;
    for (auto &[owner, pl] : state.owners)
      ownerOrder.push_back(owner);
    llvm::sort(ownerOrder, [&](BufferT *a, BufferT *b) {
      return bufferRange[a].start() < bufferRange[b].start();
    });
    for (BufferT *owner : ownerOrder) {
      SmallVector<BufferT *, 4> mem = membersOf(owner);
      if (orderable(mem))
        continue; // group is safe
      // Relocate a reuser member (never the owner -- it holds the slot).
      for (BufferT *m : mem) {
        if (m == owner)
          continue;
        SmallVector<BufferT *, 4> rest;
        for (auto *b : mem)
          if (b != m)
            rest.push_back(b);
        if (!orderable(rest))
          continue; // removing m alone doesn't make the source orderable
        for (BufferT *dOwner : ownerOrder) {
          if (dOwner == owner)
            continue;
          if (canJoinReuseGroupChain(dOwner, m, state)) {
            LDBG("repairUnsafeReuseGroups: relocating a reuser from an "
                 "unorderable group into a chain-orderable group");
            state.assignment[m] = {dOwner, 0};
            return true;
          }
        }
      }
    }
    return false;
  }

  /// Recursive backtracking search for buffer allocation.
  bool tryAllocate(SmallVectorImpl<ttng::TMEMAllocOp> &allocs, size_t idx,
                   AllocationState &state, size_t maxCols, Operation *ctrlOp) {
    // Base case: all buffers allocated
    if (idx == allocs.size())
      return true;

    BufferT *buf = getBuffer(allocs[idx].getOperation());

    // Collect reuse candidates, then order them deterministically.
    //
    // `state.owners` is a DenseMap keyed by BufferT* (pointer), so iterating it
    // yields a heap-layout-dependent order. The previous sort broke ties on
    // priority only, leaving equal-priority owners in that unstable order — so
    // which owner a buffer reused (and its column offset within that owner)
    // depended on pointer addresses. For an accumulator like dq this is a
    // correctness bug, not just churn: two same-priority owners can offer
    // colOffset 0 (a tight, pure time-multiplexed reuse) vs a spatially-packed
    // colOffset that aliases a co-live region, and the pointer-order pick flips
    // between them run-to-run (observable as a Heisenbug that vanishes under IR
    // dumping). Compute the column offset up front and order by: priority desc,
    // then tighter packing (lower colOffset — also perf-positive), then the
    // owner's liveness start for a stable total order.
    struct ReuseCand {
      BufferT *owner;
      int priority;
      size_t colOffset;
    };
    SmallVector<ReuseCand> candidates;
    for (auto &[owner, placement] : state.owners) {
      int priority = hasPotentialReuse(owner, buf, ctrlOp);
      if (priority <= 0)
        continue;
      size_t colOffset = computeColOffset(buf, owner, state, ctrlOp);
      if (colOffset == std::numeric_limits<size_t>::max())
        continue; // Can't fit or dependency check failed
      candidates.push_back({owner, priority, colOffset});
    }
    llvm::sort(candidates, [&](const ReuseCand &a, const ReuseCand &b) {
      if (a.priority != b.priority)
        return a.priority > b.priority;
      if (a.colOffset != b.colOffset)
        return a.colOffset < b.colOffset;
      return bufferRange[a.owner].start() < bufferRange[b.owner].start();
    });

    // Try each reuse candidate
    for (auto &[owner, priority, colOffset] : candidates) {

      // Tentatively assign
      AllocationState newState = state;
      newState.assignment[buf] = {owner, colOffset};

      LLVM_DEBUG({
        LDBG("tryAllocate: trying reuse ["
             << bufferRange[buf].start() << "-" << bufferRange[buf].end()
             << ") in owner [" << bufferRange[owner].start() << "-"
             << bufferRange[owner].end() << ") at col " << colOffset);
      });

      // Recurse
      if (tryAllocate(allocs, idx + 1, newState, maxCols, ctrlOp)) {
        state = newState;
        return true;
      }
      // Backtrack: try next candidate
      LLVM_DEBUG({
        LDBG("tryAllocate: backtracking from reuse ["
             << bufferRange[buf].start() << "-" << bufferRange[buf].end()
             << ") in owner [" << bufferRange[owner].start() << "-"
             << bufferRange[owner].end() << ")");
      });
    }

    // Try allocating new space with 2D placement
    auto placements = findPlacements(buf, state, maxCols);
    for (auto &placement : placements) {
      AllocationState newState = state;
      addOwnerToState(newState, buf, placement);

      LLVM_DEBUG({
        LDBG("tryAllocate: trying new space for ["
             << bufferRange[buf].start() << "-" << bufferRange[buf].end()
             << ") at col " << placement.colStart << " rowGroup "
             << placement.rowGroup);
      });

      if (tryAllocate(allocs, idx + 1, newState, maxCols, ctrlOp)) {
        state = newState;
        return true;
      }
      LLVM_DEBUG({
        LDBG("tryAllocate: backtracking from new space for ["
             << bufferRange[buf].start() << "-" << bufferRange[buf].end()
             << ") at col " << placement.colStart);
      });
    }

    return false; // No valid allocation, backtrack
  }

  /// Apply the allocation state to the actual buffers.
  void applyAllocationState(SmallVectorImpl<ttng::TMEMAllocOp> &allocs,
                            const AllocationState &state, unsigned &bufferId,
                            const AllocationState *initialState = nullptr) {
    // First pass: assign owners (skip pre-assigned ones from initialState)
    DenseMap<BufferT *, unsigned> ownerToBufferId;
    // Carry over buffer IDs from pre-assigned owners in initial state
    if (initialState) {
      for (auto &[buf, placement] : initialState->owners) {
        auto idAttr = buf->owner->getAttrOfType<IntegerAttr>("buffer.id");
        if (idAttr)
          ownerToBufferId[buf] = idAttr.getInt();
      }
    }
    for (auto alloc : allocs) {
      BufferT *buf = getBuffer(alloc.getOperation());
      if (state.containsOwner(buf)) {
        auto &placement = state.owners.find(buf)->second;
        buf->rowOffset = placement.rowGroup == 1 ? kRowGroupSize : 0;
        buf->colOffset = 0;
        buf->isOwnerOfSpace = true;
        buf->reuseOwner = buf;
        ownerToBufferId[buf] = bufferId;
        alloc.getOperation()->setAttr(
            "buffer.id",
            IntegerAttr::get(IntegerType::get(alloc->getContext(), 32),
                             bufferId));
        ++bufferId;
      }
    }

    // Second pass: assign reusers (skip pre-assigned ones from initialState)
    for (auto alloc : allocs) {
      BufferT *buf = getBuffer(alloc.getOperation());
      if (!state.containsOwner(buf)) {
        auto it = state.assignment.find(buf);
        if (it == state.assignment.end())
          continue; // pre-assigned reuser, already has attributes
        auto [owner, colOffset] = it->second;
        buf->rowOffset = owner->rowOffset;
        buf->colOffset = colOffset;
        buf->isOwnerOfSpace = false;
        buf->reuseOwner = owner;
        alloc.getOperation()->setAttr(
            "buffer.id",
            IntegerAttr::get(IntegerType::get(alloc->getContext(), 32),
                             ownerToBufferId[owner]));
        alloc.getOperation()->setAttr(
            "buffer.offset",
            IntegerAttr::get(IntegerType::get(alloc->getContext(), 32),
                             colOffset));
      }
      // Set buffer.copy attribute if not already set
      if (!alloc.getOperation()->hasAttr("buffer.copy"))
        alloc.getOperation()->setAttr(
            "buffer.copy",
            IntegerAttr::get(IntegerType::get(alloc->getContext(), 32), 1));
    }
  }

  // ---- Top-K TMEM packing enumeration (prototype: mem_plan_pick over TMEM)
  // ----
  //
  // tryAllocate returns the first feasible packing. TMEM packing is genuinely
  // multi-solution (which liveness-disjoint buffers share a block + 2D
  // placement), so to expose alternatives as a sweep axis we enumerate the
  // distinct feasible packings, rank them, and let mem_plan_pick choose. This
  // reuses tryAllocate's exact legality (hasPotentialReuse / computeColOffset /
  // findPlacements), so every enumerated packing is as legal as the first-fit.

  struct ScoredTMemState {
    AllocationState state;
    size_t peak;  // peak column extent (ranking key; lower = tighter)
    uint64_t sig; // canonical placement signature (dedup + stable tiebreak)
  };

  // Peak column extent across both row groups.
  size_t tmemStatePeakCols(const AllocationState &state) const {
    size_t peak = 0;
    for (int rg = 0; rg < kNumRowGroups; ++rg)
      for (auto &iv : state.rowGroupCols[rg])
        peak = std::max(peak, iv.second);
    return peak;
  }

  // Canonical signature: each alloc's absolute physical column in a fixed alloc
  // order. This is canonical w.r.t. the emitted allocation (buffer.id partition
  // + buffer.offset): two states that apply to the same IR hash equally.
  // rowGroup is intentionally excluded — it is not emitted as an IR attribute
  // and does not change codegen, so branching on it (e.g. a 64-row owner that
  // fits in either row group) would otherwise over-count physically-equivalent
  // packings. Owner-vs-reuser labeling collapses too, since both members share
  // one column.
  uint64_t tmemStateSignature(SmallVectorImpl<ttng::TMEMAllocOp> &allocs,
                              const AllocationState &state) {
    uint64_t h = 1469598103934665603ull;
    auto mix = [&](uint64_t x) {
      h ^= x;
      h *= 1099511628211ull;
    };
    for (auto alloc : allocs) {
      BufferT *b = getBuffer(alloc.getOperation());
      size_t col = std::numeric_limits<size_t>::max();
      auto oit = state.owners.find(b);
      if (oit != state.owners.end()) {
        col = oit->second.colStart;
      } else if (auto ait = state.assignment.find(b);
                 ait != state.assignment.end()) {
        auto pit = state.owners.find(ait->second.first);
        if (pit != state.owners.end())
          col = pit->second.colStart + ait->second.second;
      }
      mix(col);
    }
    return h;
  }

  // Enumerate distinct feasible packings into `sols` (deduped by signature).
  // `budget` bounds total recursive calls as a backstop against combinatorial
  // blowup; `sols` is capped so memory stays bounded. Mirrors tryAllocate's
  // candidate logic but never early-returns at the first solution.
  void enumerateTMemAllocations(SmallVectorImpl<ttng::TMEMAllocOp> &allocs,
                                size_t idx, AllocationState &state,
                                size_t maxCols, Operation *ctrlOp,
                                SmallVectorImpl<ScoredTMemState> &sols,
                                DenseSet<uint64_t> &seen, unsigned &budget) {
    if (budget == 0)
      return;
    --budget;
    if (idx == allocs.size()) {
      uint64_t sig = tmemStateSignature(allocs, state);
      if (seen.insert(sig).second) {
        sols.push_back({state, tmemStatePeakCols(state), sig});
        if (sols.size() >= 512)
          budget = 0; // enough distinct packings; stop
      }
      return;
    }
    BufferT *buf = getBuffer(allocs[idx].getOperation());

    // Reuse candidates, in the same deterministic order as tryAllocate.
    struct ReuseCand {
      BufferT *owner;
      int priority;
      size_t colOffset;
    };
    SmallVector<ReuseCand> candidates;
    for (auto &[owner, placement] : state.owners) {
      int priority = hasPotentialReuse(owner, buf, ctrlOp);
      if (priority <= 0)
        continue;
      size_t colOffset = computeColOffset(buf, owner, state, ctrlOp);
      if (colOffset == std::numeric_limits<size_t>::max())
        continue;
      candidates.push_back({owner, priority, colOffset});
    }
    llvm::sort(candidates, [&](const ReuseCand &a, const ReuseCand &b) {
      if (a.priority != b.priority)
        return a.priority > b.priority;
      if (a.colOffset != b.colOffset)
        return a.colOffset < b.colOffset;
      return bufferRange[a.owner].start() < bufferRange[b.owner].start();
    });
    for (auto &c : candidates) {
      AllocationState newState = state;
      newState.assignment[buf] = {c.owner, c.colOffset};
      enumerateTMemAllocations(allocs, idx + 1, newState, maxCols, ctrlOp, sols,
                               seen, budget);
      if (budget == 0)
        return;
    }
    // New-space placements.
    for (auto &placement : findPlacements(buf, state, maxCols)) {
      AllocationState newState = state;
      addOwnerToState(newState, buf, placement);
      enumerateTMemAllocations(allocs, idx + 1, newState, maxCols, ctrlOp, sols,
                               seen, budget);
      if (budget == 0)
        return;
    }
  }

  // Append the ranked TMEM packings to TRITON_WS_MEM_PLAN_TOPK_DUMP (one JSON
  // per rank, pool "tmem") so an external harness can see what each pick does.
  void dumpTMemEnumPlans(SmallVectorImpl<ttng::TMEMAllocOp> &allocs,
                         ArrayRef<ScoredTMemState> sols) {
    auto path = triton::tools::getStrEnv("TRITON_WS_MEM_PLAN_TOPK_DUMP");
    if (path.empty() || sols.empty())
      return;
    std::error_code ec;
    llvm::raw_fd_ostream os(path, ec, llvm::sys::fs::OF_Append);
    if (ec)
      return;
    for (unsigned r = 0; r < sols.size(); ++r) {
      const AllocationState &s = sols[r].state;
      // Count members per physical owner (owner = self if not a reuser).
      std::map<size_t, unsigned> groupMembers; // key: owner's liveness start
      for (auto alloc : allocs) {
        BufferT *b = getBuffer(alloc.getOperation());
        BufferT *owner = b;
        if (auto ait = s.assignment.find(b); ait != s.assignment.end())
          owner = ait->second.first;
        groupMembers[bufferRange[owner].start()]++;
      }
      os << "{\"pool\": \"tmem\", \"rank\": " << r
         << ", \"peak_cols\": " << sols[r].peak
         << ", \"blocks\": " << groupMembers.size() << ", \"members\": [";
      unsigned bi = 0;
      for (auto &[k, cnt] : groupMembers)
        os << (bi++ ? ", " : "") << cnt;
      os << "]}\n";
    }
  }

  FailureOr<unsigned> allocateTMemAllocs2(
      SmallVector<ttng::TMEMAllocOp> &allocs, SmallVector<BufferT *> &buffers,
      DenseMap<Operation *, ttng::TmemAllocChannel *> &allocToChannel,
      DenseMap<Operation *, size_t> &operationId, Operation *ctrlOp,
      unsigned bufferId,
      const AllocationState &initialState = AllocationState()) {

    LDBG("allocateTMemAllocs2: starting with "
         << allocs.size() << " allocs"
         << ", initial owners: " << initialState.owners.size());

    // Debug: dump allocation order and liveness
    LLVM_DEBUG({
      llvm::dbgs()
          << "\n=== allocateTMemAllocs2: Buffer Allocation Order ===\n";
      size_t idx = 0;
      for (auto alloc : allocs) {
        auto *buf = getBuffer(alloc.getOperation());
        llvm::dbgs() << "  [" << idx++ << "] liveness=["
                     << bufferRange[buf].start() << "-"
                     << bufferRange[buf].end() << ") size=" << buf->rowSize
                     << "x" << buf->colSize << "\n";
      }
      llvm::dbgs() << "\n=== hasPotentialReuse Matrix ===\n";
      for (auto alloc_i : allocs) {
        for (auto alloc_j : allocs) {
          if (alloc_i.getOperation() != alloc_j.getOperation()) {
            auto *buf_i = getBuffer(alloc_i.getOperation());
            auto *buf_j = getBuffer(alloc_j.getOperation());
            int priority = hasPotentialReuse(buf_i, buf_j, ctrlOp);
            if (priority > 0) {
              llvm::dbgs() << "  hasPotentialReuse(["
                           << bufferRange[buf_i].start() << "-"
                           << bufferRange[buf_i].end() << "), ["
                           << bufferRange[buf_j].start() << "-"
                           << bufferRange[buf_j].end() << ")) = " << priority
                           << "\n";
            }
          }
        }
      }
      // Also check reuse with seeded owners
      for (auto &[seedOwner, placement] : initialState.owners) {
        for (auto alloc : allocs) {
          auto *buf = getBuffer(alloc.getOperation());
          int p1 = hasPotentialReuse(seedOwner, buf, ctrlOp);
          int p2 = hasPotentialReuse(buf, seedOwner, ctrlOp);
          if (p1 > 0 || p2 > 0) {
            llvm::dbgs() << "  hasPotentialReuse(seeded ["
                         << bufferRange[seedOwner].start() << "-"
                         << bufferRange[seedOwner].end() << "), ["
                         << bufferRange[buf].start() << "-"
                         << bufferRange[buf].end() << ")) = " << p1 << "/" << p2
                         << "\n";
          }
        }
      }
      llvm::dbgs() << "=== End hasPotentialReuse ===\n\n";
    });

    // Start from the seeded state (includes pre-assigned owners)
    AllocationState state = initialState;

    // Top-K packing search (opt-in): when TRITON_WS_MEM_PLAN_TOPK>1 or a
    // mem_plan_pick is set, enumerate distinct feasible packings and apply the
    // picked rank. Default (topK=1, pick=0) keeps the exact first-fit path so
    // non-search compiles are byte-identical.
    unsigned topK = getMemPlanTopK();
    triton::FuncOp funcOp = ctrlOp->getParentOfType<triton::FuncOp>();
    unsigned pick = funcOp ? getMemPlanPick(funcOp) : 0;
    bool enumerated = false;
    if (topK > 1 || pick > 0) {
      // Rank 0 is ALWAYS the deterministic first-fit (the validated-safe
      // default), so pick 0 == the default topK=1 result even under search.
      // Alternatives follow, ordered by occupancy then signature. This matters
      // because equal-occupancy packings are common (peak columns tie), and a
      // raw signature tiebreak could otherwise float a runtime-unsafe packing
      // to rank 0.
      AllocationState firstFit = initialState;
      bool haveFirstFit =
          tryAllocate(allocs, 0, firstFit, kMaxTMemCols, ctrlOp);
      SmallVector<ScoredTMemState, 0> sols;
      DenseSet<uint64_t> seen;
      unsigned budget = 100000;
      AllocationState enumStart = initialState;
      enumerateTMemAllocations(allocs, 0, enumStart, kMaxTMemCols, ctrlOp, sols,
                               seen, budget);
      if (budget == 0)
        LDBG("TMEM top-K enumeration hit call/solution budget; truncated");
      if (haveFirstFit && !sols.empty()) {
        llvm::stable_sort(
            sols, [](const ScoredTMemState &a, const ScoredTMemState &b) {
              if (a.peak != b.peak)
                return a.peak < b.peak;
              return a.sig < b.sig;
            });
        // Pin the true first-fit STATE (not merely a column-signature match) to
        // rank 0, so pick 0 is byte-identical to the default topK=1 result --
        // including the physical rowOffset. tmemStateSignature deliberately
        // excludes rowGroup, so an enumerated solution sharing firstFit's
        // column signature may live in a different row group (a 64-row owner
        // fits either group); rotating that solution to rank 0 would apply its
        // rowGroup, not firstFit's. Instead drop the signature-equivalent
        // enumerated solution (deduped to one by the column-only signature) and
        // insert firstFit itself at rank 0, so sols[0].state == firstFit
        // exactly.
        uint64_t ffSig = tmemStateSignature(allocs, firstFit);
        for (unsigned i = 0; i < sols.size(); ++i) {
          if (sols[i].sig == ffSig) {
            sols.erase(sols.begin() + i);
            break;
          }
        }
        sols.insert(sols.begin(),
                    {firstFit, tmemStatePeakCols(firstFit), ffSig});
        dumpTMemEnumPlans(allocs, sols);
        unsigned r = std::min<unsigned>(pick, sols.size() - 1);
        LDBG("TMEM top-K: "
             << sols.size() << " distinct packings; applying rank " << r
             << " of " << sols.size() << " (peak_cols " << sols[r].peak << ")");
        state = sols[r].state;
        enumerated = true;
      } else {
        LDBG("TMEM top-K: no packing enumerated; falling back to tryAllocate");
      }
    }

    if (!enumerated && !tryAllocate(allocs, 0, state, kMaxTMemCols, ctrlOp)) {
      return allocs[0].emitError(
          "allocateTMemAllocs2: failed to allocate TMEM buffers");
    }

    // Repair any unorderable reuse group first-fit produced (inert otherwise).
    while (repairUnsafeReuseGroups(allocs, state)) {
    }

    // Apply the final allocation state (skip pre-assigned buffers)
    applyAllocationState(allocs, state, bufferId, &initialState);

    LLVM_DEBUG({
      llvm::dbgs() << "\n=== allocateTMemAllocs2: Final Allocation ===\n";
      for (auto alloc : allocs) {
        auto *buf = getBuffer(alloc.getOperation());
        llvm::dbgs() << "  [" << bufferRange[buf].start() << "-"
                     << bufferRange[buf].end() << ") -> row=" << buf->rowOffset
                     << " col=" << buf->colOffset
                     << " owner=" << buf->isOwnerOfSpace << "\n";
      }
      llvm::dbgs() << "=== End Final Allocation ===\n\n";
    });

    return bufferId;
  }

  FailureOr<unsigned> allocateTMemAllocs(
      SmallVector<triton::nvidia_gpu::TMEMAllocOp> &allocs,
      SmallVector<BufferT *> &buffers,
      DenseMap<Operation *, ttng::TmemAllocChannel *> &allocToChannel,
      DenseMap<Operation *, size_t> &operationId, Operation *ctrlOp,
      unsigned bufferId) {
    auto alongDependencyChain = [&](Operation *src, Operation *dst,
                                    unsigned depChainCondition) -> bool {
      // consumer of srcAlloc --> producer of dstAlloc
      // consumer partition of srcAllc vs. producer partition of dstAlloc
      auto *srcCh = allocToChannel[src];
      auto *dstCh = allocToChannel[dst];
      if (!srcCh || !dstCh)
        return false;
      if (getAsyncTaskIds(dstCh->getSrcOp()) ==
          getAsyncTaskIds(srcCh->getDstOp()))
        return true;
      return false;
    };
    auto sameLoop = [&](BufferT *alloc) -> bool {
      // cand belongs to ctrlOp.
      if (ctrlOp) {
        auto ctrlInt = getIntervalForCtrlOp(ctrlOp);
        // If alloc also belongs to ctrlOp, return true.
        return bufferRange[alloc].intersects(ctrlInt);
      }
      // For allocs not in an innermost loop
      return false;
    };
    auto getCombinedTasks = [&](BufferT *alloc) -> SmallVector<AsyncTaskId> {
      Channel *chBase = findChannelForOp(alloc->owner, *channels);
      ttng::TmemAllocChannel *TheCh = nullptr;
      if (chBase && chBase->channelKind == DataChannelKind::TMEMAlloc) {
        TheCh = static_cast<ttng::TmemAllocChannel *>(chBase);
      }
      SmallVector<AsyncTaskId> combinedTasks;
      if (!TheCh) {
        return combinedTasks;
      }
      DenseSet<Operation *> users;
      if (failed(getAllTmemUsers(TheCh, users))) {
        return combinedTasks;
      }
      DenseSet<AsyncTaskId> combinedSet;
      for (auto *user : users) {
        auto asyncTasksVec = getAsyncTaskIds(user);
        for (auto t : asyncTasksVec) {
          if (!combinedSet.count(t)) {
            combinedSet.insert(t);
            combinedTasks.push_back(t);
          }
        }
      }
      std::sort(combinedTasks.begin(), combinedTasks.end());
      return combinedTasks;
    };
    // Should we check source partitions and dst partitions separately?
    auto samePartition = [&](BufferT *alloc, BufferT *cand,
                             unsigned partitionCondition) -> bool {
      if (partitionCondition == 0)
        return true;
      if (partitionCondition == 1) {
        // Check dstPartition of alloc with srcPartiton of cand
        auto *srcCh = allocToChannel[alloc->owner];
        auto *dstCh = allocToChannel[cand->owner];
        if (!srcCh || !dstCh)
          return false;
        auto dstChPart = getAsyncTaskIds(dstCh->getSrcOp());
        auto srcChPart = getAsyncTaskIds(srcCh->getDstOp());
        LLVM_DEBUG(llvm::dbgs() << "Check partitions\n");
        for (auto t : dstChPart) {
          LLVM_DEBUG(llvm::dbgs() << t << " ");
        }
        LLVM_DEBUG(llvm::dbgs() << "\n");
        for (auto t : srcChPart) {
          LLVM_DEBUG(llvm::dbgs() << t << " ");
        }
        LLVM_DEBUG(llvm::dbgs() << "\n");
        return getAsyncTaskIds(dstCh->getSrcOp()) ==
               getAsyncTaskIds(srcCh->getDstOp());
      }
      auto aTasks = getCombinedTasks(alloc);
      auto bTasks = getCombinedTasks(cand);
      LLVM_DEBUG(llvm::dbgs() << "Check combined partitions\n");
      for (auto t : aTasks) {
        LLVM_DEBUG(llvm::dbgs() << t << " ");
      }
      LLVM_DEBUG(llvm::dbgs() << "\n");
      for (auto t : bTasks) {
        LLVM_DEBUG(llvm::dbgs() << t << " ");
      }
      LLVM_DEBUG(llvm::dbgs() << "\n");
      return aTasks == bTasks;
    };

    // buf and cand belong to the same ctrlOp
    auto findUsesInCtrlOp = [&](BufferT *buf, BufferT *cand) -> size_t {
      assert(buf->colOffset == 0);
      size_t maxColOffset = 0;
      for (auto *alloc : buffers) {
        if (!alloc->isOwnerOfSpace && alloc->reuseOwner == buf->reuseOwner &&
            alloc != buf &&
            (sameLoop(alloc) ||
             bufferRange[alloc].intersects(bufferRange[cand]))) {
          maxColOffset =
              std::max(maxColOffset, alloc->colOffset + alloc->colSize);
        }
      }
      return maxColOffset;
    };
    // Make sure we can place cand at colOffset in the buffer owned by
    // reuseOwner.
    auto checkOtherReuses = [&](BufferT *cand, BufferT *reuseOwner,
                                size_t colOffset) -> bool {
      for (auto *alloc : buffers) {
        if (!alloc->isOwnerOfSpace && alloc->reuseOwner == reuseOwner) {
          Interval candSizeRange = {colOffset, colOffset + cand->colSize};
          Interval allocSizeRange = {alloc->colOffset,
                                     alloc->colOffset + alloc->colSize};
          if (bufferRange[alloc].intersects(bufferRange[cand]) &&
              allocSizeRange.intersects(candSizeRange)) {
            LLVM_DEBUG({
              LDBG("checkOtherReuses conflict "
                   << colOffset << " " << alloc->colOffset << " "
                   << cand->colSize << " " << alloc->colSize);
              alloc->owner->dump();
            });
            return false;
          }
        }
      }
      return true;
    };
    auto findReuseSpace = [&](BufferT *cand, BufferT *reuseOwner,
                              unsigned depChainCondition) -> size_t {
      size_t maxColOffset = 0;
      // Try to find the colOffset in this reuseOwner. If there is already a
      // reuse in the same loop, move up colOffset.
      for (auto *alloc : buffers) {
        if (!alloc->isOwnerOfSpace && alloc->reuseOwner == reuseOwner) {
          if (sameLoop(alloc) ||
              bufferRange[alloc].intersects(bufferRange[cand]))
            maxColOffset =
                std::max(alloc->colOffset + alloc->colSize, maxColOffset);
        }
      }
      LDBG("findReuseSpace first pass maxColOffset " << maxColOffset);
      if (maxColOffset + cand->colSize <= reuseOwner->colSize)
        return maxColOffset;
      if (!sameLoop(reuseOwner)) {
        // owner is not live in this ctrlOp
        // If owner is in a different loop, try to find a buffer in this loop
        // where
        // -- colOffset == 0, in this loop, and along the dependency chain
        for (auto *alloc : buffers) {
          if (!alloc->isOwnerOfSpace && alloc->reuseOwner == reuseOwner &&
              alloc->colOffset == 0 && sameLoop(alloc) &&
              alongDependencyChain(alloc->owner, cand->owner,
                                   depChainCondition)) {
            auto tOffset = findUsesInCtrlOp(alloc, cand);
            LLVM_DEBUG({
              LDBG("findUsesInCtrlOp returns " << tOffset);
              alloc->owner->dump();
            });
            if (tOffset + cand->colSize <= alloc->colSize)
              return tOffset;
          }
        }
      }
      return std::numeric_limits<size_t>::max();
    };
    auto getBuffer = [&](Operation *candAlloc) -> BufferT * {
      for (auto *alloc : buffers) {
        if (alloc->owner == candAlloc)
          return alloc;
      }
      return nullptr;
    };
    // Return true if this is the first reuse of a buffer in "ctrlOp" while the
    // owner of the buffer is in a different ctrlOp.
    auto firstReuseOfBuffer = [&](BufferT *cand) -> bool {
      for (auto alloc : allocs) {
        if (cand->owner == alloc.getOperation()) {
          // later allocs are not handled yet.
          break;
        }
        auto *allocBuf = getBuffer(alloc.getOperation());
        if (allocBuf->reuseOwner == cand->reuseOwner)
          return false;
      }
      return true;
    };
    // partitionCondition: used when buffer owner is in different loop
    // depChainCondition: used when buffer owner is in the same loop
    auto findReuseChannel = [&](BufferT *cand, unsigned partitionCondition,
                                unsigned depChainCondition) -> BufferT * {
      for (auto *alloc : buffers) {
        if (alloc->isOwnerOfSpace) {
          LLVM_DEBUG({
            LDBG("check to reuse buffer owned by " << bufferRange[alloc].start()
                                                   << " "
                                                   << bufferRange[alloc].end());
            alloc->owner->dump();
          });
          // The buffer owner owns a set of rows.
          // If alloc and cand are in different loops, we can reuse as
          // long as they have the same partitions.
          // Otherwise, reuse when there is a dependency chain.
          if (!bufferRange[alloc].intersects(bufferRange[cand]) &&
              alloc->colSize >= cand->colSize &&
              ((!sameLoop(alloc) &&
                samePartition(alloc, cand, partitionCondition)) ||
               (sameLoop(alloc) &&
                alongDependencyChain(alloc->owner, cand->owner,
                                     depChainCondition)))) {
            // Make sure there is no liveness overlap with other buffers using
            // the space.
            auto colOffset = findReuseSpace(cand, alloc, depChainCondition);
            if (colOffset == std::numeric_limits<size_t>::max()) {
              LDBG("-- findReuseSpace fails");
              continue;
            }
            if (!checkOtherReuses(cand, alloc, colOffset)) {
              LDBG("-- checkOtherReuses fails");
              continue;
            }
            cand->isOwnerOfSpace = false; // redundant with reuseOwner?
            cand->rowOffset = alloc->rowOffset;
            cand->colOffset = colOffset;
            cand->reuseOwner = alloc;
            LLVM_DEBUG({
              LDBG("set offset to " << cand->rowOffset << " " << cand->colOffset
                                    << " sameLoop " << sameLoop(alloc) << ":");
              cand->owner->dump();
            });
            return alloc;
          }
          LLVM_DEBUG({
            LDBG("can't reuse owner "
                 << bufferRange[alloc].intersects(bufferRange[cand]));
            alloc->owner->dump();
          });
        }
      }
      return nullptr;
    };
    // interferes with all allocated buffers
    auto allInterfere = [&](BufferT *cand) -> bool {
      for (auto *alloc : buffers) {
        if (alloc->rowOffset != std::numeric_limits<size_t>::max()) {
          if (!bufferRange[alloc].intersects(bufferRange[cand]))
            return false;
        }
      }
      return true;
    };
    auto allocateNewSpace = [&](BufferT *cand, bool allocate) -> bool {
      size_t maxRowOffset = 0;
      for (auto *alloc : buffers) {
        if (alloc->rowOffset != std::numeric_limits<size_t>::max()) {
          maxRowOffset =
              std::max(maxRowOffset, alloc->rowOffset + alloc->rowSize);
          LLVM_DEBUG({
            LDBG("\nbuffer is allocated "
                 << alloc->rowOffset << " " << alloc->rowSize << " "
                 << alloc->colOffset << " " << alloc->isOwnerOfSpace);
            alloc->owner->dump();
          });
        }
      }
      if (allocate) {
        cand->rowOffset = maxRowOffset;
        cand->colOffset = 0;
        cand->isOwnerOfSpace = true;
        cand->reuseOffset = 0;
        cand->reuseOwner = cand;
        cand->owner->setAttr(
            "buffer.id",
            IntegerAttr::get(IntegerType::get(cand->owner->getContext(), 32),
                             bufferId));
        ++bufferId;
      }
      if (maxRowOffset + cand->rowSize > 512)
        return false;
      return true;
    };
    auto getBufferId = [&](Operation *op) -> int {
      auto stageAttr = op->getAttrOfType<IntegerAttr>("buffer.id");
      return stageAttr.getInt();
    };

    // Heuristics: num_buffers is one for each alloc
    // If liveness overlaps, we can't reuse the buffer.
    // Heuristics:
    //   if this buffer interferes with all allocated buffers, allocate new
    //   space; reuse buffers
    //   if belongs to the same loop and along the dependency chain
    //   or belongs to different loops and have the same partitions
    //   if there is enough space, allocate new space otherwise, reuse space
    DenseMap<Operation *, Interval<size_t>> bufferSet;
    Operation *candidateAlloc = nullptr;
    SmallVector<Operation *> allocOrder;
    for (auto it = allocs.begin(), e = allocs.end(); it != e; ++it) {
      ttng::TMEMAllocOp alloc = *it;
      auto *candBuf = getBuffer(alloc.getOperation());
      LLVM_DEBUG({
        LDBG("\ntry tmem allocation size "
             << candBuf->rowSize << " " << bufferRange[candBuf].start() << " "
             << bufferRange[candBuf].end());
        alloc.getOperation()->dump();
      });
      // if this is the first buffer to be allocated, allocate new space.
      // get a list of allocated buffers, check if it interferes
      if (allInterfere(candBuf)) {
        LDBG("\nallInterfere");
        bool hasSpace = allocateNewSpace(candBuf, true);
        if (!hasSpace) {
          return alloc.emitError("can't find tmem space: no new space for "
                                 "tmem alloc when all buffers interfere");
        }
      } else {
        auto *reuseBuf = findReuseChannel(candBuf, 2 /*partitionCondition*/,
                                          1 /*depChainCondition*/);
        if (!reuseBuf)
          reuseBuf = findReuseChannel(candBuf, 1 /*partitionCondition*/,
                                      1 /*depChainCondition*/);
        if (reuseBuf) {
          alloc.getOperation()->setAttr(
              "buffer.id",
              IntegerAttr::get(IntegerType::get(alloc->getContext(), 32),
                               getBufferId(reuseBuf->owner)));
          alloc.getOperation()->setAttr(
              "buffer.offset",
              IntegerAttr::get(IntegerType::get(alloc->getContext(), 32),
                               candBuf->colOffset));
        } else {
          if (allocateNewSpace(candBuf, false))
            allocateNewSpace(candBuf, true);
          else {
            return alloc.emitError(
                "can't find tmem space: failed to allocate new space");
          }
        }
      }
      LLVM_DEBUG({
        LDBG("\ntmem allocation " << candBuf->rowOffset << " "
                                  << candBuf->colOffset << " "
                                  << candBuf->isOwnerOfSpace);
        alloc.getOperation()->dump();
      });

      // Initial buffer.copy = 1; post-processing in run() may increase this.
      alloc.getOperation()->setAttr(
          "buffer.copy",
          IntegerAttr::get(IntegerType::get(alloc->getContext(), 32), 1));
    }
    return bufferId;
  }
};
} // namespace triton

//===----------------------------------------------------------------------===//
// Buffer Decision Serialization/Deserialization
//===----------------------------------------------------------------------===//

struct BufferDecision {
  unsigned channelId;
  unsigned bufferId;
  unsigned bufferCopy;
  unsigned bufferOffset;
  bool hasBufferOffset;

  bool operator==(const BufferDecision &other) const {
    return channelId == other.channelId && bufferId == other.bufferId &&
           bufferCopy == other.bufferCopy &&
           bufferOffset == other.bufferOffset &&
           hasBufferOffset == other.hasBufferOffset;
  }

  bool operator!=(const BufferDecision &other) const {
    return !(*this == other);
  }
};

struct BufferDecisionList {
  SmallVector<BufferDecision> decisions;

  bool operator==(const BufferDecisionList &other) const {
    if (decisions.size() != other.decisions.size())
      return false;
    for (size_t i = 0; i < decisions.size(); ++i) {
      if (decisions[i] != other.decisions[i])
        return false;
    }
    return true;
  }

  bool operator!=(const BufferDecisionList &other) const {
    return !(*this == other);
  }
};

static void sortChannelsByProgramOrder(SmallVector<Channel *> &channels) {
  llvm::sort(channels, [](Channel *a, Channel *b) {
    Operation *allocA = a->getAllocOp();
    Operation *allocB = b->getAllocOp();
    if (!allocA || !allocB)
      return a->uniqID < b->uniqID;
    return allocA->isBeforeInBlock(allocB) ||
           (allocA->getBlock() != allocB->getBlock() && a->uniqID < b->uniqID);
  });
}

static BufferDecision extractBufferDecision(Channel *ch) {
  BufferDecision decision;
  decision.channelId = ch->uniqID;
  decision.bufferId = 0;
  decision.bufferCopy = 1;
  decision.bufferOffset = 0;
  decision.hasBufferOffset = false;

  Operation *allocOp = ch->getAllocOp();
  if (!allocOp)
    return decision;

  if (auto attr = allocOp->getAttrOfType<IntegerAttr>("buffer.id"))
    decision.bufferId = attr.getInt();
  if (auto attr = allocOp->getAttrOfType<IntegerAttr>("buffer.copy"))
    decision.bufferCopy = attr.getInt();
  if (auto attr = allocOp->getAttrOfType<IntegerAttr>("buffer.offset")) {
    decision.bufferOffset = attr.getInt();
    decision.hasBufferOffset = true;
  }

  return decision;
}

static void applyBufferDecision(Channel *ch, const BufferDecision &decision) {
  Operation *allocOp = ch->getAllocOp();
  if (!allocOp)
    return;

  auto ctx = allocOp->getContext();
  auto i32Type = IntegerType::get(ctx, 32);

  allocOp->setAttr("buffer.id", IntegerAttr::get(i32Type, decision.bufferId));
  allocOp->setAttr("buffer.copy",
                   IntegerAttr::get(i32Type, decision.bufferCopy));
  if (decision.hasBufferOffset) {
    allocOp->setAttr("buffer.offset",
                     IntegerAttr::get(i32Type, decision.bufferOffset));
  } else {
    allocOp->removeAttr("buffer.offset");
  }
}

BufferDecisionList serializeBufferDecisions(SmallVector<Channel *> &channels) {
  SmallVector<Channel *> sortedChannels(channels.begin(), channels.end());
  sortChannelsByProgramOrder(sortedChannels);

  BufferDecisionList result;
  for (Channel *ch : sortedChannels) {
    result.decisions.push_back(extractBufferDecision(ch));
  }
  return result;
}

LogicalResult deserializeBufferDecisions(SmallVector<Channel *> &channels,
                                         const BufferDecisionList &decisions) {
  SmallVector<Channel *> sortedChannels(channels.begin(), channels.end());
  sortChannelsByProgramOrder(sortedChannels);

  if (sortedChannels.size() != decisions.decisions.size()) {
    LDBG("deserialize failed: channel count mismatch ("
         << sortedChannels.size() << " vs " << decisions.decisions.size()
         << ")");
    return failure();
  }

  for (size_t i = 0; i < sortedChannels.size(); ++i) {
    Channel *ch = sortedChannels[i];
    const BufferDecision &decision = decisions.decisions[i];

    if (ch->uniqID != decision.channelId) {
      LDBG("deserialize failed: channel id mismatch at index "
           << i << " (" << ch->uniqID << " vs " << decision.channelId << ")");
      return failure();
    }

    applyBufferDecision(ch, decision);
  }
  return success();
}

std::string serializeBufferDecisionsToString(const BufferDecisionList &list) {
  llvm::json::Array decisionsArray;
  for (const auto &decision : list.decisions) {
    llvm::json::Object obj;
    obj["channelId"] = static_cast<int64_t>(decision.channelId);
    obj["bufferId"] = static_cast<int64_t>(decision.bufferId);
    obj["bufferCopy"] = static_cast<int64_t>(decision.bufferCopy);
    obj["bufferOffset"] = static_cast<int64_t>(decision.bufferOffset);
    obj["hasBufferOffset"] = decision.hasBufferOffset;
    decisionsArray.push_back(std::move(obj));
  }

  llvm::json::Object root;
  root["version"] = 2;
  root["decisions"] = std::move(decisionsArray);

  std::string result;
  llvm::raw_string_ostream os(result);
  os << llvm::json::Value(std::move(root));
  return result;
}

std::optional<BufferDecisionList>
deserializeBufferDecisionsFromString(StringRef jsonStr) {
  auto parsed = llvm::json::parse(jsonStr);
  if (!parsed) {
    LDBG("JSON parse error: " << llvm::toString(parsed.takeError()));
    return std::nullopt;
  }

  auto *root = parsed->getAsObject();
  if (!root) {
    LDBG("JSON root is not an object");
    return std::nullopt;
  }

  auto version = root->getInteger("version");
  if (!version || (*version != 1 && *version != 2)) {
    LDBG("Unsupported version: " << (version ? *version : -1));
    return std::nullopt;
  }

  auto *decisionsArray = root->getArray("decisions");
  if (!decisionsArray) {
    LDBG("Missing 'decisions' array");
    return std::nullopt;
  }

  BufferDecisionList result;
  for (const auto &item : *decisionsArray) {
    auto *obj = item.getAsObject();
    if (!obj) {
      LDBG("Decision item is not an object");
      return std::nullopt;
    }

    BufferDecision decision;
    auto channelId = obj->getInteger("channelId");
    auto bufferId = obj->getInteger("bufferId");
    auto bufferCopy = obj->getInteger("bufferCopy");
    auto bufferOffset = obj->getInteger("bufferOffset");

    if (!channelId || !bufferId || !bufferCopy || !bufferOffset) {
      LDBG("Missing required field in decision");
      return std::nullopt;
    }

    bool hasRecordedBufferOffset = true;
    if (*version == 2) {
      auto hasBufferOffset = obj->getBoolean("hasBufferOffset");
      if (!hasBufferOffset) {
        LDBG("Missing required field in decision");
        return std::nullopt;
      }
      hasRecordedBufferOffset = *hasBufferOffset;
    }

    decision.channelId = static_cast<unsigned>(*channelId);
    decision.bufferId = static_cast<unsigned>(*bufferId);
    decision.bufferCopy = static_cast<unsigned>(*bufferCopy);
    decision.bufferOffset = static_cast<unsigned>(*bufferOffset);
    decision.hasBufferOffset = hasRecordedBufferOffset;
    result.decisions.push_back(decision);
  }

  return result;
}

//===----------------------------------------------------------------------===//

LogicalResult writeDecisionsToFile(SmallVector<Channel *> &channels,
                                   StringRef filePath) {
  BufferDecisionList decisions = serializeBufferDecisions(channels);
  std::string json = serializeBufferDecisionsToString(decisions);

  std::error_code ec;
  llvm::raw_fd_ostream os(filePath, ec);
  if (ec) {
    LDBG("Failed to open file for writing: " << filePath << " - "
                                             << ec.message());
    return failure();
  }

  os << json;
  LDBG("Wrote buffer decisions to: " << filePath);
  return success();
}

LogicalResult readDecisionsFromFile(SmallVector<Channel *> &channels,
                                    StringRef filePath) {
  auto bufferOrErr = llvm::MemoryBuffer::getFile(filePath);
  if (!bufferOrErr) {
    LDBG("Failed to open file for reading: "
         << filePath << " - " << bufferOrErr.getError().message());
    return failure();
  }

  StringRef content = (*bufferOrErr)->getBuffer();
  auto decisions = deserializeBufferDecisionsFromString(content);
  if (!decisions) {
    LDBG("Failed to parse decisions from file: " << filePath);
    return failure();
  }

  if (failed(deserializeBufferDecisions(channels, *decisions))) {
    LDBG("Failed to apply decisions from file: " << filePath);
    return failure();
  }

  LDBG("Applied buffer decisions from: " << filePath);
  return success();
}

// Text summary (grep prefix "[ws-summary]") that makes the SMEM/TMEM dataflow
// legible without the .dot graph: (A) key ops per partition with their value
// names, and (B) each buffer's producer-partition -> consumer-partition(s)
// edge. Shown under -debug-only=nvgpu-ws-memory-planner.
static void dumpPartitionAndBufferSummary(triton::FuncOp funcOp,
                                          SmallVector<Channel *> &channels) {
  // Partition type names (best-effort; falls back to "?" when absent).
  // The `ttg.partition.types` array lives on the warp-specialized scf.for.
  SmallVector<std::string> ptypes;
  Attribute typesAttr = funcOp->getAttr("ttg.partition.types");
  if (!typesAttr)
    funcOp.walk([&](Operation *op) {
      if (auto a = op->getAttr("ttg.partition.types")) {
        typesAttr = a;
        return WalkResult::interrupt();
      }
      return WalkResult::advance();
    });
  if (auto arr = dyn_cast_or_null<ArrayAttr>(typesAttr))
    for (Attribute a : arr)
      if (auto s = dyn_cast<StringAttr>(a))
        ptypes.push_back(s.str());
  auto taskStr = [&](int t) -> std::string {
    std::string ty = (t >= 0 && (size_t)t < ptypes.size()) ? ptypes[t] : "?";
    return "task" + std::to_string(t) + "(" + ty + ")";
  };

  // Stable per-op id (program order) so Section A and Section B
  // cross-reference: an op#N in A is the same op referenced as srcOp/dstOp op#N
  // in B.
  DenseMap<Operation *, unsigned> opId;
  unsigned nextId = 0;
  funcOp.walk<WalkOrder::PreOrder>([&](Operation *op) { opId[op] = nextId++; });
  auto opRef = [&](Operation *op) -> std::string {
    if (!op)
      return "op#?";
    auto it = opId.find(op);
    return it != opId.end() ? ("op#" + std::to_string(it->second)) : "op#?";
  };
  auto forRef = [&](Operation *op) -> std::string {
    if (!op)
      return "-";
    auto f = op->template getParentOfType<scf::ForOp>();
    return f ? opRef(f.getOperation()) : std::string("-");
  };

  // Loops (scf.for): op id, nesting depth, enclosing loop, partition set.
  LDBG("[ws-summary] ==== loops (scf.for) ====");
  funcOp.walk([&](scf::ForOp forOp) {
    unsigned depth = 0;
    for (Operation *p = forOp->getParentOp(); p; p = p->getParentOp())
      if (isa<scf::ForOp>(p))
        depth++;
    std::string tasks;
    for (int t : getAsyncTaskIds(forOp.getOperation()))
      tasks += std::to_string(t) + ",";
    LDBG("[ws-summary] " << opRef(forOp.getOperation()) << " scf.for depth="
                         << depth << " parent=" << forRef(forOp.getOperation())
                         << " tasks={" << tasks << "}");
  });

  // (A) key ops per partition, with op id, enclosing for, and value name.
  LDBG("[ws-summary] ==== partition -> key ops (op# in for#) ====");
  std::map<int, SmallVector<std::string>> byTask;
  funcOp.walk([&](Operation *op) {
    StringRef n = op->getName().getStringRef();
    bool key = isa<ttng::MMAv5OpInterface, ttng::TMEMAllocOp, ttng::TMEMLoadOp,
                   ttng::TMEMStoreOp, ttg::LocalAllocOp, ttg::LocalStoreOp,
                   ttg::LocalLoadOp, ttg::MemDescTransOp>(op) ||
               n.contains("descriptor_load") || n.contains("async_tma") ||
               n == "math.exp2" || n == "arith.truncf";
    if (!key)
      return;
    auto ids = getAsyncTaskIds(op);
    if (ids.empty())
      return;
    std::string label = opRef(op) + " in " + forRef(op) + "  " + n.str();
    std::string nm = getLocName(op);
    if (!nm.empty())
      label += " \"" + nm + "\"";
    for (int t : ids)
      byTask[t].push_back(label);
  });
  for (auto &[t, ops] : byTask) {
    LDBG("[ws-summary] " << taskStr(t) << ":");
    for (auto &o : ops)
      LDBG("[ws-summary]     " << o);
  }

  // (B) per-buffer producer-partition -> consumer-partition(s), with op ids.
  LDBG("[ws-summary] ==== buffers: producer-partition -> consumer-partition(s) "
       "====");
  for (Channel *ch : channels) {
    bool tmem = ch->channelKind == DataChannelKind::TMEM ||
                ch->channelKind == DataChannelKind::TMEMAlloc;
    Operation *alloc = ch->getAllocOp();
    std::string name = alloc ? getLocName(alloc) : std::string("?");
    std::string bid = "?";
    if (alloc)
      if (auto a = alloc->getAttrOfType<IntegerAttr>("buffer.id"))
        bid = std::to_string(a.getInt());
    // Size: SMEM in bytes; TMEM in columns x rows plus its buffer.offset
    // (the reuse column offset within the buffer.id's owner).
    std::string sizeStr;
    if (auto sAlloc = dyn_cast_or_null<ttg::LocalAllocOp>(alloc)) {
      sizeStr = " bytes=" + std::to_string(getSmemAllocSizeBytes(sAlloc));
    } else if (auto tAlloc = dyn_cast_or_null<ttng::TMEMAllocOp>(alloc)) {
      ttng::TMemAllocation sz = ttng::getTmemAllocSizes(tAlloc.getType());
      sizeStr = " cols=" + std::to_string(sz.numCols) +
                " rows=" + std::to_string(sz.numRows);
      if (auto off = alloc->getAttrOfType<IntegerAttr>("buffer.offset"))
        sizeStr += " colOffset=" + std::to_string(off.getInt());
    }
    std::string cons;
    for (int c : ch->relation.second)
      cons += taskStr(c) + " ";
    Operation *srcOp = ch->getSrcOp();
    Operation *dstOp = ch->getDstOp();
    std::string src =
        srcOp ? (opRef(srcOp) + " " + srcOp->getName().getStringRef().str())
              : std::string("op#? ?");
    std::string dst =
        dstOp ? (opRef(dstOp) + " " + dstOp->getName().getStringRef().str())
              : std::string("op#? ?");
    LDBG("[ws-summary] " << (tmem ? "tmem" : "smem") << " \"" << name
                         << "\" id=" << bid << sizeStr << " ch#" << ch->uniqID
                         << " alloc=" << opRef(alloc) << "  "
                         << taskStr(ch->relation.first) << " -> " << cons << "("
                         << src << " -> " << dst << ")");
  }
}

// Step 9 (TMEM, docs §6): TMEM allocation via the plan-space search. Runs the
// beam with the TmemPacker (time-multiplexed, liveness-disjoint column reuse),
// then stamps buffer.id/buffer.copy=1/buffer.offset on the TMEM allocs. The
// largest member of each block owns the space; the rest reuse it at column
// offset 0 (legal because their liveness is disjoint). Copies are pinned to 1
// (non-accumulator TMEM multi-copy is not yet legal; accumulator per-outer-tile
// multi-buffering is not applied here — a perf-only difference on persistent
// kernels). Returns true if it handled allocation; false means the caller
// should run the heuristic planner.
//
// Falls back (returns false) for scaled MMA (needs scale-column reservation)
// and subtiled regions, which the search does not model.
static bool allocateTmemBuffersViaSearch(triton::FuncOp funcOp,
                                         SmallVector<Channel *> &channels,
                                         unsigned &bufferId) {
  bool fallback = false;
  funcOp->walk([&](Operation *op) {
    if (isa<ttng::TCGen5MMAScaledOp, ttng::SubtiledRegionOp>(op))
      fallback = true;
  });
  if (fallback) {
    LDBG("TMEM plan-search: unmodeled feature present, falling back");
    return false;
  }

  TmemBufferModel model(funcOp, channels);
  if (model.buffers().empty())
    return false;

  auto ordering = wsplan::createOrderingPolicy("liveness");
  auto packer = wsplan::createTmemPacker(model);
  auto cost = wsplan::createLatencyCostModel(model, getModuloII(funcOp));
  auto copies = wsplan::createGreedyCopySolver();
  auto validator = wsplan::createStaticCopySafetyValidator();
  wsplan::Budget budget;
  // Coarse over-approximation, not a physical row count: this pre-gate sums
  // each block's row footprint, but the real allocator (allocateTMemAllocs2)
  // packs blocks along columns across 2 row groups of 64. 512 keeps the gate
  // loose; exact feasibility is enforced by the downstream allocator.
  budget.tmemRows = 512;
  budget.tmemCols = 512;

  unsigned topK = getMemPlanTopK();
  auto plans =
      wsplan::beamSearch(model, *ordering, *packer, *cost, *copies, *validator,
                         budget, /*W=*/std::max(16u, topK), /*K=*/topK);
  if (plans.empty()) {
    LDBG("TMEM plan-search: no plan found, falling back");
    return false;
  }

  // TMEM copies are pinned to 1 (non-accumulator multi-copy is not yet legal).
  // The generic CopySolver's footprint model is copy-agnostic for TMEM and may
  // inflate blk.copies; normalize to 1 so the dump and emission agree.
  for (wsplan::Plan &p : plans)
    for (wsplan::Block &blk : p.blocks)
      blk.copies = 1;

  dumpMemPlans(plans, "tmem", bufferId);
  const wsplan::Plan &plan =
      plans[std::min<size_t>(getMemPlanPick(funcOp), plans.size() - 1)];
  auto *ctx = funcOp.getContext();
  auto i32 = IntegerType::get(ctx, 32);

  for (const wsplan::Block &blk : plan.blocks) {
    unsigned id = bufferId++;
    // Owner = largest member (rows*cols); reusers fit within it at offset 0.
    SmallVector<wsplan::BufferId> members(blk.members.begin(),
                                          blk.members.end());
    llvm::stable_sort(members, [&](wsplan::BufferId a, wsplan::BufferId b) {
      auto fa = model.size(a), fb = model.size(b);
      return static_cast<uint64_t>(fa.rows) * fa.cols >
             static_cast<uint64_t>(fb.rows) * fb.cols;
    });
    for (size_t i = 0; i < members.size(); ++i) {
      Operation *alloc = model.allocOpFor(members[i]);
      alloc->setAttr("buffer.id", IntegerAttr::get(i32, id));
      alloc->setAttr("buffer.copy", IntegerAttr::get(i32, 1));
      if (i > 0)
        alloc->setAttr("buffer.offset", IntegerAttr::get(i32, 0));
    }
    LDBG("TMEM plan-search: block id=" << id << " members=" << members.size());
  }
  return true;
}

static bool isRewrittenBySplitLoad(tt::SplitOp split,
                                   SmallVectorImpl<Operation *> &chainCvts,
                                   bool fromOuterSplit, unsigned depth);

// Whether every use of `v`, looking through single-use layout conversions, is
// a local_store/local_alloc (which absorb the per-subtile conversion
// TMemSplitLoadPattern creates) or the reshape of a nested split that the
// pattern also rewrites. Every use must be in loop stage `stage`: a use in
// another stage reads the value through a loop-carried value after
// pipelining, so the per-subtile conversion would not fold into it. Appends
// the conversions it looks through to `chainCvts`, which is only meaningful
// when it returns true.
static bool feedsOnlySmemOrSplitLoad(Value v,
                                     SmallVectorImpl<Operation *> &chainCvts,
                                     int stage, unsigned depth) {
  for (Operation *user : v.getUsers()) {
    if (getLoopStage(user) != stage)
      return false;
    if (isa<ttg::LocalStoreOp, ttg::LocalAllocOp>(user))
      continue;
    if (auto cvt = dyn_cast<ttg::ConvertLayoutOp>(user)) {
      if (!cvt->hasOneUse() ||
          !feedsOnlySmemOrSplitLoad(cvt.getResult(), chainCvts, stage, depth))
        return false;
      chainCvts.push_back(cvt);
      continue;
    }
    // Find the nested split this reshape feeds; isRewrittenBySplitLoad checks
    // the chain back to `v`.
    auto reshape = dyn_cast<tt::ReshapeOp>(user);
    if (!reshape || !reshape->hasOneUse())
      return false;
    auto trans = dyn_cast<tt::TransOp>(*reshape->user_begin());
    if (!trans || !trans->hasOneUse())
      return false;
    Operation *next = *trans->user_begin();
    while (auto cvt = dyn_cast<ttg::ConvertLayoutOp>(next)) {
      if (!cvt->hasOneUse())
        return false;
      next = *cvt->user_begin();
    }
    auto inner = dyn_cast<tt::SplitOp>(next);
    if (!inner || !isRewrittenBySplitLoad(inner, chainCvts,
                                          /*fromOuterSplit=*/true, depth + 1))
      return false;
  }
  return true;
}

// Whether TMemSplitLoadPattern will rewrite `split` into per-subtile TMEM
// loads, removing the layout conversions on the chain, which are appended to
// `chainCvts` (only meaningful when it returns true). Uses the pattern's own
// matcher, and additionally requires:
// - every conversion, reshape and trans on the chain to have one use, since
//   the pattern leaves an op with other users in place;
// - the whole chain to be in one partition, since a cross-partition channel
//   would hide the tmem_load;
// - the whole chain and the subtile users to be in one loop stage, since a
//   value crossing stages is carried through the loop after pipelining.
// A nested split (`fromOuterSplit`) is fed by a result of an outer split that
// the pattern rewrites into a tmem_load first.
static bool isRewrittenBySplitLoad(tt::SplitOp split,
                                   SmallVectorImpl<Operation *> &chainCvts,
                                   bool fromOuterSplit, unsigned depth) {
  if (depth > 3)
    return false;
  auto match = ttng::matchTMemSplitLoad(split);
  if (!match)
    return false;
  Operation *producer = match->reshapeSrc.getDefiningOp();
  if (!match->tmemLoad &&
      !(fromOuterSplit && isa_and_nonnull<tt::SplitOp>(producer)))
    return false;
  if (!match->trans->hasOneUse() || !match->reshape->hasOneUse() ||
      llvm::any_of(match->cvts,
                   [](ttg::ConvertLayoutOp cvt) { return !cvt->hasOneUse(); }))
    return false;
  // Deliberately conservative: the pattern checks the warp count of the
  // tmem_load's partition, but partition warp counts are not assigned at
  // planning time, so this checks the module warp count the producer sees now.
  // tritongpu-optimize-partition-warps only halves a partition's warps and
  // keeps at least 4 for a partition with a tmem_load (getMinWarpsForOp), so
  // a module count that passes here also passes for the partition.
  if (!ttng::isTMemSplitLoadNumWarps(ttg::lookupNumWarps(producer)))
    return false;
  SmallVector<Operation *> chainOps(match->cvts.begin(), match->cvts.end());
  chainOps.append({match->trans, match->reshape, producer});
  auto taskIds = getAsyncTaskIds(split);
  int stage = getLoopStage(split);
  if (llvm::any_of(chainOps, [&](Operation *op) {
        return getAsyncTaskIds(op) != taskIds || getLoopStage(op) != stage;
      }))
    return false;
  SmallVector<Operation *> cvts(match->cvts.begin(), match->cvts.end());
  for (Value result : split->getResults())
    if (!feedsOnlySmemOrSplitLoad(result, cvts, stage, depth))
      return false;
  chainCvts.append(cvts.begin(), cvts.end());
  return true;
}

// Op scratch (layout conversions, reductions, ...) is placed by
// AllocateSharedMemoryNv after planning, and the planned buffers are live from
// function entry through the warp_specialize. Reserve one slot sized to the
// largest single op scratch, skipping scratch after the last WS loop (the
// planned buffers are dead by then). Conversions on an epilogue subtiling
// chain that TMemSplitLoadPattern rewrites into per-subtile TMEM loads are
// skipped when the subtiles only feed SMEM in the same partition and loop
// stage. This is an approximation: it
// over-reserves when a later pass shrinks or drops the op
// (tritongpu-optimize-partition-warps), and under-reserves when several
// partitions have scratch, since scratch in different warp_specialize regions
// interferes. An under-reservation fails at launch and Inductor falls back to
// num_stages=1.
// TODO: size it exactly, with helpers shared with
// tritongpu-optimize-partition-warps, canonicalization and
// AllocateSharedMemoryNv.
static uint64_t estimateOpScratchBytes(triton::FuncOp funcOp) {
  // Size it with the same function AllocateSharedMemoryNv uses (the generic
  // one, which over-sizes layout conversions, only for IR without a CUDA
  // target).
  auto mod = funcOp->getParentOfType<ModuleOp>();
  auto target = mod->getAttrOfType<StringAttr>(ttg::AttrTargetName);
  std::optional<triton::NVIDIA::TargetInfo> targetInfo;
  triton::AllocationAnalysisScratchSizeFn scratchSizeFn =
      triton::defaultAllocationAnalysisScratchSizeFn;
  if (target && target.getValue().starts_with("cuda:")) {
    targetInfo.emplace(getNVIDIAComputeCapability(mod));
    scratchSizeFn = ttng::getNvidiaAllocationAnalysisScratchSizeFn(*targetInfo);
  }

  auto topLevelAncestor = [&](Operation *op) {
    while (op->getParentOp() != funcOp.getOperation())
      op = op->getParentOp();
    return op;
  };
  Operation *lastWSAnchor = nullptr;
  funcOp->walk([&](LoopLikeOpInterface loop) {
    if (!loop->hasAttr(tt::kWarpSpecializeAttrName))
      return;
    Operation *anchor = topLevelAncestor(loop);
    if (!lastWSAnchor || lastWSAnchor->isBeforeInBlock(anchor))
      lastWSAnchor = anchor;
  });
  if (!lastWSAnchor)
    return 0;

  DenseSet<Operation *> splitLoadCvts;
  funcOp->walk([&](tt::SplitOp split) {
    SmallVector<Operation *> chainCvts;
    if (isRewrittenBySplitLoad(split, chainCvts, /*fromOuterSplit=*/false,
                               /*depth=*/0))
      splitLoadCvts.insert(chainCvts.begin(), chainCvts.end());
  });

  uint64_t peak = 0;
  funcOp->walk([&](Operation *op) {
    // Tensor-map scratch is reserved separately.
    if (isa<ttng::TensormapCreateOp>(op))
      return;
    // TMemSplitLoadPattern removes conversions on a subtiling chain.
    if (splitLoadCvts.contains(op))
      return;
    // Canonicalization folds a conversion into local_store/local_alloc users.
    if (auto cvt = dyn_cast<ttg::ConvertLayoutOp>(op);
        cvt && !cvt->use_empty() &&
        llvm::all_of(cvt->getUsers(), [](Operation *user) {
          return isa<ttg::LocalStoreOp, ttg::LocalAllocOp>(user);
        }))
      return;
    uint64_t bytes = scratchSizeFn(op);
    if (bytes <= peak || lastWSAnchor->isBeforeInBlock(topLevelAncestor(op)))
      return;
    peak = bytes;
    LDBG("auxiliary op scratch: " << bytes << " bytes for " << *op);
  });
  LDBG("auxiliary op scratch: reserving " << peak << " bytes");
  return peak;
}

// Reserve a conservative allowance for barriers, captures, tensor-map and op
// scratch created after SMEM planning.
static unsigned estimateAuxiliarySmemBytes(
    triton::FuncOp funcOp,
    const SmallVectorImpl<std::unique_ptr<Channel>> &channels,
    unsigned numBuffers) {
  constexpr uint64_t barrierBytesPerSlot = 8;
  // Each barrier array is captured as rank-2 memdesc metadata.
  constexpr uint64_t barrierCaptureBytesPerArray = 16;
  constexpr uint64_t tensorMapBytesPerOp = 128;
  // Allow one optional staging-reuse full/empty token pair.
  uint64_t numBarrierSlots = 2;
  uint64_t numBarrierArrays = 2;
  uint64_t captureBytes = 0;
  auto addCaptureBytes = [&](Type type) {
    if (isa<IntegerType, FloatType, tt::PointerType, tt::TensorDescInterface,
            ttg::MemDescType, RankedTensorType>(type))
      captureBytes += ttg::getSharedMemorySize(type);
  };
  DenseSet<Operation *> seenAllocs;
  for (const auto &channel : channels) {
    uint64_t barrierDepth = std::max(numBuffers, channel->getNumBuffers());
    // A channel can have one producer barrier. Each consumer can require a
    // full/empty token pair and an inline completion barrier.
    uint64_t channelArrays = 1 + 3 * channel->relation.second.size();
    // Operand-D TMEM hazards can require an additional guard token pair.
    if (channel->channelKind == DataChannelKind::TMEMAlloc)
      channelArrays += 2;
    numBarrierSlots += channelArrays * barrierDepth;
    numBarrierArrays += channelArrays;

    Operation *alloc = channel->getAllocOp();
    if (alloc && alloc->getNumResults() == 1 && seenAllocs.insert(alloc).second)
      addCaptureBytes(alloc->getResult(0).getType());
  }
  for (BlockArgument arg : funcOp.getArguments())
    addCaptureBytes(arg.getType());

  uint64_t tensorMapScratchBytes = 0;
  funcOp->walk([&](ttng::TensormapCreateOp) {
    tensorMapScratchBytes += tensorMapBytesPerOp;
  });

  uint64_t opScratchBytes = estimateOpScratchBytes(funcOp);

  uint64_t totalBytes = numBarrierSlots * barrierBytesPerSlot *
                            triton::gpu::lookupNumCTAs(funcOp) +
                        numBarrierArrays * barrierCaptureBytesPerArray +
                        captureBytes + tensorMapScratchBytes + opScratchBytes;
  return static_cast<unsigned>(
      std::min<uint64_t>(totalBytes, std::numeric_limits<unsigned>::max()));
}

// The default argument for `options` is declared in
// WarpSpecializationPipeline.h (the single declaration site); it must not be
// repeated on the definition.
LogicalResult doMemoryPlanner(triton::FuncOp funcOp, unsigned numBuffers,
                              unsigned smemBudget,
                              const MemoryPlannerOptions &options) {

  // Step 1: collect all communications between producers and consumers.
  SmallVector<std::unique_ptr<Channel>> channelsOrigin;
  collectAllocChannels(channelsOrigin, funcOp);
  SmallVector<Channel *> channels;
  for (const auto &c : channelsOrigin) {
    // Skip guard channels (isSameIterGuard) — they are auxiliary
    // synchronization channels used by the code partition pass and
    // should not influence memory planning decisions.
    if (c->channelKind == DataChannelKind::TMEMAlloc) {
      auto *tmemCh = static_cast<ttng::TmemAllocChannel *>(c.get());
      if (tmemCh->isSameIterGuard)
        continue;
    }
    channels.push_back(c.get());
  }
  if (channels.empty()) {
    return success();
  }
  for (auto *ch : channels) {
    LLVM_DEBUG({
      LDBG("\nchannel with allocOp: " << static_cast<int>(ch->channelKind)
                                      << " " << ch->uniqID << " ");
      ch->getAllocOp()->dump();
    });
    if (ch->channelKind == DataChannelKind::TMEMAlloc) {
      ttng::TmemAllocChannel *TheCh = static_cast<ttng::TmemAllocChannel *>(ch);
      LDBG("channel type TMEM" << TheCh->isOperandD << " "
                               << TheCh->isOperandDNoAcc);
    }
  }

  // If a read decision file is provided, apply decisions from file instead of
  // running the planner.
  if (!options.readDecisionFile.empty()) {
    if (failed(readDecisionsFromFile(channels, options.readDecisionFile))) {
      return failure();
    }
    LDBG("Skipping memory planner - using decisions from file");
    return success();
  }

  // Step 2: figure out smem/tmem sizes and liveness.
  // If two buffers are sharing a multi-staged alloc, the liveness can overlap,
  // otherwise, the liveness can't overlap.

  // Check for per-loop SMEM allocation attributes on the WS loop.
  // These override the pass-level defaults, following the same pattern
  // as tt.tmem_alloc_algo.
  // Env override so every caller (combined WarpSpecialization pass and the
  // standalone memory-planner pass) can enable the search for the correctness
  // suite without threading a new option through the Python pipeline.
  bool smemPlanSearch = options.smemPlanSearch ||
                        triton::tools::getBoolEnv("TRITON_WS_SMEM_PLAN_SEARCH");

  int effectiveSmemAllocAlgo = options.smemAllocAlgo;
  unsigned effectiveSmemBudget = smemBudget;
  bool effectiveSmemCircularReuse = options.smemCircularReuse;
  bool effectiveSmemOperandRingFirst = false;
  bool hasSmemAllocAlgoAttr = false;
  funcOp->walk([&](LoopLikeOpInterface wsLoop) {
    if (!wsLoop->hasAttr(tt::kWarpSpecializeAttrName))
      return;
    // Walk from the WS loop up through parent loops, collecting attributes.
    // CLC persistent loops remain scf.while here, while countable loops are
    // commonly represented as scf.for. The innermost WS loop has priority.
    SmallVector<Operation *> loopChain;
    for (Operation *loop = wsLoop; loop; loop = loop->getParentOp())
      if (isa<LoopLikeOpInterface>(loop))
        loopChain.push_back(loop);
    // Apply from outermost to innermost (innermost wins).
    for (auto it = loopChain.rbegin(); it != loopChain.rend(); ++it) {
      Operation *loop = *it;
      if (auto attr = loop->getAttrOfType<IntegerAttr>("tt.smem_alloc_algo")) {
        effectiveSmemAllocAlgo = attr.getInt();
        hasSmemAllocAlgoAttr = true;
      }
      if (auto attr = loop->getAttrOfType<IntegerAttr>("tt.smem_budget"))
        effectiveSmemBudget = static_cast<unsigned>(attr.getInt());
      if (auto attr = loop->getAttrOfType<BoolAttr>("tt.smem_circular_reuse"))
        effectiveSmemCircularReuse = attr.getValue();
      if (auto attr =
              loop->getAttrOfType<BoolAttr>("tt.smem_operand_ring_first"))
        effectiveSmemOperandRingFirst = attr.getValue();
    }
  });
  if (effectiveSmemOperandRingFirst && effectiveSmemAllocAlgo != 1)
    funcOp.emitRemark() << "tt.smem_operand_ring_first is ignored with "
                           "tt.smem_alloc_algo="
                        << effectiveSmemAllocAlgo;

  unsigned bufferId;
  if (effectiveSmemAllocAlgo == 1) {
    unsigned auxiliarySmemBytes =
        options.reserveAuxiliarySmem
            ? estimateAuxiliarySmemBytes(funcOp, channelsOrigin, numBuffers)
            : 0;
    if (effectiveSmemBudget <= auxiliarySmemBytes) {
      funcOp.emitError() << "estimated auxiliary shared-memory allocation ("
                         << auxiliarySmemBytes
                         << " bytes) exhausts the shared-memory budget ("
                         << effectiveSmemBudget << " bytes)";
      return failure();
    }
    effectiveSmemBudget -= auxiliarySmemBytes;
    // New WSBuffer-based SMEM allocation (Phases 1-5).
    LDBG("using SMEM allocation algorithm 1 (WSBuffer-based)"
         << (hasSmemAllocAlgoAttr ? "" : "; default when not specified")
         << " smemBudget=" << effectiveSmemBudget
         << " auxiliarySmemBytes=" << auxiliarySmemBytes
         << " smemCircularReuse=" << effectiveSmemCircularReuse);
    // Parse channel annotations from MMA ops for SMEM pre-assignment.
    auto mmaAnnotations = parseChannelAnnotations(funcOp);
    DenseMap<Operation *, ChannelAnnotation> smemAllocAnnotations;
    // Compute the max buffer ID across ALL annotations (SMEM + TMEM) so
    // that non-pinned SMEM buffers get IDs that don't collide with any
    // annotated buffer in either namespace.
    unsigned annotationMaxId = 0;
    if (!mmaAnnotations.empty()) {
      smemAllocAnnotations =
          buildAllocToAnnotationMap(channels, mmaAnnotations);
      for (auto &[key, ann] : mmaAnnotations)
        if (ann.hasBufferPin)
          annotationMaxId = std::max(annotationMaxId, ann.bufferId + 1);
    }

    bufferId =
        smemPlanSearch
            ? allocateSmemBuffersViaSearch(
                  funcOp, channels, numBuffers, effectiveSmemBudget,
                  effectiveSmemCircularReuse, effectiveSmemOperandRingFirst,
                  smemAllocAnnotations, annotationMaxId)
            : allocateSmemBuffers(
                  funcOp, channels, numBuffers, effectiveSmemBudget,
                  effectiveSmemCircularReuse, effectiveSmemOperandRingFirst,
                  smemAllocAnnotations, annotationMaxId);
    if (funcOp->hasAttr("ttg.ws_memory_plan_invalid")) {
      funcOp->removeAttr("ttg.ws_memory_plan_invalid");
      return failure();
    }
  } else {
    // Original SMEM allocation.
    LDBG("using SMEM allocation algorithm 0 (original)");
    Allocation allocation;
    triton::MemoryPlanner planner(funcOp, &allocation, &channels);
    if (failed(planner.run(numBuffers)))
      return failure();
    bufferId = planner.getLastBufferId();
    LLVM_DEBUG(funcOp.dump());
    LLVM_DEBUG(planner.dumpBuffers());
  }

  // Phase 4 keeps unaligned TMA landing buffers single-buffered, but a floor or
  // annotation (or the original algorithm) can still give one several copies;
  // every odd copy is then misaligned. Say so at compile time.
  funcOp->walk([&](ttg::LocalAllocOp alloc) {
    auto copies = alloc->getAttrOfType<IntegerAttr>("buffer.copy");
    if (copies && copies.getInt() > 1 &&
        isUnalignedTMALoadSlot(alloc, getSmemAllocSizeBytes(alloc), channels))
      alloc.emitWarning()
          << "TMA landing buffer \"" << getLocName(alloc) << "\" ("
          << getSmemAllocSizeBytes(alloc) << "B) has " << copies.getInt()
          << " copies but is not a multiple of its TMA alignment; copies "
             "after the first are misaligned";
  });

  // Dump combined key ops + channel graph (side by side visualization)
  // Note: Placed before MemoryPlannerTmem to visualize state even if TMEM
  // allocation fails
  LLVM_DEBUG({
    llvm::dbgs() << "\n[doMemoryPlanner] Combined visualization:\n";
    dumpCombinedGraph(channelsOrigin, funcOp, llvm::dbgs());
  });

  // Dump to file if TRITON_DUMP_WS_GRAPHS is set
  if (auto dumpDir = getGraphDumpDir()) {
    int id = graphDumpCounter++;
    std::string filename =
        *dumpDir + "/combined_graph_" + std::to_string(id) + ".dot";
    std::ofstream ofs(filename);
    if (ofs.is_open()) {
      llvm::raw_os_ostream os(ofs);
      dumpCombinedGraph(channelsOrigin, funcOp, os);
      llvm::errs() << "Dumped combined graph to: " << filename << "\n";
    }
  }

  {
    bool tmemHandled = smemPlanSearch &&
                       allocateTmemBuffersViaSearch(funcOp, channels, bufferId);
    if (!tmemHandled) {
      Allocation allocation;
      triton::MemoryPlannerTmem planner(funcOp, &allocation, &channels);
      if (failed(planner.run(bufferId)))
        return failure();
    }
  }

  // If a write decision file is provided, serialize decisions to file.
  if (!options.writeDecisionFile.empty()) {
    if (failed(writeDecisionsToFile(channels, options.writeDecisionFile))) {
      return failure();
    }
  }

  // Emit the text summary after planning so buffer.id is populated.
  LLVM_DEBUG(dumpPartitionAndBufferSummary(funcOp, channels));

  // allocateTMem(funcOp, channels, bufferId);
  return success();
}

#define GEN_PASS_DEF_NVGPUTESTWSMEMORYPLANNER
#include "nvidia/hopper/include/Transforms/Passes.h.inc"

class NVGPUTestWSMemoryPlannerPass
    : public impl::NVGPUTestWSMemoryPlannerBase<NVGPUTestWSMemoryPlannerPass> {
public:
  using impl::NVGPUTestWSMemoryPlannerBase<
      NVGPUTestWSMemoryPlannerPass>::NVGPUTestWSMemoryPlannerBase;

  void runOnFuncOp(triton::FuncOp funcOp) {
    if (numBuffers >= 1 || !readDecisionFile.empty()) {
      if (failed(doConvertDescriptorLoadsToNVWS(funcOp))) {
        signalPassFailure();
        return;
      }
      MemoryPlannerOptions options;
      options.readDecisionFile = readDecisionFile;
      options.writeDecisionFile = writeDecisionFile;
      options.smemAllocAlgo = smemAllocAlgo;
      options.smemCircularReuse = smemCircularReuse;
      options.smemPlanSearch = smemPlanSearch;
      options.reserveAuxiliarySmem = reserveAuxiliarySmem;
      if (failed(doMemoryPlanner(funcOp, numBuffers, smemBudget, options)))
        signalPassFailure();
    }
  }

  void runOnOperation() override {
    getOperation()->walk([&](triton::FuncOp funcOp) { runOnFuncOp(funcOp); });
  }
};

} // namespace mlir
