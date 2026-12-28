#include "triton/Analysis/Allocation.h"

#include <algorithm>
#include <limits>

#include "mlir/Analysis/Liveness.h"
#include "mlir/Interfaces/ControlFlowInterfaces.h"
#include "mlir/Support/LLVM.h"
#include "triton/Analysis/Alias.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/Triton/IR/Utility.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonNvidiaGPU/IR/Dialect.h"
#include "triton/Tools/GenericSwizzling.h"
#include "triton/Tools/LayoutUtils.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/raw_ostream.h"

#define DEBUG_TYPE "allocation-shared-memory"
#define DBGS() (llvm::dbgs() << "[" DEBUG_TYPE "]: ")
#define LDBG(X) LLVM_DEBUG(DBGS() << X << "\n")

// Returns partition index when partitionSize > 0, otherwise returns 0.
static size_t getPartitionIndex(size_t offset, size_t partitionSize) {
  if (partitionSize == 0)
    return 0;
  return offset / partitionSize;
}

namespace ttng = mlir::triton::nvidia_gpu;
namespace ttg = mlir::triton::gpu;

// The replicas of a replicated `ttg.warp_specialize` partition run the same
// ops at the same time, so the buffers of those ops hold one copy per replica,
// each `alignTo(bytes, alignment)` bytes apart.
static int64_t getReplicatedSize(mlir::Operation *op, int64_t bytes,
                                 size_t alignment) {
  int numReplicas = ttg::lookupNumReplicas(op);
  if (numReplicas == 1)
    return bytes;
  return llvm::alignTo(bytes, alignment) * numReplicas;
}

namespace mlir {

//===----------------------------------------------------------------------===//
// Shared Memory Allocation Analysis
//===----------------------------------------------------------------------===//
namespace triton {

unsigned getNumScratchElemsSwizzledCvt(const LinearLayout &srcLayout,
                                       const LinearLayout &dstLayout,
                                       int bitwidth, int numBanks,
                                       gpu::LocalMemOpTile srcTile,
                                       gpu::LocalMemOpTile dstTile) {
  auto *ctx = srcLayout.getInDimNames().begin()->getContext();
  auto srcLayoutNoBroadcast =
      actionRemoveBroadcastedRegs(srcLayout).apply(srcLayout);
  auto dstLayoutNoBroadcast =
      actionRemoveBroadcastedRegs(dstLayout).apply(dstLayout);
  auto smem =
      gpu::optimalSwizzlingLdSt(srcLayoutNoBroadcast, dstLayoutNoBroadcast,
                                bitwidth, numBanks, srcTile, dstTile);
  auto reps = smem.getInDimSize(StringAttr::get(ctx, "reps"));
  // The smem has the same CGA layout as srcLayout, so use that instead.
  // Remove the number of elements duplicated in the CGA layout.
  auto nBlocks = product(triton::gpu::getCTASplitNum(
      gpu::LinearEncodingAttr::get(ctx, srcLayout),
      convertType<int64_t>(llvm::to_vector(srcLayout.getOutDimSizes()))));
  return smem.getTotalOutDimSize() / (reps * nBlocks);
}

unsigned getNumScratchElemsSwizzledCvt(RankedTensorType srcTy,
                                       RankedTensorType dstTy, int numBanks,
                                       gpu::LocalMemOpTile srcTile,
                                       gpu::LocalMemOpTile dstTile) {
  return getNumScratchElemsSwizzledCvt(
      gpu::toLinearLayout(srcTy), gpu::toLinearLayout(dstTy),
      getBitwidth(srcTy), numBanks, srcTile, dstTile);
}

static unsigned getResultBroadcastScratchSize(Value result) {
  if (result.use_empty())
    return 0;

  SmallVector<unsigned> smemShape;
  if (auto tensorTy = dyn_cast<RankedTensorType>(result.getType())) {
    auto freeVariableMasks =
        gpu::toLinearLayout(tensorTy).getFreeVariableMasks();
    auto *ctx = tensorTy.getContext();
    bool hasThreadReplication =
        freeVariableMasks.lookup(StringAttr::get(ctx, "lane")) != 0 ||
        freeVariableMasks.lookup(StringAttr::get(ctx, "warp")) != 0 ||
        freeVariableMasks.lookup(StringAttr::get(ctx, "block")) != 0;
    if (!hasThreadReplication)
      return 0;
    smemShape = convertType<unsigned>(gpu::getShapePerCTA(tensorTy));
  } else {
    smemShape.push_back(1);
  }

  unsigned elems = getNumScratchElements(smemShape);
  Type elemTy = getElementTypeOrSelf(result.getType());
  // Results without a bitwidth (e.g. the async token of ttng.async_tma_reduce,
  // an AtomicOpInterface member since #12744) are thread-local handles, not
  // broadcast values; they need no smem scratch.
  if (!elemTy.isIntOrFloat() && !isa<triton::PointerType>(elemTy) &&
      !isa<LLVM::LLVMPointerType>(elemTy))
    return 0;
  unsigned bitWidth = getIntOrFloatOrPtrBitWidth(elemTy);
  return elems * std::max(8u, bitWidth) / 8;
}

unsigned getAtomicResultScratchSize(Value result) {
  if (getAtomicResultShuffleMask(result))
    return 0;
  return getResultBroadcastScratchSize(result);
}

unsigned defaultAllocationAnalysisScratchSizeFn(Operation *op) {
  if (auto reshape = dyn_cast<ReshapeOp>(op)) {
    RankedTensorType srcTy = reshape.getSrc().getType();
    if (gpu::isNpotSharedReshape(srcTy, reshape.getType()))
      return srcTy.getNumElements() * getBitwidth(srcTy) / 8;
  }
  if (auto handoff = dyn_cast<gpu::ThreadHandoffOp>(op)) {
    if (handoff.getSource().hasSameWarpAndBlock(handoff.getDestination()))
      return 0;
    return gpu::getSharedMemorySize(handoff.getType());
  }
  if (auto reduceOp = dyn_cast<ReduceOp>(op)) {
    return ReduceOpHelper(reduceOp).getScratchSizeInBytes();
  }
  if (auto scanOp = dyn_cast<ScanOp>(op)) {
    // Size the scratch of the lowering ScanOpToLLVM picks for this scan.
    if (usesLegacyScanLowering(scanOp))
      return LegacyScanLoweringHelper(scanOp).getScratchSizeInBytes();
    ScanLoweringHelper helper(scanOp);
    return helper.getScratchSizeInBytes();
  }
  if (auto gatherOp = dyn_cast<GatherOp>(op)) {
    GatherLoweringHelper helper(gatherOp);
    return helper.getScratchSizeInBytes();
  }
  if (auto histogram = dyn_cast<HistogramOp>(op)) {
    if (canUseWarpBallotHistogram(histogram) && gpu::lookupNumWarps(op) == 1)
      return 0;
    auto dstTy = histogram.getType();
    int threadsPerWarp = gpu::TritonGPUDialect::getThreadsPerWarp(
        op->getParentOfType<ModuleOp>());
    return std::max<int>(dstTy.getNumElements(), threadsPerWarp) *
           getBitwidth(dstTy) / 8;
  }
  if (auto cvtLayout = dyn_cast<gpu::ConvertLayoutOp>(op)) {
    auto srcTy = cvtLayout.getSrc().getType();
    auto dstTy = cvtLayout.getType();
    if (auto bytes = getMixedRadixConversionScratchBytes(cvtLayout))
      return *bytes;
    if (!cvtNeedsSharedMemory(cvtLayout))
      return 0;
    // The generic pass uses swizzling
    auto elems = getNumScratchElemsSwizzledCvt(srcTy, dstTy);
    return elems * getBitwidth(srcTy) / 8;
  }
  if (auto poll = dyn_cast<AtomicPollOp>(op)) {
    // A poll without a timeout can only return true, so its result does not
    // need to be broadcast through shared memory.
    if (!poll.getTimeout())
      return 0;
    return getResultBroadcastScratchSize(poll.getResult());
  }
  if (isa<gpu::LocalAtomicScatterRMWOp>(op) || isa<AtomicOpInterface>(op)) {
    if (op->getNumResults() == 0)
      return 0;
    return getAtomicResultScratchSize(op->getResult(0));
  }
  if (isa<ttng::TensormapCreateOp>(op)) {
    constexpr int32_t kTMASize = 128;
    return kTMASize;
  }
  if (auto ws = dyn_cast<gpu::WarpSpecializeOp>(op)) {
    return ws.getCaptureSize();
  }
  return 0;
}

std::optional<uint16_t> getResultScratchBroadcastMask(Operation *op) {
  if (auto handoff = dyn_cast<gpu::ThreadHandoffOp>(op))
    return handoff.getSource().getBlock() &
           ~handoff.getDestination().getBlock();
  if (!isa<AtomicOpInterface, gpu::LocalAtomicScatterRMWOp>(op))
    return std::nullopt;
  if (op->getNumResults() == 0)
    return std::nullopt;

  Type resultTy = op->getResult(0).getType();
  if (auto tensorTy = dyn_cast<RankedTensorType>(resultTy)) {
    auto block = StringAttr::get(op->getContext(), "block");
    return gpu::toLinearLayout(tensorTy).getFreeVariableMasks().lookup(block);
  }
  // Results without a bitwidth (e.g. async tokens) are thread-local handles;
  // they are never broadcast across CTAs.
  if (!resultTy.isIntOrFloat() && !isa<triton::PointerType>(resultTy) &&
      !isa<LLVM::LLVMPointerType>(resultTy))
    return 0;
  return static_cast<uint16_t>(gpu::lookupNumCTAs(op) - 1);
}

bool hasCrossCTAScratch(Operation *op) {
  if (gpu::lookupNumCTAs(op) == 1)
    return false;
  if (auto handoff = dyn_cast<gpu::ThreadHandoffOp>(op))
    return handoff.getSource().getBlock() !=
           handoff.getDestination().getBlock();
  if (auto cvt = dyn_cast<gpu::ConvertLayoutOp>(op)) {
    auto block = StringAttr::get(op->getContext(), "block");
    return !isCvtDimSync(gpu::toLinearLayout(cvt.getSrc().getType()),
                         gpu::toLinearLayout(cvt.getType()), block);
  }
  if (auto reduce = dyn_cast<ReduceOp>(op))
    return !ReduceOpHelper(reduce).isReduceWithinCTA();
  if (auto histogram = dyn_cast<HistogramOp>(op)) {
    auto block = StringAttr::get(op->getContext(), "block");
    auto layout = gpu::toLinearLayout(histogram.getSrc().getType());
    // Each CTA accumulates its inputs into a full set of local bins.
    // Splitted CTAs in the input make these local bins partial, and thus the
    // final results need to be aggregated across CTAs
    return layout.getFreeVariableMasks().lookup(block) !=
           layout.getInDimSize(block) - 1;
  }
  if (auto poll = dyn_cast<AtomicPollOp>(op))
    return poll.getTimeout() && !poll.getResult().use_empty() &&
           getResultScratchBroadcastMask(op).value_or(0) != 0;
  if (isa<AtomicOpInterface, gpu::LocalAtomicScatterRMWOp>(op))
    return atomicResultHasCTABroadcast(op);
  return false;
}

class AllocationAnalysis {
public:
  AllocationAnalysis(Operation *operation,
                     Allocation::FuncAllocMapT *funcAllocMap,
                     Allocation *allocation,
                     AllocationAnalysisScratchSizeFn scratchSizeGetter,
                     size_t partitionSize)
      : operation(operation), funcAllocMap(funcAllocMap),
        allocation(allocation), scratchSizeGetter(scratchSizeGetter),
        partitionSize(partitionSize) {
    run();
  }

private:
  using BufferT = Allocation::BufferT;

  /// Value -> Liveness Range
  /// Use MapVector to ensure determinism.
  using BufferRangeMapT = llvm::MapVector<BufferT *, Interval<size_t>>;
  /// Nodes -> Nodes
  using GraphT = DenseMap<BufferT *, DenseSet<BufferT *>>;

  void run() {
    getValuesAndSizes();
    resolveLiveness();
    computeOffsets();
  }

  /// Initializes explicitly defined shared memory values for a given operation.
  void getExplicitValueSize(Operation *op) {
    auto alloc = dyn_cast<gpu::LocalAllocOp>(op);
    if (!alloc || !alloc.isSharedMemoryAlloc())
      return;
    auto allocType = alloc.getType();
    auto alignment = alloc.getAlignmentOrDefault();
    int64_t numElems = gpu::getAllocationElems(allocType.getEncoding(),
                                               allocType.getAllocShape());
    int64_t bytes = gpu::getAllocationBytes(allocType.getEncoding(), numElems,
                                            allocType.getElementTypeBitWidth());

    // Handle PartitionedSharedEncodingAttr: create one buffer per partition,
    // where each buffer contains all groups for that partition concatenated.
    // With numPartitions=2, numGroups=4: creates 2 buffers, each containing
    // 4 concatenated pieces.
    if (auto partitionedEnc = dyn_cast<gpu::PartitionedSharedEncodingAttr>(
            allocType.getEncoding())) {
      // The `ttg.warp_specialize` verifier rejects these in a replicated
      // partition.
      assert(gpu::lookupNumReplicas(op) == 1 &&
             "partitioned shared memory in a replicated partition");

      // Create buffers for each partition. All partition buffers are neighbors
      // (must be placed in different physical shared memory partitions).
      allocation->addPartitionBuffers(alloc, partitionedEnc.getNumPartitions(),
                                      bytes, alignment);
      return;
    }

    // Standard (non-partitioned) buffer allocation
    allocation->addBuffer<BufferT::BufferKind::Explicit>(
        alloc, getReplicatedSize(op, bytes, alignment), alignment);
  }

  template <BufferT::BufferKind T>
  void maybeAddScratchBuffer(Operation *op, unsigned bytes,
                             unsigned alignment) {
    if (bytes > 0)
      allocation->addBuffer<T>(op, getReplicatedSize(op, bytes, alignment),
                               alignment);
  }

  template <BufferT::BufferKind T>
  void maybeAddScratchBuffer(Operation *op, unsigned bytes) {
    if (bytes > 0)
      allocation->addBuffer<T>(op, bytes);
  }

  /// Initializes temporary shared memory for a given operation.
  void getScratchValueSize(Operation *op) {
    constexpr size_t scratchAlignment = 128;
    if (auto callOp = dyn_cast<CallOpInterface>(op)) {
      auto callable = callOp.resolveCallable();
      auto funcOp = dyn_cast<FunctionOpInterface>(callable);
      auto *funcAlloc = &(*funcAllocMap)[funcOp];
      auto bytes = funcAlloc->getSharedMemorySize();
      maybeAddScratchBuffer<BufferT::BufferKind::Virtual>(op, bytes,
                                                          scratchAlignment);
      return;
    }
    if (auto ws = dyn_cast<gpu::WarpSpecializeOp>(op)) {
      // `ttg.warp_specialize` needs memory to pass its explicit captures. Pack
      // the captures like a struct.
      auto captureSize = scratchSizeGetter(op);
      auto captureAlign = ws.getCaptureAlign();
      maybeAddScratchBuffer<BufferT::BufferKind::Scratch>(op, captureSize,
                                                          captureAlign);
      return;
    }
    if (auto func = dyn_cast<FunctionOpInterface>(op)) {
      unsigned numWarpIndices = 0;
      // Warp specialization communicates states over shared memory to each
      // warp. Add space for an i8 for each warpgroup warp.
      func.walk([&](gpu::WarpSpecializeOp op) {
        numWarpIndices = std::max(numWarpIndices, op.getTotalPartitionWarps());
      });
      // Single-WS lowering dispatches from warp id, needs no state array.
      if (gpu::hasSingleWarpSpecialize(op->getParentOfType<ModuleOp>()))
        numWarpIndices = 0;
      maybeAddScratchBuffer<BufferT::BufferKind::Scratch>(op, numWarpIndices);
      return;
    }
    unsigned bytes = scratchSizeGetter(op);
    maybeAddScratchBuffer<BufferT::BufferKind::Scratch>(op, bytes,
                                                        scratchAlignment);
  }

  void getValueAlias(Value value, SharedMemoryAliasAnalysis &analysis) {
    dataflow::Lattice<AliasInfo> *latticeElement =
        analysis.getLatticeElement(value);
    if (latticeElement) {
      AliasInfo &info = latticeElement->getValue();
      if (!info.getAllocs().empty()) {
        for (auto alloc : info.getAllocs()) {
          if (allocation->valueBuffer.contains(alloc))
            allocation->addAlias(value, alloc);
          else if (auto argument = dyn_cast<BlockArgument>(alloc);
                   argument && argument.getOwner()->getParentOp() == operation)
            allocation->argumentAliases[value].insert(argument.getArgNumber());
        }
      }
    }
  }

  /// Extract all shared memory values and their sizes
  void getValuesAndSizes() {
    // Get the alloc values
    operation->walk<WalkOrder::PreOrder>([&](Operation *op) {
      getExplicitValueSize(op);
      getScratchValueSize(op);
    });
    // Get the alias values
    std::unique_ptr<DataFlowSolver> solver = createDataFlowSolver();
    SharedMemoryAliasAnalysis *aliasAnalysis =
        solver->load<SharedMemoryAliasAnalysis>();
    // Returned descriptors must keep their caller-owned allocations live.
    Operation *analysisRoot = operation;
    if (auto module = operation->getParentOfType<ModuleOp>())
      analysisRoot = module;
    if (failed(solver->initializeAndRun(analysisRoot))) {
      llvm_unreachable("failed to run SharedMemoryAliasAnalysis");
    }
    operation->walk<WalkOrder::PreOrder>([&](Operation *op) {
      for (auto operand : op->getOperands()) {
        getValueAlias(operand, *aliasAnalysis);
      }
      for (auto value : op->getResults()) {
        getValueAlias(value, *aliasAnalysis);
      }
    });
  }

  /// Computes the liveness range of the allocated value.
  /// Each buffer is allocated only once.
  /// For partitioned tensors, all partition buffers share the same liveness
  /// range.
  void resolveExplicitBufferLiveness(
      function_ref<Interval<size_t>(Value value)> getLiveness) {
    for (auto &valueBufferIter : allocation->valueBuffer) {
      auto value = valueBufferIter.first;
      auto &buffers = valueBufferIter.second;
      auto range = getLiveness(value);

      // Apply the same liveness range to all buffers for this value
      for (auto *buffer : buffers) {
        bufferRange[buffer] = range;
        LLVM_DEBUG({
          llvm::dbgs() << "-- buffer " << buffer->id << "; value: ";
          value.dump();
        });
      }
    }
  }

  /// Extends the liveness range by unionizing the liveness range of the aliased
  /// values because each allocated buffer could be an alias of others, if block
  /// arguments are involved.
  void resolveAliasBufferLiveness(
      function_ref<Interval<size_t>(Value value)> getLiveness) {
    for (const auto &[value, buffers] : allocation->aliasBuffer) {
      auto range = getLiveness(value);
      for (auto *buffer : buffers) {
        auto minId = range.start();
        auto maxId = range.end();
        if (bufferRange.contains(buffer)) {
          // Extend the allocated buffer's range
          minId = std::min(minId, bufferRange[buffer].start());
          maxId = std::max(maxId, bufferRange[buffer].end());
        }
        bufferRange[buffer] = Interval(minId, maxId);
      }
    }
  }

  /// Computes the liveness range of scratched buffers.
  /// Some operations may have a temporary buffer that is not explicitly
  /// allocated, but is used to store intermediate results.
  void resolveScratchBufferLiveness(
      const DenseMap<Operation *, size_t> &operationId) {
    // Analyze liveness of scratch buffers and virtual buffers.
    auto processScratchMemory = [&](const auto &container) {
      for (auto [op, buffer] : container) {
        // Buffers owned by the function are assumed live for the whole
        // function. This memory is used for warp specialization codegen.
        // FIXME: Spooky-action-at-a-distance. Find a better way to model this.
        if (op == operation) {
          bufferRange.insert(
              {buffer, Interval(size_t(), std::numeric_limits<size_t>::max())});
          continue;
        }

        // Any scratch memory's live range is the current operation's live
        // range.
        bufferRange.insert(
            {buffer, Interval(operationId.at(op), operationId.at(op) + 1)});
        LLVM_DEBUG({
          llvm::dbgs() << "-- buffer " << buffer->id << "; value: ";
          op->dump();
        });
      }
    };
    processScratchMemory(allocation->opScratch);
    processScratchMemory(allocation->opVirtual);
  }

  //===--------------------------------------------------------------------===//
  // Asynchronous copies into shared memory
  //
  // A per-thread copy keeps writing its destination until the threads that
  // issued it run a wait that retires it. Operation IDs come from a post-order
  // walk, so they don't follow execution: block merging can place a wait
  // before scratch that runs first on one path, and a loop body runs its
  // first operations again after a copy at its end. The destination interval
  // therefore can't end at a wait's ID. Instead, this analysis collects every
  // operation that can execute while a copy may still be outstanding, and the
  // buffer interval grows to cover all of their IDs. A scratch or virtual
  // buffer has a point interval at its operation, and an explicit buffer's
  // interval contains each use of the allocation and its aliases, so covering
  // those operation IDs makes every buffer used at such an operation
  // interfere with the destination.
  //
  // The walk follows the issuing threads. Its state at an operation is the
  // fewest commit groups closed since the copy on any path that reaches the
  // operation with the copy outstanding, so a wait kills the copy only when
  // it retires it on every such path. Branches that may be taken by only some
  // threads, such as a warp predicate, fit the same model: the path that
  // skips the branch keeps its own, smaller state at the join.
  //===--------------------------------------------------------------------===//

  struct AsyncCopyState {
    int commits = 0;
    // No wait the current threads can run will retire the copy. This holds
    // once a copy leaks out of a worker partition, because only the default
    // warps continue past `ttg.warp_specialize`, and for copies a summary
    // can't describe any better.
    bool unretirable = false;
  };

  struct AsyncFunctionSummary {
    DenseMap<unsigned, AsyncCopyState> arguments;
    std::optional<AsyncCopyState> local;
  };

  struct AsyncFunctionInfo {
    Operation *operation = nullptr;
    Allocation *allocation = nullptr;
    SmallVector<Operation *> operations;
    DenseMap<Operation *, size_t> ids;
  };

  struct AsyncCopyResult {
    Interval<size_t> range{0, 0};
    // The state of a copy that may still be outstanding when the function
    // returns, if there is one.
    std::optional<AsyncCopyState> atReturn;
  };

  DenseMap<Operation *, std::unique_ptr<AsyncFunctionInfo>> asyncInfos;
  DenseMap<FunctionOpInterface, AsyncFunctionSummary> asyncSummaries;
  DenseSet<FunctionOpInterface> asyncSummariesInProgress;

  AsyncFunctionInfo &getAsyncFunctionInfo(Operation *func) {
    auto &info = asyncInfos[func];
    if (info)
      return *info;
    info = std::make_unique<AsyncFunctionInfo>();
    info->operation = func;
    if (func == operation) {
      info->allocation = allocation;
    } else if (auto funcOp = dyn_cast<FunctionOpInterface>(func)) {
      // Allocation runs callees first, so their alias information is ready.
      auto it = funcAllocMap->find(funcOp);
      if (it != funcAllocMap->end())
        info->allocation = &it->second;
    }
    func->walk<WalkOrder::PostOrder>([&](Operation *op) {
      info->ids[op] = info->operations.size();
      info->operations.push_back(op);
    });
    return *info;
  }

  // The shared-memory destination of a copy tracked by commit groups. The
  // result is empty for any other operation, and holds a null value for a
  // copy whose destination this analysis can't pick out. Bulk copies complete
  // on an mbarrier queue instead, and TMA and TDM copies have their own
  // queues, so none of them carries the trait in a mode accepted here.
  static std::optional<Value> getAsyncCopyDestination(Operation *op) {
    if (!op->hasTrait<OpTrait::CommitGroupCopyToLocalTrait>())
      return std::nullopt;
    Value destination;
    if (auto copy = dyn_cast<gpu::AsyncCopyGlobalToLocalOp>(op)) {
      if (copy.getUseBulk())
        return std::nullopt;
      destination = copy.getResult();
    } else {
      for (Value operand : op->getOperands()) {
        auto type = dyn_cast<gpu::MemDescType>(operand.getType());
        if (!type || !isa<gpu::SharedMemorySpaceAttr>(type.getMemorySpace()))
          continue;
        if (destination)
          return Value();
        destination = operand;
      }
    }
    if (!destination)
      return Value();
    auto type = dyn_cast<gpu::MemDescType>(destination.getType());
    if (!type || !isa<gpu::SharedMemorySpaceAttr>(type.getMemorySpace()))
      return std::nullopt;
    return destination;
  }

  // Whether `op` retires the copy issued at `origin`, given that at least
  // `commits` groups have been closed since the copy on every path here.
  // Naming a token doesn't close a group: NVIDIA and asyncmark lowering
  // ignore the tokens of `ttg.async_wait`, so only its group count matters,
  // and an uncommitted copy survives even `{num = 0}`.
  static bool asyncWaitRetires(Operation *op, Operation *origin, int commits) {
    if (auto wait = dyn_cast<gpu::AsyncWaitOp>(op))
      return commits > std::max<int64_t>(wait.getNum(), 0);
    if (!op->hasTrait<OpTrait::MemWaitOpTrait>())
      return false;
    auto numInst = op->getAttrOfType<IntegerAttr>("num_inst");
    if (!numInst)
      return false;
    // A backend wait counts outstanding copy instructions, so zero retires
    // uncommitted copies too.
    if (numInst.getInt() == 0)
      return true;
    if (op->getNumOperands() != 0) {
      // The instruction count came from the tokens, not from the preserved
      // group count: a wait on an old group can say zero groups while newer
      // copies stay outstanding. UpdateAsyncWaitCount counts only the
      // instructions issued after a token's producer, taking the minimum
      // over tokens and paths, so a wait that names this copy, or a commit
      // that names it, leaves none of the copy outstanding. Other tokens say
      // nothing about it.
      return llvm::any_of(op->getOperands(), [&](Value token) {
        Operation *producer = token.getDefiningOp();
        if (producer == origin)
          return true;
        auto commit = dyn_cast_or_null<gpu::AsyncCommitGroupOp>(producer);
        return commit &&
               llvm::any_of(commit.getInputTokens(), [&](Value input) {
                 return input.getDefiningOp() == origin;
               });
      });
    }
    // A tokenless wait kept its commit-group count. Its instruction count is
    // the minimum, over paths, of the instructions in the last groups it
    // allows to remain, so the hardware waits at least as long as the group
    // count promises.
    auto groups = op->getAttrOfType<IntegerAttr>("ttg.num_commit_groups");
    return groups && commits > std::max<int64_t>(groups.getInt(), 0);
  }

  enum class AsyncWalk { IssuingThreads, Outstanding };

  // Follow one operation's execution. The issuing-threads walk enters only
  // the default region of a `ttg.warp_specialize` and stops at a worker
  // partition's return; the outstanding walk takes over from there, because
  // the copy keeps writing while the default warps run on, and no wait they
  // can run retires it.
  SmallVector<Operation *> getAsyncSuccessors(AsyncFunctionInfo &info,
                                              Operation *op, AsyncWalk walk,
                                              SmallVector<char> &alsoReached,
                                              bool &leakedFromWorker) {
    SmallVector<Operation *> successors;
    auto add = [&](Operation *next) {
      if (next)
        successors.push_back(next);
    };
    auto firstIn = [](Region &region) -> Operation * {
      if (region.empty() || region.front().empty())
        return nullptr;
      return &region.front().front();
    };
    auto markRegion = [&](Region &region) {
      region.walk([&](Operation *inner) {
        auto it = info.ids.find(inner);
        if (it != info.ids.end())
          alsoReached[it->second] = true;
      });
    };
    auto markSubtree = [&](Operation *root) {
      root->walk([&](Operation *inner) {
        auto it = info.ids.find(inner);
        if (it != info.ids.end())
          alsoReached[it->second] = true;
      });
    };
    auto addRegionSuccessors = [&](ArrayRef<RegionSuccessor> regions,
                                   Operation *parent) {
      for (RegionSuccessor successor : regions) {
        if (Region *region = successor.getSuccessor())
          add(firstIn(*region));
        else
          add(parent->getNextNode());
      }
    };

    if (op->hasTrait<OpTrait::IsTerminator>()) {
      if (op->getNumSuccessors() != 0) {
        for (Block *block : op->getSuccessors())
          if (!block->empty())
            add(&block->front());
        return successors;
      }
      Operation *parent = op->getParentOp();
      if (!parent || parent == info.operation)
        return successors;
      if (isa<gpu::WarpYieldOp>(op)) {
        add(parent->getNextNode());
        return successors;
      }
      if (isa<gpu::WarpReturnOp>(op)) {
        // `parent` is the partitions holder; the warp_specialize is above it.
        Operation *ws = parent->getParentOp();
        if (walk == AsyncWalk::Outstanding)
          add(ws ? ws->getNextNode() : nullptr);
        else
          leakedFromWorker = true;
        return successors;
      }
      if (isa<gpu::MaskReturnOp, gpu::PredicateYieldOp, gpu::ThreadYieldOp>(
              op)) {
        add(parent->getNextNode());
        return successors;
      }
      if (auto branch = dyn_cast<RegionBranchOpInterface>(parent);
          branch && isa<RegionBranchTerminatorOpInterface>(op) &&
          !isa<gpu::WarpSpecializeOp>(parent)) {
        SmallVector<RegionSuccessor> regions;
        branch.getSuccessorRegions(
            RegionBranchPoint(cast<RegionBranchTerminatorOpInterface>(op)),
            regions);
        addRegionSuccessors(regions, parent);
        return successors;
      }
      // A subtiled region runs once per tile. Any other terminator this
      // analysis doesn't know may also repeat its region, so take both
      // edges; the exit state keeps the smaller commit count either way.
      add(firstIn(*op->getParentRegion()));
      add(parent->getNextNode());
      return successors;
    }

    if (auto ws = dyn_cast<gpu::WarpSpecializeOp>(op)) {
      if (walk == AsyncWalk::Outstanding) {
        markSubtree(op);
        add(op->getNextNode());
        return successors;
      }
      // The partitions run beside the default region, so any of their
      // operations may execute before a wait in the default region. Their
      // commits and waits belong to other threads, so the walk marks them
      // reached without following them.
      for (Region *partition : ws.getPartitionRegions())
        markRegion(*partition);
      add(firstIn(ws.getDefaultRegion()));
      return successors;
    }
    if (auto branch = dyn_cast<RegionBranchOpInterface>(op)) {
      SmallVector<RegionSuccessor> regions;
      branch.getSuccessorRegions(RegionBranchPoint::parent(), regions);
      addRegionSuccessors(regions, op);
      return successors;
    }
    if (isa<gpu::MaskOp, gpu::WarpPredicateOp>(op)) {
      add(firstIn(op->getRegion(0)));
      add(op->getNextNode());
      return successors;
    }
    if (isa<ttng::SubtiledRegionOp>(op)) {
      add(firstIn(op->getRegion(0)));
      return successors;
    }
    if (op->getNumRegions() != 0) {
      // Combiners, and any region operation not modeled above, run to
      // completion before the next operation. The walk covers everything
      // inside and credits no commit or wait it may contain.
      markSubtree(op);
    }
    add(op->getNextNode());
    return successors;
  }

  // Every operation that can execute while a copy issued at `origin` may be
  // outstanding, as a range of operation IDs, plus its state at the return.
  AsyncCopyResult analyzeAsyncCopy(AsyncFunctionInfo &info, Operation *origin,
                                   AsyncCopyState initial) {
    size_t count = info.operations.size();
    SmallVector<char> alsoReached(count, false);
    SmallVector<char> covered(count, false);

    // Regions that run beside the copy's own region need no path: barriers
    // at the entry and exit of a `ttg.warp_specialize` don't order a copy in
    // one region against operations in another, so all of them may execute
    // while the copy is outstanding, even when a wait retires it in its own
    // region.
    SmallVector<Region *> enclosing;
    for (Operation *op = origin; op->getParentRegion(); op = op->getParentOp())
      enclosing.push_back(op->getParentRegion());
    for (Region *region : enclosing) {
      auto ws = dyn_cast_or_null<gpu::WarpSpecializeOp>(region->getParentOp());
      if (!ws)
        continue;
      bool inDefault = llvm::is_contained(enclosing, &ws.getDefaultRegion());
      if (!inDefault)
        ws.getDefaultRegion().walk([&](Operation *inner) {
          alsoReached[info.ids.lookup(inner)] = true;
        });
      for (Region *partition : ws.getPartitionRegions()) {
        if (llvm::is_contained(enclosing, partition))
          continue;
        partition->walk([&](Operation *inner) {
          alsoReached[info.ids.lookup(inner)] = true;
        });
      }
    }

    auto run = [&](Operation *start, int commits, AsyncWalk walk,
                   SmallVector<int> &state, bool &leakedFromWorker) {
      SmallVector<Operation *> worklist;
      auto relax = [&](Operation *op, int value) {
        size_t id = info.ids.lookup(op);
        if (value < state[id]) {
          state[id] = value;
          worklist.push_back(op);
        }
      };
      state[info.ids.lookup(start)] =
          std::min(state[info.ids.lookup(start)], commits);
      worklist.push_back(start);
      while (!worklist.empty()) {
        Operation *op = worklist.pop_back_val();
        int here = state[info.ids.lookup(op)];
        int next = here;
        if (walk == AsyncWalk::IssuingThreads) {
          // A wait that retires the copy owns no buffer, so leaving it out
          // keeps the interval from stretching to a wait that block
          // merging or a loop placed far from the operations it covers.
          if (op != origin && asyncWaitRetires(op, origin, here))
            continue;
          if (isa<gpu::AsyncCommitGroupOp>(op))
            next = here + 1;
        }
        covered[info.ids.lookup(op)] = true;
        for (Operation *successor :
             getAsyncSuccessors(info, op, walk, alsoReached, leakedFromWorker))
          relax(successor, next);
      }
    };

    constexpr int kUnreached = std::numeric_limits<int>::max();
    SmallVector<int> state(count, kUnreached);
    bool leakedFromWorker = false;
    if (initial.unretirable) {
      run(origin, initial.commits, AsyncWalk::Outstanding, state,
          leakedFromWorker);
    } else {
      run(origin, initial.commits, AsyncWalk::IssuingThreads, state,
          leakedFromWorker);
      if (leakedFromWorker) {
        // The second walk only adds operations and lowers states, so the
        // covered set is the union of the copy's own partition and
        // everything the default warps can reach afterwards.
        SmallVector<int> before = state;
        for (auto [id, op] : llvm::enumerate(info.operations)) {
          if (before[id] == kUnreached || !isa<gpu::WarpReturnOp>(op))
            continue;
          bool unused = false;
          run(op, before[id], AsyncWalk::Outstanding, state, unused);
        }
      }
    }

    AsyncCopyResult result;
    size_t first = count, last = 0;
    for (auto [id, op] : llvm::enumerate(info.operations)) {
      if (covered[id] || alsoReached[id]) {
        first = std::min(first, id);
        last = std::max(last, id + 1);
      }
      if (state[id] == kUnreached || !op->hasTrait<OpTrait::IsTerminator>() ||
          op->getNumSuccessors() != 0 || op->getParentOp() != info.operation)
        continue;
      mergeAsyncState(
          result.atReturn,
          AsyncCopyState{state[id], initial.unretirable || leakedFromWorker});
    }
    if (leakedFromWorker && !result.atReturn)
      result.atReturn = AsyncCopyState{0, true};
    result.range = Interval(first, last);
    return result;
  }

  static void mergeAsyncState(std::optional<AsyncCopyState> &into,
                              AsyncCopyState state) {
    if (!into || state.unretirable) {
      into = state;
      if (state.unretirable)
        into->commits = 0;
    } else if (!into->unretirable) {
      into->commits = std::min(into->commits, state.commits);
    }
  }

  static SmallVector<unsigned>
  getSharedMemoryArguments(FunctionOpInterface func) {
    SmallVector<unsigned> arguments;
    for (auto [index, type] : llvm::enumerate(func.getArgumentTypes())) {
      auto memdesc = dyn_cast<gpu::MemDescType>(type);
      if (memdesc && isa<gpu::SharedMemorySpaceAttr>(memdesc.getMemorySpace()))
        arguments.push_back(index);
    }
    return arguments;
  }

  // Which of a function's own buffers and shared-memory arguments `value`
  // may name. An empty answer means the alias analysis couldn't say, and the
  // callers below treat that as naming anything.
  std::pair<SmallVector<BufferT *>, SmallVector<unsigned>>
  classifyAsyncDestination(AsyncFunctionInfo &info, Value value) {
    SmallVector<BufferT *> buffers;
    SmallVector<unsigned> arguments;
    if (!info.allocation || !value)
      return {buffers, arguments};
    auto add = [&](BufferT *buffer) {
      if (!llvm::is_contained(buffers, buffer))
        buffers.push_back(buffer);
    };
    for (BufferT *buffer : info.allocation->valueBuffer.lookup(value))
      add(buffer);
    for (BufferT *buffer : info.allocation->aliasBuffer.lookup(value))
      add(buffer);
    llvm::append_range(arguments,
                       info.allocation->getAliasedArgumentIndices(value));
    return {buffers, arguments};
  }

  void recordAsyncReturn(AsyncFunctionInfo &info, FunctionOpInterface func,
                         Value destination, bool local,
                         const AsyncCopyResult &result,
                         AsyncFunctionSummary &summary) {
    if (!result.atReturn)
      return;
    if (local) {
      mergeAsyncState(summary.local, *result.atReturn);
      return;
    }
    auto [buffers, arguments] = classifyAsyncDestination(info, destination);
    if (buffers.empty() && arguments.empty()) {
      mergeAsyncState(summary.local, *result.atReturn);
      arguments = getSharedMemoryArguments(func);
    } else if (!buffers.empty()) {
      mergeAsyncState(summary.local, *result.atReturn);
    }
    for (unsigned argument : arguments) {
      std::optional<AsyncCopyState> state;
      auto it = summary.arguments.find(argument);
      if (it != summary.arguments.end())
        state = it->second;
      mergeAsyncState(state, *result.atReturn);
      summary.arguments[argument] = *state;
    }
  }

  // The copies a call may leave outstanding, by shared-memory argument and
  // for memory the callee owns. A caller-owned destination isn't a user of
  // anything in the callee, and extending a callee-local allocation doesn't
  // extend the caller's virtual buffer, so both cases need this summary.
  // The state is the fewest groups closed since the copy over the paths that
  // return with it outstanding, which is all a later wait can rely on.
  AsyncFunctionSummary getAsyncFunctionSummary(FunctionOpInterface func) {
    auto found = asyncSummaries.find(func);
    if (found != asyncSummaries.end())
      return found->second;
    AsyncFunctionSummary summary;
    Region *body = func.getCallableRegion();
    if (!body || body->empty() ||
        !asyncSummariesInProgress.insert(func).second) {
      // An external function, or a call cycle the call graph shouldn't have
      // allowed: assume a copy into anything it was handed.
      for (unsigned argument : getSharedMemoryArguments(func))
        summary.arguments[argument] = AsyncCopyState{0, true};
      if (body && !body->empty())
        summary.local = AsyncCopyState{0, true};
      return summary;
    }
    AsyncFunctionInfo &info = getAsyncFunctionInfo(func);
    for (Operation *op : info.operations) {
      if (auto destination = getAsyncCopyDestination(op)) {
        recordAsyncReturn(info, func, *destination, /*local=*/false,
                          analyzeAsyncCopy(info, op, AsyncCopyState{}),
                          summary);
        continue;
      }
      auto call = dyn_cast<CallOpInterface>(op);
      if (!call)
        continue;
      auto callee =
          dyn_cast_or_null<FunctionOpInterface>(call.resolveCallable());
      if (!callee) {
        for (Value operand : call.getArgOperands()) {
          auto type = dyn_cast<gpu::MemDescType>(operand.getType());
          if (type && isa<gpu::SharedMemorySpaceAttr>(type.getMemorySpace()))
            recordAsyncReturn(
                info, func, operand, /*local=*/false,
                analyzeAsyncCopy(info, op, AsyncCopyState{0, true}), summary);
        }
        continue;
      }
      AsyncFunctionSummary nested = getAsyncFunctionSummary(callee);
      if (nested.local)
        recordAsyncReturn(info, func, {}, /*local=*/true,
                          analyzeAsyncCopy(info, op, *nested.local), summary);
      for (auto [argument, state] : nested.arguments) {
        if (argument >= call.getArgOperands().size())
          continue;
        recordAsyncReturn(info, func, call.getArgOperands()[argument],
                          /*local=*/false, analyzeAsyncCopy(info, op, state),
                          summary);
      }
    }
    asyncSummariesInProgress.erase(func);
    asyncSummaries[func] = summary;
    return summary;
  }

  void extendBufferForAsyncCopy(BufferT *buffer, Interval<size_t> range) {
    auto it = bufferRange.find(buffer);
    if (it == bufferRange.end())
      return;
    it->second = Interval(std::min(it->second.start(), range.start()),
                          std::max(it->second.end(), range.end()));
  }

  void resolveAsyncCopyLiveness() {
    AsyncFunctionInfo &info = getAsyncFunctionInfo(operation);
    for (Operation *op : info.operations) {
      // A copy in this function, and each copy a call may leave outstanding,
      // start at that operation with the state the summary can promise.
      SmallVector<std::pair<Value, AsyncCopyState>> destinations;
      std::optional<AsyncCopyState> local;
      if (auto destination = getAsyncCopyDestination(op)) {
        destinations.push_back({*destination, AsyncCopyState{}});
      } else if (auto call = dyn_cast<CallOpInterface>(op)) {
        auto callee =
            dyn_cast_or_null<FunctionOpInterface>(call.resolveCallable());
        if (!callee) {
          // Nothing is known about an unresolved call, so anything handed
          // to it may still be written when it returns.
          for (Value operand : call.getArgOperands()) {
            auto type = dyn_cast<gpu::MemDescType>(operand.getType());
            if (type && isa<gpu::SharedMemorySpaceAttr>(type.getMemorySpace()))
              destinations.push_back({operand, AsyncCopyState{0, true}});
          }
        } else {
          AsyncFunctionSummary summary = getAsyncFunctionSummary(callee);
          local = summary.local;
          for (auto [argument, state] : summary.arguments)
            if (argument < call.getArgOperands().size())
              destinations.push_back({call.getArgOperands()[argument], state});
        }
      }
      if (local) {
        if (BufferT *virtualBuffer = allocation->opVirtual.lookup(op))
          extendBufferForAsyncCopy(virtualBuffer,
                                   analyzeAsyncCopy(info, op, *local).range);
      }
      for (auto [destination, state] : destinations) {
        Interval<size_t> range = analyzeAsyncCopy(info, op, state).range;
        auto [buffers, arguments] = classifyAsyncDestination(info, destination);
        if (buffers.empty() && arguments.empty()) {
          // The destination could be any buffer here, so keep them all.
          for (auto &[value, explicitBuffers] : allocation->valueBuffer)
            buffers.append(explicitBuffers);
          for (auto &[call, virtualBuffer] : allocation->opVirtual)
            buffers.push_back(virtualBuffer);
        }
        // An argument belongs to the caller, whose summary of this function
        // carries the copy across the call. Scratch here lives inside this
        // function's virtual buffer, which doesn't overlap the argument.
        for (BufferT *buffer : buffers)
          extendBufferForAsyncCopy(buffer, range);
      }
    }
  }

  /// Resolves liveness of all values involved under the root operation.
  void resolveLiveness() {
    // Assign an ID to each operation using post-order traversal.
    // To achieve the correct liveness range, the parent operation's ID
    // should be greater than each of its child operation's ID .
    // Example:
    //     ...
    //     %5 = triton.convert_layout %4
    //     %6 = scf.for ... iter_args(%arg0 = %0) -> (i32) {
    //       %2 = triton.convert_layout %5
    //       ...
    //       scf.yield %arg0
    //     }
    // For example, %5 is defined in the parent region and used in
    // the child region, and is not passed as a block argument.
    // %6 should should have an ID greater than its child operations,
    // otherwise %5 liveness range ends before the child operation's liveness
    // range ends.
    DenseMap<Operation *, size_t> operationId;
    operation->walk<WalkOrder::PostOrder>(
        [&](Operation *op) { operationId[op] = operationId.size(); });

    // Analyze liveness of explicit buffers
    Liveness liveness(operation);
    auto getValueLivenessRange = [&](Value value) {
      Operation *defOp = value.getDefiningOp();
      auto liveOperations = liveness.resolveLiveness(value);
      auto minId = std::numeric_limits<size_t>::max();
      auto maxId = std::numeric_limits<size_t>::min();
      llvm::for_each(liveOperations, [&](Operation *liveOp) {
        if (liveOp && isa<mlir::triton::gpu::WarpSpecializeOp>(liveOp)) {
          minId = 0;
          if ((operationId[liveOp] + 1) > maxId) {
            maxId = operationId[liveOp] + 1;
          }
        } else {
          if (operationId[liveOp] < minId) {
            minId = operationId[liveOp];
          }
          if ((operationId[liveOp] + 1) > maxId) {
            maxId = operationId[liveOp] + 1;
          }
        }
      });
      if (hasOpOfAnyTypeInForwardSlice<ttg::RemoteShmemStoreOp,
                                       ttg::AsyncRemoteShmemStoreOp,
                                       ttg::AsyncRemoteShmemCopyOp>(defOp)) {
        // For RemoteShmemStoreOp and
        // AsyncRemoteShmemStoreOp/AsyncRemoteShmemCopyOp, ensure that the
        // liveness range of the value covers the entire function. This will
        // prevent reuse of shmem used by remote stores. This will remove the
        // need to add expensive cluster barriers before/after these ops to
        // protect against memory hazards between remote CTAs writing to an
        // shmem location on a local CTA and the local CTA reusing the same
        // shmem location for another op
        minId = 0;
        maxId = operationId.size();
      }
      // For barriers, extend liveness to the entire function. By default,
      // SMEM based mbarriers (on NV GPU) need to be invalidated before reusing.
      // If bar inval op is not explicitly inserted, it should be assumed that
      // the bar is alive until kernel end. Without this lifetime extension, a
      // later bar could think an earlier bar was dead since the last explicit
      // reference to it and reuse the buffer, causing corruption when
      // performing bar init again on this mem location.
      if (hasOpOfAnyTypeInForwardSlice<ttng::InitBarrierOp>(defOp)) {
        minId = 0;
        maxId = operationId.size();
      }
      // For SMEM buffers used by AsyncTMACopyLocalToGlobalOp (early TMA
      // store lowering), the buffer must remain live until the corresponding
      // TMAStoreTokenWaitOp completes. SSA liveness only tracks the memdesc
      // use at the async_tma_copy op, but the TMA hardware continues reading
      // from the buffer asynchronously until the token wait. Without this
      // extension, two such buffers can be assigned the same SMEM offset,
      // causing a data race when the second local_alloc overwrites the first
      // buffer while the TMA is still reading it.
      if (hasOpOfAnyTypeInForwardSlice<ttng::AsyncTMACopyLocalToGlobalOp>(
              defOp)) {
        llvm::SetVector<Operation *> forwardSlice;
        getForwardSlice(defOp, &forwardSlice);
        for (Operation *op : forwardSlice) {
          if (isa<ttng::TMAStoreTokenWaitOp>(op)) {
            if ((operationId[op] + 1) > maxId) {
              maxId = operationId[op] + 1;
            }
          }
        }
      }
      return Interval(minId, maxId);
    };

    resolveExplicitBufferLiveness(getValueLivenessRange);
    resolveAliasBufferLiveness(getValueLivenessRange);
    resolveScratchBufferLiveness(operationId);
    resolveAsyncCopyLiveness();
  }

  void dumpBuffers() const {
    LDBG("Dump bufferRange: id size offset ---------");
    for (auto bufferIter : bufferRange) {
      llvm::dbgs() << "-- " << bufferIter.first->id << " "
                   << bufferIter.first->size << " " << bufferIter.first->offset;
      llvm::dbgs() << " interval " << bufferIter.second.start() << " "
                   << bufferIter.second.end() << "\n";
    }
  }

  void dumpAllocationSize() const {
    LDBG("Dump shared memory allocation size -----------");
    auto liveBuffers = allocation->getLiveBuffers();
    auto analyzedSize = 0;
    for (auto [op, bufferIds] : liveBuffers) {
      auto size = 0;
      for (auto bufferId : bufferIds) {
        auto bufferSize = allocation->getAllocatedSize(bufferId);
        size += bufferSize;
      }
      analyzedSize = std::max(analyzedSize, size);
    }
    llvm::dbgs() << "Allocated: " << allocation->sharedMemorySize
                 << ", analyzed: " << analyzedSize << "\n";
  }

  void dumpInterferenceGraph(const GraphT &interference) const {
    LDBG("\n");
    LDBG("Dump interference graph: \n");
    for (auto edges : interference) {
      llvm::dbgs() << "-- from " << edges.first->id << " to ";
      for (auto node : edges.second) {
        llvm::dbgs() << node->id << "; ";
      }
      llvm::dbgs() << "\n";
    }
  }

  /// Computes the shared memory offsets for all related values.
  /// Paper: Algorithms for Compile-Time Memory Optimization
  /// (https://dl.acm.org/doi/pdf/10.5555/314500.315082)
  void computeOffsets() {
    SmallVector<BufferT *> buffers;
    for (auto bufferIter : bufferRange) {
      buffers.emplace_back(bufferIter.first);
    }

    // Sort buffers by size in descending order to reduce the fragmentation
    // on big buffers caused by smaller buffers. Big buffers have a higher
    // chance to overlap with multiple other buffers, and allocating them first
    // (by calculateStarts) ensures a higher chance that they will occupy a
    // standalone smem slot.
    llvm::stable_sort(
        buffers, [&](BufferT *A, BufferT *B) { return A->size > B->size; });

    calculateStarts(buffers);

    // NOTE: The original paper doesn't consider interference between
    // the bumped ranges. Buffers that previously do not interfere with
    // could interfere after offset bumping if their liveness ranges overlap.
    // Therefore, we rerun the interference graph algorithm after bumping so
    // that we regroup the buffers and color them again. Since we always
    // increase the buffer offset and keep reducing conflicts, we will
    // eventually reach a fixed point.
    GraphT interference;
    buildInterferenceGraph(buffers, interference);
    do {
      allocate(buffers, interference);
      buildInterferenceGraph(buffers, interference);
    } while (!interference.empty());

    LLVM_DEBUG(dumpAllocationSize());
  }

  /// Partition eligibility check: returns true if placing
  /// `buffer` at `proposedOffset` keeps it in different physical partition(s)
  /// than all of its already-placed partition neighbors.
  bool isPartitionEligible(BufferT *buffer, size_t proposedOffset,
                           const DenseSet<BufferT *> &placed) {
    if (partitionSize == 0 || buffer->neighbors.empty())
      return true;

    // Footprints are compared as inclusive partition-index ranges, so a buffer
    // that straddles a partition boundary is handled correctly.
    size_t aLo = getPartitionIndex(proposedOffset, partitionSize);
    size_t aHi =
        getPartitionIndex(proposedOffset + buffer->size - 1, partitionSize);
    for (auto *neighbor : buffer->neighbors) {
      if (!placed.contains(neighbor))
        continue;
      size_t bLo = getPartitionIndex(neighbor->offset, partitionSize);
      size_t bHi = getPartitionIndex(neighbor->offset + neighbor->size - 1,
                                     partitionSize);
      // Inclusive partition ranges overlap -> shares a physical partition.
      if (aLo <= bHi && bLo <= aHi)
        return false;
    }
    return true;
  }

  /// Computes the initial shared memory offsets.
  void calculateStarts(const SmallVector<BufferT *> &buffers) {
    //  v = values in shared memory
    //  t = triplet of (size, start, end)
    //  shared memory space
    //  -
    //  |         *******t4
    //  | /|\ v2 inserts t4, t5, and t6
    //  |  |
    //  | ******t5         ************t6
    //  | ^^^^^v2^^^^^^
    //  |  |      *********************t2
    //  | \|/ v2 erases t1
    //  | ******t1 ^^^^^^^^^v1^^^^^^^^^ ************t3
    //  |---------------------------------------------| liveness range
    //    1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 ...
    // If the available triple's range is less than a given buffer range,
    // we won't know if there has been an overlap without using graph coloring.
    // Start -> Liveness Range
    using TripleMapT = std::multimap<size_t, Interval<size_t>>;
    TripleMapT tripleMap;
    tripleMap.insert(std::make_pair(0, Interval<size_t>()));
    SmallVector<BufferT *> xBuffers = buffers;
    DenseSet<BufferT *> placed;
    while (!xBuffers.empty()) {
      // 1) Pick the lowest-offset available slot.
      auto tripleIt = tripleMap.begin();
      size_t offset = tripleIt->first;
      Interval<size_t> range = tripleIt->second;
      tripleMap.erase(tripleIt);

      // 2) Buffers whose whole liveness fits this slot's liveness range
      // and no other open slot.
      SmallVector<BufferT *> livenessEligible;
      for (auto *buffer : xBuffers) {
        Interval<size_t> live = bufferRange.lookup(buffer);
        if (!live.intersects(range))
          continue;
        if (llvm::none_of(tripleMap, [&](const auto &slot) {
              return slot.second.intersects(live);
            }))
          livenessEligible.push_back(buffer);
      }

      // 3) The first that is also clear of its placed neighbors' partitions
      // (for non-partitioned buffers, simply the first candidate).
      BufferT *chosen = nullptr;
      for (auto *buffer : livenessEligible) {
        size_t alignedOffset = llvm::alignTo(offset, buffer->alignment);
        if (isPartitionEligible(buffer, alignedOffset, placed)) {
          chosen = buffer;
          break;
        }
      }

      // 4) Give `chosen` this slot's offset and split the slot's remaining free
      // space around its liveness. If nothing was partition-eligible, reopen
      // the slot at the smallest offset that clears some conflicting buffer's
      // neighbors so that buffer becomes eligible next iteration; this only
      // ever raises the offset, so the loop keeps making progress. If nothing
      // was even liveness-eligible, the slot is simply dropped.
      //
      //     offset      shared memory     physical partition
      //
      //               +-----------------+
      //               |  requeued slot  |   part 1  -> re-added to tripleMap;
      //               |                 |              P1 placed here next iter
      //       65536   +=================+   <- first boundary past P0's end
      //               |  picked slot    |   part 0  -> P1 is liveness-eligible
      //               |  (P1 blocked)   |              but blocked by P0,
      //               |                 |              so skipped.
      //       40000   +-----------------+
      //               |  P0 (placed)    |   part 0  (P1's neighbor)
      //           0   +-----------------+
      if (chosen) {
        // TODO(Keren): A buffer's size shouldn't be determined here, have to
        // clean it up
        size_t alignOffset = chosen->setOffsetAligned(offset);
        placed.insert(chosen);
        Interval<size_t> xRange = bufferRange.lookup(chosen);
        tripleMap.insert({alignOffset + chosen->size,
                          Interval{std::max(range.start(), xRange.start()),
                                   std::min(range.end(), xRange.end())}});
        // We could either insert (range.start, xRange.start) or (range.start,
        // xRange.end), both are correct and determine the potential buffer
        // offset, and the graph coloring algorithm will solve the interference,
        // if any
        if (range.start() < xRange.start())
          tripleMap.insert({offset, Interval{range.start(), xRange.end()}});
        if (xRange.end() < range.end())
          tripleMap.insert({offset, Interval{xRange.start(), range.end()}});
        xBuffers.erase(std::find(xBuffers.begin(), xBuffers.end(), chosen));
      } else if (!livenessEligible.empty()) {
        assert(partitionSize > 0 &&
               "candidates can only be blocked when partitioning is active");
        size_t newSlotOffset = std::numeric_limits<size_t>::max();
        for (BufferT *buffer : livenessEligible) {
          // Smallest offset at which `buffer` lands in a partition free of all
          // its already-placed neighbors. Stays 0 if it has no placed
          // neighbors.
          size_t clearOffset = 0;
          for (BufferT *neighbor : buffer->neighbors)
            if (placed.contains(neighbor)) {
              // First offset strictly above every physical partition `neighbor`
              // occupies.
              size_t pastNeighbor =
                  (getPartitionIndex(neighbor->offset + neighbor->size - 1,
                                     partitionSize) +
                   1) *
                  partitionSize;
              clearOffset = std::max(clearOffset, pastNeighbor);
            }
          newSlotOffset = std::min(newSlotOffset, clearOffset);
        }
        assert(newSlotOffset > offset && "reopened slot must make progress");
        tripleMap.insert({newSlotOffset, range});
      }
    }
    LLVM_DEBUG(dumpBuffers());
  }

  static bool hasCrossReplicaOverlap(Interval<size_t> x, Interval<size_t> y,
                                     int numReplicas) {
    if (x == y)
      return false;
    size_t xStride = x.size() / numReplicas;
    size_t yStride = y.size() / numReplicas;
    for (int i = 1; i < numReplicas; ++i) {
      size_t xBoundary = x.start() + i * xStride;
      size_t yBoundary = y.start() + i * yStride;
      if (Interval(x.start(), xBoundary).intersects({yBoundary, y.end()}) ||
          Interval(y.start(), yBoundary).intersects({xBoundary, x.end()}))
        return true;
    }
    return false;
  }

  /// Builds a graph of all shared memory values. Edges are created between
  /// shared memory values that are overlapping, or between partition neighbors
  /// that are placed in the same physical partition.
  void buildInterferenceGraph(const SmallVector<BufferT *> &buffers,
                              GraphT &interference) {
    // Reset interference graph
    interference.clear();
    for (auto x : buffers) {
      Interval xSizeRange = {x->offset, x->offset + x->size};
      auto xOpRange = bufferRange.lookup(x);
      auto wsx = x->owner->getParentWithTrait<OpTrait::AsyncRegions>();
      int numReplicas = ttg::lookupNumReplicas(x->owner);
      for (auto y : buffers) {
        if (x == y)
          continue;
        Interval ySizeRange = {y->offset, y->offset + y->size};
        if (!xSizeRange.intersects(ySizeRange))
          continue;

        if (xOpRange.intersects(bufferRange.lookup(y))) {
          interference[x].insert(y);
          continue;
        }

        auto wsy = y->owner->getParentWithTrait<OpTrait::AsyncRegions>();
        // Distinct async regions and replicas can advance independently.
        // Liveness only allows reuse of overlapping bytes within one replica.
        if (wsx && wsx == wsy &&
            (x->owner->getParentRegion() != y->owner->getParentRegion() ||
             (numReplicas > 1 &&
              hasCrossReplicaOverlap(xSizeRange, ySizeRange, numReplicas))))
          interference[x].insert(y);
      }

      // Partition neighbors interfere if they are in the same
      // physical partition. This ensures that different partitions of the
      // same partitioned tensor are placed in different physical partitions.
      // Only check this when partitioning is enabled (partitionSize > 0).
      if (partitionSize > 0) {
        size_t xLo = getPartitionIndex(x->offset, partitionSize);
        size_t xHi = getPartitionIndex(x->offset + x->size - 1, partitionSize);
        for (auto *neighbor : x->neighbors) {
          size_t nLo = getPartitionIndex(neighbor->offset, partitionSize);
          size_t nHi = getPartitionIndex(neighbor->offset + neighbor->size - 1,
                                         partitionSize);
          if (xLo <= nHi && nLo <= xHi)
            interference[x].insert(neighbor);
        }
      }
    }

    LLVM_DEBUG(dumpInterferenceGraph(interference));
  }

  /// Finalizes shared memory offsets considering interference.
  /// For partition neighbors, bumps to the next physical partition boundary
  /// to ensure they are placed in different physical partitions.
  void allocate(const SmallVector<BufferT *> &buffers,
                const GraphT &interference) {
    // Reset shared memory size
    allocation->sharedMemorySize = 0;
    // First-fit graph coloring
    // Neighbors are nodes that interfere with each other.
    // We color a node by finding the index of the first available
    // non-neighboring node or the first neighboring node without any color.
    // Nodes with the same color do not interfere with each other.
    DenseMap<BufferT *, int> colors;
    for (auto value : buffers) {
      colors[value] = (value == buffers[0]) ? 0 : -1;
    }
    SmallVector<bool> available(buffers.size());
    for (auto x : buffers) {
      std::fill(available.begin(), available.end(), true);
      for (auto y : interference.lookup(x)) {
        int color = colors[y];
        if (color >= 0) {
          available[color] = false;
        }
      }
      auto it = std::find(available.begin(), available.end(), true);
      colors[x] = std::distance(available.begin(), it);
      LLVM_DEBUG({
        llvm::dbgs() << "-- color " << x->id << " " << colors[x] << "\n";
      });
    }
    // Finalize allocation
    // color0: [0, 7), [0, 8), [0, 15) -> [0, 7), [0, 8), [0, 15)
    // color1: [7, 9) -> [0 + 1 * 15, 9 + 1 * 15) -> [15, 24)
    // color2: [8, 12) -> [8 + 2 * 15, 12 + 2 * 15) -> [38, 42)
    // TODO(Keren): We are wasting memory here.
    // Nodes with color2 can actually start with 24.
    for (auto x : buffers) {
      size_t newOffset = 0;
      for (auto y : interference.lookup(x)) {
        // Check if y is a partition neighbor of x
        bool isPartitionNeighbor =
            std::find(x->neighbors.begin(), x->neighbors.end(), y) !=
            x->neighbors.end();
        if (isPartitionNeighbor && partitionSize > 0) {
          // For partition neighbors, bump past the neighbor's partition(s) so
          // they end up in different physical partitions.
          size_t offsetPastY =
              (getPartitionIndex(y->offset + y->size - 1, partitionSize) + 1) *
              partitionSize;
          newOffset = std::max(newOffset, offsetPastY);
        } else {
          // Regular interference - just move past the interfering buffer
          newOffset = std::max(newOffset, y->offset + y->size);
        }
      }
      if (colors.lookup(x) != 0)
        x->setOffsetAligned(newOffset);
      allocation->sharedMemorySize =
          std::max(allocation->sharedMemorySize, x->offset + x->size);
    }
    LLVM_DEBUG(dumpBuffers());
  }

private:
  Operation *operation;
  Allocation::FuncAllocMapT *funcAllocMap;
  Allocation *allocation;
  BufferRangeMapT bufferRange;
  AllocationAnalysisScratchSizeFn scratchSizeGetter;
  size_t partitionSize;
};

} // namespace triton

void Allocation::run(FuncAllocMapT &funcAllocMap,
                     triton::AllocationAnalysisScratchSizeFn scratchSizeGetter,
                     size_t sharedMemoryPartitionSize) {
  triton::AllocationAnalysis(getOperation(), &funcAllocMap, this,
                             scratchSizeGetter, sharedMemoryPartitionSize);
}

void Allocation::addPartitionBuffers(Value key, unsigned numPartitions,
                                     size_t partitionSize, size_t alignment) {
  SmallVector<BufferT *> partitionBuffers;
  partitionBuffers.reserve(numPartitions);

  Operation *ownerOp = key.getDefiningOp();

  // Create all partition buffers first
  for (unsigned i = 0; i < numPartitions; ++i) {
    BufferId nextId = bufferIdCounter++;
    auto [it, inserted] = bufferSet.insert_or_assign(
        nextId, BufferT(BufferT::BufferKind::Explicit, nextId, ownerOp,
                        partitionSize, alignment));
    partitionBuffers.push_back(&it->second);
  }

  // Link all different partitions as neighbors.
  // This ensures they are placed in different physical shared memory
  // partitions.
  for (unsigned i = 0; i < numPartitions; ++i) {
    for (unsigned j = 0; j < numPartitions; ++j) {
      if (i != j) {
        partitionBuffers[i]->neighbors.push_back(partitionBuffers[j]);
      }
    }
  }

  // Store all partition buffers in valueBuffer
  // (all partitions share the same liveness range via their owner)
  valueBuffer[key] = std::move(partitionBuffers);
}

std::map<Operation *, SmallVector<Allocation::BufferId>>
Allocation::getLiveBuffers() {
  std::map<Operation *, SmallVector<BufferId>> liveBuffers;

  Operation *rootOperation = getOperation();
  Liveness liveness(rootOperation);
  auto analyzeOperation = [&](Operation *op) -> void {
    auto scratchBuffer = getBufferId(op);
    if (scratchBuffer != InvalidBufferId)
      liveBuffers[op].push_back(scratchBuffer);
    for (auto result : op->getOpResults()) {
      auto bufferIds = getBufferIds(result);
      if (bufferIds.empty())
        continue;
      auto liveOperations = liveness.resolveLiveness(result);
      for (auto depOp : liveOperations) {
        for (auto bufferId : bufferIds)
          liveBuffers[depOp].push_back(bufferId);
      }
    }
  };
  rootOperation->walk(analyzeOperation);
  return liveBuffers;
}

namespace triton {
namespace {

std::string diagnosticJsonString(std::string value) {
  if (!llvm::json::isUTF8(value))
    value = llvm::json::fixUTF8(value);
  return value;
}

llvm::json::Object describeSharedMemoryRange(StringRef kind, size_t offset,
                                             size_t size, Operation *owner) {
  std::string location;
  llvm::raw_string_ostream os(location);
  owner->getLoc().print(os);
  return llvm::json::Object{
      {"kind", kind},
      {"offset", static_cast<int64_t>(offset)},
      {"size", static_cast<int64_t>(size)},
      {"operation", owner->getName().getStringRef()},
      {"location", diagnosticJsonString(std::move(location))}};
}

constexpr llvm::StringLiteral kSharedMemoryBreakdownEncoding = "hex-v1:";

void storeSharedMemoryBreakdown(ModuleOp mod, const llvm::json::Value &report,
                                bool encoded = false) {
  std::string value = llvm::formatv("{0}", report).str();
  if (encoded)
    value = kSharedMemoryBreakdownEncoding.str() + llvm::toHex(value);
  mod->setAttr(kSharedMemoryBreakdownAttr,
               StringAttr::get(mod.getContext(), value));
}

} // namespace

std::optional<std::string> getSharedMemoryBreakdown(ModuleOp mod) {
  auto attr = mod->getAttrOfType<StringAttr>(kSharedMemoryBreakdownAttr);
  if (!attr)
    return std::nullopt;
  StringRef value = attr.getValue();
  if (!value.consume_front(kSharedMemoryBreakdownEncoding))
    return value.str();
  if (value.size() % 2 != 0 ||
      !std::all_of(value.begin(), value.end(),
                   [](char c) { return llvm::isHexDigit(c); }))
    return std::nullopt;
  return llvm::fromHex(value);
}

void encodeSharedMemoryBreakdown(ModuleOp mod) {
  auto attr = mod->getAttrOfType<StringAttr>(kSharedMemoryBreakdownAttr);
  if (!attr || attr.getValue().starts_with(kSharedMemoryBreakdownEncoding))
    return;
  // Preserve readable allocator snapshots, but transport original identifiers
  // opaquely once downstream transformations start changing the IR.
  mod->setAttr(
      kSharedMemoryBreakdownAttr,
      StringAttr::get(mod.getContext(), kSharedMemoryBreakdownEncoding.str() +
                                            llvm::toHex(attr.getValue())));
}

void attachSharedMemoryBreakdown(ModuleOp mod, ModuleAllocation &allocation) {
  constexpr size_t maxAllocations = 32;
  auto roots = allocation.getRoots();
  llvm::sort(roots, [](auto lhs, auto rhs) {
    return SymbolTable::getSymbolName(lhs).getValue() <
           SymbolTable::getSymbolName(rhs).getValue();
  });

  llvm::json::Array functions;
  for (auto root : roots) {
    auto *funcAllocation = allocation.getFuncData(root);
    struct Record {
      Allocation::BufferId id;
      Operation *owner;
      size_t size;
      size_t offset;
    };
    SmallVector<Record> records;
    DenseSet<Allocation::BufferId> seen;
    auto record = [&](Allocation::BufferId id, Operation *owner) {
      if (id != Allocation::InvalidBufferId && seen.insert(id).second)
        records.push_back({id, owner, funcAllocation->getAllocatedSize(id),
                           funcAllocation->getOffset(id)});
    };
    root.walk<WalkOrder::PreOrder>([&](Operation *op) {
      record(funcAllocation->getBufferId(op), op);
      for (Value result : op->getResults())
        for (auto id : funcAllocation->getBufferIds(result))
          record(id, op);
    });
    llvm::stable_sort(records, [](const Record &lhs, const Record &rhs) {
      if (lhs.size != rhs.size)
        return lhs.size > rhs.size;
      return lhs.offset < rhs.offset;
    });

    llvm::json::Array buffers;
    for (const Record &record : ArrayRef(records).take_front(maxAllocations)) {
      bool explicitBuffer = funcAllocation->isExplicitBuffer(record.id);
      StringRef kind = explicitBuffer                               ? "explicit"
                       : funcAllocation->isVirtualBuffer(record.id) ? "virtual"
                                                                    : "scratch";
      auto entry = describeSharedMemoryRange(kind, record.offset, record.size,
                                             record.owner);
      entry["barrier_backed"] =
          explicitBuffer &&
          hasOpOfAnyTypeInForwardSlice<ttng::InitBarrierOp>(record.owner);
      buffers.push_back(std::move(entry));
    }
    functions.push_back(llvm::json::Object{
        {"name", diagnosticJsonString(
                     SymbolTable::getSymbolName(root).getValue().str())},
        {"reserved_bytes",
         static_cast<int64_t>(funcAllocation->getSharedMemorySize())},
        {"allocations", std::move(buffers)},
        {"omitted_allocations",
         static_cast<int64_t>(records.size() -
                              std::min(records.size(), maxAllocations))}});
  }
  storeSharedMemoryBreakdown(
      mod, llvm::json::Object{
               {"version", 1},
               {"reserved_bytes",
                static_cast<int64_t>(allocation.getSharedMemorySize())},
               {"functions", std::move(functions)},
               {"reservations", llvm::json::Array{}}});
}

void appendSharedMemoryReservations(
    ModuleOp mod, ArrayRef<SharedMemoryReservation> reservations) {
  if (reservations.empty())
    return;
  auto attr = mod->getAttrOfType<StringAttr>(kSharedMemoryBreakdownAttr);
  if (!attr)
    return;
  bool encoded = attr.getValue().starts_with(kSharedMemoryBreakdownEncoding);
  auto value = getSharedMemoryBreakdown(mod);
  if (!value) {
    mod->removeAttr(kSharedMemoryBreakdownAttr);
    return;
  }
  auto report = llvm::json::parse(*value);
  if (!report) {
    llvm::consumeError(report.takeError());
    mod->removeAttr(kSharedMemoryBreakdownAttr);
    return;
  }
  auto *object = report->getAsObject();
  auto reserved = object ? object->getInteger("reserved_bytes") : std::nullopt;
  auto *entries = object ? object->getArray("reservations") : nullptr;
  if (!reserved || *reserved < 0 || !entries ||
      object->getInteger("version") != 1) {
    mod->removeAttr(kSharedMemoryBreakdownAttr);
    return;
  }
  for (const auto &reservation : reservations) {
    entries->push_back(
        describeSharedMemoryRange(reservation.kind, reservation.offset,
                                  reservation.size, reservation.owner));
    *reserved = std::max(
        *reserved, static_cast<int64_t>(reservation.offset + reservation.size));
  }
  (*object)["reserved_bytes"] = *reserved;
  storeSharedMemoryBreakdown(mod, *report, encoded);
}

} // namespace triton

} // namespace mlir
