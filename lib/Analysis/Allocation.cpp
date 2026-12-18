#include "triton/Analysis/Allocation.h"

#include <algorithm>
#include <limits>

#include "mlir/Analysis/Liveness.h"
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
    if (isSharedMemoryReuseDisabled())
      makeEveryBufferLiveForWholeFunction();
    computeOffsets();
  }

  /// `ttg.disable_smem_reuse` trades shared memory for synchronization: when
  /// two buffers share bytes, Membar must order the last access of one before
  /// the first access of the other, which can add a barrier per loop
  /// iteration.
  bool isSharedMemoryReuseDisabled() const {
    auto mod = operation->getParentOfType<ModuleOp>();
    auto attr = mod ? mod->getAttrOfType<BoolAttr>(
                          gpu::AttrDisableSharedMemoryReuseName)
                    : BoolAttr();
    return attr && attr.getValue();
  }

  /// Every buffer conflicts with every other, so no two share bytes.
  void makeEveryBufferLiveForWholeFunction() {
    for (auto &bufferIter : bufferRange)
      bufferIter.second =
          Interval<size_t>(0, std::numeric_limits<size_t>::max());
  }

  /// Initializes explicitly defined shared memory values for a given operation.
  void getExplicitValueSize(Operation *op) {
    auto alloc = dyn_cast<gpu::LocalAllocOp>(op);
    if (!alloc || !alloc.isSharedMemoryAlloc())
      return;
    auto allocType = alloc.getType();
    auto alignment = alloc.getAlignmentOrDefault();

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
      unsigned numPartitions = partitionedEnc.getNumPartitions();
      unsigned numGroups = partitionedEnc.getNumGroups();
      unsigned numLogicalPieces = partitionedEnc.getNumLogicalPieces();

      // Calculate size per logical piece
      int64_t totalNumElems = gpu::getAllocationElems(
          allocType.getEncoding(), allocType.getAllocShape());
      if (auto padded = gpu::getPaddedEncoding(allocType.getEncoding()))
        totalNumElems = padded.getPaddedSize({totalNumElems});

      int64_t totalBytes =
          totalNumElems *
          getIntOrFloatOrPtrBitWidth(allocType.getElementType()) / 8;
      int64_t pieceSize = totalBytes / numLogicalPieces;

      // Each partition buffer contains all groups concatenated
      int64_t partitionBufferSize = pieceSize * numGroups;

      // Create buffers for each partition. All partition buffers are neighbors
      // (must be placed in different physical shared memory partitions).
      allocation->addPartitionBuffers(alloc, numPartitions, partitionBufferSize,
                                      alignment);
      return;
    }

    // Standard (non-partitioned) buffer allocation
    int64_t numElems = gpu::getAllocationElems(allocType.getEncoding(),
                                               allocType.getAllocShape());
    if (auto padded = gpu::getPaddedEncoding(allocType.getEncoding()))
      numElems = padded.getPaddedSize({numElems});
    int64_t bytes =
        numElems * getIntOrFloatOrPtrBitWidth(allocType.getElementType()) / 8;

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
