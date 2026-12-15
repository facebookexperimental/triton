#include "TritonAMDGPUToLLVM/MembarUtility.h"
#include "AsyncUtility.h"
#include "Dialect/TritonAMDGPU/IR/Dialect.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/LLVMIR/ROCDLDialect.h"
#include "mlir/IR/DialectRegistry.h"
#include "triton/Analysis/Membar.h"
#include "triton/Analysis/Utility.h"
#include "triton/Conversion/TritonGPUToLLVM/Utility.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/LinearLayoutConversions.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/TypeSwitch.h"

namespace mlir::triton::AMD {
namespace {
// Returns true if
// 1) op2 is a LocalLoad synced via AsyncWait and op1 is an AsyncLoad into the
//    same buffer (RAW).
// 2) both are AsyncLoad
bool filterAsyncLocalLoadsDependencies(Operation *op1, Operation *op2,
                                       Allocation *allocation) {
  auto isAsyncLoad = [](Operation *op) {
    return op->hasTrait<mlir::OpTrait::GlobalToLocalCopyTrait>();
  };
  auto isLocalLoadWithAsyncWaitToken = [](Operation *op) {
    auto localLoad = llvm::dyn_cast<triton::gpu::LocalLoadOp>(op);
    return localLoad && isSyncedViaAsyncWait(localLoad);
  };
  // Returns the local memory operands an op reads from or writes to. Fused TDM
  // copies write to several destinations, hence the vector.
  auto getMemdescValues = [](Operation *op) -> SmallVector<Value> {
    return llvm::TypeSwitch<Operation *, SmallVector<Value>>(op)
        .Case<triton::amdgpu::BufferLoadToLocalOp>(
            [](auto op) -> SmallVector<Value> { return {op.getDest()}; })
        .Case<triton::gpu::AsyncCopyGlobalToLocalOp,
              triton::amdgpu::AsyncTDMCopyGlobalToLocalOp>(
            [](auto op) -> SmallVector<Value> { return {op.getResult()}; })
        .Case<triton::amdgpu::AsyncTDMFusedCopyGlobalToLocalOp>(
            [](auto op) -> SmallVector<Value> {
              return llvm::to_vector(op.getDests());
            })
        .Case<triton::amdgpu::AsyncTDMGatherOp>(
            [](auto op) -> SmallVector<Value> { return {op.getDst()}; })
        .Case<triton::gpu::LocalLoadOp>(
            [](auto op) -> SmallVector<Value> { return {op.getSrc()}; })
        .Default([](Operation *) { return SmallVector<Value>{}; });
  };

  // Early return if neither operands are an AsyncLoad
  if (!isAsyncLoad(op1) && !isAsyncLoad(op2)) {
    return false;
  }
  // Filter if both operands are an AsyncLoad
  if (isAsyncLoad(op1) && isAsyncLoad(op2)) {
    return true;
  }

  SmallVector<Value> op1Memdescs = getMemdescValues(op1);
  SmallVector<Value> op2Memdescs = getMemdescValues(op2);
  if (op1Memdescs.empty() || op2Memdescs.empty())
    return false;

  auto collectBufferIds = [&](ArrayRef<Value> memdescs) {
    Allocation::BufferIdSetT bufferIds;
    for (Value memdesc : memdescs) {
      auto ids = allocation->getAllBufferIdsWithAliases(memdesc);
      bufferIds.insert(ids.begin(), ids.end());
    }
    return bufferIds;
  };
  auto op1BufferIds = collectBufferIds(op1Memdescs);
  auto op2BufferIds = collectBufferIds(op2Memdescs);

  // Check if operations access the same buffer
  bool sameBuffer = llvm::any_of(
      op1BufferIds, [&](auto id) { return op2BufferIds.contains(id); });

  if (!sameBuffer)
    return false;

  // Filter only the RAW direction: the AsyncWait orders the synced LocalLoad
  // after the AsyncLoad, but not a later refill of the same buffer (WAR).
  return isLocalLoadWithAsyncWaitToken(op2);
}

// A deliberately narrow reuse rule. Equal concrete tensor types select
// equal shared swizzles, and equal allocation intervals select the same base.
// Warp-local, injective layouts therefore give both conversions the same
// disjoint per-wave byte partitions. Membar pairs this proof with a leading
// wave fence only when allocated scratch has an unsynchronized read-to-write
// dependency, without rendezvousing waves.
bool filterWarpLocalScratchReuse(Operation *op1, Operation *op2,
                                 Allocation *allocation) {
  auto first = dyn_cast<triton::gpu::ConvertLayoutOp>(op1);
  auto second = dyn_cast<triton::gpu::ConvertLayoutOp>(op2);
  if (!first || !second || op1 == op2 || op1->getBlock() != op2->getBlock() ||
      !op1->isBeforeInBlock(op2))
    return false;
  auto srcTy = cast<RankedTensorType>(first.getSrc().getType());
  auto dstTy = cast<RankedTensorType>(first.getType());
  if (!srcTy.getEncoding() || !dstTy.getEncoding() ||
      srcTy != second.getSrc().getType() || dstTy != second.getType())
    return false;

  auto firstId = allocation->getBufferId(op1);
  auto secondId = allocation->getBufferId(op2);
  if (firstId == Allocation::InvalidBufferId ||
      secondId == Allocation::InvalidBufferId)
    return false;
  auto interval = allocation->getAllocatedInterval(firstId);
  if (interval != allocation->getAllocatedInterval(secondId))
    return false;

  // Restrict this first rule to one complete, non-broadcast scratch image.
  // Partial/repeated scratch images need their physical wave partition proved
  // separately; different bases cannot be accepted on logical layout alone.
  auto elemTy = srcTy.getElementType();
  if (!elemTy.isIntOrFloat())
    return false;
  unsigned bitwidth = elemTy.getIntOrFloatBitWidth();
  if ((bitwidth != 8 && bitwidth != 16 && bitwidth != 32 && bitwidth != 64) ||
      interval.size() != srcTy.getNumElements() * (bitwidth / 8))
    return false;
  auto srcLayout = triton::gpu::toLinearLayout(srcTy);
  auto dstLayout = triton::gpu::toLinearLayout(dstTy);
  if (!srcLayout.isInjective() || !dstLayout.isInjective())
    return false;
  // Equal types can select different lowerings through forceWarpShuffle.
  // Both operations must actually use the shared-memory scratch image.
  if (!mlir::cvtNeedsSharedMemory(first) || !mlir::cvtNeedsSharedMemory(second))
    return false;
  auto warp = StringAttr::get(op1->getContext(), "warp");
  return mlir::isCvtDimSync(srcTy, dstTy, warp);
}

// With asyncmark tracking (CDNA3/CDNA4), buffer_load_to_local and
// async_copy_global_to_local lower to async LDS DMA
// (llvm.amdgcn.*.load.async.lds). Only an async wait (wait.asyncmark) completes
// its LDS write: LLVM leaves async LDS DMA out of the waits it emits for a
// release fence, so a workgroup barrier issued between the copy and a later
// read waits for nothing the copy wrote. The barrier that publishes the copy
// after its async wait comes from the wait's completion state, not from this
// edge, so the RAW edge from the copy to any LDS read can be dropped.
bool filterReadAfterAsyncCopy(Operation *op1, Operation *op2, bool op1IsRead,
                              bool op2IsRead) {
  if (op1IsRead || !op2IsRead ||
      op2->hasTrait<mlir::OpTrait::GlobalToLocalCopyTrait>())
    return false;
  return isa<triton::amdgpu::BufferLoadToLocalOp,
             triton::gpu::AsyncCopyGlobalToLocalOp>(op1);
}

bool filterLDSMemoryBarriersDependencies(Operation *op1, Operation *op2) {
  auto isLDSMemoryBarrierOp = [](Operation *op) {
    if (llvm::isa<triton::amdgpu::InitBarrierOp,
                  triton::amdgpu::ArriveBarrierOp,
                  triton::amdgpu::AsyncCopyMbarrierArriveOp,
                  triton::amdgpu::WaitBarrierOp>(op))
      return true;
    // A copy carrying an mbarrier arrives on it once complete, so the mbarrier
    // already orders it workgroup-wide. Copies without one are ordered by an
    // async wait, whose counter is per wave, so they are not covered here.
    if (auto mbarrierOp = llvm::dyn_cast<triton::gpu::MBarrierOpInterface>(op))
      return mbarrierOp.getBarrier() != nullptr;
    return false;
  };

  return (isLDSMemoryBarrierOp(op1) && isLDSMemoryBarrierOp(op2));
}
} // namespace

bool membarFilter(Operation *op1, Operation *op2, bool /*op1IsRead*/,
                  bool /*op2IsRead*/, Allocation *allocation,
                  const AllocationSlice &, const AllocationSlice &) {
  return (filterAsyncLocalLoadsDependencies(op1, op2, allocation) ||
          filterLDSMemoryBarriersDependencies(op1, op2));
}

MembarFilterFn getMembarFilter(bool copiesCompleteOnlyAtAsyncWait) {
  return [copiesCompleteOnlyAtAsyncWait](
             Operation *op1, Operation *op2, bool op1IsRead, bool op2IsRead,
             Allocation *allocation, const AllocationSlice &slice1,
             const AllocationSlice &slice2) {
    return membarFilter(op1, op2, op1IsRead, op2IsRead, allocation, slice1,
                        slice2) ||
           (copiesCompleteOnlyAtAsyncWait &&
            filterReadAfterAsyncCopy(op1, op2, op1IsRead, op2IsRead));
  };
}

MembarScratchSync getWarpLocalScratchSync() {
  return {filterWarpLocalScratchReuse, [](Operation *op, OpBuilder &builder) {
            // Repeated Membar runs retain the real fence rather than trusting
            // an input attribute to stand for synchronization.
            auto previous =
                dyn_cast_or_null<LLVM::CallIntrinsicOp>(op->getPrevNode());
            if (previous && previous.getIntrin() == "llvm.amdgcn.wave.barrier")
              return;
            LLVM::createLLVMIntrinsicCallOp(builder, op->getLoc(),
                                            "llvm.amdgcn.wave.barrier", {}, {});
          }};
}

namespace {
// External model that stamps the marker interface onto an upstream ROCDL op we
// do not own. The interface has no methods, so the model body is empty.
template <typename OpT>
struct SchedulingBarrierModel
    : public ::mlir::triton::gpu::SchedulingBarrierOpInterface::ExternalModel<
          SchedulingBarrierModel<OpT>, OpT> {};
} // namespace

void registerSchedulingBarrierExternalModel(DialectRegistry &registry) {
  registry.addExtension(+[](MLIRContext *ctx, ROCDL::ROCDLDialect *) {
    ROCDL::SchedBarrier::attachInterface<
        SchedulingBarrierModel<ROCDL::SchedBarrier>>(*ctx);
    ROCDL::SchedGroupBarrier::attachInterface<
        SchedulingBarrierModel<ROCDL::SchedGroupBarrier>>(*ctx);
  });
}

triton::BarrierStages AMDMembarAnalysis::getBarrierStages(Operation *op) {
  // By convention no shared-memory access sits between the signal and its
  // wait, so the signal is the earliest point synchronizing earlier accesses.
  // This also lets an async wait right before the signal defer to it.
  if (isa<triton::amdgpu::WorkgroupBarrierSignalOp,
          triton::amdgpu::WorkgroupBarrierWaitOp>(op)) {
    triton::BarrierStages stages;
    stages.beforeMemoryEffects = true;
    return stages;
  }
  return MembarAnalysis::getBarrierStages(op);
}
} // namespace mlir::triton::AMD
