#include "CodePartitionUtility.h"
#include "WarpSpecializationPipeline.h"
#include "mlir/Transforms/Passes.h"
#include "triton/Dialect/TritonGPU/Transforms/Passes.h"

#include <set>

#include "mlir/IR/OperationSupport.h"
#include "mlir/Transforms/RegionUtils.h"
#include "nvidia/include/Dialect/NVWS/IR/Dialect.h"
#include "triton/Analysis/Utility.h"
#include "triton/Dialect/Triton/IR/Types.h"
#include "triton/Dialect/Triton/IR/Utility.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/Transforms/Utility.h"
#include "triton/Dialect/TritonNvidiaGPU/IR/Dialect.h"
#include "llvm/ADT/STLExtras.h"

namespace tt = mlir::triton;
namespace ttg = mlir::triton::gpu;
namespace ttng = ::mlir::triton::nvidia_gpu;
namespace ttnvws = ::mlir::triton::nvws;
namespace mlir {

#define DEBUG_TYPE "tritongpu-warp-spec-lowering"
#define DBGS() (llvm::dbgs() << "[" DEBUG_TYPE "]: ")
#define LDBG(X) LLVM_DEBUG(DBGS() << X << "\n")

namespace {

// Lower to use GetCanonicalWarpIdOp.
// In Hopper, each task is a warpgroup consisting of 4 warps.
const int THREADS_PER_WARP = 32;

// Token lowering emits one CTA barrier after initializing each token's full
// and empty mbarriers.  Consecutive token initializers in the same block can
// share the last barrier: no token user can execute until that barrier, and
// delaying the earlier synchronization only extends initialization ordering.
static void
coalesceAdjacentTokenInitBarriers(ArrayRef<ttg::BarrierOp> initBarriers) {
  // drop_front() asserts on an empty ArrayRef, and a kernel with no tokens
  // reaches here with nothing to coalesce.
  if (initBarriers.empty())
    return;

  DenseSet<Operation *> generatedBarriers;
  for (ttg::BarrierOp barrier : initBarriers)
    generatedBarriers.insert(barrier);

  for (auto [barrier, nextBarrier] :
       llvm::zip(initBarriers, initBarriers.drop_front())) {
    if (barrier->getBlock() != nextBarrier->getBlock())
      continue;

    bool onlyInitScaffolding = true;
    for (Operation *op = barrier->getNextNode(); op != nextBarrier;
         op = op->getNextNode()) {
      if (!op || (!generatedBarriers.contains(op) &&
                  !isa<arith::ConstantOp, ttg::LocalAllocOp,
                       ttg::MemDescIndexOp, ttng::InitBarrierOp>(op))) {
        onlyInitScaffolding = false;
        break;
      }
    }
    if (onlyInitScaffolding)
      barrier->erase();
  }
}

Value getMBarrierPhaseBit(OpBuilder &builder, Operation *op,
                          bool emptyBarrier) {
  auto loc = op->getLoc();
  assert(isa<ttnvws::ProducerAcquireOp>(op) || isa<ttnvws::ConsumerWaitOp>(op));
  Value curPhase;
  if (auto acq = dyn_cast<ttnvws::ProducerAcquireOp>(op))
    curPhase = acq.getPhase();
  else if (auto wait = dyn_cast<ttnvws::ConsumerWaitOp>(op))
    curPhase = wait.getPhase();
  if (emptyBarrier) {
    // curPhase = curPhase xor True for emptyBarrier.
    Value _1_1b = arith::ConstantIntOp::create(builder, loc, 1, 1);
    curPhase = mlir::arith::XOrIOp::create(builder, loc, curPhase, _1_1b);
  }
  LLVM_DEBUG(curPhase.dump());
  return curPhase;
}

void processProducerAcquireOp(OpBuilder &builder, ttnvws::ProducerAcquireOp op,
                              Value bufferEmpty) {
  auto loc = op.getLoc();
  Value phase = getMBarrierPhaseBit(builder, op, true);
  auto i32Ty = builder.getIntegerType(32);
  phase = arith::ExtUIOp::create(builder, loc, i32Ty, phase);
  auto waitOp = ttng::WaitBarrierOp::create(builder, loc, bufferEmpty, phase,
                                            /*pred=*/Value(), /*deps=*/{},
                                            op.getConstraintsAttr());
  assert(op.getOperation()->hasAttr("async_task_id"));
  setAsyncTaskIds(waitOp, getAsyncTaskIds(op.getOperation()));
  copyLoopScheduleInfo(waitOp, op);
}

void processProducerCommitOp(OpBuilder &builder, ttnvws::ProducerCommitOp op,
                             Value bufferFull, ttnvws::TokenLoadType loadType,
                             unsigned fullCnt) {
  auto loc = op.getLoc();
  ttng::ArriveBarrierOp arriveOp;

  assert(loadType != ttnvws::TokenLoadType::AsyncLoadOp);
  arriveOp = ttng::ArriveBarrierOp::create(
      builder, loc, bufferFull, 1, /*pred=*/Value(), /*perThread=*/false,
      op.getConstraintsAttr());

  assert(op.getOperation()->hasAttr("async_task_id"));
  setAsyncTaskIds(arriveOp, getAsyncTaskIds(op.getOperation()));
  copyLoopScheduleInfo(arriveOp, op);
}

void processConsumerWaitOp(OpBuilder &builder, ttnvws::ConsumerWaitOp op,
                           Value bufferFull) {
  auto loc = op.getLoc();
  Value phase = getMBarrierPhaseBit(builder, op, false);
  auto i32Ty = builder.getIntegerType(32);
  phase = arith::ExtUIOp::create(builder, loc, i32Ty, phase);
  auto waitOp = ttng::WaitBarrierOp::create(builder, loc, bufferFull, phase,
                                            /*pred=*/Value(), /*deps=*/{},
                                            op.getConstraintsAttr());
  assert(op.getOperation()->hasAttr("async_task_id"));
  setAsyncTaskIds(waitOp, getAsyncTaskIds(op.getOperation()));
  copyLoopScheduleInfo(waitOp, op);
}

void processConsumerReleaseOp(OpBuilder &builder, ttnvws::ConsumerReleaseOp op,
                              Value bufferEmpty, int numCTAs, unsigned emptyCnt,
                              ttnvws::TokenLoadType loadType) {
  auto loc = op.getLoc();
  auto arriveOp = ttng::ArriveBarrierOp::create(
      builder, loc, bufferEmpty, 1, /*pred=*/Value(), /*perThread=*/false,
      op.getConstraintsAttr());
  // Only a TMA refill writes through the async proxy; ProxyFenceInsertion
  // places the fence once the barrier passes are done moving the arrive.
  if (loadType == ttnvws::TokenLoadType::TMALoadOp &&
      op->hasAttr(ttng::kFenceGenericReadsAttrName))
    arriveOp->setAttr(ttng::kFenceGenericReadsAttrName, builder.getUnitAttr());
  assert(op.getOperation()->hasAttr("async_task_id"));
  setAsyncTaskIds(arriveOp, getAsyncTaskIds(op.getOperation()));
  copyLoopScheduleInfo(arriveOp, op);
}

void lowerTokenOperations(Operation *parentOp, int numCTAs,
                          int numConsumerGroups) {
  SmallVector<Operation *> deprecatedOps;
  SmallVector<Operation *> deprecatedTokenOps;
  DenseMap<Operation *, Value> tokenToFull;
  DenseMap<Operation *, Value> tokenToEmpty;
  SmallVector<ttg::BarrierOp> tokenInitBarriers;
  parentOp->walk([&](ttnvws::CreateTokenOp createTokenOp) {
    ttnvws::TokenLoadType loadType = createTokenOp.getLoadType();
    MLIRContext *context = createTokenOp.getContext();
    OpBuilder builder(createTokenOp);
    Location loc = createTokenOp.getLoc();

    Attribute sharedMemorySpace =
        triton::gpu::SharedMemorySpaceAttr::get(context);
    auto barrierCGALayout = ttg::CGAEncodingAttr::get1DLayout(context, numCTAs);
    auto barrierEncoding = ttg::SwizzledSharedEncodingAttr::get(
        context, 1, 1, 1, {0}, barrierCGALayout);
    Type barrierMemDescType = ttg::MemDescType::get(
        {createTokenOp.getNumBuffers(), numCTAs}, builder.getI64Type(),
        barrierEncoding, sharedMemorySpace,
        /*mutableMemory=*/true);
    Type singleBarrierMemDescType =
        ttg::MemDescType::get({numCTAs}, builder.getI64Type(), barrierEncoding,
                              sharedMemorySpace, /*mutableMemory=*/true);
    // These are created prior to warp_specialize.
    Value bufferFullArray = mlir::triton::gpu::LocalAllocOp::create(
        builder, loc, barrierMemDescType, Value());
    Value bufferEmptyArray = mlir::triton::gpu::LocalAllocOp::create(
        builder, loc, barrierMemDescType, Value());
    bufferFullArray.getDefiningOp()->setAttr(
        kWarpSpecializeGeneratedBarrierAttrName, builder.getUnitAttr());
    bufferEmptyArray.getDefiningOp()->setAttr(
        kWarpSpecializeGeneratedBarrierAttrName, builder.getUnitAttr());
    tokenToFull[createTokenOp.getOperation()] = bufferFullArray;
    tokenToEmpty[createTokenOp.getOperation()] = bufferEmptyArray;

    // Need to check number of warps here. FullBarrier is used for
    // ProducerCommit and ConsumerWait, EmptyBarrier is used for ProducerAcquire
    // and ConsumerRelease. Need to check number of warps for the partition
    // containing ProducerCommit and ConsumerRelease. What if a token has
    // multiple producers or consumers? Check if num_warps agree.
    unsigned producerWarps = 0, consumerWarps = 0;
    // Consumer partitions sharing this token (tile-id broadcast): each one
    // arrives once on the empty barrier.
    unsigned numConsumers = 1;
    if (auto attr = createTokenOp->getAttrOfType<IntegerAttr>(
            kTokenNumConsumersAttrName))
      numConsumers = attr.getInt();
    SmallVector<Operation *> usersForToken;
    for (OpOperand &use : createTokenOp.getResult().getUses()) {
      Operation *user = use.getOwner();
      if (auto wsOp = dyn_cast<ttg::WarpSpecializePartitionsOp>(user)) {
        unsigned opndNum = use.getOperandNumber();
        // Handle the regions. Trace uses of the argument corresponding to the
        // captured value.
        for (Region &region : wsOp.getPartitionRegions()) {
          LDBG("-- region " << region.getNumArguments());
          auto tArg = region.getArgument(opndNum);
          for (Operation *tUser : tArg.getUsers()) {
            // Use of TokenOp via capture of warp_specialize.
            usersForToken.push_back(tUser);
          }
        }
      } else {
        usersForToken.push_back(user);
      }
    }
    // Detect and skip same-partition ProducerCommit/ConsumerWait pairs.
    // When both ops are in the same warp-specialize partition, the
    // synchronization is redundant — program order within a partition
    // already guarantees correctness. This happens for OperandD channels
    // where the MMA accumulator is both produced and consumed in the
    // Gemm partition.
    DenseSet<Operation *> samePartitionOps;
    {
      DenseMap<int, SmallVector<Operation *>> commitsByTask, waitsByTask;
      for (Operation *user : usersForToken) {
        auto taskIds = getAsyncTaskIds(user);
        if (taskIds.size() != 1)
          continue;
        int tid = taskIds[0];
        if (isa<ttnvws::ProducerCommitOp>(user))
          commitsByTask[tid].push_back(user);
        else if (isa<ttnvws::ConsumerWaitOp>(user))
          waitsByTask[tid].push_back(user);
      }
      for (auto &[tid, commits] : commitsByTask) {
        if (waitsByTask.count(tid)) {
          for (auto *op : commits)
            samePartitionOps.insert(op);
          for (auto *op : waitsByTask[tid])
            samePartitionOps.insert(op);
        }
      }
    }

    for (Operation *user : usersForToken) {
      if (dyn_cast<ttnvws::ProducerCommitOp>(user) ||
          dyn_cast<ttnvws::ProducerAcquireOp>(user)) {
        auto nWarps = mlir::triton::gpu::lookupNumWarps(user);
        assert(producerWarps == 0 || producerWarps == nWarps);
        producerWarps = nWarps;
      } else if (dyn_cast<ttnvws::ConsumerReleaseOp>(user) ||
                 dyn_cast<ttnvws::ConsumerWaitOp>(user) ||
                 dyn_cast<ttng::TMAStoreTokenWaitOp>(user)) {
        auto nWarps = mlir::triton::gpu::lookupNumWarps(user);
        // A token shared by several consumer partitions may span partitions
        // with different warp counts.
        assert(numConsumers > 1 || consumerWarps == 0 ||
               consumerWarps == nWarps);
        consumerWarps = nWarps;
      }
    }

    // A shared token's empty barrier counts one arrival per consumer partition,
    // so exactly that many partitions must release it.
    if (numConsumers > 1) {
      DenseSet<int> releasingTasks;
      for (Operation *user : usersForToken)
        if (isa<ttnvws::ConsumerReleaseOp>(user))
          for (AsyncTaskId id : getAsyncTaskIds(user))
            releasingTasks.insert(id);
      if (releasingTasks.size() != numConsumers) {
        createTokenOp.emitError("shared token expects ")
            << numConsumers << " releasing partitions, found "
            << releasingTasks.size();
        llvm::report_fatal_error("shared WS token consumer count mismatch");
      }
    }

    // Full barrier is for ProducerCommit and ConsumerWait.
    unsigned bufferFullCount = loadType == ttnvws::TokenLoadType::TMALoadOp
                                   ? 1
                                   : THREADS_PER_WARP * producerWarps;
    unsigned bufferEmptyCount = THREADS_PER_WARP * consumerWarps;
    for (unsigned i = 0; i < createTokenOp.getNumBuffers(); i++) {
      Value idx = arith::ConstantIntOp::create(builder, loc, i, 32);
      Value barrierFullView = ttg::MemDescIndexOp::create(
          builder, loc, singleBarrierMemDescType, bufferFullArray, idx);
      // EmptyView is used for ConsumerRelease and ProducerAcquire.
      // FullView is for ConsumerWait and ProducerCommit.
      ttng::InitBarrierOp::create(builder, loc, barrierFullView,
                                  1); // bufferFullCount);

      Value barrierEmptyView = ttg::MemDescIndexOp::create(
          builder, loc, singleBarrierMemDescType, bufferEmptyArray, idx);
      ttng::InitBarrierOp::create(builder, loc, barrierEmptyView,
                                  numConsumers);
    }

    assert(numCTAs == 1 && "remote CTA is not supported yet");
    tokenInitBarriers.push_back(mlir::triton::gpu::BarrierOp::create(
        builder, loc, triton::gpu::AddrSpace::Local));

    // Helper function for extracting one index from bufferFullArray.
    auto extractBufferFull = [&](Location loc, Value idx) -> Value {
      return ttg::MemDescIndexOp::create(builder, loc, singleBarrierMemDescType,
                                         bufferFullArray, idx);
    };

    // Helper function for extracting one index from bufferEmptyArray.
    auto extractBufferEmpty = [&](Location loc, Value idx) -> Value {
      return ttg::MemDescIndexOp::create(builder, loc, singleBarrierMemDescType,
                                         bufferEmptyArray, idx);
    };
    auto handleOneUser = [&](Operation *user) -> bool {
      // Skip same-partition ProducerCommit/ConsumerWait pairs — the
      // synchronization is redundant within a single warp group.
      if (samePartitionOps.count(user)) {
        deprecatedOps.push_back(user);
        return true;
      }
      // Here builder is at the user, make sure usage of values outside of
      // warp_specialize is via capture if user is in a partition region.
      // We need bufferFullArray and bufferEmptyArray.
      if (auto op = dyn_cast<ttnvws::ProducerAcquireOp>(user)) {
        Value bufferEmpty = extractBufferEmpty(loc, op.getIdx());
        assert(user->hasAttr("async_task_id"));
        setAsyncTaskIds(bufferEmpty.getDefiningOp(), getAsyncTaskIds(user));
        processProducerAcquireOp(builder, op, bufferEmpty);
        deprecatedOps.push_back(user);
        return true;
      } else if (auto op = dyn_cast<ttnvws::ProducerCommitOp>(user)) {
        Value bufferFull = extractBufferFull(loc, op.getIdx());
        assert(user->hasAttr("async_task_id"));
        setAsyncTaskIds(bufferFull.getDefiningOp(), getAsyncTaskIds(user));
        processProducerCommitOp(builder, op, bufferFull, loadType,
                                bufferFullCount);
        deprecatedOps.push_back(user);
        return true;
      } else if (auto op = dyn_cast<ttnvws::ConsumerWaitOp>(user)) {
        Value bufferFull = extractBufferFull(loc, op.getIdx());
        assert(user->hasAttr("async_task_id"));
        setAsyncTaskIds(bufferFull.getDefiningOp(), getAsyncTaskIds(user));
        processConsumerWaitOp(builder, op, bufferFull);
        deprecatedOps.push_back(user);
        return true;
      } else if (auto op = dyn_cast<ttnvws::ConsumerReleaseOp>(user)) {
        Value bufferEmpty = extractBufferEmpty(loc, op.getIdx());
        assert(user->hasAttr("async_task_id"));
        setAsyncTaskIds(bufferEmpty.getDefiningOp(), getAsyncTaskIds(user));
        processConsumerReleaseOp(builder, op, bufferEmpty, numCTAs,
                                 bufferEmptyCount, loadType);
        deprecatedOps.push_back(user);
        return true;
      } else if (auto op = dyn_cast<ttng::TMAStoreTokenWaitOp>(user)) {
        Value truePred = arith::ConstantIntOp::create(builder, loc, 1, 1);
        for (auto [nvwsTok, nvwsIdx] :
             llvm::zip(op.getNvwsTokens(), op.getNvwsTokenIndices())) {
          Value bufferEmpty = extractBufferEmpty(loc, nvwsIdx);
          setAsyncTaskIds(bufferEmpty.getDefiningOp(), getAsyncTaskIds(user));
          op.addBarrier(bufferEmpty, truePred);
        }
        op.getNvwsTokensMutable().clear();
        op.getNvwsTokenIndicesMutable().clear();
        // Do NOT erase — the op stays with its newly-added real barriers.
        return true;
      }
      return false;
    };

    // Process token users: ProducerAcquireOp, ProducerCommitOp, ConsumerWaitOp,
    // and ConsumerReleaseOp.
    for (Operation *user : usersForToken) {
      builder.setInsertionPoint(user);
      auto loc = user->getLoc();
      handleOneUser(user);
    }

    deprecatedTokenOps.push_back(createTokenOp);
  });
  for (auto op : deprecatedOps) {
    LLVM_DEBUG({
      LDBG("erasing deprecatedOps");
      op->dump();
    });
    op->erase();
  }
  unsigned tokenRemoval = 0;
  // Map from tokenOp to bufferFullArray, bufferEmptyArray.
  // If a tokenOp is used by warp_specialize, remove it and add
  // buffer[Full|Empty]Array.

  for (auto op : deprecatedTokenOps) {
    LLVM_DEBUG({
      LDBG("erasing deprecatedOps");
      op->dump();
    });
    ++tokenRemoval;
    if (auto tokenOp = dyn_cast<ttnvws::CreateTokenOp>(op)) {
      // Check to see if it is used by warpSpec. If yes, eraseOperand and
      // eraseArgument.
      for (OpOperand &use : llvm::make_early_inc_range(tokenOp->getUses())) {
        Operation *user = use.getOwner();
        if (auto wsOp = dyn_cast<ttg::WarpSpecializePartitionsOp>(user)) {
          unsigned opndNum = use.getOperandNumber();
          LDBG("wsOp user numOperands: " << wsOp->getNumOperands() << " idx "
                                         << opndNum);

          LLVM_DEBUG({
            LDBG("prior to erasing " << tokenRemoval);
            parentOp->dump();
          });
          wsOp->eraseOperand(opndNum);
          Value empty = tokenToEmpty[op];
          Value full = tokenToFull[op];
          wsOp->insertOperands(wsOp.getNumOperands(), full);
          wsOp->insertOperands(wsOp.getNumOperands(), empty);
          // Handle the regions.
          for (Region &region : wsOp.getPartitionRegions()) {
            LDBG("-- region " << region.getNumArguments());
            auto tArg = region.getArgument(opndNum);
            region.eraseArgument(opndNum);
            BlockArgument arg =
                region.addArgument(full.getType(), full.getLoc());
            replaceAllUsesInRegionWith(full, arg, region);
            BlockArgument arg2 =
                region.addArgument(empty.getType(), empty.getLoc());
            replaceAllUsesInRegionWith(empty, arg2, region);
          }
        }
      }
    }
    op->erase();
  }

  coalesceAdjacentTokenInitBarriers(tokenInitBarriers);

  assert(numCTAs == 1 && "remote CTA is not supported yet");
  LLVM_DEBUG({
    LDBG("after lowering");
    parentOp->dump();
  });
}

} // namespace

void doTokenLowering(triton::FuncOp funcOp, unsigned numConsumerGroups) {
  ModuleOp mod = funcOp.getOperation()->getParentOfType<ModuleOp>();
  int numCTAs = ttg::TritonGPUDialect::getNumCTAs(mod);

  // lowerGetAsyncTaskIdOp(mod, numConsumerGroups);
  lowerTokenOperations(mod, numCTAs, numConsumerGroups);
}

} // namespace mlir
