#include "CodePartitionUtility.h"
#include "mlir/Analysis/SliceAnalysis.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Interfaces/InferTypeOpInterface.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "mlir/Transforms/Passes.h"
#include "nvidia/include/Dialect/NVGPU/IR/Dialect.h"
#include "nvidia/include/Dialect/NVWS/IR/Dialect.h"
#include "triton/Analysis/Utility.h"
#include "triton/Dialect/Triton/IR/Utility.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/Transforms/Passes.h"
#include "triton/Dialect/TritonGPU/Transforms/PipeliningUtility.h"
#include "triton/Dialect/TritonGPU/Transforms/TritonGPUConversion.h"
#include "triton/Dialect/TritonNvidiaGPU/Transforms/TMAUtilities.h"
#include "triton/Tools/Sys/GetEnv.h"
#include "llvm/ADT/SmallPtrSet.h"
#include <list>
#include <optional>
#include <unordered_set>

namespace tt = mlir::triton;
namespace ttg = mlir::triton::gpu;
namespace ttng = ::mlir::triton::nvidia_gpu;
namespace ttnvws = ::mlir::triton::nvws;
namespace nvgpu = ::mlir::triton::nvgpu;
namespace mlir {

// A load whose register users all run in its own task needs no channel buffer.
static bool isConsumedOnlyInOwnTask(tt::DescriptorLoadOp load) {
  SmallVector<AsyncTaskId> ids = getAsyncTaskIds(load);
  return ids.size() == 1 &&
         llvm::all_of(load->getUsers(), [&](Operation *user) {
           return getAsyncTaskIds(user) == ids;
         });
}

#define DEBUG_TYPE "nvgpu-ws-lower-mem"
#define DBGS() (llvm::dbgs() << "[" DEBUG_TYPE "]: ")
#define LDBG(X) LLVM_DEBUG(DBGS() << X << "\n")

// Can a TMA copy land directly in a buffer with this encoding? Mirrors
// verifyTMAEncoding() in TritonNvidiaGPU/IR/Ops.cpp: the destination of an
// async_tma_copy_global_to_local must be NVMMA shared, untransposed, and (once
// the descriptor carries an encoding) agree with it. A consumer-owned buffer
// can legitimately fail this -- a block-scale load is consumed through a
// #ttg.shared_linear alloc that a memdesc_reshape/trans chain feeds to
// tmem_copy -- in which case the load needs its own NVMMA landing buffer.
static bool isValidTMADestEncoding(Attribute bufferEnc, Attribute descEnc) {
  auto nvmma = dyn_cast_or_null<ttg::NVMMASharedEncodingAttr>(bufferEnc);
  if (!nvmma || nvmma.getTransposed())
    return false;
  // No descriptor encoding yet: only the NVMMA requirement is checked.
  if (!descEnc)
    return true;
  auto descNvmma = dyn_cast<ttg::NVMMASharedEncodingAttr>(descEnc);
  // Encodings may differ in rank for rank-reducing loads, so compare fields.
  return descNvmma && descNvmma.getTransposed() == nvmma.getTransposed() &&
         descNvmma.getSwizzlingByteWidth() == nvmma.getSwizzlingByteWidth() &&
         descNvmma.getElementBitWidth() == nvmma.getElementBitWidth() &&
         descNvmma.getFp4Padded() == nvmma.getFp4Padded();
}

static bool isScheduleRematerialization(Operation *op) {
  return isa<ttg::ConvertLayoutOp, tt::BroadcastOp, tt::ExpandDimsOp>(op);
}

static void eraseDeadScheduleRematerializations(Value value) {
  SmallVector<Operation *> worklist(value.getUsers());
  SmallVector<Operation *> candidates;
  llvm::SmallPtrSet<Operation *, 8> visited;
  while (!worklist.empty()) {
    Operation *op = worklist.pop_back_val();
    if (!isScheduleRematerialization(op))
      continue;
    if (!visited.insert(op).second)
      continue;
    candidates.push_back(op);
    for (Value result : op->getResults())
      llvm::append_range(worklist, result.getUsers());
  }

  bool changed = true;
  while (changed) {
    changed = false;
    for (Operation *&op : llvm::reverse(candidates)) {
      if (op && op->use_empty()) {
        op->erase();
        op = nullptr;
        changed = true;
      }
    }
  }
}

// Encoding to give a consumer buffer the TMA engine will write directly, or
// nullopt when the load must not be fused into it. A buffer that already is a
// legal TMA destination is kept as-is. One that is not may still be reusable:
// a block-scale alloc carries a #ttg.shared_linear encoding that describes the
// same layout as the descriptor's NVMMA one, so adopting the descriptor's
// spelling keeps the direct TMA write and moves no data. Only when the layouts
// genuinely differ does the load need its own landing buffer.
static std::optional<Attribute>
getTMAWritableEncoding(tt::DescriptorLoadOp load, RankedTensorType tensorType,
                       ttg::MemDescType allocType, Attribute descEnc) {
  Attribute allocEncoding = allocType.getEncoding();
  if (isValidTMADestEncoding(allocEncoding, descEnc))
    return allocEncoding;

  // Same encoding the unfused path below would allocate.
  Attribute loweredEnc =
      ttng::getEncodingFromDescriptor(load, tensorType, load.getDesc());
  auto loweredLayout = dyn_cast_or_null<ttg::LayoutEncodingTrait>(loweredEnc);
  auto allocLayout = dyn_cast_or_null<ttg::LayoutEncodingTrait>(allocEncoding);
  if (loweredLayout && allocLayout &&
      ttg::areLayoutsEquivalent(allocType.getShape(), loweredLayout,
                                allocLayout))
    return loweredEnc;

  return std::nullopt;
}

// Scope: MMAv5 operands whose shared-memory copy is written by the MMA's own
// partition from a descriptor load or gather.
//  - An alloc with no async task is outside the warp-specialized loop: it is
//    written once before the partitions start, so it cannot race.
//  - Pointer-load (tt.load) sources are not checked. A persistent MMAv5 GEMM
//    with pointer-load operands currently fails in code partitioning
//    (handleOperandD asserts) before it could race; revisit this check once
//    that compiles.
//  - Hopper warp_group_dot is not affected: WGMMAPipeline keeps a dot
//    synchronous (warp_group_dot_wait 0) unless its shared operands are
//    multi-buffered or loop-invariant, so a register-staged operand is never
//    overwritten while a wgmma still reads it.
bool hasRegisterStagedMMAOperand(triton::FuncOp funcOp) {
  bool found = false;
  funcOp.walk([&](ttng::MMAv5OpInterface mma) {
    SmallVector<AsyncTaskId> mmaTasks = getAsyncTaskIds(mma);
    for (Value operand : {mma.getA(), mma.getB()}) {
      while (auto trans = operand.getDefiningOp<ttg::MemDescTransOp>())
        operand = trans.getSrc();
      auto alloc = operand.getDefiningOp<ttg::LocalAllocOp>();
      if (!alloc || !alloc.getSrc())
        continue;
      if (!llvm::any_of(getAsyncTaskIds(alloc), [&](AsyncTaskId id) {
            return llvm::is_contained(mmaTasks, id);
          }))
        continue;
      Value src = alloc.getSrc();
      while (auto cvt = src.getDefiningOp<ttg::ConvertLayoutOp>())
        src = cvt.getSrc();
      // A gather is never lowered to a TMA copy into its alloc, so the alloc
      // is always filled from registers.
      if (src.getDefiningOp<tt::DescriptorGatherOp>()) {
        found = true;
        return WalkResult::interrupt();
      }
      auto load = src.getDefiningOp<tt::DescriptorLoadOp>();
      if (!load)
        continue;
      // Mirror doConvertDescriptorLoadsToNVWS: the TMA copy lands in the alloc
      // only when the alloc is the load's sole user and a legal destination.
      auto tensorType = dyn_cast<RankedTensorType>(load.getType());
      Attribute descEnc =
          cast<tt::TensorDescType>(load.getDesc().getType()).getSharedLayout();
      bool fused = tensorType && load->hasOneUse() &&
                   *load->user_begin() == alloc.getOperation() &&
                   getTMAWritableEncoding(
                       load, tensorType,
                       cast<ttg::MemDescType>(alloc.getType()), descEnc);
      if (!fused) {
        found = true;
        return WalkResult::interrupt();
      }
    }
    return WalkResult::advance();
  });
  return found;
}

LogicalResult doConvertDescriptorLoadsToNVWS(triton::FuncOp funcOp) {
  // Schedule rematerialization can leave dead per-task clones attached to a
  // descriptor load. Remove only dead layout-rematerialization chains before
  // deriving the replacement local_load's consumer task IDs; whole-function
  // DCE would also erase intentionally dead consumers in test/debug IR.
  SmallVector<tt::DescriptorLoadOp> loads;
  funcOp.walk([&](tt::DescriptorLoadOp load) { loads.push_back(load); });
  // [3.8-only] No partitions: nothing will consume NVWS loads, so keep tt loads.
  if (getNestedAsyncTaskIds(funcOp).empty())
    return success();
  DenseSet<Operation *> keptLoads;
  bool singleTask = getNestedAsyncTaskIds(funcOp).size() == 1;

  for (tt::DescriptorLoadOp load : loads) {
    eraseDeadScheduleRematerializations(load.getResult());
    if (load.getResult().use_empty()) {
      load.erase();
      continue;
    }

    auto tensorType = dyn_cast<RankedTensorType>(load.getType());
    if (!tensorType)
      return load.emitError("expected a ranked tensor descriptor load result");
    Attribute descEnc =
        cast<tt::TensorDescType>(load.getDesc().getType()).getSharedLayout();

    ttg::LocalStoreOp soleStore;
    ttg::LocalAllocOp soleAlloc;
    if (load->hasOneUse())
      soleStore = dyn_cast<ttg::LocalStoreOp>(*load->getUsers().begin());
    if (load->hasOneUse())
      soleAlloc = dyn_cast<ttg::LocalAllocOp>(*load->getUsers().begin());
    // A store in a nested region may be conditional or use a view defined
    // there; keep it and load into a fresh buffer instead.
    if (soleStore && soleStore->getBlock() != load->getBlock())
      soleStore = nullptr;

    // Only reuse the consumer's buffer when the TMA copy can actually target
    // it; otherwise fall through to the register-consumed path below, which
    // allocates an NVMMA buffer and local_loads out of it (what the upstream
    // tt.descriptor_load lowering does for every load).
    if (soleStore && !isValidTMADestEncoding(
                         soleStore.getDst().getType().getEncoding(), descEnc))
      soleStore = nullptr;
    Attribute fusedEncoding;
    if (soleAlloc) {
      if (auto encoding = getTMAWritableEncoding(
              load, tensorType, cast<ttg::MemDescType>(soleAlloc.getType()),
              descEnc)) {
        fusedEncoding = *encoding;
      } else {
        // Don't fuse. Clearing `soleAlloc` does double duty: the load falls
        // through to its own TMA-compatible buffer below, and the alloc stays
        // off the erase list since we no longer consume it.
        soleAlloc = nullptr;
      }
    }

    OpBuilderWithAsyncTaskIds builder(load);
    builder.setInsertionPoint(load);
    // With one task there is no channel to feed, and converting a
    // register-consumed load would give code partitioning a same-task channel
    // in a loop that carries no accumCnt.
    if (singleTask && !soleStore && !soleAlloc &&
        isConsumedOnlyInOwnTask(load)) {
      keptLoads.insert(load);
      continue;
    }

    Value buffer;
    if (soleStore) {
      buffer = soleStore.getDst();
    } else if (soleAlloc) {
      auto oldType = cast<ttg::MemDescType>(soleAlloc.getType());
      auto bufferType = ttg::MemDescType::get(
          oldType.getShape(), oldType.getElementType(), fusedEncoding,
          oldType.getMemorySpace(), /*mutableMemory=*/true);
      auto newAlloc = builder.createWithAsyncTaskIds<ttg::LocalAllocOp>(
          soleAlloc.getLoc(), bufferType);
      newAlloc->setAttrs(soleAlloc->getAttrs());
      triton::replaceUsesAndPropagateType(builder, soleAlloc,
                                          newAlloc.getResult());
      buffer = newAlloc.getResult();
      builder.setInsertionPointAfter(newAlloc);
    } else {
      auto encoding =
          ttng::getEncodingFromDescriptor(load, tensorType, load.getDesc());
      auto memorySpace = ttg::SharedMemorySpaceAttr::get(load.getContext());
      auto bufferType = ttg::MemDescType::get(
          tensorType.getShape(), tensorType.getElementType(), encoding,
          memorySpace, /*mutableMemory=*/true);
      buffer = builder
                   .createWithAsyncTaskIds<ttg::LocalAllocOp>(load.getLoc(),
                                                              bufferType)
                   .getResult();
    }

    if (Operation *bufferDef = buffer.getDefiningOp();
        bufferDef && bufferDef->getBlock() == load->getBlock() &&
        load->isBeforeInBlock(bufferDef)) {
      bool defMovable = llvm::all_of(bufferDef->getOperands(), [&](Value v) {
        Operation *def = v.getDefiningOp();
        return !def || def->getBlock() != load->getBlock() ||
               def->isBeforeInBlock(load);
      });
      // The destination's operands are computed after the load: issue the
      // copy at the store rather than hoisting their chain.
      if (defMovable)
        bufferDef->moveBefore(load);
      else if (soleStore && soleStore->getBlock() == load->getBlock())
        builder.setInsertionPoint(soleStore);
      else
        return load.emitError(
            "descriptor load destination is defined after the load");
    }

    uint32_t txCount =
        ttng::getDescriptorLoadBytes(cast<ttg::MemDescType>(buffer.getType()));
    auto nvwsLoad = builder.createWithAsyncTaskIds<ttnvws::DescriptorLoadOp>(
        load.getLoc(), load.getDesc(), load.getIndices(), txCount, buffer,
        load.getCache(), load.getEvict());
    nvwsLoad->setAttrs(load->getAttrs());

    if (soleStore) {
      soleStore.erase();
    } else if (soleAlloc) {
      soleAlloc.erase();
    } else {
      // Register-consumed load (e.g. the m/Di softmax metadata). Tag the
      // local_load with the *consumer* partitions and their loop schedule --
      // not the producer's -- so the nvws.descriptor_load's SMEM buffer serves
      // directly as the cross-partition channel (one buffer). Inheriting the
      // producer task id instead materializes the value in the producer
      // partition and forces doBufferAllocation to create a *second*
      // cross-partition channel buffer, doubling the SMEM footprint that the
      // original tt.descriptor_load path kept unified (SMEM/TMEM overflow in FA
      // backward).
      builder.setAsyncTaskIdsFromValueUsers(load.getResult());
      builder.setLoopScheduleInfoFromOp(*load->getUsers().begin());
      auto localLoad = builder.createWithAsyncTaskIds<ttg::LocalLoadOp>(
          load.getLoc(), load.getType(), buffer);
      load.replaceAllUsesWith(localLoad.getResult());
    }
    load.erase();
  }

  bool hasUnconvertedLoad = false;
  funcOp.walk([&](tt::DescriptorLoadOp load) {
    if (keptLoads.contains(load))
      return;
    load.emitError("descriptor load was not converted for AutoWS");
    hasUnconvertedLoad = true;
  });
  return failure(hasUnconvertedLoad);
}

Value createBufferView(OpBuilderWithAsyncTaskIds &builder, Value alloc,
                       Value idx) {
  assert(isa<triton::gpu::MemDescType>(alloc.getType()) &&
         "Expected MemDescType");
  auto allocDescType = cast<triton::gpu::MemDescType>(alloc.getType());
  SmallVector<int64_t> shape;
  assert(allocDescType.getShape().size() > 1 &&
         "Expected multi-dimensional memdesc (e.g., Nx...) for subview");
  shape.insert(shape.end(), allocDescType.getShape().begin() + 1,
               allocDescType.getShape().end());
  auto viewDescType = triton::gpu::MemDescType::get(
      shape, allocDescType.getElementType(), allocDescType.getEncoding(),
      allocDescType.getMemorySpace(), allocDescType.getMutableMemory());
  return triton::gpu::MemDescIndexOp::create(builder, alloc.getLoc(),
                                             viewDescType, alloc, idx);
}

namespace {

Value getTMALoadBufferForStage(OpBuilderWithAsyncTaskIds &builder, Value buffer,
                               Value bufferIdx) {
  auto currentView = buffer.getDefiningOp<ttg::MemDescIndexOp>();
  if (!currentView)
    return buffer;
  return createBufferView(builder, currentView.getSrc(), bufferIdx);
}

} // namespace

static Value mapBarrierTo2CTALeader(OpBuilderWithAsyncTaskIds &builder,
                                    Location loc, Value barrier) {
  MLIRContext *ctx = builder.getContext();
  Value ctaId = builder.createWithAsyncTaskIds<nvgpu::ClusterCTAIdOp>(
      loc, builder.getI32Type());
  Value negTwo =
      builder.createWithAsyncTaskIds<arith::ConstantIntOp>(loc, -2, 32);
  Value leaderRank =
      builder.createWithAsyncTaskIds<arith::AndIOp>(loc, ctaId, negTwo);
  auto barrierTy = cast<ttg::MemDescType>(barrier.getType());
  auto remoteTy = ttg::MemDescType::get(
      barrierTy.getShape(), barrierTy.getElementType(), barrierTy.getEncoding(),
      ttng::SharedClusterMemorySpaceAttr::get(ctx),
      barrierTy.getMutableMemory(), barrierTy.getAllocShape());
  return builder.createWithAsyncTaskIds<ttng::MapToRemoteBufferOp>(
      loc, remoteTy, barrier, leaderRank);
}

static Value mapBarrierTo2CTAPeer(OpBuilderWithAsyncTaskIds &builder,
                                  Location loc, Value barrier, Value ctaId) {
  MLIRContext *ctx = builder.getContext();
  Value one = builder.createWithAsyncTaskIds<arith::ConstantIntOp>(loc, 1, 32);
  Value peerRank =
      builder.createWithAsyncTaskIds<arith::XOrIOp>(loc, ctaId, one);
  auto barrierTy = cast<ttg::MemDescType>(barrier.getType());
  auto remoteTy = ttg::MemDescType::get(
      barrierTy.getShape(), barrierTy.getElementType(), barrierTy.getEncoding(),
      ttng::SharedClusterMemorySpaceAttr::get(ctx),
      barrierTy.getMutableMemory(), barrierTy.getAllocShape());
  return builder.createWithAsyncTaskIds<ttng::MapToRemoteBufferOp>(
      loc, remoteTy, barrier, peerRank);
}

// Rank of this CTA within its 2-CTA pair, with the constant to compare it
// against. The expect-side and wait-side cooperative paths both select the
// pair leader this way, so the rule lives in one place; each caller builds
// only the comparison it needs, keeping the emitted IR unchanged.
struct TwoCTAPairRank {
  Value ctaId;
  Value rankInPair;
  Value zero;
};

static TwoCTAPairRank buildTwoCTAPairRank(OpBuilderWithAsyncTaskIds &builder,
                                          Location loc) {
  TwoCTAPairRank rank;
  rank.ctaId = builder.createWithAsyncTaskIds<nvgpu::ClusterCTAIdOp>(
      loc, builder.getI32Type());
  Value two = builder.createWithAsyncTaskIds<arith::ConstantIntOp>(loc, 2, 32);
  rank.rankInPair =
      builder.createWithAsyncTaskIds<arith::RemUIOp>(loc, rank.ctaId, two);
  rank.zero = builder.createWithAsyncTaskIds<arith::ConstantIntOp>(loc, 0, 32);
  return rank;
}

// True when the only readers of the buffer `load` writes (its whole
// multi-buffered allocation, looking through memdesc views) are A or B
// operands of 2-CTA MMAs, and there is at least one. The leader issues those
// MMAs alone, so the follower never reads the tile itself.
static bool onlyFeedsTwoCTAMMAs(ttnvws::DescriptorLoadOp load) {
  Value root = load.getResult();
  if (auto view = root.getDefiningOp<ttg::MemDescIndexOp>())
    root = view.getSrc();
  SmallVector<Value> worklist{root};
  bool sawMMA = false;
  while (!worklist.empty()) {
    Value v = worklist.pop_back_val();
    for (Operation *user : v.getUsers()) {
      if (isa<ttnvws::DescriptorLoadOp, ttng::AsyncTMACopyGlobalToLocalOp,
              ttg::LocalDeallocOp>(user))
        continue;
      if (isa<ttg::MemDescTransOp, ttg::MemDescReshapeOp,
              ttg::MemDescSubsliceOp, ttg::MemDescIndexOp>(user)) {
        worklist.push_back(user->getResult(0));
        continue;
      }
      auto mma = dyn_cast<ttng::MMAv5OpInterface>(user);
      if (!mma || !mma.getTwoCtas() || (mma.getA() != v && mma.getB() != v))
        return false;
      sawMMA = true;
    }
  }
  return sawMMA;
}

Operation *optimizeTMALoads(OpBuilderWithAsyncTaskIds &builder,
                            SmallVector<ttnvws::DescriptorLoadOp> &tmaLoads,
                            Value barrierAlloc, Value bufferIdx,
                            Value bufferIdxExtract, Value phase,
                            Operation *headProducer, Operation *headConsumer,
                            Operation *headConsumerSameLevel,
                            ArrayRef<int> additionalConsumerTaskIds,
                            DictionaryAttr consumerWaitConstraints) {
  // Callers group at least one load behind each fused barrier. Make the
  // precondition explicit instead of dereferencing front() blind below.
  if (tmaLoads.empty())
    return nullptr;

  auto loc = barrierAlloc.getLoc();

  // Compute the total size of the loads.
  // A cooperative two-CTA load moves the pair's bytes through the leader's
  // barrier, so the leader must expect twice the per-CTA transaction count.
  // The group must be homogeneous: mixing protocols would give the fused
  // barrier inconsistent completion routing and expected-byte semantics.
  int64_t sizeInBytes = 0;
  bool twoCTA = tmaLoads.front()->hasAttr(ttng::AttrTwoCTALoadName);
  if (!llvm::all_of(tmaLoads, [twoCTA](ttnvws::DescriptorLoadOp load) {
        return load->hasAttr(ttng::AttrTwoCTALoadName) == twoCTA;
      })) {
    tmaLoads.front().emitError(
        "TMA barrier fusion cannot mix cooperative and per-CTA loads");
    return nullptr;
  }
  for (auto tmaLoad : tmaLoads) {
    bool cooperative = tmaLoad->hasAttr(ttng::AttrTwoCTALoadName);
    sizeInBytes += tmaLoad.getTxCount() * (cooperative ? 2 : 1);
  }

  // Create a barrier_expect with the appropriate size and insert it before the
  // first load.
  builder.setInsertionPoint(headProducer);
  builder.setAsyncTaskIdsFromOp(headProducer);
  builder.setLoopScheduleInfoFromOp(headProducer);
  auto prodBarrier =
      getBarrierForPipelineStage(builder, barrierAlloc, bufferIdx);
  Value tmaBarrier =
      twoCTA ? mapBarrierTo2CTALeader(builder, loc, prodBarrier) : prodBarrier;
  auto pred = builder.createWithAsyncTaskIds<arith::ConstantIntOp>(loc, 1, 1);
  // Only the pair leader publishes the expected byte count; the follower's
  // completion is relayed to the leader's barrier.
  Value expectPred = pred;
  if (twoCTA) {
    TwoCTAPairRank rank = buildTwoCTAPairRank(builder, loc);
    expectPred = builder.createWithAsyncTaskIds<arith::CmpIOp>(
        loc, arith::CmpIPredicate::eq, rank.rankInPair, rank.zero);
  }
  builder.createWithAsyncTaskIds<ttng::BarrierExpectOp>(
      loc, prodBarrier, sizeInBytes, expectPred);

  // Convert all the producers to async_tma_copy_global_to_local
  Operation *copy = nullptr;
  for (auto tmaLoad : tmaLoads) {
    builder.setInsertionPoint(tmaLoad);
    builder.setAsyncTaskIdsFromOp(tmaLoad);
    builder.setLoopScheduleInfoFromOp(tmaLoad);
    Value pipelineBuffer =
        getTMALoadBufferForStage(builder, tmaLoad.getResult(), bufferIdx);
    auto copyOp =
        builder.createWithAsyncTaskIds<ttng::AsyncTMACopyGlobalToLocalOp>(
            tmaLoad.getLoc(), tmaLoad.getDesc(), tmaLoad.getIndices(),
            tmaBarrier, pipelineBuffer, pred, /*multicast=*/false,
            tmaLoad.getCache(), tmaLoad.getEvict());
    if (tmaLoad->hasAttr(ttng::AttrTwoCTALoadName))
      copyOp.setTwoCta(true);
    copy = copyOp;
  }

  // Create a wait_barrier before the first consumer.
  // For data-partitioned channels, shared ops (consBarrier, phase, pred)
  // need ALL consumer task IDs so they survive specializeRegion.
  builder.setInsertionPoint(headConsumerSameLevel);
  SmallVector<int> consumerTaskIds;
  for (int id : getAsyncTaskIds(headConsumer))
    consumerTaskIds.push_back(id);
  for (int id : additionalConsumerTaskIds)
    consumerTaskIds.push_back(id);
  builder.setAsynTaskIdsFromArray(consumerTaskIds);
  builder.setLoopScheduleInfoFromOp(headConsumerSameLevel);
  auto consBarrier =
      getBarrierForPipelineStage(builder, barrierAlloc, bufferIdxExtract);
  phase = builder.createWithAsyncTaskIds<arith::ExtUIOp>(
      loc, builder.getI32Type(), phase);
  Value waitPred =
      builder.createWithAsyncTaskIds<arith::ConstantIntOp>(loc, 1, 1);
  Value followerWaitPred;
  Value peerBarrier;
  // The leader's barrier already counts both CTAs' bytes, so when the leader's
  // 2-CTA MMA is the only reader the relay below only gates the follower for
  // Insert2CTASync's per-step rendezvous. Tag it so that pass can drop it.
  bool mmaOnlyRelay = twoCTA && additionalConsumerTaskIds.empty() &&
                      llvm::all_of(tmaLoads, onlyFeedsTwoCTAMMAs);
  if (twoCTA) {
    TwoCTAPairRank rank = buildTwoCTAPairRank(builder, loc);
    waitPred = builder.createWithAsyncTaskIds<arith::CmpIOp>(
        loc, arith::CmpIPredicate::eq, rank.rankInPair, rank.zero);
    followerWaitPred = builder.createWithAsyncTaskIds<arith::CmpIOp>(
        loc, arith::CmpIPredicate::ne, rank.rankInPair, rank.zero);
    peerBarrier = mapBarrierTo2CTAPeer(builder, loc, consBarrier, rank.ctaId);
  }

  // Create one WaitBarrierOp per consumer task ID.
  builder.setAsyncTaskIdsFromOp(headConsumer);
  builder.createWithAsyncTaskIds<ttng::WaitBarrierOp>(
      loc, consBarrier, phase, waitPred, /*deps=*/ValueRange{},
      consumerWaitConstraints);
  if (twoCTA) {
    // The hardware CTA-group TMA transaction completes the leader's local
    // mbarrier. Relay that completion to the follower's corresponding local
    // barrier, then let the follower wait on it. A cluster barrier is not
    // valid here: only this warp-specialized consumer partition executes the
    // handoff, while cluster barriers require participation from every warp.
    Operation *relay[] = {
        builder.createWithAsyncTaskIds<ttng::FenceAsyncSharedOp>(
            loc, /*bCluster=*/false),
        builder.createWithAsyncTaskIds<ttng::ArriveBarrierOp>(
            loc, peerBarrier, /*count=*/1, waitPred),
        builder.createWithAsyncTaskIds<ttng::WaitBarrierOp>(
            loc, consBarrier, phase, followerWaitPred, /*deps=*/ValueRange{},
            consumerWaitConstraints)};
    if (mmaOnlyRelay)
      for (Operation *op : relay)
        op->setAttr(ttng::AttrTwoCTARelayName,
                    UnitAttr::get(builder.getContext()));
  }
  for (int extraTaskId : additionalConsumerTaskIds) {
    builder.setAsynTaskIdsFromArray({extraTaskId});
    builder.createWithAsyncTaskIds<ttng::WaitBarrierOp>(
        loc, consBarrier, phase, waitPred,
        /*deps=*/ValueRange{}, consumerWaitConstraints);
    // The head consumer's relay completes the follower's barrier (one arrival
    // per phase) for every consumer; a second relay would advance it twice.
    if (twoCTA)
      builder.createWithAsyncTaskIds<ttng::WaitBarrierOp>(
          loc, consBarrier, phase, followerWaitPred, /*deps=*/ValueRange{},
          consumerWaitConstraints);
  }

  for (auto tmaLoad : tmaLoads)
    tmaLoad.erase();
  builder.clearLoopScheduleInfo();
  return copy;
}

} // namespace mlir
