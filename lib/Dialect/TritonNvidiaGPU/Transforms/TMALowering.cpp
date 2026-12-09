#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "mlir/Interfaces/LoopLikeInterface.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/Triton/IR/Utility.h"
#include "triton/Dialect/TritonGPU/IR/Attributes.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/TritonGPUInterfaces.h"
#include "triton/Dialect/TritonGPU/Transforms/Utility.h"
#include "triton/Dialect/TritonNvidiaGPU/IR/Dialect.h"
#include "triton/Dialect/TritonNvidiaGPU/Transforms/Passes.h"
#include "triton/Dialect/TritonNvidiaGPU/Transforms/TMAUtilities.h"
#include "llvm/Support/ErrorHandling.h"

namespace mlir {
namespace triton {
namespace nvidia_gpu {

#define GEN_PASS_DEF_TRITONNVIDIAGPUTMALOWERINGPASS
#include "triton/Dialect/TritonNvidiaGPU/Transforms/Passes.h.inc"

namespace {

static void
lowerTMALoad(Operation *op, RankedTensorType tensorType, Value desc,
             function_ref<void(Value, Value, Value, Value)> createLoad,
             PatternRewriter &rewriter) {
  MLIRContext *ctx = op->getContext();
  Attribute sharedMemorySpace = triton::gpu::SharedMemorySpaceAttr::get(ctx);
  auto loc = op->getLoc();
  auto encoding = getEncodingFromDescriptor(op, tensorType, desc);
  gpu::MemDescType memDescType = gpu::MemDescType::get(
      tensorType.getShape(), tensorType.getElementType(), encoding,
      sharedMemorySpace, /*mutableMemory=*/true);
  auto alloc =
      gpu::LocalAllocOp::create(rewriter, loc, memDescType).getResult();
  auto numCTAs = gpu::lookupNumCTAs(op);
  auto barrierCGALayout =
      gpu::CGAEncodingAttr::get1DLayout(tensorType.getContext(), numCTAs);
  auto barrierEncoding = gpu::SwizzledSharedEncodingAttr::get(
      tensorType.getContext(), 1, 1, 1, {0}, barrierCGALayout);
  gpu::MemDescType barrierMemDescType =
      gpu::MemDescType::get({numCTAs}, rewriter.getI64Type(), barrierEncoding,
                            sharedMemorySpace, /*mutableMemory=*/true);
  Value barrierAlloc =
      gpu::LocalAllocOp::create(rewriter, loc, barrierMemDescType);
  InitBarrierOp::create(rewriter, loc, barrierAlloc, 1);
  int sizeInBytes = getDescriptorLoadBytes(op, tensorType, desc);
  Value pred = arith::ConstantIntOp::create(rewriter, loc, 1, 1);
  triton::nvidia_gpu::BarrierExpectOp::create(rewriter, loc, barrierAlloc,
                                              sizeInBytes, pred);
  createLoad(desc, barrierAlloc, alloc, pred);
  Value phase = arith::ConstantIntOp::create(rewriter, loc, 0, 32);
  WaitBarrierOp::create(rewriter, loc, barrierAlloc, phase);
  // Conservatively synchronize CTAs for two-CTA MMA, since these completion
  // barriers are per-CTA.
  if (getModuleTwoCTAs(op))
    ClusterBarrierOp::create(rewriter, loc);
  InvalBarrierOp::create(rewriter, loc, barrierAlloc);
  replaceUsesWithLocalLoad(rewriter, op->getResult(0), alloc);
  op->erase();
}

class TMALoadLowering : public OpRewritePattern<DescriptorLoadOp> {
public:
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(DescriptorLoadOp op,
                                PatternRewriter &rewriter) const override {
    auto createLoad = [&](Value desc, Value barrierAlloc, Value alloc,
                          Value pred) {
      triton::nvidia_gpu::AsyncTMACopyGlobalToLocalOp::create(
          rewriter, op.getLoc(), desc, op.getIndices(), barrierAlloc, alloc,
          pred, /*multicast=*/false, op.getCachePolicyAttr());
    };
    lowerTMALoad(op, op.getType(), op.getDesc(), createLoad, rewriter);
    return success();
  }
};

struct TMAGatherLowering : public OpRewritePattern<DescriptorGatherOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(DescriptorGatherOp op,
                                PatternRewriter &rewriter) const override {
    Value xOffsets =
        sextI16ToI32Indices(op.getXOffsets(), rewriter, op.getLoc());

    auto createLoad = [&](Value desc, Value barrierAlloc, Value alloc,
                          Value pred) {
      triton::nvidia_gpu::AsyncTMAGatherOp::create(rewriter, op.getLoc(), desc,
                                                   xOffsets, op.getYOffset(),
                                                   barrierAlloc, alloc, pred);
    };
    lowerTMALoad(op, op.getType(), op.getDesc(), createLoad, rewriter);
    return success();
  }
};

static void lowerTMAStore(Operation *op, mlir::TypedValue<RankedTensorType> src,
                          Value desc,
                          function_ref<void(Value, Value)> createStore,
                          PatternRewriter &rewriter) {
  MLIRContext *ctx = op->getContext();
  Attribute sharedMemorySpace = triton::gpu::SharedMemorySpaceAttr::get(ctx);
  auto loc = op->getLoc();
  auto tensorType = src.getType();
  auto encoding = getEncodingFromDescriptor(op, src.getType(), desc);
  assert(isa<gpu::SharedEncodingTrait>(encoding));
  gpu::MemDescType memDescType = gpu::MemDescType::get(
      tensorType.getShape(), tensorType.getElementType(), encoding,
      sharedMemorySpace, /*mutableMemory=*/false);
  // If there is a local_load for src and there are no intervening instructions,
  // then we can safely reuse the allocation being loaded from as the source of
  // the TMA store.
  Value alloc;
  if (auto localLoad =
          dyn_cast_or_null<gpu::LocalLoadOp>(src.getDefiningOp())) {
    bool interfere = false;
    if (localLoad->getBlock() == op->getBlock()) {
      for (Operation *it = localLoad->getNextNode(); it && it != op;
           it = it->getNextNode()) {
        // Check op cannot update SMEM
        if (isa<gpu::LocalStoreOp, DescriptorLoadOp>(it)) {
          interfere = true;
          break;
        }
      }
    }

    if (!interfere) {
      alloc = localLoad.getSrc();
    }
  }

  if (!alloc) {
    alloc = gpu::LocalAllocOp::create(rewriter, loc, memDescType, src);
  }
  triton::nvidia_gpu::FenceAsyncSharedOp::create(rewriter, loc, false);
  createStore(desc, alloc);
  triton::nvidia_gpu::TMAStoreWaitOp::create(rewriter, loc, 0,
                                             /*read_only=*/false);
  rewriter.eraseOp(op);
}

struct TMAStoreLowering : public OpRewritePattern<DescriptorStoreOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(DescriptorStoreOp op,
                                PatternRewriter &rewriter) const override {
    auto createStore = [&](Value desc, Value alloc) {
      triton::nvidia_gpu::AsyncTMACopyLocalToGlobalOp::create(
          rewriter, op.getLoc(), desc, op.getIndices(), alloc);
    };
    lowerTMAStore(op, op.getSrc(), op.getDesc(), createStore, rewriter);
    return success();
  }
};

struct TMAReduceLowering : public OpRewritePattern<DescriptorReduceOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(DescriptorReduceOp op,
                                PatternRewriter &rewriter) const override {
    auto createStore = [&](Value desc, Value alloc) {
      triton::nvidia_gpu::AsyncTMAReduceOp::create(
          rewriter, op.getLoc(), op.getKind(), desc, op.getIndices(), alloc);
    };
    lowerTMAStore(op, op.getSrc(), op.getDesc(), createStore, rewriter);
    return success();
  }
};

struct TMAScatterLowering : public OpRewritePattern<DescriptorScatterOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(DescriptorScatterOp op,
                                PatternRewriter &rewriter) const override {
    Value xOffsets =
        sextI16ToI32Indices(op.getXOffsets(), rewriter, op.getLoc());
    auto createStore = [&](Value desc, Value alloc) {
      triton::nvidia_gpu::AsyncTMAScatterOp::create(
          rewriter, op.getLoc(), desc, xOffsets, op.getYOffset(), alloc);
    };
    lowerTMAStore(op, op.getSrc(), op.getDesc(), createStore, rewriter);
    return success();
  }
};

class TMACreateDescLowering : public OpRewritePattern<MakeTensorDescOp> {
public:
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(MakeTensorDescOp op,
                                PatternRewriter &rewriter) const override {
    auto loc = op.getLoc();

    Value descPtr;
    // If desc_ptr is provided, use it directly without creating global scratch
    if (op.getDescPtr()) {
      descPtr = op.getDescPtr();
    } else {
      // Create global scratch allocation when desc_ptr is not provided
      auto alloc = triton::gpu::GlobalScratchAllocOp::create(
          rewriter, loc, getPointerType(rewriter.getI8Type()), TMA_SIZE_BYTES,
          TMA_ALIGN, UnitAttr());
      descPtr = alloc.getResult();
    }

    if (failed(createTMADesc(descPtr, op, rewriter))) {
      return failure();
    }
    TensormapFenceproxyAcquireOp::create(rewriter, loc, descPtr);
    auto newDesc =
        ReinterpretTensorDescOp::create(rewriter, loc, op.getType(), descPtr);
    rewriter.replaceOp(op, newDesc);
    return success();
  }
};

// Each lowered descriptor is `tensormap_create; tensormap_fenceproxy_acquire;
// reinterpret_tensor_descriptor`, and each create's `tensormap.cp_fenceproxy`
// blocks the warp for a GPU-scope round trip (~0.3 us on B200). When one warp
// builds several descriptors in a row (e.g. A and B in a warp-specialized load
// partition), sink every acquire below the later creates of the same block, so
// the creates run back to back: all but the last create of such a run copy
// their descriptor with plain stores (`ttng.defer_release`), and the last one
// issues a single release fence for the run (`ttng.batched_release`).
//
// Only creates outside loops are batched. A create in a loop rewrites its
// descriptor slot every iteration, and the acquire's TMA flush is what orders
// that rewrite after earlier TMA reads of the old descriptor.
static bool isMovableAcrossForAcquire(Operation *op) {
  if (isa<TensormapCreateOp, TensormapFenceproxyAcquireOp,
          ReinterpretTensorDescOp, triton::gpu::GlobalScratchAllocOp>(op))
    return true;
  return op->getNumRegions() == 0 && isMemoryEffectFree(op);
}

static bool isInLoop(Operation *op) {
  for (Operation *p = op->getParentOp(); p && !isa<FunctionOpInterface>(p);
       p = p->getParentOp())
    if (isa<LoopLikeOpInterface>(p))
      return true;
  return false;
}

static void batchTensormapReleases(ModuleOp m) {
  SmallVector<TensormapFenceproxyAcquireOp> acquires;
  m.walk([&](TensormapFenceproxyAcquireOp op) {
    if (!isInLoop(op))
      acquires.push_back(op);
  });
  // Acquires sunk below the same create keep their original order.
  DenseMap<Operation *, Operation *> lastSunk;
  for (TensormapFenceproxyAcquireOp acquire : acquires) {
    Value descPtr = acquire.getDescPtr();
    // The reinterpret that follows the acquire moves with it.
    Operation *reinterpret = nullptr;
    if (auto next =
            dyn_cast_or_null<ReinterpretTensorDescOp>(acquire->getNextNode());
        next && next.getRawDesc() == descPtr)
      reinterpret = next;
    Operation *lastCreate = nullptr;
    for (Operation *it = acquire->getNextNode(); it; it = it->getNextNode()) {
      if (it == reinterpret)
        continue;
      if (!isMovableAcrossForAcquire(it))
        break;
      bool usesDesc = llvm::any_of(it->getOperands(), [&](Value v) {
        return v == descPtr ||
               (reinterpret && v.getDefiningOp() == reinterpret);
      });
      if (usesDesc)
        break;
      if (isa<TensormapCreateOp>(it))
        lastCreate = it;
    }
    if (!lastCreate)
      continue;
    Operation *&insertAfter = lastSunk[lastCreate];
    acquire->moveAfter(insertAfter ? insertAfter : lastCreate);
    insertAfter = acquire;
    if (reinterpret) {
      reinterpret->moveAfter(acquire);
      insertAfter = reinterpret;
    }
  }

  // Mark runs of consecutive creates (only movable ops in between, no acquire).
  m.walk([&](TensormapCreateOp create) {
    create->removeAttr(kTMADeferReleaseAttr);
    create->removeAttr(kTMABatchedReleaseAttr);
  });
  m.walk([&](Block *block) {
    if (block->empty() || isInLoop(&block->front()))
      return;
    SmallVector<TensormapCreateOp> run;
    auto flush = [&]() {
      if (run.size() > 1) {
        MLIRContext *ctx = run.front()->getContext();
        for (TensormapCreateOp create : ArrayRef(run).drop_back())
          create->setAttr(kTMADeferReleaseAttr, UnitAttr::get(ctx));
        run.back()->setAttr(kTMABatchedReleaseAttr, UnitAttr::get(ctx));
      }
      run.clear();
    };
    for (Operation &op : *block) {
      if (auto create = dyn_cast<TensormapCreateOp>(op)) {
        run.push_back(create);
        continue;
      }
      if (!isMovableAcrossForAcquire(&op) ||
          isa<TensormapFenceproxyAcquireOp>(op))
        flush();
    }
    flush();
  });
}

} // anonymous namespace

class TritonNvidiaGPUTMALoweringPass
    : public impl::TritonNvidiaGPUTMALoweringPassBase<
          TritonNvidiaGPUTMALoweringPass> {
public:
  void runOnOperation() override {
    MLIRContext *context = &getContext();
    ModuleOp m = getOperation();

    mlir::RewritePatternSet patterns(context);
    patterns.add<TMALoadLowering, TMAGatherLowering, TMAStoreLowering,
                 TMAScatterLowering, TMAReduceLowering, TMACreateDescLowering>(
        context);
    if (applyPatternsGreedily(m, std::move(patterns)).failed())
      signalPassFailure();
    batchTensormapReleases(m);
  }
};

} // namespace nvidia_gpu
} // namespace triton
} // namespace mlir
