#include "Dialect/TritonAMDGPU/IR/Dialect.h"
#include "PatternTritonGPUOpToLLVM.h"
#include "mlir/Conversion/LLVMCommon/Pattern.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/LLVMIR/ROCDLDialect.h"
#include "triton/Conversion/TritonGPUToLLVM/Utility.h"
#include "triton/Dialect/TritonNvidiaGPU/IR/Dialect.h"

using namespace mlir;
using namespace mlir::triton;

constexpr int kBarrierCountBitWidth = 29;
// NOTE: We only care for the parity of the phase (0: even, 1: odd), so use 1
// bit constexpr int kBarrierPhaseMask = ((1ULL << (32 - kBarrierCountBitWidth))
// - 1);
constexpr int kBarrierPhaseMask = 1;
constexpr int kInitCountPos = 32;

namespace {

struct InitBarrierOpConversion
    : public ConvertOpToLLVMPattern<triton::amdgpu::InitBarrierOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(triton::amdgpu::InitBarrierOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op->getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    auto smemObj = LLVM::getSharedMemoryObjectFromStruct(
        loc, adaptor.getAlloc(),
        typeConverter->convertType(op.getAlloc().getType().getElementType()),
        rewriter);

    auto *curBlock = rewriter.getInsertionBlock();
    auto *endBlock = curBlock->splitBlock(rewriter.getInsertionPoint());
    auto *ldsBarrierInitBlock = rewriter.createBlock(
        curBlock->getParent(), std::next(Region::iterator(curBlock)));
    rewriter.setInsertionPointToEnd(curBlock);
    auto id = getThreadId(rewriter, loc);
    auto pred = b.icmp_eq(id, b.i32_val(0));
    LLVM::CondBrOp::create(rewriter, loc, pred, ldsBarrierInitBlock, endBlock);
    rewriter.setInsertionPointToEnd(ldsBarrierInitBlock);
    // Phase changes when underflow is detected (pending count becomes
    // negative). The provided count from the user assumes that phase changes
    // when pending count reaches zero, so make the adjustment here.
    Value count = b.i64_val(op.getCount() - 1);
    Value val = b.or_(b.shl(count, b.i64_val(kInitCountPos)), count);
    b.store(val, smemObj.getBase());
    LLVM::BrOp::create(rewriter, loc, ValueRange(), endBlock);
    rewriter.setInsertionPointToStart(endBlock);
    // Synchronize the whole CTA, so all waves see the LDS barrier
    b.barrier(triton::gpu::AddrSpace::Local);
    rewriter.eraseOp(op);
    return success();
  }
};

struct ArriveBarrierOpConversion
    : public ConvertOpToLLVMPattern<triton::amdgpu::ArriveBarrierOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(triton::amdgpu::ArriveBarrierOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op->getLoc();
    TritonLLVMOpBuilder b(loc, rewriter);
    auto smemObj = LLVM::getSharedMemoryObjectFromStruct(
        loc, adaptor.getAlloc(),
        typeConverter->convertType(op.getAlloc().getType().getElementType()),
        rewriter);
    auto count = adaptor.getCount();
    // NOTE: The LLVM intrinsic expects an i64_ty for count (update value)
    // But count cannot be more than 32bits according to ISA docs.
    LLVM::createLLVMIntrinsicCallOp(
        rewriter, loc, "llvm.amdgcn.ds.atomic.barrier.arrive.rtn.b64", i64_ty,
        {smemObj.getBase(), b.i64_val(count)});
    rewriter.eraseOp(op);
    return success();
  }
};

struct WaitBarrierOpConversion
    : public ConvertOpToLLVMPattern<triton::amdgpu::WaitBarrierOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(triton::amdgpu::WaitBarrierOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op->getLoc();
    TritonLLVMOpBuilder b(loc, rewriter);
    auto smemObj = LLVM::getSharedMemoryObjectFromStruct(
        loc, adaptor.getAlloc(),
        typeConverter->convertType(op.getAlloc().getType().getElementType()),
        rewriter);
    Value phase = adaptor.getPhase();
    auto *curBlock = rewriter.getInsertionBlock();
    auto *endBlock = curBlock->splitBlock(rewriter.getInsertionPoint());
    auto *waitBlock = rewriter.createBlock(
        curBlock->getParent(), std::next(Region::iterator(curBlock)));
    rewriter.setInsertionPointToEnd(curBlock);
    LLVM::BrOp::create(rewriter, loc, ValueRange(), waitBlock);
    rewriter.setInsertionPointToStart(waitBlock);
    // Sleep for the minimum number of clocks. 64*SIMM16[6:0] = 64 * 1 = 64
    // clocks.
    ROCDL::SSleepOp::create(rewriter, loc, 1);
    Value curState = b.load(i64_ty, smemObj.getBase());
    Value curPhase = b.and_(
        i32_ty, b.i32_val(kBarrierPhaseMask),
        b.trunc(i32_ty, b.lshr(curState, b.i64_val(kBarrierCountBitWidth))));
    Value phaseChanged = b.icmp_ne(curPhase, phase);
    LLVM::CondBrOp::create(rewriter, loc, phaseChanged, endBlock, waitBlock);
    rewriter.eraseOp(op);
    return success();
  }
};

struct ClusterBarrierArriveOpConversion
    : public ConvertOpToLLVMPattern<triton::amdgpu::ClusterBarrierArriveOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(triton::amdgpu::ClusterBarrierArriveOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (triton::gpu::lookupPhysicalNumCTAs(op) == 1) {
      rewriter.eraseOp(op);
      return success();
    }
    Location loc = op->getLoc();
    TritonLLVMOpBuilder b(loc, rewriter);

    // Only one warp per CTA should signal the cluster barrier
    auto [_, warpId] = getLaneAndWarpId(rewriter, loc);
    Value isFirstWarp = b.icmp_eq(warpId, b.i32_val(0));

    Block *currentBlock = rewriter.getInsertionBlock();
    Block *afterBlock = currentBlock->splitBlock(rewriter.getInsertionPoint());
    Block *signalBlock = rewriter.createBlock(afterBlock);
    rewriter.setInsertionPointToEnd(currentBlock);
    LLVM::CondBrOp::create(rewriter, loc, isFirstWarp, signalBlock, afterBlock);

    rewriter.setInsertionPointToStart(signalBlock);
    // Use ROCDL barrier signal op with barrier ID -3 for cluster barriers
    ROCDL::BarrierSignalOp::create(rewriter, loc, -3);

    LLVM::BrOp::create(rewriter, loc, afterBlock);
    rewriter.setInsertionPointToStart(afterBlock);

    rewriter.eraseOp(op);
    return success();
  }
};

struct ClusterBarrierWaitOpConversion
    : public ConvertOpToLLVMPattern<triton::amdgpu::ClusterBarrierWaitOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(triton::amdgpu::ClusterBarrierWaitOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (triton::gpu::lookupPhysicalNumCTAs(op) == 1) {
      rewriter.eraseOp(op);
      return success();
    }
    Location loc = op->getLoc();
    // Use ROCDL barrier wait op with barrier ID -3 for cluster barriers
    ROCDL::BarrierWaitOp::create(rewriter, loc, -3);
    rewriter.eraseOp(op);
    return success();
  }
};

// Split workgroup barrier: release fence + s_barrier_signal -1, then
// s_barrier_wait -1 + acquire fence. The fences carry the same local-memory
// MMRA tag as the gpu.barrier lowering of ttg.barrier local, so the memory
// model inserts the LDS waits before the signal.
static void emitWorkgroupFence(ConversionPatternRewriter &rewriter,
                               Location loc, LLVM::AtomicOrdering ordering) {
  Attribute localMMRA =
      rewriter.getAttr<LLVM::MMRATagAttr>("amdgpu-synchronize-as", "local");
  auto fence = LLVM::FenceOp::create(rewriter, loc, ordering,
                                     /*syncscope=*/"workgroup");
  fence->setDiscardableAttr(LLVM::LLVMDialect::getMmraAttrName(), localMMRA);
}

struct WorkgroupBarrierSignalOpConversion
    : public ConvertOpToLLVMPattern<triton::amdgpu::WorkgroupBarrierSignalOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(triton::amdgpu::WorkgroupBarrierSignalOp op,
                  OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op->getLoc();
    emitWorkgroupFence(rewriter, loc, LLVM::AtomicOrdering::release);
    ROCDL::BarrierSignalOp::create(rewriter, loc, -1);
    rewriter.eraseOp(op);
    return success();
  }
};

struct WorkgroupBarrierWaitOpConversion
    : public ConvertOpToLLVMPattern<triton::amdgpu::WorkgroupBarrierWaitOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(triton::amdgpu::WorkgroupBarrierWaitOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op->getLoc();
    ROCDL::BarrierWaitOp::create(rewriter, loc, -1);
    emitWorkgroupFence(rewriter, loc, LLVM::AtomicOrdering::acquire);
    rewriter.eraseOp(op);
    return success();
  }
};

// tlx.fence("gpu" / "sys"): an acq_rel fence at agent or system scope. On
// gfx9 this drains the wave's outstanding memory operations and writes back
// (and invalidates) the caches that scope requires.
struct ThreadFenceOpConversion
    : public ConvertOpToLLVMPattern<triton::nvidia_gpu::FenceOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(triton::nvidia_gpu::FenceOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    // No syncscope is the system scope.
    StringAttr syncscope =
        op.getScope() == "gpu" ? rewriter.getStringAttr("agent") : StringAttr();
    rewriter.replaceOpWithNewOp<LLVM::FenceOp>(
        op, LLVM::AtomicOrdering::acq_rel, syncscope);
    return success();
  }
};
} // namespace

void mlir::triton::AMD::populateBarrierOpToLLVMPatterns(
    LLVMTypeConverter &typeConverter, RewritePatternSet &patterns,
    PatternBenefit benefit) {
  patterns.add<InitBarrierOpConversion>(typeConverter, benefit);
  patterns.add<WaitBarrierOpConversion>(typeConverter, benefit);
  patterns.add<ArriveBarrierOpConversion>(typeConverter, benefit);
  patterns.add<ClusterBarrierArriveOpConversion>(typeConverter, benefit);
  patterns.add<ClusterBarrierWaitOpConversion>(typeConverter, benefit);
  patterns.add<WorkgroupBarrierSignalOpConversion>(typeConverter, benefit);
  patterns.add<WorkgroupBarrierWaitOpConversion>(typeConverter, benefit);
  patterns.add<ThreadFenceOpConversion>(typeConverter, benefit);
}
