#include "mlir/Conversion/LLVMCommon/TypeConverter.h"
#include "mlir/Dialect/LLVMIR/NVVMDialect.h"
#include "mlir/IR/TypeUtilities.h"

#include "PatternTritonGPUOpToLLVM.h"
#include "TritonNVIDIAGPUToLLVM/PTXAsmFormat.h"

#include "mlir/IR/Value.h"
#include "mlir/Transforms/DialectConversion.h"
#include "triton/Conversion/TritonGPUToLLVM/Utility.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonNvidiaGPU/Transforms/TMAUtilities.h"

#include "Utility.h"

using namespace mlir;
using namespace mlir::triton;
using namespace mlir::triton::nvidia_gpu;
namespace ttng = mlir::triton::nvidia_gpu;

namespace {

void tensormap_cp_fenceproxy(Location loc, MLIRContext *ctx,
                             ConversionPatternRewriter &rewriter, Value outPtr,
                             Value inPtr) {
  PTXBuilder ptxBuilder;
  auto b = TritonLLVMOpBuilder(loc, rewriter);

  // prepare asm operands
  auto *outAddrOpr = ptxBuilder.newAddrOperand(outPtr, "l");
  auto *inAddrOpr = ptxBuilder.newAddrOperand(inPtr, "l");
  auto *sizeOpr = ptxBuilder.newConstantOperand(TMA_SIZE_BYTES);

  // Define the instruction opcode
  auto &cp = *ptxBuilder.create("tensormap.cp_fenceproxy.global.shared::cta."
                                "tensormap::generic.release.gpu.sync.aligned");

  // Execute collectively on first warp in block
  constexpr int kWarpSize = 32;
  Value threadId = getThreadId(rewriter, loc);
  Value pred = b.icmp_slt(threadId, b.i32_val(kWarpSize));
  cp(outAddrOpr, inAddrOpr, sizeOpr).predicate(pred);

  ptxBuilder.launch(rewriter, loc, void_ty(ctx));
};

// Copies the 128-byte descriptor from shared to global memory with plain
// stores (one 4-byte word per lane of the first warp) and no fence. Used for
// the creates of a run whose release is issued once by the run's last create
// (see batchTensormapReleases in TMALowering.cpp).
void tensormap_copy_no_fence(Location loc, MLIRContext *ctx,
                             ConversionPatternRewriter &rewriter, Value outPtr,
                             Value inPtr) {
  PTXBuilder ptxBuilder;
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  constexpr int kWarpSize = 32;
  static_assert(TMA_SIZE_BYTES == kWarpSize * 4,
                "one 4-byte word per lane of the first warp");
  Value threadId = getThreadId(rewriter, loc);
  Value pred = b.icmp_slt(threadId, b.i32_val(kWarpSize));
  Value src = b.gep(inPtr.getType(), i32_ty, inPtr, threadId);
  Value dst = b.gep(outPtr.getType(), i32_ty, outPtr, threadId);
  auto &copy = *ptxBuilder.create(
      "{\n.reg .b32 %tmaword;\n@$0 ld.shared.b32 %tmaword, [$1];\n"
      "@$0 st.global.b32 [$2], %tmaword;\n}");
  copy({ptxBuilder.newOperand(pred, "b"), ptxBuilder.newOperand(src, "r"),
        ptxBuilder.newOperand(dst, "l")},
       /*onlyAttachMLIRArgs=*/true);
  ptxBuilder.launch(rewriter, loc, void_ty(ctx));
}

void tensormap_fence_release(Location loc, MLIRContext *ctx,
                             ConversionPatternRewriter &rewriter) {
  PTXBuilder ptxBuilder;
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  constexpr int kWarpSize = 32;
  Value threadId = getThreadId(rewriter, loc);
  Value pred = b.icmp_slt(threadId, b.i32_val(kWarpSize));
  auto &fence =
      *ptxBuilder.create("@$0 fence.proxy.tensormap::generic.release.gpu;");
  fence({ptxBuilder.newOperand(pred, "b")}, /*onlyAttachMLIRArgs=*/true);
  ptxBuilder.launch(rewriter, loc, void_ty(ctx));
}

void tensormap_replace_generic(Location loc, MLIRContext *ctx,
                               ConversionPatternRewriter &rewriter,
                               NVVM::TensormapField field, Value descPtr,
                               Value newVal,
                               std::optional<int32_t> ord = std::nullopt) {
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  if (isa<LLVM::LLVMPointerType>(newVal.getType()))
    newVal = b.ptrtoint(IntegerType::get(ctx, 64), newVal);
  NVVM::TensormapReplaceOp::create(
      rewriter, loc, NVVM::TensormapFieldAttr::get(ctx, field), descPtr, newVal,
      ord ? rewriter.getI32IntegerAttr(*ord) : IntegerAttr(), Attribute());
}

template <typename Attr>
void tensormap_replace_attr(Location loc, MLIRContext *ctx,
                            ConversionPatternRewriter &rewriter,
                            NVVM::TensormapField field, Value descPtr,
                            Attr newVal) {
  // The descriptor is zero-initialized before its fields are populated.
  if (static_cast<int32_t>(newVal.getValue()) == 0)
    return;
  NVVM::TensormapReplaceOp::create(rewriter, loc,
                                   NVVM::TensormapFieldAttr::get(ctx, field),
                                   descPtr, Value(), IntegerAttr(), newVal);
}

// Copies `ptr` through an opaque move so that `tensormap.replace` addresses the
// descriptor through a register. When LLVM folds the address into a constant
// shared-memory symbol offset, ptxas stops using the uniform datapath for the
// surrounding index math in register-limited warp partitions: the TLX sm100
// `flash_attn_varlen` forward, which builds a descriptor per tile, spilled and
// ran 25% slower.
static Value opaqueSharedAddress(ConversionPatternRewriter &rewriter,
                                 Location loc, Value ptr) {
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  PTXBuilder ptxBuilder;
  auto &mov = *ptxBuilder.create("mov.b64 $0, $1;");
  mov({ptxBuilder.newOperand("=l"),
       ptxBuilder.newOperand(b.ptrtoint(i64_ty, ptr), "l")},
      /*onlyAttachMLIRArgs=*/true);
  Value addr =
      ptxBuilder.launch(rewriter, loc, i64_ty, /*hasSideEffect=*/false);
  return b.inttoptr(ptr.getType(), addr);
}

struct TensormapFenceproxyAcquireOpConversion
    : public ConvertOpToLLVMPattern<ttng::TensormapFenceproxyAcquireOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(ttng::TensormapFenceproxyAcquireOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {

    auto loc = op.getLoc();
    PTXBuilder ptxBuilder;
    auto b = TritonLLVMOpBuilder(loc, rewriter);

    // prepare asm operands
    auto *descAddrOpr = ptxBuilder.newAddrOperand(adaptor.getDescPtr(), "l");
    auto *sizeOpr = ptxBuilder.newConstantOperand(TMA_SIZE_BYTES);

    // Running the fence on one warp is faster than running it on every warp.
    constexpr int kWarpSize = 32;
    Value threadId = getThreadId(rewriter, loc);
    Value pred = b.icmp_slt(threadId, b.i32_val(kWarpSize));
    auto &fence =
        *ptxBuilder.create("fence.proxy.tensormap::generic.acquire.gpu");
    fence(descAddrOpr, sizeOpr).predicate(pred);

    // Workaround for a ptxas bug missing a fence after generic.acquire.gpu.
    // TODO: remove the workaround once ptxas is fixed.
    auto &commit = *ptxBuilder.create("cp.async.bulk.commit_group");
    commit().predicate(pred);
    auto &wait = *ptxBuilder.create("cp.async.bulk.wait_group.read 0");
    wait().predicate(pred);

    ptxBuilder.launch(rewriter, loc, getVoidType());

    rewriter.eraseOp(op);
    return success();
  }
};

void zero_fill_tma(Location loc, MLIRContext *ctx,
                   ConversionPatternRewriter &rewriter,
                   const NVIDIA::TargetInfo &targetInfo, Value descPtr) {
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  // Write out zeros
  constexpr int kWarpSize = 32;
  Value threadId = getThreadId(rewriter, loc);
  Value pred = b.icmp_slt(threadId, b.i32_val(kWarpSize));

  auto fillVal = b.i32_val(0);
  auto writeAddr =
      b.gep(descPtr.getType(), fillVal.getType(), descPtr, threadId);
  targetInfo.storeShared(rewriter, loc, writeAddr, fillVal, pred);
  LLVM::NVIDIA::createSyncWarp(loc, rewriter);
}

// A deferred create relies on a later create of its run to release it. Check
// that the run is still intact (no acquire before the releasing create), else
// lower it with its own fused copy and release.
static bool releasedLaterInRun(Operation *op) {
  for (Operation *it = op->getNextNode(); it; it = it->getNextNode()) {
    if (auto create = dyn_cast<ttng::TensormapCreateOp>(it)) {
      if (create->hasAttr(kTMABatchedReleaseAttr))
        return true;
      if (!create->hasAttr(kTMADeferReleaseAttr))
        return false;
      continue;
    }
    if (isa<ttng::TensormapFenceproxyAcquireOp>(it) ||
        it->hasTrait<OpTrait::IsTerminator>())
      return false;
  }
  return false;
}

struct TensormapCreateOpConversion
    : public ConvertOpToLLVMPattern<ttng::TensormapCreateOp> {
  const NVIDIA::TargetInfo &targetInfo;

  TensormapCreateOpConversion(LLVMTypeConverter &converter,
                              const NVIDIA::TargetInfo &targetInfo,
                              PatternBenefit benefit)
      : ConvertOpToLLVMPattern(converter, benefit), targetInfo(targetInfo) {}

  LogicalResult
  matchAndRewrite(ttng::TensormapCreateOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op->getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    auto ctx = getContext();

    bool batchedRelease = op->hasAttr(kTMABatchedReleaseAttr);
    bool deferRelease =
        op->hasAttr(kTMADeferReleaseAttr) && releasedLaterInRun(op);
    bool needsStrideWorkaround = targetInfo.getPtxVersion() <= 85;
    auto smemBase = LLVM::getSharedMemoryBase(loc, rewriter, targetInfo, op);

    zero_fill_tma(loc, ctx, rewriter, targetInfo, smemBase);
    Value isLeader = b.icmp_eq(getThreadId(rewriter, loc), b.i32_val(0));
    auto [previousBlock, updateBlock, continuationBlock] =
        createIfBlock(rewriter, loc, isLeader);
    (void)previousBlock;
    rewriter.setInsertionPointToStart(updateBlock);
    Value descAddr = opaqueSharedAddress(rewriter, loc, smemBase);
    tensormap_replace_generic(loc, ctx, rewriter,
                              NVVM::TensormapField::GLOBAL_ADDRESS, descAddr,
                              adaptor.getGlobalAddress());
    if (op.getRank() > 1)
      tensormap_replace_generic(loc, ctx, rewriter, NVVM::TensormapField::RANK,
                                descAddr, b.i32_val(op.getRank() - 1));
    for (int i = 0; i < op.getRank(); ++i) {
      tensormap_replace_generic(loc, ctx, rewriter,
                                NVVM::TensormapField::BOX_DIM, descAddr,
                                op.getBoxDim()[i], i);
    }
    for (int i = 0; i < op.getRank(); ++i) {
      tensormap_replace_generic(loc, ctx, rewriter,
                                NVVM::TensormapField::GLOBAL_DIM, descAddr,
                                op.getGlobalDim()[i], i);
    }
    for (int i = 0; i + 1 < op.getRank(); ++i) {
      auto strideVal = op.getGlobalStride()[i];
      if (needsStrideWorkaround) {
        // Workaround for a ptxas bug
        strideVal = b.ashr(strideVal, b.i64_val(4));
      }
      tensormap_replace_generic(loc, ctx, rewriter,
                                NVVM::TensormapField::GLOBAL_STRIDE, descAddr,
                                strideVal, i);
    }
    for (int i = 0; i < op.getRank(); ++i) {
      tensormap_replace_generic(loc, ctx, rewriter,
                                NVVM::TensormapField::ELEMENT_STRIDE, descAddr,
                                op.getElementStride()[i], i);
    }
    tensormap_replace_attr(
        loc, ctx, rewriter, NVVM::TensormapField::ELEMTYPE, descAddr,
        NVVM::TensormapElemtypeAttr::get(
            ctx, static_cast<NVVM::TensormapElemtype>(op.getElemType())));
    tensormap_replace_attr(
        loc, ctx, rewriter, NVVM::TensormapField::INTERLEAVE_LAYOUT, descAddr,
        NVVM::TensormapInterleaveLayoutAttr::get(
            ctx, static_cast<NVVM::TensormapInterleaveLayout>(
                     op.getInterleaveLayout())));
    tensormap_replace_attr(
        loc, ctx, rewriter, NVVM::TensormapField::SWIZZLE_MODE, descAddr,
        NVVM::TensormapSwizzleModeAttr::get(
            ctx, static_cast<NVVM::TensormapSwizzleMode>(op.getSwizzleMode())));
    tensormap_replace_attr(
        loc, ctx, rewriter, NVVM::TensormapField::FILL_MODE, descAddr,
        NVVM::TensormapFillModeAttr::get(
            ctx, static_cast<NVVM::TensormapFillMode>(op.getFillMode())));
    rewriter.setInsertionPointToStart(continuationBlock);
    // Make thread zero's field updates visible to the collective copy.
    LLVM::NVIDIA::createSyncWarp(loc, rewriter);
    if (deferRelease || batchedRelease) {
      tensormap_copy_no_fence(loc, ctx, rewriter, adaptor.getDescPtr(),
                              smemBase);
      if (batchedRelease) {
        // Every lane's release must cover all lanes' stores of the run.
        LLVM::NVIDIA::createSyncWarp(loc, rewriter);
        tensormap_fence_release(loc, ctx, rewriter);
      }
    } else {
      tensormap_cp_fenceproxy(loc, ctx, rewriter, adaptor.getDescPtr(),
                              smemBase);
    }
    rewriter.eraseOp(op);
    return success();
  }
};

struct ReinterpretTensorDescOpConversion
    : public ConvertOpToLLVMPattern<ReinterpretTensorDescOp> {

  ReinterpretTensorDescOpConversion(LLVMTypeConverter &converter,
                                    PatternBenefit benefit)
      : ConvertOpToLLVMPattern(converter, benefit) {}

  LogicalResult
  matchAndRewrite(ttng::ReinterpretTensorDescOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type resultType = getTypeConverter()->convertType(op.getType());
    rewriter.replaceOpWithNewOp<LLVM::AddrSpaceCastOp>(op, resultType,
                                                       adaptor.getRawDesc());
    return success();
  }
};

struct PrefetchTensormapOpConversion
    : public ConvertOpToLLVMPattern<ttng::PrefetchTensormapOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(ttng::PrefetchTensormapOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = op.getLoc();
    auto *ctx = op.getContext();
    // Host side TMA desc comes as a kernel param, in .param space
    // Device side TMA desc gets initialized in SMEM and copied to GMEM
    // We use Generic Address state space here to support both
    auto genericPtrTy = LLVM::LLVMPointerType::get(ctx, 0);
    Value addr = LLVM::AddrSpaceCastOp::create(rewriter, loc, genericPtrTy,
                                               adaptor.getDesc());
    // Note: not lowering to NVVM::PrefetchOp as it seems to have a bug where
    // if I don't set `$in_param_space` (leading to prefetch.param.tensormap)
    // it's emitting both `prefetch.tensormap` and `prefetch.param.tensormap` at
    // the same time
    PTXBuilder ptxBuilder;
    auto *descAddrOpr = ptxBuilder.newAddrOperand(addr, "l");
    auto &prefetch = *ptxBuilder.create<>("prefetch.tensormap");
    prefetch(descAddrOpr);

    auto voidTy = void_ty(op->getContext());
    ptxBuilder.launch(rewriter, loc, voidTy);
    rewriter.eraseOp(op);
    return success();
  }
};

} // namespace

void mlir::triton::NVIDIA::populateTMAToLLVMPatterns(
    LLVMTypeConverter &typeConverter, const TargetInfo &targetInfo,
    RewritePatternSet &patterns, PatternBenefit benefit) {
  patterns.add<TensormapCreateOpConversion>(typeConverter, targetInfo, benefit);
  patterns
      .add<TensormapFenceproxyAcquireOpConversion,
           PrefetchTensormapOpConversion, ReinterpretTensorDescOpConversion>(
          typeConverter, benefit);
}
