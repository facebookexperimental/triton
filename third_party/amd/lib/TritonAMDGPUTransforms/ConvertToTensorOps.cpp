#include "TritonAMDGPUTransforms/Passes.h" // IWYU pragma: keep
#include "mlir/Analysis/SliceAnalysis.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/DialectConversion.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "third_party/amd/include/Dialect/TritonAMDGPU/IR/Dialect.h"
#include "third_party/amd/lib/TritonAMDGPUTransforms/Utility.h"
#include "triton/Analysis/Utility.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Attributes.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"

using namespace mlir;
using namespace triton;
using namespace triton::gpu;

namespace mlir {

#define GEN_PASS_DEF_TRITONAMDGPUCONVERTTOTENSOROPS
#include "TritonAMDGPUTransforms/Passes.h.inc"
class TensorLoadLowering : public OpRewritePattern<DescriptorLoadOp> {
public:
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(DescriptorLoadOp op,
                                PatternRewriter &rewriter) const override {
    MLIRContext *ctx = op.getContext();
    Attribute sharedMemorySpace = triton::gpu::SharedMemorySpaceAttr::get(ctx);
    auto loc = op.getLoc();
    auto tensorType = op.getResult().getType();
    auto encoding = getEncodingFromDescriptor(op, tensorType, op.getDesc());
    if (!encoding) {
      op.emitError() << "Could not create encoding for descriptor load";
      return failure();
    }

    // given this descriptor and the encoding, the framework should be able to
    // compute the LDS size.
    MemDescType memDescType =
        MemDescType::get(tensorType.getShape(), tensorType.getElementType(),
                         encoding, sharedMemorySpace, /*mutableMemory=*/true);
    Value alloc = LocalAllocOp::create(rewriter, loc, memDescType);
    Value pred = arith::ConstantIntOp::create(rewriter, loc, 1, 32);

    Value desc = createUpdateTDMDescriptorOp(rewriter, loc, op.getDesc(),
                                             op.getIndices(), /*pred=*/pred);
    amdgpu::AsyncTDMCopyGlobalToLocalOp::create(rewriter, loc, desc, alloc);
    amdgpu::AsyncTDMWait::create(rewriter, loc, ArrayRef<Value>{}, 0);
    rewriter.replaceOpWithNewOp<LocalLoadOp>(op, op.getType(), alloc);
    return success();
  }
};

struct TensorGatherLowering : public OpRewritePattern<DescriptorGatherOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(DescriptorGatherOp op,
                                PatternRewriter &rewriter) const override {
    MLIRContext *ctx = op.getContext();
    Attribute sharedMemorySpace = triton::gpu::SharedMemorySpaceAttr::get(ctx);
    auto loc = op.getLoc();
    auto tensorType = op.getResult().getType();

    auto encoding = getEncodingFromDescriptor(op, tensorType, op.getDesc());
    if (!encoding) {
      op.emitError() << "Could not create encoding for descriptor gather";
      return failure();
    }

    auto indices = op.getXOffsets();
    auto indicesType = cast<RankedTensorType>(indices.getType());
    auto idxEnc = getTDMGatherScatterIndexEncoding(op, indicesType);

    // NOTE: The shared TritonToTritonGPU conversion (GatherScatterOpPattern)
    // unconditionally applies an NVIDIA-oriented index layout. Because of
    // this, the indices arriving here already carry that layout, making default
    // index encoding never matches most desirable AMD index encoding, and
    // therefore an additional ConvertLayoutOp emitted.
    if (indicesType.getEncoding() != idxEnc) {
      auto newIdxType = RankedTensorType::get(
          indicesType.getShape(), indicesType.getElementType(), idxEnc);
      indices = ConvertLayoutOp::create(rewriter, loc, newIdxType, indices);
    }

    MemDescType memDescType =
        MemDescType::get(tensorType.getShape(), tensorType.getElementType(),
                         encoding, sharedMemorySpace, /*mutableMemory=*/true);
    Value alloc = LocalAllocOp::create(rewriter, loc, memDescType);
    Value pred = arith::ConstantIntOp::create(rewriter, loc, 1, 32);
    Value zero = arith::ConstantIntOp::create(rewriter, loc, 0, 32);

    Value gatherDesc = createUpdateTDMDescriptorOp(
        rewriter, loc, op.getDesc(), {zero, op.getYOffset()}, pred);
    amdgpu::AsyncTDMGatherOp::create(rewriter, loc, gatherDesc, indices, alloc);
    amdgpu::AsyncTDMWait::create(rewriter, loc, ArrayRef<Value>{}, 0);
    rewriter.replaceOpWithNewOp<LocalLoadOp>(op, op.getType(), alloc);
    return success();
  }
};

class TensorStoreLowering : public OpRewritePattern<DescriptorStoreOp> {
public:
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(DescriptorStoreOp op,
                                PatternRewriter &rewriter) const override {
    MLIRContext *ctx = op.getContext();
    Attribute sharedMemorySpace = triton::gpu::SharedMemorySpaceAttr::get(ctx);
    auto loc = op.getLoc();
    Value desc = op.getDesc();
    mlir::TypedValue<RankedTensorType> src = op.getSrc();
    auto tensorType = src.getType();
    auto encoding = getEncodingFromDescriptor(op, tensorType, desc);
    if (!encoding) {
      op.emitError() << "Could not create encoding for descriptor store";
      return failure();
    }

    MemDescType memDescType =
        MemDescType::get(tensorType.getShape(), tensorType.getElementType(),
                         encoding, sharedMemorySpace, /*mutableMemory=*/true);
    Value alloc = LocalAllocOp::create(rewriter, loc, memDescType, op.getSrc());
    Value copyDesc = createUpdateTDMDescriptorOp(
        rewriter, loc, op.getDesc(), op.getIndices(), /*pred=*/Value{});
    amdgpu::AsyncTDMCopyLocalToGlobalOp::create(rewriter, loc, copyDesc, alloc,
                                                /*barrier=*/Value{});
    amdgpu::AsyncTDMWait::create(rewriter, loc, ArrayRef<Value>{}, 0);
    rewriter.eraseOp(op);
    return success();
  }
};

struct TensorScatterLowering : public OpRewritePattern<DescriptorScatterOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(DescriptorScatterOp op,
                                PatternRewriter &rewriter) const override {
    MLIRContext *ctx = op.getContext();
    Attribute sharedMemorySpace = triton::gpu::SharedMemorySpaceAttr::get(ctx);
    auto loc = op.getLoc();
    Value desc = op.getDesc();
    mlir::TypedValue<RankedTensorType> src = op.getSrc();
    auto tensorType = src.getType();

    auto encoding = getEncodingFromDescriptor(op, tensorType, desc);
    if (!encoding) {
      op.emitError() << "Could not create encoding for descriptor scatter";
      return failure();
    }

    auto indices = op.getXOffsets();
    auto indicesType = cast<RankedTensorType>(indices.getType());
    auto idxEnc = getTDMGatherScatterIndexEncoding(op, indicesType);

    // NOTE: The shared TritonToTritonGPU conversion (GatherScatterOpPattern)
    // unconditionally applies an NVIDIA-oriented index layout. Re-layout the
    // indices into the AMD TDM-friendly encoding so the LLVM lowering can use
    // a single TDM instruction per row group.
    if (indicesType.getEncoding() != idxEnc) {
      auto newIdxType = RankedTensorType::get(
          indicesType.getShape(), indicesType.getElementType(), idxEnc);
      indices = ConvertLayoutOp::create(rewriter, loc, newIdxType, indices);
    }

    MemDescType memDescType =
        MemDescType::get(tensorType.getShape(), tensorType.getElementType(),
                         encoding, sharedMemorySpace, /*mutableMemory=*/true);
    Value alloc = LocalAllocOp::create(rewriter, loc, memDescType, src);
    Value zero = arith::ConstantIntOp::create(rewriter, loc, 0, 32);

    Value scatterDesc = createUpdateTDMDescriptorOp(
        rewriter, loc, op.getDesc(), {zero, op.getYOffset()}, /*pred=*/Value{});
    amdgpu::AsyncTDMScatterOp::create(rewriter, loc, scatterDesc, indices,
                                      alloc,
                                      /*barrier=*/Value{});
    amdgpu::AsyncTDMWait::create(rewriter, loc, ArrayRef<Value>{}, 0);
    rewriter.eraseOp(op);
    return success();
  }
};

static std::optional<RMWOp> translateReduceKind(DescriptorReduceKind kind,
                                                TensorDescType ty) {
  auto scalarTy = ty.getElementType();
  switch (kind) {
  case DescriptorReduceKind::ADD:
    return scalarTy.isInteger() ? RMWOp::ADD : RMWOp::FADD;
  case DescriptorReduceKind::MIN:
    if (scalarTy.isUnsignedInteger())
      return RMWOp::UMIN;
    if (scalarTy.isSignedInteger())
      return RMWOp::MIN;
    return std::nullopt;
  case DescriptorReduceKind::MAX:
    if (scalarTy.isUnsignedInteger())
      return RMWOp::UMAX;
    if (scalarTy.isSignedInteger())
      return RMWOp::MAX;
    return std::nullopt;
  case DescriptorReduceKind::AND:
    return scalarTy.isInteger() ? std::optional<RMWOp>(RMWOp::AND)
                                : std::nullopt;
  case DescriptorReduceKind::OR:
    return scalarTy.isInteger() ? std::optional<RMWOp>(RMWOp::OR)
                                : std::nullopt;
  case DescriptorReduceKind::XOR:
    return scalarTy.isInteger() ? std::optional<RMWOp>(RMWOp::XOR)
                                : std::nullopt;
  default:
    return std::nullopt;
  }
}

// TDM hardware on CDNA5 (gfx1250) has no atomic/reduce instruction, so lower
// tt.descriptor_reduce into amdg.decode_tensor_descriptor + bounds-checked
// pointer arithmetic + tt.atomic_rmw. Device-side make_tensor_descriptor folds
// away in canonicalization so ConvertToBufferOps promotes this to
// amdg.buffer_atomic_rmw; host-side descriptors keep their HIP_TDM ABI and
// decode cleanly in ConvertTritonAMDGPUToLLVM.
struct TensorReduceLowering : public OpRewritePattern<DescriptorReduceOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(DescriptorReduceOp op,
                                PatternRewriter &rewriter) const override {
    MLIRContext *ctx = op.getContext();
    Location loc = op.getLoc();
    auto descTy = op.getDesc().getType();
    auto rmwOp = translateReduceKind(op.getKind(), descTy);
    if (!rmwOp)
      return op.emitError()
             << "unsupported descriptor reduce kind for element type "
             << descTy.getElementType();

    auto src = op.getSrc();
    auto srcTy = src.getType();
    ArrayRef<int64_t> blockShape = descTy.getShape();
    size_t rank = blockShape.size();
    if (srcTy.getShape() != blockShape)
      return op.emitError()
             << "descriptor_reduce source shape " << srcTy.getShape()
             << " must match descriptor block shape " << blockShape;
    if (op.getIndices().size() != rank)
      return op.emitError()
             << "expected " << rank << " indices for descriptor_reduce, got "
             << op.getIndices().size();
    auto srcEnc = dyn_cast<DistributedEncodingTrait>(srcTy.getEncoding());
    if (!srcEnc)
      return op.emitError()
             << "expected distributed encoding on descriptor_reduce source";

    Type elemTy = descTy.getSignlessBlockType().getElementType();
    Type ptrTy = PointerType::get(elemTy);
    Type i32Ty = rewriter.getI32Type();
    Type i64Ty = rewriter.getI64Type();
    Type i1Ty = rewriter.getI1Type();
    SmallVector<Type> shapeTys(rank, i32Ty);
    SmallVector<Type> strideTys(rank, i64Ty);

    auto decode = amdgpu::DecodeTensorDescriptorOp::create(
        rewriter, loc, ptrTy, shapeTys, strideTys, op.getDesc());

    auto i64NdTy = RankedTensorType::get(blockShape, i64Ty, srcEnc);
    auto i1NdTy = RankedTensorType::get(blockShape, i1Ty, srcEnc);
    auto ptrNdTy = RankedTensorType::get(blockShape, ptrTy, srcEnc);

    auto indices = op.getIndices();
    Value totalOffset;
    Value mask;

    for (size_t d = 0; d < rank; ++d) {
      DistributedEncodingTrait enc1D = srcEnc;
      for (int k = static_cast<int>(rank) - 1; k >= 0; --k) {
        if (static_cast<size_t>(k) != d)
          enc1D = SliceEncodingAttr::get(ctx, k, enc1D);
      }
      int64_t dimSize = blockShape[d];
      auto i32_1d_ty = RankedTensorType::get({dimSize}, i32Ty, enc1D);
      auto i64_1d_ty = RankedTensorType::get({dimSize}, i64Ty, enc1D);

      Value range1D;
      if (dimSize == 1) {
        range1D = arith::ConstantOp::create(
            rewriter, loc,
            DenseElementsAttr::get(i32_1d_ty, rewriter.getI32IntegerAttr(0)));
      } else {
        range1D = MakeRangeOp::create(rewriter, loc, i32_1d_ty, 0, dimSize);
      }
      Value range64 = arith::ExtSIOp::create(rewriter, loc, i64_1d_ty, range1D);
      Value idx64 = arith::ExtSIOp::create(rewriter, loc, i64Ty, indices[d]);
      Value idxSplat = SplatOp::create(rewriter, loc, i64_1d_ty, idx64);
      Value offs1D = arith::AddIOp::create(rewriter, loc, idxSplat, range64);

      Value zero1D = arith::ConstantOp::create(
          rewriter, loc,
          DenseElementsAttr::get(i64_1d_ty, rewriter.getI64IntegerAttr(0)));
      Value shape64 =
          arith::ExtUIOp::create(rewriter, loc, i64Ty, decode.getShape()[d]);
      Value shapeSplat = SplatOp::create(rewriter, loc, i64_1d_ty, shape64);
      Value cmpLo = arith::CmpIOp::create(
          rewriter, loc, arith::CmpIPredicate::sge, offs1D, zero1D);
      Value cmpHi = arith::CmpIOp::create(
          rewriter, loc, arith::CmpIPredicate::slt, offs1D, shapeSplat);
      Value inBounds = arith::AndIOp::create(rewriter, loc, cmpLo, cmpHi);

      // TDM descriptors always have innermost stride == 1, so skip the
      // multiply on the innermost dimension to preserve contiguity for
      // non-folded host descriptors.
      Value scaled = offs1D;
      if (d + 1 < rank) {
        Value strideSplat =
            SplatOp::create(rewriter, loc, i64_1d_ty, decode.getStrides()[d]);
        scaled = arith::MulIOp::create(rewriter, loc, offs1D, strideSplat);
      }

      for (size_t k = 0; k < rank; ++k) {
        if (k != d) {
          scaled = ExpandDimsOp::create(rewriter, loc, scaled, k);
          inBounds = ExpandDimsOp::create(rewriter, loc, inBounds, k);
        }
      }
      if (scaled.getType() != i64NdTy)
        scaled = BroadcastOp::create(rewriter, loc, i64NdTy, scaled);
      if (inBounds.getType() != i1NdTy)
        inBounds = BroadcastOp::create(rewriter, loc, i1NdTy, inBounds);

      totalOffset = totalOffset ? arith::AddIOp::create(rewriter, loc,
                                                        totalOffset, scaled)
                                : scaled;
      mask = mask ? arith::AndIOp::create(rewriter, loc, mask, inBounds)
                  : inBounds;
    }

    Value baseSplat = SplatOp::create(rewriter, loc, ptrNdTy, decode.getBase());
    Value ptr =
        AddPtrOp::create(rewriter, loc, ptrNdTy, baseSplat, totalOffset);
    AtomicRMWOp::create(rewriter, loc, srcTy, *rmwOp, ptr, src, mask,
                        MemSemantic::RELEASE, MemSyncScope::GPU);
    rewriter.eraseOp(op);
    return success();
  }
};

struct TritonAMDGPUConvertToTensorOpsPass
    : impl::TritonAMDGPUConvertToTensorOpsBase<
          TritonAMDGPUConvertToTensorOpsPass> {
  void runOnOperation() override {
    MLIRContext *context = &getContext();
    ModuleOp m = getOperation();

    mlir::RewritePatternSet patterns(context);
    patterns.add<TensorLoadLowering, TensorGatherLowering, TensorStoreLowering,
                 TensorScatterLowering, TensorReduceLowering>(context);
    if (applyPatternsGreedily(m, std::move(patterns)).failed())
      signalPassFailure();
  }
};

} // namespace mlir
