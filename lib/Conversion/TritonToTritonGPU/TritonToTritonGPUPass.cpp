#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/UB/IR/UBOps.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/DialectConversion.h"
#include "proton/Dialect/include/Dialect/Proton/IR/Dialect.h"
#include "third_party/amd/include/Dialect/TritonAMDGPU/IR/Dialect.h"
#include "third_party/tlx/dialect/include/IR/Dialect.h"
#include "triton/Conversion/TritonToTritonGPU/Passes.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/Triton/IR/Utility.h"
#include "triton/Dialect/Triton/Transforms/FunctionTypeConversion.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/Transforms/TritonGPUConversion.h"
#include "triton/Dialect/TritonGPU/Transforms/Utility.h"
#include "triton/Dialect/TritonNvidiaGPU/IR/Dialect.h"
#include "triton/Tools/LayoutUtils.h"

namespace mlir::triton {
#define GEN_PASS_DEF_CONVERTTRITONTOTRITONGPU
#include "triton/Conversion/TritonToTritonGPU/Passes.h.inc"
} // namespace mlir::triton

namespace {

using namespace mlir;
using namespace mlir::triton;
using namespace mlir::triton::gpu;

// pass named attrs (e.g., tt.contiguity) from Triton to Triton
static void addNamedAttrs(Operation *op, DictionaryAttr dictAttrs) {
  for (const NamedAttribute attr : dictAttrs.getValue())
    if (!op->hasAttr(attr.getName()))
      op->setAttr(attr.getName(), attr.getValue());
}

// Ops carrying SameOperandsAndResultEncoding require every operand and result
// to share one layout. The default lowering preserves each operand's encoding
// as-is, which breaks verification when a producer pins a non-default register
// layout (e.g. a `tlx.layout` on a `tmem_load`) onto only some operands. For
// such ops, convert any operand whose encoding differs from the unified result
// encoding; the redundant converts fold away later via layout propagation (a
// pinned layout is an anchor and forward-propagates). No-op for ops without the
// trait, or when the encodings already match (the common case). Kept as a free
// helper so any conversion pattern can reuse it, not just GenericOpPattern.
static void
unifyOperandEncodingsForSameEncoding(Operation *op, TypeRange resultTypes,
                                     SmallVectorImpl<Value> &operands,
                                     ConversionPatternRewriter &rewriter) {
  if (!op->hasTrait<mlir::OpTrait::SameOperandsAndResultEncoding>())
    return;
  Attribute enc;
  for (Type t : resultTypes)
    if (auto rtt = dyn_cast<RankedTensorType>(t)) {
      enc = rtt.getEncoding();
      break;
    }
  if (!enc)
    return;
  for (Value &v : operands) {
    auto vTy = dyn_cast<RankedTensorType>(v.getType());
    if (vTy && vTy.getEncoding() && vTy.getEncoding() != enc) {
      auto dstTy = vTy.cloneWithEncoding(enc);
      v = triton::gpu::ConvertLayoutOp::create(rewriter, v.getLoc(), dstTy, v);
    }
  }
}

template <class Op> struct GenericOpPattern : public OpConversionPattern<Op> {
  using OpConversionPattern<Op>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(Op op, typename Op::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    SmallVector<Type> retTypes;
    if (failed(this->getTypeConverter()->convertTypes(op->getResultTypes(),
                                                      retTypes)))
      return failure();
    SmallVector<Value> operands(adaptor.getOperands());
    unifyOperandEncodingsForSameEncoding(op, retTypes, operands, rewriter);
    rewriter.replaceOpWithNewOp<Op>(
        op, retTypes, operands, op.getProperties(),
        op->getDiscardableAttrDictionary().getValue());

    return success();
  }
};

class ArithConstantPattern : public OpConversionPattern<arith::ConstantOp> {
public:
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(arith::ConstantOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type retType = getTypeConverter()->convertType(op.getType());
    auto retShapedType = cast<ShapedType>(retType);
    auto value = dyn_cast<DenseElementsAttr>(adaptor.getValue());
    if (isa<RankedTensorType>(retShapedType)) {
      assert(value && "expected a dense elements attribute");
      // This is a hack. We just want to add encoding.
      value = value.reshape(retShapedType);
    }
    addNamedAttrs(rewriter.replaceOpWithNewOp<arith::ConstantOp>(
                      op, retShapedType, value),
                  adaptor.getAttributes());
    return success();
  }
};

void populateArithPatternsAndLegality(TritonGPUTypeConverter &typeConverter,
                                      RewritePatternSet &patterns,
                                      TritonGPUConversionTarget &target) {
  // --------------
  // Add legality and rewrite pattern rules for operations
  // from the Arith dialect. The basic premise is that
  // Arith operations require both inputs to have the same
  // non-null encoding
  // --------------
  MLIRContext *context = patterns.getContext();
  // TODO: there's probably a better way to avoid adding all ops one-by-one
  patterns.add<
      ArithConstantPattern, GenericOpPattern<arith::AddIOp>,
      GenericOpPattern<arith::SubIOp>, GenericOpPattern<arith::MulIOp>,
      GenericOpPattern<arith::DivUIOp>, GenericOpPattern<arith::DivSIOp>,
      GenericOpPattern<arith::CeilDivUIOp>,
      GenericOpPattern<arith::CeilDivSIOp>,
      GenericOpPattern<arith::FloorDivSIOp>, GenericOpPattern<arith::RemUIOp>,
      GenericOpPattern<arith::RemSIOp>, GenericOpPattern<arith::AndIOp>,
      GenericOpPattern<arith::OrIOp>, GenericOpPattern<arith::XOrIOp>,
      GenericOpPattern<arith::ShLIOp>, GenericOpPattern<arith::ShRUIOp>,
      GenericOpPattern<arith::ShRSIOp>, GenericOpPattern<arith::NegFOp>,
      // Floating point
      GenericOpPattern<arith::AddFOp>, GenericOpPattern<arith::SubFOp>,
      // MaxMin
      GenericOpPattern<arith::MaximumFOp>, GenericOpPattern<arith::MaxNumFOp>,
      GenericOpPattern<arith::MaxSIOp>, GenericOpPattern<arith::MaxUIOp>,
      GenericOpPattern<arith::MinimumFOp>, GenericOpPattern<arith::MinNumFOp>,
      GenericOpPattern<arith::MinSIOp>, GenericOpPattern<arith::MinUIOp>,
      // Floating point
      GenericOpPattern<arith::MulFOp>, GenericOpPattern<arith::DivFOp>,
      GenericOpPattern<arith::RemFOp>,
      // Cmp
      GenericOpPattern<arith::CmpIOp>, GenericOpPattern<arith::CmpFOp>,
      // Select
      GenericOpPattern<arith::SelectOp>,
      // Cast Ops
      GenericOpPattern<arith::TruncIOp>, GenericOpPattern<arith::TruncFOp>,
      GenericOpPattern<arith::ExtUIOp>, GenericOpPattern<arith::ExtSIOp>,
      GenericOpPattern<arith::ExtFOp>, GenericOpPattern<arith::SIToFPOp>,
      GenericOpPattern<arith::FPToSIOp>, GenericOpPattern<arith::FPToUIOp>,
      GenericOpPattern<arith::UIToFPOp>>(typeConverter, context);
}

void populateMathPatternsAndLegality(TritonGPUTypeConverter &typeConverter,
                                     RewritePatternSet &patterns,
                                     TritonGPUConversionTarget &target) {
  MLIRContext *context = patterns.getContext();
  // Rewrite rule
  patterns.add<GenericOpPattern<math::ExpOp>, GenericOpPattern<math::Exp2Op>,
               GenericOpPattern<math::FloorOp>, GenericOpPattern<math::CeilOp>,
               GenericOpPattern<math::CosOp>, GenericOpPattern<math::SinOp>,
               GenericOpPattern<math::LogOp>, GenericOpPattern<math::Log2Op>,
               GenericOpPattern<math::ErfOp>, GenericOpPattern<math::AbsFOp>,
               GenericOpPattern<math::AbsIOp>, GenericOpPattern<math::SqrtOp>,
               GenericOpPattern<math::RsqrtOp>, GenericOpPattern<math::FmaOp>>(
      typeConverter, context);
}

//
// Triton patterns
//
struct TritonExpandDimsPattern
    : public OpConversionPattern<triton::ExpandDimsOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(triton::ExpandDimsOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    // Type retType = op.getType());
    RankedTensorType argType =
        cast<RankedTensorType>(adaptor.getSrc().getType());
    Attribute _argEncoding = argType.getEncoding();
    if (!_argEncoding)
      return failure();
    // A mixed-radix result keeps the converter's layout and the operand takes
    // its slice, as below.
    auto mixedRadixTy =
        cast<RankedTensorType>(getTypeConverter()->convertType(op.getType()));
    if (!triton::gpu::isRadix2Encoding(mixedRadixTy.getEncoding())) {
      auto sliceTy =
          argType.cloneWithEncoding(triton::gpu::SliceEncodingAttr::get(
              getContext(), op.getAxis(),
              cast<triton::gpu::DistributedEncodingTrait>(
                  mixedRadixTy.getEncoding())));
      auto src = triton::gpu::ConvertLayoutOp::create(
          rewriter, op.getLoc(), sliceTy, adaptor.getSrc());
      addNamedAttrs(rewriter.replaceOpWithNewOp<triton::ExpandDimsOp>(
                        op, src, adaptor.getAxis()),
                    adaptor.getAttributes());
      return success();
    }
    auto argEncoding = cast<triton::gpu::BlockedEncodingAttr>(_argEncoding);
    // return shape
    auto retShape = argType.getShape().vec();
    retShape.insert(retShape.begin() + op.getAxis(), 1);
    auto newRank = retShape.size();
    // return encoding
    auto retSizePerThread = llvm::to_vector(argEncoding.getSizePerThread());
    retSizePerThread.insert(retSizePerThread.begin() + op.getAxis(), 1);
    auto retThreadsPerWarp = to_vector(argEncoding.getThreadsPerWarp());
    retThreadsPerWarp.insert(retThreadsPerWarp.begin() + op.getAxis(), 1);
    auto retWarpsPerCTA = to_vector(argEncoding.getWarpsPerCTA());
    retWarpsPerCTA.insert(retWarpsPerCTA.begin() + op.getAxis(), 1);
    SmallVector<unsigned, 4> retOrder(retShape.size());
    std::iota(retOrder.begin(), retOrder.end(), 0);

    auto cgaLl = argEncoding.getCGALayout().getLinearLayout();
    auto kBlock = *cgaLl.getInDimNames().begin();
    auto *ctx = kBlock.getContext();
    auto newDim = standardOutDimNames(ctx, newRank)[newRank - 1];
    cgaLl *= LinearLayout::identity1D(1, kBlock, newDim);
    // Move last dim to op.getAxis(). nb is this a std::rotate?
    auto newOrder = to_vector(llvm::seq<int32_t>(newRank));
    for (int i = newRank - 1; i >= op.getAxis() + 1; --i) {
      std::swap(newOrder[i], newOrder[i - 1]);
    }
    cgaLl = transposeLinearLayout(cgaLl, newOrder);
    auto retCGALayout = CGAEncodingAttr::get(ctx, std::move(cgaLl));
    triton::gpu::BlockedEncodingAttr retEncoding =
        triton::gpu::BlockedEncodingAttr::get(getContext(), retSizePerThread,
                                              retThreadsPerWarp, retWarpsPerCTA,
                                              retOrder, retCGALayout);
    // convert operand to slice of return type
    Attribute newArgEncoding = triton::gpu::SliceEncodingAttr::get(
        getContext(), op.getAxis(), retEncoding);
    RankedTensorType newArgType = argType.cloneWithEncoding(newArgEncoding);
    // construct new op
    auto newSrc = triton::gpu::ConvertLayoutOp::create(
        rewriter, op.getLoc(), newArgType, adaptor.getSrc());
    addNamedAttrs(rewriter.replaceOpWithNewOp<triton::ExpandDimsOp>(
                      op, newSrc, adaptor.getAxis()),
                  adaptor.getAttributes());
    return success();
  }
};

struct TritonDotPattern : public OpConversionPattern<triton::DotOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(triton::DotOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    RankedTensorType origType = op.getType();
    auto origShape = origType.getShape();
    auto typeConverter = getTypeConverter<TritonGPUTypeConverter>();
    int numWarps = typeConverter->getNumWarps();
    int threadsPerWarp = typeConverter->getThreadsPerWarp();
    int numCTAs = typeConverter->getNumCTAs();
    auto rank = origShape.size();
    SmallVector<unsigned> retOrder(rank);
    for (unsigned i = 0; i < rank; ++i)
      retOrder[i] = rank - 1 - i;
    // Up to 4x4 elements per thread, which the ops after the dot (a reduce,
    // say) inherit.
    auto getRetSizePerThread = [&]() {
      SmallVector<unsigned> retSizePerThread(rank, 1);
      auto numElements = product<int64_t>(origShape);
      if (numElements / (numWarps * threadsPerWarp) >= 4) {
        retSizePerThread[rank - 1] = 2;
        retSizePerThread[rank - 2] = 2;
      }
      if (numElements / (numWarps * threadsPerWarp) >= 16) {
        retSizePerThread[rank - 1] = 4;
        retSizePerThread[rank - 2] = 4;
      }
      retSizePerThread[rank - 1] =
          std::min(retSizePerThread[rank - 1],
                   static_cast<unsigned>(origShape[rank - 1]));
      retSizePerThread[rank - 2] =
          std::min(retSizePerThread[rank - 2],
                   static_cast<unsigned>(origShape[rank - 2]));
      return retSizePerThread;
    };
    // The blocked layout of a power-of-two result.
    auto getDotResultEncoding = [&]() -> Attribute {
      return triton::gpu::BlockedEncodingAttr::get(
          getContext(), origShape, getRetSizePerThread(), retOrder, numWarps,
          threadsPerWarp, numCTAs);
    };
    auto replaceDot = [&](RankedTensorType resultType, Value a, Value b,
                          Value c) {
      auto dot = triton::DotOp::create(rewriter, op.getLoc(), resultType, a, b,
                                       c, adaptor.getInputPrecision(),
                                       adaptor.getMaxNumImpreciseAcc(),
                                       op.getTwoCtas());
      addNamedAttrs(dot, adaptor.getAttributes());
      Value result = dot.getResult();
      // TLX can carry an explicit result encoding into this pass. Already
      // legal users still require that type even when the dot is rewritten
      // with a different internal layout. Bridge it explicitly instead of
      // leaving an unresolved source materialization behind.
      if (origType.getEncoding() && origType != resultType)
        result = triton::gpu::ConvertLayoutOp::create(rewriter, op.getLoc(),
                                                      origType, result);
      rewriter.replaceOp(op, result);
    };
    // A dot with an operand layout the blocked layout cannot cover keeps the
    // converter's operand layouts: only an MMA has them, and accelerate-matmul
    // picks it. A power-of-two result (only K is uncovered) still takes the
    // dot's blocked layout, as a power-of-two dot's does.
    auto mixedRadixTy =
        cast<RankedTensorType>(typeConverter->convertType(origType));
    bool mixedRadixResult =
        !triton::gpu::isRadix2Encoding(mixedRadixTy.getEncoding());
    if (mixedRadixResult ||
        !triton::gpu::isRadix2Encoding(
            cast<RankedTensorType>(adaptor.getA().getType()).getEncoding())) {
      RankedTensorType resTy = mixedRadixTy;
      if (!mixedRadixResult) {
        resTy = origType.cloneWithEncoding(getDotResultEncoding());
      } else {
        // Every mixed-radix result takes the dense layout: the dot's
        // sizePerThread on the pow2 parts. The converter built one, so this
        // cannot fail.
        auto spt = getRetSizePerThread();
        for (unsigned i = 0; i < rank; ++i)
          spt[i] = std::min(spt[i], (unsigned)triton::LinearLayout::twoPartOf(
                                        (int32_t)origShape[i]));
        auto dense = triton::gpu::getMixedRadixEncoding(
            getContext(), origShape, numWarps, threadsPerWarp, numCTAs, spt,
            retOrder);
        assert(succeeded(dense) && "converter built one");
        resTy = origType.cloneWithEncoding(*dense);
      }
      Value c = triton::gpu::ConvertLayoutOp::create(rewriter, op.getLoc(),
                                                     resTy, adaptor.getC());
      replaceDot(resTy, adaptor.getA(), adaptor.getB(), c);
      return success();
    }
    Attribute dEncoding = getDotResultEncoding();
    RankedTensorType retType = origType.cloneWithEncoding(dEncoding);
    // a & b must be of smem layout
    auto aType = cast<RankedTensorType>(adaptor.getA().getType());
    auto bType = cast<RankedTensorType>(adaptor.getB().getType());
    Type aEltType = aType.getElementType();
    Type bEltType = bType.getElementType();
    Attribute aEncoding = aType.getEncoding();
    Attribute bEncoding = bType.getEncoding();
    if (!aEncoding || !bEncoding)
      return failure();
    Value a = adaptor.getA();
    Value b = adaptor.getB();
    Value c = adaptor.getC();
    if (!mlir::isa<triton::gpu::DotOperandEncodingAttr>(aEncoding)) {
      Attribute encoding = triton::gpu::DotOperandEncodingAttr::get(
          getContext(), 0, dEncoding, aEltType);
      auto dstType = aType.cloneWithEncoding(encoding);
      a = triton::gpu::ConvertLayoutOp::create(rewriter, a.getLoc(), dstType,
                                               a);
    }
    if (!mlir::isa<triton::gpu::DotOperandEncodingAttr>(bEncoding)) {
      Attribute encoding = triton::gpu::DotOperandEncodingAttr::get(
          getContext(), 1, dEncoding, bEltType);
      auto dstType = bType.cloneWithEncoding(encoding);
      b = triton::gpu::ConvertLayoutOp::create(rewriter, b.getLoc(), dstType,
                                               b);
    }
    c = triton::gpu::ConvertLayoutOp::create(rewriter, c.getLoc(), retType, c);

    replaceDot(retType, a, b, c);
    return success();
  }
};

struct TritonJoinOpPattern : public OpConversionPattern<triton::JoinOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(JoinOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const {
    // Simply rely on type inference for this op.  (Notably, GenericOpPattern
    // does not do this, instead it assigns the default layout to the ins and
    // outs.)
    addNamedAttrs(rewriter.replaceOpWithNewOp<triton::JoinOp>(
                      op, adaptor.getLhs(), adaptor.getRhs()),
                  adaptor.getAttributes());
    return success();
  }
};

struct TritonSplitOpPattern : public OpConversionPattern<triton::SplitOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(SplitOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const {
    auto src = adaptor.getSrc();
    auto srcTy = cast<RankedTensorType>(src.getType());
    auto srcEnc = dyn_cast<BlockedEncodingAttr>(srcTy.getEncoding());
    int rank = srcEnc.getOrder().size();
    auto typeConverter = getTypeConverter<TritonGPUTypeConverter>();

    // The operand to split must have:
    //  - a blocked layout, with
    //  - sizePerThread = 2 in the last dimension,
    //  - threadsPerWarp, warpsPerCTA, and CTAsPerCGA = 1 in the last dim, and
    //  - the last dimension minor.
    // If that's not the case, add a convert before the split.
    if (!srcEnc || srcEnc.getSizePerThread().back() != 2 ||
        srcEnc.getOrder().front() != rank - 1) {
      // If we take the default encoding for the op's result (i.e. post-split)
      // and add 1 to the end of each dim, that gives us what we want.  Other
      // than making a legal src encoding, our choice of layout doesn't matter;
      // it'll get fixed by RemoveLayoutConversions.
      auto defaultEnc = getDefaultBlockedEncoding(
          getContext(),
          cast<RankedTensorType>(op.getResult(0).getType()).getShape(),
          typeConverter->getNumWarps(), typeConverter->getThreadsPerWarp(),
          typeConverter->getNumCTAs());

      auto append = [&](ArrayRef<unsigned> vals, unsigned val) {
        SmallVector<unsigned> res(vals);
        res.push_back(val);
        return res;
      };
      auto prepend = [&](ArrayRef<unsigned> vals, unsigned val) {
        SmallVector<unsigned> res;
        res.push_back(val);
        res.append(vals.begin(), vals.end());
        return res;
      };

      auto layout = defaultEnc.getCGALayout().getLinearLayout();
      auto kBlock = StringAttr::get(getContext(), "block");
      auto newDim = standardOutDimNames(getContext(), rank)[rank - 1];
      layout *= LinearLayout::identity1D(1, kBlock, newDim);
      srcEnc = BlockedEncodingAttr::get(
          getContext(), append(defaultEnc.getSizePerThread(), 2),
          append(defaultEnc.getThreadsPerWarp(), 1),
          append(defaultEnc.getWarpsPerCTA(), 1),
          prepend(defaultEnc.getOrder(), rank - 1),
          CGAEncodingAttr::get(getContext(), std::move(layout)));
      srcTy = srcTy.cloneWithEncoding(srcEnc);
      src = ConvertLayoutOp::create(rewriter, op.getLoc(), srcTy, src);
    }

    addNamedAttrs(rewriter.replaceOpWithNewOp<triton::SplitOp>(op, src),
                  adaptor.getAttributes());
    return success();
  }
};

struct TritonTransPattern : public OpConversionPattern<TransOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(TransOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Value src = adaptor.getSrc();
    auto srcTy = cast<RankedTensorType>(src.getType());
    auto srcEnc = srcTy.getEncoding();
    if (!srcEnc)
      return failure();
    addNamedAttrs(rewriter.replaceOpWithNewOp<TransOp>(op, src, op.getOrder()),
                  adaptor.getAttributes());
    return success();
  }
};

struct TritonBroadcastPattern
    : public OpConversionPattern<triton::BroadcastOp> {
  using OpConversionPattern::OpConversionPattern;

  // This creates a tensor with the new shape but the argument's layout.
  // Upstream #11759 allows the result encoding to differ from the source; when
  // the original result carries its own encoding (e.g. a TLX-forged
  // no_verify_layout pin), preserve it instead of forcing the source encoding
  // so downstream encoding-uniform consumers see the layout they expect.
  LogicalResult
  matchAndRewrite(BroadcastOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto srcType = cast<RankedTensorType>(adaptor.getSrc().getType());
    auto srcEncoding = srcType.getEncoding();
    if (!srcEncoding)
      return failure();
    // A mixed-radix result takes the converter's layout, and so does the
    // operand.
    auto mixedRadixTy =
        cast<RankedTensorType>(getTypeConverter()->convertType(op.getType()));
    if (!triton::gpu::isRadix2Encoding(mixedRadixTy.getEncoding())) {
      auto src = triton::gpu::ConvertLayoutOp::create(
          rewriter, op.getLoc(),
          srcType.cloneWithEncoding(mixedRadixTy.getEncoding()),
          adaptor.getSrc());
      addNamedAttrs(rewriter.replaceOpWithNewOp<triton::BroadcastOp>(
                        op, mixedRadixTy, src),
                    adaptor.getAttributes());
      return success();
    }
    auto origResultType = cast<RankedTensorType>(op.getType());
    Attribute resultEncoding = origResultType.getEncoding();
    // Byte-identical fast path: no result encoding or already matching.
    if (!resultEncoding || resultEncoding == srcEncoding) {
      Type retType = op.getType().cloneWithEncoding(srcEncoding);
      // Type retType = this->getTypeConverter()->convertType(op.getType());
      addNamedAttrs(rewriter.replaceOpWithNewOp<triton::BroadcastOp>(
                        op, retType, adaptor.getOperands()),
                    adaptor.getAttributes());
      return success();
    }
    // Preserve E2 on the result. Target materialization only bridges
    // desired-vs-remapped operand types; it does not reconcile an op's operand
    // encoding with its result encoding. Free (projection-equal) pairs stay
    // convert-free: the broadcast itself carries the layout change and passes
    // verification. Non-free pairs broadcast uniformly in E1, then convert the
    // result E1->E2 at the result shape, so E2 always meets its own shape.
    // ConvertLayoutOp accepts TLX wrapper encodings (its verifier only checks
    // forceWarpShuffle).
    auto retType = origResultType.cloneWithEncoding(resultEncoding);
    auto *iface = srcEncoding.getDialect()
                      .getRegisteredInterface<DialectInferLayoutInterface>();
    bool isFree = false;
    if (iface && succeeded(iface->verifyBroadcastOpEncoding(srcType, retType)))
      isFree = true;
    if (isFree) {
      addNamedAttrs(rewriter.replaceOpWithNewOp<triton::BroadcastOp>(
                        op, retType, adaptor.getOperands()),
                    adaptor.getAttributes());
      return success();
    }
    auto tmpType = origResultType.cloneWithEncoding(srcEncoding);
    auto bcast = triton::BroadcastOp::create(rewriter, op.getLoc(), tmpType,
                                             adaptor.getOperands());
    addNamedAttrs(bcast, adaptor.getAttributes());
    auto cvt = triton::gpu::ConvertLayoutOp::create(rewriter, op.getLoc(),
                                                    retType, bcast.getResult());
    rewriter.replaceOp(op, cvt.getResult());
    return success();
  }
};

struct TritonReducePattern : public OpConversionPattern<triton::ReduceOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(triton::ReduceOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto newReduce = triton::ReduceOp::create(
        rewriter, op.getLoc(), adaptor.getOperands(), adaptor.getAxis(),
        op.getReductionOrderingAttr());
    addNamedAttrs(newReduce, adaptor.getAttributes());

    auto &newCombineOp = newReduce.getCombineOp();
    rewriter.cloneRegionBefore(op.getCombineOp(), newCombineOp,
                               newCombineOp.end());
    rewriter.replaceOp(op, newReduce.getResult());
    return success();
  }
};

struct TritonScanPattern : public OpConversionPattern<triton::ScanOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(triton::ScanOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto newScan = triton::ScanOp::create(
        rewriter, op.getLoc(), adaptor.getOperands(), adaptor.getAxis(),
        op.getReverse(), op.getReductionOrderingAttr());
    addNamedAttrs(newScan, adaptor.getAttributes());

    auto &newCombineOp = newScan.getCombineOp();
    rewriter.cloneRegionBefore(op.getCombineOp(), newCombineOp,
                               newCombineOp.end());
    rewriter.replaceOp(op, newScan.getResult());
    return success();
  }
};

struct TritonMapElementwisePattern
    : public OpConversionPattern<triton::MapElementwiseOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(triton::MapElementwiseOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto converter = getTypeConverter();
    SmallVector<Type> resultTys;
    auto err = converter->convertTypes(op.getResults().getType(), resultTys);
    if (failed(err)) {
      return err;
    }

    auto newMapOp = triton::MapElementwiseOp::create(
        rewriter, op.getLoc(), resultTys, adaptor.getOperands(), op.getPack());
    addNamedAttrs(newMapOp, adaptor.getAttributes());

    auto &newScalarOp = newMapOp.getScalarOp();
    rewriter.cloneRegionBefore(op.getScalarOp(), newScalarOp,
                               newScalarOp.end());
    rewriter.replaceOp(op, newMapOp.getResult());
    return success();
  }
};

class TritonWarpSpecializePattern
    : public OpConversionPattern<WarpSpecializeOp> {
public:
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(WarpSpecializeOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    SmallVector<Type> newResultTypes;
    for (auto type : op.getResultTypes()) {
      Type newType = typeConverter->convertType(type);
      if (!newType)
        return rewriter.notifyMatchFailure(op, "not a 1:1 type conversion");
      newResultTypes.push_back(newType);
    }

    auto newOp = WarpSpecializeOp::create(rewriter, op.getLoc(), newResultTypes,
                                          op.getPartitionNumWarps(),
                                          op.getPartitionRegions().size());
    newOp.setPartitionNumReplicasAttr(op.getPartitionNumReplicasAttr());

    // Update the operands and types.
    newOp->setOperands(adaptor.getOperands());

    rewriter.inlineRegionBefore(op.getDefaultRegion(), newOp.getDefaultRegion(),
                                newOp.getDefaultRegion().end());
    // Retype region arguments
    if (failed(rewriter.convertRegionTypes(&newOp.getDefaultRegion(),
                                           *getTypeConverter()))) {
      return rewriter.notifyMatchFailure(op, "could not convert body types");
    }

    for (auto [oldRegion, newRegion] : llvm::zip_equal(
             op.getPartitionRegions(), newOp.getPartitionRegions())) {
      rewriter.inlineRegionBefore(*oldRegion, *newRegion, newRegion->end());
      // Retype region arguments
      if (failed(rewriter.convertRegionTypes(newRegion, *getTypeConverter()))) {
        return rewriter.notifyMatchFailure(op, "could not convert body types");
      }
    }

    rewriter.replaceOp(op, newOp.getResults());
    return success();
  }
};

class TritonWarpPredicatePattern : public OpConversionPattern<WarpPredicateOp> {
public:
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(WarpPredicateOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    SmallVector<Type> resultTypes;
    if (failed(
            getTypeConverter()->convertTypes(op.getResultTypes(), resultTypes)))
      return rewriter.notifyMatchFailure(op, "could not convert result types");

    auto newOp = WarpPredicateOp::create(
        rewriter, op.getLoc(), resultTypes, adaptor.getPredicate(),
        adaptor.getInits(), op.getWaveUniformAttr());
    rewriter.inlineRegionBefore(op.getRegion(), newOp.getRegion(),
                                newOp.getRegion().end());
    if (failed(rewriter.convertRegionTypes(&newOp.getRegion(),
                                           *getTypeConverter())))
      return rewriter.notifyMatchFailure(op, "could not convert body types");

    rewriter.replaceOp(op, newOp.getResults());
    return success();
  }
};

struct TTNGPrefetchPattern
    : public OpConversionPattern<triton::nvidia_gpu::PrefetchOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(triton::nvidia_gpu::PrefetchOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    rewriter.replaceOpWithNewOp<triton::nvidia_gpu::PrefetchOp>(
        op, adaptor.getPtr(), adaptor.getMask(), op.getCacheAttr());
    return success();
  }
};

void populateTritonPatterns(TritonGPUTypeConverter &typeConverter,
                            RewritePatternSet &patterns, unsigned numCTAs) {
  MLIRContext *context = patterns.getContext();
  patterns.insert< // TODO: view should have custom pattern that views the
                   // layout
      // clang-format off
      GenericOpPattern<triton::AnnotateOp>,
      GenericOpPattern<triton::ReshapeOp>,
      GenericOpPattern<triton::BitcastOp>,
      GenericOpPattern<triton::FpToFpOp>,
      GenericOpPattern<triton::IntToPtrOp>,
      GenericOpPattern<triton::PtrToIntOp>,
      GenericOpPattern<triton::SplatOp>,
      GenericOpPattern<triton::UnsplatOp>,
      GenericOpPattern<triton::AddPtrOp>,
      TritonBroadcastPattern,
      TritonJoinOpPattern,
      TritonSplitOpPattern,
      GenericOpPattern<triton::ClampFOp>,
      GenericOpPattern<triton::FpSanBarrierOp>,
      GenericOpPattern<triton::FpSanHomomorphicCastOp>,
      GenericOpPattern<triton::PreciseSqrtOp>,
      GenericOpPattern<triton::PreciseDivFOp>,
      GenericOpPattern<triton::ApproxDivFOp>,
      GenericOpPattern<triton::ClMulOp>,
      GenericOpPattern<triton::MulhiUIOp>,
      GenericOpPattern<triton::ElementwiseInlineAsmOp>,
      TritonReducePattern,
      GenericOpPattern<triton::ReduceReturnOp>,
      TritonScanPattern,
      GenericOpPattern<triton::ScanReturnOp>,
      GenericOpPattern<triton::MakeRangeOp>,
      TritonExpandDimsPattern,
      TritonTransPattern,
      TritonDotPattern,
      TritonMapElementwisePattern,
      TritonWarpSpecializePattern,
      TritonWarpPredicatePattern,
      GenericOpPattern<PredicateYieldOp>,
      GatherScatterOpPattern<DescriptorGatherOp>,
      GatherScatterOpPattern<DescriptorScatterOp>,
      GenericOpPattern<triton::LoadOp>,
      GenericOpPattern<triton::StoreOp>,
      GenericOpPattern<triton::HistogramOp>,
      GenericOpPattern<triton::GatherOp>,
      GenericOpPattern<triton::ExternElementwiseOp>,
      GenericOpPattern<triton::PrintOp>,
      GenericOpPattern<triton::AssertOp>,
      GenericOpPattern<triton::AtomicLoadOp>,
      GenericOpPattern<triton::AtomicPollOp>,
      GenericOpPattern<triton::AtomicStoreOp>,
      GenericOpPattern<triton::AtomicCASOp>,
      GenericOpPattern<triton::AtomicRMWOp>,
      GenericOpPattern<triton::DescriptorLoadOp>,
      GenericOpPattern<triton::DescriptorStoreOp>,
      GenericOpPattern<triton::DescriptorReduceOp>,
      // this assumes the right layout will be set later for dot scaled.
      GenericOpPattern<triton::DotScaledOp>,
      GenericOpPattern<triton::gpu::AsyncCopyGlobalToLocalOp>,
      GenericOpPattern<triton::gpu::LocalStoreOp>,
      GenericOpPattern<triton::gpu::RemoteShmemStoreOp>,
      GenericOpPattern<triton::gpu::AsyncRemoteShmemStoreOp>,
      GenericOpPattern<triton::gpu::LocalLoadOp>,
      GenericOpPattern<triton::gpu::LocalGatherOp>,
      GenericOpPattern<triton::gpu::LocalScatterOp>,
      GenericOpPattern<triton::nvidia_gpu::TwoCTAPeerGatherOp>,
      GenericOpPattern<triton::nvidia_gpu::WarpGroupDotWaitOp>,
      GenericOpPattern<triton::nvidia_gpu::VoteBallotSyncOp>,
      TTNGPrefetchPattern>(typeConverter, context);
}

// Whether each thread holds `count` register-consecutive elements along `axis`.
static bool holdsConsecutiveAlongAxis(RankedTensorType type, int axis,
                                      unsigned count) {
  if (!isa_and_nonnull<DistributedEncodingTrait>(type.getEncoding()))
    return false;
  LinearLayout layout = toLinearLayout(type);
  auto kRegister = StringAttr::get(type.getContext(), "register");
  int needed = llvm::Log2_32(count);
  if (layout.getInDimSizeLog2(kRegister) < needed)
    return false;
  for (int i = 0; i < needed; ++i) {
    ArrayRef<int32_t> basis = layout.getBasis(kRegister, i);
    for (int dim = 0; dim < type.getRank(); ++dim)
      if (basis[dim] != (dim == axis ? (1 << i) : 0))
        return false;
  }
  return true;
}

// The scaled FP4 conversions consume groups of 8 fp4 values held in
// consecutive registers along the packed axis. Keep a converted operand whose
// layout already does so (e.g. a `tlx.require_layout`); otherwise use the
// default blocked layout with `count` elements per thread along `axis`, which
// becomes the fastest dimension.
static Value convertToConsecutiveAlongAxis(ConversionPatternRewriter &rewriter,
                                           const TypeConverter &typeConverter,
                                           Value value, int axis,
                                           unsigned count) {
  auto type = cast<RankedTensorType>(value.getType());
  if (holdsConsecutiveAlongAxis(type, axis, count))
    return value;
  if (type.getShape()[axis] < count)
    return {};
  auto defaultType = dyn_cast_or_null<RankedTensorType>(typeConverter.convertType(
      RankedTensorType::get(type.getShape(), type.getElementType())));
  auto blocked = defaultType ? dyn_cast<BlockedEncodingAttr>(defaultType.getEncoding())
                             : BlockedEncodingAttr();
  if (!blocked)
    return {};
  SmallVector<unsigned> sizePerThread(blocked.getSizePerThread());
  sizePerThread[axis] = std::max(sizePerThread[axis], count);
  SmallVector<unsigned> order(blocked.getOrder());
  llvm::erase(order, static_cast<unsigned>(axis));
  order.insert(order.begin(), axis);
  // Lay lanes and warps out for the widened sizePerThread: keeping the default
  // ones would replicate each group across lanes or warps along `axis`.
  auto encoding = BlockedEncodingAttr::get(
      type.getContext(), type.getShape(), sizePerThread, order,
      product<unsigned>(blocked.getWarpsPerCTA()),
      product<unsigned>(blocked.getThreadsPerWarp()), blocked.getCGALayout());
  return ConvertLayoutOp::create(rewriter, value.getLoc(),
                                 type.cloneWithEncoding(encoding), value);
}

// Encodes the scale operand of a scaled FP4 conversion in the layout its
// verifier derives from the output layout.
template <typename Op>
static LogicalResult
setScaledFp4ScaleLayout(ConversionPatternRewriter &rewriter, Op newOp,
                        Value scale) {
  Attribute scaleEnc =
      newOp.inferDstEncoding(1, newOp.getOutput().getType().getEncoding());
  if (!scaleEnc)
    return failure();
  OpBuilder::InsertionGuard guard(rewriter);
  rewriter.setInsertionPoint(newOp);
  auto scaleTy = cast<RankedTensorType>(scale.getType());
  newOp.getScaleMutable().assign(ConvertLayoutOp::create(
      rewriter, newOp.getLoc(), scaleTy.cloneWithEncoding(scaleEnc), scale));
  return success();
}

struct ScaledUpcastFp4Pattern
    : public OpConversionPattern<triton::amdgpu::ScaledUpcastFp4Op> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(triton::amdgpu::ScaledUpcastFp4Op op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    int axis = op.getAxis();
    // 4 packed bytes = 8 fp4 values per v_cvt_scale_pk8 group.
    Value input = convertToConsecutiveAlongAxis(
        rewriter, *getTypeConverter(), adaptor.getInput(), axis, 4);
    if (!input)
      return rewriter.notifyMatchFailure(op, "packed axis holds < 4 bytes");
    auto resultTy = inferFp4ToFpResultType(
        cast<RankedTensorType>(input.getType()),
        op.getOutput().getType().getElementType(), axis, op.getLoc());
    if (failed(resultTy))
      return rewriter.notifyMatchFailure(op, "cannot infer result encoding");
    auto newOp = triton::amdgpu::ScaledUpcastFp4Op::create(
        rewriter, op.getLoc(), *resultTy, input, adaptor.getScale(), axis);
    if (failed(setScaledFp4ScaleLayout(rewriter, newOp, adaptor.getScale())))
      return rewriter.notifyMatchFailure(op, "cannot infer scale encoding");
    rewriter.replaceOp(op, newOp.getOutput());
    return success();
  }
};

struct ScaledDowncastFp4Pattern
    : public OpConversionPattern<triton::amdgpu::ScaledDowncastFp4Op> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(triton::amdgpu::ScaledDowncastFp4Op op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    int axis = op.getAxis();
    // 8 values pack into the 4 bytes of one conversion.
    Value input = convertToConsecutiveAlongAxis(
        rewriter, *getTypeConverter(), adaptor.getInput(), axis, 8);
    if (!input)
      return rewriter.notifyMatchFailure(op, "axis holds < 8 values");
    auto resultTy = inferFpToFp4ResultType(
        cast<RankedTensorType>(input.getType()), axis, op.getLoc());
    if (failed(resultTy))
      return rewriter.notifyMatchFailure(op, "cannot infer result encoding");
    auto newOp = triton::amdgpu::ScaledDowncastFp4Op::create(
        rewriter, op.getLoc(), *resultTy, input, adaptor.getScale(), axis);
    if (failed(setScaledFp4ScaleLayout(rewriter, newOp, adaptor.getScale())))
      return rewriter.notifyMatchFailure(op, "cannot infer scale encoding");
    rewriter.replaceOp(op, newOp.getOutput());
    return success();
  }
};

// TLX patterns
// NOTE: Because Proton's inputs are scalars and not tensors this conversion
// isn't strictly necessary however you could envision a case where we pass in
// tensors in for Triton object specific tracing operations in which case we
// would need to fill in the OpConversionPattern
void populateTLXPatterns(TritonGPUTypeConverter &typeConverter,
                         RewritePatternSet &patterns,
                         TritonGPUConversionTarget &target) {
  MLIRContext *context = patterns.getContext();
  target.addDynamicallyLegalOp<triton::amdgpu::AssumeUniformOp>(
      [&typeConverter](triton::amdgpu::AssumeUniformOp op) {
        return typeConverter.isLegal(op.getOperation());
      });
  patterns.add<GenericOpPattern<triton::gpu::WarpVoteOp>>(typeConverter,
                                                          context);
  patterns.add<GenericOpPattern<triton::tlx::RequireLayoutOp>>(typeConverter, context);
  patterns.add<GenericOpPattern<triton::tlx::ReleaseLayoutOp>>(typeConverter,
                                                           context);
  patterns.add<GenericOpPattern<triton::tlx::DumpLayoutOp>>(typeConverter,
                                                            context);
  // AMD buffer ops emitted by TLX at TTIR level need encoding added
  patterns.add<GenericOpPattern<triton::amdgpu::BufferLoadOp>>(typeConverter,
                                                               context);
  patterns.add<GenericOpPattern<triton::amdgpu::BufferStoreOp>>(typeConverter,
                                                                context);
  patterns.add<GenericOpPattern<triton::amdgpu::BufferLoadToLocalOp>>(
      typeConverter, context);
  patterns.add<GenericOpPattern<triton::amdgpu::AssumeUniformOp>>(typeConverter,
                                                                  context);
  target.addDynamicallyLegalOp<triton::amdgpu::PackedDot2Op>(
      [&typeConverter](triton::amdgpu::PackedDot2Op op) {
        return typeConverter.isLegal(op.getOperation());
      });
  patterns.add<GenericOpPattern<triton::amdgpu::PackedDot2Op>>(
      typeConverter, context);
  target.addDynamicallyLegalOp<triton::amdgpu::ScaledDowncastFp8Op>(
      [&typeConverter](triton::amdgpu::ScaledDowncastFp8Op op) {
        return typeConverter.isLegal(op.getOperation());
      });
  patterns.add<GenericOpPattern<triton::amdgpu::ScaledDowncastFp8Op>>(
      typeConverter, context);
  target.addDynamicallyLegalOp<triton::amdgpu::ScaledUpcastFp4Op,
                               triton::amdgpu::ScaledDowncastFp4Op>(
      [&typeConverter](Operation *op) { return typeConverter.isLegal(op); });
  patterns.add<ScaledUpcastFp4Pattern, ScaledDowncastFp4Pattern>(typeConverter,
                                                                 context);
  patterns.add<GenericOpPattern<triton::amdgpu::RematerializedRangeOp>>(
      typeConverter, context);
  patterns.add<GenericOpPattern<triton::amdgpu::RegisterClassAnchorOp>>(
      typeConverter, context);
}

//
// SCF patterns
//
// This is borrowed from ConvertForOpTypes in
//    SCF/Transforms/StructuralTypeConversions.cpp
struct SCFForPattern : public OpConversionPattern<scf::ForOp> {
  using OpConversionPattern::OpConversionPattern;
  // Ref: ConvertForOpTypes
  LogicalResult
  matchAndRewrite(scf::ForOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto newOp =
        cast<scf::ForOp>(rewriter.cloneWithoutRegions(*op.getOperation()));
    rewriter.inlineRegionBefore(op.getRegion(), newOp.getRegion(),
                                newOp.getRegion().end());

    // Now, update all the types.

    // Convert the types of block arguments within the given region. This
    // replaces each block with a new block containing the updated signature.
    // The entry block may have a special conversion if `entryConversion` is
    // provided. On success, the new entry block to the region is returned for
    // convenience. Otherwise, failure is returned.
    if (failed(rewriter.convertRegionTypes(&newOp.getRegion(),
                                           *getTypeConverter()))) {
      return rewriter.notifyMatchFailure(op, "could not convert body types");
    }
    // Change the clone to use the updated operands. We could have cloned with
    // a IRMapping, but this seems a bit more direct.
    newOp->setOperands(adaptor.getOperands());
    // Update the result types to the new converted types.
    SmallVector<Type> newResultTypes;
    for (Type type : op.getResultTypes()) {
      Type newType = typeConverter->convertType(type);
      if (!newType)
        return rewriter.notifyMatchFailure(op, "not a 1:1 type conversion");
      newResultTypes.push_back(newType);
    }
    for (auto t : llvm::zip(newOp.getResults(), newResultTypes))
      std::get<0>(t).setType(std::get<1>(t));

    rewriter.replaceOp(op, newOp.getResults());

    return success();
  }
};

// This is borrowed from ConvertFIfOpTypes in
//    SCF/Transforms/StructuralTypeConversions.cpp
class SCFIfPattern : public OpConversionPattern<scf::IfOp> {
public:
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(scf::IfOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    // TODO: Generalize this to any type conversion, not just 1:1.
    //
    // We need to implement something more sophisticated here that tracks which
    // types convert to which other types and does the appropriate
    // materialization logic.
    // For example, it's possible that one result type converts to 0 types and
    // another to 2 types, so newResultTypes would at least be the right size to
    // not crash in the llvm::zip call below, but then we would set the the
    // wrong type on the SSA values! These edge cases are also why we cannot
    // safely use the TypeConverter::convertTypes helper here.
    SmallVector<Type> newResultTypes;
    for (auto type : op.getResultTypes()) {
      Type newType = typeConverter->convertType(type);
      if (!newType)
        return rewriter.notifyMatchFailure(op, "not a 1:1 type conversion");
      newResultTypes.push_back(newType);
    }

    // See comments in the ForOp pattern for why we clone without regions and
    // then inline.
    scf::IfOp newOp =
        cast<scf::IfOp>(rewriter.cloneWithoutRegions(*op.getOperation()));
    rewriter.inlineRegionBefore(op.getThenRegion(), newOp.getThenRegion(),
                                newOp.getThenRegion().end());
    rewriter.inlineRegionBefore(op.getElseRegion(), newOp.getElseRegion(),
                                newOp.getElseRegion().end());

    // Update the operands and types.
    newOp->setOperands(adaptor.getOperands());
    for (auto t : llvm::zip(newOp.getResults(), newResultTypes))
      std::get<0>(t).setType(std::get<1>(t));
    rewriter.replaceOp(op, newOp.getResults());
    return success();
  }
};

// This is borrowed from ConvertFIfOpTypes in
//    SCF/Transforms/StructuralTypeConversions.cpp
class SCFWhilePattern : public OpConversionPattern<scf::WhileOp> {
public:
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(scf::WhileOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto *converter = getTypeConverter();
    assert(converter);
    SmallVector<Type> newResultTypes;
    if (failed(converter->convertTypes(op.getResultTypes(), newResultTypes)))
      return failure();

    auto newOp = scf::WhileOp::create(rewriter, op.getLoc(), newResultTypes,
                                      adaptor.getOperands());
    for (auto i : {0u, 1u}) {
      auto &dstRegion = newOp.getRegion(i);
      rewriter.inlineRegionBefore(op.getRegion(i), dstRegion, dstRegion.end());
      if (failed(rewriter.convertRegionTypes(&dstRegion, *converter)))
        return rewriter.notifyMatchFailure(op, "could not convert body types");
    }
    rewriter.replaceOp(op, newOp.getResults());
    return success();
  }
};

class SCFConditionPattern : public OpConversionPattern<scf::ConditionOp> {
public:
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(scf::ConditionOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    rewriter.modifyOpInPlace(op,
                             [&]() { op->setOperands(adaptor.getOperands()); });
    return success();
  }
};

void populateSCFPatterns(TritonGPUTypeConverter &typeConverter,
                         RewritePatternSet &patterns) {
  MLIRContext *context = patterns.getContext();
  patterns.add<GenericOpPattern<scf::YieldOp>, SCFForPattern, SCFIfPattern,
               SCFWhilePattern, SCFConditionPattern>(typeConverter, context);
}

// CF

class CFBranchPattern : public OpConversionPattern<cf::BranchOp> {
public:
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(cf::BranchOp op, cf::BranchOp::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto converter = getTypeConverter();
    auto newOp = rewriter.replaceOpWithNewOp<cf::BranchOp>(
        op, op.getSuccessor(), adaptor.getOperands());
    if (failed(rewriter.convertRegionTypes(newOp.getSuccessor()->getParent(),
                                           *converter)))
      return failure();
    return success();
  }
};

class CFCondBranchPattern : public OpConversionPattern<cf::CondBranchOp> {
public:
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(cf::CondBranchOp op, cf::CondBranchOp::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto converter = getTypeConverter();
    auto newOp = rewriter.replaceOpWithNewOp<cf::CondBranchOp>(
        op, adaptor.getCondition(), op.getTrueDest(),
        adaptor.getTrueDestOperands(), op.getFalseDest(),
        adaptor.getFalseDestOperands());
    addNamedAttrs(newOp, adaptor.getAttributes());

    if (failed(rewriter.convertRegionTypes(newOp.getTrueDest()->getParent(),
                                           *converter)))
      return failure();
    if (failed(rewriter.convertRegionTypes(newOp.getFalseDest()->getParent(),
                                           *converter)))
      return failure();
    return success();
  }
};

void populateCFPatterns(TritonGPUTypeConverter &typeConverter,
                        RewritePatternSet &patterns) {
  MLIRContext *context = patterns.getContext();
  patterns.add<CFCondBranchPattern, CFBranchPattern>(typeConverter, context);
}

// Take the body of a partition into a new `tt.func`. We can use this to run a
// full compiler pipeline on the partition.
static OwningOpRef<ModuleOp> takeIntoFunction(Region *partition, int numWarps) {
  // Forward the module attributes (target, number of threads per warp, etc.)
  // onto the container module.
  auto wsOp = partition->getParentOfType<WarpSpecializeOp>();
  ModuleOp mod = wsOp->getParentOfType<ModuleOp>();
  OwningOpRef<ModuleOp> container = ModuleOp::create(mod.getLoc());
  Block *containerBlock = container->getBody();

  auto b = OpBuilder::atBlockBegin(containerBlock);
  FunctionType funcType = b.getFunctionType(partition->getArgumentTypes(), {});
  auto containerFunc = FuncOp::create(b, mod.getLoc(), "container", funcType);
  containerFunc.getBody().takeBody(*partition);
  container.get()->setAttrs(mod->getAttrs());
  container.get()->setAttr(AttrNumWarpsName, b.getI32IntegerAttr(numWarps));

  // Replace `ttg.warp_return` with `tt.return` to make the IR valid.
  containerFunc.walk([&](WarpReturnOp op) {
    b.setInsertionPoint(op);
    ReturnOp::create(b, op.getLoc());
    op.erase();
  });

  // This should make valid IR.
  if (failed(mlir::verify(*container)))
    llvm::report_fatal_error("expected partition region to make valid IR");
  return container;
}

// Take the partition body out of the container module and function.
static void extractPartitionBody(OwningOpRef<ModuleOp> container,
                                 Region *partition) {
  auto containerFunc = cast<FuncOp>(container->lookupSymbol("container"));

  // Rewrite the returns.
  containerFunc.walk([](ReturnOp op) {
    OpBuilder b(op);
    WarpReturnOp::create(b, op.getLoc());
    op.erase();
  });

  partition->takeBody(containerFunc.getBody());
}

class ConvertTritonToTritonGPU
    : public triton::impl::ConvertTritonToTritonGPUBase<
          ConvertTritonToTritonGPU> {
public:
  using ConvertTritonToTritonGPUBase::ConvertTritonToTritonGPUBase;

  void runOnModule(ModuleOp op, TritonGPUTypeConverter &typeConverter) {
    MLIRContext *context = op->getContext();
    TritonGPUConversionTarget target(*context, typeConverter);
    // rewrite patterns
    RewritePatternSet patterns(context);
    // add rules
    populateArithPatternsAndLegality(typeConverter, patterns, target);
    populateMathPatternsAndLegality(typeConverter, patterns, target);
    FuncArgRenamer renamer;
    populateFunctionTypeConversions(typeConverter, renamer, patterns);
    populateTritonPatterns(typeConverter, patterns, numCTAs);
    populateTLXPatterns(typeConverter, patterns, target);
    // TODO: can we use
    //    mlir::scf::populateSCFStructurealTypeConversionsAndLegality(...) here?
    populateSCFPatterns(typeConverter, patterns);
    populateCFPatterns(typeConverter, patterns);
    patterns.insert<GenericOpPattern<ub::PoisonOp>>(typeConverter, context);

    ConversionConfig config;
    config.allowPatternRollback = false;
    if (failed(
            applyPartialConversion(op, target, std::move(patterns), config)))
      return signalPassFailure();
  }

  void runOnOperation() override {
    if (target.getValue().empty()) {
      mlir::emitError(
          getOperation().getLoc(),
          "'convert-triton-to-tritongpu' requires 'target' option to be set");
      return signalPassFailure();
    }

    MLIRContext *context = &getContext();
    ModuleOp mod = getOperation();
    Builder b(context);
    mod->setAttr(AttrNumWarpsName, b.getI32IntegerAttr(numWarps));
    mod->setAttr(AttrNumThreadsPerWarp, b.getI32IntegerAttr(threadsPerWarp));
    mod->setAttr(AttrNumCTAsName, b.getI32IntegerAttr(numCTAs));
    mod->setAttr(AttrTargetName, b.getStringAttr(this->target.getValue()));

    // Convert Warp specialized partition regions first as they may require different
    // number of warps from the rest of the module.
    mod.walk([&](WarpSpecializePartitionsOp wsPartitionsOp) {
      for (Region &region : wsPartitionsOp->getRegions()) {
        auto &firstBlock = region.getBlocks().front();
        // Determine the number of warps for this region, falling back to the default if unspecified.
        unsigned regionNumWarps =
            triton::gpu::maybeLookupNumWarps(&firstBlock).value_or(numWarps);

            // Lift the region into a function so it can be converted independently.
        OwningOpRef<ModuleOp> container =
            takeIntoFunction(&region, regionNumWarps);

            // Create a type converter configured for this region.
        TritonGPUTypeConverter typeConverter(
            context, regionNumWarps, threadsPerWarp, numCTAs, enableSourceRemat);

        // Run Triton->TritonGPU conversion on the lifted module.
        runOnModule(*container, typeConverter);

        // Replace the original region with the transformed result.
        extractPartitionBody(std::move(container), &region);
      }
    });

    // Module type converter
    TritonGPUTypeConverter typeConverter(context, numWarps, threadsPerWarp,
      numCTAs, enableSourceRemat);
    runOnModule(mod, typeConverter);
  }
};

} // namespace
