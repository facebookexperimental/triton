#include "mlir/IR/DialectImplementation.h"
#include "mlir/IR/OpImplementation.h"
#include "triton/Dialect/Triton/IR/Interfaces.h"
#include "triton/Dialect/TritonGPU/IR/LinearLayoutConversions.h"
#include "triton/Tools/Sys/GetEnv.h"
#include "llvm/ADT/TypeSwitch.h"
#include <numeric>

// clang-format off
#include "IR/Dialect.h"
#include "IR/Dialect.cpp.inc"
#include "IR/TLXLayoutInterface.cpp.inc"
#include "IR/TLXTypesEnums.cpp.inc"
// clang-format on

using namespace mlir;
using namespace mlir::triton::tlx;
namespace ttg = mlir::triton::gpu;

namespace {
ModuleOp getModuleOp(Operation *op) {
  auto module = dyn_cast<ModuleOp>(op);
  if (!module) {
    module = op->getParentOfType<ModuleOp>();
  }
  return module;
}

const triton::DialectInferLayoutInterface *
getInferLayoutInterfaceFor(Attribute layout) {
  if (!layout)
    return nullptr;
  return dyn_cast<triton::DialectInferLayoutInterface>(&layout.getDialect());
}

// Strip all TLX layout wrappers (no-verify and user-pinned, in any nesting such
// as #tlx.user_layout<#tlx.no_verify_layout<...>>) to reach the concrete
// encoding, whose dialect provides the real layout-inference interface. Without
// this a wrapped layout (a TLX-dialect attribute) would resolve its delegate
// back to this same TLX interface and recurse forever (stack overflow).
//
// Migrated from a hand-rolled unwrapUserLayout(unwrapNoVerifyLayout(...)) loop
// to the TLXLayoutAttrInterface-based getEffectiveEncoding, so any attribute
// that advertises itself as a TLX layout wrapper is peeled automatically
// without enumerating the concrete wrapper attrs here.
static Attribute unwrapTlxLayoutWrappers(Attribute layout) {
  return mlir::triton::tlx::getEffectiveEncoding(layout);
}

LogicalResult delegateInferredLayout(
    Attribute srcLayout, Attribute &resultLayout, bool preserveUserPin,
    function_ref<LogicalResult(const triton::DialectInferLayoutInterface *,
                               Attribute, Attribute &)>
        infer) {
  Attribute unwrappedSrcLayout = unwrapTlxLayoutWrappers(srcLayout);
  const triton::DialectInferLayoutInterface *delegate =
      getInferLayoutInterfaceFor(unwrappedSrcLayout);
  if (!delegate)
    return failure();

  Attribute unwrappedResultLayout;
  if (failed(infer(delegate, unwrappedSrcLayout, unwrappedResultLayout)))
    return failure();
  // Re-apply only the wrappers that describe the result. Shape-changing view
  // ops derive a new layout from the pinned source; that derived layout is not
  // itself a second hard user constraint. Keeping user_layout on both sides of
  // an explicit require_layout would create two competing anchors and allow a
  // trivial view conversion to discard the requested destination layout.
  // Same-shape operations may opt into carrying the pin itself.
  Attribute afterNoVerify = unwrapNoVerifyLayout(srcLayout);
  bool hadUserLayout = unwrapUserLayout(afterNoVerify) != afterNoVerify;
  // no_verify may be the top wrapper (TMEM pin: no_verify<user_layout<L>>) or
  // nested under user_layout (SMEM pin: user_layout<no_verify<L>>); check both
  // so the deferred placeholder is not silently downgraded to a plain anchor.
  bool hadNoVerify = hasNoVerifyLayout(srcLayout) ||
                     hasNoVerifyLayout(unwrapUserLayout(srcLayout));
  if (preserveUserPin && hadUserLayout)
    unwrappedResultLayout = wrapUserLayout(unwrappedResultLayout);
  if (hadNoVerify)
    unwrappedResultLayout = wrapNoVerifyLayout(unwrappedResultLayout);
  resultLayout = unwrappedResultLayout;
  return success();
}

struct TLXInferLayoutInterface : public triton::DialectInferLayoutInterface {
  using DialectInferLayoutInterface::DialectInferLayoutInterface;

  LogicalResult
  inferTransOpEncoding(Attribute operandEncoding, ArrayRef<int64_t> shape,
                       ArrayRef<int32_t> order, Attribute &resultEncoding,
                       std::optional<Location> loc) const override {
    return delegateInferredLayout(
        operandEncoding, resultEncoding, /*preserveUserPin=*/false,
        [&](const triton::DialectInferLayoutInterface *delegate, Attribute enc,
            Attribute &result) {
          return delegate->inferTransOpEncoding(enc, shape, order, result, loc);
        });
  }

  // reduce/expand_dims produce or consume a `slice` encoding whose parent is
  // the full-tensor encoding. The TLX wrapper must stay on the slice's *parent*
  // (standard inference: slice<parent=user_layout<L>>) so the result is
  // structurally stable across resolve-placeholder-layouts (which strips
  // no_verify) and matches the op's own inference on both sides.
  //
  // When the operand carries a deferred no_verify pin, keep it on the slice
  // parent so repeated inference produces the same canonical encoding. The
  // tensor-layout verifier recursively detects the nested placeholder and
  // defers verification until resolve-placeholder-layouts.
  template <typename InferFn>
  LogicalResult inferSliceLike(Attribute operandEncoding,
                               Attribute &resultEncoding, InferFn infer,
                               bool isExpandDims = false) const {
    // Strip #tlx.no_verify_layout at *every* nesting level (top, under a
    // user_layout wrapper, or inside a ttg encoding's parent), keeping
    // user_layout / concrete encodings intact. This yields the "anchor" the
    // standard inference runs on (so user_layout stays on the slice's parent),
    // and tells us whether the operand carried the deferred pin at all.
    mlir::AttrTypeReplacer stripper;
    stripper.addReplacement(
        [](NoVerifyLayoutAttr w) -> Attribute { return w.getLayout(); });
    Attribute anchor = stripper.replace(operandEncoding);
    bool deferred = anchor != operandEncoding;
    const triton::DialectInferLayoutInterface *delegate =
        getInferLayoutInterfaceFor(unwrapTlxLayoutWrappers(anchor));
    if (!delegate)
      return failure();
    // A hard pin on a rank-reduced value is represented as
    // user_layout<slice<parent>>.  The TritonGPU expand-dims inference expects
    // SliceEncodingAttr itself at the top level, so pass the effective slice
    // rather than its TLX wrapper.  For reduction inputs, retain `anchor` so a
    // user_layout wrapper is preserved on the newly-created slice parent.
    Attribute inferOperand = anchor;
    Attribute effectiveAnchor = unwrapTlxLayoutWrappers(anchor);
    if (isa<triton::gpu::SliceEncodingAttr>(effectiveAnchor))
      inferOperand = effectiveAnchor;
    // A hard pin on a rank-reduced value may also be a plain linear layout
    // (e.g. a replicated 1-D layout); expand_dims inserts the unit dimension
    // into it directly, so pass the effective layout as well.
    if (isExpandDims &&
        isa<triton::gpu::LinearEncodingAttr,
            triton::gpu::GenericLinearEncodingAttr>(effectiveAnchor))
      inferOperand = effectiveAnchor;
    Attribute result;
    if (failed(infer(delegate, inferOperand, result)))
      return failure();
    if (!deferred) {
      resultEncoding = result;
      return success();
    }

    // Reduce returns a slice whose parent is the full-rank operand encoding, so
    // keep no_verify on that parent. Expand-dims returns the parent itself.
    if (auto slice = dyn_cast<triton::gpu::SliceEncodingAttr>(result)) {
      auto parent = cast<triton::gpu::DistributedEncodingTrait>(
          wrapNoVerifyLayout(slice.getParent()));
      auto deferredSlice = triton::gpu::SliceEncodingAttr::get(
          result.getContext(), slice.getDim(), parent);
      // Keep the slice parent deferred. The recursive placeholder query
      // already defers verification of the result, while leaving the slice at
      // the top level preserves the encoding shape inferred when the op was
      // built and avoids no_verify<slice<no_verify<...>>> on re-inference.
      resultEncoding = deferredSlice;
    } else {
      resultEncoding = wrapNoVerifyLayout(result);
    }
    return success();
  }

  LogicalResult
  inferReduceOpEncoding(Attribute operandEncoding, unsigned axis,
                        Attribute &resultEncoding,
                        std::optional<Location> loc) const override {
    return inferSliceLike(
        operandEncoding, resultEncoding,
        [&](const triton::DialectInferLayoutInterface *delegate, Attribute enc,
            Attribute &result) {
          return delegate->inferReduceOpEncoding(enc, axis, result, loc);
        });
  }

  LogicalResult
  inferExpandDimsOpEncoding(Attribute operandEncoding, unsigned axis,
                            Attribute &resultEncoding,
                            std::optional<Location> loc) const override {
    return inferSliceLike(
        operandEncoding, resultEncoding,
        [&](const triton::DialectInferLayoutInterface *delegate, Attribute enc,
            Attribute &result) {
          return delegate->inferExpandDimsOpEncoding(enc, axis, result, loc);
        },
        /*isExpandDims=*/true);
  }

  // Upstream #11759 relaxed broadcast layouts: the result may differ from the
  // source when no data moves between threads/registers (projection
  // equality). Strip TLX wrappers on both sides so wrapper asymmetry alone
  // never rejects an otherwise valid pair, then defer to the underlying
  // source encoding's dialect check to preserve the upstream intent exactly.
  // Pairs with no concrete source dialect (or a TLX-owned inner encoding)
  // cannot delegate without recursing here, so they keep strict equality.
  LogicalResult
  verifyBroadcastOpEncoding(RankedTensorType srcType,
                            RankedTensorType dstType) const override {
    Attribute srcEnc = getEffectiveEncoding(srcType.getEncoding());
    Attribute dstEnc = getEffectiveEncoding(dstType.getEncoding());
    const triton::DialectInferLayoutInterface *delegate =
        getInferLayoutInterfaceFor(srcEnc);
    if (!delegate || delegate == this)
      return success(srcType.getEncoding() == dstType.getEncoding());
    return delegate->verifyBroadcastOpEncoding(
        RankedTensorType::get(srcType.getShape(), srcType.getElementType(),
                              srcEnc),
        RankedTensorType::get(dstType.getShape(), dstType.getElementType(),
                              dstEnc));
  }

  LogicalResult inferDotOpEncoding(Attribute operandEncoding, unsigned opIdx,
                                   Attribute retEncoding,
                                   std::optional<Location> loc) const override {
    Attribute unwrappedRetEncoding = unwrapTlxLayoutWrappers(retEncoding);
    const triton::DialectInferLayoutInterface *delegate =
        getInferLayoutInterfaceFor(unwrappedRetEncoding);
    if (!delegate)
      return failure();
    return delegate->inferDotOpEncoding(
        unwrapTlxLayoutWrappers(operandEncoding), opIdx, unwrappedRetEncoding,
        loc);
  }

  LogicalResult
  inferReshapeOpEncoding(ArrayRef<int64_t> srcShape, Attribute srcEnc,
                         ArrayRef<int64_t> dstShape, Attribute &dstEnc,
                         std::optional<Location> loc) const override {
    return delegateInferredLayout(
        srcEnc, dstEnc, /*preserveUserPin=*/false,
        [&](const triton::DialectInferLayoutInterface *delegate, Attribute enc,
            Attribute &result) {
          return delegate->inferReshapeOpEncoding(srcShape, enc, dstShape,
                                                  result, loc);
        });
  }

  LogicalResult verifyLayoutsAreEqual(ArrayRef<int64_t> shape,
                                      Attribute expected, Attribute got,
                                      std::optional<Location> loc,
                                      bool ignoreRegBroadcast) const override {
    if (hasNoVerifyLayout(expected) || hasNoVerifyLayout(got))
      return success();

    Attribute unwrappedExpected = unwrapTlxLayoutWrappers(expected);
    Attribute unwrappedGot = unwrapTlxLayoutWrappers(got);
    const triton::DialectInferLayoutInterface *delegate =
        getInferLayoutInterfaceFor(unwrappedExpected);
    if (!delegate)
      return failure();
    return delegate->verifyLayoutsAreEqual(
        shape, unwrappedExpected, unwrappedGot, loc, ignoreRegBroadcast);
  }

  LogicalResult
  inferDefaultJoinOpEncoding(Attribute srcEnc, Attribute &dstEnc,
                             ArrayRef<int64_t> shape,
                             std::optional<Location> loc) const override {
    return delegateInferredLayout(
        srcEnc, dstEnc, /*preserveUserPin=*/false,
        [&](const triton::DialectInferLayoutInterface *delegate, Attribute enc,
            Attribute &result) {
          return delegate->inferDefaultJoinOpEncoding(enc, result, shape, loc);
        });
  }

  LogicalResult
  inferSplitOpEncoding(Attribute srcEnc, Attribute &dstEnc,
                       ArrayRef<int64_t> shape,
                       std::optional<Location> loc) const override {
    return delegateInferredLayout(
        srcEnc, dstEnc, /*preserveUserPin=*/false,
        [&](const triton::DialectInferLayoutInterface *delegate, Attribute enc,
            Attribute &result) {
          return delegate->inferSplitOpEncoding(enc, result, shape, loc);
        });
  }

  LogicalResult
  verifyDotOpEncodingCompatibility(Operation *op, Attribute operandEncodingA,
                                   Attribute operandEncodingB) const override {
    Attribute resultEncoding;
    if (op->getNumResults() == 1)
      if (auto resultType =
              dyn_cast<RankedTensorType>(op->getResult(0).getType()))
        resultEncoding = resultType.getEncoding();

    // no_verify denotes an intentionally incomplete frontend layout graph.
    // In particular, helper boundaries may temporarily leave one dot operand
    // unencoded while the accumulator/result already carries its pinned MFMA
    // placeholder. The resolve pass removes every no_verify wrapper before
    // final layout verification, so validating the partially resolved graph
    // here rejects states that are both legal and required by that pipeline.
    if (hasNoVerifyLayout(operandEncodingA) ||
        hasNoVerifyLayout(operandEncodingB) ||
        hasNoVerifyLayout(resultEncoding))
      return success();

    // Peel TLX layout wrappers and delegate to the concrete result dialect's
    // verifier, so a pinned dot operand (e.g. no_verify<user<dot_op>>) is
    // actually checked as its concrete dot_op -- mirroring inferDotOpEncoding
    // above -- instead of being blindly accepted. This keeps ttg core free of
    // any TLX-unwrap logic: when the dot result is a TLX wrapper the dispatch
    // lands here, we unwrap, and hand ttg the raw encodings it expects.
    Attribute a = unwrapTlxLayoutWrappers(operandEncodingA);
    Attribute b = unwrapTlxLayoutWrappers(operandEncodingB);
    Attribute ret = unwrapTlxLayoutWrappers(resultEncoding);
    const triton::DialectInferLayoutInterface *delegate =
        ret ? getInferLayoutInterfaceFor(ret) : nullptr;
    // No concrete result dialect yet (still fully wrapped) -> defer, matching
    // the no_verify contract (verification happens after placeholder resolve).
    if (!delegate)
      return success();
    return delegate->verifyDotOpEncodingCompatibility(op, a, b);
  }

  LogicalResult
  inferFp4ToFpOpEncoding(ArrayRef<int64_t> shape, int axis, Attribute inEnc,
                         Attribute &outEnc, bool fwdInference,
                         std::optional<Location> loc) const override {
    return delegateInferredLayout(
        inEnc, outEnc, /*preserveUserPin=*/true,
        [&](const triton::DialectInferLayoutInterface *delegate, Attribute enc,
            Attribute &result) {
          return delegate->inferFp4ToFpOpEncoding(shape, axis, enc, result,
                                                  fwdInference, loc);
        });
  }
};
} // namespace

void mlir::triton::tlx::TLXDialect::initialize() {
  addAttributes<
#define GET_ATTRDEF_LIST
#include "IR/TLXAttrDefs.cpp.inc"
      >();

  registerTypes();

  addOperations<
#define GET_OP_LIST
#include "IR/Ops.cpp.inc"
      >();
  addInterfaces<TritonInlinerInterface, TLXInferLayoutInterface>();
}

#define GET_ATTRDEF_CLASSES
#include "IR/TLXAttrDefs.cpp.inc"

LogicalResult mlir::triton::tlx::NoVerifyLayoutAttr::verify(
    function_ref<InFlightDiagnostic()> emitError, Attribute layout) {
  if (isa<NoVerifyLayoutAttr>(layout)) {
    return emitError() << "nested no-verify layouts are not supported";
  }
  if (!isa<ttg::DistributedEncodingTrait>(layout)) {
    return emitError()
           << "no-verify layout must wrap a distributed tensor layout";
  }
  if (triton::tools::isNpotAllowed() && !ttg::isRadix2Encoding(layout))
    return emitError() << "NPOT mixed-radix layout is not yet supported in a "
                          "TLX layout wrapper";
  return success();
}

SmallVector<unsigned>
mlir::triton::tlx::NoVerifyLayoutAttr::getRepOrder() const {
  return cast<ttg::DistributedEncodingTrait>(getLayout()).getRepOrder();
}

::mlir::triton::LinearLayout
mlir::triton::tlx::NoVerifyLayoutAttr::toLinearLayout(
    ArrayRef<int64_t> shape) const {
  return cast<ttg::DistributedEncodingTrait>(getLayout()).toLinearLayout(shape);
}

ttg::CGAEncodingAttr
mlir::triton::tlx::NoVerifyLayoutAttr::getCGALayout() const {
  return cast<ttg::LayoutEncodingTrait>(getLayout()).getCGALayout();
}

Attribute mlir::triton::tlx::wrapNoVerifyLayout(Attribute layout) {
  if (!layout || isa<NoVerifyLayoutAttr>(layout))
    return layout;
  if (!isa<ttg::DistributedEncodingTrait>(layout))
    return layout;
  // AMD MFMA ownership also needs deferral through helper inlining. The TLX
  // placeholder resolver removes the marker once the executing warp partition
  // provides the context for layout verification.
  if (auto mmaLayout = dyn_cast<ttg::NvidiaMmaEncodingAttr>(layout);
      mmaLayout && mmaLayout.isHopper())
    return layout;
  if (auto dotLayout = dyn_cast<ttg::DotOperandEncodingAttr>(layout)) {
    if (auto parentLayout =
            dyn_cast<ttg::NvidiaMmaEncodingAttr>(dotLayout.getParent());
        parentLayout && parentLayout.isHopper())
      return layout;
  }
  return NoVerifyLayoutAttr::get(layout.getContext(), layout);
}

Attribute mlir::triton::tlx::unwrapNoVerifyLayout(Attribute layout) {
  if (auto noVerify = dyn_cast_or_null<NoVerifyLayoutAttr>(layout))
    return noVerify.getLayout();
  return layout;
}

Attribute mlir::triton::tlx::getEffectiveEncoding(Attribute enc) {
  while (auto wrapper = dyn_cast_or_null<TLXLayoutAttrInterface>(enc))
    enc = wrapper.getUnderlyingLayout();
  return enc;
}

bool mlir::triton::tlx::isTLXLayoutWrapper(Attribute enc) {
  return enc && isa<TLXLayoutAttrInterface>(enc);
}

bool mlir::triton::tlx::hasNoVerifyLayout(Attribute layout) {
  if (!layout)
    return false;
  if (isa<NoVerifyLayoutAttr>(layout))
    return true;
  bool found = false;
  layout.walkImmediateSubElements(
      [&](Attribute sub) { found |= hasNoVerifyLayout(sub); }, [](Type) {});
  return found;
}

//-- UserLayoutAttr --

LogicalResult mlir::triton::tlx::UserLayoutAttr::verify(
    function_ref<InFlightDiagnostic()> emitError, Attribute layout) {
  if (isa<UserLayoutAttr>(layout))
    return emitError() << "nested user layouts are not supported";
  if (!isa<ttg::DistributedEncodingTrait>(layout) &&
      !isa<ttg::SharedEncodingTrait>(layout))
    return emitError()
           << "user layout must wrap a distributed or shared layout";
  if (triton::tools::isNpotAllowed() && !ttg::isRadix2Encoding(layout))
    return emitError() << "NPOT mixed-radix layout is not yet supported in a "
                          "TLX layout wrapper";
  return success();
}

SmallVector<unsigned> mlir::triton::tlx::UserLayoutAttr::getRepOrder() const {
  if (auto distributed = dyn_cast<ttg::DistributedEncodingTrait>(getLayout()))
    return distributed.getRepOrder();
  // Shared inner: getRepOrder is a distributed-only concept; fall back to a
  // natural (row-major) order over the rank so any generic caller stays
  // well-formed.
  unsigned rank = getCGALayout().getRank();
  SmallVector<unsigned> order(rank);
  std::iota(order.rbegin(), order.rend(), 0);
  return order;
}

::mlir::triton::LinearLayout mlir::triton::tlx::UserLayoutAttr::toLinearLayout(
    ArrayRef<int64_t> shape) const {
  // Dispatch on the concrete inner layout (works for both distributed and
  // shared encodings) rather than re-entering through this wrapper. Padded
  // shared layouts are intentionally excluded from ttg::toLinearLayout
  // because their holes require the padded-aware conversion.
  Attribute inner = getLayout();
  if (ttg::isPaddedEncoding(inner))
    return ttg::paddedLinearLayout(shape, inner);
  return ttg::toLinearLayout(shape, inner);
}

int32_t mlir::triton::tlx::UserLayoutAttr::getAlignment() const {
  if (auto shared = dyn_cast<ttg::SharedEncodingTrait>(getLayout()))
    return shared.getAlignment();
  return 16;
}

ttg::CGAEncodingAttr mlir::triton::tlx::UserLayoutAttr::getCGALayout() const {
  return cast<ttg::LayoutEncodingTrait>(getLayout()).getCGALayout();
}

Attribute mlir::triton::tlx::wrapUserLayout(Attribute layout) {
  if (!layout || isa<UserLayoutAttr>(layout))
    return layout;
  if (!isa<ttg::DistributedEncodingTrait>(layout) &&
      !isa<ttg::SharedEncodingTrait>(layout))
    return layout;
  return UserLayoutAttr::get(layout.getContext(), layout);
}

Attribute mlir::triton::tlx::unwrapUserLayout(Attribute layout) {
  if (auto userLayout = dyn_cast_or_null<UserLayoutAttr>(layout))
    return userLayout.getLayout();
  return layout;
}

bool mlir::triton::tlx::tlxEnablePairedMMA(Operation *op) {
  assert(op != nullptr && "expecting nonnull op for checking TLX 2cta mode");
  auto module = getModuleOp(op);
  assert(module != nullptr &&
         "expecting op nested in a module for checking TLX 2cta mode");
  auto attr = module->getAttrOfType<BoolAttr>(AttrTLXEnablePairedCTAMMAName);
  return attr != nullptr && attr.getValue();
}

bool mlir::triton::tlx::hasClusterSyncKernelInit(Operation *op) {
  assert(op != nullptr &&
         "expecting nonnull op for checking cluster sync kernel init");
  auto module = getModuleOp(op);
  assert(module != nullptr && "expecting op nested in a module for checking "
                              "cluster sync kernel init marker");
  auto attr = module->getAttrOfType<BoolAttr>(AttrClusterSyncKernelInitName);
  return attr != nullptr && attr.getValue();
}

void mlir::triton::tlx::setClusterSyncKernelInitOnMod(Operation *op,
                                                      bool value) {
  assert(op != nullptr &&
         "expecting nonnull op for setting cluster sync kernel init");
  auto module = getModuleOp(op);
  assert(module != nullptr && "expecting op nested in a module for setting "
                              "cluster sync kernel init marker");
  module->setAttr(AttrClusterSyncKernelInitName,
                  BoolAttr::get(module->getContext(), value));
}

bool mlir::triton::tlx::isClusterSyncBootstrap(Operation *op) {
  return op->hasAttrOfType<UnitAttr>(AttrClusterSyncBootstrapName);
}

void mlir::triton::tlx::setClusterSyncBootstrap(Operation *op) {
  op->setAttr(AttrClusterSyncBootstrapName, UnitAttr::get(op->getContext()));
}

bool mlir::triton::tlx::hasClusterSyncKernelCleanup(Operation *op) {
  assert(op != nullptr &&
         "expecting nonnull op for checking cluster sync kernel cleanup");
  auto module = getModuleOp(op);
  assert(module != nullptr && "expecting op nested in a module for checking "
                              "cluster sync kernel cleanup marker");
  auto attr = module->getAttrOfType<BoolAttr>(AttrClusterSyncKernelCleanupName);
  return attr != nullptr && attr.getValue();
}

void mlir::triton::tlx::setClusterSyncKernelCleanupOnMod(Operation *op,
                                                         bool value) {
  assert(op != nullptr &&
         "expecting nonnull op for setting cluster sync kernel cleanup");
  auto module = getModuleOp(op);
  assert(module != nullptr && "expecting op nested in a module for setting "
                              "cluster sync kernel cleanup marker");
  module->setAttr(AttrClusterSyncKernelCleanupName,
                  BoolAttr::get(module->getContext(), value));
}

bool mlir::triton::tlx::hasUserPostWsSync(Operation *op) {
  assert(op != nullptr &&
         "expecting nonnull op for checking user post-WS sync");
  auto module = getModuleOp(op);
  assert(module != nullptr && "expecting op nested in a module for checking "
                              "user post-WS sync marker");
  auto attr = module->getAttrOfType<BoolAttr>(AttrUserPostWsSyncName);
  return attr != nullptr && attr.getValue();
}

void mlir::triton::tlx::setUserPostWsSyncOnMod(Operation *op, bool value) {
  assert(op != nullptr && "expecting nonnull op for setting user post-WS sync");
  auto module = getModuleOp(op);
  assert(module != nullptr && "expecting op nested in a module for setting "
                              "user post-WS sync marker");
  module->setAttr(AttrUserPostWsSyncName,
                  BoolAttr::get(module->getContext(), value));
}
