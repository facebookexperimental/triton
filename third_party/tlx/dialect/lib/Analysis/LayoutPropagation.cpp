#include "IR/Dialect.h"
#include "mlir/Analysis/DataFlow/SparseAnalysis.h"
#include "mlir/Analysis/DataFlowFramework.h"
#include "mlir/Dialect/LLVMIR/LLVMTypes.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/Support/LLVM.h"
#include "triton/Dialect/Triton/IR/Utility.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/LinearLayoutConversions.h"
#include "triton/Dialect/TritonGPU/Transforms/Utility.h"
#include "triton/Dialect/TritonNvidiaGPU/IR/Dialect.h"
#include "triton/Tools/LayoutUtils.h"
#include "triton/Tools/LinearLayout.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/raw_ostream.h"

#include "tlx/dialect/include/Analysis/LayoutPropagation.h"

#define DEBUG_TYPE "tlx-layout-propagation"
#define DBGS() (llvm::dbgs() << "[" DEBUG_TYPE "]: ")
#define LDBG(X) LLVM_DEBUG(DBGS() << X << "\n")

using namespace mlir;
using namespace mlir::dataflow;
namespace ttg = ::mlir::triton::gpu;
namespace ttng = ::mlir::triton::nvidia_gpu;

namespace mlir::triton::tlx {

// Reuse memdesc_trans's own inference so TLX propagation stays in sync with
// the verifier, including subslices.
static FailureOr<Attribute> inferTransEncoding(Attribute encoding,
                                               ttg::MemDescType type,
                                               ArrayRef<int32_t> order,
                                               Location loc) {
  Dialect &dialect = encoding.getDialect();
  auto inferLayoutInterface =
      cast<::mlir::triton::DialectInferLayoutInterface>(&dialect);
  Attribute resultEncoding;
  auto shape = ttg::getMemDescLayoutShape(type, encoding, order.size());
  if (failed(inferLayoutInterface->inferTransOpEncoding(encoding, shape, order,
                                                        resultEncoding, loc)))
    return failure();
  return resultEncoding;
}

static SmallVector<int32_t> invertPermutation(ArrayRef<int32_t> order) {
  SmallVector<int32_t> inverse(order.size());
  for (auto [i, dim] : llvm::enumerate(order))
    inverse[dim] = i;
  return inverse;
}

FailureOr<Attribute> getViewSourceLayout(Operation *viewOp,
                                         Attribute resultLayout) {
  if (auto memDescTransOp = dyn_cast<ttg::MemDescTransOp>(viewOp)) {
    if (auto mmaEncoding =
            dyn_cast<ttg::NVMMASharedEncodingAttr>(resultLayout)) {
      SmallVector<unsigned, 4> newOrder;
      llvm::transform(memDescTransOp.getOrder(), std::back_inserter(newOrder),
                      [](int32_t x) { return static_cast<unsigned>(x); });
      return Attribute(ttg::NVMMASharedEncodingAttr::get(
          mmaEncoding.getContext(),
          memDescTransOp.getSrc().getType().getShape(), newOrder,
          mmaEncoding.getCGALayout(),
          memDescTransOp.getSrc().getType().getElementType(),
          mmaEncoding.getPadding()));
    }
    // Other shared encodings (e.g. SwizzledShared, PaddedShared) fall back on
    // the dialect's transpose inference to push a result-side requirement back
    // to the source memdesc via the inverse permutation.
    auto resultType = cast<ttg::MemDescType>(memDescTransOp.getType());
    auto inverseOrder = invertPermutation(memDescTransOp.getOrder());
    return inferTransEncoding(resultLayout, resultType, inverseOrder,
                              viewOp->getLoc());
  }

  if (auto memDescReshapeOp = dyn_cast<ttg::MemDescReshapeOp>(viewOp)) {
    auto srcType = cast<ttg::MemDescType>(memDescReshapeOp.getSrc().getType());
    auto resultType = cast<ttg::MemDescType>(memDescReshapeOp.getType());
    auto resultTypeWithLayout = ttg::MemDescType::get(
        resultType.getShape(), resultType.getElementType(), resultLayout,
        resultType.getMemorySpace(), resultType.getMutableMemory(),
        resultType.getAllocShape());
    ttg::MemDescType inferredSrcType;
    if (failed(ttg::MemDescReshapeOp::inferReturnTypes(
            viewOp->getContext(), viewOp->getLoc(), resultTypeWithLayout,
            srcType.getShape(), inferredSrcType)))
      return failure();
    return inferredSrcType.getEncoding();
  }

  return resultLayout;
}

//===----------------------------------------------------------------------===//
// LayoutEncoding
//===----------------------------------------------------------------------===//
void LayoutEncoding::print(raw_ostream &os) const {
  if (isUninitialized()) {
    os << "<UNINITIALIZED>";
    return;
  }
  if (isUnknown()) {
    os << "<UNKNOWN>";
    return;
  }
  return getLayoutEncoding().print(os);
}

LayoutEncoding LayoutEncoding::join(const LayoutEncoding &lhs,
                                    const LayoutEncoding &rhs) {
  // Forward merges should stay conservative: distinct concrete layouts widen to
  // unknown instead of asserting so region joins can fall back cleanly.
  if (lhs.isUnknown() || rhs.isUnknown())
    return LayoutEncoding::getUnknownLayout();
  if (lhs.isUninitialized())
    return rhs;
  if (rhs.isUninitialized())
    return lhs;
  if (lhs == rhs)
    return lhs;
  return LayoutEncoding::getUnknownLayout();
}

LayoutEncoding LayoutEncoding::meet(const LayoutEncoding &lhs,
                                    const LayoutEncoding &rhs) {
  if (lhs.isUnknown() || rhs.isUnknown())
    return LayoutEncoding::getUnknownLayout();
  if (lhs.isUninitialized())
    return rhs;
  if (rhs.isUninitialized())
    return lhs;
  if (lhs == rhs)
    return lhs;
  LDBG("Conflicting memdesc layouts " << lhs << " vs " << rhs
                                      << "; widening to unknown");
  return LayoutEncoding::getUnknownLayout();
}

//===----------------------------------------------------------------------===//
// LayoutBackwardPropagation
//===----------------------------------------------------------------------===//

LogicalResult LayoutBackwardPropagation::visitRegionInReverse(Operation *op) {
  for (Region &region : llvm::reverse(op->getRegions())) {
    for (Block &block : llvm::reverse(region)) {
      for (Operation &nestedOp : llvm::reverse(block)) {
        SmallVector<LayoutEncodingLattice *> operands;
        for (auto operand : nestedOp.getOperands())
          operands.push_back(getLatticeElement(operand));
        SmallVector<const LayoutEncodingLattice *> results;
        for (const Value result : nestedOp.getResults())
          results.push_back(getLatticeElement(result));
        auto visitResult = visitOperation(&nestedOp, operands, results);
        if (failed(visitResult))
          return visitResult;
      }
    }
  }
  return success();
}

void LayoutBackwardPropagation::visitWarpSpecRegionArgs(
    Operation *op, Value opnd, const LayoutEncoding &resultEncoding) {
  if (auto arg = dyn_cast<BlockArgument>(opnd)) {
    if (auto warpSpecializePartitionsOp =
            op->getParentOfType<ttg::WarpSpecializePartitionsOp>()) {
      auto warpSpecializeOp = warpSpecializePartitionsOp.getParentOp();
      auto blockArgumentLattice =
          getLatticeElement(warpSpecializeOp.getPartitionOp()
                                .getExplicitCaptures()[arg.getArgNumber()]);
      ChangeResult changed = blockArgumentLattice->meet(resultEncoding);
      propagateIfChanged(blockArgumentLattice, changed);
      // Propagate to all the partition regions
      for (Region *partitionRegion : warpSpecializeOp.getPartitionRegions()) {
        auto blockArgumentLattice =
            getLatticeElement(partitionRegion->getArgument(arg.getArgNumber()));
        ChangeResult changed = blockArgumentLattice->meet(resultEncoding);
        propagateIfChanged(blockArgumentLattice, changed);
      }
    }
  }
}

// The order in which `layout` puts the bytes of a buffer of `type`: a linear
// layout from a byte's offset to its row-major position. Fails for a padded
// layout (padding is not linear), a layout of another rank, or a shape that is
// not a power of two.
static FailureOr<LinearLayout> getRowMajorByteOrder(ttg::MemDescType type,
                                                    Attribute layout) {
  ArrayRef<int64_t> shape = type.getShape();
  unsigned bitWidth = type.getElementTypeBitWidth();
  auto ranked = dyn_cast<ttg::LayoutEncodingTrait>(layout);
  if (!isa<ttg::SharedEncodingTrait>(layout) || ttg::isPaddedEncoding(layout) ||
      !ranked || ranked.getRank() != shape.size() ||
      !llvm::all_of(shape, llvm::isPowerOf2_64) || bitWidth % 8 != 0)
    return failure();
  MLIRContext *ctx = layout.getContext();
  LinearLayout elements =
      reshapeLayout(ctx, ttg::toLinearLayout(shape, layout), {product(shape)});
  return LinearLayout::identity1D(bitWidth / 8, StringAttr::get(ctx, "offset"),
                                  *elements.getOutDimNames().begin()) *
         elements;
}

// Whether `layout` is valid on a whole buffer of `type`'s shape and element
// type. The type's verifier decides. Its message is dropped: here an invalid
// layout is an answer, not an error.
static bool isValidOnWholeBuffer(Attribute layout, ttg::MemDescType type) {
  MLIRContext *ctx = layout.getContext();
  ScopedDiagnosticHandler dropDiagnostics(ctx, [](Diagnostic &) {});
  return succeeded(ttg::MemDescType::verify(
      [&] { return emitError(UnknownLoc::get(ctx)); }, type.getShape(),
      type.getElementType(), layout, type.getMemorySpace(),
      type.getMutableMemory(), type.getShape()));
}

// Whether `layout` puts the bytes of `src` and of `dst`, a reinterpret of it,
// in the same order, so that it means the same on both sides.
static bool describesSameBytes(Attribute layout, ttg::MemDescType src,
                               ttg::MemDescType dst) {
  // A shared layout describes the whole allocation, but a reinterpret is never
  // a subview: its layout starts again at the first byte of a subview source.
  if (src.getRank() != dst.getRank() ||
      src.getAllocShape().take_back(src.getRank()) != src.getShape())
    return false;
  if (src.getShape() == dst.getShape() &&
      src.getElementTypeBitWidth() == dst.getElementTypeBitWidth())
    return true;
  if (!isValidOnWholeBuffer(layout, src) || !isValidOnWholeBuffer(layout, dst))
    return false;
  FailureOr<LinearLayout> srcBytes = getRowMajorByteOrder(src, layout);
  FailureOr<LinearLayout> dstBytes = getRowMajorByteOrder(dst, layout);
  return succeeded(srcBytes) && succeeded(dstBytes) && *srcBytes == *dstBytes;
}

bool isIndependentPinnedView(Operation *op) {
  auto reinterpret = dyn_cast<ttg::MemDescReinterpretOp>(op);
  if (!reinterpret)
    return false;
  auto pinned =
      dyn_cast_or_null<UserLayoutAttr>(reinterpret.getType().getEncoding());
  return pinned &&
         !describesSameBytes(pinned.getLayout(), reinterpret.getSrc().getType(),
                             reinterpret.getType());
}

static bool hasExplicitLayoutUserThroughAliases(Value root) {
  auto isAliasLike = [](Operation *op) {
    return isa<ttg::MemDescIndexOp, ttg::MemDescReinterpretOp,
               ttg::MemDescSubsliceOp, ttg::MemDescDynamicSubsliceOp,
               ttg::MemDescTransOp, ttg::MemDescReshapeOp,
               ttng::TMEMSubSliceOp>(op);
  };

  SmallVector<Value> worklist = {root};
  SmallVector<Value> visited;
  while (!worklist.empty()) {
    Value value = worklist.pop_back_val();
    if (llvm::is_contained(visited, value))
      continue;
    visited.push_back(value);

    if (Operation *def = value.getDefiningOp(); def && isAliasLike(def)) {
      for (Value operand : def->getOperands())
        if (isa<ttg::MemDescType>(operand.getType()))
          worklist.push_back(operand);
    }
    for (Operation *user : value.getUsers()) {
      if (isa<RequireLayoutOp>(user))
        return true;
      if (!isAliasLike(user))
        continue;
      for (Value result : user->getResults())
        if (isa<ttg::MemDescType>(result.getType()))
          worklist.push_back(result);
    }
  }
  return false;
}

LogicalResult LayoutBackwardPropagation::visitOperation(
    Operation *op, ArrayRef<LayoutEncodingLattice *> operands,
    ArrayRef<const LayoutEncodingLattice *> results) {
  LDBG("Visiting operation " << *op << "\n");
  if (isa<tlx::ReleaseLayoutOp, tlx::LocalAliasOp>(op) ||
      isIndependentPinnedView(op))
    return success();

  if (isa<RegionBranchOpInterface, ttg::WarpSpecializePartitionsOp>(op))
    return visitRegionInReverse(op);

  // Transpose and reshape change the layout as it flows backwards through
  // them; see getViewSourceLayout.
  if (isa<ttg::MemDescTransOp>(op)) {
    LayoutEncoding resultLayoutEncoding = results[0]->getValue();
    if (!resultLayoutEncoding.isUninitialized()) {
      FailureOr<Attribute> srcEncoding =
          getViewSourceLayout(op, resultLayoutEncoding.getLayoutEncoding());
      if (failed(srcEncoding))
        return failure();
      const auto updatedResultLayoutEncoding = LayoutEncoding(*srcEncoding);
      auto operandLattice = operands[0];
      ChangeResult changed = operandLattice->meet(updatedResultLayoutEncoding);
      propagateIfChanged(operandLattice, changed);
      visitWarpSpecRegionArgs(op, op->getOperand(0),
                              updatedResultLayoutEncoding);
    }
    return success();
  }

  if (isa<ttg::MemDescReshapeOp>(op)) {
    LayoutEncoding resultLayoutEncoding = results[0]->getValue();
    if (!resultLayoutEncoding.isUninitialized() &&
        !resultLayoutEncoding.isUnknown()) {
      FailureOr<Attribute> srcEncoding =
          getViewSourceLayout(op, resultLayoutEncoding.getLayoutEncoding());
      if (failed(srcEncoding))
        return failure();
      LayoutEncoding sourceLayout(*srcEncoding);
      auto operandLattice = operands[0];
      ChangeResult changed = operandLattice->meet(sourceLayout);
      propagateIfChanged(operandLattice, changed);
      visitWarpSpecRegionArgs(op, op->getOperand(0), sourceLayout);
    }
    return success();
  }

  // TMEMSubSliceOp preserves the source tile shape and only refines the
  // column-stride/CTA-split details on the 2D slice view. The verifier already
  // guarantees tensor-memory encodings on both source and result.
  if (auto tmemSliceOp = dyn_cast<ttng::TMEMSubSliceOp>(op)) {
    auto resultLattice = results[0];
    LayoutEncoding resultLayoutEncoding = resultLattice->getValue();
    if (!resultLayoutEncoding.isUninitialized() &&
        !resultLayoutEncoding.isUnknown()) {
      Attribute resultEncoding = resultLayoutEncoding.getLayoutEncoding();
      if (auto tmemEncoding =
              dyn_cast<ttng::TensorMemoryEncodingAttr>(resultEncoding)) {
        auto srcTy = cast<ttg::MemDescType>(tmemSliceOp.getSrc().getType());
        auto srcEncoding =
            dyn_cast<ttng::TensorMemoryEncodingAttr>(srcTy.getEncoding());
        if (!srcEncoding)
          return tmemSliceOp.emitOpError(
              "expected tensor memory source encoding while propagating "
              "through tmem_subslice");
        unsigned blockM = srcEncoding.getBlockM();
        unsigned blockN = srcEncoding.getBlockN();
        auto newTmemEncoding = ttng::TensorMemoryEncodingAttr::get(
            tmemEncoding.getContext(), blockM, blockN,
            tmemEncoding.getColStride(), tmemEncoding.getCGALayout(),
            tmemEncoding.getTwoCTAs(), tmemEncoding.getCtaMode());
        const auto updatedResultLayoutEncoding =
            LayoutEncoding(newTmemEncoding);
        auto operandLattice = operands[0];
        ChangeResult changed =
            operandLattice->meet(updatedResultLayoutEncoding);
        propagateIfChanged(operandLattice, changed);
        visitWarpSpecRegionArgs(op, tmemSliceOp.getSrc(),
                                updatedResultLayoutEncoding);
      } else if (isa<ttng::TensorMemoryScalesEncodingAttr,
                     triton::tlx::DummyTMEMLayoutAttr>(resultEncoding)) {
        auto operandLattice = operands[0];
        ChangeResult changed = operandLattice->meet(resultLayoutEncoding);
        propagateIfChanged(operandLattice, changed);
        visitWarpSpecRegionArgs(op, tmemSliceOp.getSrc(), resultLayoutEncoding);
      }
    }
    return success();
  }

  if (auto requireLayoutOp = dyn_cast<triton::tlx::RequireLayoutOp>(op)) {
    // Skip the layout propagation for registers. require_layout ops on tensor
    // types will be rewritten into convert_layout ops, and following passes
    // will handle them.
    if (isa<RankedTensorType>(requireLayoutOp.getType()))
      return success();
    Attribute layout = requireLayoutOp.getType().getEncoding();
    const auto layoutLattice = LayoutEncoding(layout);
    for (auto [operandLattice, operand] :
         llvm::zip_equal(operands, requireLayoutOp->getOperands())) {
      ChangeResult changed = operandLattice->meet(layoutLattice);
      propagateIfChanged(operandLattice, changed);
      visitWarpSpecRegionArgs(op, operand, layoutLattice);
    }
    return success();
  }

  // Handle TMEMCopyOp: when destination has TensorMemoryScalesEncodingAttr,
  // the source shared memory must be unswizzled. Propagate this constraint.
  if (auto tmemCopyOp = dyn_cast<ttng::TMEMCopyOp>(op)) {
    auto srcType = cast<ttg::MemDescType>(tmemCopyOp.getSrc().getType());
    auto dstType = cast<ttg::MemDescType>(tmemCopyOp.getDst().getType());
    auto dstLattice = operands[1];
    bool hasExplicitLayoutUser =
        hasExplicitLayoutUserThroughAliases(tmemCopyOp.getDst());
    if (isa<DummyTMEMLayoutAttr>(dstType.getEncoding()) &&
        !hasExplicitLayoutUser && dstType.getRank() == 2 &&
        srcType.getElementType().isInteger(8) &&
        dstType.getElementType().isInteger(8)) {
      auto cgaLayout = ttg::CGAEncodingAttr::get1CTALayout(op->getContext(), 2);
      auto scalesEncoding = ttng::TensorMemoryScalesEncodingAttr::get(
          op->getContext(), cgaLayout);
      const auto scalesLayoutEncoding = LayoutEncoding(scalesEncoding);
      ChangeResult changed = dstLattice->meet(scalesLayoutEncoding);
      propagateIfChanged(dstLattice, changed);
      visitWarpSpecRegionArgs(op, tmemCopyOp.getDst(), scalesLayoutEncoding);
    }

    // Check the lattice encoding for the destination. The lattice may have
    // TensorMemoryScalesEncodingAttr propagated from downstream operations
    // (e.g., RequireLayoutOp). If the IR already has the encoding, the source
    // should already be correctly set up.
    auto dstLatticeEncoding = dstLattice->getValue();
    if (!dstLatticeEncoding.isUninitialized() &&
        isa<ttng::TensorMemoryScalesEncodingAttr>(
            dstLatticeEncoding.getLayoutEncoding())) {
      // Source must be unswizzled for scales copy.
      // Create an unswizzled encoding requirement for the source.
      auto srcType = cast<ttg::MemDescType>(tmemCopyOp.getSrc().getType());
      auto ctx = srcType.getContext();

      // Build unswizzled NVMMASharedEncodingAttr with default CTA layout
      auto ctaLayout =
          ttg::CGAEncodingAttr::get1CTALayout(ctx, srcType.getRank());
      auto unswizzledEncoding = ttg::NVMMASharedEncodingAttr::get(
          ctx,
          /*swizzlingByteWidth=*/0,
          /*transposed=*/false,
          srcType.getElementType().getIntOrFloatBitWidth(),
          /*fp4Padded=*/false, ctaLayout);
      const auto unswizzledLayoutEncoding = LayoutEncoding(unswizzledEncoding);
      auto operandLattice = operands[0];
      ChangeResult changed = operandLattice->meet(unswizzledLayoutEncoding);
      propagateIfChanged(operandLattice, changed);
      visitWarpSpecRegionArgs(op, tmemCopyOp.getSrc(),
                              unswizzledLayoutEncoding);
      return success();
    }
  }

  // Propagate from results to the operands
  for (const auto resultLattice : results) {
    for (auto [i, operandLattice] : llvm::enumerate(operands)) {
      // Only propagate for memdesc types
      if (!isa<ttg::MemDescType>(op->getOpOperand(i).get().getType()))
        continue;
      ChangeResult changed = operandLattice->meet(resultLattice->getValue());
      propagateIfChanged(operandLattice, changed);
      visitWarpSpecRegionArgs(op, op->getOpOperand(i).get(),
                              resultLattice->getValue());
    }
  }
  return success();
}

void LayoutBackwardPropagation::visitBranchOperand(OpOperand &operand) {
  auto branchOp = operand.getOwner();
  LDBG("Backward visiting branch op " << *branchOp << "\n");
  if (isa<ttg::WarpSpecializeOp, ttg::WarpSpecializePartitionsOp>(branchOp)) {
    auto *regionOp = isa<ttg::WarpSpecializePartitionsOp>(branchOp)
                         ? branchOp->getParentOp()
                         : branchOp;
    auto unused = visitRegionInReverse(regionOp);
    (void)unused;
  }
}

void LayoutBackwardPropagation::visitCallOperand(OpOperand &operand) {
  llvm_unreachable(
      "Should not have any call operands in the IR after inlining.");
}

void LayoutBackwardPropagation::setToExitState(LayoutEncodingLattice *lattice) {
}

//===----------------------------------------------------------------------===//
// TensorLayout
//===----------------------------------------------------------------------===//

void TensorLayout::print(raw_ostream &os) const {
  if (isUninitialized()) {
    os << "<UNINITIALIZED>";
    return;
  }
  if (isUnknown()) {
    os << "<UNKNOWN>";
    return;
  }
  return getLayoutEncoding().print(os);
}

TensorLayout TensorLayout::join(const TensorLayout &lhs,
                                const TensorLayout &rhs) {
  return meet(lhs, rhs);
}

TensorLayout TensorLayout::meet(const TensorLayout &lhs,
                                const TensorLayout &rhs) {
  if (lhs.isUnknown() || rhs.isUnknown())
    return TensorLayout::getUnknownLayout();
  if (lhs.isUninitialized())
    return rhs;
  if (rhs.isUninitialized())
    return lhs;
  if (lhs == rhs)
    return lhs;
  return TensorLayout::getUnknownLayout();
}

static bool isTrackedTensorValue(Value value) {
  return isa<RankedTensorType>(value.getType());
}

static bool isAllowedTensorLayoutUser(Operation *op, unsigned operandIndex) {
  // This mirrors InsertRequireLayout's pre-materialization policy. Before the
  // insert pass runs, dot operands flow through convert_layout and transparent
  // region carriers. After convert_layout is rewritten into explicit
  // tlx.require_layout anchors, tensor propagation treats those anchors plus
  // the same transparent carriers as the legal local_load-to-dot path.
  // convert_layout may still sit between block args and require_layout when
  // the insert pass materializes tensor constraints.
  if (auto requireLayoutOp = dyn_cast<RequireLayoutOp>(op)) {
    if (!isa<RankedTensorType>(requireLayoutOp.getType()) || operandIndex != 0)
      return false;
    return isSupportedDotConstraintEncoding(
        cast<RankedTensorType>(requireLayoutOp.getType()).getEncoding());
  }

  return isa<ttg::ConvertLayoutOp>(op) || isTransparentLayoutCarrierOp(op);
}

// Later layout cleanup may express a dot-operand conversion as
// tensor -> local_alloc -> local_load(dot). Treat that fallback as another dot
// layout constraint on the source tensor so propagation can retag the original
// value instead of preserving the redundant LDS round trip.
static bool isDotLocalAllocFallback(Operation *op, unsigned operandIndex) {
  auto allocOp = dyn_cast<ttg::LocalAllocOp>(op);
  if (!allocOp || operandIndex != 0 || !allocOp.getSrc())
    return false;
  if (allocOp->use_empty())
    return false;

  for (Operation *user : allocOp->getUsers()) {
    auto localLoadOp = dyn_cast<ttg::LocalLoadOp>(user);
    if (!localLoadOp)
      return false;
    auto resultType = dyn_cast<RankedTensorType>(localLoadOp.getType());
    if (!resultType ||
        !isSupportedDotConstraintEncoding(resultType.getEncoding()))
      return false;
  }
  return true;
}

static bool canRewriteTensorResult(Operation *op) {
  return isa<ttg::LocalLoadOp, RegionBranchOpInterface>(op);
}

//===----------------------------------------------------------------------===//
// TensorBackwardPropagation
//===----------------------------------------------------------------------===//

LogicalResult TensorBackwardPropagation::visitOperation(
    Operation *op, ArrayRef<TensorLayoutLattice *> operands,
    ArrayRef<const TensorLayoutLattice *> results) {
  LDBG("Visiting tensor operation " << *op << "\n");

  if (auto requireLayoutOp = dyn_cast<RequireLayoutOp>(op)) {
    if (!isa<RankedTensorType>(requireLayoutOp.getType()))
      return success();

    Attribute layout = requireLayoutOp.getType().getEncoding();
    if (!isSupportedDotConstraintEncoding(layout))
      return success();

    const auto layoutLattice = TensorLayout(layout);
    for (auto [operandLattice, operand] :
         llvm::zip_equal(operands, requireLayoutOp->getOperands())) {
      if (!isTrackedTensorValue(operand))
        continue;
      ChangeResult changed = operandLattice->meet(layoutLattice);
      propagateIfChanged(operandLattice, changed);
    }
    return success();
  }

  if (isa<ReleaseLayoutOp>(op))
    return success();

  // For convert_layout, propagate the result constraint backward to the
  // operand so the analysis reaches local_load through scf.for iter_args.
  // Skip the propagation when the result is Unknown: meet would return
  // Unknown for the operand, poisoning its lattice state and preventing
  // upstream values from being assigned a concrete dot_op encoding.
  if (auto convertLayout = dyn_cast<ttg::ConvertLayoutOp>(op)) {
    if (!results.empty() && isTrackedTensorValue(convertLayout.getSrc())) {
      const TensorLayout &resultState = results[0]->getValue();
      if (!resultState.isUnknown()) {
        ChangeResult changed = operands[0]->meet(resultState);
        propagateIfChanged(operands[0], changed);
      }
    }
    // Don't return early — fall through to let the poison check handle
    // mixed-use cases where the operand has other non-allowed users.
  }

  if (auto allocOp = dyn_cast<ttg::LocalAllocOp>(op)) {
    if (!allocOp.getSrc() || !isTrackedTensorValue(allocOp.getSrc()) ||
        !isDotLocalAllocFallback(op, /*operandIndex=*/0))
      return success();

    // Meet all fallback users so mixed or conflicting dot requirements still
    // widen to unknown and keep the explicit conversion path.
    TensorLayout state;
    for (Operation *user : allocOp->getUsers()) {
      auto localLoadOp = cast<ttg::LocalLoadOp>(user);
      auto resultType = cast<RankedTensorType>(localLoadOp.getType());
      state = TensorLayout::meet(state, TensorLayout(resultType.getEncoding()));
      state = TensorLayout::meet(
          state, getLatticeElement(localLoadOp.getResult())->getValue());
    }

    if (!state.isUninitialized()) {
      ChangeResult changed = operands[0]->meet(state);
      propagateIfChanged(operands[0], changed);
    }
    return success();
  }

  // If a tracked tensor value is used by an unsupported operation, rewriting
  // the producer chain is no longer legal for that entire component.
  for (auto [index, operand] : llvm::enumerate(op->getOperands())) {
    if (!isTrackedTensorValue(operand))
      continue;
    if (isAllowedTensorLayoutUser(op, index))
      continue;

    TensorLayout operandState = operands[index]->getValue();
    if (operandState.isUninitialized())
      continue;

    LDBG("Marking tensor layout unknown due to unsupported user "
         << op->getName() << " on operand #" << index);
    ChangeResult changed =
        operands[index]->meet(TensorLayout::getUnknownLayout());
    propagateIfChanged(operands[index], changed);
  }

  // Only a narrow set of tensor-producing operations can absorb a propagated
  // layout directly. Everything else falls back to a local convert.
  if (!canRewriteTensorResult(op)) {
    for (Value result : op->getResults()) {
      if (!isTrackedTensorValue(result))
        continue;

      auto *resultLattice = getLatticeElement(result);
      TensorLayout resultState = resultLattice->getValue();
      if (resultState.isUninitialized())
        continue;

      LDBG("Keeping explicit tensor layout conversion because producer "
           << op->getName() << " cannot be retagged directly");
      ChangeResult changed =
          resultLattice->meet(TensorLayout::getUnknownLayout());
      propagateIfChanged(resultLattice, changed);
    }
  }

  return success();
}

void TensorBackwardPropagation::visitBranchOperand(OpOperand &operand) {
  if (!isTrackedTensorValue(operand.get()))
    return;

  Operation *owner = operand.getOwner();
  if (isa<RegionBranchOpInterface, RegionBranchTerminatorOpInterface>(owner))
    return;

  auto *lattice = getLatticeElement(operand.get());
  TensorLayout state = lattice->getValue();
  if (state.isUninitialized())
    return;

  ChangeResult changed = lattice->meet(TensorLayout::getUnknownLayout());
  propagateIfChanged(lattice, changed);
}

void TensorBackwardPropagation::visitCallOperand(OpOperand &operand) {
  if (!isTrackedTensorValue(operand.get()))
    return;

  auto *lattice = getLatticeElement(operand.get());
  TensorLayout state = lattice->getValue();
  if (state.isUninitialized())
    return;

  ChangeResult changed = lattice->meet(TensorLayout::getUnknownLayout());
  propagateIfChanged(lattice, changed);
}

void TensorBackwardPropagation::setToExitState(TensorLayoutLattice *lattice) {}

//===----------------------------------------------------------------------===//
// LayoutForwardPropagation
//===----------------------------------------------------------------------===//

LogicalResult LayoutForwardPropagation::visitOperation(
    Operation *op, ArrayRef<const LayoutEncodingLattice *> operands,
    ArrayRef<LayoutEncodingLattice *> results) {
  if (isa<RegionBranchOpInterface, ttg::WarpSpecializePartitionsOp>(op))
    return visitRegion(op);

  if (!isa<ttg::MemDescIndexOp, ttg::MemDescReinterpretOp,
           ttg::MemDescSubsliceOp, ttg::MemDescDynamicSubsliceOp,
           ttg::MemDescTransOp, ttg::MemDescReshapeOp, ttng::TMEMSubSliceOp,
           ttg::LocalAllocOp, ttng::TMEMAllocOp>(op) ||
      isIndependentPinnedView(op))
    return success();

  for (const auto [operandIdx, operandLattice] : llvm::enumerate(operands)) {
    if (!isa<ttg::MemDescType>(op->getOperand(operandIdx).getType()))
      continue;
    LayoutEncoding operandLayoutEncoding = operandLattice->getValue();

    if (auto transOp = dyn_cast<ttg::MemDescTransOp>(op)) {
      if (!operandLayoutEncoding.isUninitialized() &&
          !operandLayoutEncoding.isUnknown()) {
        // Forward propagation must transpose the concrete source layout before
        // meeting it into the transposed view; copying the attribute verbatim
        // leaves verifier-incompatible memdesc_trans result types.
        auto srcTy = cast<ttg::MemDescType>(transOp.getSrc().getType());
        FailureOr<Attribute> inferred =
            inferTransEncoding(operandLayoutEncoding.getLayoutEncoding(), srcTy,
                               transOp.getOrder(), op->getLoc());
        if (failed(inferred))
          return failure();
        operandLayoutEncoding = LayoutEncoding(*inferred);
      }
    }

    if (auto reshapeOp = dyn_cast<ttg::MemDescReshapeOp>(op)) {
      if (!operandLayoutEncoding.isUninitialized() &&
          !operandLayoutEncoding.isUnknown()) {
        auto srcTy = cast<ttg::MemDescType>(reshapeOp.getSrc().getType());
        auto srcTyWithLayout = ttg::MemDescType::get(
            srcTy.getShape(), srcTy.getElementType(),
            operandLayoutEncoding.getLayoutEncoding(), srcTy.getMemorySpace(),
            srcTy.getMutableMemory(), srcTy.getAllocShape());
        ttg::MemDescType inferredResultType;
        auto dstTy = cast<ttg::MemDescType>(reshapeOp.getType());
        if (failed(ttg::MemDescReshapeOp::inferReturnTypes(
                op->getContext(), op->getLoc(), srcTyWithLayout,
                dstTy.getShape(), inferredResultType)))
          return failure();
        operandLayoutEncoding =
            LayoutEncoding(inferredResultType.getEncoding());
      }
    }

    // Unknown layouts do not provide enough information to refine a TMEM slice
    // result, so only splice concrete tensor-memory encodings through.
    if (auto sliceOp = dyn_cast<ttng::TMEMSubSliceOp>(op)) {
      if (!operandLayoutEncoding.isUninitialized() &&
          !operandLayoutEncoding.isUnknown()) {
        Attribute operandEncoding = operandLayoutEncoding.getLayoutEncoding();
        if (auto encoding =
                dyn_cast<ttng::TensorMemoryEncodingAttr>(operandEncoding)) {
          auto dstTy = cast<ttg::MemDescType>(sliceOp.getType());
          auto dstEncoding =
              dyn_cast<ttng::TensorMemoryEncodingAttr>(dstTy.getEncoding());
          unsigned blockM =
              dstEncoding ? dstEncoding.getBlockM() : encoding.getBlockM();
          unsigned blockN =
              dstEncoding ? dstEncoding.getBlockN()
                          : std::min<unsigned>(
                                encoding.getBlockN(),
                                static_cast<unsigned>(dstTy.getShape().back()));
          auto newEncoding = ttng::TensorMemoryEncodingAttr::get(
              op->getContext(), blockM, blockN, encoding.getColStride(),
              encoding.getCGALayout(), encoding.getTwoCTAs(),
              encoding.getCtaMode());
          operandLayoutEncoding = LayoutEncoding(newEncoding);
        } else if (isa<ttng::TensorMemoryScalesEncodingAttr,
                       triton::tlx::DummyTMEMLayoutAttr>(operandEncoding)) {
          operandLayoutEncoding = LayoutEncoding(operandEncoding);
        } else {
          return sliceOp.emitOpError(
              "expected tensor memory layout while propagating through "
              "tmem_subslice");
        }
      }
    }

    for (auto resultLattice : results) {
      ChangeResult changed = resultLattice->meet(operandLayoutEncoding);
      propagateIfChanged(resultLattice, changed);
    }
  }

  for (const auto [resultIdx, resultLattice] : llvm::enumerate(results)) {
    if (failed(visitWarpSpecRegionArgs(op, op->getResult(resultIdx),
                                       resultLattice->getValue())))
      return failure();
  }

  return success();
}

LogicalResult LayoutForwardPropagation::visitWarpSpecRegionArgs(
    Operation *op, Value result, const LayoutEncoding &resultEncoding) {
  // For all use of the result, propagate the resultEncoding to the
  // corresponding warp spec region arg if it is a captured arg.
  for (auto &use : result.getUses()) {
    Operation *user = use.getOwner();
    if (auto partOp = dyn_cast<ttg::WarpSpecializePartitionsOp>(user)) {
      unsigned idx = use.getOperandNumber();
      for (Region &partitionRegion : partOp.getPartitionRegions()) {
        auto blockArgumentLattice =
            getLatticeElement(partitionRegion.getArgument(idx));
        ChangeResult changed = blockArgumentLattice->meet(resultEncoding);
        propagateIfChanged(blockArgumentLattice, changed);
      }
      auto wsOp = partOp.getParentOp();
      if (failed(visitRegion(wsOp)))
        return failure();
    }
  }

  return success();
}

LogicalResult LayoutForwardPropagation::visitRegion(Operation *op) {
  for (Region &region : op->getRegions()) {
    for (Block &block : region) {
      for (Operation &nestedOp : block) {
        SmallVector<const LayoutEncodingLattice *> operands;
        for (const auto operand : nestedOp.getOperands())
          operands.push_back(getLatticeElement(operand));
        SmallVector<LayoutEncodingLattice *> results;
        for (Value result : nestedOp.getResults())
          results.push_back(getLatticeElement(result));
        auto visitResult = visitOperation(&nestedOp, operands, results);
        if (failed(visitResult))
          return visitResult;
      }
    }
  }
  return success();
}

void LayoutForwardPropagation::setToEntryState(LayoutEncodingLattice *lattice) {
}

} // namespace mlir::triton::tlx
