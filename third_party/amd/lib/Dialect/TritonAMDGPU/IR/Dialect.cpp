/*
 * Copyright (c) 2024, Advanced Micro Devices, Inc. All rights reserved.
 *
 * Permission is hereby granted, free of charge, to any person obtaining
 * a copy of this software and associated documentation files
 * (the "Software"), to deal in the Software without restriction,
 * including without limitation the rights to use, copy, modify, merge,
 * publish, distribute, sublicense, and/or sell copies of the Software,
 * and to permit persons to whom the Software is furnished to do so,
 * subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be
 * included in all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
 * EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
 * MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
 * IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY
 * CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,
 * TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE
 * SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
 */

#include "triton/Dialect/Triton/IR/Dialect.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/DialectImplementation.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/OpImplementation.h"
#include "third_party/amd/include/Utils/Utility.h"
#include "triton/Dialect/Triton/IR/Interfaces.h"
#include "triton/Dialect/Triton/IR/Utility.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/LinearLayoutConversions.h"
#include "triton/Dialect/TritonGPU/Transforms/DescriptorMemoryLayouts.h"
#include "triton/Dialect/TritonGPU/Transforms/Utility.h"
#include "triton/Tools/LayoutUtils.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/FormatVariadic.h"
#include <limits>
#include <numeric>
#include <optional>

// clang-format off
#include "Dialect/TritonAMDGPU/IR/Dialect.h"
#include "Dialect/TritonAMDGPU/IR/Dialect.cpp.inc"
#include "Dialect/TritonAMDGPU/IR/TargetFeatures.h"
// clang-format on

#include "third_party/amd/include/Dialect/TritonAMDGPU/IR/TargetFeatures.h"
#include "third_party/amd/include/Dialect/TritonAMDGPU/Utility/CommonUtils.h"

using namespace mlir;
using namespace mlir::triton;
using namespace mlir::triton::amdgpu;
using ::mlir::triton::gpu::BlockedEncodingAttr;
using ::mlir::triton::gpu::DotOperandEncodingAttr;
using mlir::triton::gpu::PartitionedSharedEncodingAttr;

// Local linearize helper to avoid circular dependency on TritonGPUToLLVM.
static size_t linearizeIndices(llvm::ArrayRef<unsigned> multiDim,
                               llvm::ArrayRef<unsigned> shape,
                               llvm::ArrayRef<unsigned> order) {
  size_t linear = 0;
  for (unsigned dim : llvm::reverse(order))
    linear = linear * shape[dim] + multiDim[dim];
  return linear;
}
namespace {
// Lets the AMD-specific cache policy attributes sit in the `cachePolicy` slot
// of memory ops.
class TritonAMDGPUCachePolicyInterface
    : public triton::DialectCachePolicyInterface {
public:
  using DialectCachePolicyInterface::DialectCachePolicyInterface;

  LogicalResult verifyCachePolicy(
      Attribute cachePolicy, triton::CachePolicyOperation operation,
      function_ref<InFlightDiagnostic()> emitError) const override {
    if (isa<CachePolicyGfx9Attr>(cachePolicy))
      return success();
    if (auto gfx12Policy = dyn_cast<CachePolicyGfx12Attr>(cachePolicy)) {
      // TH 3 means last use for loads but write-back for stores.
      if (gfx12Policy.getTemporal() == TemporalHintGfx12::LastUse &&
          operation != triton::CachePolicyOperation::Load)
        return emitError() << "the last_use temporal hint is only valid for "
                              "loads";
      return success();
    }
    return emitError() << "unsupported AMDGPU cache policy attribute "
                       << cachePolicy;
  }
};
} // namespace

void mlir::triton::amdgpu::TritonAMDGPUDialect::initialize() {
  addAttributes<
#define GET_ATTRDEF_LIST
#include "Dialect/TritonAMDGPU/IR/TritonAMDGPUAttrDefs.cpp.inc"
      >();

  addTypes<
#define GET_TYPEDEF_LIST
#include "Dialect/TritonAMDGPU/IR/TritonAMDGPUTypes.cpp.inc"
      >();

  addOperations<
#define GET_OP_LIST
#include "Dialect/TritonAMDGPU/IR/Ops.cpp.inc"
      >();

  addInterfaces<TritonInlinerInterface>();
  addInterfaces<TritonAMDGPUCachePolicyInterface>();
}

#include "Dialect/TritonAMDGPU/IR/TritonAMDGPUEnums.cpp.inc"

#define GET_ATTRDEF_CLASSES
#include "Dialect/TritonAMDGPU/IR/TritonAMDGPUAttrDefs.cpp.inc"

#define GET_TYPEDEF_CLASSES
#include "Dialect/TritonAMDGPU/IR/TritonAMDGPUTypes.cpp.inc"

namespace mlir::triton::amdgpu {
Type getBufferElementType(Type base) {
  if (auto desc = dyn_cast<BufferDescType>(base))
    return desc.getElementType();
  return triton::getPointeeType(base);
}

bool elementTypeMatchesBufferBase(Type value, Type base) {
  if (auto desc = dyn_cast<BufferDescType>(base))
    return getElementTypeOrSelf(value) == desc.getElementType();
  return triton::elementTypeMatchesPointee(value, base);
}
} // namespace mlir::triton::amdgpu

#define GET_OP_CLASSES
#include "Dialect/TritonAMDGPU/IR/Ops.cpp.inc"
#include "Dialect/TritonAMDGPU/IR/TritonAMDGPUOpInterfaces.cpp.inc"

namespace mlir::triton::amdgpu {

namespace {

std::string getStringFromCoords(mlir::triton::AMD::ElemLocationKey coords) {
  std::string result;
  llvm::raw_string_ostream os(result);
  os << "[";
  llvm::interleaveComma(coords, os,
                        [&](const auto &coord) { os << coord.second; });
  os << "]";
  return os.str();
}

// Helper function to verify TDM block dimensions
LogicalResult verifyTDMBlockSize(Operation *op, ArrayRef<int64_t> blockShape) {
  if (blockShape.empty() || blockShape.size() > 5)
    return op->emitOpError("TDM supports 1D to 5D descriptors");
  constexpr int64_t maxBlockSize = std::numeric_limits<uint16_t>::max();
  for (size_t i = 0; i < blockShape.size(); ++i) {
    if (blockShape[i] <= 0)
      return op->emitOpError("TDM block dimensions must be positive");
    if (blockShape[i] > maxBlockSize) {
      return op->emitOpError("TDM block dimension ")
             << i << " (" << blockShape[i] << ") exceeds maximum size of "
             << maxBlockSize;
    }
  }
  return success();
}

// TLX pins explicit shared layouts with a generic PinnedEncodingTrait wrapper.
// TDM validation is concerned with the physical shared layout underneath it.
Attribute unwrapPinnedTDMLayout(Attribute layout) {
  if (!layout)
    return layout;
  while (auto pinned = llvm::dyn_cast<gpu::PinnedEncodingTrait>(layout))
    layout = pinned.getPinnedLayout();
  if (auto partitioned =
          llvm::dyn_cast<gpu::PartitionedSharedEncodingAttr>(layout)) {
    auto inner = llvm::cast<gpu::SharedEncodingTrait>(
        unwrapPinnedTDMLayout(partitioned.getPartitionLayout()));
    if (inner != partitioned.getPartitionLayout())
      layout = gpu::PartitionedSharedEncodingAttr::get(
          layout.getContext(), partitioned.getNumPartitions(),
          partitioned.getNumGroups(), partitioned.getPartitionDim(), inner);
  }
  return layout;
}

LogicalResult verifyTDMDescriptor(Operation *op,
                                  triton::TensorDescType descTy) {
  if (failed(verifyTDMBlockSize(op, descTy.getShape())))
    return failure();
  if (auto layout = descTy.getSharedLayout()) {
    auto shared = dyn_cast<gpu::SharedEncodingTrait>(layout);
    if (!shared || cast<gpu::LayoutEncodingTrait>(layout).getRank() !=
                       descTy.getShape().size())
      return op->emitOpError("TDM descriptor shared layout rank must match "
                             "the descriptor rank");
  }
  unsigned bitWidth = getIntOrFloatOrPtrBitWidth(descTy.getElementType());
  // The data-size field has two bits and encodes log2(bytes per element).
  if (bitWidth != 8 && bitWidth != 16 && bitWidth != 32 && bitWidth != 64)
    return op->emitOpError("TDM requires 8-, 16-, 32-, or 64-bit elements");
  return success();
}

// Compare logical views, not allocation sizes: a subview cannot use the
// storage outside its bounds even when the underlying allocation is larger.
// Loads may fill a smaller contiguous block, checked separately by
// verifyTDMBlockFitsSharedMemory.
LogicalResult verifyTDMBuffer(Operation *op, triton::TensorDescType descTy,
                              gpu::MemDescType smemTy,
                              std::optional<int64_t> numRows = std::nullopt) {
  if (!isa<gpu::SharedMemorySpaceAttr>(smemTy.getMemorySpace()))
    return op->emitOpError("TDM buffer must be in shared memory");
  if (descTy.getSignlessBlockType().getElementType() != smemTy.getElementType())
    return op->emitOpError(
        "TDM descriptor and buffer element types must match");

  if (cast<gpu::LayoutEncodingTrait>(smemTy.getEncoding()).getRank() !=
      smemTy.getRank())
    return op->emitOpError(
        "TDM buffer must not have an unsliced pipeline dimension; "
        "select an individual pipeline buffer before the transfer");

  auto shape = descTy.getShape();
  if (numRows) {
    // Gather/scatter transfer one shared row per index. Use a subview when
    // transferring only part of a larger allocation.
    if (smemTy.getRank() != 2 || smemTy.getShape()[0] != *numRows ||
        smemTy.getShape()[1] != shape[1])
      return op->emitOpError(
          "TDM gather/scatter buffer shape must match the index count "
          "and descriptor column count");
  } else {
    // Rank reduction may only remove leading unit dimensions. Loads check
    // block bounds and contiguity separately instead of requiring equality.
    while (shape.size() > smemTy.getRank() && shape.front() == 1)
      shape = shape.drop_front();
    bool isLoad =
        isa<AsyncTDMCopyGlobalToLocalOp, AsyncTDMFusedCopyGlobalToLocalOp>(op);
    if (shape.size() != smemTy.getRank() ||
        (!isLoad && shape != smemTy.getShape()))
      return op->emitOpError("TDM buffer shape must match the descriptor block "
                             "shape, up to leading unit dimensions");
  }
  return success();
}

// Require the standard row-major mapping from offsets to coordinates.
bool isCanonicalRowMajor(gpu::PaddedSharedEncodingAttr layout) {
  auto ll = layout.getLinearComponent();
  auto dims = llvm::to_vector(ll.getOutDimNames());
  auto shape = llvm::to_vector_of<int64_t>(ll.getOutDimSizes());
  auto perCTA = gpu::getShapePerCTA(layout, shape);
  auto order =
      llvm::to_vector(llvm::reverse(llvm::seq<unsigned>(shape.size())));
  auto offset = StringAttr::get(layout.getContext(), "offset");
  return ll.sublayout({offset}, dims)
      .equalIgnoringOutDimSizes(
          triton::identityStandardND(
              offset, llvm::to_vector_of<unsigned>(perCTA), order)
              .transposeOuts(dims));
}

// Verify the descriptor and allocation carry a consistent TDM shared layout
LogicalResult verifyTDMLayoutConsistency(Operation *op,
                                         triton::TensorDescType descTy,
                                         gpu::MemDescType smemTy) {
  if (failed(gpu::verifyNpotPow2AllocViewOperands(op)))
    return failure();
  Attribute descLayout = unwrapPinnedTDMLayout(descTy.getSharedLayout());
  if (!descLayout)
    return success();
  Attribute allocLayout = unwrapPinnedTDMLayout(smemTy.getEncoding());
  auto descPartitioned =
      llvm::dyn_cast<gpu::PartitionedSharedEncodingAttr>(descLayout);
  auto allocPartitioned =
      llvm::dyn_cast<gpu::PartitionedSharedEncodingAttr>(allocLayout);
  // A partitioned allocation needs the same partitioned descriptor layout: TDM
  // lowering places each warp's tile through the descriptor's layout, so a
  // descriptor that describes only one piece writes the wrong LDS locations.
  // Every check below therefore compares against the full allocation layout.
  Attribute effectiveAllocLayout = allocLayout;

  bool compatible = descLayout == allocLayout;
  std::optional<LinearLayout> rankReducedDescLayout;
  // Rank-reducing descriptor loads drop leading unit dimensions from the
  // allocation, so compare the projected physical layout with the allocation.
  int descRank = descTy.getShape().size();
  int allocRank = smemTy.getRank();
  if (!compatible && descRank > allocRank &&
      llvm::isa<gpu::SwizzledSharedEncodingAttr>(descLayout) &&
      llvm::isa<gpu::SwizzledSharedEncodingAttr>(effectiveAllocLayout)) {
    auto descLL = gpu::toLinearLayout(descTy.getShape(), descLayout);
    for (int i = 0; i < descRank - allocRank; ++i)
      descLL = triton::removeStandardDim(descLL, 0);
    rankReducedDescLayout = descLL;
    compatible =
        descLL == gpu::toLinearLayout(smemTy.getShape(), effectiveAllocLayout);
  }
  // Padded encodings include the allocation shape, so a TLX descriptor that
  // keeps its tile-shaped padded layout while copying into a subview of a
  // larger padded allocation has a different coordinate mapping. Compare the
  // padding here and the physical address mapping over the copied tile below;
  // that also covers gather/scatter, whose buffer has one row per index.
  auto descPad = llvm::dyn_cast<gpu::PaddedSharedEncodingAttr>(descLayout);
  auto allocPad =
      llvm::dyn_cast<gpu::PaddedSharedEncodingAttr>(effectiveAllocLayout);
  // Padded pairs must agree on order as well as padding: a transposed
  // descriptor does not describe the allocation's physical layout even when
  // the coordinate mappings coincide over the copied tile.
  bool tdmSubviewLeniency = false;
  if (!compatible && descPad && allocPad &&
      descPad.getIntervals() == allocPad.getIntervals() &&
      descPad.getPaddings() == allocPad.getPaddings() &&
      (descRank != allocRank || descPad.getOrder() == allocPad.getOrder())) {
    compatible = true;
    // Defer precise subview/contiguity judgment to
    // verifyTDMSharedMemorySubview and verifyTDMBlockFitsSharedMemory,
    // mirroring upstream #12596: loads always defer; gathers, scatters and
    // stores defer only for full-column subviews with canonical row-major
    // mappings and matching CTA distribution.
    if (isa<AsyncTDMCopyGlobalToLocalOp, AsyncTDMFusedCopyGlobalToLocalOp>(
            op)) {
      tdmSubviewLeniency = true;
    } else if (isa<AsyncTDMGatherOp, AsyncTDMScatterOp,
                   AsyncTDMCopyLocalToGlobalOp>(op)) {
      auto descShape = llvm::to_vector_of<int64_t>(
          descPad.getLinearComponent().getOutDimSizes());
      auto allocShape = llvm::to_vector_of<int64_t>(
          allocPad.getLinearComponent().getOutDimSizes());
      bool sameColumns =
          ArrayRef(descShape).drop_front() == ArrayRef(allocShape).drop_front();
      tdmSubviewLeniency = sameColumns && isCanonicalRowMajor(descPad) &&
                           isCanonicalRowMajor(allocPad) &&
                           descPad.getCGALayout() == allocPad.getCGALayout();
    }
  }

  if (!compatible && descRank <= allocRank &&
      descTy.getShape() != smemTy.getShape() &&
      llvm::isa<gpu::SwizzledSharedEncodingAttr>(descLayout)) {
    auto descEncoding = llvm::cast<gpu::SharedEncodingTrait>(descLayout);
    auto smemTensorTy = RankedTensorType::get(
        smemTy.getShape(), smemTy.getElementType(), effectiveAllocLayout);
    compatible = gpu::updateEncodingForShape(op, descEncoding, smemTensorTy) ==
                 effectiveAllocLayout;
  }

  // Same-layout swizzled pairs defer subview/contiguity judgment to
  // verifyTDMSharedMemorySubview (upstream #12596); padded pairs do so only
  // under the leniency granted above.
  if (compatible && !descPartitioned && !allocPartitioned &&
      !tdmSubviewLeniency &&
      !(llvm::isa<gpu::SwizzledSharedEncodingAttr>(descLayout) &&
        descLayout == allocLayout)) {
    auto tensorTy = RankedTensorType::get(smemTy.getShape(),
                                          smemTy.getElementType(), descLayout);
    auto expectedEncoding = gpu::updateEncodingForShape(
        op, cast<gpu::SharedEncodingTrait>(descLayout), tensorTy);
    auto allocShape = smemTy.getAllocShape().take_back(smemTy.getRank());
    auto expected =
        rankReducedDescLayout ? *rankReducedDescLayout
        : gpu::isPaddedEncoding(expectedEncoding)
            ? gpu::paddedLinearLayout(smemTy.getShape(), expectedEncoding)
            : gpu::toLinearLayout(smemTy.getShape(), expectedEncoding);
    auto actual = gpu::isPaddedEncoding(allocLayout)
                      ? gpu::paddedLinearLayout(allocShape, allocLayout)
                      : gpu::toLinearLayout(allocShape, allocLayout);
    // Restrict logical coordinates, not physical offsets: shrinking the
    // allocation before inversion would hide an incompatible row pitch.
    auto expectedInverse = expected.pseudoinvert();
    auto actualInverse = actual.pseudoinvert();
    for (auto [dim, size] :
         llvm::zip(standardOutDimNames(op->getContext(), smemTy.getRank()),
                   smemTy.getShape())) {
      expectedInverse = expectedInverse.resizeInDim(dim, size);
      actualInverse = actualInverse.resizeInDim(dim, size);
    }
    compatible = actualInverse.equalIgnoringOutDimSizes(expectedInverse);
  }

  if (!compatible)
    return op->emitOpError("shared layout of the tensor descriptor (")
           << descLayout
           << ") is inconsistent with the shared memory allocation layout ("
           << allocLayout
           << "); TDM accesses shared memory through the descriptor's layout, "
              "so the allocation must describe the same physical layout, up to "
              "leading unit dimensions dropped by a rank-reducing access";
  return success();
}

// The order in which TDM writes each CTA's part of a block of `shape`:
// row-major, whatever the order of the shared layout `enc`.
LinearLayout getTDMWriteLayout(Attribute enc, ArrayRef<int64_t> shape) {
  auto shapePerCTA =
      llvm::to_vector_of<unsigned>(gpu::getShapePerCTA(enc, shape));
  SmallVector<unsigned> rowMajor(shape.size());
  std::iota(rowMajor.rbegin(), rowMajor.rend(), 0);
  return gpu::combineCtaCgaWithShape(
      identityStandardND(StringAttr::get(enc.getContext(), "offset"),
                         shapePerCTA, rowMajor),
      gpu::getCGALayout(enc), shape);
}

// TDM transfers each CTA's region as consecutive row-major elements before
// layout padding, starting at the region's origin in the allocation.
LogicalResult verifyTDMContiguousRegion(
    function_ref<InFlightDiagnostic()> emitError, StringRef region,
    Attribute enc, ArrayRef<int64_t> shape, ArrayRef<int64_t> allocShape) {
  auto fail = [&](auto &&...msg) -> LogicalResult {
    if (emitError)
      (emitError() << ... << msg);
    return failure();
  };
  if (shape == allocShape)
    return success();
  bool padded = isa<gpu::PaddedSharedEncodingAttr>(enc);
  if (!padded && !isa<gpu::SwizzledSharedEncodingAttr>(enc))
    return fail("TDM only supports a ", region,
                " of a swizzled or padded shared layout");
  MLIRContext *ctx = enc.getContext();
  auto kOffset = StringAttr::get(ctx, "offset");
  auto kBlock = StringAttr::get(ctx, "block");
  LinearLayout allocLayout =
      gpu::toLinearLayoutIgnoringPadding(allocShape, enc);
  // Map each (offset, block) that TDM writes for the region to its location in
  // the allocation, before padding. TDM addresses each CTA's part of the region
  // from that CTA's base, so only offsets within a CTA can differ.
  LinearLayout viewToAlloc =
      getTDMWriteLayout(enc, shape).invertAndCompose(allocLayout);
  if (!viewToAlloc.isIdentityOnOutDim(kBlock) ||
      !viewToAlloc.sublayoutIsZero({kBlock}, {kOffset}))
    return fail("the ", region, " is sliced across CTAs");
  for (int i = 0; i < viewToAlloc.getInDimSizeLog2(kOffset); ++i)
    if (viewToAlloc.getBasis(kOffset, i, kOffset) != (int64_t(1) << i))
      return fail("TDM requires the ", region,
                  " to be contiguous in the allocation");
  return success();
}

LogicalResult verifyTDMSharedMemorySubview(Operation *op,
                                           gpu::MemDescType smemTy) {
  auto emitSubviewError = [&]() {
    return op->emitOpError("TDM cannot access the shared memory subview ")
           << smemTy << ": ";
  };
  Attribute enc = smemTy.getEncoding();
  return verifyTDMContiguousRegion(
      emitSubviewError, "subview", enc,
      gpu::dropPipeliningDim(smemTy.getShape(), enc),
      gpu::dropPipeliningDim(smemTy.getAllocShape(), enc));
}

// TDM loads the descriptor block into the start of the shared memory.
// Rank-reducing loads drop leading unit dimensions of the block from the shared
// memory shape. Loads may fill only the start of the shared memory with a
// smaller block, which must then be a contiguous region of the allocation like
// a subview.
LogicalResult verifyTDMBlockFitsSharedMemory(Operation *op,
                                             triton::TensorDescType descTy,
                                             gpu::MemDescType smemTy) {
  ArrayRef<int64_t> blockShape = descTy.getShape();
  ArrayRef<int64_t> smemShape = smemTy.getShape();
  auto emitMismatchError = [&]() {
    return op->emitOpError("shared memory shape (")
           << smemShape << ") must match the TDM block shape (" << blockShape
           << "), up to leading unit dimensions dropped from the block";
  };
  if (smemShape.size() > blockShape.size() ||
      !llvm::all_of(blockShape.drop_back(smemShape.size()),
                    [](int64_t dim) { return dim == 1; }))
    return emitMismatchError();
  ArrayRef<int64_t> blockDims = blockShape.take_back(smemShape.size());
  if (blockDims == smemShape)
    return success();
  for (auto [blockDim, smemDim] : llvm::zip_equal(blockDims, smemShape))
    if (blockDim > smemDim)
      return op->emitOpError("TDM block shape (")
             << blockShape << ") exceeds the shared memory shape (" << smemShape
             << ")";
  Attribute enc = smemTy.getEncoding();
  auto emitBlockError = [&]() {
    return op->emitOpError("TDM cannot load the block (")
           << blockShape << ") into the start of the shared memory " << smemTy
           << ": ";
  };
  return verifyTDMContiguousRegion(
      emitBlockError, "partial block", enc,
      gpu::dropPipeliningDim(blockDims, enc),
      gpu::dropPipeliningDim(smemTy.getAllocShape(), enc));
}

// Verify the TDM layout constraints common to all TDM ops
LogicalResult verifyTDMCommonLayout(Operation *op,
                                    triton::TensorDescType descTy,
                                    gpu::MemDescType smemTy) {
  if (failed(verifyTDMDescriptor(op, descTy)))
    return failure();

  if (auto partitioned = dyn_cast<gpu::PartitionedSharedEncodingAttr>(
          unwrapPinnedTDMLayout(smemTy.getEncoding()))) {
    auto shapePerCTA = gpu::getShapePerCTA(smemTy);
    unsigned dim = partitioned.getPartitionDim();
    if (shapePerCTA[dim] % partitioned.getNumLogicalPieces() != 0)
      return op->emitOpError(
          "partitioned TDM shape per CTA must be divisible by "
          "numLogicalPieces along partitionDim");
  }

  auto swizzledEnc = llvm::dyn_cast<gpu::SwizzledSharedEncodingAttr>(
      unwrapPinnedTDMLayout(smemTy.getEncoding()));
  if (swizzledEnc && swizzledEnc.getMaxPhase() != 1)
    return op->emitOpError("TDM does not support swizzling");

  return success();
}

LogicalResult verifyBufferContiguity(Operation *op, RankedTensorType tensorTy,
                                     int64_t contiguity,
                                     bool checkPhysicalLayout = false) {
  if (contiguity <= 0 || (contiguity & (contiguity - 1)) != 0)
    return op->emitError("contiguity must be a positive power-of-two integer");

  Attribute encoding = tensorTy.getEncoding();
  // Encoding-free tensors and frontend placeholder encodings are valid before
  // TTGIR layout assignment. Validate per-thread ownership once the encoding
  // has resolved to a concrete TritonGPU layout.
  if (!encoding || !isa<triton::gpu::LayoutEncodingTrait>(encoding))
    return success();
  if (!isa<triton::gpu::DistributedEncodingTrait>(encoding))
    return op->emitError("requires a distributed tensor encoding");

  int64_t elementsPerThread = triton::gpu::getTotalElemsPerThread(tensorTy);
  if (contiguity > elementsPerThread || elementsPerThread % contiguity != 0)
    return op->emitError() << "contiguity " << contiguity << " must divide the "
                           << elementsPerThread
                           << " elements owned by each thread";
  if (checkPhysicalLayout) {
    auto order = triton::gpu::getOrder(tensorTy);
    auto contigPerThread = triton::gpu::getContigPerThread(tensorTy);
    assert(!order.empty() && order.front() < contigPerThread.size());
    int64_t physicalContiguity = contigPerThread[order.front()];
    if (contiguity > physicalContiguity)
      return op->emitError()
             << "contiguity " << contiguity
             << " exceeds physical layout contiguity " << physicalContiguity;
  }
  return success();
}

LogicalResult verifyTDMGatherScatterLayout(Operation *op,
                                           RankedTensorType indexTy,
                                           gpu::MemDescType smemTy,
                                           StringRef opName,
                                           StringRef sharedValueName) {
  auto shapePerCTA = triton::gpu::getShapePerCTA(smemTy);
  auto sharedOrder = triton::gpu::getOrder(
      cast<triton::gpu::SharedEncodingTrait>(smemTy.getEncoding()),
      shapePerCTA);
  if (sharedOrder[0] != sharedOrder.size() - 1)
    return op->emitOpError("TDM ")
           << opName << " only supports row-major shared order";

  if (!indexTy.getEncoding())
    return success();

  auto indexLL = triton::gpu::toLinearLayout(indexTy);
  auto kLane = StringAttr::get(op->getContext(), "lane");
  auto kBlock = StringAttr::get(op->getContext(), "block");
  auto freeVarMasks = indexLL.getFreeVariableMasks();
  unsigned laneFreeMask = freeVarMasks.lookup(kLane);
  unsigned numLanes = indexLL.getInDimSize(kLane);
  if (laneFreeMask != numLanes - 1)
    return op->emitOpError(
        "index layout distributes values across lanes, which is "
        "incompatible with the warp-level TDM instruction. Change layout "
        "to broadcast the same indices to all lanes in a warp.");

  auto sharedLL = triton::gpu::toLinearLayoutIgnoringPadding(smemTy);
  auto kDim0 = StringAttr::get(op->getContext(), "dim0");
  auto indexBlockIt = indexLL.getBases().find(kBlock);
  auto sharedBlockIt = sharedLL.getBases().find(kBlock);
  bool indexHasBlockBasis =
      indexBlockIt != indexLL.getBases().end() && !indexBlockIt->second.empty();
  bool sharedHasBlockBasis = sharedBlockIt != sharedLL.getBases().end() &&
                             !sharedBlockIt->second.empty();

  if (indexHasBlockBasis != sharedHasBlockBasis)
    return op->emitOpError("TDM ")
           << opName << " index and " << sharedValueName
           << " layout must both have a block basis or neither have a block "
              "basis";
  if (indexHasBlockBasis) {
    auto indexRowCGA = indexLL.sublayout({kBlock}, {kDim0});
    auto sharedRowCGA = sharedLL.sublayout({kBlock}, {kDim0});
    if (!indexRowCGA.equalIgnoringOutDimSizes(sharedRowCGA))
      return op->emitOpError("TDM ")
             << opName
             << " index and shared encoding must have the same block basis "
                "for the row dimension";
  }

  return success();
}

// A v_cvt_scalef32 group applies one scale to `groupSize` register-consecutive
// output values. Check that the first `groupSize` register in-dims of the scale
// layout are all broadcast (zero), i.e. the whole group maps to a single scale.
bool groupSharesSingleScale(const LinearLayout &scaleLL, StringAttr kRegister,
                            int64_t groupSize) {
  assert(llvm::isPowerOf2_64(groupSize));
  if (scaleLL.getInDimSizeLog2(kRegister) < llvm::Log2_64(groupSize))
    return false;
  auto outDims = llvm::to_vector(scaleLL.getOutDimNames());
  return scaleLL.resizeInDim(kRegister, /*newSize=*/groupSize)
      .sublayoutIsZero({kRegister}, outDims);
}

// A v_cvt_scalef32 group converts `groupSize` register-consecutive values with
// a single intrinsic. Check that those values are consecutive along one tensor
// axis, and that the thread holds whole groups.
LogicalResult verifyRegisterConsecutiveGroups(Operation *op,
                                              RankedTensorType type,
                                              int64_t groupSize) {
  assert(llvm::isPowerOf2_64(groupSize));
  if (!type.getEncoding())
    return success();
  if (gpu::getUniqueElemsPerThread(type) % groupSize != 0)
    return op->emitOpError() << "requires a multiple of " << groupSize
                             << " unique values per thread";

  auto notConsecutive = [&]() {
    return op->emitOpError()
           << "requires groups of " << groupSize
           << " register-consecutive values along one tensor axis";
  };

  LinearLayout layout = gpu::toLinearLayout(type);
  auto kRegister = StringAttr::get(op->getContext(), "register");
  if (layout.getInDimSizeLog2(kRegister) < llvm::Log2_64(groupSize))
    return notConsecutive();

  // The first register group must cover an aligned segment along one tensor
  // axis. Other input bits can move or permute the segment without splitting
  // it.
  auto outDims = llvm::to_vector(layout.getOutDimNames());
  LinearLayout group =
      layout.sublayout({kRegister}, outDims).resizeInDim(kRegister, groupSize);
  auto isIdentityAlong = [&](StringAttr dim) {
    LinearLayout identity = LinearLayout::identity1D(groupSize, kRegister, dim);
    return divideLeft(group, identity).has_value();
  };
  if (!llvm::any_of(outDims, isIdentityAlong))
    return notConsecutive();
  return success();
}

// Layout inference must not produce an output layout that splits a
// v_cvt_scale*_pk8 group: the first `groupSize` registers must step one element
// at a time along the scaled axis.
bool keepsPk8GroupsAlongAxis(ArrayRef<int64_t> shape, Attribute enc, int axis,
                             int64_t groupSize) {
  auto layoutEnc = dyn_cast_or_null<gpu::LayoutEncodingTrait>(enc);
  if (!layoutEnc)
    return false;
  LinearLayout layout = gpu::toLinearLayout(shape, layoutEnc);
  auto kRegister = StringAttr::get(enc.getContext(), "register");
  int32_t numBases = llvm::Log2_64(groupSize);
  if (layout.getInDimSizeLog2(kRegister) < numBases)
    return false;
  for (int32_t i = 0; i < numBases; ++i)
    for (auto [dim, v] : llvm::enumerate(layout.getBasis(kRegister, i)))
      if (v != (static_cast<int>(dim) == axis ? (1 << i) : 0))
        return false;
  return true;
}

std::optional<TargetFeatures> getScaledUpcastTarget(Operation *op) {
  auto module = op->getParentOfType<ModuleOp>();
  if (!module)
    return std::nullopt;
  TargetFeatures features = TargetFeatures::fromModuleOp(module);
  if (!features.supportsHwScaledUpcast())
    return std::nullopt;
  return features;
}

LogicalResult verifyScaledUpcastScaleType(Operation *op,
                                          RankedTensorType scaleTy,
                                          const TargetFeatures &features) {
  if (!features.supportsCvtPkScalePk8() ||
      scaleTy.getElementType().isInteger(8) ||
      isa<Float8E8M0FNUType>(scaleTy.getElementType()))
    return success();
  return op->emitOpError()
         << "v_cvt_scale_pk8 requires a raw E8M0 scale in i8, but got "
         << scaleTy.getElementType();
}

// The v_cvt_scale_pk8 lowering upcasts 8 register-consecutive fp4 values with a
// single scale, check that 8 elements in the scale layout are all broadcasts.
bool pk8GroupSharesSingleScale(const LinearLayout &scaleLL,
                               StringAttr kRegister) {
  return groupSharesSingleScale(scaleLL, kRegister, /*groupSize=*/8);
}

// Validates the output/scale shape relationship and returns the number of
// output elements each scale covers along the scaled axis (>= 1), or nullopt if
// the shapes are incompatible. A block of 1 means the scales are expanded to
// the output shape; anything larger means compact scales.
std::optional<int64_t> scaledUpcastFp4ScaleBlock(ScaledUpcastFp4Op op) {
  auto outputShape = op.getOutput().getType().getShape();
  auto scaleShape = op.getScale().getType().getShape();
  int64_t axis = op.getAxis();
  if (axis < 0 || axis >= static_cast<int64_t>(outputShape.size()))
    return std::nullopt;
  if (outputShape.size() != scaleShape.size())
    return std::nullopt;
  int64_t outputAxis = outputShape[axis];
  int64_t scaleAxis = scaleShape[axis];
  if (scaleAxis <= 0 || outputAxis % scaleAxis != 0)
    return std::nullopt;

  return outputAxis / scaleAxis;
}

// Derives the scale layout for `op` given the encoding of its output.
FailureOr<LinearLayout>
inferScaleLayoutForOp(ScaledUpcastFp4Op op, Attribute outputEnc,
                      function_ref<InFlightDiagnostic()> emitError = nullptr) {
  if (!outputEnc || !isa<gpu::LayoutEncodingTrait>(outputEnc)) {
    if (emitError)
      emitError() << "output must carry a distributed layout encoding";
    return failure();
  }
  auto outputLL =
      gpu::toLinearLayout(op.getOutput().getType().getShape(),
                          cast<gpu::LayoutEncodingTrait>(outputEnc));
  return inferScaledUpcastFp4ScaleLayout(
      outputLL, op.getScale().getType().getShape(), op.getAxis(), emitError);
}

std::optional<Attribute>
inferScaledUpcastFp4ScaleEncoding(ScaledUpcastFp4Op op, Attribute outputEnc) {
  auto scaleBlock = scaledUpcastFp4ScaleBlock(op);
  if (!scaleBlock)
    return std::nullopt;
  // Expanded scales have the same axis extent as the output and reuse
  // outputEnc.
  if (*scaleBlock == 1)
    return outputEnc;
  auto scaleLL = inferScaleLayoutForOp(op, outputEnc);
  if (failed(scaleLL))
    return std::nullopt;
  return gpu::LinearEncodingAttr::get(outputEnc.getContext(),
                                      std::move(*scaleLL));
}

LogicalResult verifyScaledUpcastFp4ScaleLayout(ScaledUpcastFp4Op op) {
  RankedTensorType scaleTy = op.getScale().getType();
  auto scaleEnc = scaleTy.getEncoding();
  auto outputEnc = op.getOutput().getType().getEncoding();
  if (!scaleEnc != !outputEnc)
    return op.emitError()
           << "scale and output must both have an encoding, or neither";
  if (!scaleEnc)
    return success();

  auto expectedLL =
      inferScaleLayoutForOp(op, outputEnc, [&]() { return op.emitError(); });
  if (failed(expectedLL))
    return failure();

  // Reduce the scale encoding to one register per distinct scale, so the
  // comparison matches up to redundant register broadcasting (a thread may keep
  // one register per distinct scale rather than replicating it across every
  // output register it covers).
  auto kRegister = StringAttr::get(op.getContext(), "register");
  auto scaleLL = gpu::toLinearLayout(scaleTy.getShape(),
                                     cast<gpu::LayoutEncodingTrait>(scaleEnc))
                     .removeZeroBasesAlongDim(kRegister);
  if (scaleLL != *expectedLL)
    return op.emitError()
           << "scale encoding is not compatible with the inferred scale layout";
  return success();
}

template <typename OpT>
std::optional<int64_t> scaledDowncastScaleBlock(OpT op) {
  auto outputShape = op.getOutput().getType().getShape();
  auto scaleShape = op.getScale().getType().getShape();
  int64_t axis = op.getAxis();
  if (axis < 0 || axis >= static_cast<int64_t>(outputShape.size()) ||
      outputShape.size() != scaleShape.size())
    return std::nullopt;
  for (int64_t dim = 0; dim < static_cast<int64_t>(outputShape.size()); ++dim) {
    if (dim != axis && outputShape[dim] != scaleShape[dim])
      return std::nullopt;
  }
  if (scaleShape[axis] <= 0 || outputShape[axis] % scaleShape[axis] != 0)
    return std::nullopt;
  return outputShape[axis] / scaleShape[axis];
}

template <typename OpT>
std::optional<Attribute> inferScaledDowncastScaleEncoding(OpT op,
                                                          Attribute outputEnc) {
  auto elementsPerScale = scaledDowncastScaleBlock(op);
  if (!elementsPerScale || !outputEnc ||
      !isa<gpu::LayoutEncodingTrait>(outputEnc))
    return std::nullopt;
  // Expanded scales have the same axis extent so we can reuse outputEnc
  if (*elementsPerScale == 1)
    return outputEnc;

  auto outputLL =
      gpu::toLinearLayout(op.getOutput().getType().getShape(),
                          cast<gpu::LayoutEncodingTrait>(outputEnc));
  auto compact =
      OpT::computeScaleLayout(outputLL, op.getAxis(), *elementsPerScale);
  if (!compact)
    return std::nullopt;
  auto kRegister = StringAttr::get(op.getContext(), "register");
  return gpu::LinearEncodingAttr::get(
      op.getContext(), compact->removeZeroBasesAlongDim(kRegister));
}

template <typename OpT>
LogicalResult verifyScaledDowncastScaleLayout(OpT op, int64_t groupSize,
                                              StringRef groupDescription,
                                              StringRef blockDescription) {
  auto scaleTy = op.getScale().getType();
  auto outputTy = op.getOutput().getType();
  auto scaleEnc = scaleTy.getEncoding();
  auto outputEnc = outputTy.getEncoding();
  if (!scaleEnc != !outputEnc)
    return op.emitError()
           << "scale and output must both have an encoding, or neither";
  if (!scaleEnc)
    return success();

  auto elementsPerBlock = scaledDowncastScaleBlock(op);
  if (!elementsPerBlock)
    return op.emitError() << "scale shape is not compatible with the output "
                             "shape along the scaled axis";
  if (*elementsPerBlock == 1)
    return op.emitError()
           << "scaled_downcast requires compact scales along the scaled axis; "
              "expanded scales (one scale per output element) are not "
              "supported";
  if (*elementsPerBlock % groupSize != 0)
    return op.emitError()
           << "each scale block along the scaled axis must cover "
           << blockDescription << ", but got " << *elementsPerBlock
           << " output elements per scale";
  auto outputLL = gpu::toLinearLayout(
      outputTy.getShape(), cast<gpu::LayoutEncodingTrait>(outputEnc));
  auto compact =
      OpT::computeScaleLayout(outputLL, op.getAxis(), *elementsPerBlock);
  if (!compact)
    return op.emitError() << "the scale block along the scaled axis must be a "
                             "power of two";

  auto kRegister = StringAttr::get(op.getContext(), "register");
  if (!groupSharesSingleScale(*compact, kRegister, groupSize))
    return op.emitError()
           << "each v_cvt_scalef32_pk8 group of " << groupDescription
           << " must share a single scale; the scale block along the scaled "
              "axis must be a "
           << blockDescription;

  auto stripRegisters = [&](RankedTensorType type, Attribute enc) {
    return gpu::toLinearLayout(type.getShape(),
                               cast<gpu::LayoutEncodingTrait>(enc))
        .removeZeroBasesAlongDim(kRegister);
  };
  auto actualLayout = stripRegisters(scaleTy, scaleEnc);
  auto expectedLayout = compact->removeZeroBasesAlongDim(kRegister);
  if (actualLayout != expectedLayout)
    return op.emitError()
           << "scale encoding is not compatible with the inferred scale "
              "layout\nexpected: "
           << expectedLayout.toString()
           << "\nactual: " << actualLayout.toString();
  return success();
}

template <typename OpT>
LogicalResult verifyScaledDowncastScaleShapeAndAxis(OpT op,
                                                    RankedTensorType outputTy,
                                                    RankedTensorType scaleTy) {
  auto outputShape = outputTy.getShape();
  auto scaleShape = scaleTy.getShape();
  if (outputShape.size() != scaleShape.size())
    return op.emitError() << "scale and output must have the same rank";

  int64_t axis = op.getAxis();
  int64_t rank = outputTy.getRank();
  if (axis < 0 || axis >= rank)
    return op.emitError() << "axis out of range: " << axis << " for rank "
                          << rank;

  for (int64_t dim = 0; dim < rank; ++dim) {
    if (dim == axis)
      continue;
    if (outputShape[dim] != scaleShape[dim])
      return op.emitError()
             << "scale and output must match on non-axis dimensions";
  }
  if (scaleShape[axis] <= 0 || outputShape[axis] % scaleShape[axis] != 0)
    return op.emitError() << "expected output.shape[axis] to be divisible by "
                             "scale.shape[axis], but got output["
                          << axis << "]=" << outputShape[axis] << ", scale["
                          << axis << "]=" << scaleShape[axis];
  return success();
}

} // namespace

FailureOr<LinearLayout>
inferScaledUpcastFp4ScaleLayout(const LinearLayout &outputLL,
                                ArrayRef<int64_t> scaleShape, int64_t axis,
                                function_ref<InFlightDiagnostic()> emitError) {
  auto *ctx = outputLL.getOutDimNames().begin()->getContext();
  auto fail = [&](const llvm::Twine &reason) {
    if (emitError)
      emitError() << reason;
    return failure();
  };

  int64_t rank = outputLL.getNumOutDims();
  if (axis < 0 || axis >= rank ||
      rank != static_cast<int64_t>(scaleShape.size()))
    return fail("scaled axis or scale rank is out of range for the output");

  auto axisDim = StringAttr::get(ctx, llvm::formatv("dim{0}", axis).str());
  if (!outputLL.hasOutDim(axisDim))
    return fail("output layout has no dimension for the scaled axis");

  int64_t outputExtent = outputLL.getOutDimSize(axisDim);
  int64_t scaleExtent = scaleShape[axis];
  if (scaleExtent <= 0 || outputExtent % scaleExtent != 0)
    return fail("expected output.shape[axis] to be divisible by "
                "scale.shape[axis]");

  // An `elementsPerScale` of 1 means the scales are expanded to the output
  // shape; anything larger means compact scales.
  int64_t elementsPerScale = outputExtent / scaleExtent;
  auto scaleLL =
      ScaledUpcastFp4Op::computeScaleLayout(outputLL, axis, elementsPerScale);
  if (!scaleLL)
    return fail("could not derive a scale layout from the output layout");

  auto kRegister = StringAttr::get(ctx, "register");
  // Compact scales: the 8 register-consecutive fp4 of a v_cvt_scale_pk8 group
  // must share a single scale; otherwise the lowering has no single held scale
  // to apply to the group (e.g. a group that spans two scale blocks along the
  // scaled axis, or one that crosses rows of a non-scaled dim).
  if (elementsPerScale > 1 && !pk8GroupSharesSingleScale(*scaleLL, kRegister))
    return fail("the 8 elements of a v_cvt_scale_pk8 group would not share a "
                "single scale; the scaled axis must place 8 register-"
                "consecutive elements within one scale block");

  // Drop the broadcast register bases so the layout keeps a single register per
  // distinct scale value.
  return scaleLL->removeZeroBasesAlongDim(kRegister);
}

// Derive the layout of a scale tensor from an output layout. A compact scale
// holds a single value per `elementsPerScale` consecutive output elements
// along `axis`, so the scale that an output element at coordinate `k` needs is
// `scale[..., k / elementsPerScale, ...]`, i.e. the output coordinate with its
// low `log2(elementsPerScale)` bits dropped (right-shifted). Output positions
// that fall inside the same scale tile map to the same scale and so collapse to
// broadcast (zero) bases along the scaled axis. `elementsPerScale` must be a
// power of two.
std::optional<LinearLayout>
computeScaledCastScaleLayout(const LinearLayout &outputLayout, int64_t axis,
                             int64_t elementsPerScale) {
  // For expanded scales the scale layout is the same as the output layout.
  if (elementsPerScale == 1)
    return outputLayout;
  if (elementsPerScale <= 0 || !llvm::isPowerOf2_64(elementsPerScale))
    return std::nullopt;

  auto ctx = outputLayout.getOutDimNames().begin()->getContext();
  auto axisDim = StringAttr::get(ctx, llvm::formatv("dim{0}", axis).str());

  if (!outputLayout.hasOutDim(axisDim) ||
      outputLayout.getOutDimSize(axisDim) % elementsPerScale != 0)
    return std::nullopt;

  // Build a `divisor` map from output coordinates to scale coordinates that
  // floor-divides (right shift) the scaled axis by `elementsPerScale` and
  // leaves every other dimension unchanged (identity).
  LinearLayout scaleDivisor = LinearLayout::empty();
  for (StringAttr outDim : outputLayout.getOutDimNames()) {
    int32_t size = outputLayout.getOutDimSize(outDim);
    if (outDim != axisDim) {
      scaleDivisor *= LinearLayout::identity1D(size, outDim, outDim);
      continue;
    }

    // floor-divide the scaled axis by elementsPerScale: drop the low
    // log2(elementsPerScale) bits, shift the remaining bits down.
    scaleDivisor *=
        LinearLayout::zeros1D(elementsPerScale, outDim, outDim) *
        LinearLayout::identity1D(size / elementsPerScale, outDim, outDim);
  }

  // Compose the divisor with the output layout to get the scale layout. For
  // each input it yields the scale coordinate that the output element at that
  // input needs.
  return outputLayout.compose(scaleDivisor);
}

std::optional<LinearLayout>
ScaledUpcastFp4Op::computeScaleLayout(const LinearLayout &outputLayout,
                                      int64_t axis, int64_t elementsPerScale) {
  return computeScaledCastScaleLayout(outputLayout, axis, elementsPerScale);
}

std::optional<LinearLayout>
ScaledDowncastFp4Op::computeScaleLayout(const LinearLayout &outputLayout,
                                        int64_t axis, int64_t pairsPerScale) {
  return computeScaledCastScaleLayout(outputLayout, axis, pairsPerScale);
}

std::optional<LinearLayout> ScaledDowncastFp8Op::computeScaleLayout(
    const LinearLayout &outputLayout, int64_t axis, int64_t elementsPerScale) {
  return computeScaledCastScaleLayout(outputLayout, axis, elementsPerScale);
}

LogicalResult ExtractSliceOp::verify() {
  // Basic type/rank checks.
  auto srcTypeVal = getSource().getType();
  auto dstTypeVal = getResult().getType();
  auto srcTy = mlir::cast<RankedTensorType>(srcTypeVal);
  auto dstTy = mlir::cast<RankedTensorType>(dstTypeVal);

  auto srcElm = getElementTypeOrSelf(srcTy);
  auto resElm = getElementTypeOrSelf(dstTy);
  if (srcElm != resElm)
    return emitError("result element type must match source element type");
  if (srcTy.getRank() != dstTy.getRank())
    return emitError("result rank must be equal to source rank");
  if (!isa<triton::gpu::DistributedEncodingTrait>(srcTy.getEncoding()))
    return emitOpError("requires a distributed source layout");
  if (!isa<triton::gpu::DistributedEncodingTrait>(dstTy.getEncoding()))
    return emitOpError("requires a distributed result layout");

  // Per-dimension shape/offset checks
  auto srcShape = srcTy.getShape();
  auto dstShape = dstTy.getShape();
  auto offsets = getStaticOffsets();
  size_t rank = srcShape.size();

  auto failDim = [&](StringRef msg, int i) -> LogicalResult {
    return emitError(msg) << " at dimension " << i;
  };

  for (size_t i = 0; i < rank; ++i) {
    if (offsets[i] < 0)
      return failDim("offset must be non-negative", i);
    if (dstShape[i] > srcShape[i])
      return failDim("result shape cannot exceed source shape", i);
    if (offsets[i] + dstShape[i] > srcShape[i])
      return failDim("invalid offset", i);
  }

  auto linearLayoutSrc = triton::gpu::toLinearLayout(srcTy);
  auto linearLayoutDst = triton::gpu::toLinearLayout(dstTy);
  auto ctx = srcTy.getContext();

  auto getBases = [&](StringRef name) {
    auto key = StringAttr::get(ctx, name);
    return std::pair{linearLayoutSrc.getBases().lookup(key),
                     linearLayoutDst.getBases().lookup(key)};
  };

  StringAttr kReg = StringAttr::get(ctx, "register");
  auto dstRegBases = linearLayoutDst.getBases().lookup(kReg);

  int dstRegCount = 1 << dstRegBases.size();
  SmallVector<Value> resultVals;

  // Algorithm:
  // 1. for every dst register
  // 2.   get dst element coordinates relative to tile start
  // 3.   add coordinates of tile start relative to parent tensor
  // 4.   check if exists source register which holds dst value

  // 1. for every dst register
  for (int regId = 0; regId < dstRegCount; ++regId) {
    // 2.   get dst element coordinates relative to tile start
    auto elemCoords = mlir::triton::AMD::getElemCoordinatesFromRegisters(
        linearLayoutDst, regId, ctx);
    // 3.   add coordinates of tile start relative to parent tensor

    for (int i = 0; i < rank; ++i)
      elemCoords[i].second += offsets[i];

    // 4.   check if exists source register which holds dst value
    std::optional<int> srcReg = mlir::triton::AMD::getRegFromCoordinates(
        linearLayoutSrc, elemCoords, ctx);

    if (!srcReg.has_value()) {
      std::string msg;
      llvm::raw_string_ostream os(msg);
      os << "No source register holds the element for destination index "
         << getStringFromCoords(elemCoords);
      return emitError(os.str());
    }
  }

  auto [laneSrc, laneDst] = getBases("lane");
  auto [warpSrc, warpDst] = getBases("warp");
  if (laneSrc != laneDst || warpSrc != warpDst) {
    return emitError("Lane and warp dim basis must match between source and "
                     "destination layout.");
  }

  return success();
}

// This pattern optimizes the combination of extract_slice and concat
// operations. When extract_slice is used to extract a portion that exactly
// matches one of the original tensors concatenated by a concat operation, we
// can eliminate extract_slice op and use the original tensor directly.
struct CanonicalizeExtractSliceAndConcat
    : public mlir::OpRewritePattern<amdgpu::ExtractSliceOp> {
  using OpRewritePattern::OpRewritePattern;

  mlir::LogicalResult
  matchAndRewrite(amdgpu::ExtractSliceOp op,
                  PatternRewriter &rewriter) const override {
    // Try to match preceding Concat op
    auto concatOp = op.getSource().getDefiningOp<amdgpu::ConcatOp>();
    if (!concatOp)
      return failure();

    auto offset = op.getStaticOffsets();
    auto sliceResult = op.getResult();
    auto sliceResultType = sliceResult.getType();
    RankedTensorType dstType =
        cast<RankedTensorType>(concatOp.getResult().getType());
    auto dstShape = dstType.getShape();

    auto concatItem = concatOp.getSources().front();
    auto concatItemType = dyn_cast<RankedTensorType>(concatItem.getType());
    if (!concatItemType)
      return failure();

    if (sliceResultType != concatItemType)
      return failure();

    // Calculate which concat operand contains our slice
    auto srcShape = concatItemType.getShape();
    auto rank = srcShape.size();
    for (auto [dimOffset, dimSize] : llvm::zip_equal(offset, srcShape)) {
      if (dimOffset % dimSize != 0)
        return failure();
    }
    std::vector<unsigned> defaultOrder(rank);
    std::iota(defaultOrder.rbegin(), defaultOrder.rend(), 0);

    // Convert multidimensional offset to concat operand index
    auto multiDimSrcIdx = LLVM::AMD::multiDimElementwise<int64_t, int64_t>(
        offset, srcShape, std::divides<unsigned>());
    auto srcToDstShape = LLVM::AMD::multiDimElementwise<int64_t, int64_t>(
        dstShape, srcShape, std::divides<unsigned>());
    auto linearSrcIdx =
        linearizeIndices(multiDimSrcIdx, srcToDstShape, defaultOrder);

    // Replace extract_slice with the concat operand
    assert(linearSrcIdx < concatOp->getNumOperands() &&
           "concat index must be in bounds");
    Value concreteConcatItem = concatOp->getOperand(linearSrcIdx);
    rewriter.replaceOp(op, concreteConcatItem);

    return success();
  }
};

void ExtractSliceOp::getCanonicalizationPatterns(
    mlir::RewritePatternSet &patterns, mlir::MLIRContext *context) {
  patterns.add<CanonicalizeExtractSliceAndConcat>(context);
}

LogicalResult InThreadTransposeOp::verify() {
  auto srcTy = getSrc().getType();
  auto dstTy = getResult().getType();
  if (srcTy.getElementType() != dstTy.getElementType()) {
    return emitOpError("Expect input and output tensor to have same dtype");
  }

  auto shape = srcTy.getShape();
  if (shape != dstTy.getShape()) {
    return emitOpError("Expect equal input and output shapes");
  }

  if (shape.size() != 2) {
    return emitOpError("Expect 2d tensor");
  }

  auto srcEncoding = dyn_cast<BlockedEncodingAttr>(srcTy.getEncoding());
  if (!srcEncoding) {
    return emitOpError("Expect input tensor in Blocked encoding");
  }

  auto expectedLinearLayout = deduceOutputLayout(shape, srcEncoding);
  auto dstLinearLayout = triton::gpu::toLinearLayout(dstTy);
  if (dstLinearLayout != expectedLinearLayout) {
    return emitOpError(
        "Expect output layout to be transposed per thread: " +
        expectedLinearLayout.toString() +
        "\nGot following dst layout: " + dstLinearLayout.toString());
  }
  return success();
}

LinearLayout
InThreadTransposeOp::deduceOutputLayout(ArrayRef<int64_t> shape,
                                        gpu::BlockedEncodingAttr srcEncoding) {
  auto srcLL = srcEncoding.toLinearLayout(shape);
  SmallVector<unsigned> newRegOrder(srcEncoding.getOrder());
  int rank = shape.size();
  assert(rank == 2 && "InThreadTransposeOp do not support non 2d tensors yet");
  std::swap(newRegOrder[rank - 2], newRegOrder[rank - 1]);

  // Make in-register transposed tile
  SmallVector<unsigned> sizePerThread{srcEncoding.getSizePerThread()};
  // Trim sizePerThread to tensor shape,
  // to ensure deduced layout does not refer to elements outside of tensor
  for (int i = 0; i < rank; ++i) {
    sizePerThread[i] =
        std::min(sizePerThread[i], static_cast<unsigned>(shape[i]));
  }
  auto ctx = srcEncoding.getContext();
  auto regDimName = StringAttr::get(ctx, "register");
  auto inThreadTransposedTile =
      identityStandardND(regDimName, sizePerThread, newRegOrder);
  // make sure basis in same order as in srcLayout
  SmallVector<StringAttr> outDimNames(srcLL.getOutDimNames());
  inThreadTransposedTile = inThreadTransposedTile.transposeOuts(outDimNames);

  // Copy original bases, and replace register tile with transposed one
  LinearLayout::BasesT bases = srcLL.getBases();
  auto &regBase = *bases.find(regDimName);
  int regBasesTransposed = inThreadTransposedTile.getInDimSizeLog2(regDimName);
  for (int baseIdx = 0; baseIdx < regBasesTransposed; ++baseIdx)
    regBase.second[baseIdx] =
        inThreadTransposedTile.getBasis(regDimName, baseIdx);

  LinearLayout transposedLL(bases, SmallVector<StringAttr>(outDimNames));
  return transposedLL;
}

std::optional<LinearLayout>
ScaledUpcastFp6Op::computeScaleLayout(const LinearLayout &outputLayout,
                                      int64_t axis, int64_t elementsPerScale) {
  return computeScaledCastScaleLayout(outputLayout, axis, elementsPerScale);
}

static LogicalResult verifyScaledUpcastFp6Layouts(ScaledUpcastFp6Op op) {
  auto inputTy = op.getInput().getType();
  auto outputTy = op.getOutput().getType();
  auto scaleTy = op.getScale().getType();
  auto inputEnc = inputTy.getEncoding();
  auto outputEnc = outputTy.getEncoding();
  auto scaleEnc = scaleTy.getEncoding();
  if (!inputEnc && !outputEnc && !scaleEnc)
    return success();
  if (!isa_and_nonnull<gpu::DistributedEncodingTrait>(inputEnc) ||
      !isa_and_nonnull<gpu::DistributedEncodingTrait>(outputEnc) ||
      !isa_and_nonnull<gpu::DistributedEncodingTrait>(scaleEnc))
    return op.emitOpError(
        "input, output and scale must all carry distributed encodings");

  auto *ctx = op.getContext();
  auto kReg = StringAttr::get(ctx, "register");
  auto kAxis = standardOutDimNames(ctx, outputTy.getRank())[op.getAxis()];
  auto outLL = gpu::toLinearLayout(outputTy).removeZeroBasesAlongDim(kReg);
  if (!outLL.isRadix2())
    return op.emitOpError("requires a radix-2 output layout");
  int32_t k = outLL.getOutDimSize(kAxis);
  auto remainder = divideLeft(outLL, LinearLayout::identity1D(k, kReg, kAxis));
  if (!remainder)
    return op.emitOpError(
        "requires the full scaled axis to be register-consecutive within "
        "each thread");

  auto bases = remainder->getBases();
  auto radices = remainder->getInputRadices();
  std::vector<std::vector<int32_t>> regBases;
  std::vector<int32_t> regRadices;
  auto addAxisDigit = [&](int32_t weight, int32_t radix) {
    std::vector<int32_t> basis(outLL.getNumOutDims(), 0);
    basis[outLL.getOutDimIndex(kAxis)] = weight;
    regBases.push_back(std::move(basis));
    regRadices.push_back(radix);
  };
  for (int32_t weight = 1; weight < k / 4; weight *= 2)
    addAxisDigit(weight, 2);
  addAxisDigit(k / 4, 3);
  llvm::append_range(regBases, bases.lookup(kReg));
  llvm::append_range(regRadices, radices.lookup(kReg));
  bases[kReg] = std::move(regBases);
  radices[kReg] = std::move(regRadices);
  auto packedDims = outLL.getOutDims();
  for (auto &[dim, size] : packedDims)
    if (dim == kAxis)
      size = (k / 4) * 3;
  auto expectedInput =
      LinearLayout::tryCreate(std::move(bases), std::move(radices), packedDims,
                              /*requireSurjective=*/true);
  if (!expectedInput || gpu::toLinearLayout(inputTy).removeZeroBasesAlongDim(
                            kReg) != *expectedInput)
    return op.emitOpError(
        "packed input layout is incompatible with register-consecutive "
        "FP6 output ownership");

  auto expectedScale = ScaledUpcastFp6Op::computeScaleLayout(
      outLL, op.getAxis(), /*elementsPerScale=*/32);
  if (!expectedScale ||
      gpu::toLinearLayout(scaleTy).removeZeroBasesAlongDim(kReg) !=
          expectedScale->removeZeroBasesAlongDim(kReg))
    return op.emitOpError(
        "scale encoding is not compatible with the inferred FP6 scale "
        "layout");
  return success();
}

LogicalResult ScaledUpcastFp6Op::verify() {
  RankedTensorType inputTy = getInput().getType();
  RankedTensorType outputTy = getOutput().getType();
  RankedTensorType scaleTy = getScale().getType();
  int64_t axis = getAxis();
  int64_t rank = outputTy.getRank();
  if (axis < 0 || axis >= rank)
    return emitError() << "axis out of range: " << getAxis() << " for rank "
                       << rank;
  if (getEbits() != 2 && getEbits() != 3)
    return emitError() << "ebits must be 2 (e2m3) or 3 (e3m2)";
  if (inputTy.getRank() != rank || scaleTy.getRank() != rank)
    return emitError() << "input, scale and output must have the same rank";
  if (!inputTy.hasStaticShape() || !outputTy.hasStaticShape() ||
      !scaleTy.hasStaticShape())
    return emitError() << "input, scale and output must have static shapes";
  auto hasNonPositiveDim = [](RankedTensorType ty) {
    return llvm::any_of(ty.getShape(), [](int64_t size) { return size <= 0; });
  };
  if (hasNonPositiveDim(inputTy) || hasNonPositiveDim(outputTy) ||
      hasNonPositiveDim(scaleTy))
    return emitError()
           << "input, scale and output must have positive dimensions";
  for (int64_t dim = 0; dim < rank; ++dim) {
    if (dim == axis) {
      if (outputTy.getShape()[dim] % 16 != 0 ||
          inputTy.getShape()[dim] != (outputTy.getShape()[dim] / 4) * 3)
        return emitError() << "expected input.shape[axis] to be 3/4 of "
                              "output.shape[axis] with output divisible by 16";
      if (outputTy.getShape()[dim] % 32 != 0 ||
          scaleTy.getShape()[dim] != outputTy.getShape()[dim] / 32)
        return emitError() << "expected one scale per 32 output values";
      continue;
    }
    if (inputTy.getShape()[dim] != outputTy.getShape()[dim] ||
        scaleTy.getShape()[dim] != outputTy.getShape()[dim])
      return emitError() << "input, scale and output must match on non-axis "
                            "dimensions";
  }
  return verifyScaledUpcastFp6Layouts(*this);
}

LogicalResult ScaledUpcastFp4Op::verify() {
  RankedTensorType inputTy = getInput().getType();
  RankedTensorType outputTy = getOutput().getType();
  RankedTensorType scaleTy = getScale().getType();
  auto outputShape = outputTy.getShape();
  auto scaleShape = scaleTy.getShape();
  if (outputShape.size() != scaleShape.size())
    return emitError() << "scale and output must have the same rank";

  int64_t axis = getAxis();
  int64_t rank = outputTy.getRank();
  if (axis < 0 || axis >= rank)
    return emitError() << "axis out of range: " << getAxis() << " for rank "
                       << rank;

  for (int64_t dim = 0; dim < rank; ++dim) {
    if (dim == axis)
      continue;
    if (outputShape[dim] != scaleShape[dim])
      return emitError()
             << "scale and output must match on non-axis dimensions";
  }
  if (scaleShape[axis] <= 0 || outputShape[axis] % scaleShape[axis] != 0)
    return emitError() << "expected output.shape[axis] to be divisible by "
                          "scale.shape[axis], but got output["
                       << axis << "]=" << outputShape[axis] << ", scale["
                       << axis << "]=" << scaleShape[axis];

  if (failed(verifyScaledUpcastFp4ScaleLayout(*this)))
    return failure();

  if (failed(mlir::triton::gpu::Fp4ToFpOp::verifyFp4ToFp(*this, inputTy,
                                                         outputTy, getAxis())))
    return failure();

  auto features = getScaledUpcastTarget(*this);
  if (!features)
    return success();
  if (failed(verifyScaledUpcastScaleType(*this, scaleTy, *features)))
    return failure();
  return verifyRegisterConsecutiveGroups(*this, outputTy, /*groupSize=*/8);
}

Attribute ScaledUpcastFp4Op::inferDstEncoding(unsigned opIdx,
                                              Attribute srcEnc) {
  // The layout of scale is either identical to the output or a quotient along
  // the scaled axis (compact scales).
  if (opIdx == 1) {
    auto scaleEnc = inferScaledUpcastFp4ScaleEncoding(*this, srcEnc);
    return scaleEnc.value_or(Attribute());
  }
  Attribute dstEnc;
  auto shape = getOutput().getType().getShape();

  auto iface =
      srcEnc.getDialect()
          .getRegisteredInterface<triton::DialectInferLayoutInterface>();
  // Given the fp4 operand is packed, we can reuse the infer utility of
  // Fp4ToFpOp
  auto result =
      iface->inferFp4ToFpOpEncoding(shape, getAxis(), srcEnc, dstEnc,
                                    /*fwdInference*/ true, std::nullopt);
  assert(succeeded(result));
  if (getScaledUpcastTarget(*this) &&
      !keepsPk8GroupsAlongAxis(shape, dstEnc, getAxis(), /*groupSize=*/8))
    return {};
  return dstEnc;
}

Attribute ScaledUpcastFp4Op::inferSrcEncoding(unsigned opIdx,
                                              Attribute dstEnc) {
  if (getScaledUpcastTarget(*this) &&
      !keepsPk8GroupsAlongAxis(getOutput().getType().getShape(), dstEnc,
                               getAxis(), /*groupSize=*/8))
    return {};
  // The layout of scale is either identical to the output or a quotient along
  // the scaled axis (compact scales).
  if (opIdx == 1) {
    auto scaleEnc = inferScaledUpcastFp4ScaleEncoding(*this, dstEnc);
    return scaleEnc.value_or(Attribute());
  }
  Attribute srcEnc;
  auto shape = getOutput().getType().getShape();

  auto iface =
      dstEnc.getDialect()
          .getRegisteredInterface<triton::DialectInferLayoutInterface>();
  // Given the fp4 operand is packed, we can reuse the infer utility of
  // Fp4ToFpOp
  if (succeeded(iface->inferFp4ToFpOpEncoding(shape, getAxis(), dstEnc, srcEnc,
                                              /*fwdInference*/ false,
                                              std::nullopt))) {
    return srcEnc;
  }
  return {};
}

LogicalResult ScaledDowncastFp4Op::verify() {
  RankedTensorType inputTy = getInput().getType();
  RankedTensorType outputTy = getOutput().getType();
  RankedTensorType scaleTy = getScale().getType();
  if (failed(verifyScaledDowncastScaleShapeAndAxis(*this, outputTy, scaleTy)))
    return failure();

  if (failed(verifyScaledDowncastScaleLayout(
          *this, /*groupSize=*/4, /*groupDescription=*/"8 fp4 values",
          /*blockDescription=*/"a multiple of 8 fp4 values (4 packed bytes)")))
    return failure();

  // Reuse fp4tofp verifier for packed/unpacked relationship
  return mlir::triton::gpu::Fp4ToFpOp::verifyFp4ToFp(*this, outputTy, inputTy,
                                                     getAxis());
}

Attribute ScaledDowncastFp4Op::inferDstEncoding(unsigned opIdx,
                                                Attribute srcEnc) {
  // The scale layout is a quotient of the output along the scaled axis
  if (opIdx == 1) {
    if (auto scaleEnc = inferScaledDowncastScaleEncoding(*this, srcEnc))
      return *scaleEnc;
    return {};
  }
  // opIdx == 0: infer the packed output encoding from the unpacked input.
  Attribute dstEnc;
  auto shape = getInput().getType().getShape();

  auto iface =
      srcEnc.getDialect()
          .getRegisteredInterface<triton::DialectInferLayoutInterface>();
  if (succeeded(iface->inferFp4ToFpOpEncoding(shape, getAxis(), srcEnc, dstEnc,
                                              /*fwdInference=*/false,
                                              std::nullopt)) &&
      keepsPk8GroupsAlongAxis(getOutput().getType().getShape(), dstEnc,
                              getAxis(), /*groupSize=*/4)) {
    return dstEnc;
  }
  return {};
}

Attribute ScaledDowncastFp4Op::inferSrcEncoding(unsigned opIdx,
                                                Attribute dstEnc) {
  if (!keepsPk8GroupsAlongAxis(getOutput().getType().getShape(), dstEnc,
                               getAxis(), /*groupSize=*/4))
    return {};
  // The scale layout is a quotient of the output along the scaled axis
  if (opIdx == 1) {
    if (auto scaleEnc = inferScaledDowncastScaleEncoding(*this, dstEnc)) {
      return *scaleEnc;
    }
  }
  // opIdx == 0: infer the unpacked input encoding from the packed output.
  Attribute srcEnc;
  auto shape = getInput().getType().getShape();

  auto iface =
      dstEnc.getDialect()
          .getRegisteredInterface<triton::DialectInferLayoutInterface>();
  if (succeeded(iface->inferFp4ToFpOpEncoding(shape, getAxis(), dstEnc, srcEnc,
                                              /*fwdInference=*/true,
                                              std::nullopt))) {
    return srcEnc;
  }
  return {};
}

Attribute ScaledUpcastFp8Op::inferDstEncoding(unsigned opIdx,
                                              Attribute srcEnc) {
  return srcEnc;
}

Attribute ScaledUpcastFp8Op::inferSrcEncoding(unsigned opIdx,
                                              Attribute dstEnc) {
  return dstEnc;
}

LogicalResult PackedDot2Op::verify() {
  Type inputType = getInputType();
  if (!inputType.isF16() && !inputType.isBF16())
    return emitError() << "input_type must be f16 or bf16, got " << inputType;
  return success();
}

LogicalResult ScaledUpcastFp8Op::verify() {
  auto features = getScaledUpcastTarget(*this);
  if (!features)
    return success();
  // Strict arch has no Block16 support. To use native instructions, lane
  // pairs n and n+16 must have the same scale value. Otherwise, lowering
  // handles it.
  if (features->supportsCvtPkScalePk8Upcast() &&
      !features->supportsCvtPkScalePk8Block16()) {
    RankedTensorType scaleTy = getScale().getType();
    LinearLayout scaleLL = triton::gpu::toLinearLayout(scaleTy);
    auto kLane = StringAttr::get(scaleTy.getContext(), "lane");
    constexpr int kLane16Pos = 4;
    bool broadcast = scaleLL.getInDimSizeLog2(kLane) <= kLane16Pos;
    if (!broadcast) {
      ArrayRef<int32_t> basis16 = scaleLL.getBasis(kLane, kLane16Pos);
      broadcast = llvm::all_of(basis16, [](int32_t v) { return v == 0; });
    }
    if (!broadcast)
      return success();
  }
  if (failed(
          verifyScaledUpcastScaleType(*this, getScale().getType(), *features)))
    return failure();
  int64_t groupSize = features->supportsCvtPkScalePk8() ? 8 : 4;
  return verifyRegisterConsecutiveGroups(*this, getOutput().getType(),
                                         groupSize);
}

LogicalResult ScaledDowncastFp8Op::verify() {
  RankedTensorType inputTy = getInput().getType();
  RankedTensorType outputTy = getOutput().getType();
  auto inputShape = inputTy.getShape();
  auto outputShape = outputTy.getShape();

  // fp8 downcast is elementwise: input and output share shape (and encoding).
  if (inputShape != outputShape)
    return emitError() << "input and output must have the same shape";
  if (inputTy.getEncoding() != outputTy.getEncoding())
    return emitError() << "input and output must have the same encoding";
  if (bool(getScale()) == bool(getScaleConst()))
    return emitError() << "requires exactly one of a scale operand or "
                          "scale_const";
  if (auto scaleConst = getScaleConst()) {
    // 0xFF is the E8M0 NaN encoding.
    if (*scaleConst == 0xFF)
      return emitError() << "scale_const must be a finite E8M0 scale";
    return success();
  }
  RankedTensorType scaleTy = getScale().getType();
  if (failed(verifyScaledDowncastScaleShapeAndAxis(*this, outputTy, scaleTy)))
    return failure();

  return verifyScaledDowncastScaleLayout(
      *this, /*groupSize=*/8,
      /*groupDescription=*/"8 elements",
      /*blockDescription=*/"a multiple of 8 elements");
}

Attribute ScaledDowncastFp8Op::inferDstEncoding(unsigned opIdx,
                                                Attribute srcEnc) {
  if (opIdx == 1) {
    if (!getScale())
      return {};
    if (auto scaleEnc = inferScaledDowncastScaleEncoding(*this, srcEnc))
      return *scaleEnc;
    return {};
  }
  return srcEnc;
}

Attribute ScaledDowncastFp8Op::inferSrcEncoding(unsigned opIdx,
                                                Attribute dstEnc) {
  if (opIdx == 1) {
    if (!getScale())
      return {};
    if (auto scaleEnc = inferScaledDowncastScaleEncoding(*this, dstEnc)) {
      return *scaleEnc;
    }
  }
  return dstEnc;
}

LogicalResult ConcatOp::verify() {
  auto sources = getSources();
  auto result = getResult();

  auto srcType = cast<RankedTensorType>(sources.front().getType());
  auto dstType = cast<RankedTensorType>(result.getType());

  auto srcShape = srcType.getShape();
  auto dstShape = dstType.getShape();
  unsigned rank = srcShape.size();

  // 1) Shape related checks.
  if (rank != dstShape.size())
    return emitError()
           << "Source and destination tensors must have the same rank.";

  unsigned numTiles = 1;
  for (int i = 0; i < rank; ++i) {
    if (dstShape[i] % srcShape[i] != 0)
      return emitError() << "Source and destination tensor shapes don't match.";
    numTiles *= dstShape[i] / srcShape[i];
  }

  if (numTiles != sources.size())
    return emitError() << "Number of source tiles (" << sources.size()
                       << ") doesn't match required count (" << numTiles
                       << ").";

  // 2) Check that all sources have same type and element type match.
  for (auto src : sources) {
    auto curr = dyn_cast<RankedTensorType>(src.getType());
    if (curr != srcType)
      return emitError() << "All sources must have identical tensor types.";
  }

  if (dstType.getElementType() != srcType.getElementType())
    return emitError()
           << "Element types of sources and destination must match.";

  auto srcEncoding = srcType.getEncoding();
  auto dstEncoding = dstType.getEncoding();
  if (!srcEncoding != !dstEncoding)
    return emitError(
        "sources and result must both have an encoding, or neither");
  if (!srcEncoding)
    return success();

  auto linearLayoutSrc = triton::gpu::toLinearLayout(srcType);
  auto linearLayoutDst = triton::gpu::toLinearLayout(dstType);
  auto ctx = srcType.getContext();

  auto getBases = [&](StringRef name) {
    auto key = StringAttr::get(ctx, name);
    return std::pair{linearLayoutSrc.getBases().lookup(key),
                     linearLayoutDst.getBases().lookup(key)};
  };

  StringAttr kReg = StringAttr::get(ctx, "register");
  auto dstRegBases = linearLayoutDst.getBases().lookup(kReg);
  int dstRegCount = 1 << dstRegBases.size();

  // Algorithm:
  // 1. for all elements in dst tensor
  // 2.   get dst value location in tensor
  // 3.   find, which input tile holds the dst value
  // 4.   subtract dst coordinates and start coordinates of the tile
  // 5.   check if exist source register which holds dst value

  // 1. for all elements in dst tensor
  for (int regId = 0; regId < dstRegCount; ++regId) {
    // 2.   get dst value location in tensor
    auto elemCoords = mlir::triton::AMD::getElemCoordinatesFromRegisters(
        linearLayoutDst, regId, ctx);
    auto elemCoordsArray = llvm::to_vector(llvm::make_second_range(elemCoords));

    // 3.   find, which input tile holds the dst value
    auto multiDimOperandIdx = LLVM::AMD::multiDimElementwise<int32_t, int64_t>(
        elemCoordsArray, srcShape, std::divides<unsigned>());
    // 4.   subtract dst coordinates and start coordinates of the tile

    for (int dim = 0; dim < rank; ++dim)
      elemCoords[dim].second -= multiDimOperandIdx[dim] * srcShape[dim];

    std::optional<int> srcReg = mlir::triton::AMD::getRegFromCoordinates(
        linearLayoutSrc, elemCoords, ctx);
    // 5.   check if exist source register which holds dst value

    if (!srcReg.has_value()) {
      auto coordsStr = getStringFromCoords(elemCoords);
      std::string msg =
          "No source register holds the element for destination index " +
          coordsStr;
      return emitError(msg);
    }
  }

  auto [laneSrc, laneDst] = getBases("lane");
  auto [warpSrc, warpDst] = getBases("warp");
  if (laneSrc != laneDst || warpSrc != warpDst) {
    return emitError("Lane and warp dim basis must match between source and "
                     "destination layout.");
  }

  return success();
}

// The legacy cache modifiers imply an architecture-specific scope, so they
// can't be combined with an explicit `scope`.
static LogicalResult
verifyBufferAccessPolicy(Operation *op, Attribute cachePolicy,
                         std::optional<triton::MemSyncScope> scope,
                         triton::CachePolicyOperation operation) {
  if (failed(triton::verifyCachePolicy(op, cachePolicy, operation)))
    return failure();
  if (scope && isa_and_nonnull<triton::CachePolicyAttr>(cachePolicy))
    return op->emitOpError("a cache modifier can't be combined with scope");
  // On gfx12, TH 3 at system scope encodes a cache bypass, not last use.
  if (auto gfx12Policy = dyn_cast_if_present<CachePolicyGfx12Attr>(cachePolicy);
      gfx12Policy && gfx12Policy.getTemporal() == TemporalHintGfx12::LastUse &&
      scope == triton::MemSyncScope::SYSTEM)
    return op->emitOpError(
        "the last_use temporal hint can't be combined with the sys scope");
  return success();
}

// TDM ops take a gfx12 cache policy and scope like buffer ops, or a legacy
// cache modifier, which implies its own scope.
static LogicalResult
verifyTDMAccessPolicy(Operation *op, triton::CacheModifier cache,
                      Attribute cachePolicy,
                      std::optional<triton::MemSyncScope> scope,
                      triton::CachePolicyOperation operation) {
  if (cache != triton::CacheModifier::NONE && (cachePolicy || scope))
    return op->emitOpError(
        "a cache modifier can't be combined with a cache policy or scope");
  return verifyBufferAccessPolicy(op, cachePolicy, scope, operation);
}

LogicalResult MakeBufferDescOp::verify() {
  if (triton::getAddressSpace(getBase().getType()) !=
      triton::PtrAddrSpace::Global)
    return emitOpError("requires a global address space base");
  return success();
}

// A tensor scalar offset gives each element its own value, so it must match
// the offsets element for element.
static LogicalResult verifyBufferScalarOffset(Operation *op, Value soffset,
                                              Value offsets) {
  if (soffset && isa<RankedTensorType>(soffset.getType()) &&
      soffset.getType() != offsets.getType())
    return op->emitOpError(
        "a tensor soffset must have the type of the offsets");
  return success();
}

LogicalResult BufferLoadOp::verify() {
  if (failed(
          verifyBufferScalarOffset(getOperation(), getSoffset(), getOffsets())))
    return failure();
  if (failed(verifyBufferAccessPolicy(getOperation(), getCachePolicyAttr(),
                                      getScope(),
                                      triton::CachePolicyOperation::Load)))
    return failure();
  return verifyBufferContiguity(getOperation(),
                                cast<RankedTensorType>(getOffsets().getType()),
                                getContiguity());
}

LogicalResult BufferLoadToLocalOp::verify() {
  if (failed(verifyBufferContiguity(
          getOperation(), cast<RankedTensorType>(getOffsets().getType()),
          getContiguity())))
    return failure();
  if (failed(verifyBufferAccessPolicy(getOperation(), getCachePolicyAttr(),
                                      getScope(),
                                      triton::CachePolicyOperation::Load)))
    return failure();

  auto mod = getOperation()->getParentOfType<ModuleOp>();
  if (!mod)
    return success();
  TargetFeatures features = TargetFeatures::fromModuleOp(mod);
  if (features.getArch().empty() || features.supportsBufferLoadToLocal())
    return success();
  return emitError() << "BufferLoadToLocal unsupported on target architecture";
}

// A buffer write's scalar base must be global memory (address space 1).
// A descriptor's base is checked when the descriptor is made.
static LogicalResult verifyBufferWriteBase(Operation *op, Value ptr) {
  if (isa<BufferDescType>(ptr.getType()))
    return success();
  if (triton::getAddressSpace(ptr.getType()) != triton::PtrAddrSpace::Global)
    return op->emitOpError("buffer writes require a global address space base");
  return success();
}

static FailureOr<unsigned> getScheduledMfmaVersion(Operation *op) {
  auto mod = op->getParentOfType<ModuleOp>();
  if (!mod)
    return 0;
  auto arch = mlir::getAMDArch(mod);
  // Keep low-level, target-free IR tests valid. A zero version means that the
  // encoding itself selects the supported CDNA generation below.
  if (!arch)
    return 0;
  if (*arch == "gfx942")
    return 3;
  if (*arch == "gfx950")
    return 4;
  return op->emitOpError(
      "is supported only on CDNA3 (gfx942) and CDNA4 (gfx950)");
}

LogicalResult BufferStoreOp::verify() {
  if (failed(
          verifyBufferScalarOffset(getOperation(), getSoffset(), getOffsets())))
    return failure();
  if (failed(verifyBufferAccessPolicy(getOperation(), getCachePolicyAttr(),
                                      getScope(),
                                      triton::CachePolicyOperation::Store)))
    return failure();
  if (failed(verifyBufferWriteBase(getOperation(), getPtr())))
    return failure();

  return verifyBufferContiguity(getOperation(),
                                cast<RankedTensorType>(getOffsets().getType()),
                                getContiguity(), /*checkPhysicalLayout=*/true);
}

static LogicalResult verifyBufferAtomicLoadStoreType(Operation *op, Type ptr) {
  Type elementTy = getBufferElementType(ptr);
  if (!elementTy.isIntOrFloat())
    return op->emitOpError("only supports integer and floating-point elements");
  unsigned bitWidth = elementTy.getIntOrFloatBitWidth();
  if (bitWidth < 8 || bitWidth > 64)
    return op->emitOpError("only supports elements of 8 to 64 bits");
  return success();
}

LogicalResult BufferAtomicLoadOp::verify() {
  if (getSem() != triton::MemSemantic::ACQUIRE &&
      getSem() != triton::MemSemantic::RELAXED)
    return emitOpError("only supports acquire and relaxed semantics");
  if (failed(
          verifyBufferScalarOffset(getOperation(), getSoffset(), getOffsets())))
    return failure();
  return verifyBufferAtomicLoadStoreType(getOperation(), getPtr().getType());
}

LogicalResult BufferAtomicStoreOp::verify() {
  if (getSem() != triton::MemSemantic::RELEASE &&
      getSem() != triton::MemSemantic::RELAXED)
    return emitOpError("only supports release and relaxed semantics");
  if (failed(
          verifyBufferScalarOffset(getOperation(), getSoffset(), getOffsets())))
    return failure();
  if (failed(verifyBufferWriteBase(getOperation(), getPtr())))
    return failure();
  return verifyBufferAtomicLoadStoreType(getOperation(), getPtr().getType());
}

LogicalResult BufferAtomicRMWOp::verify() {
  if (failed(verifyBufferWriteBase(getOperation(), getPtr())))
    return failure();

  if (failed(verifyBufferContiguity(
          getOperation(), cast<RankedTensorType>(getOffsets().getType()),
          getContiguity())))
    return failure();

  Type elementType = getElementTypeOrSelf(getValue());
  bool isSupportedType = elementType.isF16() || elementType.isBF16() ||
                         elementType.isF32() || elementType.isF64() ||
                         elementType.isInteger(32) || elementType.isInteger(64);
  if (!isSupportedType)
    return emitOpError(
        "supports only f16, bf16, f32, f64, i32, and i64 values");

  auto mod = getOperation()->getParentOfType<ModuleOp>();
  if (!mod)
    return success();
  TargetFeatures features = TargetFeatures::fromModuleOp(mod);
  if (features.getArch().empty())
    return success();
  if (!features.supportsBufferAtomicRMW())
    return emitOpError("is unsupported on the target architecture");
  if (getAtomicRmwOp() == RMWOp::FADD &&
      !features.supportsBufferAtomicFadd(elementType))
    return emitOpError("fadd is unsupported for this type on the target");
  return success();
}

LogicalResult BufferAtomicCASOp::verify() {
  return verifyBufferWriteBase(getOperation(), getPtr());
}

LogicalResult LocalLoadPackedTransposedOp::verify() {
  auto srcTy = getSrc().getType();
  auto dstTy = getType();
  auto srcShape = srcTy.getShape();

  auto dotEnc = dyn_cast<DotOperandEncodingAttr>(dstTy.getEncoding());
  if (!dotEnc)
    return emitOpError("only works with DotOperandEncodingAttr dst encoding");

  auto order = triton::gpu::getOrder(srcTy);
  ArrayRef<unsigned> orderRef(order);
  bool isA = dotEnc.getOpIdx() == 0;

  // operand A: [0, 1] / [1, 2, 0]
  // operand B: [1, 0] / [2, 1, 0]
  bool hasBatchDim = srcShape.size() == 3;

  if (isA) {
    bool matchingOrderA =
        orderRef.equals({0, 1}) || (hasBatchDim && orderRef.equals({1, 2, 0}));
    if (!matchingOrderA)
      return emitOpError("Order of dimensions don't match expected");

    SmallVector<int64_t> srcShapeBasedOnDstA(dstTy.getShape());
    srcShapeBasedOnDstA[hasBatchDim ? 1 : 0] /= 2;
    srcShapeBasedOnDstA[hasBatchDim ? 2 : 1] *= 2;

    bool aDimMatch = srcShape.equals(ArrayRef(srcShapeBasedOnDstA));
    if (!aDimMatch)
      return emitOpError(
          "Input and output dimensions don't match after packing changes");
  } else {
    bool matchingOrderB =
        orderRef.equals({1, 0}) || (hasBatchDim && orderRef.equals({2, 1, 0}));
    if (!matchingOrderB)
      return emitOpError("Order of dimensions don't match expected");

    SmallVector<int64_t> srcShapeBasedOnDstB(dstTy.getShape());
    srcShapeBasedOnDstB[hasBatchDim ? 1 : 0] *= 2;
    srcShapeBasedOnDstB[hasBatchDim ? 2 : 1] /= 2;

    bool bDimMatch = srcShape.equals(ArrayRef(srcShapeBasedOnDstB));
    if (!bDimMatch)
      return emitOpError(
          "Input and output dimensions don't match after packing changes");
  }

  return success();
}

LogicalResult RematerializedRangeOp::verify() {
  auto tensorTy = getResult().getType();
  if (tensorTy.getRank() != 1 || !tensorTy.getElementType().isInteger(32))
    return emitOpError("requires a rank-one i32 tensor result");

  int64_t start = getStart();
  int64_t end = getEnd();
  if (end <= start)
    return emitOpError("requires end to be greater than start");
  if (tensorTy.getShape()[0] != end - start)
    return emitOpError() << "result extent must equal end - start ("
                         << end - start << ")";
  return success();
}

static LogicalResult verifyRegisterAllocationContract(Operation *op,
                                                      RankedTensorType tensorTy,
                                                      StringRef registerClass,
                                                      int64_t registersPerGroup,
                                                      bool allowUnencoded) {
  namespace ttg = mlir::triton::gpu;

  Attribute encoding = tensorTy.getEncoding();
  if (!encoding && !allowUnencoded)
    return op->emitOpError("requires a distributed tensor encoding");
  if (encoding && !isa<ttg::DistributedEncodingTrait>(encoding))
    return op->emitOpError("requires a distributed tensor encoding");
  Type elementType = tensorTy.getElementType();
  if (!elementType.isIntOrFloat())
    return op->emitOpError(
        "requires an integer or floating-point element type");
  unsigned bitWidth = elementType.getIntOrFloatBitWidth();
  if (bitWidth != 16 && bitWidth != 32)
    return op->emitOpError("supports only 16-bit and 32-bit element types");
  if (registerClass != "agpr" && registerClass != "vgpr")
    return op->emitOpError("register_class must be \"agpr\" or \"vgpr\"");
  if (registersPerGroup <= 0 || registersPerGroup > 32 ||
      (registersPerGroup & (registersPerGroup - 1)) != 0)
    return op->emitOpError(
        "registers_per_group must be a power of two between 1 and 32");
  if (!encoding)
    return success();
  int64_t elementsPerGroup = registersPerGroup * 32 / bitWidth;
  int64_t elementsPerThread = ttg::getTotalElemsPerThread(tensorTy);
  if (elementsPerThread % elementsPerGroup != 0)
    return op->emitOpError() << "requires " << elementsPerThread
                             << " elements per thread to be divisible by the "
                             << elementsPerGroup << "-element native tuple";
  return success();
}

LogicalResult RegisterResidentOp::verify() {
  return verifyRegisterAllocationContract(
      getOperation(), getInput().getType(), getRegisterClass(),
      getRegistersPerGroup(), /*allowUnencoded=*/false);
}

LogicalResult RegisterClassAnchorOp::verify() {
  return verifyRegisterAllocationContract(
      getOperation(), getInput().getType(), getRegisterClass(),
      /*registersPerGroup=*/1, /*allowUnencoded=*/true);
}

static LogicalResult
verifyNativeMfmaLayout(Operation *op,
                       mlir::triton::gpu::AMDMfmaEncodingAttr mfma,
                       const Twine &prefix) {
  if (llvm::is_contained(mfma.getWarpsPerCTA(), 0u))
    return op->emitOpError()
           << prefix << "MFMA warpsPerCTA entries must be positive";

  // The textual parser may supply extra unit entries for rank-two layouts.
  if (mfma.getTilesPerWarp().size() < mfma.getRank())
    return op->emitOpError()
           << prefix << "MFMA tilesPerWarp must have at least "
           << mfma.getRank() << " entries";

  ArrayRef<unsigned> instrShape = mfma.getInstrShape();
  bool isCDNA3Shape = instrShape == ArrayRef<unsigned>({32, 32, 8}) ||
                      instrShape == ArrayRef<unsigned>({16, 16, 16});
  bool isCDNA4Shape = instrShape == ArrayRef<unsigned>({32, 32, 16}) ||
                      instrShape == ArrayRef<unsigned>({16, 16, 32});
  if ((mfma.getVersion() == 3 && !isCDNA3Shape) ||
      (mfma.getVersion() == 4 && !isCDNA4Shape))
    return op->emitOpError()
           << prefix << "MFMA encoding version " << mfma.getVersion()
           << " supports only its native 32x32x"
           << (mfma.getVersion() == 3 ? 8 : 16) << " and 16x16x"
           << (mfma.getVersion() == 3 ? 16 : 32) << " shapes";
  return success();
}

static bool isScaledMfmaInstrShape(ArrayRef<unsigned> instrShape) {
  return instrShape == ArrayRef<unsigned>({16, 16, 128}) ||
         instrShape == ArrayRef<unsigned>({32, 32, 64});
}

// `mfma_commit` is the completion boundary for both unscaled and scaled
// scheduled MFMA. Scaled CDNA4 shapes reuse the warp/tile invariants above
// but are not valid shapes for unscaled `scheduled_mfma`, so only the
// commit verifier accepts them here.
static LogicalResult
verifyMfmaLayoutForCommit(Operation *op,
                          mlir::triton::gpu::AMDMfmaEncodingAttr mfma,
                          const Twine &prefix) {
  if (mfma.getVersion() == 4 && isScaledMfmaInstrShape(mfma.getInstrShape())) {
    if (llvm::is_contained(mfma.getWarpsPerCTA(), 0u))
      return op->emitOpError()
             << prefix << "MFMA warpsPerCTA entries must be positive";
    if (mfma.getTilesPerWarp().size() < mfma.getRank())
      return op->emitOpError()
             << prefix << "MFMA tilesPerWarp must have at least "
             << mfma.getRank() << " entries";
    return success();
  }
  return verifyNativeMfmaLayout(op, mfma, prefix);
}

LogicalResult MfmaCommitOp::inferReturnTypes(
    MLIRContext *context, std::optional<Location> location, ValueRange operands,
    DictionaryAttr attributes, PropertyRef properties, RegionRange regions,
    SmallVectorImpl<Type> &inferredReturnTypes) {
  for (Value operand : operands)
    inferredReturnTypes.push_back(operand.getType());
  return success();
}

LogicalResult MfmaCommitOp::verify() {
  namespace ttg = mlir::triton::gpu;

  FailureOr<unsigned> targetVersion = getScheduledMfmaVersion(getOperation());
  if (failed(targetVersion))
    return failure();
  if (getInputs().size() != getOutputs().size())
    return emitOpError("requires one output for every input");
  for (auto [index, input] : llvm::enumerate(getInputs())) {
    if (input.getType() != getOutputs()[index].getType())
      return emitOpError() << "input/output pair " << index
                           << " must have identical types";
  }

  constexpr int64_t warpSize = 64;
  bool hasMfmaResult = false;
  for (auto [index, input] : llvm::enumerate(getInputs())) {
    auto tensorTy = cast<RankedTensorType>(input.getType());
    if (tensorTy.getRank() != 2 && tensorTy.getRank() != 3)
      return emitOpError() << "input " << index << " must be rank two or three";

    if (tensorTy.getElementType().isF32()) {
      auto mfma = dyn_cast_or_null<ttg::AMDMfmaEncodingAttr>(
          unwrapTlxWrappers(tensorTy.getEncoding()));
      if (!mfma || mfma.getRank() != tensorTy.getRank() ||
          !llvm::is_contained({3u, 4u}, mfma.getVersion()) ||
          !mfma.hasUnitTilesPerWarp())
        return emitOpError() << "input " << index
                             << " must use a unit-tile CDNA3/CDNA4 MFMA layout";
      if (*targetVersion != 0 && mfma.getVersion() != *targetVersion)
        return emitOpError()
               << "input " << index << " uses MFMA version "
               << mfma.getVersion() << ", but the target requires "
               << "version " << *targetVersion;
      if (failed(verifyMfmaLayoutForCommit(getOperation(), mfma,
                                           "input " + Twine(index) + " ")))
        return failure();
      // SCF-to-CF turns a runtime loop's yielded accumulator into a loop-header
      // block argument used by the mutually exclusive body and exit blocks.
      // This remains one dynamic chain; reject all ordinary SSA forks.
      if (!input.hasOneUse() && !AMD::hasMutuallyExclusiveSuccessorUses(input))
        return emitOpError()
               << "input " << index
               << " must be consumed only by this completion boundary";
      ArrayRef<unsigned> instr = mfma.getInstrShape();
      int64_t elementsPerFragment = instr[0] * instr[1] / warpSize;
      if (ttg::getTotalElemsPerThread(tensorTy) % elementsPerFragment != 0)
        return emitOpError()
               << "input " << index
               << " ownership must divide into native MFMA result fragments";
      hasMfmaResult = true;
      continue;
    }

    if (tensorTy.getElementType().isBF16() ||
        tensorTy.getElementType().isF16() ||
        tensorTy.getElementType().isInteger(8)) {
      auto dot = dyn_cast_or_null<ttg::DotOperandEncodingAttr>(
          unwrapTlxWrappers(tensorTy.getEncoding()));
      auto mfma = dot ? dyn_cast<ttg::AMDMfmaEncodingAttr>(dot.getParent())
                      : ttg::AMDMfmaEncodingAttr();
      if (!dot || !mfma || mfma.getRank() != tensorTy.getRank() ||
          !llvm::is_contained({3u, 4u}, mfma.getVersion()) ||
          !llvm::is_contained({4u, 8u}, dot.getKWidth()))
        return emitOpError()
               << "input " << index
               << " must use a matching BF16, F16, or scaled i8 dot-operand "
                  "layout with kWidth=4/8";
      bool isScaled = isScaledMfmaInstrShape(mfma.getInstrShape());
      if (tensorTy.getElementType().isInteger(8) != isScaled)
        return emitOpError()
               << "input " << index
               << " i8 dot-operand dependencies require a scaled MFMA "
                  "layout, and scaled layouts require i8 operands";
      if (*targetVersion != 0 && mfma.getVersion() != *targetVersion)
        return emitOpError()
               << "input " << index << " uses MFMA version "
               << mfma.getVersion() << ", but the target requires "
               << "version " << *targetVersion;
      if (failed(verifyMfmaLayoutForCommit(getOperation(), mfma,
                                           "input " + Twine(index) + " ")))
        return failure();
      ArrayRef<unsigned> instr = mfma.getInstrShape();
      int64_t fragmentElements =
          dot.getOpIdx() == 0 ? instr[0] * instr[2] : instr[2] * instr[1];
      if (fragmentElements <= 0 || fragmentElements % warpSize != 0)
        return emitOpError()
               << "input " << index
               << " native dot fragment must have an integral per-lane "
                  "element count";
      int64_t elementsPerFragment = fragmentElements / warpSize;
      int64_t fragmentBitWidth =
          elementsPerFragment * tensorTy.getElementTypeBitWidth();
      if (fragmentBitWidth <= 0 || fragmentBitWidth % 32 != 0)
        return emitOpError()
               << "input " << index
               << " native dot fragment must occupy a positive integral "
                  "number of 32-bit registers";
      if (ttg::getTotalElemsPerThread(tensorTy) % elementsPerFragment != 0)
        return emitOpError()
               << "input " << index
               << " ownership must divide into native dot fragments";
      continue;
    }

    return emitOpError()
           << "input " << index
           << " must be an F32 MFMA result or a BF16/F16/scaled-i8 "
              "dot-operand dependency";
  }
  if (!hasMfmaResult)
    return emitOpError("requires at least one MFMA result");
  return success();
}

static LogicalResult verifyWaveUniformExecution(Operation *op) {
  for (Operation *parent = op->getParentOp(); parent;
       parent = parent->getParentOp()) {
    auto predicate = dyn_cast<gpu::WarpPredicateOp>(parent);
    if (!predicate)
      continue;
    if (!predicate.getWaveUniform().value_or(false))
      return op->emitOpError(
          "requires a wave-uniform enclosing ttg.warp_predicate");
  }
  return success();
}

LogicalResult ScheduledMfmaOp::verify() {
  namespace ttg = mlir::triton::gpu;

  if (failed(verifyWaveUniformExecution(getOperation())))
    return failure();

  FailureOr<unsigned> targetVersion = getScheduledMfmaVersion(getOperation());
  if (failed(targetVersion))
    return failure();

  auto aTy = getA().getType();
  auto bTy = getB().getType();
  auto accTy = getAcc().getType();
  auto resultTy = getResult().getType();
  int64_t rank = accTy.getRank();
  if ((rank != 2 && rank != 3) || aTy.getRank() != rank ||
      bTy.getRank() != rank)
    return emitOpError(
        "requires operands and accumulator of matching rank 2 or 3");
  Type aElemTy = aTy.getElementType();
  Type bElemTy = bTy.getElementType();
  if ((!aElemTy.isBF16() && !aElemTy.isF16()) || aElemTy != bElemTy ||
      !accTy.getElementType().isF32())
    return emitOpError(
        "requires matching BF16 or F16 operands and an F32 accumulator");
  if (resultTy != accTy)
    return emitOpError("result type must exactly match the accumulator type");
  if (rank == 3 && (aTy.getShape()[0] != accTy.getShape()[0] ||
                    bTy.getShape()[0] != accTy.getShape()[0]))
    return emitOpError("operand and accumulator batch dimensions must match");
  if (aTy.getShape()[rank - 2] != accTy.getShape()[rank - 2] ||
      bTy.getShape()[rank - 1] != accTy.getShape()[rank - 1] ||
      aTy.getShape()[rank - 1] != bTy.getShape()[rank - 2])
    return emitOpError(
        "operand and accumulator matrix shapes are inconsistent");

  auto mfma = dyn_cast_or_null<ttg::AMDMfmaEncodingAttr>(
      unwrapTlxWrappers(accTy.getEncoding()));
  if (!mfma || mfma.getRank() != rank ||
      !llvm::is_contained({3u, 4u}, mfma.getVersion()) ||
      !mfma.hasUnitTilesPerWarp() || mfma.getElementBitWidth() != 32)
    return emitOpError(
        "requires a CDNA3/CDNA4 F32 MFMA accumulator with unit tiles per wave");
  if (*targetVersion != 0 && mfma.getVersion() != *targetVersion)
    return emitOpError() << "uses MFMA version " << mfma.getVersion()
                         << ", but the target requires version "
                         << *targetVersion;
  if (failed(verifyNativeMfmaLayout(getOperation(), mfma, /*prefix=*/"")))
    return failure();
  ArrayRef<unsigned> instrShape = mfma.getInstrShape();

  auto aDot = dyn_cast_or_null<ttg::DotOperandEncodingAttr>(
      unwrapTlxWrappers(aTy.getEncoding()));
  auto bDot = dyn_cast_or_null<ttg::DotOperandEncodingAttr>(
      unwrapTlxWrappers(bTy.getEncoding()));
  if (!aDot || aDot.getOpIdx() != 0 ||
      !llvm::is_contained({4u, 8u}, aDot.getKWidth()) ||
      aDot.getParent() != mfma)
    return emitOpError(
        "operand A must use the matching opIdx=0, kWidth=4/8 dot layout");
  if (!bDot || bDot.getOpIdx() != 1 ||
      !llvm::is_contained({4u, 8u}, bDot.getKWidth()) ||
      bDot.getParent() != mfma)
    return emitOpError(
        "operand B must use the matching opIdx=1, kWidth=4/8 dot layout");
  if (aDot.getKWidth() != bDot.getKWidth())
    return emitOpError("operand dot layouts must use the same kWidth");

  // A smaller logical K is replicated across the operand layout's tile.
  // Scheduled MFMA has no compensation for the resulting repeated products.
  // On CDNA3, kWidth=8 makes that tile span two native K fragments.
  int64_t kDim = aTy.getShape()[rank - 1];
  int64_t kGranularity = std::max<int64_t>(
      instrShape[2], mfma.getInstrShapeForOperand(aDot.getKWidth(), 0)[1]);
  if (kDim < kGranularity || kDim % kGranularity != 0)
    return emitOpError(
        "operand K dimension must contain complete native MFMA fragments");

  SmallVector<int64_t> aRep =
      mfma.getRepForOperand(aTy.getShape(), aDot.getKWidth(), 0);
  SmallVector<int64_t> bRep =
      mfma.getRepForOperand(bTy.getShape(), bDot.getKWidth(), 1);
  // Rank-3 batches must be distributed over waves. With one batch per wave,
  // the native fragment grid remains identical
  // to rank 2; the lowering does not need an additional batch loop.
  if (aRep[0] != 1 || bRep[0] != 1 || aRep[2] <= 0 || aRep[2] != bRep[1])
    return emitOpError(
        "requires one batch per wave and matching nonempty K fragments");

  // The native input width per lane is four elements on CDNA3 and eight on
  // CDNA4. A smaller kWidth therefore needs enough logical K repetitions to
  // fill a complete native fragment.
  int64_t elementsPerNativeKFragment = mfma.getVersion() == 3 ? 4 : 8;
  int64_t logicalKElements = aRep[2] * aDot.getKWidth();
  if (logicalKElements % elementsPerNativeKFragment != 0)
    return emitOpError(
        "operand K ownership must contain complete native MFMA fragments");
  int64_t numRepK = logicalKElements / elementsPerNativeKFragment;
  if (ttg::getTotalElemsPerThread(aTy) !=
          aRep[0] * aRep[1] * numRepK * elementsPerNativeKFragment ||
      ttg::getTotalElemsPerThread(bTy) !=
          bRep[0] * bRep[2] * numRepK * elementsPerNativeKFragment)
    return emitOpError(
        "operand ownership does not match the native MFMA K grid");

  constexpr int64_t warpSize = 64;
  int64_t elementsPerFragment = instrShape[0] * instrShape[1] / warpSize;
  int64_t numRepM = aRep[1];
  int64_t numRepN = bRep[2];
  int64_t expectedElements = numRepM * numRepN * elementsPerFragment;
  if (ttg::getTotalElemsPerThread(accTy) != expectedElements)
    return emitOpError(
        "accumulator ownership does not match the native MFMA grid");

  if (getResidentOperand() != "none" && getResidentOperand() != "lhs" &&
      getResidentOperand() != "rhs" && getResidentOperand() != "unconstrained")
    return emitOpError("resident_operand must be \"none\", \"lhs\", "
                       "\"rhs\", or \"unconstrained\"");
  if (getAccumulatorRole() != "transient" &&
      getAccumulatorRole() != "persistent")
    return emitOpError(
        "accumulator_role must be \"transient\" or \"persistent\"");
  if (getAccumulatorRegisterClass() != "auto" &&
      getAccumulatorRegisterClass() != "agpr" &&
      getAccumulatorRegisterClass() != "vgpr")
    return emitOpError(
        "accumulator_register_class must be \"auto\", \"agpr\", or \"vgpr\"");
  // `auto` now means the same thing on both (VGPRs for transient, AGPRs for
  // persistent) and the only asymmetry left is CDNA3 rejecting the AGPR
  // resolution.
  bool wantsAgpr = getAccumulatorRegisterClass() == "agpr" ||
                   (getAccumulatorRegisterClass() == "auto" &&
                    getAccumulatorRole() == "persistent");
  if (wantsAgpr && mfma.getVersion() == 3)
    return emitOpError()
           << "accumulator_register_class \"" << getAccumulatorRegisterClass()
           << "\" is not yet supported on CDNA3 for a \""
           << getAccumulatorRole()
           << "\" accumulator: CDNA3 scheduled MFMA currently requires VGPR "
              "accumulators. Use \"vgpr\".";
  return success();
}

static LogicalResult verifyTypedScheduledMfmaScaled(ScheduledMfmaScaledOp op);

LogicalResult ScheduledMfmaScaledOp::verify() {
  namespace ttg = mlir::triton::gpu;

  if (failed(verifyWaveUniformExecution(getOperation())))
    return failure();

  FailureOr<unsigned> targetVersion = getScheduledMfmaVersion(getOperation());
  if (failed(targetVersion))
    return failure();
  if (*targetVersion != 0 && *targetVersion != 4)
    return emitOpError("scaled scheduled MFMA requires a CDNA4 target");

  auto isScaledFormat = [](StringRef format) {
    return format == "e4m3" || format == "e5m2" || format == "e2m3" ||
           format == "e3m2" || format == "e2m1";
  };
  if (!isScaledFormat(getAFormat()))
    return emitOpError("a_format must be one of \"e4m3\", \"e5m2\", \"e2m3\", "
                       "\"e3m2\", \"e2m1\"");
  if (!isScaledFormat(getBFormat()))
    return emitOpError("b_format must be one of \"e4m3\", \"e5m2\", \"e2m3\", "
                       "\"e3m2\", \"e2m1\"");
  auto aScaleTy = getAScale().getType();
  auto bScaleTy = getBScale().getType();
  bool packedScales = aScaleTy.getElementType().isInteger(32);
  if (packedScales != bScaleTy.getElementType().isInteger(32))
    return emitOpError(
        "scale operands must use matching i8 or packed i32 storage");
  auto aSelector = getAScaleSelectorAttr();
  auto bSelector = getBScaleSelectorAttr();
  if (packedScales) {
    if (!aSelector || !bSelector || aSelector.getInt() < 0 ||
        aSelector.getInt() > 3 || bSelector.getInt() < 0 ||
        bSelector.getInt() > 3)
      return emitOpError(
          "packed i32 scales require both byte selectors in [0, 3]");
  } else if (aSelector || bSelector) {
    return emitOpError("i8 scales do not accept packed byte selectors");
  }
  auto aTy = getA().getType();
  auto bTy = getB().getType();
  if (!aTy.getElementType().isInteger(8) || !bTy.getElementType().isInteger(8))
    return verifyTypedScheduledMfmaScaled(*this);
  if (getAccumulatorRole() != "transient")
    return emitOpError(
        "accumulator_role must be \"transient\": persistent scaled MFMA "
        "drain waits are not modeled yet");
  if (getResidentOperand() != "none")
    return emitOpError(
        "resident_operand must be \"none\" for scaled scheduled MFMA");
  if (getAccumulatorRegisterClass() != "auto")
    return emitOpError(
        "accumulator_register_class must be \"auto\" for scaled scheduled "
        "MFMA");

  auto accTy = getAcc().getType();
  auto resultTy = getResult().getType();
  int64_t rank = accTy.getRank();
  if (rank != 2 || aTy.getRank() != rank || bTy.getRank() != rank)
    return emitOpError("requires rank-2 operands and accumulator");
  if (!aTy.getElementType().isInteger(8) ||
      !bTy.getElementType().isInteger(8) || !accTy.getElementType().isF32())
    return emitOpError(
        "requires i8 packed microscaling operands and an F32 accumulator");
  if (resultTy != accTy)
    return emitOpError("result type must exactly match the accumulator type");
  if (aTy.getShape()[0] != accTy.getShape()[0] ||
      bTy.getShape()[1] != accTy.getShape()[1] ||
      aTy.getShape()[1] != bTy.getShape()[0])
    return emitOpError(
        "operand and accumulator matrix shapes are inconsistent");

  auto mfma = dyn_cast_or_null<ttg::AMDMfmaEncodingAttr>(
      unwrapTlxWrappers(accTy.getEncoding()));
  if (!mfma || mfma.getRank() != rank || mfma.getVersion() != 4 ||
      !mfma.hasUnitTilesPerWarp() || mfma.getElementBitWidth() != 32)
    return emitOpError(
        "requires a CDNA4 F32 MFMA accumulator with unit tiles per wave");
  // verifyNativeMfmaLayout only knows the unscaled CDNA4 shapes, so check
  // its warp/tile invariants here and the scaled shapes below.
  if (llvm::is_contained(mfma.getWarpsPerCTA(), 0u))
    return emitOpError("MFMA warpsPerCTA entries must be positive");
  if (mfma.getTilesPerWarp().size() < mfma.getRank())
    return emitOpError("MFMA tilesPerWarp must have at least rank entries");
  ArrayRef<unsigned> instrShape = mfma.getInstrShape();
  if (instrShape != ArrayRef<unsigned>({16, 16, 128}) &&
      instrShape != ArrayRef<unsigned>({32, 32, 64}))
    return emitOpError(
        "requires a scaled MFMA instruction shape of 16x16x128 or 32x32x64");

  auto aDot = dyn_cast_or_null<ttg::DotOperandEncodingAttr>(
      unwrapTlxWrappers(aTy.getEncoding()));
  auto bDot = dyn_cast_or_null<ttg::DotOperandEncodingAttr>(
      unwrapTlxWrappers(bTy.getEncoding()));
  // The encoding window stays a power of two (8 packed bytes), as in the
  // existing scaled MFMA path; a native step consumes three windows
  // (24 packed bytes per lane).
  if (!aDot || aDot.getOpIdx() != 0 || aDot.getKWidth() != 8 ||
      aDot.getParent() != mfma)
    return emitOpError(
        "operand A must use the matching opIdx=0, kWidth=8 dot layout "
        "(8-byte packed windows; 24 bytes per native step)");
  if (!bDot || bDot.getOpIdx() != 1 || bDot.getKWidth() != 8 ||
      bDot.getParent() != mfma)
    return emitOpError(
        "operand B must use the matching opIdx=1, kWidth=8 dot layout "
        "(8-byte packed windows; 24 bytes per native step)");

  // Operand shapes count logical FP6 values. Each lane holds 32 i8
  // values per native step in K order: the first 24 are the packed bytes
  // of 32 codes, the remaining 8 are zero padding (code 0 decodes to 0.0,
  // so padded steps contribute nothing). A dense 96-byte layout needs a
  // radix-3 K repeat in the dot-operand layout, which landed LinearLayout
  // cannot express yet; the padded form lowers today.
  int64_t logicalK = aTy.getShape()[1];
  int64_t instrK = instrShape[2];
  if (logicalK <= 0 || logicalK % instrK != 0)
    return emitOpError(
        "operand K dimension must be a positive multiple of the native "
        "instruction K");
  int64_t steps = logicalK / instrK;

  ArrayRef<unsigned> warpsPerCTA = mfma.getWarpsPerCTA();
  int64_t repM = aTy.getShape()[0] / (instrShape[0] * warpsPerCTA[0]);
  int64_t repN = bTy.getShape()[1] / (instrShape[1] * warpsPerCTA[1]);
  if (repM <= 0 || repN <= 0 ||
      repM * instrShape[0] * warpsPerCTA[0] != aTy.getShape()[0] ||
      repN * instrShape[1] * warpsPerCTA[1] != bTy.getShape()[1])
    return emitOpError("operand M/N dimensions must tile the MFMA grid");
  // Per-thread ownership is replication-aware: A is replicated across the
  // N-warp dimension and B across the M-warp dimension, so dividing the
  // logical element count by every CTA thread undercounts both operands
  // and rejects every multi-wave grid except [1, 1]. `getTotalElemsPerThread`
  // already reflects the dot-operand layout, including that replication,
  // and matches the element count the lowering unpacks per lane.
  if (ttg::getTotalElemsPerThread(aTy) != repM * steps * 32 ||
      ttg::getTotalElemsPerThread(bTy) != repN * steps * 32)
    return emitOpError(
        "operand ownership does not match the packed MFMA K grid");
  constexpr int64_t warpSize = 64;
  int64_t elemsPerFragment = instrShape[0] * instrShape[1] / warpSize;
  if (ttg::getTotalElemsPerThread(accTy) != repM * repN * elemsPerFragment)
    return emitOpError(
        "accumulator ownership does not match the native MFMA grid");

  int64_t scaleK = logicalK / 32;
  if (aScaleTy.getRank() != 2 || bScaleTy.getRank() != 2 ||
      (!packedScales && (!aScaleTy.getElementType().isInteger(8) ||
                         !bScaleTy.getElementType().isInteger(8))))
    return emitOpError("requires rank-2 i8 or packed i32 E8M0 scale tensors");
  if (!packedScales &&
      (aScaleTy.getShape() != ArrayRef<int64_t>({aTy.getShape()[0], scaleK}) ||
       bScaleTy.getShape() != ArrayRef<int64_t>({bTy.getShape()[1], scaleK})))
    return emitOpError(
        "scale shapes must be [M, logicalK/32] and [N, logicalK/32]");
  // Conversion assumes the MFMA scale layout register order (non-K tiles,
  // then K steps): one scale byte per tile-step per lane.
  if (packedScales) {
    bool fp8 = (getAFormat() == "e4m3" || getAFormat() == "e5m2") &&
               (getBFormat() == "e4m3" || getBFormat() == "e5m2");
    if (!fp8 || instrShape != ArrayRef<unsigned>({32, 32, 64}) ||
        (steps != 1 && steps != 2) || repM != 1 || repN != 1)
      return emitOpError(
          "packed i32 scales require one or two native FP8 32x32x64 steps "
          "and one output fragment per wave");
    int64_t maxBaseSelector = steps == 2 ? 1 : 3;
    if (aSelector.getInt() > maxBaseSelector ||
        bSelector.getInt() > maxBaseSelector)
      return emitOpError(
          "packed i32 scale selectors must leave two bytes for each K64 "
          "step in the chain");
    if (ttg::getTotalElemsPerThread(aScaleTy) != 1 ||
        ttg::getTotalElemsPerThread(bScaleTy) != 1)
      return emitOpError("packed i32 scales require one dword per lane");
    return success();
  }
  if (ttg::getTotalElemsPerThread(aScaleTy) != repM * steps ||
      ttg::getTotalElemsPerThread(bScaleTy) != repN * steps)
    return emitOpError(
        "scale ownership must hold one E8M0 byte per MFMA tile-step per "
        "lane (MFMA scale layout)");
  // Element count alone does not pin register order: two layouts can hold
  // the same bytes per lane yet assign them to different (tile, step)
  // pairs, silently scaling the wrong K step once `steps > 1` or the
  // non-K repetition exceeds one. Require the exact scaled-MFMA layout
  // the lowering indexes as `nonK * steps + step`.
  if (!aScaleTy.getEncoding() || !bScaleTy.getEncoding())
    return emitOpError("scale tensors must use the MFMA scale layout");
  LinearLayout expectedAScale = ttg::chooseScaledMfmaScaleLayout(
      getOperation()->getContext(), /*dotOperandIdx=*/0, aScaleTy.getShape(),
      instrShape[0], mfma.getTilesPerWarp(), warpsPerCTA);
  LinearLayout actualAScale =
      ttg::toLinearLayout(aScaleTy.getShape(), aScaleTy.getEncoding());
  if (actualAScale != expectedAScale)
    return emitOpError("a_scale layout does not match the scaled MFMA scale "
                       "layout (register order must be non-K tiles, then K "
                       "steps)")
           << "\nExpected layout: " << expectedAScale.toString()
           << "\nGot layout: " << actualAScale.toString();
  LinearLayout expectedBScale = ttg::chooseScaledMfmaScaleLayout(
      getOperation()->getContext(), /*dotOperandIdx=*/1, bScaleTy.getShape(),
      instrShape[0], mfma.getTilesPerWarp(), warpsPerCTA);
  LinearLayout actualBScale =
      ttg::toLinearLayout(bScaleTy.getShape(), bScaleTy.getEncoding());
  if (actualBScale != expectedBScale)
    return emitOpError("b_scale layout does not match the scaled MFMA scale "
                       "layout (register order must be non-K tiles, then K "
                       "steps)")
           << "\nExpected layout: " << expectedBScale.toString()
           << "\nGot layout: " << actualBScale.toString();
  return success();
}

static LogicalResult verifyTypedScheduledMfmaScaled(ScheduledMfmaScaledOp op) {
  namespace ttg = mlir::triton::gpu;

  if (failed(verifyWaveUniformExecution(op.getOperation())))
    return failure();
  FailureOr<unsigned> targetVersion =
      getScheduledMfmaVersion(op.getOperation());
  if (failed(targetVersion))
    return failure();

  auto aTy = op.getA().getType();
  auto bTy = op.getB().getType();
  auto accTy = op.getAcc().getType();
  int64_t rank = accTy.getRank();
  if ((rank != 2 && rank != 3) || aTy.getRank() != rank ||
      bTy.getRank() != rank || op.getAScale().getType().getRank() != rank ||
      op.getBScale().getType().getRank() != rank)
    return op.emitOpError(
        "requires data, scales, and accumulator of matching rank 2 or 3");
  if (!accTy.getElementType().isF32() || op.getResult().getType() != accTy)
    return op.emitOpError(
        "requires an F32 accumulator and matching result type");
  auto aScaleTy = op.getAScale().getType();
  auto bScaleTy = op.getBScale().getType();
  auto validScaleType = [](Type type) {
    return type.isInteger(8) || type.isInteger(32);
  };
  if (!validScaleType(aScaleTy.getElementType()) ||
      !validScaleType(bScaleTy.getElementType()))
    return op.emitOpError("requires I8 or packed I32 microscale tensors");
  bool packedScales = aScaleTy.getElementType().isInteger(32);
  if (packedScales != bScaleTy.getElementType().isInteger(32))
    return op.emitOpError("requires matching scale packing");
  auto aSelector = op.getAScaleSelectorAttr();
  auto bSelector = op.getBScaleSelectorAttr();
  if (packedScales) {
    for (RankedTensorType type : {aScaleTy, bScaleTy}) {
      Attribute encoding = unwrapTlxWrappers(type.getEncoding());
      if (!isa_and_nonnull<ttg::LinearEncodingTrait>(encoding))
        return op.emitOpError("packed I32 scales require linear layouts");
      auto resolved = RankedTensorType::get(type.getShape(),
                                            type.getElementType(), encoding);
      if (ttg::getTotalElemsPerThread(resolved) != 1)
        return op.emitOpError("packed I32 scales require one dword per lane");
    }
  }
  if (aTy.getShape()[rank - 2] != accTy.getShape()[rank - 2] ||
      bTy.getShape()[rank - 1] != accTy.getShape()[rank - 1] ||
      aTy.getShape()[rank - 1] != bTy.getShape()[rank - 2])
    return op.emitOpError(
        "operand and accumulator matrix shapes are inconsistent");

  auto mfma = dyn_cast_or_null<ttg::AMDMfmaEncodingAttr>(
      unwrapTlxWrappers(accTy.getEncoding()));
  if (!mfma || mfma.getRank() != rank || mfma.getVersion() != 4 ||
      !mfma.hasUnitTilesPerWarp() || mfma.getElementBitWidth() != 32)
    return op.emitOpError(
        "requires a CDNA4 F32 MFMA accumulator with unit tiles per wave");
  if (*targetVersion != 0 && *targetVersion != 4)
    return op.emitOpError("requires a CDNA4 target");
  ArrayRef<unsigned> instr = mfma.getInstrShape();
  if (instr != ArrayRef<unsigned>({32, 32, 64}) &&
      instr != ArrayRef<unsigned>({16, 16, 128}))
    return op.emitOpError(
        "requires a native scaled 32x32x64 or 16x16x128 MFMA layout");

  if (packedScales) {
    auto isFp8 = [](StringRef format) {
      return format == "e4m3" || format == "e5m2";
    };
    auto resolvedC =
        RankedTensorType::get(accTy.getShape(), accTy.getElementType(), mfma);
    int64_t kFragments = aTy.getShape().back() / 64;
    int64_t maxBaseSelector = kFragments == 2 ? 1 : 3;
    if (instr != ArrayRef<unsigned>({32, 32, 64}) || !isFp8(op.getAFormat()) ||
        !isFp8(op.getBFormat()) || (kFragments != 1 && kFragments != 2) ||
        bTy.getShape()[rank - 2] != 64 * kFragments ||
        aSelector.getInt() > maxBaseSelector ||
        bSelector.getInt() > maxBaseSelector ||
        ttg::getTotalElemsPerThread(resolvedC) != 16)
      return op.emitOpError(
          "packed I32 scales require one or two FP8 32x32x64 MFMA K "
          "fragments per wave with selectors addressable in one dword");
  }

  auto aDot = dyn_cast_or_null<ttg::DotOperandEncodingAttr>(
      unwrapTlxWrappers(aTy.getEncoding()));
  auto bDot = dyn_cast_or_null<ttg::DotOperandEncodingAttr>(
      unwrapTlxWrappers(bTy.getEncoding()));
  if (!aDot || aDot.getOpIdx() != 0 || aDot.getParent() != mfma ||
      aDot.getKWidth() != 16)
    return op.emitOpError(
        "operand A must use the matching opIdx=0, kWidth=16 dot layout");
  if (!bDot || bDot.getOpIdx() != 1 || bDot.getParent() != mfma ||
      bDot.getKWidth() != 16)
    return op.emitOpError(
        "operand B must use the matching opIdx=1, kWidth=16 dot layout");
  if (op.getAccumulatorRole() != "transient" &&
      op.getAccumulatorRole() != "persistent")
    return op.emitOpError(
        "accumulator_role must be \"transient\" or \"persistent\"");
  if (op.getAccumulatorRegisterClass() != "auto" &&
      op.getAccumulatorRegisterClass() != "agpr" &&
      op.getAccumulatorRegisterClass() != "vgpr")
    return op.emitOpError("accumulator_register_class must be \"auto\", "
                          "\"agpr\", or \"vgpr\"");
  return success();
}

// This pattern removes a concatOp if it has a single input operand.
// This scenario can potentially happen as a result of ops refinement.
static mlir::LogicalResult
foldConcatOpFromSingleSource(amdgpu::ConcatOp op, PatternRewriter &rewriter) {
  auto sources = op.getSources();
  if (sources.size() == 1) {
    auto source = sources.front();
    auto result = op.getResult();
    result.replaceAllUsesWith(source);
    return success();
  }
  return failure();
}

void ConcatOp::getCanonicalizationPatterns(mlir::RewritePatternSet &patterns,
                                           mlir::MLIRContext *context) {
  patterns.add(foldConcatOpFromSingleSource);
}

static LogicalResult
verifyBarrierType(Operation *op, mlir::triton::gpu::MemDescType barrierType) {
  if (!barrierType.getElementType().isInteger(64) ||
      barrierType.getShape() != ArrayRef<int64_t>({1}))
    return op->emitOpError(
        "barrier allocation must be a descriptor of 1xi64 type");
  return success();
}

namespace {
// Validate `warp_used_hint` against the axis-aligned hint rule (see
// TritonAMDGPUOps.td).  Encoding-specific rules (e.g.
// PartitionedSharedEncoding) live in verify() since they need the result type.
LogicalResult validateWarpUsedHint(Operation *op, uint32_t hint,
                                   int64_t numWarps) {
  if (!llvm::isPowerOf2_64(numWarps))
    return op->emitOpError("num_warps must be a power of two when using "
                           "warp_used_hint, got ")
           << numWarps;

  if (numWarps >= 32)
    return op->emitOpError("num_warps must be less than 32 when using "
                           "warp_used_hint, got ")
           << numWarps;

  if (hint == 0)
    return op->emitOpError("warp_used_hint must have at least one bit set");

  uint32_t numWarpsMask = (uint32_t{1} << numWarps) - 1;
  if ((hint & ~numWarpsMask) != 0)
    return op->emitOpError("warp_used_hint = ")
           << llvm::formatv("{0:x}", hint)
           << " sets bits beyond num_warps = " << numWarps;

  unsigned K = llvm::popcount(hint);
  if (!llvm::isPowerOf2_32(K))
    return op->emitOpError("popcount(warp_used_hint) = ")
           << K << " must be a power of two (got hint "
           << llvm::formatv("{0:x}", hint) << ")";

  unsigned i0 = llvm::countr_zero(hint);
  uint32_t support = 0;
  for (uint32_t mask = hint; mask != 0; mask &= mask - 1) {
    unsigned w = llvm::countr_zero(mask);
    support |= static_cast<uint32_t>(w ^ i0);
  }
  unsigned logK = llvm::Log2_32(K);
  unsigned spanned = static_cast<unsigned>(llvm::popcount(support));
  if (spanned != logK)
    return op->emitOpError("warp_used_hint = ")
           << llvm::formatv("{0:x}", hint) << " is not axis-aligned: K = " << K
           << " active warps span " << spanned
           << " warpId bit positions, but an axis-aligned hint "
           << "spans exactly log2(K) = " << logK;

  return success();
}

LogicalResult verifyTDMSharedMemoryEncoding(Operation *op,
                                            gpu::MemDescType smemTy) {
  auto enc = unwrapPinnedTDMLayout(smemTy.getEncoding());
  auto paddedEnc = llvm::dyn_cast<gpu::PaddedSharedEncodingAttr>(enc);
  auto swizzledEnc = llvm::dyn_cast<gpu::SwizzledSharedEncodingAttr>(enc);

  // Check for PartitionedSharedEncodingAttr and validate its inner layout.
  auto partitionedEnc = llvm::dyn_cast<gpu::PartitionedSharedEncodingAttr>(enc);
  if (partitionedEnc) {
    auto partitionLayout = partitionedEnc.getPartitionLayout();
    auto innerSwizzled =
        llvm::dyn_cast<gpu::SwizzledSharedEncodingAttr>(partitionLayout);
    if (innerSwizzled && innerSwizzled.getMaxPhase() != 1)
      return op->emitOpError(
          "TDM does not support swizzling in partitioned layout");

    auto innerPadded =
        llvm::dyn_cast<gpu::PaddedSharedEncodingAttr>(partitionLayout);
    paddedEnc = innerPadded;
    if (!innerPadded && !innerSwizzled)
      return op->emitOpError(
          "Invalid inner layout for partitioned shared memory in TDM");
  }

  if (!paddedEnc && !swizzledEnc && !partitionedEnc)
    return op->emitOpError("Invalid shared memory layout for TDM");

  if (auto effectivePadded = gpu::getPaddedEncoding(enc)) {
    if (effectivePadded.getIntervals().size() != 1 ||
        effectivePadded.getPaddings().size() != 1)
      return op->emitOpError(
          "TDM load only supports a single interval-padding pair");
  }

  Type elementType = smemTy.getElementType();
  unsigned elementBitWidth = getIntOrFloatOrPtrBitWidth(elementType);
  if (paddedEnc) {
    if (paddedEnc.getIntervals().size() != 1)
      return op->emitOpError("TDM only supports a single padding interval");
    unsigned dwordSize = 32;
    for (auto [interval, padding] :
         llvm::zip(paddedEnc.getIntervals(), paddedEnc.getPaddings())) {
      auto intervalInDwords = interval * elementBitWidth / dwordSize;
      if (interval * elementBitWidth % dwordSize != 0 ||
          padding * elementBitWidth % dwordSize != 0)
        return op->emitOpError("TDM padding must be aligned to dwords");
      if (intervalInDwords > 256)
        return op->emitOpError(
            "TDM padding interval must be at most 256 dwords");
      if (intervalInDwords < 2)
        return op->emitOpError(
            "TDM padding interval must be at least 2 dwords");

      auto paddingInDwords = padding * elementBitWidth / dwordSize;
      if (paddingInDwords > 128)
        return op->emitOpError("TDM padding amount must be at most 128 dwords");
      if (paddingInDwords < 1)
        return op->emitOpError("TDM padding amount must be at least 1 dword");
    }
  }

  return success();
}

LogicalResult verifyPartitionedHintFitsSingleInstruction(
    Operation *op, gpu::MemDescType smemTy, uint32_t hint,
    std::optional<size_t> memberIdx = std::nullopt) {
  auto partitionedEnc = llvm::dyn_cast<gpu::PartitionedSharedEncodingAttr>(
      unwrapPinnedTDMLayout(smemTy.getEncoding()));
  if (!partitionedEnc)
    return success();

  unsigned numLogicalPieces = partitionedEnc.getNumLogicalPieces();
  assert(numLogicalPieces > 0 &&
         "PartitionedSharedEncoding must have numLogicalPieces >= 1");
  unsigned K = llvm::popcount(hint);
  if (K % numLogicalPieces == 0)
    return success();

  InFlightDiagnostic diag =
      op->emitOpError("warp_used_hint with a partitioned shared encoding must "
                      "select K active warps such that numLogicalPieces "
                      "divides K so the copy fits in a single TDM instruction");
  if (memberIdx)
    diag << " (member " << *memberIdx << " got K = " << K
         << ", numLogicalPieces = " << numLogicalPieces << ")";
  else
    diag << " (got K = " << K << ", numLogicalPieces = " << numLogicalPieces
         << ", partitionDim = " << partitionedEnc.getPartitionDim() << ")";
  return failure();
}
} // namespace

LogicalResult AsyncTDMCopyGlobalToLocalOp::verify() {
  auto tensorDescTy = getDesc().getType();
  auto smemTy = getResult().getType();
  if (!smemTy.getMutableMemory())
    return emitOpError("Cannot store into immutable memory");

  if (failed(verifyTDMBuffer(getOperation(), tensorDescTy, smemTy)))
    return failure();

  if (failed(verifyTDMCommonLayout(getOperation(), tensorDescTy, smemTy)))
    return failure();

  if (failed(
          verifyTDMBlockFitsSharedMemory(getOperation(), tensorDescTy, smemTy)))
    return failure();

  if (failed(verifyTDMSharedMemoryEncoding(getOperation(), smemTy)))
    return failure();

  if (failed(verifyTDMAccessPolicy(getOperation(), getCache(),
                                   getCachePolicyAttr(), getScope(),
                                   triton::CachePolicyOperation::Load)))
    return failure();

  if (auto warpUsedHintAttr = getWarpUsedHintAttr()) {
    uint32_t hint = static_cast<uint32_t>(warpUsedHintAttr.getInt());
    if (auto numWarps = gpu::maybeLookupNumWarps(getOperation())) {
      if (failed(validateWarpUsedHint(getOperation(), hint, *numWarps)))
        return failure();
    }
    if (failed(verifyPartitionedHintFitsSingleInstruction(getOperation(),
                                                          smemTy, hint)))
      return failure();
  }

  if (failed(verifyTDMLayoutConsistency(getOperation(), tensorDescTy, smemTy)))
    return failure();
  return verifyTDMSharedMemorySubview(getOperation(), smemTy);
}

// -- AsyncCopyLocalToGlobalOp --
LogicalResult AsyncCopyLocalToGlobalOp::verify() {
  // Verify the source is local memory (shared memory)
  auto srcTy = getSrc().getType();
  if (!isa<gpu::SharedMemorySpaceAttr>(srcTy.getMemorySpace()))
    return emitOpError("source must be in shared memory");

  return verifyBufferAccessPolicy(getOperation(), getCachePolicyAttr(),
                                  getScope(),
                                  triton::CachePolicyOperation::Store);
}

LogicalResult AsyncTDMFusedCopyGlobalToLocalOp::verify() {
  size_t numMembers = getDescs().size();
  if (numMembers < 2 || numMembers > 4)
    return emitOpError("requires 2 to 4 members");
  if (getDests().size() != numMembers)
    return emitOpError(
        "requires the same number of descriptors and destinations");
  if (getWarpUsedHints().size() != numMembers)
    return emitOpError("requires one warp_used_hint per member");
  if (!getMulticastMasks().empty()) {
    if (getMulticastMasks().size() != numMembers)
      return emitOpError("requires one multicast mask per member");
    int64_t clusterSize = gpu::lookupPhysicalNumCTAs(getOperation());
    if (clusterSize < 1 || clusterSize > 16)
      return emitOpError("multicast requires a cluster of at most 16 CTAs");
    for (Value mask : getMulticastMasks()) {
      APInt constant;
      if (!matchPattern(mask, m_ConstantInt(&constant)))
        continue;
      if (constant.isNegative() ||
          constant.getZExtValue() >= (1u << clusterSize))
        return emitOpError("multicast mask names a CTA outside the cluster");
      if (constant.popcount() > 5)
        return emitOpError("multicast masks support at most 5 recipients");
    }
  }

  if (failed(verifyTDMAccessPolicy(getOperation(), getCache(),
                                   getCachePolicyAttr(), getScope(),
                                   triton::CachePolicyOperation::Load)))
    return failure();

  auto firstDescTy = cast<triton::TensorDescType>(getDescs().front().getType());
  unsigned rank = firstDescTy.getShape().size();
  uint32_t hintUnion = 0;
  std::optional<int> numWarps = gpu::maybeLookupNumWarps(getOperation());
  for (auto [idx, member] :
       llvm::enumerate(llvm::zip(getDescs(), getDests(), getWarpUsedHints()))) {
    auto [desc, dest, hint] = member;
    auto tensorDescTy = cast<triton::TensorDescType>(desc.getType());
    auto smemTy = cast<gpu::MemDescType>(dest.getType());
    if (!smemTy.getMutableMemory())
      return emitOpError("Cannot store into immutable memory");
    if (failed(verifyTDMBuffer(getOperation(), tensorDescTy, smemTy)))
      return failure();
    if (failed(verifyTDMCommonLayout(getOperation(), tensorDescTy, smemTy)))
      return failure();
    if (failed(verifyTDMBlockFitsSharedMemory(getOperation(), tensorDescTy,
                                              smemTy)))
      return failure();
    if (failed(verifyTDMSharedMemoryEncoding(getOperation(), smemTy)))
      return failure();
    if (failed(
            verifyTDMLayoutConsistency(getOperation(), tensorDescTy, smemTy)))
      return failure();
    if (failed(verifyTDMSharedMemorySubview(getOperation(), smemTy)))
      return failure();

    if (tensorDescTy.getShape().size() != rank)
      return emitOpError(
          "requires all member descriptors to have the same rank");
    if (tensorDescTy.getElementType().getIntOrFloatBitWidth() !=
        smemTy.getElementType().getIntOrFloatBitWidth())
      return emitOpError("requires each descriptor and its destination to "
                         "have the same element bitwidth");

    uint32_t hintValue = static_cast<uint32_t>(hint);
    if (numWarps &&
        failed(validateWarpUsedHint(getOperation(), hintValue, *numWarps)))
      return failure();
    if (hintUnion & hintValue)
      return emitOpError("requires pairwise-disjoint warp_used_hint values");
    hintUnion |= hintValue;

    if (failed(verifyPartitionedHintFitsSingleInstruction(
            getOperation(), smemTy, hintValue, idx)))
      return failure();
  }

  return success();
}

LogicalResult AsyncTDMCopyLocalToGlobalOp::verify() {
  auto tensorDescTy = getDesc().getType();
  auto smemTy = getSrc().getType();

  // Until store lowering handles rank differences, require one shared memory
  // dimension per descriptor dimension.
  if (tensorDescTy.getShape().size() != smemTy.getRank())
    return emitOpError("TDM store requires the tensor descriptor and shared "
                       "memory source to have the same rank; rank-reducing "
                       "stores are not yet supported");

  if (failed(verifyTDMAccessPolicy(getOperation(), getCache(),
                                   getCachePolicyAttr(), getScope(),
                                   triton::CachePolicyOperation::Store)))
    return failure();

  if (failed(verifyTDMBuffer(getOperation(), tensorDescTy, smemTy)))
    return failure();

  if (failed(verifyTDMCommonLayout(getOperation(), tensorDescTy, smemTy)))
    return failure();

  auto enc = unwrapPinnedTDMLayout(smemTy.getEncoding());
  auto partitionedEnc = llvm::dyn_cast<gpu::PartitionedSharedEncodingAttr>(enc);
  if (partitionedEnc) {
    if (failed(verifyTDMSharedMemoryEncoding(getOperation(), smemTy)))
      return failure();
    enc = partitionedEnc.getPartitionLayout();
  }
  auto paddedEnc = llvm::dyn_cast<gpu::PaddedSharedEncodingAttr>(enc);
  if (!paddedEnc && !llvm::isa<gpu::SwizzledSharedEncodingAttr>(enc))
    return emitOpError("Invalid shared memory layout for TDM");

  auto blockShape = tensorDescTy.getShape();
  if (paddedEnc) {
    // Check if we can apply the padding workaround, see the lowering to LLVM
    // for more details.
    auto intervals = paddedEnc.getIntervals();
    if (intervals.size() != 1)
      return emitOpError("TDM store only supports single interval paddings.");

    SmallVector<int64_t> shapePerCTA;
    if (partitionedEnc) {
      shapePerCTA = triton::gpu::getShapePerCTA(smemTy);
      if (partitionedEnc.getPartitionDim() == shapePerCTA.size() - 1)
        shapePerCTA.back() /= partitionedEnc.getNumLogicalPieces();
    } else {
      shapePerCTA = triton::gpu::getShapePerCTA(paddedEnc, blockShape);
    }
    if (intervals[0] != shapePerCTA.back())
      return emitOpError("TDM store padding is only supported when padding "
                         "interval equals the innermost block dimension (got "
                         "padInterval=")
             << intervals[0] << ", innermost dimension=" << shapePerCTA.back()
             << ")";
  }

  if (failed(verifyTDMLayoutConsistency(getOperation(), tensorDescTy, smemTy)))
    return failure();
  return verifyTDMSharedMemorySubview(getOperation(), smemTy);
}

LogicalResult AsyncTDMScatterOp::verify() {
  auto tensorDescTy = getDesc().getType();
  auto smemTy = getSrc().getType();

  // TDM scatter mode only supports 2D tensors
  auto blockShape = tensorDescTy.getShape();
  if (blockShape.size() != 2)
    return emitOpError("TDM scatter only supports 2D tensors, got ")
           << blockShape.size() << "D";

  if (failed(verifyBufferAccessPolicy(getOperation(), getCachePolicyAttr(),
                                      getScope(),
                                      triton::CachePolicyOperation::Store)))
    return failure();

  auto enc = unwrapPinnedTDMLayout(smemTy.getEncoding());
  if (auto partitionedEnc =
          llvm::dyn_cast<gpu::PartitionedSharedEncodingAttr>(enc)) {
    if (failed(verifyTDMSharedMemoryEncoding(getOperation(), smemTy)))
      return failure();
    if (partitionedEnc.getPartitionDim() != 0)
      return emitOpError("NYI: TDM scatter only supports partitioning along "
                         "rows (partitionDim 0)");
    enc = partitionedEnc.getPartitionLayout();
  }
  if (!llvm::isa<gpu::PaddedSharedEncodingAttr>(enc) &&
      !llvm::isa<gpu::SwizzledSharedEncodingAttr>(enc))
    return emitOpError("Invalid shared memory layout for TDM");

  if (getIntOrFloatOrPtrBitWidth(smemTy.getElementType()) < 8)
    return emitOpError("TDM scatter requires element types of at least 8 bits");

  auto dstRowIndicesType = cast<RankedTensorType>(getDstRowIndices().getType());
  if (dstRowIndicesType.getRank() != 1)
    return emitOpError("dst_row_indices must be a 1D tensor");

  // Element type (i16 or i32) is already verified by ODS constraint
  // TensorOf<[I16, I32]>

  int64_t numIndices = dstRowIndicesType.getShape()[0];
  if (!llvm::isPowerOf2_64(numIndices))
    return emitOpError("dst_row_indices size must be a power of 2, got ")
           << numIndices;

  if (failed(verifyTDMBuffer(getOperation(), tensorDescTy, smemTy, numIndices)))
    return failure();

  if (failed(verifyTDMCommonLayout(getOperation(), tensorDescTy, smemTy)))
    return failure();

  if (auto paddedEnc = llvm::dyn_cast<gpu::PaddedSharedEncodingAttr>(enc)) {
    // Check if we can apply the padding workaround, see the lowering to LLVM
    // for more details.
    auto intervals = paddedEnc.getIntervals();
    if (intervals.size() != 1)
      return emitOpError("TDM scatter only supports single interval paddings.");

    auto shapePerCTA = triton::gpu::getShapePerCTA(smemTy);
    if (intervals[0] != shapePerCTA.back())
      return emitOpError("TDM scatter padding is only supported when padding "
                         "interval equals the innermost block dimension (got "
                         "padInterval=")
             << intervals[0] << ", innermost dimension=" << shapePerCTA.back()
             << ")";
  }

  if (failed(verifyTDMGatherScatterLayout(getOperation(), dstRowIndicesType,
                                          smemTy, "scatter", "source")))
    return failure();

  if (failed(verifyTDMLayoutConsistency(getOperation(), tensorDescTy, smemTy)))
    return failure();
  return verifyTDMSharedMemorySubview(getOperation(), smemTy);
}

LogicalResult AsyncTDMGatherOp::verify() {
  auto tensorDescTy = getDesc().getType();
  auto smemTy = getDst().getType();
  if (!smemTy.getMutableMemory())
    return emitOpError("Cannot store into immutable memory");

  // TDM gather mode only supports 2D tensors
  auto blockShape = tensorDescTy.getShape();
  if (blockShape.size() != 2)
    return emitOpError("TDM gather only supports 2D tensors, got ")
           << blockShape.size() << "D";

  if (failed(verifyBufferAccessPolicy(getOperation(), getCachePolicyAttr(),
                                      getScope(),
                                      triton::CachePolicyOperation::Load)))
    return failure();

  auto enc = unwrapPinnedTDMLayout(smemTy.getEncoding());
  if (auto partitionedEnc =
          llvm::dyn_cast<gpu::PartitionedSharedEncodingAttr>(enc)) {
    if (failed(verifyTDMSharedMemoryEncoding(getOperation(), smemTy)))
      return failure();
    if (partitionedEnc.getPartitionDim() != 0)
      return emitOpError("NYI: TDM gather only supports partitioning along "
                         "rows (partitionDim 0)");
    enc = partitionedEnc.getPartitionLayout();
  }
  if (!llvm::isa<gpu::PaddedSharedEncodingAttr>(enc) &&
      !llvm::isa<gpu::SwizzledSharedEncodingAttr>(enc))
    return emitOpError("Invalid shared memory layout for TDM");

  if (getIntOrFloatOrPtrBitWidth(smemTy.getElementType()) < 8)
    return emitOpError("TDM gather requires element types of at least 8 bits");

  auto srcRowIndicesType = cast<RankedTensorType>(getSrcRowIndices().getType());
  if (srcRowIndicesType.getRank() != 1)
    return emitOpError("src_row_indices must be a 1D tensor");

  // Element type (i16 or i32) is already verified by ODS constraint
  // TensorOf<[I16, I32]>

  int64_t numIndices = srcRowIndicesType.getShape()[0];
  if (!llvm::isPowerOf2_64(numIndices))
    return emitOpError("src_row_indices size must be a power of 2, got ")
           << numIndices;

  if (failed(verifyTDMBuffer(getOperation(), tensorDescTy, smemTy, numIndices)))
    return failure();

  if (failed(verifyTDMCommonLayout(getOperation(), tensorDescTy, smemTy)))
    return failure();

  if (auto paddedEnc = llvm::dyn_cast<gpu::PaddedSharedEncodingAttr>(enc)) {
    if (!(paddedEnc.getIntervals().size() == 1 &&
          paddedEnc.getPaddings().size() == 1))
      return emitOpError(
          "TDM gather does not support multiple interval-padding pairs");

    auto shapePerCTA = triton::gpu::getShapePerCTA(smemTy);
    if (shapePerCTA.back() % paddedEnc.getIntervals()[0] != 0)
      return emitOpError(
                 "TDM gather padding interval must divide the innermost "
                 "block dimension (got padInterval=")
             << paddedEnc.getIntervals()[0]
             << ", innermost dimension=" << shapePerCTA.back() << ")";
  }
  if (failed(verifyTDMGatherScatterLayout(getOperation(), srcRowIndicesType,
                                          smemTy, "gather", "destination")))
    return failure();

  if (failed(verifyTDMLayoutConsistency(getOperation(), tensorDescTy, smemTy)))
    return failure();
  return verifyTDMSharedMemorySubview(getOperation(), smemTy);
}

// -- UpdateTensorDescriptorOp --
LogicalResult UpdateTensorDescriptorOp::verify() {
  auto descTy = getDesc().getType();
  if (failed(verifyTDMDescriptor(getOperation(), descTy)))
    return failure();
  size_t rank = descTy.getBlockType().getRank();

  if (!getAddOffsets().empty() && getAddOffsets().size() != rank)
    return emitOpError("expected ")
           << rank << " add_offsets to match descriptor rank, got "
           << getAddOffsets().size();

  if (!getSetBounds().empty() && getSetBounds().size() != rank)
    return emitOpError("expected ")
           << rank << " set_bounds to match descriptor rank, got "
           << getSetBounds().size();

  // At least one mutation parameter must be provided -- a no-op update is
  // either a user mistake or should be folded by canonicalizer.
  if (getAddOffsets().empty() && getSetBounds().empty() && !getPred())
    return emitOpError("must provide at least one of add_offsets, set_bounds, "
                       "or pred");

  if (getClampBounds()) {
    if (getAddOffsets().empty())
      return emitOpError("clamp_bounds requires add_offsets");
    if (!getSetBounds().empty())
      return emitOpError("clamp_bounds and set_bounds are mutually exclusive");
  }

  return success();
}

// -- DecodeTensorDescriptorOp --
LogicalResult DecodeTensorDescriptorOp::verify() {
  auto descTy = getDesc().getType();
  auto blockTy = descTy.getSignlessBlockType();
  size_t rank = blockTy.getRank();
  if (rank == 0 || rank > 5)
    return emitOpError("expected descriptor rank between 1 and 5, got ")
           << rank;
  auto basePtrTy = cast<PointerType>(getBase().getType());
  if (basePtrTy.getAddressSpace() != triton::PtrAddrSpace::Global)
    return emitOpError("base pointer must be in global address space, got ")
           << basePtrTy;
  if (basePtrTy.getPointeeType() != blockTy.getElementType())
    return emitOpError("base pointer element type ")
           << basePtrTy.getPointeeType()
           << " does not match descriptor element type "
           << blockTy.getElementType();
  if (getShape().size() != rank)
    return emitOpError("expected ")
           << rank << " shape results to match descriptor rank, got "
           << getShape().size();
  if (getStrides().size() != rank)
    return emitOpError("expected ")
           << rank << " stride results to match descriptor rank, got "
           << getStrides().size();
  return success();
}

namespace {
struct FoldDecodeMakeTensorDescriptor
    : public OpRewritePattern<DecodeTensorDescriptorOp> {
  using OpRewritePattern<DecodeTensorDescriptorOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(DecodeTensorDescriptorOp op,
                                PatternRewriter &rewriter) const override {
    auto makeDesc = op.getDesc().getDefiningOp<triton::MakeTensorDescOp>();
    if (!makeDesc)
      return failure();
    if (makeDesc.getBase().getType() != op.getBase().getType() ||
        makeDesc.getShape().size() != op.getShape().size() ||
        makeDesc.getStrides().size() != op.getStrides().size())
      return failure();
    SmallVector<Value> replacements;
    replacements.reserve(1 + makeDesc.getShape().size() +
                         makeDesc.getStrides().size());
    replacements.push_back(makeDesc.getBase());
    replacements.append(makeDesc.getShape().begin(), makeDesc.getShape().end());
    replacements.append(makeDesc.getStrides().begin(),
                        makeDesc.getStrides().end());
    rewriter.replaceOp(op, replacements);
    return success();
  }
};
} // namespace

void DecodeTensorDescriptorOp::getCanonicalizationPatterns(
    RewritePatternSet &results, MLIRContext *context) {
  results.add<FoldDecodeMakeTensorDescriptor>(context);
}

// -- InitBarrierOp --
LogicalResult InitBarrierOp::verify() {
  if (getCount() < 1)
    return emitOpError("count must be greater than or equal to 1");
  return success();
}

TypedValue<gpu::MemDescType> InitBarrierOp::getBarrier() { return getAlloc(); }

// -- WaitBarrierOp --
TypedValue<gpu::MemDescType> WaitBarrierOp::getBarrier() { return getAlloc(); }

// -- ArriveBarrierOp --
LogicalResult ArriveBarrierOp::verify() {
  if (getCount() < 1)
    return emitOpError("count must be greater than or equal to 1");
  return success();
}

TypedValue<gpu::MemDescType> ArriveBarrierOp::getBarrier() {
  return getAlloc();
}

LogicalResult TDMPrefetchOp::verify() {
  if (failed(verifyTDMDescriptor(getOperation(), getDesc().getType())))
    return failure();
  if (getIndices().size() != getDesc().getType().getShape().size())
    return emitOpError("requires one index per descriptor dimension");
  return success();
}

// -- TDMPrefetchOp --
// This op optionally returns the prefetch offsets (testing-only). When
// `returnOffsets` is absent, it produces no results. When present, it yields an
// int64 tensor of the prefetch addresses relative to the tensor base. The
// tensor shape is:
//   [num_programs, block_shape[:-1], block_shape[-1] / elements_per_prefetch]
// i.e., the last dimension is scaled by how many elements fit in one 256-byte
// prefetch. Values are the byte offsets added to the base pointer for each
// prefetch instruction.
LogicalResult TDMPrefetchOp::inferReturnTypes(
    MLIRContext *context, std::optional<Location> location, ValueRange operands,
    DictionaryAttr attributes, PropertyRef properties, RegionRange regions,
    SmallVectorImpl<Type> &inferredReturnTypes) {
  TDMPrefetchOp::Adaptor ad(operands, attributes, properties, regions);

  // If returnOffsets is not set the op will not return any results
  if (!ad.getReturnOffsets().has_value()) {
    return success();
  }

  auto descType = cast<triton::TensorDescType>(ad.getDesc().getType());
  auto blockShape = descType.getShape();
  auto elementType = descType.getElementType();

  // Lookup the module to get the number of threads per warp, number of warps
  // and number of CTAs
  ModuleOp mod;
  for (auto operand : operands) {
    if (auto op = operand.getDefiningOp()) {
      mod = op->getParentOfType<ModuleOp>();
      break;
    } else if (auto blockArg = dyn_cast<BlockArgument>(operand)) {
      auto parentOp = blockArg.getOwner()->getParentOp();
      if (parentOp) {
        mod = parentOp->getParentOfType<ModuleOp>();
        break;
      }
    }
  }
  assert(mod);

  auto threadsPerWarp = triton::gpu::TritonGPUDialect::getThreadsPerWarp(mod);
  auto numWarps = triton::gpu::lookupNumWarps(mod);
  auto numCTAs = triton::gpu::TritonGPUDialect::getNumCTAs(mod);

  // Prefetches 256 bytes into L2
  const int bytesPerPrefetch = 256;
  int elemPerPrefetch =
      (bytesPerPrefetch * 8) / getIntOrFloatOrPtrBitWidth(elementType);

  // Scale the block shape by the number of elements per prefetch
  SmallVector<int64_t> scaledBlockShape(blockShape.begin(), blockShape.end());
  scaledBlockShape.back() =
      ceil<int64_t>(scaledBlockShape.back(), elemPerPrefetch);

  // Use the default blocked encoding to unroll the TDM tile
  auto enc = triton::gpu::getDefaultBlockedEncoding(
      context, scaledBlockShape, numWarps, threadsPerWarp, numCTAs);
  IntegerType i64Type = IntegerType::get(context, 64);
  auto tensorTy = RankedTensorType::get(scaledBlockShape, i64Type, enc);

  inferredReturnTypes.push_back(tensorTy);

  return success();
}

// -- PredicatedOpInterface implementations --

Value BufferLoadOp::getPredicateOperand() { return getMask(); }
void BufferLoadOp::setPredicateOperand(Value pred) {
  getMaskMutable().assign(pred);
}
Type BufferLoadOp::getPredicateOperandTypeLike() {
  return getOffsets().getType();
}

Value BufferLoadToLocalOp::getPredicateOperand() { return getMask(); }
void BufferLoadToLocalOp::setPredicateOperand(Value pred) {
  getMaskMutable().assign(pred);
}
Type BufferLoadToLocalOp::getPredicateOperandTypeLike() {
  return getOffsets().getType();
}

Value BufferAtomicRMWOp::getPredicateOperand() { return getMask(); }
void BufferAtomicRMWOp::setPredicateOperand(Value pred) {
  getMaskMutable().assign(pred);
}
Type BufferAtomicRMWOp::getPredicateOperandTypeLike() {
  return getOffsets().getType();
}

Value BufferStoreOp::getPredicateOperand() { return getMask(); }
void BufferStoreOp::setPredicateOperand(Value pred) {
  getMaskMutable().assign(pred);
}
Type BufferStoreOp::getPredicateOperandTypeLike() {
  return getOffsets().getType();
}

Value AsyncCopyLocalToGlobalOp::getPredicateOperand() { return getMask(); }
void AsyncCopyLocalToGlobalOp::setPredicateOperand(Value pred) {
  getMaskMutable().assign(pred);
}
Type AsyncCopyLocalToGlobalOp::getPredicateOperandTypeLike() {
  return getDst().getType();
}

Value TDMPrefetchOp::getPredicateOperand() { return getPred(); }
void TDMPrefetchOp::setPredicateOperand(Value pred) {
  getPredMutable().assign(pred);
}
Type TDMPrefetchOp::getPredicateOperandTypeLike() {
  return IntegerType::get(getContext(), 1);
}

} // namespace mlir::triton::amdgpu
