#include "triton/Analysis/Utility.h"

#include <deque>

#include "mlir/Analysis/DataFlow/ConstantPropagationAnalysis.h"
#include "mlir/Analysis/DataFlow/DeadCodeAnalysis.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/Dialect.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Support/LLVM.h"
#include "triton/Analysis/Allocation.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/Triton/IR/Utility.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/LinearLayoutConversions.h"
#include "triton/Dialect/TritonGPU/Transforms/Utility.h"
#include "triton/Dialect/TritonNvidiaGPU/IR/Dialect.h"
#include "triton/Tools/LayoutUtils.h"
#include "triton/Tools/LinearLayout.h"
#include "triton/Tools/Sys/GetEnv.h"
#include "llvm/ADT/SmallSet.h"

namespace mlir {

using namespace triton;
using namespace triton::gpu;

bool isZeroFillConst(Value v) {
  if (auto splat = v.getDefiningOp<triton::SplatOp>())
    return isZeroFillConst(splat.getSrc());
  if (auto bitcast = v.getDefiningOp<triton::BitcastOp>())
    return isZeroFillConst(bitcast.getSrc());
  auto constantOp = v.getDefiningOp<arith::ConstantOp>();
  if (!constantOp)
    return false;
  if (auto attr = dyn_cast<IntegerAttr>(constantOp.getValueAttr()))
    return attr.getValue().isZero();
  if (auto attr = dyn_cast<FloatAttr>(constantOp.getValueAttr()))
    return attr.getValue().bitcastToAPInt().isZero();
  if (auto denseAttr = dyn_cast<DenseFPElementsAttr>(constantOp.getValueAttr()))
    return denseAttr.isSplat() &&
           denseAttr.getSplatValue<APFloat>().bitcastToAPInt().isZero();
  if (auto denseAttr =
          dyn_cast<DenseIntElementsAttr>(constantOp.getValueAttr()))
    return denseAttr.isSplat() && denseAttr.getSplatValue<APInt>().isZero();
  return false;
}

// A non-binary digit of `layout` keeps its mixed-radix dim at the layout's
// size.
static SmallVector<std::pair<StringAttr, int32_t>>
inferOutDims(const LinearLayout &layout, const LinearLayout::BasesT &bases) {
  SmallVector<std::pair<StringAttr, int32_t>> outDims;
  for (StringAttr outDim : layout.getOutDimNames())
    outDims.emplace_back(outDim, 1);

  for (const auto &[inDim, inDimBases] : bases) {
    for (auto [digit, basis] : llvm::enumerate(inDimBases)) {
      bool binary = layout.getInputRadix(inDim, digit) == 2;
      for (int i = 0; i < basis.size(); i++) {
        int32_t size = binary || basis[i] == 0
                           ? llvm::NextPowerOf2(basis[i])
                           : layout.getOutDimSize(outDims[i].first);
        outDims[i].second = std::max<int32_t>(outDims[i].second, size);
      }
    }
  }
  return outDims;
}

ReduceOpHelper::ReduceOpHelper(triton::ReduceOp op)
    : op(op), srcTy(op.getInputTypes().front()), srcShape(srcTy.getShape()),
      srcEncoding(srcTy.getEncoding()), axis(op.getAxis()) {}

SmallVector<unsigned> ReduceOpHelper::getOrderWithAxisAtBeginning() {
  auto order = toLinearEncoding(srcTy).getOrder();
  auto it = std::find(order.begin(), order.end(), axis);
  // delete the axis from order
  order.erase(it);
  // insert axis at the beginning of order
  order.insert(order.begin(), axis);
  return order;
}

unsigned ReduceOpHelper::getContigPerThreadOnReductionAxis() {
  return toLinearEncoding(srcTy).getContigPerThread()[axis];
}

// Thread offset is the lane stride between adjacent threads with unique data on
// the reduction axis within the warp.
unsigned ReduceOpHelper::getThreadOffsetOnReductionAxis() {
  auto *ctx = srcEncoding.getContext();
  auto linearLayout = toLinearLayout(srcTy);
  auto kLane = mlir::StringAttr::get(ctx, "lane");
  const auto &bases = linearLayout.getBases();
  const auto &lanes = bases.find(kLane)->second;
  auto offset = 1;
  for (const auto &lane : lanes) {
    if (lane[axis] != 0)
      break;
    offset *= 2;
  }
  return offset;
}

bool triton::canUseWarpBallotHistogram(HistogramOp op) {
  int numBins = op.getType().getNumElements();
  // Limit ballot and reduction overhead relative to shared-memory atomics.
  return !hasCrossCTAScratch(op) && numBins <= 2 &&
         numBins * gpu::lookupNumWarps(op) <= 4;
}

unsigned ReduceOpHelper::getInterWarpSizeWithUniqueData() {
  return getWarpsPerCTA(srcEncoding, srcShape)[axis];
}

unsigned ReduceOpHelper::getIntraWarpSizeWithUniqueData() {
  return getThreadsPerWarp(srcEncoding, srcShape)[axis];
}

unsigned ReduceOpHelper::getNumRegGroupsOnAxis() {
  auto reductionOrderingAttr =
      op->getAttrOfType<StringAttr>("reduction_ordering");
  if (!reductionOrderingAttr ||
      reductionOrderingAttr.getValue() != "inner_tree")
    return 1;

  auto *ctx = srcEncoding.getContext();
  auto linearLayout = toLinearLayout(srcTy);
  auto kRegister = mlir::StringAttr::get(ctx, "register");
  auto kLane = mlir::StringAttr::get(ctx, "lane");
  auto kWarp = mlir::StringAttr::get(ctx, "warp");
  auto kBlock = mlir::StringAttr::get(ctx, "block");

  unsigned contigPerThread = getContigPerThreadOnReductionAxis();
  assert(contigPerThread > 0 &&
         "contiguous elements per thread on reduction axis must be > 0");

  llvm::SmallSet<unsigned, 4> groupBases;
  for (unsigned reg = 0; reg < linearLayout.getInDimSize(kRegister); ++reg) {
    auto idxs = linearLayout.apply(
        {{kRegister, reg}, {kLane, 0}, {kWarp, 0}, {kBlock, 0}});
    assert(idxs.size() == srcShape.size());
    unsigned axisOffset = idxs[axis].second;
    groupBases.insert((axisOffset / contigPerThread) * contigPerThread);
  }

  return groupBases.empty() ? 1 : groupBases.size();
}

bool ReduceOpHelper::isWarpSynchronous() {
  if (srcShape[axis] == 1)
    return true;
  if (getWarpsPerCTA(srcEncoding, srcShape)[axis] != 1)
    return false;
  return true;
}

SmallVector<unsigned> ReduceOpHelper::getScratchRepShape() {
  SmallVector<unsigned> smemShape;
  if (isWarpSynchronous())
    return {0, 0};

  smemShape = convertType<unsigned>(srcShape);
  unsigned numRegGroups = getNumRegGroupsOnAxis();
  smemShape[axis] = numRegGroups * getInterWarpSizeWithUniqueData();

  return smemShape;
}

unsigned ReduceOpHelper::getScratchSizeInBytes(
    GetNumScratchElemsFn numScratchElemsGetter) {
  auto getLegacyScratchSize = [&]() {
    auto smemShape = getScratchRepShape();
    auto elems = product<unsigned>(smemShape);
    unsigned bytesPerElem = 0;
    for (const auto &ty : op.getElementTypes()) {
      bytesPerElem += ceil<unsigned>(ty.getIntOrFloatBitWidth(), 8);
    }
    return bytesPerElem * elems;
  };

  auto kLane = StringAttr::get(op.getContext(), "lane");
  auto regLl = reducedRegLaneLayout(srcTy, axis);
  auto kAxis = *(regLl.getOutDimNames().begin() + axis);
  if (regLl.getOutDimSize(kAxis) != 1)
    return getLegacyScratchSize();

  // Successive reduction stages reuse the scratch allocation.
  unsigned bytes = 0;
  while (regLl.getOutDimSize(kAxis) != 1) {
    auto tmpLl = getInterWarpReductionLayout(regLl, axis);
    auto config = getScratchConfig(regLl, tmpLl, numScratchElemsGetter);
    bytes = std::max(bytes, config.sizeInBytes);
    regLl = zeroBasesAlongDimAndReorder(tmpLl, axis, kLane);
  }
  return bytes;
}

bool ReduceOpHelper::isReduceWithinCTA() {
  return getCTASplitNum(srcEncoding, srcShape)[axis] == 1;
}

bool ReduceOpHelper::isAssociative() {
  if (srcShape[axis] <= 2)
    return true;
  // Reductions with more than two elements are treated as non-associative
  // if their combiner contains an addf or mulf operation.
  return !op.getCombineOp()
              .walk([](Operation *nestedOp) {
                return isa<arith::AddFOp, arith::MulFOp>(nestedOp)
                           ? WalkResult::interrupt()
                           : WalkResult::advance();
              })
              .wasInterrupted();
}

ReduceOpHelper::InThreadVectorizeOpKind
ReduceOpHelper::getInThreadVectorizeOpKind(bool supportBitwidth16Elementwise,
                                           bool supportBitwidth32Elementwise) {
  Operation *combiner = op.getSingleCombiner();
  if (!combiner)
    return InThreadVectorizeOpKind::None;

  Type elemTy = srcTy.getElementType();
  unsigned bitwidth = getIntOrFloatOrPtrBitWidth(elemTy);
  if (bitwidth == 16 && !supportBitwidth16Elementwise)
    return InThreadVectorizeOpKind::None;
  if (bitwidth == 32 && !supportBitwidth32Elementwise)
    return InThreadVectorizeOpKind::None;

  bool is16Bit = bitwidth == 16;
  bool isF32 = elemTy.isF32();
  if (!is16Bit && !isF32)
    return InThreadVectorizeOpKind::None;

  if (isa<arith::AddFOp>(combiner)) {
    return InThreadVectorizeOpKind::AddF;
  }
  if (isa<arith::MulFOp>(combiner)) {
    return InThreadVectorizeOpKind::MulF;
  }
  if (isa<arith::MinNumFOp>(combiner)) {
    return is16Bit ? InThreadVectorizeOpKind::MinNumF
                   : InThreadVectorizeOpKind::None;
  }
  if (isa<arith::MaxNumFOp>(combiner)) {
    return is16Bit ? InThreadVectorizeOpKind::MaxNumF
                   : InThreadVectorizeOpKind::None;
  }
  if (isa<arith::MinimumFOp>(combiner)) {
    return is16Bit ? InThreadVectorizeOpKind::MinimumF
                   : InThreadVectorizeOpKind::None;
  }
  if (isa<arith::MaximumFOp>(combiner)) {
    return is16Bit ? InThreadVectorizeOpKind::MaximumF
                   : InThreadVectorizeOpKind::None;
  }

  if (!elemTy.isInteger(16))
    return InThreadVectorizeOpKind::None;

  if (isa<arith::AddIOp>(combiner)) {
    return InThreadVectorizeOpKind::AddI;
  }
  if (isa<arith::MulIOp>(combiner)) {
    return InThreadVectorizeOpKind::MulI;
  }
  if (isa<arith::MinSIOp>(combiner)) {
    return InThreadVectorizeOpKind::MinSI;
  }
  if (isa<arith::MaxSIOp>(combiner)) {
    return InThreadVectorizeOpKind::MaxSI;
  }
  if (isa<arith::MinUIOp>(combiner)) {
    return InThreadVectorizeOpKind::MinUI;
  }
  if (isa<arith::MaxUIOp>(combiner)) {
    return InThreadVectorizeOpKind::MaxUI;
  }

  return InThreadVectorizeOpKind::None;
}

LayoutConversionScratchConfig getLayoutConversionScratchConfig(
    const LinearLayout &src, const LinearLayout &dst,
    ArrayRef<Type> elementTypes, GetNumScratchElemsFn numScratchElemsGetter) {
  LayoutConversionScratchConfig config;
  config.offsets.resize(elementTypes.size(), 0);
  if (!cvtNeedsSharedMemory(src, dst))
    return config;
  auto bitwidthOf = [](Type type) {
    return std::max(8, getIntOrFloatOrPtrBitWidth(type));
  };
  auto indices = llvm::to_vector(llvm::seq<unsigned>(elementTypes.size()));
  llvm::stable_sort(indices, [&](unsigned i, unsigned j) {
    return bitwidthOf(elementTypes[i]) > bitwidthOf(elementTypes[j]);
  });

  // All the inputs have the same layout, so, since we order them from largest
  // bit size to smallest and the first one is aligned, by induction they are
  // all aligned. We therefore don't need to align the byte offsets computed
  // here. Compute the scratch size and base offsets together, as otherwise it
  // is quite tricky to find the correct base offsets in the lowering.
  for (unsigned idx : indices) {
    unsigned bitwidth = bitwidthOf(elementTypes[idx]);
    unsigned elems = numScratchElemsGetter
                         ? numScratchElemsGetter(src, dst, bitwidth)
                         : getNumScratchElemsSwizzledCvt(src, dst, bitwidth);
    config.offsets[idx] = config.sizeInBytes;
    config.sizeInBytes += elems * (bitwidth / 8);
  }
  return config;
}

ReduceOpHelper::ScratchConfig
ReduceOpHelper::getScratchConfig(const LinearLayout &src,
                                 const LinearLayout &dst,
                                 GetNumScratchElemsFn numScratchElemsGetter) {
  auto inputTypes = op.getInputTypes();
  auto indices = llvm::to_vector(llvm::seq<unsigned>(inputTypes.size()));
  llvm::sort(indices, [&](unsigned i, unsigned j) {
    return getBitwidth(inputTypes[i]) > getBitwidth(inputTypes[j]);
  });

  // All the inputs have the same layout, so, since we order them from largest
  // bit size to smallest and the first one is aligned, by induction they are
  // all aligned. We therefore don't need to align the byte offsets computed
  // here. Compute the scratch size and base offsets together, as otherwise it
  // is quite tricky to find the correct base offsets in the lowering.
  ScratchConfig config;
  config.offsets.resize(inputTypes.size());
  for (unsigned idx : indices) {
    unsigned bitwidth = getBitwidth(inputTypes[idx]);
    unsigned elems = numScratchElemsGetter
                         ? numScratchElemsGetter(src, dst, bitwidth)
                         : getNumScratchElemsSwizzledCvt(src, dst, bitwidth);
    config.offsets[idx] = config.sizeInBytes;
    config.sizeInBytes += elems * (bitwidth / 8);
  }
  return config;
}

LinearLayout
ReduceOpHelper::getInterWarpReductionLayout(const LinearLayout &layout,
                                            unsigned axis) {
  auto *ctx = layout.getOutDimNames().begin()->getContext();
  auto kLane = mlir::StringAttr::get(ctx, "lane");
  auto kWarp = mlir::StringAttr::get(ctx, "warp");
  auto kBlock = mlir::StringAttr::get(ctx, "block");
  auto bases = layout.getBases();
  auto &laneBases = bases[kLane];
  auto &warpBases = bases[kWarp];
  auto &blockBases = bases[kBlock];

  auto collectAxisBases = [&](ArrayRef<std::vector<int32_t>> bases) {
    SmallVector<unsigned> out;
    for (unsigned i = 0; i < bases.size(); ++i) {
      if (bases[i][axis] != 0)
        out.push_back(i);
    }
    return out;
  };

  SmallVector<unsigned> warpAxisBases = collectAxisBases(warpBases);
  SmallVector<unsigned> blockAxisBases = collectAxisBases(blockBases);

  SmallVector<unsigned> zeroLaneBases;
  for (unsigned i = 0; i < laneBases.size(); ++i) {
    if (llvm::all_of(laneBases[i], [](int32_t v) { return v == 0; }))
      zeroLaneBases.push_back(i);
  }

  auto totalAxisBases = warpAxisBases.size() + blockAxisBases.size();

  // First try to place all warp/block axis bases into lane bases that are
  // currently zero. If we can do this we will be able to perform the full
  // reduction with just one convert_layout
  if (zeroLaneBases.size() >= totalAxisBases) {
    unsigned laneIdx = 0;
    for (unsigned idx : warpAxisBases) {
      std::swap(laneBases[zeroLaneBases[laneIdx]], warpBases[idx]);
      ++laneIdx;
    }
    for (unsigned idx : blockAxisBases) {
      std::swap(laneBases[zeroLaneBases[laneIdx]], blockBases[idx]);
      ++laneIdx;
    }
    auto outDims = inferOutDims(layout, bases);
    return LinearLayout(std::move(bases), layout.getInputRadices(),
                        std::move(outDims),
                        /*requireSurjective=*/layout.isSurjective());
  }

  // If we can fit all the bases inside the lane dimension, we can perform the
  // reduction with two convert_layouts
  // The first cvt to move the relevant bases to the lane dimension
  // The second to move all the bases we moved out of the lane dimension back to
  // their original positions
  if (warpAxisBases.size() + blockAxisBases.size() <= laneBases.size()) {
    assert(totalAxisBases <= laneBases.size() &&
           "unexpected lane base count for axis layout");
    unsigned laneIdx = 0;
    for (unsigned idx : warpAxisBases) {
      std::swap(laneBases[laneIdx], warpBases[idx]);
      ++laneIdx;
    }
    for (unsigned idx : blockAxisBases) {
      std::swap(laneBases[laneIdx], blockBases[idx]);
      ++laneIdx;
    }
    auto outDims = inferOutDims(layout, bases);
    return LinearLayout(std::move(bases), layout.getInputRadices(),
                        std::move(outDims),
                        /*requireSurjective=*/layout.isSurjective());
  }

  // Assumptions (easily relaxed if AMD needs it)
  // We assume that
  // max number of warps * max number of blocks <= (max number of lanes)^2
  // We check this in logarithmic space (number of bases)
  // This is true in nvidia as the max numbers are warps=64 ctas=16 so that
  // 64 * 16 = 1024 = 32 * 32 = laneBases.size() * laneBases.size()
  // This implies that, even if we have to perform 3 cvt_layouts, we can perform
  // first one that does not cross CTAs, and then two that may cross CTAs
  assert(blockBases.size() <= laneBases.size());
  assert(warpBases.size() + blockBases.size() <= 2 * laneBases.size());

  // Otherwise, fit as many warp bases as possible into the lane dimension
  unsigned laneIdx = 0;
  for (unsigned idx : warpAxisBases) {
    std::swap(laneBases[laneIdx], warpBases[idx]);
    ++laneIdx;
    if (laneIdx >= laneBases.size())
      break;
  }

  auto outDims = inferOutDims(layout, bases);
  return LinearLayout(std::move(bases), layout.getInputRadices(),
                      std::move(outDims),
                      /*requireSurjective=*/layout.isSurjective());
}

LinearLayout ReduceOpHelper::reducedRegLaneLayout(RankedTensorType srcTy,
                                                  int axis) {
  auto *ctx = srcTy.getContext();
  auto kReg = StringAttr::get(ctx, "register");
  auto kLane = StringAttr::get(ctx, "lane");
  auto reduced = toLinearLayout(srcTy);
  reduced = actionRemoveBroadcastedRegs(reduced).apply(reduced);
  reduced = moveAxisBasesToFront(reduced, axis).apply(reduced);
  reduced = zeroBasesAlongDimAndReorder(reduced, axis, kReg);
  reduced = actionRemoveBroadcastedRegs(reduced).apply(reduced);
  reduced = zeroBasesAlongDimAndReorder(reduced, axis, kLane);
  return reduced;
}

LinearLayout
ReduceOpHelper::zeroBasesAlongDimAndReorder(const LinearLayout &layout,
                                            int axis, StringAttr dim) {
  auto bases = layout.getBases();
  for (auto &basis : bases[dim])
    basis[axis] = 0;
  auto outDims = inferOutDims(layout, bases);
  return LinearLayout(std::move(bases), layout.getInputRadices(),
                      std::move(outDims), /*requireSurjective=*/false);
}

ColumnAction ReduceOpHelper::moveAxisBasesToFront(const LinearLayout &layout,
                                                  int axis, bool isVectorized) {
  auto *ctx = layout.getOutDimNames().begin()->getContext();
  auto kReg = StringAttr::get(ctx, "register");
  size_t numBases = layout.getInDimSizeLog2(kReg);
  if (numBases == 0)
    return ColumnAction::identity(kReg, numBases);
  auto outDims = llvm::to_vector(layout.getOutDimNames());
  uint64_t axisBases = getInputBasisMask(layout, kReg, {outDims[axis]});

  // We keep the first basis where it is if it's vectorized to pack it without
  // PRMT/MOV, and then stably move the other axis bases to the front.
  auto permutation = llvm::to_vector(llvm::seq<size_t>(numBases));
  std::stable_partition(
      permutation.begin() + isVectorized, permutation.end(),
      [&](size_t i) { return axisBases & (uint64_t{1} << i); });
  return ColumnAction(permutation, kReg, numBases,
                      layout.getInputRadices(kReg));
}

ScanLoweringHelper::ScanLoweringHelper(triton::ScanOp op)
    : ScanLoweringHelper(
          triton::gpu::toLinearLayout(op.getInputTypes().front()), op.getAxis(),
          op) {}

ScanLoweringHelper::ScanLoweringHelper(const LinearLayout &inputLayout,
                                       unsigned axis)
    : ScanLoweringHelper(inputLayout, axis, {}) {}

ScanLoweringHelper::ScanLoweringHelper(const LinearLayout &inputLayout,
                                       unsigned axis, triton::ScanOp op)
    : op(op), axis(axis), originalLayout(inputLayout) {
  permutedLayout = buildPermutedLayout();
  if (!isSupported())
    return;

  auto *ctx = originalLayout.getInDimNames().begin()->getContext();
  auto kWarp = StringAttr::get(ctx, "warp");
  auto axisDim = *std::next(originalLayout.getOutDimNames().begin(), axis);
  unsigned axisSize = originalLayout.getOutDimSize(axisDim);
  // Cross-CTA scans are unsupported, so the lowest warp axis bit bounds
  // a contiguous warp-local segment.
  unsigned warpMask = getOutputBasisMask(originalLayout, {kWarp}, axisDim);
  warpSegmentSize = 1u << llvm::countr_zero(warpMask | axisSize);
  // The lowest lane axis bit also bounds a thread-local segment.
  auto kLane = StringAttr::get(ctx, "lane");
  unsigned laneMask = getOutputBasisMask(originalLayout, {kLane}, axisDim);
  threadSegmentSize = 1u << llvm::countr_zero(laneMask | warpSegmentSize);
  if (threadSegmentSize < warpSegmentSize) {
    intraWarpTotalsLayout = buildIntraWarpTotalsLayout();
    intraWarpScanLayout = buildIntraWarpScanLayout();
  }
  if (warpSegmentSize == axisSize)
    return;

  interWarpTotalsLayout = buildInterWarpTotalsLayout();
  interWarpScanLayout = buildInterWarpScanLayout();
}

LinearLayout ScanLoweringHelper::buildPermutedLayout() {
  // Remove duplicate registers and order axis register bits logically.
  // This renumbers registers without changing thread ownership.
  auto *ctx = originalLayout.getInDimNames().begin()->getContext();
  auto kReg = StringAttr::get(ctx, "register");
  auto uniqueLayout = originalLayout.removeZeroBasesAlongDim(kReg);
  const auto &regBases = uniqueLayout.getBases().lookup(kReg);
  auto permutation = llvm::to_vector(llvm::seq<size_t>(regBases.size()));
  llvm::stable_sort(permutation, [&](size_t a, size_t b) {
    unsigned x = regBases[a][axis];
    unsigned y = regBases[b][axis];
    return x && (!y || x < y);
  });
  registerOrder = ColumnAction(permutation, kReg, regBases.size());
  return registerOrder.apply(uniqueLayout);
}

static LinearLayout getScanTotalsLayout(const LinearLayout &layout,
                                        unsigned axis,
                                        unsigned valuesPerSegment) {
  auto *ctx = layout.getInDimNames().begin()->getContext();
  auto kReg = StringAttr::get(ctx, "register");
  auto bases = layout.getBases();
  for (auto &[dim, dimBases] : bases)
    for (auto &basis : dimBases)
      basis[axis] /= valuesPerSegment;
  return LinearLayout(std::move(bases),
                      llvm::to_vector(layout.getOutDimNames()))
      .removeZeroBasesAlongDim(kReg);
}

LinearLayout ScanLoweringHelper::buildIntraWarpTotalsLayout() const {
  return getScanTotalsLayout(permutedLayout, axis, threadSegmentSize);
}

LinearLayout ScanLoweringHelper::buildIntraWarpScanLayout() const {
  // Put the segment's axis bits in registers before lanes. Exchange register
  // bases for other segments or independent scans with available lane bits.
  auto *ctx = intraWarpTotalsLayout->getInDimNames().begin()->getContext();
  auto kReg = StringAttr::get(ctx, "register");
  auto kLane = StringAttr::get(ctx, "lane");
  unsigned numSegments = warpSegmentSize / threadSegmentSize;
  auto bases = intraWarpTotalsLayout->getBases();
  auto inSegment = [&](const auto &basis) {
    return basis[axis] && basis[axis] < numSegments;
  };
  // Small, ordered source scans need not move single values into registers
  // and back. Compiler-generated totals retain their register-first layout.
  // Register-owned segment bits still require the normalized scan layout.
  bool keepLayout =
      op && threadSegmentSize == 1 && bases[kReg].size() <= 2 &&
      llvm::none_of(bases[kReg], inSegment) && numSegments <= 64 &&
      llvm::none_of(bases[kLane], [](const auto &basis) {
        return llvm::all_of(basis, [](int32_t x) { return x == 0; });
      });
  unsigned expected = 1;
  for (const auto &basis : bases[kLane])
    if (inSegment(basis)) {
      keepLayout &=
          basis[axis] == expected &&
          llvm::count_if(basis, [](int32_t x) { return x != 0; }) == 1;
      expected *= 2;
    }
  if (keepLayout && expected == numSegments)
    return *intraWarpTotalsLayout;
  // Scanned totals are converted from intraWarpScanLayout back to
  // intraWarpTotalsLayout, but the separate inter-warp carries are not.
  // Only exchange when there are no partial thread prefixes to complete,
  // or when the scan does not cross warps.
  auto axisDim = StringAttr::get(ctx, "dim" + std::to_string(axis));
  bool allowExchange = threadSegmentSize == 1 ||
                       warpSegmentSize == originalLayout.getOutDimSize(axisDim);
  bool exchanged = false;
  if (allowExchange) {
    // With numSegments=16, R=[1,16], L=[2,4,8] becomes
    // R=[1,2], L=[16,4,8] before sorting and reindexing.
    for (auto &lane : bases[kLane]) {
      if (!inSegment(lane))
        continue;
      auto reg = llvm::find_if(
          bases[kReg], [&](const auto &basis) { return !inSegment(basis); });
      if (reg == bases[kReg].end())
        break;
      std::swap(lane, *reg);
      exchanged = true;
    }
  }
  llvm::stable_sort(bases[kReg], [&](const auto &a, const auto &b) {
    return inSegment(a) && !inSegment(b);
  });
  if (exchanged)
    llvm::stable_sort(bases[kLane], [&](const auto &a, const auto &b) {
      return inSegment(a) && !inSegment(b);
    });
  // Reindex bases from minor to major
  // R=[2,4,8], L=[1,16], W=[32,64] becomes
  // R=[1,2,4], L=[8,16], W=[32,64].
  unsigned next = 1;
  for (auto dim : {kReg, kLane})
    for (auto &basis : bases[dim])
      if (basis[axis] && basis[axis] < numSegments) {
        basis[axis] = next;
        next *= 2;
      }
  assert(next == numSegments);
  return LinearLayout(std::move(bases),
                      llvm::to_vector(intraWarpTotalsLayout->getOutDimNames()));
}

LinearLayout ScanLoweringHelper::buildInterWarpTotalsLayout() const {
  // Collapse warp-local segments in the layout that holds their prefixes.
  const auto &sourceLayout =
      intraWarpScanLayout ? *intraWarpScanLayout : permutedLayout;
  unsigned valuesPerSegment = warpSegmentSize;
  if (intraWarpScanLayout)
    valuesPerSegment /= threadSegmentSize;
  return getScanTotalsLayout(sourceLayout, axis, valuesPerSegment);
}

LinearLayout ScanLoweringHelper::buildInterWarpScanLayout() {
  constexpr unsigned maxRegisterWords = 8;
  constexpr unsigned maxLaneWords = 128;

  auto *ctx = interWarpTotalsLayout->getInDimNames().begin()->getContext();
  auto kReg = StringAttr::get(ctx, "register");
  auto kLane = StringAttr::get(ctx, "lane");
  auto axisDim = StringAttr::get(ctx, "dim" + std::to_string(axis));
  unsigned numSegments = interWarpTotalsLayout->getOutDimSize(axisDim);
  auto independentLayout = interWarpTotalsLayout->resizeOutDim(axisDim, 1);
  auto bases = independentLayout.getBases();
  unsigned independentRegs =
      independentLayout.removeZeroBasesAlongDim(kReg).getInDimSize(kReg);
  unsigned independentLanes =
      independentLayout.removeZeroBasesAlongDim(kLane).getInDimSize(kLane);
  unsigned scanLanes = std::min<unsigned>(
      numSegments, independentLayout.getInDimSize(kLane) / independentLanes);
  unsigned words = 0;
  for (Type type : op.getElementTypes())
    words += llvm::divideCeil(getIntOrFloatOrPtrBitWidth(type), 32u);
  unsigned registerWords = numSegments * independentRegs * words;
  unsigned laneWords = numSegments * words / scanLanes;

  if (registerWords <= maxRegisterWords)
    interWarpScanType = InterWarpScanType::Registers;
  else if (laneWords <= maxLaneWords)
    interWarpScanType = InterWarpScanType::Warp;
  else {
    const auto &source =
        intraWarpScanLayout ? *intraWarpScanLayout : permutedLayout;
    uint64_t sourceLaneMask = getInputBasisMask(source, kLane, {axisDim});
    uint64_t totalsLaneMask =
        getInputBasisMask(*interWarpTotalsLayout, kLane, {axisDim});
    // Unmerged lane contributions correspond to independent segments.
    // TODO(Keren): relax the constraint.
    if (sourceLaneMask == totalsLaneMask)
      interWarpScanType = InterWarpScanType::Grouped;
    else
      interWarpScanType = scanLanes > 1 ? InterWarpScanType::Warp
                                        : InterWarpScanType::Registers;
  }

  unsigned next = 1;
  if (interWarpScanType == InterWarpScanType::Warp)
    for (auto &basis : bases[kLane])
      if (next < numSegments &&
          llvm::all_of(basis, [](int32_t x) { return x == 0; })) {
        basis[axis] = next;
        next *= 2;
      }
  while (next < numSegments) {
    std::vector<int32_t> basis(interWarpTotalsLayout->getNumOutDims(), 0);
    basis[axis] = next;
    bases[kReg].push_back(std::move(basis));
    next *= 2;
  }
  return LinearLayout(std::move(bases),
                      llvm::to_vector(interWarpTotalsLayout->getOutDimNames()))
      .removeZeroBasesAlongDim(kReg);
}

bool ScanLoweringHelper::isSupported() {
  // A CTA may own or replicate an independent scan, but two CTAs cannot own
  // different parts of one scan's axis. TODO(Keren): support cross-CTA scans
  auto *ctx = originalLayout.getInDimNames().begin()->getContext();
  auto axisDim = *std::next(originalLayout.getOutDimNames().begin(), axis);
  return originalLayout.sublayoutIsZero({StringAttr::get(ctx, "block")},
                                        {axisDim});
}

LayoutConversionScratchConfig
ScanLoweringHelper::getGroupedInterWarpScratchConfig() const {
  auto scanOp = op;
  return getLayoutConversionScratchConfig(
      *interWarpTotalsLayout, *interWarpScanLayout, scanOp.getElementTypes(),
      [](const LinearLayout &src, const LinearLayout &, unsigned) {
        return src.getTotalOutDimSize();
      });
}

unsigned ScanLoweringHelper::getScratchSizeInBytes(
    GetNumScratchElemsFn numScratchElemsGetter) {
  if (!interWarpTotalsLayout)
    return 0;
  assert(op && "scratch sizing requires a scan operation");
  if (interWarpScanType == InterWarpScanType::Grouped)
    return getGroupedInterWarpScratchConfig().sizeInBytes;
  return getLayoutConversionScratchConfig(
             *interWarpTotalsLayout, *interWarpScanLayout, op.getElementTypes(),
             numScratchElemsGetter)
      .sizeInBytes;
}

// The scan indexes registers as a blocked layout does: elements, then blocks,
// each in `order`. Map each blocked index to its mixed-radix source register,
// or return empty if ScanOp::getBlockedTile rejects the layout.
static SmallVector<unsigned>
computeBlockedToSrc(triton::gpu::LinearEncodingAttr encoding,
                    ArrayRef<int64_t> shape, ArrayRef<unsigned> order) {
  const LinearLayout &ll = encoding.getLinearLayout();
  std::optional<SmallVector<unsigned>> tile = ScanOp::getBlockedTile(ll);
  if (!tile)
    return {};
  auto kReg = StringAttr::get(encoding.getContext(), "register");
  SmallVector<unsigned> contig = encoding.getContigPerThread();
  unsigned numElems = product(contig);
  unsigned numRegs = ll.getInDimSize(kReg);
  SmallVector<unsigned> blockedToSrc(numRegs, numRegs);
  for (unsigned reg = 0; reg < numRegs; ++reg) {
    SmallVector<std::pair<StringAttr, int32_t>> ins;
    for (StringAttr inDim : ll.getInDimNames())
      ins.push_back({inDim, inDim == kReg ? reg : 0});
    auto coords = ll.apply(ins);
    unsigned elem = 0, block = 0, elemStride = 1, blockStride = 1;
    for (unsigned dim : order) {
      unsigned coord = coords[dim].second, extent = (*tile)[dim];
      if (coord % extent >= contig[dim])
        return {};
      elem += coord % extent * elemStride;
      block += coord / extent * blockStride;
      elemStride *= contig[dim];
      blockStride *= ceil<unsigned>(shape[dim], extent);
    }
    unsigned index = elem + numElems * block;
    if (index >= numRegs || blockedToSrc[index] != numRegs)
      return {};
    blockedToSrc[index] = reg;
  }
  return blockedToSrc;
}

LegacyScanLoweringHelper::LegacyScanLoweringHelper(triton::ScanOp op)
    : scanOp(op) {
  auto firstTy = cast<RankedTensorType>(op.getOperands()[0].getType());
  srcShape = firstTy.getShape();
  legacyEncoding = firstTy.getEncoding();
  // Remove broadcasting in the registers
  // We also remove it in the lowering and re-add it when we pack the results
  auto origLayout = triton::gpu::toLinearLayout(firstTy);
  auto removeBroadcastRegs = actionRemoveBroadcastedRegs(origLayout);
  origLayout = removeBroadcastRegs.apply(origLayout);
  srcEncoding = triton::gpu::LinearEncodingAttr::get(op.getContext(),
                                                     std::move(origLayout));
  srcElementTypes = op.getElementTypes();
  // The codegen does not support different element/thread/warp order so
  // we choose one a priori. We choose that of the blocked encoding.
  // When we generalise this code to other layouts we'll probably need to
  // get rid of all this logic and the *Stride auxiliary methods
  // and replace them by transposes and reshapes on the LinearLayout
  if (auto blockedEncoding =
          dyn_cast<triton::gpu::BlockedEncodingAttr>(legacyEncoding)) {
    order = llvm::to_vector(blockedEncoding.getOrder());
  } else {
    order = srcEncoding.getOrder();
  }
  if (srcEncoding.getLinearLayout().hasNonPow2OutDim())
    blockedToSrc = computeBlockedToSrc(srcEncoding, srcShape, order);

  for (const auto &t : op.getInputTypes()) {
    if (t.getShape() != srcShape) {
      op.emitError() << "shape mismatch";
    }
    if (t.getEncoding() != legacyEncoding) {
      op.emitError() << "encoding mismatch";
    }
  }
}

unsigned LegacyScanLoweringHelper::getAxisNumElementsPerThread() {
  return getEncoding().getContigPerThread()[getAxis()];
}

unsigned LegacyScanLoweringHelper::getNonAxisNumElementsPerThread() {
  auto contigPerThread = getEncoding().getContigPerThread();
  contigPerThread[getAxis()] = 1;
  return product<unsigned>(contigPerThread);
}

Region &LegacyScanLoweringHelper::getCombineOp() {
  return scanOp.getCombineOp();
}

unsigned LegacyScanLoweringHelper::getAxisNumThreadsPerWarpWithUniqueData() {
  return getEncoding().getThreadsPerWarp()[getAxis()];
}

unsigned LegacyScanLoweringHelper::getNonAxisNumThreadsPerWarp() {
  auto nThreads = product(getEncoding().getThreadsPerWarp());
  return nThreads / getAxisNumThreadsPerWarpWithUniqueData();
}

// Return the flat numbers of threads computing independent scan results.
unsigned LegacyScanLoweringHelper::getNonAxisNumThreadsPerCTA() {
  auto nWarps = product(getEncoding().getWarpsPerCTA());
  return (nWarps / getAxisNumWarpsWithUniqueData()) *
         getNonAxisNumThreadsPerWarp();
}

unsigned LegacyScanLoweringHelper::getAxisNumWarpsWithUniqueData() {
  return getEncoding().getWarpsPerCTA()[getAxis()];
}

unsigned LegacyScanLoweringHelper::getAxisNumBlocks() {
  auto contigPerThread = getEncoding().getContigPerThread();
  auto threadsPerWarp = getEncoding().getThreadsPerWarp();
  auto warpsPerCTA = getEncoding().getWarpsPerCTA();
  unsigned axis = getAxis();
  return ceil<unsigned>(
      getShape()[axis],
      (contigPerThread[axis] * threadsPerWarp[axis] * warpsPerCTA[axis]));
}

unsigned LegacyScanLoweringHelper::getNonAxisNumBlocks() {
  auto shapePerCTA = getShapePerCTA(getEncoding(), getShape());
  auto contigPerThread = getEncoding().getContigPerThread();
  auto threadsPerWarp = getEncoding().getThreadsPerWarp();
  auto warpsPerCTA = getEncoding().getWarpsPerCTA();
  auto rank = contigPerThread.size();
  unsigned axis = getAxis();
  unsigned numBlocks = 1;
  for (unsigned i = 0; i < rank; i++) {
    if (i == axis)
      continue;
    numBlocks *=
        ceil<unsigned>(shapePerCTA[i], (contigPerThread[i] * threadsPerWarp[i] *
                                        warpsPerCTA[i]));
  }
  return numBlocks;
}

bool LegacyScanLoweringHelper::isSupported() {
  // TODO: Support the following cases:
  // 1. Scan on non-blocking encodings
  if (!isa<BlockedEncodingAttr>(legacyEncoding) && blockedToSrc.empty())
    return false;
  // Partial results are only combined within each CTA.
  return getCTASplitNum(srcEncoding, srcShape)[getAxis()] == 1;
}

unsigned LegacyScanLoweringHelper::getScratchSizeInElems() {
  unsigned numWarps = product(getEncoding().getWarpsPerCTA());
  unsigned numNonAxisElementsPerWarp =
      getNonAxisNumThreadsPerWarp() * getNonAxisNumElementsPerThread();
  unsigned numElements = numWarps * numNonAxisElementsPerWarp *
                         getAxisNumBlocks() * getNonAxisNumBlocks();
  return numElements;
}

unsigned LegacyScanLoweringHelper::getScratchSizeInBytes() {
  // Lowering will fail later if the layout is not supported.
  if (!isSupported())
    return 0;

  unsigned axisNumWarps = getAxisNumWarpsWithUniqueData();
  if (axisNumWarps == 1)
    return 0;
  unsigned elementSizeInBytes = 0;
  for (const auto &ty : srcElementTypes) {
    elementSizeInBytes += ceil<unsigned>(getIntOrFloatOrPtrBitWidth(ty), 8);
  }
  return elementSizeInBytes * getScratchSizeInElems();
}

unsigned LegacyScanLoweringHelper::getAxisElementStride() {
  auto order = getEncoding().getOrder();
  unsigned stride = 1;
  for (unsigned dim : order) {
    if (dim == getAxis())
      return stride;
    stride *= getEncoding().getContigPerThread()[dim];
  }
  llvm_unreachable("Axis not found in order");
}

unsigned LegacyScanLoweringHelper::getAxisThreadStride() {
  auto encoding = getEncoding();
  auto ll = encoding.getLinearLayout();
  auto kThread = StringAttr::get(encoding.getContext(), "lane");
  auto outDims = llvm::to_vector(ll.getOutDimNames());
  uint64_t bases = getInputBasisMask(ll, kThread, {outDims[getAxis()]});
  return bases ? uint64_t{1} << llvm::countr_zero(bases) : 1;
}

unsigned LegacyScanLoweringHelper::getAxisBlockStride() {
  auto order = getOrder();
  auto shapePerCTA = getShapePerCTA(getEncoding(), getShape());
  unsigned stride = 1;
  auto contigPerThread = getEncoding().getContigPerThread();
  auto threadsPerWarp = getEncoding().getThreadsPerWarp();
  auto warpsPerCTA = getEncoding().getWarpsPerCTA();
  for (unsigned dim : order) {
    if (dim == getAxis())
      return stride;
    stride *= ceil<unsigned int>(shapePerCTA[dim], contigPerThread[dim] *
                                                       threadsPerWarp[dim] *
                                                       warpsPerCTA[dim]);
  }
  llvm_unreachable("Axis not found in order");
}

bool usesLegacyScanLowering(triton::ScanOp op) {
  if (auto ordering = op.getReductionOrderingAttr())
    if (ordering.getValue() == "inner_tree")
      return true;
  auto resultTy = dyn_cast<RankedTensorType>(op.getResult()[0].getType());
  return resultTy && toLinearLayout(resultTy).hasNonPow2OutDim();
}

static void computeTranspositionSelectors(
    SmallVector<DecomposedWarpConversion::TranspositionInfo>
        &mixedTranspositions,
    std::vector<std::vector<int32_t>> &regBases, int nPack);

DecomposedWarpConversion
getWarpLayoutConvertDecomposition(const LinearLayout &srcLayout,
                                  const LinearLayout &dstLayout, int bitwidth) {
  // Two layouts, ll_src and ll_dst, representing the same tensor can be
  // viewed as surjections of GF(2) vector spaces:
  //
  //            ll_src: H_src -> M   and   ll_dst: H_dst -> M,
  //
  // where each is represented by a 'subpermutation' matrix, i.e., a permutation
  // matrix with zero columns possibly inserted. A layout conversion can be
  // viewed as a map P': H_src -> H_dst which factors ll_src = ll_dst \circ P'.
  //
  // For permutation cases not needing data movement between different warps, we
  // choose the following representation, where P is a permutation matrix and
  // K_1 and K_2 are (possibly trivial) spaces meant to ensure equally sized
  // lane and register dimensions between layouts:
  //                                  P
  //     H_src -> H_src \oplus K_1 -------> H_dst \oplus K_2 -> H_dst.
  //
  // As a permutation, P can be viewed as a product of cycles permuting lane and
  // register index bits. Any such permutation can be expressed as a composition
  //
  //                    P = P_mixed \circ P_lane \circ P_reg,
  //
  // where P_mixed is a product of disjoint transpositions (r_i l_j) between
  // lane and register bits and where P_lane and P_reg are permutations purely
  // involving lane bits and register bits, respectively. Such a representation
  // is not unique, and we choose the factorization method which slices out
  // subsequences of consecutive lane bits from cycles involving both bit types.
  // Further explanation of this method is below.
  //
  // For permutations, the decomposition has three stages. First, we compute the
  // permutation matrix `P` by using `invertAndCompose` to generate a skeleton
  // and then fill in any zero columns. Second, we walk the cycles of `P` to
  // factor out mixed transpositions to build `mixedTranspositions`, `pReg`, and
  // `pLane`. Finally, we determine any selectors needed for byte permute
  // instructions in place of `selp` instructions when packing registers.

  assert(actionRemoveBroadcastedRegs(srcLayout).isIdentity() &&
         actionRemoveBroadcastedRegs(dstLayout).isIdentity() &&
         "expected layouts without broadcasted registers");

  // We want to describe the conversion from `srcLayout` to `dstLayout` as a
  // permutation. Since this requires that each input dimension have the same
  // size in each of the layouts, we first pad the lane and register dimensions
  // with zero vectors if needed.
  auto *ctx = srcLayout.getInDimNames().begin()->getContext();
  StringAttr kReg = StringAttr::get(ctx, "register");
  StringAttr kLane = StringAttr::get(ctx, "lane");
  StringAttr kWarp = StringAttr::get(ctx, "warp");
  StringAttr kBlock = StringAttr::get(ctx, "block");
  auto conversion = dstLayout.invertAndCompose(srcLayout);
  uint32_t ownerLaneMask =
      getOutputBasisMask(conversion, {kWarp, kBlock}, kLane);

  // Determine the target sizes of the register and lane dimensions for padding.
  int nSrcRegBases = srcLayout.getInDimSizeLog2(kReg);
  int nDstRegBases = dstLayout.getInDimSizeLog2(kReg);
  int nSrcLaneBases = srcLayout.getInDimSizeLog2(kLane);
  int nDstLaneBases = dstLayout.getInDimSizeLog2(kLane);
  int nRegBases = std::max(nSrcRegBases, nDstRegBases);
  int nLaneBases = std::max(nSrcLaneBases, nDstLaneBases);
  // Restrict attention to the input dimensions which matter.
  SmallVector<StringAttr> inDimNames{kReg, kLane};
  auto outDimNames = llvm::to_vector(srcLayout.getOutDimNames());
  auto S = srcLayout.sublayout(inDimNames, outDimNames);
  auto T = dstLayout.sublayout(inDimNames, outDimNames);
  S = S.resizeInDim(kReg, 1 << nRegBases).resizeInDim(kLane, 1 << nLaneBases);
  T = T.resizeInDim(kReg, 1 << nRegBases).resizeInDim(kLane, 1 << nLaneBases);

  // Project out source lane bits selected by warp/CTA coordinates.
  if (ownerLaneMask) {
    auto bases = S.getBases();
    for (auto [bit, basis] : llvm::enumerate(bases[kLane]))
      if (ownerLaneMask & (uint32_t{1} << bit))
        std::fill(basis.begin(), basis.end(), 0);
    S = LinearLayout(std::move(bases), S.getOutDims(),
                     /*requireSurjective=*/false);
  }

  // We compute T^transpose \circ S, which serves as a skeleton for `P`, then
  // fill in zero columns, prioritizing producing fixed points. As we only need
  // the basis vectors of `P`, we never actually produce the LinearLayout.
  auto pBases = S.invertAndCompose(T).getBases();

  // Find the common and uncommon zeros of S and T
  S = S.flattenOuts();
  T = T.flattenOuts();
  SmallVector<std::pair<int32_t, int32_t>> srcFreeZeros;
  SmallVector<std::pair<int32_t, int32_t>> dstFreeZeros;
  for (auto [dimIdx, dim] : llvm::enumerate(inDimNames)) {
    for (int inIdx = 0; inIdx < S.getInDimSizeLog2(dim); ++inIdx) {
      int sVal = S.getBasis(dim, inIdx)[0];
      int tVal = T.getBasis(dim, inIdx)[0];
      if (sVal == 0 && tVal == 0) {
        pBases[dim][inIdx][dimIdx] = 1 << inIdx;
      } else if (sVal == 0) {
        srcFreeZeros.emplace_back(dimIdx, inIdx);
      } else if (tVal == 0) {
        dstFreeZeros.emplace_back(dimIdx, inIdx);
      }
    }
  }
  // Fill in non-fixed-point zero vectors
  for (auto [srcZeroLoc, dstZeroLoc] : llvm::zip(srcFreeZeros, dstFreeZeros)) {
    auto [srcDimIdx, srcIdx] = srcZeroLoc;
    auto [dstDimIdx, dstIdx] = dstZeroLoc;
    auto inDim = inDimNames[srcDimIdx];
    pBases[inDim][srcIdx][dstDimIdx] = 1 << dstIdx;
  }

  // Walk the cycles of `P`, building the register permutation and inverse
  // lane map while factoring out mixed register/lane transpositions.
  LinearLayout::BasesT pRegBases;
  auto shuffleBases =
      conversion.sublayout({kReg, kLane, kWarp, kBlock}, kLane).getBases();
  auto &regBases = pRegBases[kReg];
  auto &laneBases = shuffleBases[kLane];
  regBases.resize(nRegBases, {0});
  shuffleBases[kReg].assign(nRegBases, {0});
  laneBases.assign(nLaneBases, {0});
  SmallVector<DecomposedWarpConversion::TranspositionInfo> mixedTranspositions;

  llvm::BitVector visited(nRegBases + nLaneBases, false);
  auto flatIdx = [&](StringAttr dim, int32_t index) {
    return (dim == kReg) ? index : nRegBases + index;
  };

  for (auto dim : inDimNames) {
    int inDimSize = S.getInDimSizeLog2(dim);
    for (int i = 0; i < inDimSize; ++i) {
      if (visited.test(flatIdx(dim, i)))
        continue;

      // Start a new cycle, tracking the entry basis vector and the 'current'
      // one as we walk the cycle.
      StringAttr entryDim = dim;
      int32_t entryIdx = i;
      StringAttr currDim = entryDim;
      int32_t currIdx = entryIdx;

      // We slice out subsequences of consecutive lane basis vectors appearing
      // in mixed cycles by factoring out transpositions (r_i l_j) as in
      //
      // (.. r_m l_j .. l_k r_i ..) = (r_i l_j) * (.. r_m r_i ..)(l_j .. l_k).
      //
      // The permutations are applied right-to-left, and the block `l_j .. l_k`
      // indicates a contiguous subsequence of lane basis vectors. Note that the
      // transposition does not commute with the other two cycles.
      //
      // Track the start of each lane subsequence.
      int32_t /*r_m*/ regStartIdx = -1;
      int32_t /*l_j*/ laneStartIdx = -1;

      do {
        // Determine the next basis vector in the current cycle.
        visited.set(flatIdx(currDim, currIdx));
        auto nextVec = pBases.lookup(currDim)[currIdx];
        StringAttr nextDim;
        int32_t nextIdx;
        for (auto [nextDimIdx, nextVal] : llvm::enumerate(nextVec)) {
          if (nextVal != 0) {
            nextDim = inDimNames[nextDimIdx];
            nextIdx = llvm::Log2_32(nextVal);
          }
        }
        // Record a register edge, an inverse lane edge, or a mixed transition.
        if (currDim == kReg && nextDim == kReg) {
          regBases[currIdx][0] = 1 << nextIdx;
        } else if (currDim == kLane && nextDim == kLane) {
          laneBases[nextIdx][0] = (1u << currIdx) & ~ownerLaneMask;
        } else if (currDim == kReg && nextDim == kLane) {
          regStartIdx = currIdx;
          laneStartIdx = nextIdx;
        } else {
          // Factor (.. r_m l_j .. l_k r_i ..) at this l_k -> r_i edge.
          // Assign r_m to map to r_i as in (.. r_m r_i ..).
          regBases[regStartIdx][0] = 1 << nextIdx;
          // Padded endpoints need no lane predicate when warp/CTA selects
          // source lanes. Omit their artificial closing edge as well.
          int srcLane = ownerLaneMask && nextIdx >= nDstRegBases ? -1 : currIdx;
          int dstLane =
              ownerLaneMask && regStartIdx >= nSrcRegBases ? -1 : laneStartIdx;
          if (srcLane >= 0 && dstLane >= 0)
            laneBases[dstLane][0] = 1 << srcLane;
          mixedTranspositions.push_back({nextIdx, srcLane, dstLane});
        }

        currDim = nextDim;
        currIdx = nextIdx;
      } while (flatIdx(currDim, currIdx) != flatIdx(entryDim, entryIdx));
    }
  }
  assert(visited.all() && "Cycle walk incomplete");

  // Determine degree of packing and selectors.
  int m = mixedTranspositions.size();
  int nPackPrelim = llvm::Log2_32(std::clamp(32 / bitwidth, 1, 4));
  int nPack = std::min(nPackPrelim, nRegBases - m);
  computeTranspositionSelectors(mixedTranspositions, regBases, nPack);

  auto pReg = LinearLayout(std::move(pRegBases), {{kReg, 1 << nRegBases}},
                           /*requireSurjective=*/true);
  for (const auto &t : mixedTranspositions)
    if (t.srcLane >= 0)
      shuffleBases[kReg][t.regBit][0] ^= 1u << t.srcLane;
  auto shuffleMap =
      LinearLayout(std::move(shuffleBases), {{kLane, 1 << nLaneBases}},
                   /*requireSurjective=*/false);
  return {std::move(pReg), std::move(shuffleMap),
          std::move(mixedTranspositions), nPack};
}

MixedRadixConversionPlan::MixedRadixConversionPlan(
    std::optional<MixedRadixConversionTransfer> transfer,
    std::optional<MixedRadixConversionScope> scope,
    std::optional<std::string> unsupportedReason,
    llvm::MapVector<StringAttr, int32_t> sourceFreeVariableMasks,
    std::optional<DecomposedWarpConversion> warpFactors,
    std::optional<ColumnAction> destinationRegisterOrder)
    : transfer(transfer), scope(scope),
      unsupportedReason(std::move(unsupportedReason)),
      sourceFreeVariableMasks(std::move(sourceFreeVariableMasks)),
      warpFactors(std::move(warpFactors)),
      destinationRegisterOrder(std::move(destinationRegisterOrder)) {}

MixedRadixConversionPlan
MixedRadixConversionPlan::unsupported(std::string unsupportedReason) {
  return MixedRadixConversionPlan(std::nullopt, std::nullopt,
                                  std::move(unsupportedReason), {},
                                  std::nullopt, std::nullopt);
}

MixedRadixConversionPlan MixedRadixConversionPlan::shared(
    MixedRadixConversionScope scope,
    llvm::MapVector<StringAttr, int32_t> sourceFreeVariableMasks) {
  return MixedRadixConversionPlan(
      MixedRadixConversionTransfer::Shared, scope, std::nullopt,
      std::move(sourceFreeVariableMasks), std::nullopt, std::nullopt);
}

MixedRadixConversionPlan MixedRadixConversionPlan::factored(
    llvm::MapVector<StringAttr, int32_t> sourceFreeVariableMasks,
    MixedRadixConversionInputMap map) {
  bool laneIdentity = squareSublayoutIsIdentity(
      map.laneMap, to_vector(map.laneMap.getInDimNames()));
  // shuffleMap reads each destination lane from its source lane: the inverse
  // lane permutation, with no register, warp or block terms.
  auto *ctx = map.laneMap.getInDimNames().begin()->getContext();
  StringAttr kReg = StringAttr::get(ctx, "register");
  StringAttr kLane = StringAttr::get(ctx, "lane");
  LinearLayout::BasesT shuffleBases;
  shuffleBases[kReg].assign(
      llvm::Log2_32_Ceil(map.registerMap.getInDimSize(kReg)), {0});
  shuffleBases[kLane] = map.laneMap.invert().getBases().lookup(kLane);
  shuffleBases[StringAttr::get(ctx, "warp")];
  shuffleBases[StringAttr::get(ctx, "block")];
  LinearLayout shuffleMap(std::move(shuffleBases),
                          {{kLane, map.laneMap.getInDimSize(kLane)}},
                          /*requireSurjective=*/false);
  return MixedRadixConversionPlan(
      laneIdentity ? MixedRadixConversionTransfer::Register
                   : MixedRadixConversionTransfer::Warp,
      laneIdentity ? MixedRadixConversionScope::Register
                   : MixedRadixConversionScope::Warp,
      std::nullopt, std::move(sourceFreeVariableMasks),
      DecomposedWarpConversion{std::move(map.registerMap),
                               std::move(shuffleMap),
                               /*mixedTranspositions=*/{}, /*nPack=*/0},
      std::move(map.registerOrder));
}

// The register digit that alone sets `outDim`'s odd part (`bit` 0) or binary
// `bit` in `layout`, with a unit basis on `outDim` only; -1 if there is none.
// Like the pow2 reps, it keeps the leading digits that vectorize `outDim`.
static int32_t findTileDigit(const LinearLayout &layout, StringAttr outDim,
                             int32_t bit) {
  if (!layout.hasOddPartForm())
    return -1;
  bool odd = bit == 0;
  int32_t size = layout.getOutDimSize(outDim);
  int32_t twoPart = LinearLayout::twoPartOf(size);
  auto kReg = StringAttr::get(outDim.getContext(), "register");
  int32_t run = 0;
  while (run < layout.getNumLeadingRadix2Digits(kReg) &&
         layout.getBasis(kReg, run, outDim) == 1 << run)
    ++run;
  int32_t found = -1;
  for (StringAttr inDim : layout.getInDimNames()) {
    ArrayRef<int32_t> radices = layout.getInputRadices(inDim);
    for (int32_t pos = 0, e = radices.size(); pos < e; ++pos) {
      auto part = layout.getBasisContribution(inDim, pos, outDim);
      if (odd ? part.odd == 0 : (part.binary & bit) == 0)
        continue;
      bool unit =
          odd ? part.binary == 0 && part.odd == 1 &&
                    radices[pos] == size / twoPart
              : part.binary == bit && part.odd == 0 && radices[pos] == 2;
      if (found >= 0 || inDim != kReg || pos < run || !unit ||
          llvm::count(layout.getBasis(inDim, pos), 0) + 1 !=
              int64_t(layout.getNumOutDims()))
        return -1;
      found = pos;
    }
  }
  return found;
}

// `layout` without register digit `pos`, with `outDim` cut to `size` and its
// binary bits above `bit` (if nonzero) moved down over it.
static std::optional<LinearLayout> dropTileDigit(const LinearLayout &layout,
                                                 int32_t pos, StringAttr outDim,
                                                 int32_t size, int32_t bit) {
  auto outDims = layout.getOutDims();
  int32_t outIndex = layout.getOutDimIndex(outDim);
  outDims[outIndex].second = size;
  LinearLayout::BasesT bases;
  LinearLayout::RadicesT radices;
  for (StringAttr inDim : layout.getInDimNames()) {
    auto &inBases = bases[inDim];
    auto &inRadices = radices[inDim];
    for (auto [digit, radix] : llvm::enumerate(layout.getInputRadices(inDim))) {
      if (inDim == "register" && int32_t(digit) == pos)
        continue;
      auto basis = to_vector(layout.getBasis(inDim, digit));
      auto part = layout.getBasisContribution(inDim, digit, outDim);
      int32_t binary =
          bit ? (part.binary & (bit - 1)) | (part.binary >> 1 & ~(bit - 1))
              : part.binary;
      basis[outIndex] = binary + LinearLayout::twoPartOf(size) * part.odd;
      inBases.emplace_back(basis.begin(), basis.end());
      inRadices.push_back(radix);
    }
  }
  return LinearLayout::tryCreate(std::move(bases), std::move(radices), outDims,
                                 /*requireSurjective=*/false);
}

LinearLayout padMixedRadixLayout(const LinearLayout &layout) {
  auto outDims = layout.getOutDims();
  for (auto &[outDim, size] : outDims)
    size = llvm::PowerOf2Ceil(size);
  LinearLayout::BasesT bases;
  for (StringAttr inDim : layout.getInDimNames()) {
    auto &inBases = bases[inDim];
    for (auto [digit, radix] : llvm::enumerate(layout.getInputRadices(inDim))) {
      auto basis = to_vector(layout.getBasis(inDim, digit));
      if (radix == 2) {
        inBases.emplace_back(basis.begin(), basis.end());
        continue;
      }
      for (int32_t bit = 1; bit < radix; bit *= 2) {
        auto &padded = inBases.emplace_back(basis.size(), 0);
        for (auto [i, outDim] : llvm::enumerate(layout.getOutDimNames()))
          if (basis[i] != 0)
            padded[i] =
                LinearLayout::twoPartOf(layout.getOutDimSize(outDim)) * bit;
      }
    }
  }
  return LinearLayout(std::move(bases), outDims, /*requireSurjective=*/false);
}

// The register digit positions of `layout`.
static SmallVector<int32_t> registerDigits(const LinearLayout &layout) {
  auto kReg =
      StringAttr::get(layout.getInDimNames().begin()->getContext(), "register");
  return to_vector(
      llvm::seq<int32_t>(0, int32_t(layout.getInputRadices(kReg).size())));
}

// Peels the digit that alone sets `outDim`'s `bit` (its odd part if 0) off both
// tiles, recording its original positions; false if a tile has none.
static bool peelTileDigit(MixedRadixSharedTiling &tiling,
                          SmallVector<int32_t> &srcPositions,
                          SmallVector<int32_t> &dstPositions, StringAttr outDim,
                          int32_t bit) {
  int32_t s = findTileDigit(tiling.sourceTile, outDim, bit);
  int32_t d = findTileDigit(tiling.destinationTile, outDim, bit);
  if (s < 0 || d < 0)
    return false;
  int32_t size = tiling.sourceTile.getOutDimSize(outDim);
  size = bit ? size / 2 : LinearLayout::twoPartOf(size);
  auto srcTile = dropTileDigit(tiling.sourceTile, s, outDim, size, bit);
  auto dstTile = dropTileDigit(tiling.destinationTile, d, outDim, size, bit);
  if (!srcTile || !dstTile)
    return false;
  tiling.sourceDigits.push_back(srcPositions[s]);
  tiling.destinationDigits.push_back(dstPositions[d]);
  srcPositions.erase(srcPositions.begin() + s);
  dstPositions.erase(dstPositions.begin() + d);
  tiling.sourceTile = std::move(*srcTile);
  tiling.destinationTile = std::move(*dstTile);
  return true;
}

std::optional<MixedRadixSharedTiling>
getMixedRadixSharedTiles(const LinearLayout &src, const LinearLayout &dst) {
  auto kReg =
      StringAttr::get(src.getInDimNames().begin()->getContext(), "register");
  if (src.getOutDims() != dst.getOutDims() || !src.hasInDim(kReg) ||
      !dst.hasInDim(kReg))
    return std::nullopt;
  MixedRadixSharedTiling tiles{{}, {}, src, dst};
  auto srcPositions = registerDigits(src), dstPositions = registerDigits(dst);
  for (auto [outDim, size] : src.getOutDims())
    if (!llvm::isPowerOf2_32(size) &&
        !peelTileDigit(tiles, srcPositions, dstPositions, outDim, /*bit=*/0))
      return std::nullopt;
  if (tiles.sourceDigits.empty() || !tiles.sourceTile.isRadix2() ||
      !tiles.destinationTile.isRadix2())
    return std::nullopt;
  return tiles;
}

int32_t getMixedRadixSharedRunLength(const LinearLayout &layout, int32_t dim,
                                     unsigned bitwidth) {
  auto kOffset =
      StringAttr::get(layout.getInDimNames().begin()->getContext(), "offset");
  auto toOffset = LinearLayout::empty();
  for (auto [i, outDim] : llvm::enumerate(layout.getOutDimNames())) {
    int32_t size = llvm::PowerOf2Ceil(layout.getOutDimSize(outDim));
    toOffset *= static_cast<int32_t>(i) == dim
                    ? LinearLayout::identity1D(size, outDim, kOffset)
                    : LinearLayout::zeros1D(size, outDim, kOffset);
  }
  return getMixedRadixSharedRun(layout, toOffset, bitwidth);
}

std::optional<MixedRadixSharedTiling>
getMixedRadixTransposeTiles(const LinearLayout &src, const LinearLayout &dst,
                            unsigned bitwidth) {
  auto tiles = getMixedRadixSharedTiles(src, dst);
  if (!tiles)
    return std::nullopt;
  bool srcVector = false, dstVector = false;
  for (int32_t dim = 0; dim < src.getNumOutDims(); ++dim) {
    int32_t srcRun = getMixedRadixSharedRunLength(src, dim, bitwidth);
    int32_t dstRun = getMixedRadixSharedRunLength(dst, dim, bitwidth);
    if (srcRun > 1 && dstRun > 1)
      return std::nullopt;
    srcVector |= srcRun > 1;
    dstVector |= dstRun > 1;
  }
  if (!srcVector || !dstVector)
    return std::nullopt;
  return tiles;
}

// The shared register digits of a Shared transfer, peeled in order until the
// tile fits the scratch the pow2 path takes on the pow2 alloc shape; nullopt
// when none is.
static std::optional<MixedRadixSharedTiling>
tileMixedRadixSharedTransfer(const LinearLayout &src, const LinearLayout &dst,
                             int bitwidth) {
  auto inDims = to_vector(src.getInDimNames());
  auto kReg = llvm::find(inDims, "register");
  if (src.getOutDims() != dst.getOutDims() || kReg == inDims.end() ||
      !dst.hasInDim(*kReg))
    return std::nullopt;
  MixedRadixSharedTiling tiling{{}, {}, src, dst};
  int64_t budget = getNumScratchElemsSwizzledCvt(
      padMixedRadixLayout(src), padMixedRadixLayout(dst), bitwidth);
  auto overBudget = [&] {
    return product(to_vector(tiling.sourceTile.getOutDimSizes())) > budget;
  };
  auto srcPositions = registerDigits(src), dstPositions = registerDigits(dst);
  for (bool changed = true; changed && overBudget();) {
    changed = false;
    for (StringAttr outDim : src.getOutDimNames()) {
      // The odd part, then each binary bit from the top; a peel moves only the
      // bits above it, which were already tried.
      int32_t size = tiling.sourceTile.getOutDimSize(outDim);
      SmallVector<int32_t> bits{0};
      for (int32_t bit = LinearLayout::twoPartOf(size) / 2; bit > 0; bit /= 2)
        bits.push_back(bit);
      for (int32_t bit : bits) {
        if (!overBudget())
          break;
        changed |=
            peelTileDigit(tiling, srcPositions, dstPositions, outDim, bit);
      }
    }
  }
  if (tiling.sourceDigits.empty())
    return std::nullopt;
  return tiling;
}

MixedRadixConversionPlan
planMixedRadixLayoutConversion(const LinearLayout &srcLayout,
                               const LinearLayout &dstLayout,
                               ArrayRef<int64_t> logicalShape) {
  using Plan = MixedRadixConversionPlan;
  auto dst =
      alignMixedRadixConversionOutDims(srcLayout, dstLayout, logicalShape);
  if (!dst)
    return Plan::unsupported("NPOT mixed-radix conversion with mismatched or "
                             "non-standard out dims is not yet supported");
  auto reject = [](StringRef what, StringRef role) {
    return Plan::unsupported(("NPOT mixed-radix conversion with " + what +
                              " in the " + role +
                              " layout is not yet supported")
                                 .str());
  };
  using Role = std::pair<const LinearLayout *, StringRef>;
  for (auto [layout, role] :
       {Role{&srcLayout, "source"}, Role{&*dst, "destination"}}) {
    if (!hasMixedRadixConversionInputDims(*layout))
      return reject("a non-singleton block input", role);
    // getFreeVariableMasks needs radix-2 or mixed-radix layouts.
    if (!layout->isRadix2() && !layout->hasNonPow2OutDim())
      return reject("non-radix-2 digits on power-of-two outputs", role);
    if (!coversAllLogicalOutputs(*layout, logicalShape))
      return reject("incomplete logical output coverage", role);
  }
  auto hasRegisterAndLane = [](const LinearLayout &layout) {
    auto inDims = to_vector(layout.getInDimNames());
    return llvm::is_contained(inDims, "register") &&
           llvm::is_contained(inDims, "lane");
  };
  if (!hasRegisterAndLane(srcLayout) || !hasRegisterAndLane(*dst))
    return Plan::unsupported(
        "NPOT mixed-radix conversion without register and lane "
        "input dimensions is not yet supported");

  auto masks = srcLayout.getFreeVariableMasks();
  // The map moves only registers and lanes, so it also sets the scope, even
  // when both layouts are replicated across warps.
  if (auto map = mapMixedRadixConversionInputs(*dst, srcLayout))
    return Plan::factored(std::move(masks), std::move(*map));
  return Plan::shared(
      classifyMixedRadixConversionScope(srcLayout, *dst, logicalShape),
      std::move(masks));
}

static void computeTranspositionSelectors(
    SmallVector<DecomposedWarpConversion::TranspositionInfo>
        &mixedTranspositions,
    std::vector<std::vector<int32_t>> &regBases, int nPack) {
  // When possible, we fuse permutations of 'low' register bits together
  // with a mixed transposition, resulting in byte permute instructions instead
  // of `select` instructions. After processing, no low register bits appear in
  // the mixed transpositions.

  if (nPack == 0)
    return;
  // This algorithm performs further algebraic processing.
  //
  // Suppose nPack > 0 and for simplicity that P is a cycle. We are given an
  // initial decomposition P = pMixed * pLane * pReg. A (mixed) transposition
  // involving an intra-register bit, say (r0 l0), can equivalently be
  // expressed as (rN r0)(rN l0)(rN r0) for N >= nPack. The lowering of (rN l0)
  // involves decomposing the permutation into three linear transformations,
  // with the first and third transformations expressible as tiles of prmt
  // instructions. The effect of (rN r0) is to permute the values of the
  // default selectors, 0x7654 and 0x3210, viewing N as bit 2 of the values.
  //
  // This rewrite does not address the presence of intra-register bits in pReg,
  // which often causes extra instructions to be generated. The goal of this
  // algorithm is to peel off intra-register bits occuring in pReg whenever
  // possible and to attach them to some mixed transposition while being mindful
  // of the ordering of these extracted and conjugating factors for correctness.
  //
  // For a concrete example, consider P := (l0 r0 r1 l1 r2) with nPack = 2.
  // Initially, we have P = (r2 l1)(r0 l0) * (r0 r1 r2) (= pMixed * pReg).
  // We can reorder the two transpositions and decompose pReg to get
  //
  //                P = (r0 l0)(r2 l1) * (r2 r1)(r2 r0).
  //
  // We see (r2 r1)(r2 r0) can act as prmt selector modifiers for (r2 l1), and
  // for (r0 l0), we can pick an unused register bit, such as r3, and write
  // (r0 l0) = (r3 r0)(r3 l0)(r3 r0). This gives us our two TranspositionInfo
  // objects:
  //
  //            P = (r3 r0)(r3 l0)(r3 r0) * (r2 l1)(r2 r1)(r2 r0).
  //
  // Since r0 is used in both TranspositionInfo objects, we must maintain this
  // relative order (right term applied first) for equality to hold. However,
  // since the conjugating term of the left term, (r3 r0), is disjoint from
  // (r2 l1), the lowering algorithm is still valid. Roughly, it performs:
  //
  //           prmt      selp         shfl         prmt          prmt
  //   P  =  (r3 r0) * (r2 r2) * (r3 l0)(r2 l1) * (r3 r0) * (r2 r1)(r2 r0).
  //
  // The selector algorithm processes transpositions sequentially, excising
  // intra-register bits from pReg or conjugating mixed transpositions by higher
  // "partner" register bits as in the example. In noncommutative cases, we
  // reorder the transposition list to produce the factorization which places
  // low-bit modifiers responsible for the ordering constraint on the
  // pre-shuffle side.

  auto permuteSelector = [nPack](uint16_t sel, int bitIdx) {
    // Swap bit 2 and bit `lo` of the nibbles in `sel`.
    int lo = bitIdx + (2 - nPack);
    uint16_t maskHi = 0x4444;
    uint16_t maskLo = 0x1111 << lo;
    uint16_t fixed = sel & ~maskHi & ~maskLo;
    int shift = 2 - lo;
    return fixed | ((maskHi & sel) >> shift) | ((maskLo & sel) << shift);
  };
  auto generateSelectors = [&](int head, int tail, auto &&lowBits) {
    uint16_t topSel = 0x3210;
    uint16_t botSel = 0x7654;
    for (auto lowBit : lowBits) {
      topSel = permuteSelector(topSel, lowBit);
      botSel = permuteSelector(botSel, lowBit);
      // Fix the low bits between `tail` and `head` in pReg.
      if (lowBit != head && lowBit != tail)
        regBases[lowBit][0] = 1 << lowBit;
    }
    return std::pair{topSel, botSel};
  };

  llvm::SmallSet<int32_t, 6> pairedRegBits;
  for (const auto &t : mixedTranspositions)
    pairedRegBits.insert(t.regBit);

  // A low bit in a mixed transposition must be replaced by a high bit. The
  // choice of high bit can affect instruction count. If the first high bit
  // found when walking along `pReg` is unpaired, then that bit is the best
  // choice. We reorder the transpositions to guarantee this during processing.
  // This also guarantees the correct ordering for the lowering algorithm.
  auto next = [&](int b) { return llvm::Log2_32(regBases[b][0]); };
  auto nextHighFree = [&](const auto &t) {
    int curr = t.regBit;
    do {
      if (curr >= nPack)
        return true;
      curr = next(curr);
    } while (!pairedRegBits.contains(curr));
    return false;
  };
  std::stable_partition(mixedTranspositions.begin(), mixedTranspositions.end(),
                        nextHighFree);
  // If `P` has an isolated low-bit mixed transposition, and `pReg` maps a low
  // bit to an open high bit, then the high bit should be used as the partner.
  // This folds cases like P = (r0 l0)(r2 r1).
  auto prev = [&](int b) {
    int tail = b;
    int curr = next(b);
    while (curr != b) {
      tail = curr;
      curr = next(curr);
    }
    return tail;
  };
  auto findPartner = [&](int lowBit, auto &preShufLoBits) {
    if (nPack == 2) {
      int otherLow = 1 - lowBit;
      int b = next(otherLow);
      if (next(lowBit) == lowBit && b >= nPack && !pairedRegBits.contains(b) &&
          !pairedRegBits.contains(otherLow)) {
        preShufLoBits.push_back(otherLow);
        regBases[prev(otherLow)][0] = 1 << b;
        pairedRegBits.insert(b);
        return b;
      }
    }
    int potentialPartner = nPack;
    while (pairedRegBits.contains(potentialPartner))
      ++potentialPartner;
    pairedRegBits.insert(potentialPartner);
    return potentialPartner;
  };

  for (auto &info : mixedTranspositions) {
    int rBit = info.regBit;
    SmallVector<int> cycle;
    int currBit = rBit;
    do {
      cycle.push_back(currBit);
      currBit = next(currBit);
    } while (currBit != rBit);

    // Walk forward and backward along the current `cycle` from `rBit` until we
    // reach a boundary (either a high bit or a different paired low bit). The
    // low-bit segment on the forward side becomes the post-shuffle selector
    // modifiers, while those on the backward side become pre-shuffle modifiers.
    auto isBoundary = [&](int bit) {
      return bit >= nPack || (pairedRegBits.contains(bit) && bit != rBit);
    };
    auto forwardEnd = llvm::find_if(cycle, isBoundary);
    auto backwardEnd = std::find_if(cycle.rbegin(), cycle.rend(), isBoundary);
    SmallVector<int> postShufLoBits(cycle.begin(), forwardEnd);
    SmallVector<int> preShufLoBits(cycle.rbegin(), backwardEnd);
    // We slice out a segment of low bits (.. `tail` .. `head` ..) from pReg by
    // setting `tail` -> `head` and fixing the low bits in between.
    int head;
    int tail;
    int partnerBit = -1;

    // Determine selector modifiers and low bit excision from pReg.
    if (forwardEnd == cycle.end()) {
      // Isolated low bits with single mixed transposition. E.g. (l0 r0 r1)
      if (cycle.size() == 2)
        postShufLoBits.pop_back();
      head = tail = cycle.back();
    } else if (*forwardEnd < nPack) {
      // End at a different paired low bit. E.g. (l0 r0 l1 r1)
      head = rBit;
      tail = next(head);
      preShufLoBits.push_back(head);
    } else {
      // End at original or unpaired high bit. E.g. (l0 r0 r2) or (l0 r2)
      head = partnerBit = *forwardEnd;
      pairedRegBits.insert(partnerBit);
      tail = *backwardEnd;
      while (tail < nPack && pairedRegBits.contains(tail)) {
        // Leading factor in a noncommutative case.
        preShufLoBits.push_back(tail);
        tail = prev(tail);
      }
    }

    if (partnerBit < 0)
      partnerBit = findPartner(head, preShufLoBits);
    auto [topPostSel, botPostSel] =
        generateSelectors(head, tail, llvm::reverse(postShufLoBits));
    auto [topPreSel, botPreSel] = generateSelectors(head, tail, preShufLoBits);
    regBases[tail][0] = 1 << head;

    info.regBit = partnerBit;
    info.topPreSel = topPreSel;
    info.botPreSel = botPreSel;
    info.topPostSel = topPostSel;
    info.botPostSel = botPostSel;
  }
  if (nPack == 2 && regBases[0][0] == 2 && regBases[1][0] == 1 &&
      !mixedTranspositions.empty()) {
    // If (r0 r1) remains in pReg, fold it into a mixed transposition.
    auto &t = mixedTranspositions.front();
    for (int lowBit : {0, 1, 0}) {
      t.topPreSel = permuteSelector(t.topPreSel, lowBit);
      t.botPreSel = permuteSelector(t.botPreSel, lowBit);
    }
    regBases[0][0] = 1;
    regBases[1][0] = 2;
  }
}

SmallVector<std::pair<SmallVector<int64_t>, SmallVector<int64_t>>>
getReshapeDecomposition(ArrayRef<int64_t> srcShape,
                        ArrayRef<int64_t> dstShape) {
  SmallVector<std::pair<SmallVector<int64_t>, SmallVector<int64_t>>> ret;

  if (srcShape.empty()) {
    assert(dstShape.empty());
    return ret;
  }
  ret.push_back({});

  int srcIdx = 0;
  int dstIdx = 0;
  int srcNElems = 1;
  int dstNElems = 1;
  while (srcIdx < srcShape.size() || dstIdx < dstShape.size()) {
    if (srcNElems < dstNElems || //
        (srcIdx < srcShape.size() && srcNElems == 1) ||
        (srcIdx < srcShape.size() && srcShape[srcIdx] == 1)) {
      assert(srcIdx < srcShape.size());
      srcNElems *= srcShape[srcIdx];
      ret.back().first.push_back(srcIdx);
      srcIdx++;
    } else if (dstNElems < srcNElems ||
               (dstIdx < dstShape.size() && dstShape[dstIdx] == 1)) {
      assert(dstIdx < dstShape.size());
      dstNElems *= dstShape[dstIdx];
      ret.back().second.push_back(dstIdx);
      dstIdx++;
    } else {
      ret.push_back({});
      srcNElems = 1;
      dstNElems = 1;
    }
  }
  return ret;
}

GatherLoweringHelper::GatherLoweringHelper(triton::GatherOp gatherOp)
    : gatherOp(gatherOp) {}

unsigned GatherLoweringHelper::getScratchSizeInBytes() {
  // If the gather is warp-local, no scratch space is needed.
  if (isWarpLocal())
    return 0;

  // Otherwise, performing the gather will require scratch space to communicate
  // the source tensor across threads. For now, assume the whole source tensor
  // is written back to shared memory.
  RankedTensorType srcType = gatherOp.getSrc().getType();
  return product(srcType.getShape()) *
         ceil<unsigned>(getIntOrFloatOrPtrBitWidth(srcType.getElementType()),
                        8);
}

bool GatherLoweringHelper::isWarpLocal() {
  // The gather is warp-local if for each column along the gather axis in the
  // source and index tensors, all the elements are owned by the same warp.
  RankedTensorType srcType = gatherOp.getSrc().getType();
  RankedTensorType idxType = gatherOp.getIndices().getType();
  LinearLayout srcLayout = toLinearLayout(srcType);
  LinearLayout idxLayout = toLinearLayout(idxType);
  // The warp-local emitter inverts the layouts, which mixed-radix digits do
  // not support; the shared-memory path addresses each element.
  if (!srcLayout.isRadix2() || !idxLayout.isRadix2())
    return false;

  Builder b(gatherOp.getContext());
  StringAttr kBlock = b.getStringAttr("block");
  StringAttr kWarp = b.getStringAttr("warp");
  StringAttr kLane = b.getStringAttr("lane");
  StringAttr kGatherDim =
      b.getStringAttr("dim" + std::to_string(gatherOp.getAxis()));

  // The tensor layouts must be distributed layouts, where the basis matrix is a
  // subpermutation matrix (permutation matrix plus zeros for broadcasting).
  // FIXME(jeff): Check this invariant somehow.
  //
  // We want to know if all elements of a column along the gather axis are
  // mapped to the same set of warps, which means the gather can be performed
  // entirely within the warp. We need to query
  //
  //   srcLayout.invert().sublayoutIsZero({kGatherDim}, {kBlock, kWarp})
  //
  // But due to broadcasting, the matrix might not be invertible. But since the
  // matrix is a permutation matrix (checked below), we can instead query
  //
  //   srcLayout.sublayoutIsZero({kBlock, kWarp}, {kGatherDim})
  //
  // Which implies that changing the warp will not change the gather dimension.
  // And since there is no swizzling, this applies to all warps.
  if (!srcLayout.sublayoutIsZero({kBlock, kWarp}, kGatherDim) ||
      !idxLayout.sublayoutIsZero({kBlock, kWarp}, kGatherDim))
    return false;

  SmallVector<StringAttr> otherDims;
  for (unsigned dim = 0, rank = srcType.getRank(); dim < rank; ++dim) {
    if (dim != gatherOp.getAxis()) {
      otherDims.push_back(b.getStringAttr("dim" + Twine(dim)));
    }
  }

  // If the gather axis `dimN` is invariant to the warp, but the `(block, warp)`
  // mapping to all other dimensions must be the same for both layouts. If so,
  // then the warp that owns a particular index element also owns all the source
  // elements it could index into.
  if (srcLayout.sublayout({kBlock, kWarp}, otherDims) !=
      idxLayout.sublayout({kBlock, kWarp}, otherDims))
    return false;

  // The two constraints above ensure that data-movement to perform the gather
  // operation are contained within a warp. The subsequent constraints simplify
  // codegen.

  // Require that for any given gather column, the threads mapped to the column
  // in the index and source tensors are the same. This means we don't need to
  // xor shuffle across threads before emitting index shuffles; we push warp
  // shuffling to layout conversions.
  return srcLayout.sublayout(kLane, otherDims) ==
         idxLayout.sublayout(kLane, otherDims);
}

unsigned getNumScratchElements(ArrayRef<unsigned> shape) {
  if (shape.empty())
    return 0;
  return product<unsigned>(shape);
}

bool supportMMA(triton::DotOp op, int version,
                std::optional<int> knownNumWarps) {
  // knownNumWarps is fork-retained: AccelerateMatmul passes the pipeline's
  // numWarps explicitly instead of re-deriving it from the op.
  // Refer to mma section for the data type supported by Volta and Hopper
  // Tensor Core in
  // https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#warp-level-matrix-fragment-mma-884-f16
  auto aElemTy = op.getA().getType().getElementType();
  auto bElemTy = op.getB().getType().getElementType();
  if (aElemTy.isF32() && bElemTy.isF32() &&
      op.getInputPrecision() != InputPrecision::TF32)
    return false;
  if (version == 5) {
    if (triton::tools::getBoolEnv("DISABLE_MMA_V5"))
      return false;
    RankedTensorType typeA = op.getA().getType();
    int k = typeA.getShape().back();
    auto retType = op.getType();
    // The target dot-legality query asks before layouts and ttg.num-warps
    // exist, on one CTA.
    auto retShapePerCTA = retType.getEncoding() ? getShapePerCTA(retType)
                                                : to_vector(retType.getShape());
    auto rank = retShapePerCTA.size();
    int numWarps = knownNumWarps ? *knownNumWarps : lookupNumWarps(op);
    // Allow int8 * int8 -> int32 for MMAv5, reject other integer combinations
    if (aElemTy.isInteger() || bElemTy.isInteger() ||
        retType.getElementType().isInteger()) {
      if (!aElemTy.isInteger(8) || !bElemTy.isInteger(8) ||
          !retType.getElementType().isInteger(32))
        return false;
    }
    if (op.getType().getRank() != 2)
      return false;
    if (numWarps != 4 && numWarps != 8) {
      // Currently only support numWarps 4 or 8 for TMEM load and store.
      return false;
    }
    // If k size is smaller than the native mma size, we cannot use MMA.
    if (k < 256 / aElemTy.getIntOrFloatBitWidth())
      return false;
    if (!(retShapePerCTA[rank - 2] % 64 == 0 &&
          retShapePerCTA[rank - 1] % 8 == 0))
      return false;
    if (aElemTy.isF64() || bElemTy.isF64() ||
        retType.getElementType().isF64()) {
      // tcgen05.mma doesn't support F64.
      return false;
    }
    return true;
  }
  if (version == 3) {
    if (triton::tools::getBoolEnv("DISABLE_MMA_V3"))
      return false;
    auto retType = op.getType();
    RankedTensorType typeA = op.getA().getType();
    int k = typeA.getShape().back();
    // If k size is smaller than the native mma size, we cannot use MMA.
    if (k < 256 / aElemTy.getIntOrFloatBitWidth())
      return false;
    // The target dot-legality query asks before layouts and ttg.num-warps
    // exist, on one CTA.
    auto retShapePerCTA = retType.getEncoding() ? getShapePerCTA(retType)
                                                : to_vector(retType.getShape());
    auto rank = retShapePerCTA.size();
    int numWarps = knownNumWarps ? *knownNumWarps : lookupNumWarps(op);
    // TODO(Keren): for now, fallback to MMAv2 if handling batch matmul.
    if (rank == 3)
      return false;
    if (!(numWarps % 4 == 0 && retShapePerCTA[rank - 2] % 64 == 0 &&
          retShapePerCTA[rank - 1] % 8 == 0 &&
          (llvm::isa<Float8E5M2Type, Float8E4M3FNType>(aElemTy) ||
           aElemTy.isInteger(8) || aElemTy.isF16() || aElemTy.isBF16() ||
           aElemTy.isF32()))) {
      return false;
    }
    // We cannot use MMA_V3 if we need to accumulate in F32 within the MMA op.
    if (op.getMaxNumImpreciseAcc() < 32 &&
        (llvm::isa<Float8E5M2Type, Float8E4M3FNType>(aElemTy)) &&
        cast<RankedTensorType>(op.getType()).getElementType().isF32()) {
      return false;
    }
  }
  if (aElemTy.isF32() && bElemTy.isF32()) {
    assert(op.getInputPrecision() == InputPrecision::TF32);
    return version >= 2;
  }
  return supportMMA(op.getA(), version) && supportMMA(op.getB(), version);
}

bool supportMMA(triton::DotOpInterface op, int version) {
  if (auto dotOp = dyn_cast<triton::DotOp>(op.getOperation()))
    return supportMMA(dotOp, version);
  return supportMMA(op.getA(), version) && supportMMA(op.getB(), version);
}

bool supportMMA(Value value, int version) {
  // Tell whether a DotOp support MMA by the operand type(either $a or $b).
  // We cannot get both the operand types(in TypeConverter), here we assume the
  // types of both the operands are identical here.
  assert((version == 1 || version == 2 || version == 3) &&
         "Unexpected MMA layout version found");
  auto elemTy =
      cast<triton::gpu::TensorOrMemDesc>(value.getType()).getElementType();
  // FP8 is not natively supported on all mma versions but it can always be
  // promoted to fp16 therefore we can always support it.
  bool isFP8 = llvm::isa<Float8E5M2Type, Float8E4M3FNType, Float8E5M2FNUZType,
                         Float8E4M3FNUZType>(elemTy);
  return isFP8 || elemTy.isF16() || elemTy.isBF16() ||
         ((elemTy.isF32() || elemTy.isF64()) && version >= 2) ||
         (elemTy.isInteger(8) && version >= 2);
}

static bool npotMmaConversion(RankedTensorType srcTy, RankedTensorType dstTy) {
  if (!hasNpotShape(srcTy) && !hasNpotShape(dstTy)) {
    return false;
  }
  // Identical MMA layouts alias no bases, so the convert is a no-op, as at
  // pow2.
  if (isa<triton::gpu::NvidiaMmaEncodingAttr>(srcTy.getEncoding()) &&
      isa<triton::gpu::NvidiaMmaEncodingAttr>(dstTy.getEncoding()) &&
      triton::gpu::hasExactNpotLayout(srcTy) &&
      triton::gpu::hasExactNpotLayout(dstTy) &&
      toLinearLayout(srcTy) == toLinearLayout(dstTy)) {
    return false;
  }
  auto hasMmaFamily = [](Attribute enc) {
    if (isa<triton::gpu::NvidiaMmaEncodingAttr>(enc)) {
      return true;
    }
    if (auto dot = dyn_cast<triton::gpu::DotOperandEncodingAttr>(enc)) {
      return isa<triton::gpu::NvidiaMmaEncodingAttr>(dot.getParent());
    }
    return false;
  };
  return hasMmaFamily(srcTy.getEncoding()) || hasMmaFamily(dstTy.getEncoding());
}

std::optional<MixedRadixConversionPlan>
getMixedRadixConversionPlan(RankedTensorType srcTy, RankedTensorType dstTy) {
  if (!hasNpotShape(srcTy) && !hasNpotShape(dstTy))
    return std::nullopt;
  // The LLVM struct holds only the unique register values.
  auto kReg = StringAttr::get(srcTy.getContext(), "register");
  auto src = toLinearLayout(srcTy).removeZeroBasesAlongDim(kReg);
  auto dst = toLinearLayout(dstTy).removeZeroBasesAlongDim(kReg);
  auto plan = planMixedRadixLayoutConversion(src, dst, dstTy.getShape());
  if (plan.transfer == MixedRadixConversionTransfer::Shared)
    plan.sharedTiling =
        tileMixedRadixSharedTransfer(src, dst, getBitwidth(srcTy));
  return plan;
}

std::optional<unsigned>
getMixedRadixConversionScratchBytes(ConvertLayoutOp op) {
  auto srcTy = op.getSrc().getType();
  auto plan = getMixedRadixConversionPlan(srcTy, op.getType());
  if (!plan)
    return std::nullopt;
  if (plan->transfer != MixedRadixConversionTransfer::Shared)
    return 0;
  int64_t elements = product(srcTy.getShape());
  if (plan->sharedTiling)
    elements =
        product(to_vector(plan->sharedTiling->sourceTile.getOutDimSizes()));
  return elements * getBitwidth(srcTy) / 8;
}

bool cvtReordersRegisters(RankedTensorType srcTy, RankedTensorType dstTy) {
  // Modular MMA conversions can alias bases; use shared memory.
  if (npotMmaConversion(srcTy, dstTy)) {
    return false;
  }
  if (auto plan = getMixedRadixConversionPlan(srcTy, dstTy))
    return plan->transfer == MixedRadixConversionTransfer::Register;
  auto layout = minimalCvtLayout(srcTy, dstTy);
  MLIRContext *ctx = srcTy.getContext();
  auto kRegister = StringAttr::get(ctx, "register");
  auto outDims = to_vector(layout.getOutDimNames());
  return outDims.empty() || ArrayRef(outDims) == ArrayRef({kRegister});
}

bool cvtNeedsWarpShuffle(RankedTensorType srcTy, RankedTensorType dstTy) {
  // Warp decomposition assumes pow2 GF(2) layouts.
  if (hasNpotShape(srcTy) || hasNpotShape(dstTy)) {
    return false;
  }
  if (cvtReordersRegisters(srcTy, dstTy))
    return false;
  MLIRContext *ctx = srcTy.getContext();
  auto kRegister = StringAttr::get(ctx, "register");
  auto srcLayout = toLinearLayout(srcTy).removeZeroBasesAlongDim(kRegister);
  auto dstLayout = toLinearLayout(dstTy).removeZeroBasesAlongDim(kRegister);
  bool canShuffle = isPermutationMatrixLayout(srcLayout) &&
                    isPermutationMatrixLayout(dstLayout);
  if (canShuffle) {
    auto kWarp = StringAttr::get(ctx, "warp");
    auto kBlock = StringAttr::get(ctx, "block");
    auto conversion =
        invertAndComposeLocal(srcLayout, dstLayout, {kWarp, kBlock});
    canShuffle = conversion.isIdentityOnOutDim(kWarp) &&
                 conversion.isIdentityOnOutDim(kBlock) &&
                 conversion.sublayoutIsZero({kWarp, kBlock}, kRegister);
  }
  return canShuffle &&
         getWarpLayoutConvertDecomposition(srcLayout, dstLayout, 32)
                 .mixedTranspositions.size() < 2;
}

static bool cvtNeedsWarpShuffle(const LinearLayout &src,
                                const LinearLayout &dst,
                                bool forceWarpShuffle) {
  auto *ctx = src.getInDimNames().begin()->getContext();
  auto kRegister = StringAttr::get(ctx, "register");
  auto srcLayout = src.removeZeroBasesAlongDim(kRegister);
  auto dstLayout = dst.removeZeroBasesAlongDim(kRegister);
  bool canShuffle = isPermutationMatrixLayout(srcLayout) &&
                    isPermutationMatrixLayout(dstLayout);
  if (canShuffle) {
    auto kWarp = StringAttr::get(ctx, "warp");
    auto kBlock = StringAttr::get(ctx, "block");
    auto conversion =
        invertAndComposeLocal(srcLayout, dstLayout, {kWarp, kBlock});
    canShuffle = conversion.isIdentityOnOutDim(kWarp) &&
                 conversion.isIdentityOnOutDim(kBlock) &&
                 conversion.sublayoutIsZero({kWarp, kBlock}, kRegister);
  }
  assert((!forceWarpShuffle || canShuffle) &&
         "force_warp_shuffle requires a supported shuffle decomposition");
  return forceWarpShuffle ||
         (canShuffle &&
          getWarpLayoutConvertDecomposition(srcLayout, dstLayout, 32)
                  .mixedTranspositions.size() < 2);
}

bool cvtNeedsSharedMemory(RankedTensorType srcTy, RankedTensorType dstTy) {
  // Keep modular-unsafe encodings out of layout algebra.
  if (hasNpotShape(srcTy) || hasNpotShape(dstTy)) {
    bool srcSafe = npotSafeForLinearLayout(srcTy.getEncoding());
    bool dstSafe = npotSafeForLinearLayout(dstTy.getEncoding());
    if (!srcSafe || !dstSafe) {
      return true;
    }
  }
  if (auto plan = getMixedRadixConversionPlan(srcTy, dstTy))
    return plan->transfer == MixedRadixConversionTransfer::Shared;
  return !cvtReordersRegisters(srcTy, dstTy) &&
         !cvtNeedsWarpShuffle(srcTy, dstTy);
}

bool cvtNeedsWarpShuffle(triton::gpu::ConvertLayoutOp op) {
  if (!op.getForceWarpShuffle() &&
      cvtReordersRegisters(op.getSrc().getType(), op.getType()))
    return false;
  return cvtNeedsWarpShuffle(toLinearLayout(op.getSrc().getType()),
                             toLinearLayout(op.getType()),
                             op.getForceWarpShuffle());
}

bool cvtNeedsSharedMemory(const LinearLayout &src, const LinearLayout &dst) {
  auto conversion = minimalCvtLayout(src, dst);
  auto kRegister =
      StringAttr::get(src.getInDimNames().begin()->getContext(), "register");
  auto outDims = llvm::to_vector(conversion.getOutDimNames());
  if (outDims.empty() || ArrayRef(outDims) == ArrayRef({kRegister}))
    return false;
  return !cvtNeedsWarpShuffle(src, dst, false);
}

bool cvtNeedsSharedMemory(triton::gpu::ConvertLayoutOp op) {
  auto srcTy = op.getSrc().getType();
  auto dstTy = op.getType();
  // Keep modular-unsafe encodings out of layout algebra.
  if (hasNpotShape(srcTy) || hasNpotShape(dstTy)) {
    bool srcSafe = npotSafeForLinearLayout(srcTy.getEncoding());
    bool dstSafe = npotSafeForLinearLayout(dstTy.getEncoding());
    if (!srcSafe || !dstSafe) {
      return true;
    }
  }
  if (auto plan = getMixedRadixConversionPlan(srcTy, dstTy))
    return plan->transfer == MixedRadixConversionTransfer::Shared;
  return !cvtReordersRegisters(srcTy, dstTy) && !cvtNeedsWarpShuffle(op);
}

std::unique_ptr<DataFlowSolver> createDataFlowSolver() {
  auto solver = std::make_unique<DataFlowSolver>();
  solver->load<dataflow::DeadCodeAnalysis>();
  solver->load<dataflow::SparseConstantPropagation>();
  return solver;
}

bool isCvtDimSync(const triton::LinearLayout &srcLayout,
                  const triton::LinearLayout &dstLayout, StringAttr dim) {
  auto *ctx = srcLayout.getInDimNames().begin()->getContext();
  auto kWarp = StringAttr::get(ctx, "warp");
  auto kBlock = StringAttr::get(ctx, "block");
  assert((dim == kWarp || dim == kBlock) && "expected dim to be warp or block");
  assert(srcLayout.hasInDim(dim) && dstLayout.hasInDim(dim) &&
         "expected dim to be present in both layouts");
  if (dim == kWarp) {
    auto comp = dstLayout.invertAndCompose(srcLayout);
    return comp.isTrivialOver({kBlock, kWarp}) &&
           srcLayout.getFreeVariableMasks()[dim] == 0 &&
           dstLayout.getFreeVariableMasks()[dim] == 0;
  }
  return invertAndComposeLocal(srcLayout, dstLayout, {kBlock})
      .isIdentityOnOutDim(kBlock);
}

bool isCvtDimSync(RankedTensorType srcTy, RankedTensorType dstTy,
                  StringAttr dim) {
  if (auto plan = getMixedRadixConversionPlan(srcTy, dstTy))
    return plan->scope != MixedRadixConversionScope::Block || dim == "block";
  return isCvtDimSync(toLinearLayout(srcTy), toLinearLayout(dstTy), dim);
}

namespace triton {

BarrierStages getAtomicBarrierStages(MemSemantic semantic,
                                     bool hasResultBarrier) {
  BarrierStages stages;
  stages.beforeMemoryEffects = semantic == MemSemantic::RELEASE ||
                               semantic == MemSemantic::ACQUIRE_RELEASE;
  stages.afterMemoryEffects =
      !hasResultBarrier && (semantic == MemSemantic::ACQUIRE ||
                            semantic == MemSemantic::ACQUIRE_RELEASE);
  stages.betweenMemoryEffects = hasResultBarrier;
  return stages;
}

static bool loadsResultOnAllLanes(Operation *op) {
  auto atomic = dyn_cast<AtomicOpInterface>(op);
  return atomic && atomic.loadsResultOnAllLanes();
}

std::optional<int32_t> getAtomicResultShuffleMask(Value result) {
  // A load on every owner needs no shuffle, shared-memory broadcast, scratch,
  // or ordering barrier.
  if (result.use_empty() || loadsResultOnAllLanes(result.getDefiningOp()) ||
      result.getDefiningOp()->getParentOfType<gpu::ThreadScopeOp>())
    return 0;

  int32_t laneMask, warpMask, blockMask;
  if (auto tensorTy = dyn_cast<RankedTensorType>(result.getType())) {
    auto masks = gpu::toLinearLayout(tensorTy).getFreeVariableMasks();
    auto *ctx = result.getContext();
    laneMask = masks.lookup(StringAttr::get(ctx, "lane"));
    warpMask = masks.lookup(StringAttr::get(ctx, "warp"));
    blockMask = masks.lookup(StringAttr::get(ctx, "block"));
  } else {
    auto *op = result.getDefiningOp();
    laneMask = gpu::TritonGPUDialect::getThreadsPerWarp(
                   op->getParentOfType<ModuleOp>()) -
               1;
    warpMask = gpu::lookupNumWarps(op) - 1;
    blockMask = gpu::lookupNumCTAs(op) - 1;
  }
  if (warpMask || blockMask)
    return std::nullopt;
  return laneMask;
}

bool atomicResultHasCTABroadcast(Operation *op) {
  if (op->getNumResults() != 1 || op->getResult(0).use_empty() ||
      loadsResultOnAllLanes(op) || op->getParentOfType<gpu::ThreadScopeOp>())
    return false;
  return getResultScratchBroadcastMask(op).value_or(0) != 0;
}

} // namespace triton

namespace triton::nvidia_gpu {

static bool atomicNeedsClusterBarrier(Operation *op) {
  if (isa<AtomicPollOp>(op))
    return gpu::lookupNumCTAs(op) != 1;
  auto atomic = dyn_cast<AtomicOpInterface>(op);
  if (!atomic || gpu::lookupNumCTAs(op) == 1 ||
      op->getParentOfType<gpu::ThreadScopeOp>())
    return false;

  auto stages = getAtomicBarrierStages(atomic.getMemSemantic(),
                                       atomicResultHasCTABroadcast(op));
  return stages.hasBarrier();
}

bool needsClusterBarrier(Operation *op) {
  if (isa<ClusterBarrierOp>(op))
    return true;
  if (isa<gpu::ConvertLayoutOp, ReduceOp, HistogramOp, gpu::ThreadHandoffOp,
          gpu::LocalAtomicScatterRMWOp>(op))
    return hasCrossCTAScratch(op);
  return atomicNeedsClusterBarrier(op);
}

} // namespace triton::nvidia_gpu

} // namespace mlir
