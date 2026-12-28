#include "Utility.h"

#include "amd/lib/TritonAMDGPUToLLVM/AsyncUtility.h"
#include "amd/lib/TritonAMDGPUToLLVM/TargetInfo.h"
#include "amd/lib/TritonAMDGPUToLLVM/Utility.h"
#include "amd/lib/TritonAMDGPUTransforms/Utility.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Interfaces/ControlFlowInterfaces.h"
#include "third_party/amd/include/Dialect/TritonAMDGPU/IR/Dialect.h"
#include "triton/Conversion/TritonGPUToLLVM/Utility.h"
#include "triton/Dialect/Triton/IR/Utility.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/Transforms/DescriptorMemoryLayouts.h"
#include "triton/Tools/LayoutUtils.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/ScopeExit.h"
#include "llvm/ADT/SmallPtrSet.h"

#include <limits>

namespace tt = triton;
namespace ttg = triton::gpu;
using mlir::triton::amdgpu::TargetFeatures;

namespace {

int deduceMinCountInBlock(Block &block,
                          const std::function<int(Operation *)> &countFunc);

// Count the minimum over entry-to-exit paths through single-block regions.
// Region successors may skip a region or select mutually exclusive regions.
// Cycles and unstructured control flow contribute zero conservatively.
int deduceMinCountInRegions(RegionBranchOpInterface branch,
                            const std::function<int(Operation *)> &countFunc) {
  llvm::SmallPtrSet<Region *, 4> activeRegions;
  llvm::DenseMap<Region *, int> regionCounts;
  auto visit = [&](auto &&visit,
                   RegionBranchPoint point) -> std::optional<int> {
    SmallVector<RegionSuccessor> successors;
    branch.getSuccessorRegions(point, successors);
    if (successors.empty())
      return std::nullopt;

    int minCount = std::numeric_limits<int>::max();
    for (RegionSuccessor successor : successors) {
      if (successor.isOperation()) {
        minCount = 0;
        continue;
      }
      Region *region = successor.getSuccessor();
      if (auto it = regionCounts.find(region); it != regionCounts.end()) {
        minCount = std::min(minCount, it->second);
        continue;
      }
      if (!region->hasOneBlock() || !activeRegions.insert(region).second)
        return std::nullopt;
      llvm::scope_exit guard([&] { activeRegions.erase(region); });
      auto terminator = dyn_cast<RegionBranchTerminatorOpInterface>(
          region->front().getTerminator());
      if (!terminator)
        return std::nullopt;
      auto suffixCount = visit(visit, RegionBranchPoint(terminator));
      if (!suffixCount)
        return std::nullopt;
      int count =
          deduceMinCountInBlock(region->front(), countFunc) + *suffixCount;
      regionCounts[region] = count;
      minCount = std::min(minCount, count);
    }
    return minCount;
  };
  return visit(visit, RegionBranchPoint::parent()).value_or(0);
}

// Returns the minimum found when accumulating countFunc(op) between begin and
// end (inclusive)
int deduceMinCountBetweenOps(Operation *beginOp, Operation *endOp,
                             const std::function<int(Operation *)> &countFunc) {
  assert(beginOp && endOp);
  assert(beginOp == endOp || beginOp->isBeforeInBlock(endOp));
  int count = 0;
  for (auto op = beginOp; op != endOp; op = op->getNextNode()) {
    if (auto forOp = llvm::dyn_cast<scf::ForOp>(op)) {
      if (std::optional<APInt> tripCount = forOp.getStaticTripCount()) {
        uint64_t tcVal = 0;
        if (forOp.getUnsignedCmp() && tripCount->ugt(0))
          tcVal = tripCount->getZExtValue();
        else if (!forOp.getUnsignedCmp() && tripCount->sgt(0))
          tcVal = tripCount->getSExtValue();
        if (tcVal > 0)
          count += tcVal * deduceMinCountInBlock(*forOp.getBody(), countFunc);
      }
    } else if (auto branch = dyn_cast<RegionBranchOpInterface>(op)) {
      count += deduceMinCountInRegions(branch, countFunc);
    } else {
      count += countFunc(op);
    }
  }
  return count;
}

// Returns the minimum found when accumulating countFunc(op) for all paths
// between the block's start and end op
int deduceMinCountInBlock(Block &block,
                          const std::function<int(Operation *)> &countFunc) {
  if (block.empty())
    return 0;
  return deduceMinCountBetweenOps(&block.front(), &block.back(), countFunc);
}

int deduceMinCountOnDefChain(Value defValue, Operation *consumerOp,
                             const std::function<int(Operation *)> &countFunc,
                             llvm::SmallDenseSet<Value> &activeTokens,
                             int pathSum, int foundMin) {
  // If the value is not defined in the same region as the consumer we need to
  // peel the parent region of consumer until we arrive at value's region
  while (consumerOp->getParentRegion() != defValue.getParentRegion()) {
    pathSum += deduceMinCountBetweenOps(&consumerOp->getBlock()->front(),
                                        consumerOp, countFunc);
    consumerOp = consumerOp->getParentOp();
  }

  // A forwarded token may be defined in a different, dominating block of the
  // same region. We cannot scan between blocks without traversing the CFG.
  if (defValue.getParentBlock() != consumerOp->getBlock())
    return 0;

  auto result = dyn_cast<OpResult>(defValue);
  Operation *owner =
      result ? result.getOwner() : defValue.getParentRegion()->getParentOp();
  auto branch = dyn_cast<RegionBranchOpInterface>(owner);
  if (result) {
    pathSum +=
        deduceMinCountBetweenOps(owner->getNextNode(), consumerOp, countFunc);
    if (!branch)
      return std::min(foundMin, pathSum);
  } else {
    if (!branch || !defValue.getParentRegion()->hasOneBlock())
      return 0;
    pathSum += deduceMinCountBetweenOps(
        &defValue.getParentRegion()->front().front(), consumerOp, countFunc);
  }

  // Region results and entry arguments are successor inputs. Trace each
  // incoming operand from its predecessor, counting only that path's copies.
  // A result/argument index need not be its index among successor inputs.
  if (llvm::any_of(owner->getRegions(), [](Region &region) {
        return !region.empty() && !region.hasOneBlock();
      }))
    return 0;
  if (!activeTokens.insert(defValue).second)
    return 0;
  llvm::scope_exit guard([&] { activeTokens.erase(defValue); });
  if (pathSum >= foundMin)
    return foundMin;

  RegionSuccessor successor = result
                                  ? RegionSuccessor(branch.getOperation())
                                  : RegionSuccessor(defValue.getParentRegion());
  ValueRange inputs = branch.getSuccessorInputs(successor);
  auto input = llvm::find(inputs, defValue);
  if (input == inputs.end())
    return 0;
  unsigned index = std::distance(inputs.begin(), input);
  SmallVector<RegionBranchPoint> predecessors;
  branch.getPredecessors(successor, predecessors);
  if (predecessors.empty())
    return 0;
  for (RegionBranchPoint predecessor : predecessors) {
    auto terminator = predecessor.getTerminatorPredecessorOrNull();
    OperandRange operands = predecessor.isParent()
                                ? branch.getEntrySuccessorOperands(successor)
                                : terminator.getSuccessorOperands(successor);
    if (index >= operands.size())
      return 0;
    Operation *endpoint =
        predecessor.isParent() ? owner : terminator.getOperation();
    foundMin = std::min(
        foundMin, deduceMinCountOnDefChain(operands[index], endpoint, countFunc,
                                           activeTokens, pathSum, foundMin));
  }
  return foundMin;
}

} // namespace

int deduceMinCountOnDefChain(Value defValue, Operation *consumerOp,
                             llvm::function_ref<int(Operation *)> countFunc) {
  llvm::SmallDenseSet<Value> activeTokens;
  return deduceMinCountOnDefChain(defValue, consumerOp, countFunc, activeTokens,
                                  0, std::numeric_limits<int>::max());
}

// On GFX9, lanes in a warp have to write contiguously to shared memory which
// means we can only add padding at warp boundaries. With 64 lanes, this means:
// - Padding intervals must be multiples of 256 bytes for 4-byte loads.
// - Padding intervals must be multiples of 1024 bytes for 16-byte loads.
// To avoid bank conflicts when reading tensors in MFMA layout, we stagger
// continuous rows (non contig dimension) by adding padding that shifts their
// start addresses to different shared memory banks.
// take Mx64xbf16, k contiguous, kWidth=8, for example: (rX stands for row X)
// padding here is set to 16 elements (32 bytes) to avoid bank conflicts
// we can pack r0,r4,r8,r12,r16,r20,r24,r28 to compose a contiguous tile
// r0[0:8), r0[8:16),
//                   r1[0:8), r1[8:16),
//                                     r2[0:8), r2[8:16),
//                                                       r3[0:8), r3[8:16),
// r4[0:8), r4[8:16),
//                   r5[0:8), r5[8:16),
//                                     r6[0:8), r6[8:16),
//                                                       r7[0:8), r7[8:16),
// r8[0:8), r8[8:16),
// when composing padded layout, we first assemble the rows that are continuous.
// in LDS, the rows are arranged as below
//  r0,  r4, r8, r12, r16, r20, r24, r28
// pad,  r1, r5,  r9, r13, r17, r21, r25
// r29, pad, r2,  r6, r10, r14, r18, r22
// r26, r30, pad, r3 ....
ttg::PaddedSharedEncodingAttr composePaddedLayoutForAsyncCopyCDNA4(
    ttg::DotOperandEncodingAttr dotOpEnc, ttg::TensorOrMemDesc srcTy,
    ArrayRef<unsigned> sharedOrder, bool useAsyncCopy, unsigned warpSize) {
  auto *ctx = srcTy.getContext();

  // NYI: padded layouts for tt.load/local_write which is more flexible
  if (!useAsyncCopy) {
    return {};
  }

  auto mfmaEnc = dyn_cast<ttg::AMDMfmaEncodingAttr>(dotOpEnc.getParent());
  if (!mfmaEnc) {
    return {};
  }

  auto shape = srcTy.getShape();
  int rank = shape.size();

  if (rank != 2) {
    return {};
  }

  unsigned bitWidth = getIntOrFloatOrPtrBitWidth(srcTy.getElementType());
  unsigned elemByteWidth = std::max(bitWidth / 8u, 1u);

  if (!llvm::is_contained({1, 2}, elemByteWidth)) {
    return {};
  }

  auto operandIdx = dotOpEnc.getOpIdx();
  auto kWidth = dotOpEnc.getKWidth();
  int kDimIndex = operandIdx == 0 ? 1 : 0;
  bool isKContig = sharedOrder[0] == kDimIndex;
  auto mfmaNonKDim = mfmaEnc.getInstrShape()[operandIdx];
  auto kDim = shape[kDimIndex];
  auto nonKDim = shape[(kDimIndex + 1) % 2];

  // NYI: padding for scales
  if (operandIdx >= 2) {
    return {};
  }

  if (!llvm::is_contained({16, 32}, mfmaNonKDim)) {
    return {};
  }

  if (!llvm::is_contained({4, 8, 16}, kWidth)) {
    return {};
  }

  unsigned kWidthBytes = kWidth * elemByteWidth;
  // TODO: if the actual vecSize is smaller than 16 bytes we can do better by
  // using smaller padding intervals
  unsigned vecSize = 16 / elemByteWidth;
  unsigned elemsPer8Bytes = 8 / elemByteWidth;

  // Determine row(contig) size
  unsigned contigDim = isKContig ? kDim : nonKDim;
  unsigned nonContigDim = isKContig ? nonKDim : kDim;

  // padding to avoid bank conflict
  // The bank conflict pattern depends on the ds_load instruction:
  // 1) ds_read_b128: Uses 64 banks and lanes are grouped into 4 pairs:
  //  Group1: 0-3, 12-15, 20-23, 24-27
  //  Group2: 4-7, 8-11, 16-19, 28-31
  // The upper half of the lanes follow the same pattern.
  // 2) ds_read_b64_tr (and ds_read_b64): Uses 64 banks and lanes are split into
  // 2 groups which access LDS one after another.
  // 3) Others: Use only 32 banks and lanes are split into groups each loading
  // 32 banks.

  bool useDsReadB128 = isKContig && kWidthBytes == 16;
  bool useDsReadB64Tr = !isKContig && kWidthBytes >= 8;

  // Note for isKContig && kWidthBytes == 8 we do use ds_read2_b64 which uses 32
  // banks
  unsigned numberOfBanks = (useDsReadB128 || useDsReadB64Tr) ? 64 : 32;
  unsigned bytesPerBank = 4;
  unsigned elemPerBankRow = (numberOfBanks * bytesPerBank) / elemByteWidth;

  unsigned padding = 0;
  if (useDsReadB128) {
    padding = mfmaNonKDim == 16 ? (kWidth * 2) : kWidth;
  } else if (useDsReadB64Tr) {
    padding = mfmaNonKDim == 16 ? 16 : 32;
  } else {
    padding = elemsPer8Bytes;
  }

  // Clamped to [1, warpSize]: a row wider than a warp still counts as one row
  // per warp below, and a row narrower than a vector cannot make it zero.
  unsigned contigLanes = std::clamp(contigDim / vecSize, 1u, warpSize);
  unsigned wrap = std::min(contigDim, elemPerBankRow) / padding;
  // wrap == 0 means padding > contigDim, which is not a valid configuration
  if (wrap == 0) {
    return {};
  }

  // The staggering of rows only works if we have enough (wrap) rows to stagger.
  // If we have less rows we get bank conflicts. For each pow2 too small we will
  // get 2 times more conflicts.
  unsigned requiredRows = warpSize / contigLanes * wrap;
  unsigned xWayConflicts =
      (nonContigDim >= requiredRows)
          ? 1
          : (llvm::Log2_32(requiredRows / nonContigDim) + 1);
  // Heuristic, for ds_read_b128 we do not tolerate any conflicts but for
  // ds_read_b64(_tr) we tolerate 2-way because swizzling will produce the same
  // number of conflicts.
  if ((useDsReadB128 && xWayConflicts > 1) || xWayConflicts > 2) {
    return {};
  }

  if (xWayConflicts > 1) {
    // We need to adjust the warp to allow for bank conflicts and to produce a
    // valid layout
    wrap /= (1 << (xWayConflicts - 1));
    if (wrap == 0) {
      return {};
    }
  }

  // Use 16 rows wrap if block large enough
  bool useBestWrap = false;
  unsigned bestWrap = 16;
  if (nonContigDim >= warpSize / contigLanes * bestWrap && bestWrap > wrap) {
    useBestWrap = true;
    wrap = bestWrap;
  }

  // We create linear bases mapping from [contigDim, nonContigDim] -> offset,
  std::vector<std::vector<int>> bases;

  // Keep contigSize numbers of elements contiguous in shared memory
  for (int elemLog2 = 0; elemLog2 < llvm::Log2_32(contigDim); elemLog2++)
    bases.push_back({1 << elemLog2, 0});

  // Add rows strided which has the same start offset
  unsigned paddingInterval = warpSize * vecSize;
  unsigned requiredNumBases = llvm::Log2_32(paddingInterval);
  int rowBase = 0;
  for (rowBase = llvm::Log2_32(wrap); bases.size() < requiredNumBases;
       rowBase++)
    bases.push_back({0, 1 << rowBase});

  // Add rows [0, wrap]
  for (int rowLog2 = 0; rowLog2 < llvm::Log2_32(wrap); rowLog2++)
    bases.push_back({0, 1 << rowLog2});

  // Add remaining rows
  for (; rowBase < llvm::Log2_32(nonContigDim); rowBase++)
    bases.push_back({0, 1 << rowBase});

  // Fixup: One ds_read_tr loads 8 bytes so kWidthBytes > 8 will load strided.
  // To account for this we swap rows which are accessed by the rows 16-31
  if (useDsReadB64Tr && mfmaNonKDim == 16 && kWidthBytes == 16) {
    // lane groups wrap at 16 bytes, so we have to exchange
    // rows representing 16 and 8 bytes to avoid bank conflict
    unsigned baseIdxGroup0 = 0;
    unsigned baseIdxGroup1 = 0;
    for (unsigned i = 0; i < bases.size(); i++) {
      if (bases[i][1] == 16 / elemByteWidth)
        baseIdxGroup1 = i;
      if (bases[i][1] == 8 / elemByteWidth)
        baseIdxGroup0 = i;
    }
    assert(baseIdxGroup0 != 0 && baseIdxGroup1 != 0);
    std::swap(bases[baseIdxGroup0], bases[baseIdxGroup1]);
  }

  // Fixup for KContig and mfma32 when reordered rows can not fit in 64banks
  if (useDsReadB128 && mfmaNonKDim == 32 && useBestWrap &&
      kDim < (256 / elemByteWidth)) {
    bool useWideLayout = kWidth == (16 / elemByteWidth);

    // For narrow layouts we need to shift every 16th row to the other half of
    // shared memory banks to read from all banks. For the wide layout we need
    // to ensure every 16th rows start at the same bank so lane groups access
    // different banks. This is done by swapping the bases representing offset
    // 256 (64banks) for wide layouts or 128 (32banks) for narrow layouts with
    // the base of the "16th" row which is after log2(contigDim) bases.
    int offsetBytes = useWideLayout ? 256 : 128;
    int offsetIndex = llvm::Log2_32(offsetBytes);
    int row16Index = llvm::Log2_32(contigDim);
    assert(row16Index < bases.size());
    assert(offsetIndex < bases.size());
    std::swap(bases[offsetIndex], bases[row16Index]);
  }

  // Swap bases to match srcTy dimension order
  if ((isKContig && kDimIndex == 1) || (!isKContig && kDimIndex == 0)) {
    for (auto &p : bases)
      std::swap(p[0], p[1]);
  }

  auto cgaLayout = ttg::getCGALayout(srcTy.getEncoding());
  triton::LinearLayout linearComponent(
      {
          {StringAttr::get(ctx, "offset"), bases},
      },
      triton::standardOutDimNames(ctx, rank));
  linearComponent = triton::gpu::combineCtaCgaWithShape(
      linearComponent, cgaLayout, srcTy.getShape());

  return ttg::PaddedSharedEncodingAttr::get(ctx, {{paddingInterval, padding}},
                                            std::move(linearComponent));
}

// LDS padding strategy for TDM (descriptor) loads.
//
// Currently only invoked for CDNA5 TDM loads (via
// getSharedEncIfAllUsersAreDotEncPadded in LowerLoops.cpp when useTDM is
// true).
//
// Padding is chosen per-dtype and per-access-path to minimize bank conflicts
// while avoiding unnecessary LDS waste.  The two load paths have different
// access patterns and therefore different optimal padding values.
//
//   Transposed (ds_load_tr*):
//     Used when K is contiguous in shared memory but the dot instruction
//     needs the non-K dimension contiguous in registers. The instruction
//     cooperatively loads a fixed sub-tile across shuffle groups. In each
//     execution cycle, two shuffle groups (16 lanes total) access a combined
//     row of 2 × (instBitWidth/elemBits) elements. To avoid bank conflicts,
//     the padding must equal this combined row width so that each successive
//     LDS row lands on a completely disjoint set of banks.
//
//       16-bit (fp16/bf16): ds_load_tr16_b128 → 2 × 128/16 = 16 elems → pad 16
//        8-bit (fp8/i8):    ds_load_tr8_b64   → 2 ×  64/8  = 16 elems → pad 16
//       32-bit (f32):       no transposed instruction; falls back to
//                           non-transposed ds_load_b* where each thread
//                           loads sequentially.
//
//   Non-transposed (ds_load_b*):
//     Used when the shared memory layout already matches what the dot
//     instruction expects. Each thread issues a vector load of consecutive
//     elements.  Padding ensures the LDS row stride (in dwords) avoids
//     periodic bank aliasing across the 16 nonK-positions per cycle.
//
//     For dword-or-wider elements (f32+): pad = min(vecWidth, 128/elemBits).
//     The load width in dwords equals vecWidth, so pad = vecWidth gives
//     gcd(stride_dwords, 64) = vecWidth — optimal bank separation.
//       32-bit kWidth=4: min(4, 4) = 4 elems (MFMA 16x16x4)
//       32-bit kWidth=2: min(2, 4) = 2 elems (MFMA 32x32x2)
//
//     For sub-dword elements (fp16/fp8): pad = 128/elemBits (= 4 dwords).
//     Dual-address loads (e.g. ds_load_2addr_b64) need the full 4-dword
//     stride separation to avoid cross-address bank conflicts.
//       16-bit (fp16): 128/16 =  8 elems
//        8-bit (fp8):  128/8  = 16 elems
//
// Note on 4-bit types (i4): two i4 elements are packed into one i8 in LDS,
// so from a bank-conflict perspective 4-bit behaves identically to 8-bit
// in both transposed and non-transposed paths below.

static triton::gpu::PaddedSharedEncodingAttr
composePaddedLayoutWMMA(int opIdx, unsigned vecWidth,
                        ttg::TensorOrMemDesc srcTy, ArrayRef<unsigned> order,
                        const TargetFeatures &targetFeatures) {
  auto shape = srcTy.getShape();
  auto CGALayout = ttg::getCGALayout(srcTy.getEncoding());
  auto blockShapePerCTA =
      triton::gpu::getShapePerCTA(CGALayout.getCTASplitNum(), shape);
  int innerDimLength = blockShapePerCTA[order[0]];
  bool loadTransposed = (order[0] != (1 - opIdx));

  // Fallback: assume padding to match widest load width
  unsigned typeWidthInBit = getIntOrFloatOrPtrBitWidth(srcTy.getElementType());
  unsigned padAmount = 128 / typeWidthInBit;
  if (loadTransposed) {
    // Transposed path: pad by twice the elements-per-lane of the transposed
    // instruction.  Two shuffle groups execute per cycle, each reading
    // instBitWidth/elemBits elements from the same row set.  Padding by
    // 2× ensures the stride (in dwords) is an odd multiple of the combined
    // row-access width, distributing all 16 lanes' bank accesses across
    // disjoint banks and eliminating conflicts for tile widths >= 32.
    if (auto ldsParams =
            targetFeatures.queryLDSTransLoadParams(typeWidthInBit)) {
      padAmount = 2 * ldsParams->instBitWidth / typeWidthInBit;
    }
  } else {
    // Non-transposed path: each cycle 16 lanes at distinct nonK rows load
    // vecWidth consecutive K elements.  Padding shifts the row stride so
    // that gcd(stride_dwords, 64) is small enough for all lanes' bank
    // sets to be disjoint.
    //
    // For dword-or-wider elements (f32+): pad = min(vecWidth, 128/elemBits).
    // vecWidth elements = vecWidth dwords, giving gcd(stride_dwords, 64) =
    // vecWidth for power-of-2 BLOCK_K.  This is optimal:
    //   MFMA 16x16x4 f32 (kWidth=4): pad=4 → conflict-free
    //   MFMA 32x32x2 f32 (kWidth=2): pad=2 → conflict-free
    //
    // For sub-dword elements (fp16/fp8): keep pad = 128/elemBits (4 dwords).
    // On architectures with dual-address LDS loads (e.g. CDNA5
    // ds_load_2addr_b64 for fp8), two addresses are served simultaneously,
    // requiring the full 4-dword stride separation to avoid cross-address
    // bank conflicts.
    if (typeWidthInBit >= 32)
      padAmount = std::min(vecWidth, padAmount);
  }

  if (padAmount == 0 || padAmount >= static_cast<unsigned>(innerDimLength))
    return {};

  // When innerDimLength doesn't span all LDS banks, widen the padding
  // interval to the bank-wrap boundary so padding is inserted every N
  // rows instead of every row, at the point where the bank pattern
  // would repeat.
  constexpr unsigned ldsNumBanks = 64;
  constexpr unsigned ldsBankWidthInBytes = 4;
  unsigned elemBytes = typeWidthInBit / 8;
  unsigned bankWrapInterval = ldsNumBanks * ldsBankWidthInBytes / elemBytes;
  unsigned padInterval =
      std::max(static_cast<unsigned>(innerDimLength), bankWrapInterval);

  // TDM only supports a maximum pad interval of 256 * 32bit.
  // TODO: this will produce conflicts for very large INNER_DIMS (>1024bytes),
  // we could scale the pad amount if this becomes an issue.
  unsigned maxPadIntervalElems = 256u * 32u / typeWidthInBit;
  padInterval = std::min(padInterval, maxPadIntervalElems);

  auto *context = srcTy.getContext();
  return triton::gpu::PaddedSharedEncodingAttr::get(
      context, {{padInterval, padAmount}}, order, shape, CGALayout);
}

ttg::PaddedSharedEncodingAttr
composePaddedLayout(const TargetFeatures &targetFeatures, int opIdx,
                    unsigned vecWidth, ttg::TensorOrMemDesc srcTy,
                    ArrayRef<unsigned> sharedOrder,
                    ttg::DotOperandEncodingAttr dotOpEnc, bool useAsyncCopy) {
  if (targetFeatures.isCDNA4()) {
    if (!dotOpEnc)
      return {};
    return composePaddedLayoutForAsyncCopyCDNA4(dotOpEnc, srcTy, sharedOrder,
                                                useAsyncCopy,
                                                targetFeatures.getWarpSize());
  }

  if (targetFeatures.isCDNA5()) {
    if (!srcTy.getElementType().isIntOrFloat())
      return {};
    return composePaddedLayoutWMMA(opIdx, vecWidth, srcTy, sharedOrder,
                                   targetFeatures);
  }

  return {};
}

ttg::SliceEncodingAttr
getTDMGatherScatterIndexEncoding(Operation *op, RankedTensorType indicesType) {
  MLIRContext *ctx = op->getContext();
  unsigned idxBitWidth = indicesType.getElementType().getIntOrFloatBitWidth();
  assert((idxBitWidth == 16 || idxBitWidth == 32) &&
         "TDM gather/scatter indices must be i16 or i32");
  unsigned maxIndicesPerInstr = 256 / idxBitWidth;

  unsigned numWarps = ttg::lookupNumWarps(op);
  unsigned threadsPerWarp =
      ttg::TritonGPUDialect::getThreadsPerWarp(op->getParentOfType<ModuleOp>());
  auto cgaLayout = ttg::CGAEncodingAttr::get1CTALayout(ctx, /*rank=*/2);

  std::array<unsigned, 2> sizePerThread = {1, maxIndicesPerInstr};
  std::array<unsigned, 2> tPerWarp = {threadsPerWarp, 1};
  std::array<unsigned, 2> warpsPerCTA = {1, numWarps};
  std::array<unsigned, 2> order = {0, 1};
  auto parentEnc = ttg::BlockedEncodingAttr::get(ctx, sizePerThread, tPerWarp,
                                                 warpsPerCTA, order, cgaLayout);
  return ttg::SliceEncodingAttr::get(ctx, /*dim=*/0, parentEnc);
}

SmallVector<unsigned> getLoadSharedOrder(ttg::TensorOrMemDesc srcTy,
                                         const tt::AMD::TargetInfo &targetInfo,
                                         bool useAsyncCopy) {
  auto order = ttg::getOrderForMemory(srcTy);
  if (useAsyncCopy && !targetInfo.supportsDirectToLdsScatter()) {
    // For architectures that don't support scattering into LDS we must
    // ensure that each warp writes a contiguous memory chunk. This requires
    // the shared memory order to follow the thread order, while preserving
    // the fastest dimension from the memory order if it's contiguous > 1 to
    // keep vectorization.
    auto srcTensorTy = cast<RankedTensorType>(srcTy);
    auto regOrder = triton::gpu::getOrder(srcTensorTy);
    auto threadOrder = triton::gpu::getThreadOrder(srcTensorTy);

    SetVector<unsigned> orderSet;

    auto regContig = triton::gpu::getContigPerThread(srcTensorTy)[regOrder[0]];
    unsigned elemBitWidth = srcTy.getElementType().getIntOrFloatBitWidth();
    unsigned finalRegContig = tt::AMD::fitToValidDirectToLdsVecSize(
        regContig, elemBitWidth, targetInfo);
    // We only apply the order change if we find a vector size which works
    // for async copy.
    if (finalRegContig > 0) {
      // Preserve the fastest reg dim for contig > 1 to keep vectorization.
      if (finalRegContig > 1)
        orderSet.insert(order[0]);
      orderSet.insert(threadOrder.begin(), threadOrder.end());
      order = orderSet.takeVector();
    }
  }
  return order;
}

ttg::SharedEncodingTrait getDotOperandSharedEncoding(
    const TargetFeatures &targetFeatures, ttg::TensorOrMemDesc srcTy,
    ArrayRef<unsigned> order, ttg::DotOperandEncodingAttr dotOpEnc,
    bool canUseAsyncCopy) {
  unsigned bitWidth = srcTy.getElementType().getIntOrFloatBitWidth();
  SmallVector<unsigned> sharedOrder;
  int rank = order.size();
  // TODO rework this when shared -> dotOperand conversions support
  // arbitrary shared memory ordering
  if (rank == 3) {
    // Move the batch dimension (dim #0) to be the last so that it will be
    // the slowest varying dimension.
    for (unsigned i = 0; i < rank; ++i)
      if (order[i] != 0)
        sharedOrder.emplace_back(order[i]);
    sharedOrder.emplace_back(0);
  } else {
    sharedOrder = llvm::to_vector(order);
  }
  ttg::SharedEncodingTrait sharedEnc = composePaddedLayout(
      targetFeatures, dotOpEnc.getOpIdx(), dotOpEnc.getKWidth(), srcTy,
      sharedOrder, dotOpEnc, canUseAsyncCopy);
  if (!sharedEnc) {
    sharedEnc = ttg::SwizzledSharedEncodingAttr::get(
        srcTy.getContext(), dotOpEnc, srcTy.getShape(), sharedOrder,
        ttg::getCGALayout(srcTy.getEncoding()), bitWidth, /*needTrans=*/false);
  }
  return sharedEnc;
}

bool canLoadDirectToLdsInPipeline(RankedTensorType srcTy,
                                  ttg::SharedEncodingTrait sharedEnc,
                                  const tt::AMD::TargetInfo &targetInfo,
                                  std::optional<unsigned> axisContig) {
  // Compute the final vecSize we can use for the combination of
  // sourceEncoding and sharedEncoding. We can only use AsyncCopy if the
  // target supports the requested or a smaller vecSize because we cannot
  // stride when loading directly to lds on GFX9
  auto regLayout = triton::gpu::toLinearLayout(srcTy);
  // It's the allocation so we trim the multibuffer dimension
  auto srcShape = srcTy.getShape();
  if (!regLayout.isRadix2()) {
    unsigned elemBitWidth = tt::getPointeeBitWidth(srcTy);
    unsigned vecSize = std::max(128u / elemBitWidth, 1u);
    vecSize = std::min(vecSize, axisContig.value_or(vecSize));
    return !LLVM::AMD::getNpotDirectToLdsUnsupportedReason(
        targetInfo, regLayout, elemBitWidth, sharedEnc, srcShape, vecSize);
  }
  triton::LinearLayout sharedLayout;
  auto paddedEnc = dyn_cast<triton::gpu::PaddedSharedEncodingAttr>(sharedEnc);
  if (paddedEnc) {
    sharedLayout = paddedEnc.getLinearComponent();
  } else {
    sharedLayout = triton::gpu::toLinearLayout(srcShape, sharedEnc);
  }
  auto regToSharedLayout = regLayout.invertAndCompose(sharedLayout);

  unsigned elemBitWidth = tt::getPointeeBitWidth(srcTy);
  unsigned vecSize = regToSharedLayout.getNumConsecutiveInOut();
  vecSize = std::min(vecSize, axisContig.value_or(vecSize));
  if (paddedEnc)
    vecSize = std::min(vecSize, paddedEnc.getMinInterval());

  return tt::AMD::fitToValidDirectToLdsVecSize(vecSize, elemBitWidth,
                                               targetInfo) != 0;
}

ttg::SharedEncodingTrait getEncodingFromDescriptor(Operation *op,
                                                   RankedTensorType tensorType,
                                                   Value desc) {
  auto descTy = cast<tt::TensorDescType>(desc.getType());
  auto sharedLayout = descTy.getSharedLayout();
  if (!sharedLayout) {
    emitError(op->getLoc()) << "Missing encoding on the tensor descriptor";
    return {};
  }
  auto encoding = cast<ttg::SharedEncodingTrait>(sharedLayout);
  return ttg::updateEncodingForShape(op, encoding, tensorType);
}

Attribute buildDefaultTDMDescriptorEncoding(MLIRContext *ctx,
                                            ArrayRef<int64_t> shape,
                                            ArrayRef<unsigned> order,
                                            ttg::CGAEncodingAttr cgaLayout,
                                            Type elementType) {
  auto blockShapePerCTA =
      triton::gpu::getShapePerCTA(cgaLayout.getCTASplitNum(), shape);
  auto elemWidth = elementType.getIntOrFloatBitWidth();
  unsigned padAmount = 128 / elemWidth;
  unsigned maxPadIntervalElements = 256u * 32 / elemWidth;
  unsigned padInterval = static_cast<unsigned>(blockShapePerCTA[order[0]]);
  if (padInterval > maxPadIntervalElements) {
    return ttg::SwizzledSharedEncodingAttr::get(ctx, 1, 1, 1, order, cgaLayout);
  }
  return ttg::PaddedSharedEncodingAttr::get(ctx, {{padInterval, padAmount}},
                                            order, shape, cgaLayout);
}

Value createUpdateTDMDescriptorOp(OpBuilder &builder, Location loc, Value desc,
                                  ValueRange addOffsets, Value pred) {
  auto updateOp = mlir::triton::amdgpu::UpdateTensorDescriptorOp::create(
      builder, loc, desc.getType(), desc, addOffsets,
      /*set_bounds=*/ValueRange{}, pred);
  updateOp.setClampBounds(true);
  return updateOp.getResult();
}

int bankConflictsMemDescPadded(const tt::LinearLayout &reg,
                               ttg::PaddedSharedEncodingAttr padded,
                               int32_t bitwidth, int32_t numBanks,
                               ttg::LocalMemOpTile laneTile) {
  auto *ctx = padded.getContext();
  auto kReg = StringAttr::get(ctx, "register");
  auto kLane = StringAttr::get(ctx, "lane");
  auto kOffset = StringAttr::get(ctx, "offset");

  auto cvt = reg.invertAndCompose(padded.getLinearComponent());
  auto [elemsPerVec, perm] =
      tt::largestVectorisation(ctx, cvt, bitwidth, padded.getMinInterval());
  constexpr int maxVecBitwidth = 128;
  elemsPerVec = std::min(elemsPerVec, maxVecBitwidth / bitwidth);
  auto dwordsPerVec = std::max(1, elemsPerVec * bitwidth / 32);

  // Find the offsets read by the lanes that are served together with lane 0
  // in one cycle. For example, for ds_read_b128 on CDNA4 these are lanes 1, 2,
  // 12 and 20 and their XOR combinations.
  SmallVector<int32_t> laneOffsets;
  for (int i = 0; i < cvt.getInDimSizeLog2(kLane); i++)
    laneOffsets.push_back(cvt.getBasis(kLane, i, kOffset));
  auto phase =
      ttg::getLaneTile(laneTile, laneOffsets, elemsPerVec, bitwidth, numBanks);

  // ys is the set containing all XOR combinations from phase. It means all
  // the offsets read by the first group. Offsets in other groups can be
  // obtained by their first offset t with t XOR ys.
  SmallVector<uint32_t> ys = {0};
  // basis is a different form of phase where each element has distinct
  // leading bits. The same ys can also be constructed from basis using all
  // XOR combinations.
  SmallVector<uint32_t> basis;
  // dedup(x) XORs x with the elements of basis, from the largest down,
  // whenever that makes x smaller. It returns 0 when x is in ys.
  auto dedup = [&](uint32_t x) {
    for (uint32_t b : llvm::reverse(basis))
      x = std::min(x, x ^ b);
    return x;
  };
  // For example, if phase is (2, 3), then
  // - ys is (0, 1, 2, 3)
  // - basis is (1, 2) - 3 is reduced to 3 ^ 2 = 1
  // phase and basis build the same ys, but basis has distinct leading bits.
  // We need to use this property of basis to make dedup correct. With basis,
  // dedup(1) = 1 ^ 1 = 0, so 1 is found in ys. With phase, each single XOR
  // makes 1 larger (1 ^ 3 = 2, 1 ^ 2 = 3), so dedup(1) stays 1, although
  // 1 = 2 ^ 3 is in ys.
  for (uint32_t y : phase) {
    for (int i = 0, n = ys.size(); i < n; i++)
      ys.push_back(ys[i] ^ y);

    uint32_t b = dedup(y);
    if (b != 0) {
      basis.push_back(b);
      llvm::sort(basis);
    }
  }

  // As mentioned above, a group reads the offsets t XOR ys, and t can be
  // obtained from cvt. Not every bit of t changes the bank conflicts. Take a
  // bit position i that is 0 in every element of ys. Setting bit i in t adds
  // 2^i to every offset of the group, so after padding every offset moves by
  // the same applyPadding(2^i). If that is a whole number of dwords, every
  // lane moves by the same number of banks, and the conflicts do not change.
  // keyBits holds the other bit positions: those that are 1 in some element of
  // ys and those whose applyPadding(2^i) is not a whole number of dwords.
  auto shifts =
      getPaddedSharedShifts(padded, bitwidth, /*offsetInBytes=*/false);
  uint32_t groupBits = 0;
  for (uint32_t y : ys)
    groupBits |= y;
  uint32_t keyBits = groupBits;
  for (int k = 0; k < cvt.getOutDimSizeLog2(kOffset); k++)
    if (applyPadding(1u << k, shifts) * bitwidth % 32 != 0)
      keyBits |= 1u << k;

  // Now collect the groups to check. Only t & keyBits matters, so each group
  // is represented by a value of t & keyBits. t is a XOR combination of the
  // bases of cvt, except the register bases inside the vector, which are
  // elements of one access. Define ts as the XOR combinations of these bases
  // masked by keyBits. Build ts one base at a time. If dedup(base & keyBits)
  // is 0, the base only moves t to a group that ts already has, so skip it.
  // Otherwise it reaches new groups, so add it to basis and double ts with it.
  SmallVector<uint32_t> ts = {0};
  for (auto dim : cvt.getInDimNames()) {
    int first = dim == kReg ? llvm::Log2_32(elemsPerVec) : 0;
    for (int i = first; i < cvt.getInDimSizeLog2(dim); i++) {
      uint32_t g = dedup(cvt.getBasis(dim, i, kOffset) & keyBits);
      if (!g)
        continue;
      basis.push_back(g);
      llvm::sort(basis);
      for (int j = 0, n = ts.size(); j < n; j++)
        ts.push_back(ts[j] ^ g);
    }
  }

  // Finally, check each group. Every value in ts is a start offset t of one
  // group, which reads the offsets t XOR ys. Pad these offsets and collect
  // the dwords they cover, dwordsPerVec per lane. Lanes that read the same
  // dword share one access, so count the different dwords in each bank.
  int maxWays = 1;
  for (uint32_t t : ts) {
    llvm::DenseSet<int64_t> dwords;
    for (uint32_t y : ys) {
      int64_t dword = applyPadding(t ^ y, shifts) * bitwidth / 32;
      for (int d = 0; d < dwordsPerVec; d++)
        dwords.insert(dword + d);
    }
    SmallVector<int> ways(numBanks, 0);
    for (int64_t dword : dwords)
      maxWays = std::max(maxWays, ++ways[dword % numBanks]);
  }

  return maxWays - 1;
}
