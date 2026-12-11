#ifndef TRITON_ANALYSIS_UTILITY_H
#define TRITON_ANALYSIS_UTILITY_H

#include <array>

#include "mlir/Analysis/DataFlowFramework.h"
#include "mlir/Analysis/SliceAnalysis.h"
#include "mlir/IR/Builders.h"
#include "mlir/Support/LLVM.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Tools/LayoutUtils.h"
#include "triton/Tools/LinearLayout.h"

namespace mlir {

// Match zero-filled storage: negative floating-point zero must be preserved.
inline bool isZeroFillConst(Value v) {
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

// Callback to allow backends to specify a target-specific getter for scratch
// elements.
using GetNumScratchElemsFn =
    std::function<unsigned(const triton::LinearLayout &src,
                           const triton::LinearLayout &dst, unsigned bitwidth)>;

struct LayoutConversionScratchConfig {
  SmallVector<unsigned> offsets;
  unsigned sizeInBytes = 0;
};

// Byte offsets in operand order and total storage for one layout conversion.
LayoutConversionScratchConfig getLayoutConversionScratchConfig(
    const triton::LinearLayout &src, const triton::LinearLayout &dst,
    ArrayRef<Type> elementTypes,
    GetNumScratchElemsFn numScratchElemsGetter = nullptr);

class ReduceOpHelper {
public:
  enum class InThreadVectorizeOpKind {
    None,
    AddF,
    MulF,
    MinNumF,
    MaxNumF,
    MinimumF,
    MaximumF,
    AddI,
    MulI,
    MinSI,
    MaxSI,
    MinUI,
    MaxUI,
  };

  explicit ReduceOpHelper(triton::ReduceOp op)
      : op(op), srcTy(op.getInputTypes().front()), srcShape(srcTy.getShape()),
        srcEncoding(srcTy.getEncoding()), axis(op.getAxis()) {}

  ArrayRef<int64_t> getSrcShape() { return srcShape; }

  Attribute getSrcLayout() { return srcEncoding; }

  triton::ReduceOp getOperation() { return op; }

  unsigned getContigPerThreadOnReductionAxis();

  unsigned getThreadOffsetOnReductionAxis();

  bool isWarpSynchronous();

  unsigned getInterWarpSizeWithUniqueData();

  bool isAssociative();

  unsigned getIntraWarpSizeWithUniqueData();

  // Number of register groups along the reduction axis that must be kept
  // separate after within-thread reduction.
  unsigned getNumRegGroupsOnAxis();

  // The shape of the shared memory space needed for the reduction.
  SmallVector<unsigned> getScratchRepShape();

  bool isReduceWithinCTA();

  // Allocation size for the whole reduction: the maximum sizeInBytes returned
  // by getLayoutConversionScratchConfig across its inter-warp/CTA stages.
  unsigned
  getScratchSizeInBytes(GetNumScratchElemsFn numScratchElemsGetter = nullptr);

  struct ScratchConfig {
    SmallVector<unsigned> offsets;
    unsigned sizeInBytes = 0;
  };

  // Byte offsets in operand order and total storage for one layout conversion.
  ScratchConfig
  getScratchConfig(const triton::LinearLayout &src,
                   const triton::LinearLayout &dst,
                   GetNumScratchElemsFn numScratchElemsGetter = nullptr);

  InThreadVectorizeOpKind
  getInThreadVectorizeOpKind(bool supportBitwidth16Elementwise,
                             bool supportBitwidth32Elementwise);

  static triton::ColumnAction
  moveAxisBasesToFront(const triton::LinearLayout &layout, int axis,
                       bool isVectorized = false);

  static triton::LinearLayout reducedRegLaneLayout(RankedTensorType srcTy,
                                                   int axis);

  static triton::LinearLayout
  getInterWarpReductionLayout(const triton::LinearLayout &layout,
                              unsigned axis);

  static triton::LinearLayout
  zeroBasesAlongDimAndReorder(const triton::LinearLayout &layout, int axis,
                              StringAttr dim);

  SmallVector<unsigned> getOrderWithAxisAtBeginning();

  RankedTensorType getSrcTy() { return srcTy; }

private:
  triton::ReduceOp op;
  RankedTensorType srcTy;
  ArrayRef<int64_t> srcShape;
  Attribute srcEncoding;
  int axis;
};

// Lower a scan in three phases: scan thread-local segments, scan
// their totals within each warp-local segment, then exchange and scan
// warp-local totals.
//
// Segment: a contiguous range along the scan axis owned by one thread or warp.
// Total layout: maps registers, lanes, and warps to segment indices along the
// scan axis, preserving coordinates for independent scans.
// Scan layout: ownership used to accumulate totals within a warp. The
// intra-warp scan layout places low axis bits in registers before lanes. The
// inter-warp scan layout replicates each full totals sequence across its
// participating warps.
//
// Example: forward sum of x0..x31 with two warps and two distinct lane owners
// per warp. R, L, W list scan-axis register, lane, and warp bases. Zero
// lane bases and the empty block dimension are omitted. R=[] means one value
// per thread.
//
// 1. originalLayout = permutedLayout: R=[1,4,8], L=[2], W=[16].
//    Coordinates index original elements; the register order is canonical.
//      warp 0, lane 0: [x0,x1], [x4,x5], [x8,x9], [x12,x13]
//      warp 0, lane 1: [x2,x3], [x6,x7], [x10,x11], [x14,x15]
//      warp 1: the same pattern with element indices increased by 16.
//    threadSegmentSize=2, warpSegmentSize=16. Scan each pair locally to obtain
//    [x(2j), Tj], where Tj=x(2j)+x(2j+1). Save these element prefixes.
//
// 2. intraWarpTotalsLayout: R=[2,4], L=[1], W=[8].
//    Extract each pair's total. Divide the element bases by threadSegmentSize
//    and remove zero register bases; coordinates now index thread segments.
//      warp 0, lane 0: T0,T2,T4,T6; lane 1: T1,T3,T5,T7
//      warp 1, lane 0: T8,T10,T12,T14; lane 1: T9,T11,T13,T15
//    intraWarpScanLayout: R=[1,2], L=[4], W=[8].
//    Put each warp-local segment's register bits before its lane bits and
//    convert with warp shuffles. Each thread now holds four consecutive totals:
//      warp 0, lane 0: T0,T1,T2,T3; lane 1: T4,T5,T6,T7
//      warp 1, lane 0: T8,T9,T10,T11; lane 1: T12,T13,T14,T15
//    Scan registers, then lanes. Slot j holds Uj=T(8w)+...+Tj in warp w.
//    These warp-local prefixes retain intraWarpScanLayout.
//
// 3. interWarpTotalsLayout: R=[], L=[0], W=[1].
//    Each warp segment contains eight thread totals. Extract register 3:
//      warp 0: lane 0 holds U3; lane 1 holds U7
//      warp 1: lane 0 holds U11; lane 1 holds U15
//    Only terminal lane 1 has the complete warp total: W0=U7, W1=U15.
//    Divide the source axis bases by eight and remove zero register bases.
//    Coordinates now index warp segments. Select the terminal lanes as store
//    producers; zero lane bases give their common segment address. Keep the
//    Uj prefixes in intraWarpScanLayout for later use.
//
//    interWarpScanLayout: R=[], L=[1], W=[0].
//    Broadcast the full sequence across participating warps. Store W0 and W1
//    from their selected owners, synchronize, then load this layout:
//      each warp, lane 0: W0; lane 1: W1
//    Scan the totals, preserving their layout:
//      each warp, lane 0: S0=W0; lane 1: S1=W0+W1
//
// Carry propagation:
//    Map each consumer's warp-segment index s to the preceding prefix S(s-1)
//    using the inverse of interWarpScanLayout. Warp 0 has no carry. Warp 1
//    receives S0=Q7 through the inter-warp phase and retains it in registers.
//    Apply this carry to the saved Uj:
//      warp 0: Qj=Uj                for j=0..7
//      warp 1: Qj=S0+Uj=T0+...+Tj  for j=8..15
//    Qj=T0+...+Tj=x0+...+x(2j+1): j indexes thread-local segments. In
//    particular, Q7 ends at x15. These prefixes retain intraWarpScanLayout.
//    Convert them back to intraWarpTotalsLayout to restore the ownership of
//    each Tj:
//      warp 0, lane 0: Q0,Q2,Q4,Q6;     lane 1: Q1,Q3,Q5,Q7
//      warp 1, lane 0: Q8,Q10,Q12,Q14;  lane 1: Q9,Q11,Q13,Q15
//    Replace each saved pair's terminal value Tj with Qj. Its first element
//    becomes Q(j-1)+x(2j), except that x0 remains unchanged. The return
//    conversion provides the inclusive Qj; fetching Q(j-1) is a separate step.
//    Map j-1 through the inverse of intraWarpTotalsLayout to obtain its source
//    register and lane. In warp 1, the required sources are:
//      destination total slot | lane 0 needs    | lane 1 needs
//      r0                     | retained Q7     | r0/lane 0 (Q8)
//      r1                     | r0/lane 1 (Q9)  | r1/lane 0 (Q10)
//      r2                     | r1/lane 1 (Q11) | r2/lane 0 (Q12)
//      r3                     | r2/lane 1 (Q13) | r3/lane 0 (Q14)
//    Each total slot r supplies the carry for saved element registers 2r,2r+1.
//    For each destination slot, enumerate candidate source registers across
//    lanes. Shuffle each candidate from the computed source lane, then select
//    the candidate matching the computed source register. For r1, the
//    candidates are r0 and r1: lane 0 selects r0 from lane 1 (Q9), while lane 1
//    selects r1 from lane 0 (Q10).
//
class ScanLoweringHelper {
public:
  enum class InterWarpScanType { Registers, Warp, Grouped };

  explicit ScanLoweringHelper(triton::ScanOp op);
  ScanLoweringHelper(const triton::LinearLayout &inputLayout, unsigned axis);
  bool isSupported();
  const triton::LinearLayout &getPermutedLayout() const {
    return permutedLayout;
  }
  const triton::ColumnAction &getRegisterOrder() const { return registerOrder; }

  unsigned getThreadSegmentSize() const { return threadSegmentSize; }

  const std::optional<triton::LinearLayout> &getIntraWarpTotalsLayout() const {
    return intraWarpTotalsLayout;
  }

  const std::optional<triton::LinearLayout> &getIntraWarpScanLayout() const {
    return intraWarpScanLayout;
  }

  unsigned getWarpSegmentSize() const { return warpSegmentSize; }

  const std::optional<triton::LinearLayout> &getInterWarpTotalsLayout() const {
    return interWarpTotalsLayout;
  }

  const std::optional<triton::LinearLayout> &getInterWarpScanLayout() const {
    return interWarpScanLayout;
  }

  InterWarpScanType getInterWarpScanType() const { return interWarpScanType; }
  LayoutConversionScratchConfig getGroupedInterWarpScratchConfig() const;

  unsigned
  getScratchSizeInBytes(GetNumScratchElemsFn numScratchElemsGetter = nullptr);

private:
  ScanLoweringHelper(const triton::LinearLayout &inputLayout, unsigned axis,
                     triton::ScanOp op);

  triton::LinearLayout buildPermutedLayout();
  triton::LinearLayout buildIntraWarpTotalsLayout() const;
  triton::LinearLayout buildIntraWarpScanLayout() const;
  triton::LinearLayout buildInterWarpTotalsLayout() const;
  triton::LinearLayout buildInterWarpScanLayout();

  triton::ScanOp op;
  unsigned axis;
  triton::LinearLayout originalLayout;
  // Register zero bases removed, then axis register bits ordered logically.
  triton::LinearLayout permutedLayout;
  triton::ColumnAction registerOrder;
  unsigned threadSegmentSize = 1;
  unsigned warpSegmentSize = 1;
  std::optional<triton::LinearLayout> intraWarpTotalsLayout;
  std::optional<triton::LinearLayout> intraWarpScanLayout;
  std::optional<triton::LinearLayout> interWarpTotalsLayout;
  std::optional<triton::LinearLayout> interWarpScanLayout;
  InterWarpScanType interWarpScanType = InterWarpScanType::Registers;
};

// Legacy blocked-scan helper (fb): base implementation plus the blockedToSrc
// extension. ScanOpToLLVM's legacy island lowers with it, and the allocator
// sizes that island's scratch with it; intentionally distinct from
// ScanLoweringHelper, which sizes and lowers the default path.
class LegacyScanLoweringHelper {
public:
  explicit LegacyScanLoweringHelper(triton::ScanOp op);
  // Return true if the lowering of the scan op is supported.
  bool isSupported();
  // Return the number of elements per thread along axis dim.
  unsigned getAxisNumElementsPerThread();
  // Return the number of elements per thread along non-axis dims.
  unsigned getNonAxisNumElementsPerThread();
  // Return the number of threads per warp along non-axis dims.
  unsigned getNonAxisNumThreadsPerWarp();
  // Return the flat numbers of threads computing independent scan results.
  unsigned getNonAxisNumThreadsPerCTA();
  // Return the number of warps per CTA along axis dim with unique data.
  unsigned getAxisNumWarpsWithUniqueData();
  // Return the number of threads per warp along axis dim with unique data.
  unsigned getAxisNumThreadsPerWarpWithUniqueData();
  // Return the number of blocks along axis dim.
  unsigned getAxisNumBlocks();
  // Return the number of blocks along non axis dim.
  unsigned getNonAxisNumBlocks();
  // Return the size of the scratch space needed for scan lowering.
  unsigned getScratchSizeInBytes();
  // Return the number of elements of the scratch space needed for scan
  // lowering.
  unsigned getScratchSizeInElems();

  // Stride between contiguous element along axis dim.
  unsigned getAxisElementStride();
  // Stride between contiguous threads along axis dim.
  unsigned getAxisThreadStride();
  // Stride between contiguous blocks along axis dim.
  unsigned getAxisBlockStride();

  Location getLoc() { return scanOp.getLoc(); }
  unsigned getAxis() { return scanOp.getAxis(); }
  bool getReverse() { return scanOp.getReverse(); }
  triton::gpu::LinearEncodingAttr getEncoding() { return srcEncoding; }
  llvm::ArrayRef<int64_t> getShape() { return srcShape; }
  unsigned getNumOperands() { return scanOp.getNumOperands(); }
  SmallVector<Type> getElementTypes() { return srcElementTypes; }
  SmallVector<unsigned> getOrder() { return order; }
  // The source register of each blocked index; empty for a Blocked source.
  ArrayRef<unsigned> getBlockedToSrc() { return blockedToSrc; }
  Region &getCombineOp();

private:
  triton::ScanOp scanOp;
  triton::gpu::LinearEncodingAttr srcEncoding;
  Attribute legacyEncoding;
  llvm::ArrayRef<int64_t> srcShape;
  SmallVector<Type> srcElementTypes;
  SmallVector<unsigned> order;
  SmallVector<unsigned> blockedToSrc;
};

// True when ScanOpToLLVM lowers OP with the legacy blocked scan (inner_tree
// ordering, or a non-power-of-2 result layout) instead of ScanLoweringHelper.
bool usesLegacyScanLowering(triton::ScanOp op);

// Helper class for lowering `tt.gather` operations. This class shares lowering
// logic between shared memory allocation and LLVM codegen.
class GatherLoweringHelper {
public:
  GatherLoweringHelper(triton::GatherOp gatherOp);

  // Get the shared memory scratch size required by this op.
  unsigned getScratchSizeInBytes();
  // Determine if the gather can be performed completely within a warp.
  bool isWarpLocal();

private:
  triton::GatherOp gatherOp;
  RankedTensorType srcTy;
  RankedTensorType dstTy;
};

// For permutation cases, this struct represents the factorization of a
// warp-local layout conversion into three components: a register-only
// permutation, a lane-only permutation, and a set of swaps between lane and
// register basis vectors. Algebraically, it represents the factorization
// P = P_mixed \circ P_lane \circ P_reg. It is used to aid in the implementation
// of the layout conversion using warp-shuffles.
//
// `pReg` is a square permutation of the padded registers. `shuffleMap` maps
// register/lane/warp/block coordinates to source lanes for the shuffle stage.
// `mixedTranspositions` holds the register bit and source/destination lane bits
// for each exchange, along with 16-bit selectors for byte permute instructions
// (where each of the four nybbles is in the range [0, 7]). A lane bit of -1
// denotes a constant-zero predicate for a one-sided exchange.
// `nPack` gives the number of basis vectors that can be used for register
// packing while ensuring packed elements arrive at the same destination lane.
struct DecomposedWarpConversion {
  struct TranspositionInfo {
    int regBit;
    int srcLane;
    int dstLane;
    uint16_t topPreSel = 0x3210;
    uint16_t botPreSel = 0x7654;
    uint16_t topPostSel = 0x3210;
    uint16_t botPostSel = 0x7654;
  };

  triton::LinearLayout pReg, shuffleMap;
  SmallVector<TranspositionInfo> mixedTranspositions;
  int nPack;
};

enum class MixedRadixConversionTransfer {
  Register,
  Warp,
  Shared,
};

// Register digits both layouts share, each alone setting its out dim's odd
// part or one binary bit. A Shared transfer loops over them, as the pow2 path
// loops over reps, moving one tile per value.
struct MixedRadixSharedTiling {
  SmallVector<int32_t> sourceDigits;
  SmallVector<int32_t> destinationDigits;
  triton::LinearLayout sourceTile;
  triton::LinearLayout destinationTile;
};

// The odd tiles of a Shared transfer: each NPOT out dim's odd part peeled off
// both layouts. nullopt unless that leaves pow2 tile layouts.
std::optional<MixedRadixSharedTiling>
getMixedRadixSharedTiles(const triton::LinearLayout &src,
                         const triton::LinearLayout &dst);

// Elements per shared access on `dim` when it is a tile's fastest dim.
int32_t getMixedRadixSharedRunLength(const triton::LinearLayout &layout,
                                     int32_t dim, unsigned bitwidth);

// The odd tiles of a Shared transfer that transposes: each side has a vector
// but no dim keeps one on both, so a single shared order leaves a side scalar.
std::optional<MixedRadixSharedTiling>
getMixedRadixTransposeTiles(const triton::LinearLayout &src,
                            const triton::LinearLayout &dst, unsigned bitwidth);

// The pow2 padding of a mixed-radix `layout`: each digit of odd radix r becomes
// ceil(log2 r) binary digits, so each out dim pads to its next power of two.
triton::LinearLayout padMixedRadixLayout(const triton::LinearLayout &layout);

// Built only by the factories, so no plan is default or partial: unsupported
// (`unsupportedReason` only), shared (Shared transfer) or factored (Register or
// Warp transfer, with the register/lane permutation factors).
struct MixedRadixConversionPlan {
  static MixedRadixConversionPlan unsupported(std::string unsupportedReason);
  static MixedRadixConversionPlan
  shared(triton::MixedRadixConversionScope scope,
         llvm::MapVector<StringAttr, int32_t> sourceFreeVariableMasks);
  // Register transfer and scope when `map.laneMap` is the identity,
  // otherwise Warp.
  static MixedRadixConversionPlan
  factored(llvm::MapVector<StringAttr, int32_t> sourceFreeVariableMasks,
           triton::MixedRadixConversionInputMap map);

  std::optional<MixedRadixConversionTransfer> transfer;
  std::optional<triton::MixedRadixConversionScope> scope;
  std::optional<std::string> unsupportedReason;
  llvm::MapVector<StringAttr, int32_t> sourceFreeVariableMasks;
  // pReg takes a source register to its destination register in
  // destinationRegisterOrder's input order; shuffleMap takes a destination
  // lane to its source lane.
  std::optional<DecomposedWarpConversion> warpFactors;
  std::optional<triton::ColumnAction> destinationRegisterOrder;
  // Set by getMixedRadixConversionPlan, which knows the element bitwidth.
  std::optional<MixedRadixSharedTiling> sharedTiling;

  bool supported() const { return !unsupportedReason.has_value(); }

private:
  MixedRadixConversionPlan(
      std::optional<MixedRadixConversionTransfer> transfer,
      std::optional<triton::MixedRadixConversionScope> scope,
      std::optional<std::string> unsupportedReason,
      llvm::MapVector<StringAttr, int32_t> sourceFreeVariableMasks,
      std::optional<DecomposedWarpConversion> warpFactors,
      std::optional<triton::ColumnAction> destinationRegisterOrder);
};

// Plan a mixed-radix conversion in closed form. A failed preflight gives a
// unsupported plan; a register/lane map gives a factored plan, else a shared
// one.
MixedRadixConversionPlan
planMixedRadixLayoutConversion(const triton::LinearLayout &srcLayout,
                               const triton::LinearLayout &dstLayout,
                               ArrayRef<int64_t> logicalShape);

// The plan of a convert with a mixed-radix layout on either side, else nullopt.
std::optional<MixedRadixConversionPlan>
getMixedRadixConversionPlan(RankedTensorType srcTy, RankedTensorType dstTy);

// Scratch bytes of a convert with a mixed-radix layout, else nullopt: one tile
// (the whole tensor if untiled) for a Shared plan, 0 for the other plans.
std::optional<unsigned>
getMixedRadixConversionScratchBytes(triton::gpu::ConvertLayoutOp op);

// Produces a warp-local decomposition.
//
// For permutation cases, the numbers of register and lane basis vectors may
// differ between the two layouts. This is handled by padding the smaller
// dimension(s) with zero vectors, ensuring that the layout conversion can be
// represented as a permutation.
//
// Supports permutation layouts with warp/CTA-dependent lane selection. Source
// registers must not depend on warp/CTA coordinates.
// The layouts must not contain broadcasted register bases.
DecomposedWarpConversion
getWarpLayoutConvertDecomposition(const triton::LinearLayout &srcLayout,
                                  const triton::LinearLayout &dstLayout,
                                  int bitwidth);

// Decomposes a reshape into simpler pieces.
//
// As an example, suppose we have a reshape from [4,4,4] to [2,2,8,2].
// You might explain what this does as follows.
//
//  - Split the first input dimension into [2,2].
//  - Take the remaining two input dimensions, merge them into a single [16]
//    dim, and then split that into [8,2].
//
// In general, a reshape can be described a sequence of smushing one or more
// input dimensions together and then breaking them apart into one or more
// output dimensions.  So we could represent the example above as follows.
//
//   [
//     ([0], [0, 1]),  # input dim [0] -> output dims [0, 1]
//     ([1, 2], [2, 3]),  # input dims [1, 2] -> output dims [2, 3]
//   ]
//
// Notice that the input dims (first tuple elems) appear in sequential order if
// you read left-to-right-top-to-bottom, and so do the output dims.
//
// This function returns the above decomposition.
SmallVector<std::pair<SmallVector<int64_t>, SmallVector<int64_t>>>
getReshapeDecomposition(ArrayRef<int64_t> srcShape, ArrayRef<int64_t> dstShape);

// Returns the number of elements in the scratch space needed.
// If shape is empty, it means no shared memory is needed.
unsigned getNumScratchElements(ArrayRef<unsigned> shape);

bool supportMMA(triton::DotOp op, int version,
                std::optional<int> knownNumWarps = std::nullopt);

bool supportMMA(triton::DotOpInterface op, int version);

bool supportMMA(Value value, int version);

// Conversion from `srcTy` to `dstTy` only involves reordering of registers.
// There is no need for data exchange across threads, warps, or blocks.
bool cvtReordersRegisters(RankedTensorType srcTy, RankedTensorType dstTy);

// Conversion from `srcTy` to `dstTy` involves data exchange across threads
// within a warp.  No data exchange across warps or blocks is needed.
bool cvtNeedsWarpShuffle(RankedTensorType srcTy, RankedTensorType dstTy);

// The conversion involves data exchange across threads within a warp, or is
// explicitly forced to use warp shuffles.
bool cvtNeedsWarpShuffle(triton::gpu::ConvertLayoutOp op);

// Conversion from `srcTy` to `dstTy` involves data exchange across threads,
// warps, and possibly blocks.
bool cvtNeedsSharedMemory(RankedTensorType srcTy, RankedTensorType dstTy);

// The conversion requires data exchange through shared memory.
bool cvtNeedsSharedMemory(triton::gpu::ConvertLayoutOp op);
bool cvtNeedsSharedMemory(const triton::LinearLayout &src,
                          const triton::LinearLayout &dst);

/// Create a basic DataFlowSolver with constant and dead code analysis included.
std::unique_ptr<DataFlowSolver> createDataFlowSolver();

// Check if the given operations's forward slice has an op of the template types
template <typename... OpTs>
bool hasOpOfAnyTypeInForwardSlice(Operation *liveOp) {
  llvm::SetVector<Operation *> forwardSlice;
  getForwardSlice(liveOp, &forwardSlice);

  for (Operation *op : forwardSlice) {
    if ((isa<OpTs>(op) || ...))
      return true;
  }
  return false;
}

// A mixed-radix conversion answers from its plan.
bool isCvtDimSync(RankedTensorType srcTy, RankedTensorType dstTy,
                  StringAttr dim);

bool isCvtDimSync(const triton::LinearLayout &srcLayout,
                  const triton::LinearLayout &dstLayout, StringAttr dim);

namespace triton {

bool canUseWarpBallotHistogram(HistogramOp op);

struct BarrierStages {
  // Stages are independent: for example, a release atomic with scratch has
  // both a leading ordering barrier and a scratch rendezvous.
  bool beforeMemoryEffects = false;
  bool afterMemoryEffects = false;
  bool betweenMemoryEffects = false;

  bool hasBarrier() const {
    return beforeMemoryEffects || betweenMemoryEffects || afterMemoryEffects;
  }
};

// Classify the barriers required by an atomic at a chosen scope. A result
// broadcast barrier at that scope supplies the post-atomic rendezvous itself.
BarrierStages getAtomicBarrierStages(MemSemantic semantic,
                                     bool hasResultBarrier);

// Lane bits to clear when shuffling an atomic result from its issuing lane.
// Returns nullopt when broadcasting the result requires shared memory.
std::optional<int32_t> getAtomicResultShuffleMask(Value result);

// Whether distributing an atomic result requires communication between CTAs.
bool atomicResultHasCTABroadcast(Operation *op);

} // namespace triton

namespace triton::nvidia_gpu {

bool needsClusterBarrier(Operation *op);

} // namespace triton::nvidia_gpu

} // namespace mlir

#endif // TRITON_ANALYSIS_UTILITY_H
