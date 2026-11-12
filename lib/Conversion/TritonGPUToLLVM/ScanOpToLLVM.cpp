#include "ReduceScanCommon.h"
#include "triton/Analysis/Utility.h"
#include "triton/Conversion/TritonGPUToLLVM/PatternTritonGPUOpToLLVM.h"
#include "triton/Conversion/TritonGPUToLLVM/TargetInfoBase.h"
#include "triton/Conversion/TritonGPUToLLVM/Utility.h"
#include "triton/Tools/LayoutUtils.h"
#include "mlir/Support/LLVM.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SetVector.h"
#include <map>
#include <optional>

using namespace mlir;
using namespace mlir::triton;

// ===== Legacy island, part 1: blocked-scan helper + thread/warp free
// functions (fb behavior, preserved verbatim). Lives in namespace legacy so
// the `ScanLoweringHelper` name below refers to the legacy helper and never
// to the new mlir::ScanLoweringHelper used by the default path.
namespace legacy {

using namespace mlir;
using namespace mlir::triton;

// The scan indexes registers as a blocked layout does: elements, then blocks,
// each in `order`. Map each blocked index to its mixed-radix source register,
// or return empty if ScanOp::getBlockedTile rejects the layout.
static SmallVector<unsigned> computeBlockedToSrc(triton::gpu::LinearEncodingAttr encoding,
                                                 ArrayRef<int64_t> shape,
                                                 ArrayRef<unsigned> order) {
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

// Legacy blocked-scan helper (fb): base implementation plus the blockedToSrc
// extension. Preserved verbatim for the legacy island; intentionally distinct
// from the new mlir::ScanLoweringHelper.
class ScanLoweringHelper {
public:
  explicit ScanLoweringHelper(triton::ScanOp op);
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

ScanLoweringHelper::ScanLoweringHelper(triton::ScanOp op) : scanOp(op) {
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

unsigned ScanLoweringHelper::getAxisNumElementsPerThread() {
  return getEncoding().getContigPerThread()[getAxis()];
}

unsigned ScanLoweringHelper::getNonAxisNumElementsPerThread() {
  auto contigPerThread = getEncoding().getContigPerThread();
  contigPerThread[getAxis()] = 1;
  return product<unsigned>(contigPerThread);
}

Region &ScanLoweringHelper::getCombineOp() { return scanOp.getCombineOp(); }

unsigned ScanLoweringHelper::getAxisNumThreadsPerWarpWithUniqueData() {
  return getEncoding().getThreadsPerWarp()[getAxis()];
}

unsigned ScanLoweringHelper::getNonAxisNumThreadsPerWarp() {
  auto nThreads = product(getEncoding().getThreadsPerWarp());
  return nThreads / getAxisNumThreadsPerWarpWithUniqueData();
}

// Return the flat numbers of threads computing independent scan results.
unsigned ScanLoweringHelper::getNonAxisNumThreadsPerCTA() {
  auto nWarps = product(getEncoding().getWarpsPerCTA());
  return (nWarps / getAxisNumWarpsWithUniqueData()) *
         getNonAxisNumThreadsPerWarp();
}

unsigned ScanLoweringHelper::getAxisNumWarpsWithUniqueData() {
  return getEncoding().getWarpsPerCTA()[getAxis()];
}

unsigned ScanLoweringHelper::getAxisNumBlocks() {
  auto contigPerThread = getEncoding().getContigPerThread();
  auto threadsPerWarp = getEncoding().getThreadsPerWarp();
  auto warpsPerCTA = getEncoding().getWarpsPerCTA();
  unsigned axis = getAxis();
  return ceil<unsigned>(
      getShape()[axis],
      (contigPerThread[axis] * threadsPerWarp[axis] * warpsPerCTA[axis]));
}

unsigned ScanLoweringHelper::getNonAxisNumBlocks() {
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

bool ScanLoweringHelper::isSupported() {
  // TODO: Support the following cases:
  // 1. Scan on non-blocking encodings
  if (!isa<BlockedEncodingAttr>(legacyEncoding) && blockedToSrc.empty())
    return false;
  // Partial results are only combined within each CTA.
  return getCTASplitNum(srcEncoding, srcShape)[getAxis()] == 1;
}

unsigned ScanLoweringHelper::getScratchSizeInElems() {
  unsigned numWarps = product(getEncoding().getWarpsPerCTA());
  unsigned numNonAxisElementsPerWarp =
      getNonAxisNumThreadsPerWarp() * getNonAxisNumElementsPerThread();
  unsigned numElements = numWarps * numNonAxisElementsPerWarp *
                         getAxisNumBlocks() * getNonAxisNumBlocks();
  return numElements;
}

unsigned ScanLoweringHelper::getScratchSizeInBytes() {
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

unsigned ScanLoweringHelper::getAxisElementStride() {
  auto order = getEncoding().getOrder();
  unsigned stride = 1;
  for (unsigned dim : order) {
    if (dim == getAxis())
      return stride;
    stride *= getEncoding().getContigPerThread()[dim];
  }
  llvm_unreachable("Axis not found in order");
}

unsigned ScanLoweringHelper::getAxisThreadStride() {
  auto encoding = getEncoding();
  auto ll = encoding.getLinearLayout();
  auto kThread = StringAttr::get(encoding.getContext(), "lane");
  auto outDims = llvm::to_vector(ll.getOutDimNames());
  uint64_t bases = getInputBasisMask(ll, kThread, {outDims[getAxis()]});
  return bases ? uint64_t{1} << llvm::countr_zero(bases) : 1;
}

unsigned ScanLoweringHelper::getAxisBlockStride() {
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

using ::mlir::LLVM::delinearize;
using ::mlir::LLVM::linearize;
using ::mlir::triton::gpu::getTotalElemsPerThread;
using ::mlir::triton::gpu::toLinearEncoding;

// apply combine region to acc and cur and accumulate it into acc
static SmallVector<Value> accumulate(ScanLoweringHelper &helper,
                                     ConversionPatternRewriter &rewriter,
                                     ValueRange acc, ValueRange cur,
                                     Value pred = {}) {
  auto loc = helper.getLoc();
  auto &combineOp = helper.getCombineOp();
  return applyCombineOp(loc, rewriter, combineOp, acc, cur, pred);
}

// Scan a contiguous elements within a thread and update `srcValues` in place.
static void
scanThreadContiguousElements(SmallVector<SmallVector<Value>> &srcValues,
                             ConversionPatternRewriter &rewriter,
                             ScanLoweringHelper &helper) {
  // Depending on layout contiguous elements along axis dim may not be
  // contiguous in srcValues. Keep track of what elements belong to the same
  // chunk of contiguous elements.
  unsigned scanElementsPerThreads = helper.getAxisNumElementsPerThread();
  unsigned numChunks = srcValues.size() / scanElementsPerThreads;
  unsigned stride = helper.getAxisElementStride();
  SmallVector<SmallVector<Value>> accs(numChunks);
  for (unsigned srcIndex = 0; srcIndex < srcValues.size(); srcIndex++) {
    // Change this into emitOffsetForLayout?
    unsigned accIndex = (srcIndex % stride) +
                        ((srcIndex / stride) / scanElementsPerThreads) * stride;

    accs[accIndex] =
        accumulate(helper, rewriter, accs[accIndex], srcValues[srcIndex]);
    srcValues[srcIndex] = accs[accIndex];
  }
}

// Apply a scan across threads of the warp for the last element of each
// contiguous group of elements.
static void warpScan(SmallVector<SmallVector<Value>> &srcValues,
                     ConversionPatternRewriter &rewriter,
                     const TargetInfoBase &targetInfo,
                     ScanLoweringHelper &helper, Value laneIdAxis) {
  Location loc = helper.getLoc();
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  unsigned scanElementsPerThreads = helper.getAxisNumElementsPerThread();
  unsigned elementStride = helper.getAxisElementStride();
  unsigned threadStride = helper.getAxisThreadStride();
  unsigned scanDim = helper.getAxisNumThreadsPerWarpWithUniqueData();
  for (unsigned srcIndex = 0; srcIndex < srcValues.size(); srcIndex++) {
    unsigned elementIdx = (srcIndex / elementStride) % scanElementsPerThreads;
    // Only consider the last element of each contiguous chunk of elements.
    if (elementIdx != scanElementsPerThreads - 1)
      continue;
    // Reduce within warps.
    SmallVector<Value> acc = srcValues[srcIndex];
    for (unsigned i = 1; i <= scanDim / 2; i <<= 1) {
      SmallVector<Value> shfl(acc.size());
      for (unsigned j = 0; j < acc.size(); ++j) {
        shfl[j] = targetInfo.shuffleUp(rewriter, loc, acc[j], i * threadStride).first;
      }
      Value mask = b.icmp_sge(laneIdAxis, b.i32_val(i));
      SmallVector<Value> tempAcc =
          accumulate(helper, rewriter, shfl, acc, mask);
      for (unsigned j = 0; j < acc.size(); ++j) {
        acc[j] = b.select(mask, tempAcc[j], acc[j]);
      }
    }
    srcValues[srcIndex] = std::move(acc);
  }
}

// For each set of contiguous elements within a thread we store the partial
// reduction into shared memory. Each parallel scan and each warp will store its
// own partial reductions. The shared memory is organized as follow:
//          -----------------------------------------------------------------
// chunk 0: | acc[0] warp 0 | acc[1] warp 0 | acc[0] warp 1 | acc[1] warp 1 |
// chunk 1: | acc[0] warp 0 | acc[1] warp 0 | acc[0] warp 1 | acc[1] warp 1 |
static void storeWarpAccumulator(SmallVector<SmallVector<Value>> &srcValues,
                                 ConversionPatternRewriter &rewriter,
                                 ScanLoweringHelper &helper, Value laneId,
                                 Value warpId, SmallVector<Value> smemBases,
                                 SmallVector<Type> smemTypes,
                                 Value parallelLaneId, Value isRepresentative,
                                 const TargetInfoBase &targetInfo,
                                 unsigned endElement, unsigned endLane) {
  Location loc = helper.getLoc();
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  unsigned scanElementsPerThreads = helper.getAxisNumElementsPerThread();
  unsigned numParallelLane = helper.getNonAxisNumThreadsPerCTA();
  unsigned axisNumWarps = helper.getAxisNumWarpsWithUniqueData();
  unsigned chunkId = 0;
  unsigned elementStride = helper.getAxisElementStride();

  for (unsigned srcIndex = 0; srcIndex < srcValues.size(); srcIndex++) {
    unsigned elementIdx = (srcIndex / elementStride) % scanElementsPerThreads;
    // Only consider the endpoint of each contiguous chunk of elements.
    if (elementIdx != endElement)
      continue;
    auto lastElement = srcValues[srcIndex];
    Value mask = b.icmp_eq(laneId, b.i32_val(endLane));
    mask = b.and_(mask, isRepresentative);
    Value index =
        b.add(parallelLaneId, b.mul(warpId, b.i32_val(numParallelLane)));
    index = b.add(index, b.i32_val(chunkId * numParallelLane * axisNumWarps));
    for (unsigned i = 0; i < lastElement.size(); ++i) {
      Value writePtr =
          b.gep(smemBases[i].getType(), smemTypes[i], smemBases[i], index);
      targetInfo.storeShared(rewriter, loc, writePtr, lastElement[i], mask);
    }
    chunkId++;
  }
}

// Read the partial reductions from shared memory from each chunk of contiguous
// elements for each warp and parallel scan. Then combine the partial reduction
// with the right elements. Within a given contiguous element chunk we update
// all the elements by accumulating the value from the last element of the
// reduced value from the previous lane.
static void AddPartialReduce(SmallVector<SmallVector<Value>> &srcValues,
                             ConversionPatternRewriter &rewriter,
                             const TargetInfoBase &targetInfo,
                             ScanLoweringHelper &helper,
                             ArrayRef<Value> smemBases,
                             ArrayRef<Type> smemTypes, Value warpId,
                             Value laneIdAxis, Value parallelLaneId) {
  Location loc = helper.getLoc();
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  unsigned numParallelLane = helper.getNonAxisNumThreadsPerCTA();
  unsigned scanElementsPerThreads = helper.getAxisNumElementsPerThread();
  unsigned parallelElementsPerThread = helper.getNonAxisNumElementsPerThread();
  unsigned elementStride = helper.getAxisElementStride();
  unsigned threadStride = helper.getAxisThreadStride();
  unsigned axisNumWarps = helper.getAxisNumWarpsWithUniqueData();
  Value maskNotFirstWarp = b.icmp_ne(warpId, b.i32_val(0));
  Value maskNotFirstLane = b.icmp_ne(laneIdAxis, b.i32_val(0));
  Value maskNotFirstThread = b.or_(maskNotFirstWarp, maskNotFirstLane);
  struct Accumulator {
    SmallVector<Value> acc;
    SmallVector<Value> maskedAcc;
  };
  unsigned numScanBlocks = helper.getAxisNumBlocks();
  unsigned numParallelBlocks = helper.getNonAxisNumBlocks();
  assert(numScanBlocks * numParallelBlocks * parallelElementsPerThread *
             scanElementsPerThreads ==
         srcValues.size());
  SmallVector<Accumulator> accumulators(numParallelBlocks *
                                        parallelElementsPerThread);
  unsigned chunkId = 0;
  unsigned blockStride = helper.getAxisBlockStride();
  for (unsigned srcIndex = 0; srcIndex < srcValues.size(); srcIndex++) {
    unsigned elementIdx = (srcIndex / elementStride) % scanElementsPerThreads;
    // Only consider the last element of each contiguous chunk of elements.
    if (elementIdx != scanElementsPerThreads - 1)
      continue;
    // Accumulate the partial reduction from shared memory. Decide which
    // accumulator to combine based on whether the elements belong to the same
    // dimension along axis.
    unsigned blockId = chunkId / parallelElementsPerThread;
    unsigned parallelBlockId =
        blockId % blockStride +
        ((blockId / blockStride) / numScanBlocks) * blockStride;
    unsigned accumulatorIndex = chunkId % parallelElementsPerThread +
                                parallelBlockId * parallelElementsPerThread;
    Accumulator &accumulator = accumulators[accumulatorIndex];
    unsigned axisBlockId = (blockId / blockStride) % numScanBlocks;
    for (unsigned i = 0; i < axisNumWarps; ++i) {
      Value index =
          b.add(parallelLaneId,
                b.i32_val(numParallelLane * (i + chunkId * axisNumWarps)));
      SmallVector<Value> partialReduce(helper.getNumOperands());
      for (unsigned j = 0; j < helper.getNumOperands(); ++j) {
        auto elemTy = smemTypes[j];
        Value ptr = b.gep(smemBases[j].getType(), elemTy, smemBases[j], index);
        partialReduce[j] =
            targetInfo.loadShared(rewriter, loc, ptr, elemTy, b.true_val());
      }

      if (accumulator.acc.size() == 0) {
        accumulator.acc = partialReduce;
        accumulator.maskedAcc = partialReduce;
        continue;
      }
      Value mask = b.icmp_sge(warpId, b.i32_val(i + 1));
      accumulator.acc =
          accumulate(helper, rewriter, accumulator.acc, partialReduce);
      for (unsigned j = 0; j < helper.getNumOperands(); ++j) {
        accumulator.maskedAcc[j] =
            b.select(mask, accumulator.acc[j], accumulator.maskedAcc[j]);
      }
    }

    Value pred = axisBlockId == 0 ? maskNotFirstWarp : Value{};
    auto temp = accumulate(helper, rewriter, accumulator.maskedAcc,
                           srcValues[srcIndex], pred);
    if (axisBlockId == 0) {
      // For the first warp and first chunk we don't have anything to
      // accumulate.
      auto val = srcValues[srcIndex];
      for (unsigned i = 0; i < helper.getNumOperands(); ++i) {
        temp[i] = b.select(maskNotFirstWarp, temp[i], val[i]);
      }
    }
    srcValues[srcIndex] = temp;
    // Update the rest of the contiguous elements.
    SmallVector<Value> lastElement(helper.getNumOperands());
    for (unsigned i = 0; i < helper.getNumOperands(); ++i) {
      auto elem = targetInfo.shuffleUp(rewriter, loc, temp[i], threadStride).first;
      lastElement[i] =
          b.select(maskNotFirstLane, elem, accumulator.maskedAcc[i]);
    }
    for (unsigned i = 1; i < scanElementsPerThreads; ++i) {
      pred = axisBlockId == 0 ? maskNotFirstThread : Value{};
      auto laneValue = srcValues[srcIndex - i * elementStride];
      laneValue = accumulate(helper, rewriter, lastElement, laneValue, pred);
      if (axisBlockId == 0) {
        // For the first warp and first chunk we don't have anything to
        // accumulate.
        for (unsigned j = 0; j < helper.getNumOperands(); ++j) {
          laneValue[j] = b.select(maskNotFirstThread, laneValue[j],
                                  srcValues[srcIndex - i * elementStride][j]);
        }
      }
      srcValues[srcIndex - i * elementStride] = std::move(laneValue);
    }
    // For the next chunk start back from the value containing the
    // accumulated value of all the warps.
    accumulator.maskedAcc = accumulator.acc;
    chunkId++;
  }
}

static void AddPartialReduceOneWarp(SmallVector<SmallVector<Value>> &srcValues,
                                    ConversionPatternRewriter &rewriter,
                                    const TargetInfoBase &targetInfo,
                                    ScanLoweringHelper &helper, Value warpId,
                                    Value laneIdAxis, Value laneIdLast) {
  Location loc = helper.getLoc();
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  unsigned scanElementsPerThreads = helper.getAxisNumElementsPerThread();
  unsigned parallelElementsPerThread = helper.getNonAxisNumElementsPerThread();
  unsigned elementStride = helper.getAxisElementStride();
  unsigned threadStride = helper.getAxisThreadStride();
  unsigned scanDim = helper.getAxisNumThreadsPerWarpWithUniqueData();
  Value maskFirstWarp = b.icmp_eq(warpId, b.i32_val(0));
  Value maskFirstLane = b.icmp_eq(laneIdAxis, b.i32_val(0));
  Value maskFirstThread = b.and_(maskFirstWarp, maskFirstLane);
  unsigned numScanBlocks = helper.getAxisNumBlocks();
  unsigned numParallelBlocks = helper.getNonAxisNumBlocks();
  assert(numScanBlocks * numParallelBlocks * parallelElementsPerThread *
             scanElementsPerThreads ==
         srcValues.size());
  SmallVector<SmallVector<Value>> accumulators(numParallelBlocks *
                                               parallelElementsPerThread);
  unsigned chunkId = 0;
  unsigned blockStride = helper.getAxisBlockStride();
  for (unsigned srcIndex = 0; srcIndex < srcValues.size(); srcIndex++) {
    unsigned elementIdx = (srcIndex / elementStride) % scanElementsPerThreads;
    // Only consider the last element of each contiguous chunk of elements.
    if (elementIdx != scanElementsPerThreads - 1)
      continue;
    unsigned blockId = chunkId / parallelElementsPerThread;
    unsigned parallelBlockId =
        blockId % blockStride +
        ((blockId / blockStride) / numScanBlocks) * blockStride;
    unsigned accumulatorIndex = chunkId % parallelElementsPerThread +
                                parallelBlockId * parallelElementsPerThread;
    auto &accumulator = accumulators[accumulatorIndex];
    unsigned axisBlockId = (blockId / blockStride) % numScanBlocks;
    if (axisBlockId == 0) // First chunk and first block
      accumulator = srcValues[srcIndex];
    else
      srcValues[srcIndex] =
          accumulate(helper, rewriter, accumulator, srcValues[srcIndex]);
    // Update the rest of the contiguous elements.
    auto lastElement = srcValues[srcIndex];
    if (scanDim > 1) {
      for (unsigned i = 0; i < helper.getNumOperands(); ++i) {
        lastElement[i] = targetInfo.shuffleUp(
            rewriter, loc, srcValues[srcIndex][i], threadStride).first;
        lastElement[i] =
            b.select(maskFirstLane, accumulator[i], lastElement[i]);
        if (numScanBlocks > 1)
          // Update accumulator with the value from the last lane.
          accumulator[i] = targetInfo.shuffleIdx(
              rewriter, loc, srcValues[srcIndex][i], laneIdLast);
      }
    } else if (numScanBlocks > 1) {
      // The rest of the chunk needs the total of the previous blocks, not the
      // value that already includes this chunk.
      lastElement = accumulator;
      accumulator = srcValues[srcIndex];
    }
    for (unsigned i = 1; i < scanElementsPerThreads; ++i) {
      auto laneValue = srcValues[srcIndex - i * elementStride];
      laneValue = accumulate(helper, rewriter, lastElement, laneValue);
      if (axisBlockId == 0) {
        for (unsigned j = 0; j < helper.getNumOperands(); ++j) {
          // For the first warp and first chunk we don't have anything to
          // accumulate.
          laneValue[j] = b.select(maskFirstThread,
                                  srcValues[srcIndex - i * elementStride][j],
                                  laneValue[j]);
        }
      }
      srcValues[srcIndex - i * elementStride] = std::move(laneValue);
    }
    // For the next chunk start back from the value containing the
    // accumulated value of all the warps.
    chunkId++;
  }
}

} // namespace legacy

// ===== Legacy island, part 2: inner_tree / NPOT blocked scan (fb) =====
// Self-contained in namespace legacy: the legacy ScanLoweringHelper above,
// the thread/warp free functions above, plus the struct below. The default
// path below never references these symbols.
namespace legacy {

using namespace mlir;
using namespace mlir::triton;

struct LegacyScanOpConversion
    : public ConvertOpToLLVMPattern<triton::ScanOp> {
public:
  explicit LegacyScanOpConversion(const LLVMTypeConverter &typeConverter,
                                  const TargetInfoBase &targetInfo,
                                  PatternBenefit benefit = 1)
      : ConvertOpToLLVMPattern<triton::ScanOp>(typeConverter, benefit),
        targetInfo(targetInfo) {}

  LogicalResult
  matchAndRewrite(triton::ScanOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (succeeded(emitFastScan(op, adaptor, rewriter, targetInfo)))
      return success();
    return failure();
  }

private:
  const TargetInfoBase &targetInfo;
  // Return the pointee type of the shared memory pointer for operand i.
  Type getElementType(triton::ScanOp op, int i) const {
    auto ty = op.getInputTypes()[i].getElementType();
    return getTypeConverter()->convertType(ty);
  }

  // Helper to compute the smem bases in both reductions and scans
  SmallVector<Value> getSmemBases(triton::ScanOp op, unsigned elems,
                                  ConversionPatternRewriter &rewriter,
                                  const TargetInfoBase &targetInfo) const {
    auto loc = op.getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    std::vector<unsigned> indices(op.getNumOperands());
    std::iota(indices.begin(), indices.end(), 0);
    std::sort(indices.begin(), indices.end(), [&](unsigned i, unsigned j) {
      return getIntOrFloatOrPtrBitWidth(op.getElementTypes()[i]) >
             getIntOrFloatOrPtrBitWidth(op.getElementTypes()[j]);
    });
    std::map<unsigned, Value> indexToBase;
    auto basePtr =
        LLVM::getSharedMemoryBase(loc, rewriter, targetInfo, op.getOperation());
    indexToBase[indices[0]] = basePtr;
    for (unsigned i = 1; i < op.getNumOperands(); ++i) {
      indexToBase[indices[i]] =
          b.gep(basePtr.getType(), getElementType(op, indices[i - 1]),
                indexToBase[indices[i - 1]], b.i32_val(elems));
    }
    SmallVector<Value> smemBases(op.getNumOperands());
    for (unsigned i = 0; i < op.getNumOperands(); ++i) {
      smemBases[i] = indexToBase[i];
    }
    return smemBases;
  }
  std::tuple<SmallVector<Value>, Value>
  getMultiDimLaneId(ConversionPatternRewriter &rewriter,
                    ScanLoweringHelper &helper, Value laneId) const;
  std::tuple<SmallVector<Value>, Value>
  getMultiDimWarpId(ConversionPatternRewriter &rewriter,
                    ScanLoweringHelper &helper, Value warpId) const;
  std::tuple<Value, Value, Value, Value>
  getDelinearizedIds(ConversionPatternRewriter &rewriter,
                     ScanLoweringHelper &helper, Value laneId,
                     Value warpId) const;
  LogicalResult emitFastScan(triton::ScanOp op, triton::ScanOpAdaptor adaptor,
                             ConversionPatternRewriter &rewriter,
                             const TargetInfoBase &targetInfo) const;
  LogicalResult emitInnerTreeScan(triton::ScanOp op,
                                  ConversionPatternRewriter &rewriter,
                                  ScanLoweringHelper &helper,
                                  SmallVector<SmallVector<Value>> &values,
                                  Value laneId, Value laneIdAxis,
                                  Value warpIdAxis, Value flatIdParallel,
                                  Value isRepresentative) const;
};

std::tuple<SmallVector<Value>, Value>
LegacyScanOpConversion::getMultiDimLaneId(ConversionPatternRewriter &rewriter,
                                          ScanLoweringHelper &helper,
                                          Value laneId) const {
  auto loc = helper.getLoc();
  auto srcEncoding = helper.getEncoding();
  auto kWarp = rewriter.getStringAttr("lane");
  return delinearize(rewriter, loc, srcEncoding, helper.getShape(), kWarp,
                     laneId);
}

std::tuple<SmallVector<Value>, Value>
LegacyScanOpConversion::getMultiDimWarpId(ConversionPatternRewriter &rewriter,
                                          ScanLoweringHelper &helper,
                                          Value warpId) const {
  auto loc = helper.getLoc();
  auto srcEncoding = helper.getEncoding();
  auto kWarp = rewriter.getStringAttr("warp");
  return delinearize(rewriter, loc, srcEncoding, helper.getShape(), kWarp,
                     warpId);
}

// Break up the threadId into lane and warp id along the scan dimension and
// compute a flat id for the parallel dimensions.
std::tuple<Value, Value, Value, Value>
LegacyScanOpConversion::getDelinearizedIds(ConversionPatternRewriter &rewriter,
                                           ScanLoweringHelper &helper,
                                           Value laneId,
                                           Value warpId) const {
  auto loc = helper.getLoc();
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  unsigned axis = helper.getAxis();
  auto srcEncoding = helper.getEncoding();

  auto threadsPerWarp = srcEncoding.getThreadsPerWarp();
  auto warpsPerCTA = srcEncoding.getWarpsPerCTA();
  auto [multiDimLaneId, isRepresentativeLane] =
      getMultiDimLaneId(rewriter, helper, laneId);
  auto [multiDimWarpId, isRepresentativeWarp] =
      getMultiDimWarpId(rewriter, helper, warpId);

  Value laneIdAxis = multiDimLaneId[axis];
  Value warpIdAxis = multiDimWarpId[axis];

  multiDimLaneId[axis] = b.i32_val(0);
  threadsPerWarp[axis] = 1;
  Value laneIdParallel = linearize(rewriter, loc, multiDimLaneId,
                                   threadsPerWarp, helper.getOrder());
  multiDimWarpId[axis] = b.i32_val(0);
  warpsPerCTA[axis] = 1;
  Value warpIdParallel =
      linearize(rewriter, loc, multiDimWarpId, warpsPerCTA, helper.getOrder());
  Value flatIdParallel = b.add(
      laneIdParallel,
      b.mul(warpIdParallel, b.i32_val(helper.getNonAxisNumThreadsPerWarp())));
  auto isRepresentative = b.and_(isRepresentativeLane, isRepresentativeWarp);
  return std::make_tuple(laneIdAxis, warpIdAxis, flatIdParallel,
                         isRepresentative);
}

SmallVector<SmallVector<Value>>
unpackInputs(Location loc, triton::ScanOp op, triton::ScanOpAdaptor adaptor,
             ConversionPatternRewriter &rewriter, unsigned nElems) {
  auto operands = adaptor.getOperands();
  SmallVector<SmallVector<Value>> srcValues(nElems);
  for (unsigned i = 0; i < op.getNumOperands(); ++i) {
    auto values = unpackUniqueTensorElements(loc, operands[i], rewriter);

    assert(values.size() == srcValues.size());
    for (unsigned j = 0; j < srcValues.size(); ++j) {
      srcValues[j].push_back(values[j]);
    }
  }
  return srcValues;
}

// Flip the srcValues. Both reverses the chunks and reverses the lanes.
// Lane reversal is done with a single butterfly shuffle: for power-of-two
// warp sizes, `lane ^ (iWarpSize - 1)` equals `(iWarpSize - 1) - lane`.
SmallVector<SmallVector<Value>>
flipSrcValues(Location loc, triton::ScanOp op,
              ConversionPatternRewriter &rewriter,
              const TargetInfoBase &targetInfo,
              SmallVector<SmallVector<Value>> srcValues, int iWarpSize) {
  SmallVector<SmallVector<Value>> values(srcValues.size());
  for (int i = 0; i < srcValues.size(); ++i) {
    int revIndex = srcValues.size() - i - 1;
    for (unsigned j = 0; j < op.getNumOperands(); ++j) {
      srcValues[revIndex][j] = targetInfo.shuffleXor(
          rewriter, loc, srcValues[revIndex][j], iWarpSize - 1);
      values[i].push_back(srcValues[revIndex][j]);
    }
  }
  return values;
}

LogicalResult LegacyScanOpConversion::emitInnerTreeScan(
    triton::ScanOp op, ConversionPatternRewriter &rewriter,
    ScanLoweringHelper &helper, SmallVector<SmallVector<Value>> &values,
    Value laneId, Value laneIdAxis, Value warpIdAxis, Value flatIdParallel,
    Value isRepresentative) const {
  auto loc = op.getLoc();
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  auto type = op.getInputTypes().front();
  unsigned axis = op.getAxis();
  if (triton::gpu::getCTASplitNum(type.getEncoding(), type.getShape())[axis] > 1)
    return op.emitError(
        "inner_tree scan does not support splitting the scan axis across CTAs");

  // The helper removes broadcast registers, matching unpackInputs. Shape and
  // element type stay unchanged; the original encoding may contain duplicates.
  auto encoding = helper.getEncoding();
  auto uniqueType =
      RankedTensorType::get(type.getShape(), type.getElementType(), encoding);
  auto offsets = emitOffsetForLayout(encoding, uniqueType);
  assert(offsets.size() == values.size() &&
         "scan register offsets must match the unpacked inputs");
  std::map<SmallVector<unsigned>, unsigned> registers;
  for (unsigned i = 0; i < offsets.size(); ++i)
    registers[offsets[i]] = i;

  unsigned elements = helper.getAxisNumElementsPerThread();
  unsigned lanes = helper.getAxisNumThreadsPerWarpWithUniqueData();
  unsigned warps = helper.getAxisNumWarpsWithUniqueData();
  unsigned warpSpan = elements * lanes;
  unsigned blockSpan = warpSpan * warps;
  unsigned elementStride = helper.getAxisElementStride();
  unsigned parallelLanes = helper.getNonAxisNumThreadsPerCTA();
  // Reverse scans keep values in their original slots, but read subtree totals
  // from the first register/lane/warp and reverse the subtree predicates below.
  bool reverse = op.getReverse();
  unsigned endElement = reverse ? 0 : elements - 1;
  unsigned endLane = reverse ? 0 : lanes - 1;
  unsigned endWarp = reverse ? 0 : warps - 1;
  auto laneCoords = std::get<0>(getMultiDimLaneId(rewriter, helper, laneId));
  auto kLane = rewriter.getStringAttr("lane");
  bool cacheWarpTotals = warps > 1 && lanes >= warps;
  SmallVector<SmallVector<Value>> warpTotals(values.size());

  SmallVector<Value> smemBases;
  SmallVector<Type> smemTypes;
  if (warps > 1) {
    smemBases =
        getSmemBases(op, helper.getScratchSizeInElems(), rewriter, targetInfo);
    for (unsigned i = 0; i < op.getNumOperands(); ++i)
      smemTypes.push_back(getElementType(op, i));
  }

  // Sklansky scan: at each logical tree level, combine the left subtree's
  // total with every prefix of the right subtree. Physical ownership only
  // determines how we fetch that total, never the arithmetic grouping.
  for (unsigned span = 1; span < type.getShape()[axis]; span *= 2) {
    bool crossWarp = span >= warpSpan && warps > 1;
    if (crossWarp && (!cacheWarpTotals || span == warpSpan)) {
      storeWarpAccumulator(values, rewriter, helper, laneIdAxis, warpIdAxis,
                           smemBases, smemTypes, flatIdParallel,
                           isRepresentative, targetInfo, endElement, endLane);
      b.barrier(triton::gpu::AddrSpace::Local);
      if (cacheWarpTotals) {
        // Replicate warp totals within the CTA once. Subsequent tree
        // levels communicate through lanes instead of reusing shared memory.
        for (unsigned i = 0; i < values.size(); ++i) {
          unsigned first = i - (i / elementStride % elements) * elementStride;
          if (i != first) {
            warpTotals[i] = warpTotals[first];
            continue;
          }
          unsigned chunk = i / (elements * elementStride) * elementStride +
                           i % elementStride;
          Value sourceWarp = b.and_(laneIdAxis, b.i32_val(warps - 1));
          Value index = b.add(flatIdParallel,
                              b.mul(b.add(sourceWarp, b.i32_val(chunk * warps)),
                                    b.i32_val(parallelLanes)));
          for (unsigned j = 0; j < op.getNumOperands(); ++j) {
            Value ptr = b.gep(smemBases[j].getType(), smemTypes[j],
                              smemBases[j], index);
            warpTotals[i].push_back(targetInfo.loadShared(
                rewriter, loc, ptr, smemTypes[j], b.true_val()));
          }
        }
      }
    }
    auto next = values;
    SmallVector<SmallVector<Value>> subtreeTotals(values.size());
    SmallVector<std::optional<unsigned>> sourceRegisters(values.size());
    for (unsigned i = 0; i < values.size(); ++i) {
      auto sourceOffset = offsets[i];
      unsigned offset = sourceOffset[axis];
      Value pred;
      Value sourceLane = b.i32_val(endLane);
      Value sourceWarp = b.i32_val(endWarp);
      if (span < elements || span >= blockSpan) {
        if (bool(offset & span) == reverse)
          continue;
        sourceOffset[axis] =
            (offset & ~(2 * span - 1)) + (reverse ? span : span - 1);
        if (span >= blockSpan)
          sourceOffset[axis] =
              (sourceOffset[axis] & ~(blockSpan - 1)) + endElement;
      } else {
        sourceOffset[axis] = (offset & ~(elements - 1)) + endElement;
        bool inWarp = span < warpSpan;
        unsigned bit = span / (inWarp ? elements : warpSpan);
        Value id = inWarp ? laneIdAxis : warpIdAxis;
        Value selected = b.and_(id, b.i32_val(bit));
        pred = reverse ? b.icmp_eq(selected, b.i32_val(0))
                       : b.icmp_ne(selected, b.i32_val(0));
        Value source = b.add(b.and_(id, b.i32_val(~(2 * bit - 1))),
                             b.i32_val(reverse ? bit : bit - 1));
        if (inWarp)
          sourceLane = source;
        else
          sourceWarp = source;
      }

      auto it = registers.find(sourceOffset);
      if (it == registers.end())
        return op.emitError("unsupported register layout for inner_tree scan");
      unsigned sourceReg = it->second;
      sourceRegisters[i] = sourceReg;
      SmallVector<Value> left = values[sourceReg];
      if (!subtreeTotals[sourceReg].empty()) {
        left = subtreeTotals[sourceReg];
      } else if (crossWarp && cacheWarpTotals) {
        left = warpTotals[sourceReg];
        if (span < blockSpan) {
          laneCoords[axis] = sourceWarp;
          Value sourceId =
              linearize(rewriter, loc, laneCoords, encoding, kLane);
          for (Value &value : left)
            value = targetInfo.shuffleIdx(rewriter, loc, value, sourceId);
        }
      } else if (crossWarp) {
        unsigned chunk =
            sourceReg / (elements * elementStride) * elementStride +
            sourceReg % elementStride;
        Value index = b.add(flatIdParallel,
                            b.mul(b.add(sourceWarp, b.i32_val(chunk * warps)),
                                  b.i32_val(parallelLanes)));
        for (unsigned j = 0; j < left.size(); ++j) {
          Value ptr =
              b.gep(smemBases[j].getType(), smemTypes[j], smemBases[j], index);
          left[j] = targetInfo.loadShared(rewriter, loc, ptr, smemTypes[j],
                                          b.true_val());
        }
      } else if (span >= elements) {
        laneCoords[axis] = sourceLane;
        Value sourceId = linearize(rewriter, loc, laneCoords, encoding, kLane);
        for (Value &value : left)
          value = targetInfo.shuffleIdx(rewriter, loc, value, sourceId);
      }
      subtreeTotals[sourceReg] = left;
      next[i] = accumulate(helper, rewriter, left, values[i], pred);
      if (pred)
        for (unsigned j = 0; j < next[i].size(); ++j)
          next[i][j] = b.select(pred, next[i][j], values[i][j]);
    }
    // All readers must finish before the next level reuses the scratch space.
    if (crossWarp && !cacheWarpTotals)
      b.barrier(triton::gpu::AddrSpace::Local);
    if (crossWarp && cacheWarpTotals && span * 2 < type.getShape()[axis]) {
      auto nextTotals = warpTotals;
      for (unsigned i = 0; i < values.size(); ++i) {
        unsigned first = i - (i / elementStride % elements) * elementStride;
        if (i != first) {
          nextTotals[i] = nextTotals[first];
          continue;
        }
        if (span < blockSpan) {
          unsigned bit = span / warpSpan;
          Value selected = b.and_(laneIdAxis, b.i32_val(bit));
          Value isLeft = reverse ? b.icmp_ne(selected, b.i32_val(0))
                                 : b.icmp_eq(selected, b.i32_val(0));
          auto left = warpTotals[i], right = warpTotals[i];
          for (unsigned j = 0; j < left.size(); ++j) {
            Value partner =
                targetInfo.shuffleXor(rewriter, loc, warpTotals[i][j],
                                      bit * helper.getAxisThreadStride());
            left[j] = b.select(isLeft, warpTotals[i][j], partner);
            right[j] = b.select(isLeft, partner, warpTotals[i][j]);
          }
          nextTotals[i] = accumulate(helper, rewriter, left, right);
        } else if (auto sourceReg = sourceRegisters[i]) {
          nextTotals[i] = accumulate(helper, rewriter, warpTotals[*sourceReg],
                                     warpTotals[i]);
        }
      }
      warpTotals = std::move(nextTotals);
    }
    values = std::move(next);
  }
  return success();
}

// Lowering using warp shuffle operations to do warp level scan.
LogicalResult
LegacyScanOpConversion::emitFastScan(triton::ScanOp op,
                                     triton::ScanOpAdaptor adaptor,
                                     ConversionPatternRewriter &rewriter,
                                     const TargetInfoBase &targetInfo) const {
  ScanLoweringHelper helper(op);
  auto loc = helper.getLoc();
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  if (!helper.isSupported())
    return op.emitError("TODO: unsupported scan layout");

  Value threadId = getThreadId(rewriter, loc);
  auto mod = op->getParentOfType<ModuleOp>();
  unsigned iWarpSize = triton::gpu::TritonGPUDialect::getThreadsPerWarp(mod);
  Value warpSize = b.i32_val(iWarpSize);
  Value warpId = b.udiv(threadId, warpSize);
  Value laneId = b.urem(threadId, warpSize);

  auto [laneIdAxis, warpIdAxis, flatIdParallel, isRepresentative] =
      getDelinearizedIds(rewriter, helper, laneId, warpId);
  auto axisNumWarps = helper.getAxisNumWarpsWithUniqueData();
  unsigned nElems = triton::gpu::getUniqueElemsPerThread(
      cast<RankedTensorType>(op.getOperands()[0].getType()));
  auto srcValues = unpackInputs(loc, op, adaptor, rewriter, nElems);
  ArrayRef<unsigned> blockedToSrc = helper.getBlockedToSrc();
  if (!blockedToSrc.empty())
    srcValues = llvm::map_to_vector(
        blockedToSrc, [&](unsigned src) { return srcValues[src]; });

  auto ordering = op.getReductionOrderingAttr();
  bool innerTree = ordering && ordering.getValue() == "inner_tree";
  if (innerTree) {
    if (failed(emitInnerTreeScan(op, rewriter, helper, srcValues, laneId,
                                 laneIdAxis, warpIdAxis, flatIdParallel,
                                 isRepresentative)))
      return failure();
  } else {
    // For the reverse option we apply flip(scan(flip()) in
    // order to avoid having a separate code path in the reverse direction.
    // We do this by 1) reversing chunks, 2) reversing lanes, 3) reversing
    // warp ids and then undoing this below.
    // (Note: Tried pretty hard to get shflDownSync to work but I ended up
    // having to add a lot of the complex cross warp code (if rev switch
    // first/last etc). Reverse first seems more maintainable.)
    if (op.getReverse()) {
      warpIdAxis = b.sub(b.i32_val(axisNumWarps - 1), warpIdAxis);
      srcValues =
          flipSrcValues(loc, op, rewriter, targetInfo, srcValues, iWarpSize);
    }

    // Scan contiguous elements in a thread and update `srcValues`.
    scanThreadContiguousElements(srcValues, rewriter, helper);
    // Apply warp level scan to the last element of each chunk of contiguous
    // elements.
    warpScan(srcValues, rewriter, targetInfo, helper, laneIdAxis);

    if (axisNumWarps > 1) {
      // Slow path for the case where there are multiple warps with unique data
      // on the axis.
      auto elems = helper.getScratchSizeInElems();
      SmallVector<Value> smemBases =
          getSmemBases(op, elems, rewriter, targetInfo);
      SmallVector<Type> smemTypes(op.getNumOperands());
      for (unsigned i = 0; i < op.getNumOperands(); ++i) {
        smemTypes[i] = getElementType(op, i);
      }

      // Store the partial reducing for each warp into shared memory.
      storeWarpAccumulator(srcValues, rewriter, helper, laneIdAxis, warpIdAxis,
                           smemBases, smemTypes, flatIdParallel,
                           isRepresentative, targetInfo,
                           helper.getAxisNumElementsPerThread() - 1,
                           helper.getAxisNumThreadsPerWarpWithUniqueData() - 1);
      b.barrier(triton::gpu::AddrSpace::Local);
      // Read back the partial reduction of each warp and accumulate them based
      // on warpId. Then update each chunk of contiguous elements by adding the
      // accumulated value from the previous lane.
      AddPartialReduce(srcValues, rewriter, targetInfo, helper, smemBases,
                       smemTypes, warpIdAxis, laneIdAxis, flatIdParallel);
    } else if (srcValues.size() > 1) {
      // Fast path for the case where there is only one warp with unique data on
      // the axis.
      unsigned scanDim = helper.getAxisNumThreadsPerWarpWithUniqueData();
      auto multiDimLaneId =
          std::get<0>(getMultiDimLaneId(rewriter, helper, laneId));
      multiDimLaneId[helper.getAxis()] = b.i32_val(scanDim - 1);
      auto linearEncoding = helper.getEncoding();
      auto kLane = StringAttr::get(rewriter.getContext(), "lane");
      Value laneIdLast =
          linearize(rewriter, loc, multiDimLaneId, linearEncoding, kLane);
      AddPartialReduceOneWarp(srcValues, rewriter, targetInfo, helper,
                              warpIdAxis, laneIdAxis, laneIdLast);
    } // else axisNumWarps == 1 and srcValues.size() == 1, nothing to do.
  }

  auto transpose = [](const SmallVector<SmallVector<Value>> &v) {
    assert(v.size() > 0 && v[0].size() > 0);
    auto ret = SmallVector<SmallVector<Value>>(v[0].size(),
                                               SmallVector<Value>(v.size()));
    for (int i = 0; i < v.size(); ++i) {
      for (int j = 0; j < v[0].size(); ++j) {
        ret[j][i] = v[i][j];
      }
    }
    return ret;
  };

  SmallVector<Value> results(op.getNumOperands());
  // Inner-tree scans already handle reverse in the source coordinates and
  // produce results in the original index order, so they need no final flip.
  if (op.getReverse() && !innerTree) {
    srcValues =
        flipSrcValues(loc, op, rewriter, targetInfo, srcValues, iWarpSize);
  }

  if (!blockedToSrc.empty()) {
    SmallVector<SmallVector<Value>> srcOrder(srcValues.size());
    for (auto [blocked, src] : llvm::enumerate(blockedToSrc))
      srcOrder[src] = srcValues[blocked];
    srcValues = std::move(srcOrder);
  }
  auto valuesTransposed = transpose(srcValues);
  for (unsigned i = 0; i < op.getNumOperands(); ++i) {
    results[i] =
        packUniqueTensorElements(loc, getTypeConverter(), valuesTransposed[i],
                                 rewriter, op.getResult()[i].getType());
  }
  rewriter.replaceOp(op, results);
  return success();
}

} // namespace legacy

namespace {
struct ScanOpConversion : public ConvertOpToLLVMPattern<triton::ScanOp> {
  // Values are indexed by register, then by combiner operand.
  using ScanValues = SmallVector<SmallVector<Value>>;

  struct ScanCarry {
    SmallVector<Value> values;
    Value pred;
  };

  ScanOpConversion(LLVMTypeConverter &typeConverter,
                   const TargetInfoBase &targetInfo, PatternBenefit benefit)
      : ConvertOpToLLVMPattern<triton::ScanOp>(typeConverter, benefit),
        targetInfo(targetInfo) {}

  LogicalResult
  matchAndRewrite(triton::ScanOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    // LEGACY ISLAND gate (deliberate conservative choice): inner_tree scans
    // and non-power-of-2 output dims keep fb's exact blocked-scan behavior.
    // The default path below uses the generalized linear-layout lowering
    // as-is, without the legacy blockedToSrc gather/scatter.
    {
      bool useLegacy = false;
      if (auto ordering = op.getReductionOrderingAttr())
        useLegacy = ordering.getValue() == "inner_tree";
      if (!useLegacy) {
        if (auto resultTy =
                dyn_cast<RankedTensorType>(op.getResult()[0].getType()))
          useLegacy =
              triton::gpu::toLinearLayout(resultTy).hasNonPow2OutDim();
      }
      if (useLegacy) {
        legacy::LegacyScanOpConversion legacyCvt(*getTypeConverter(),
                                                 targetInfo);
        return legacyCvt.matchAndRewrite(op, adaptor, rewriter);
      }
    }

    ScanLoweringHelper helper(op);
    if (!helper.isSupported())
      return op.emitError("scan axis distributed across CTAs is not supported");

    auto loc = op.getLoc();
    ScanValues values;
    for (Value operand : adaptor.getOperands()) {
      auto unpacked = unpackUniqueTensorElements(loc, operand, rewriter);
      values.resize(unpacked.size());
      for (unsigned r = 0; r < unpacked.size(); ++r)
        values[r].push_back(unpacked[r]);
    }

    auto b = TritonLLVMOpBuilder(loc, rewriter);
    Value threadId = getThreadId(rewriter, loc);
    unsigned warpSize = triton::gpu::TritonGPUDialect::getThreadsPerWarp(
        op->getParentOfType<ModuleOp>());
    Value laneId = b.urem(threadId, b.i32_val(warpSize));
    Value warpId = b.udiv(threadId, b.i32_val(warpSize));

    scanWithinCTA(op, helper, values, laneId, warpId, rewriter);

    SmallVector<Value> results;
    for (unsigned i = 0; i < op.getNumOperands(); ++i) {
      SmallVector<Value> unpacked;
      for (const auto &row : values)
        unpacked.push_back(row[i]);
      results.push_back(packUniqueTensorElements(loc, getTypeConverter(),
                                                 unpacked, rewriter,
                                                 op.getResult()[i].getType()));
    }
    rewriter.replaceOp(op, results);
    return success();
  }

private:
  void scanWithinCTA(triton::ScanOp op, const ScanLoweringHelper &helper,
                     ScanValues &values, Value laneId, Value warpId,
                     ConversionPatternRewriter &rewriter) const {
    permuteRegisters(values, helper.getRegisterOrder());
    scanWithinThreads(op, values, helper.getThreadSegmentSize(), rewriter);
    ScanValues intraWarpTotals;
    SmallVector<ScanCarry> interWarpCarries;
    if (helper.getIntraWarpTotalsLayout())
      intraWarpTotals = scanWithinWarps(op, helper, values, laneId, rewriter);
    if (helper.getInterWarpTotalsLayout())
      interWarpCarries = scanAcrossWarps(
          op, helper, intraWarpTotals.empty() ? values : intraWarpTotals,
          laneId, warpId, rewriter);
    applyScanCarries(op, helper, values, intraWarpTotals, interWarpCarries,
                     laneId, warpId, rewriter);
    permuteRegisters(values, helper.getRegisterOrder().inverse());
  }

  static ScanValues transposeValues(const ScanValues &values) {
    ScanValues result(values.front().size());
    for (const auto &row : values)
      for (auto [i, value] : llvm::enumerate(row))
        result[i].push_back(value);
    return result;
  }

  static ScanValues extractSegmentTotals(const ScanValues &values,
                                         unsigned numRegs, bool reverse) {
    ScanValues totals;
    for (unsigned base = 0; base < values.size(); base += numRegs)
      totals.push_back(values[base + (reverse ? 0 : numRegs - 1)]);
    return totals;
  }

  std::pair<SmallVector<Value>, Value>
  shuffleValues(Location loc, SmallVector<Value> values, Value lane,
                ConversionPatternRewriter &rewriter,
                std::optional<int> shuffleDistance) const {
    Value sourceInBounds;
    for (auto [index, value] : llvm::enumerate(values)) {
      if (shuffleDistance) {
        auto [shuffled, inBounds] =
            *shuffleDistance > 0
                ? targetInfo.shuffleUp(rewriter, loc, value, *shuffleDistance)
                : targetInfo.shuffleDown(rewriter, loc, value,
                                         -*shuffleDistance);
        value = shuffled;
        // All tuple members read the same source lane.
        if (index == 0)
          sourceInBounds = inBounds;
      } else {
        value = targetInfo.shuffleIdx(rewriter, loc, value, lane);
      }
    }
    return {std::move(values), sourceInBounds};
  }

  static Value shiftWithinSegment(TritonLLVMOpBuilder &b, Value index,
                                  int distance, unsigned segmentsPerScan,
                                  unsigned numSegments) {
    unsigned mask = segmentsPerScan - 1;
    Value shifted = b.and_(b.sub(index, b.i32_val(distance)), b.i32_val(mask));
    if (segmentsPerScan == numSegments)
      return shifted;
    return b.or_(b.and_(index, b.i32_val(~mask)), shifted);
  }

  // Reindex SSA values without emitting data movement.
  void permuteRegisters(ScanValues &values, const ColumnAction &order) const {
    if (order.isIdentity())
      return;
    auto operands = transposeValues(values);
    for (auto &operand : operands)
      operand = order.apply(operand);
    values = transposeValues(operands);
  }

  void convertScanValues(triton::ScanOp op, ScanValues &values,
                         const LinearLayout &src, const LinearLayout &dst,
                         ConversionPatternRewriter &rewriter,
                         bool forceWarpShuffle = true,
                         Value storePred = {}) const {
    if (src == dst)
      return;
    auto operands = convertLayoutValues(
        op.getLoc(), rewriter, op, src, dst, transposeValues(values),
        getTypeConverter(), targetInfo, forceWarpShuffle, storePred);
    values = transposeValues(operands);
  }

  void scanWithinThreads(triton::ScanOp op, ScanValues &values,
                         unsigned numRegs,
                         ConversionPatternRewriter &rewriter) const {
    auto loc = op.getLoc();
    bool reverse = op.getReverse();
    for (unsigned base = 0; base < values.size(); base += numRegs)
      for (unsigned i = 1; i < numRegs; ++i) {
        unsigned r = base + (reverse ? numRegs - 1 - i : i);
        unsigned prev = reverse ? r + 1 : r - 1;
        values[r] = applyCombineOp(loc, rewriter, op.getCombineOp(),
                                   values[prev], values[r]);
      }
  }

  void scanLaneTotals(triton::ScanOp op, ScanValues &values,
                      const LinearLayout &layout, unsigned numRegs,
                      unsigned numSegments, Value laneId,
                      ConversionPatternRewriter &rewriter) const {
    unsigned numLanes = numSegments / numRegs;
    if (numLanes == 1)
      return;
    auto loc = op.getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    auto kLane = StringAttr::get(op.getContext(), "lane");
    auto kReg = StringAttr::get(op.getContext(), "register");
    unsigned axis = op.getAxis();
    bool reverse = op.getReverse();
    auto dims = llvm::to_vector(layout.getOutDimNames());
    auto laneLayout = layout.sublayout({kLane}, dims);
    auto inverseLayout = layout.pseudoinvert().sublayout(dims, {kReg, kLane});
    auto coords =
        applyLinearLayout(loc, rewriter, laneLayout, {{kLane, laneId}});
    Value index = coords[axis].second;
    unsigned axisSize = layout.getOutDimSize(dims[axis]);
    Value segmentIndex = index;
    if (numSegments != axisSize)
      segmentIndex = b.and_(index, b.i32_val(numSegments - 1));

    unsigned warpSize = layout.getInDimSize(kLane);
    auto shuffleBoundsMatch = [&](unsigned distance, unsigned laneDistance) {
      // getShuffleDistance checks that this round's segment bits are
      // consecutive and ordered. Matching scan and shuffle bounds also requires
      // them to reach the highest lane bit. Example, first round (high to low;
      // i = independent scan, s = segment): sissi fails the distance check,
      // isssi fails only the bounds check, and sssii passes both.
      return numSegments / distance == warpSize / laneDistance;
    };
    // Depending on the interval, we may be able to use shuffleUp, shuffleDown,
    // or shuffleIdx. The former two are more efficient, but only work when the
    // distance is a power of 2. The latter is more general, but requires a lane
    // index to be computed and passed in.
    SmallVector<std::tuple<Value, Value, std::optional<int>>> rounds;
    for (unsigned offset = 1; offset < numLanes; offset *= 2) {
      int distance = offset * numRegs;
      auto shuffleDistance =
          getShuffleDistance(layout, inverseLayout, axis, numSegments,
                             reverse ? -distance : distance);
      Value lane;
      if (!shuffleDistance) {
        auto source = coords;
        source[axis].second = shiftWithinSegment(
            b, index, reverse ? -distance : distance, numSegments, axisSize);
        lane = applyLinearLayout(loc, rewriter, inverseLayout, source)
                   .back()
                   .second;
      }
      Value logicalBounds;
      if (!shuffleDistance ||
          !shuffleBoundsMatch(distance, std::abs(*shuffleDistance)))
        logicalBounds = reverse ? b.icmp_ult(segmentIndex,
                                             b.i32_val(numSegments - distance))
                                : b.icmp_uge(segmentIndex, b.i32_val(distance));
      rounds.emplace_back(lane, logicalBounds, shuffleDistance);
    }
    for (unsigned base = 0; base < values.size(); base += numRegs) {
      unsigned last = base + (reverse ? 0 : numRegs - 1);
      for (auto [lane, logicalBounds, shuffleDistance] : rounds) {
        auto [incoming, sourceInBounds] =
            shuffleValues(loc, values[last], lane, rewriter, shuffleDistance);
        Value pred = logicalBounds ? logicalBounds : sourceInBounds;
        for (unsigned r = base; r < base + numRegs; ++r)
          values[r] =
              combineWithPrefix(op, incoming, values[r], rewriter, pred);
      }
    }
  }

  ScanValues scanWithinWarps(triton::ScanOp op,
                             const ScanLoweringHelper &helper,
                             const ScanValues &values, Value laneId,
                             ConversionPatternRewriter &rewriter) const {
    const auto &intraWarpTotalsLayout = *helper.getIntraWarpTotalsLayout();
    const auto &scanLayout = *helper.getIntraWarpScanLayout();
    unsigned segmentRegs = helper.getThreadSegmentSize();
    unsigned numSegments = helper.getWarpSegmentSize() / segmentRegs;
    bool reverse = op.getReverse();

    auto totals = extractSegmentTotals(values, segmentRegs, reverse);
    convertScanValues(op, totals, intraWarpTotalsLayout, scanLayout, rewriter);

    auto kReg = StringAttr::get(op.getContext(), "register");
    auto axis =
        StringAttr::get(op.getContext(), "dim" + std::to_string(op.getAxis()));
    unsigned numRegs =
        scanLayout.sublayout({kReg}, {axis}).getNumConsecutiveInOut();
    scanWithinThreads(op, totals, numRegs, rewriter);
    scanLaneTotals(op, totals, scanLayout, numRegs, numSegments, laneId,
                   rewriter);
    return totals;
  }

  SmallVector<ScanCarry>
  scanAcrossWarps(triton::ScanOp op, const ScanLoweringHelper &helper,
                  ScanValues &values, Value laneId, Value warpId,
                  ConversionPatternRewriter &rewriter) const {
    auto loc = op.getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    auto *ctx = op.getContext();
    auto kLane = StringAttr::get(ctx, "lane");
    const auto &sourceLayout = helper.getIntraWarpScanLayout()
                                   ? *helper.getIntraWarpScanLayout()
                                   : helper.getPermutedLayout();
    unsigned valuesPerSegment = helper.getWarpSegmentSize();
    // Count source values per warp-local segment: thread-local totals when
    // available, otherwise original elements.
    if (helper.getIntraWarpScanLayout())
      valuesPerSegment /= helper.getThreadSegmentSize();
    const auto &interWarpTotalsLayout = *helper.getInterWarpTotalsLayout();
    const auto &totalsLayout = *helper.getInterWarpScanLayout();
    bool reverse = op.getReverse();
    auto kReg = StringAttr::get(ctx, "register");
    unsigned segmentRegs = sourceLayout.getInDimSize(kReg) /
                           interWarpTotalsLayout.getInDimSize(kReg);
    auto axis = StringAttr::get(ctx, "dim" + std::to_string(op.getAxis()));
    unsigned segmentLaneMask = getInputBasisMask(
        sourceLayout.resizeOutDim(axis, valuesPerSegment), kLane, {axis});

    // Select the lanes holding complete totals for the shared-memory stores.
    // Zero lane bases still describe the common address of each segment.
    auto totals = extractSegmentTotals(values, segmentRegs, reverse);
    Value storePred;
    if (segmentLaneMask)
      storePred = b.icmp_eq(b.and_(laneId, b.i32_val(segmentLaneMask)),
                            b.i32_val(reverse ? 0 : segmentLaneMask));
    // 1. Register efficient path: Load totals incrementally and accumulate
    // within each thread with a short register lifetime
    if (helper.getInterWarpScanType() ==
        ScanLoweringHelper::InterWarpScanType::Grouped) {
      scanInterWarpGroups(op, helper, totals, values, laneId, warpId, rewriter);
      return {};
    }
    // 2. General path: Load totals in each warp at once and perform intra-warp
    // scan, then compute carries of each warp through shuffles. It enjoys fewer
    // arith instructions and more parallelism.
    convertScanValues(op, totals, interWarpTotalsLayout, totalsLayout, rewriter,
                      /*forceWarpShuffle=*/false, storePred);

    ScanLoweringHelper totalsHelper(totalsLayout, op.getAxis());
    scanWithinCTA(op, totalsHelper, totals, laneId, warpId, rewriter);
    return getSegmentCarries(op, totals, interWarpTotalsLayout, totalsLayout,
                             interWarpTotalsLayout.getOutDimSize(axis), laneId,
                             warpId, rewriter);
  }

  // The general conversion materializes the replicated totals in registers.
  // For long, wide tuples this can keep many registers live at once. Grouped
  // traversal loads one group at a time and maintains a running prefix and
  // the carries.
  void scanInterWarpGroups(triton::ScanOp op, const ScanLoweringHelper &helper,
                           const ScanValues &totals, ScanValues &values,
                           Value laneId, Value warpId,
                           ConversionPatternRewriter &rewriter) const {
    auto loc = op.getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    auto *ctx = op.getContext();
    auto kReg = StringAttr::get(ctx, "register");
    auto kLane = StringAttr::get(ctx, "lane");
    auto kWarp = StringAttr::get(ctx, "warp");
    auto kBlock = StringAttr::get(ctx, "block");
    auto axis = StringAttr::get(ctx, "dim" + std::to_string(op.getAxis()));
    const auto &source = *helper.getInterWarpTotalsLayout();
    auto scan = *helper.getInterWarpScanLayout();
    unsigned numTotals = scan.getOutDimSize(axis);
    bool reverse = op.getReverse();

    // Factor the contiguous scan axis out of the register layout. The
    // quotient maps each independent scan to its shared-memory base.
    // e.g., R = [[0, 1], [0, 2], [0, 4], [32, 0]] -> R = [[32, 0]]
    auto scanAxis = LinearLayout::identity1D(numTotals, kReg, axis);
    scan = regPermForDivide(scan, scanAxis, /*left=*/true)->apply(scan);
    auto independentScans = divideLeft(scan, scanAxis).value();
    auto dims = llvm::to_vector(scan.getOutDimNames());
    llvm::erase(dims, axis);
    dims.push_back(axis);
    auto storeLayout = source.transposeOuts(dims).flattenOuts();
    auto loadLayout = independentScans.transposeOuts(dims).flattenOuts();
    unsigned stride = independentScans.getTotalOutDimSize();
    auto scratch = helper.getGroupedInterWarpScratchConfig();
    Value smem = LLVM::getSharedMemoryBase(loc, rewriter, targetInfo, op);
    SmallVector<Value> bases;
    SmallVector<Type> types;
    for (auto [i, type] : llvm::enumerate(op.getElementTypes())) {
      bases.push_back(
          b.gep(smem.getType(), i8_ty, smem, b.i32_val(scratch.offsets[i])));
      types.push_back(getTypeConverter()->convertType(type));
    }
    auto getOffset = [&](const LinearLayout &layout, unsigned reg) {
      return applyLinearLayout(loc, rewriter, layout,
                               {{kReg, b.i32_val(reg)},
                                {kLane, laneId},
                                {kWarp, warpId},
                                {kBlock, b.i32_val(0)}})
          .front()
          .second;
    };
    auto free = source.getFreeVariableMasks();
    Value storePred =
        b.and_(b.icmp_eq(b.and_(laneId, b.i32_val(free[kLane])), b.i32_val(0)),
               b.icmp_eq(b.and_(warpId, b.i32_val(free[kWarp])), b.i32_val(0)));
    for (auto [r, total] : llvm::enumerate(totals)) {
      Value offset = getOffset(storeLayout, r);
      for (unsigned i = 0; i < total.size(); ++i) {
        Value ptr = b.gep(smem.getType(), types[i], bases[i], offset);
        targetInfo.storeDShared(rewriter, loc, ptr, Value(), total[i],
                                storePred);
      }
    }
    targetInfo.barrier(loc, rewriter, triton::gpu::AddrSpace::Local);

    auto inverse = scan.pseudoinvert().sublayout(
        llvm::to_vector(scan.getOutDimNames()), {kReg, kLane});
    unsigned segmentRegs = values.size() / totals.size();
    // For one-value segments, the inclusive prefix is already the final
    // output. Select it directly to avoid a carry combine and its boundary
    // select.
    bool inclusive = segmentRegs == 1;
    SmallVector<Value> consumerRegs;
    SmallVector<SmallVector<std::pair<unsigned, bool>>> consumers(
        scan.getInDimSize(kReg));
    SmallVector<ScanCarry> carries;
    for (unsigned r = 0; r < totals.size(); ++r) {
      auto coords = applyLinearLayout(loc, rewriter, source,
                                      {{kReg, b.i32_val(r)},
                                       {kLane, laneId},
                                       {kWarp, warpId},
                                       {kBlock, b.i32_val(0)}});
      Value index = coords[op.getAxis()].second;
      Value pred = b.icmp_ne(index, b.i32_val(reverse ? numTotals - 1 : 0));
      consumerRegs.push_back(
          applyLinearLayout(loc, rewriter, inverse, coords).front().second);
      // A simple implementation visits every prefix for every destination:
      //   for (each prefix Qj)
      //     for (each destination r)
      //       carry[r] = select(consumerRegs[r] == j + 1, Qj, carry[r]);
      //
      // Enumerating candidate prefixes reduces the selections:
      //   for (each destination r)
      //     for (each candidate prefix Qc)
      //       carry[r] = select(consumerRegs[r] == c + 1, Qc, carry[r]);
      auto candidates =
          getScanRegisters(source, inverse, r, op.getAxis(), numTotals,
                           inclusive ? 0 : (reverse ? 1 : -1),
                           /*excludeBoundary=*/!inclusive);
      llvm::sort(candidates, [reverse](unsigned a, unsigned b) {
        return reverse ? a > b : a < b;
      });
      for (unsigned reg : candidates)
        consumers[reg].emplace_back(r, reg == candidates.back());
      carries.push_back({{}, pred});
    }

    unsigned numScans = independentScans.getInDimSize(kReg);
    for (unsigned n = 0; n < numScans; ++n) {
      unsigned scanIndex = reverse ? numScans - 1 - n : n;
      Value base = getOffset(loadLayout, scanIndex);
      SmallVector<Value> acc;
      for (unsigned i = 0; i < numTotals; ++i) {
        unsigned segment = reverse ? numTotals - 1 - i : i;
        unsigned reg = scanIndex * numTotals + segment;
        Value index = b.add(base, b.i32_val(segment * stride));
        SmallVector<Value> current;
        for (unsigned i = 0; i < types.size(); ++i) {
          Value ptr = b.gep(smem.getType(), types[i], bases[i], index);
          current.push_back(targetInfo.loadDShared(rewriter, loc, ptr, Value(),
                                                   types[i], b.true_val()));
        }
        acc = applyCombineOp(loc, rewriter, op.getCombineOp(), acc, current);
        // `complete` marks the last candidate producer for consumer r in scan
        // order.
        // Once all candidates have been considered, apply the selected carry to
        // the elements of segment r. For example:
        //   consumers[1] = {{0, false}};
        //   consumers[2] = {{0, true}, {1, false}};
        //   consumers[3] = {{1, true}};
        for (auto [r, complete] : consumers[reg]) {
          auto &carry = carries[r];
          if (carry.values.empty()) {
            carry.values = acc;
          } else {
            unsigned consumer = inclusive ? reg : (reverse ? reg - 1 : reg + 1);
            Value selected = b.icmp_eq(consumerRegs[r], b.i32_val(consumer));
            for (unsigned i = 0; i < types.size(); ++i)
              carry.values[i] = b.select(selected, acc[i], carry.values[i]);
          }
          if (!complete)
            continue;
          if (inclusive) {
            values[r] = carry.values;
          } else {
            for (unsigned i = 0; i < segmentRegs; ++i) {
              auto &value = values[r * segmentRegs + i];
              value = combineWithPrefix(op, carry.values, value, rewriter,
                                        carry.pred);
            }
          }
        }
      }
    }
  }

  void applyScanCarries(triton::ScanOp op, const ScanLoweringHelper &helper,
                        ScanValues &values, ScanValues &intraWarpTotals,
                        ArrayRef<ScanCarry> interWarpCarries, Value laneId,
                        Value warpId,
                        ConversionPatternRewriter &rewriter) const {
    auto b = TritonLLVMOpBuilder(op.getLoc(), rewriter);
    if (!helper.getIntraWarpTotalsLayout()) {
      // Case 1: No intra-warp shuffle, only apply inter-warp carries
      if (!interWarpCarries.empty())
        applySegmentCarries(op, values, interWarpCarries, rewriter);
      return;
    }

    const auto &intraWarpTotalsLayout = *helper.getIntraWarpTotalsLayout();
    unsigned segmentRegs = helper.getThreadSegmentSize();
    unsigned numSegments = helper.getWarpSegmentSize() / segmentRegs;
    const auto &scanLayout = *helper.getIntraWarpScanLayout();
    if (!interWarpCarries.empty())
      applySegmentCarries(op, intraWarpTotals, interWarpCarries, rewriter);
    convertScanValues(op, intraWarpTotals, scanLayout, intraWarpTotalsLayout,
                      rewriter);

    for (unsigned r = 0; r < intraWarpTotals.size(); ++r)
      values[r * segmentRegs + (op.getReverse() ? 0 : segmentRegs - 1)] =
          intraWarpTotals[r];
    if (segmentRegs == 1)
      // Case 2: Even if we have intra-warp shuffles, each thread segment has a
      // single value, so the intra-warp totals are already the final output.
      return;

    // Case 3: Otherwise, we have to also apply intra warp shuffle results to
    // the individual thread segments
    auto carries = getSegmentCarries(op, intraWarpTotals, intraWarpTotalsLayout,
                                     intraWarpTotalsLayout, numSegments, laneId,
                                     warpId, rewriter);
    if (!interWarpCarries.empty()) {
      unsigned segmentsPerWarp = carries.size() / interWarpCarries.size();
      for (auto [r, carry] : llvm::enumerate(carries)) {
        const auto &interWarpCarry = interWarpCarries[r / segmentsPerWarp];
        for (auto [value, interWarpValue] :
             llvm::zip(carry.values, interWarpCarry.values))
          value = b.select(carry.pred, value, interWarpValue);
        carry.pred = b.or_(carry.pred, interWarpCarry.pred);
      }
    }
    applySegmentCarries(op, values, carries, rewriter,
                        /*skipTerminal=*/true);
  }

  static std::optional<int>
  getShuffleDistance(const LinearLayout &layout,
                     const LinearLayout &inverseLayout, unsigned axis,
                     unsigned segmentsPerScan, int distance) {
    unsigned magnitude = std::abs(distance);
    if (magnitude == 0 || magnitude >= segmentsPerScan)
      return std::nullopt;
    auto *ctx = layout.getInDimNames().begin()->getContext();
    auto kLane = StringAttr::get(ctx, "lane");
    // layout and inverseLayout.inverse() may be different
    if (!layout.compose(inverseLayout).isIdentityOnOutDim(kLane))
      return std::nullopt;

    auto axisDim = StringAttr::get(ctx, "dim" + std::to_string(axis));
    const auto &bases = inverseLayout.getBases().lookup(axisDim);
    unsigned laneDim = inverseLayout.getOutDimIndex(kLane);
    unsigned first = llvm::Log2_32(magnitude);
    unsigned stride = bases[first][laneDim];
    if (!llvm::isPowerOf2_32(stride))
      return std::nullopt;
    // After the first stride, each subsequent stride must be a power-of-2
    // multiple of the first.
    for (unsigned bit = first + 1; bit < llvm::Log2_32(segmentsPerScan); ++bit)
      if (bases[bit][laneDim] != (stride << (bit - first)))
        return std::nullopt;
    return distance > 0 ? int(stride) : -int(stride);
  }

  static SmallVector<unsigned>
  getScanRegisters(const LinearLayout &segmentLayout,
                   const LinearLayout &inverseTotalsLayout, unsigned reg,
                   unsigned axis, unsigned segmentsPerScan, int offset,
                   bool excludeBoundary = false) {
    auto *ctx = segmentLayout.getInDimNames().begin()->getContext();
    auto kReg = StringAttr::get(ctx, "register");
    auto kLane = StringAttr::get(ctx, "lane");
    auto kWarp = StringAttr::get(ctx, "warp");
    auto kBlock = StringAttr::get(ctx, "block");
    unsigned mask = segmentsPerScan - 1;
    llvm::SmallSetVector<unsigned, 8> candidates;
    for (unsigned warp = 0; warp < segmentLayout.getInDimSize(kWarp); ++warp)
      for (unsigned lane = 0; lane < segmentLayout.getInDimSize(kLane);
           ++lane) {
        auto coords = segmentLayout.apply(
            {{kReg, reg}, {kLane, lane}, {kWarp, warp}, {kBlock, 0}});
        auto &index = coords[axis].second;
        if (excludeBoundary &&
            (index & mask) == (offset > 0 ? segmentsPerScan - 1 : 0))
          continue;
        index = (index & ~mask) | ((index + offset) & mask);
        candidates.insert(inverseTotalsLayout.apply(coords).front().second);
      }
    return llvm::to_vector(candidates);
  }

  SmallVector<Value> gatherCarry(Location loc, const ScanValues &totals,
                                 ArrayRef<unsigned> candidates, Value srcReg,
                                 Value srcLane,
                                 ConversionPatternRewriter &rewriter,
                                 std::optional<int> shuffleDistance,
                                 bool laneLocal) const {
    assert(!candidates.empty() && "each segment has a warp-local carry");
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    auto fetch = [&](unsigned reg) {
      return laneLocal ? totals[reg]
                       : shuffleValues(loc, totals[reg], srcLane, rewriter,
                                       shuffleDistance)
                             .first;
    };
    auto carry = fetch(candidates.front());
    for (unsigned candidate : candidates.drop_front()) {
      auto incoming = fetch(candidate);
      Value select = b.icmp_eq(srcReg, b.i32_val(candidate));
      for (auto [value, source] : llvm::zip(carry, incoming))
        value = b.select(select, source, value);
    }
    return carry;
  }

  SmallVector<ScanCarry>
  getSegmentCarries(triton::ScanOp op, const ScanValues &totals,
                    const LinearLayout &segmentLayout,
                    const LinearLayout &totalsLayout, unsigned segmentsPerScan,
                    Value laneId, Value warpId,
                    ConversionPatternRewriter &rewriter) const {
    auto loc = op.getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    auto *ctx = op.getContext();
    auto kReg = StringAttr::get(ctx, "register");
    auto kLane = StringAttr::get(ctx, "lane");
    auto kWarp = StringAttr::get(ctx, "warp");
    auto kBlock = StringAttr::get(ctx, "block");
    auto axis = StringAttr::get(ctx, "dim" + std::to_string(op.getAxis()));
    bool reverse = op.getReverse();
    auto inverse = totalsLayout.pseudoinvert().sublayout(
        llvm::to_vector(totalsLayout.getOutDimNames()), {kReg, kLane});
    bool laneLocal = inverse.sublayoutIsZero({axis}, {kLane});
    unsigned numSegments = segmentLayout.getOutDimSize(axis);
    SmallVector<ScanCarry> carries;
    auto shuffleDistance =
        getShuffleDistance(segmentLayout, inverse, op.getAxis(),
                           segmentsPerScan, reverse ? -1 : 1);
    for (unsigned r = 0; r < segmentLayout.getInDimSize(kReg); ++r) {
      auto coords = applyLinearLayout(loc, rewriter, segmentLayout,
                                      {{kReg, b.i32_val(r)},
                                       {kLane, laneId},
                                       {kWarp, warpId},
                                       {kBlock, b.i32_val(0)}});
      Value segment = coords[op.getAxis()].second;
      Value segmentInScan = segment;
      if (segmentsPerScan != numSegments)
        segmentInScan = b.and_(segment, b.i32_val(segmentsPerScan - 1));
      Value pred = b.icmp_ne(segmentInScan,
                             b.i32_val(reverse ? segmentsPerScan - 1 : 0));
      coords[op.getAxis()].second = shiftWithinSegment(
          b, segment, reverse ? -1 : 1, segmentsPerScan, numSegments);
      auto src = applyLinearLayout(loc, rewriter, inverse, coords);
      Value srcReg = src[0].second;
      Value srcLane = src[1].second;
      auto candidates =
          getScanRegisters(segmentLayout, inverse, r, op.getAxis(),
                           segmentsPerScan, reverse ? 1 : -1);
      auto carry = gatherCarry(loc, totals, candidates, srcReg, srcLane,
                               rewriter, shuffleDistance, laneLocal);
      carries.push_back({std::move(carry), pred});
    }
    return carries;
  }

  void applySegmentCarries(triton::ScanOp op, ScanValues &values,
                           ArrayRef<ScanCarry> carries,
                           ConversionPatternRewriter &rewriter,
                           bool skipTerminal = false) const {
    assert(!carries.empty() && values.size() % carries.size() == 0);
    unsigned segmentRegs = values.size() / carries.size();
    unsigned begin = skipTerminal && op.getReverse() ? 1 : 0;
    unsigned end = segmentRegs - (skipTerminal && !op.getReverse());
    for (auto [r, carry] : llvm::enumerate(carries))
      for (unsigned j = begin; j < end; ++j) {
        unsigned reg = r * segmentRegs + j;
        values[reg] = combineWithPrefix(op, carry.values, values[reg], rewriter,
                                        carry.pred);
      }
  }

  SmallVector<Value> combineWithPrefix(triton::ScanOp op, ValueRange prefix,
                                       ValueRange values,
                                       ConversionPatternRewriter &rewriter,
                                       Value pred) const {
    auto loc = op.getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    auto combined =
        applyCombineOp(loc, rewriter, op.getCombineOp(), prefix, values, pred);
    for (unsigned i = 0; i < combined.size(); ++i)
      combined[i] = b.select(pred, combined[i], values[i]);
    return combined;
  }

  const TargetInfoBase &targetInfo;
};
} // namespace

void mlir::triton::populateScanOpToLLVMPatterns(
    LLVMTypeConverter &typeConverter, RewritePatternSet &patterns,
    const TargetInfoBase &targetInfo, PatternBenefit benefit) {
  patterns.add<ScanOpConversion>(typeConverter, targetInfo, benefit);
}
