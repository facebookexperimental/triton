#include "Utilities.h"
#include "lib/Dialect/TritonGPU/Transforms/WarpSpecialization/PartitionAttrs.h"
#include "triton/Dialect/TritonGPU/IR/LinearLayoutConversions.h"
#include "triton/Dialect/TritonGPU/Transforms/Partition.h"
#include "triton/Dialect/TritonGPU/Transforms/PipeliningUtility.h"
#include "triton/Dialect/TritonNvidiaGPU/IR/Dialect.h"

using namespace mlir::triton;
using namespace mlir::triton::gpu;
using namespace mlir::triton::nvidia_gpu;

namespace mlir::triton::nvws {

namespace semaphore {

std::optional<PartitionWsTagIds> getPartitionWsTagIds(Operation *op) {
  std::optional<PartitionWsTagIds> partitionWsTagIds;
  if (hasPartition(op)) {
    partitionWsTagIds =
        PartitionWsTagIds{std::nullopt, triton::gpu::getPartitionIds(op)};
    if (auto wsTag = getWarpSpecializeTag(op)) {
      partitionWsTagIds->wsTag = *wsTag;
    }
  }
  return partitionWsTagIds;
}

void assignStageCluster(Operation *op,
                        std::optional<PartitionWsTagIds> partitionWsTagIds,
                        StageCluster stageCluster, OpBuilder &builder) {
  if (partitionWsTagIds) {
    setPartition(op, partitionWsTagIds->partitionIds);
    if (auto wsTag = partitionWsTagIds->wsTag) {
      setWarpSpecializeTag(op, *wsTag);
    }
    setStageCluster(builder, op, stageCluster);
  }
}

SmallVector<AsyncOp> castAsyncOpAttrs(ArrayAttr opAttrs) {
  SmallVector<AsyncOp> kinds;
  for (auto asyncKind : opAttrs) {
    kinds.push_back(cast<AsyncOpAttr>(asyncKind).getValue());
  }
  return kinds;
}

// Buffer plans use physical 32-bit columns; tmem_subslice uses coordinates in
// the backing's logical layout. Neither the member's element width nor its N
// dimension determines those coordinates (e.g. packed f16 and stride-2 f16).
std::optional<TmemMemberSlice> getTmemMemberSlice(gpu::MemDescType source,
                                                  gpu::MemDescType memberType,
                                                  int64_t columnOffset,
                                                  int64_t columnExtent) {
  unsigned bits = source.getElementTypeBitWidth();
  if (columnOffset < 0 || (columnOffset * 32) % bits)
    return std::nullopt;

  auto col = StringAttr::get(source.getContext(), "col");
  auto layout = gpu::toLinearLayout(source);
  int64_t elementOffset = columnOffset * 32 / bits;
  if (elementOffset >= layout.getInDimSize(col))
    return std::nullopt;
  SmallVector<std::pair<StringAttr, int32_t>> physical;
  for (StringAttr dim : layout.getInDimNames())
    physical.emplace_back(dim, dim == col ? elementOffset : 0);
  auto logical = layout.apply(physical);
  if (llvm::any_of(ArrayRef(logical).drop_back(),
                   [](auto coordinate) { return coordinate.second != 0; }))
    return std::nullopt;
  int32_t offset = logical.back().second;
  if (nvidia_gpu::getTMemSubSliceOffset(source, offset, source.getRank() - 1) !=
      columnOffset)
    return std::nullopt;

  auto memberAllocation = nvidia_gpu::getTmemAllocSizes(memberType);
  auto fits = [&](int64_t size) {
    if (size <= 0 || offset + size > source.getShape().back())
      return false;
    SmallVector<int64_t> shape(source.getShape());
    shape.back() = size;
    Attribute encoding = source.getEncoding();
    // Match TMEMSubSliceOp::build, including its reduced blockN encoding.
    if (auto tmem = dyn_cast<nvidia_gpu::TensorMemoryEncodingAttr>(encoding)) {
      unsigned splitN = tmem.getCGALayout().getCTASplitNum().back();
      if (size < splitN || size % splitN)
        return false;
      // These layouts split a logical N bit across physical rows. Their
      // construction requires at least two columns per CTA.
      if ((tmem.getCtaMode() == nvidia_gpu::TensorMemoryCTAMode::TwoCTA_RHS ||
           (tmem.getBlockM() == 64 && tmem.getTwoCTAs() &&
            tmem.getCtaMode() !=
                nvidia_gpu::TensorMemoryCTAMode::TwoCTA_LHS)) &&
          std::min<int64_t>(tmem.getBlockN(), size / splitN) < 2)
        return false;
      encoding = nvidia_gpu::TensorMemoryEncodingAttr::get(
          source.getContext(), tmem.getBlockM(),
          std::min<int64_t>(tmem.getBlockN(), size), tmem.getColStride(),
          tmem.getCGALayout(), tmem.getTwoCTAs(), tmem.getCtaMode(),
          tmem.getFp4Padded());
    }
    auto slice = gpu::MemDescType::get(
        shape, source.getElementType(), encoding, source.getMemorySpace(),
        /*mutableMemory=*/true, source.getAllocShape());
    if (nvidia_gpu::getTmemAllocSizes(slice).numRows < memberAllocation.numRows)
      return false;

    // A bounding column count alone can include holes from M/N tiling. Only
    // the contiguous column prefix owned by this subview is available for
    // reinterpreting the member. Zero bases are padding owned by the backing.
    auto allocation = gpu::toLinearLayout(
        gpu::dropPipeliningDim(source.getAllocShape(), encoding), encoding);
    auto visibleShape = gpu::dropPipeliningDim(slice.getShape(), encoding);
    uint64_t contiguousElements = 1;
    for (const auto &basis : allocation.getBases().lookup(col)) {
      if (llvm::any_of(llvm::zip(basis, visibleShape), [](auto coordinate) {
            return std::get<0>(coordinate) >= std::get<1>(coordinate);
          }))
        break;
      contiguousElements *= 2;
    }
    return llvm::divideCeil(contiguousElements * bits, uint64_t{32}) >=
           static_cast<uint64_t>(columnExtent);
  };

  // Preserve an existing wider intermediate view when it is valid; the final
  // reinterpretation supplies the member's actual shape and element type.
  int64_t size = memberType.getShape().back();
  if (fits(size))
    return TmemMemberSlice{offset, static_cast<int32_t>(size)};
  for (size = 1; size <= source.getShape().back(); size *= 2)
    if (fits(size))
      return TmemMemberSlice{offset, static_cast<int32_t>(size)};
  return std::nullopt;
}

} // namespace semaphore

Operation *createAlloc(OpBuilder &builder, Location loc,
                       MemDescType memDescType, Value src,
                       std::optional<int32_t> alignment) {
  if (isa<SharedMemorySpaceAttr>(memDescType.getMemorySpace())) {
    if (alignment)
      return LocalAllocOp::create(builder, loc, memDescType, src, *alignment);
    return LocalAllocOp::create(builder, loc, memDescType, src);
  } else {
    assert(isa<TensorMemorySpaceAttr>(memDescType.getMemorySpace()));
    return TMEMAllocOp::create(builder, loc, memDescType, src);
  }
}

ArefCreateOp createArefCreateOp(OpBuilder &builder, ArrayRef<Type> arefTypes,
                                ValueRange allocOps, Location loc) {
  auto ctx = builder.getContext();
  auto arefTy = ArefType::get(ctx, TypeArrayAttr::get(ctx, arefTypes));
  return ArefCreateOp::create(builder, loc, arefTy, allocOps);
}

int getArefDepth(MemDescType bufTy) {
  auto shape = bufTy.getShape();
  return isa<nvidia_gpu::TensorMemoryScalesEncodingAttr>(bufTy.getEncoding())
             ? 1
             : shape[0];
}

bool isTmemPow2AllocView(MemDescType type) {
  return isa<nvidia_gpu::TensorMemoryEncodingAttr>(type.getEncoding()) &&
         gpu::isNpotPow2AllocView(type);
}

MemDescType getArefViewBufferType(MemDescType bufTy) {
  auto isScalesEnc =
      isa<nvidia_gpu::TensorMemoryScalesEncodingAttr>(bufTy.getEncoding());
  auto shape = bufTy.getShape();
  auto allocShape = bufTy.getAllocShape();
  if (isTmemPow2AllocView(bufTy))
    allocShape = allocShape.drop_front();
  return gpu::MemDescType::get(isScalesEnc ? shape : shape.drop_front(),
                               bufTy.getElementType(), bufTy.getEncoding(),
                               bufTy.getMemorySpace(),
                               /*mutableMemory*/ true, allocShape);
}

MemDescType getArefMultiBufferedType(MemDescType bufTy, int depth) {
  auto shape = bufTy.getShape();
  SmallVector<int64_t> bufferShape(shape.begin(), shape.end());
  if (!isa<nvidia_gpu::TensorMemoryScalesEncodingAttr>(bufTy.getEncoding()))
    bufferShape.insert(bufferShape.begin(), depth);
  if (isTmemPow2AllocView(bufTy)) {
    auto allocShape = llvm::to_vector(bufTy.getAllocShape());
    allocShape.insert(allocShape.begin(), depth);
    return gpu::MemDescType::get(bufferShape, bufTy.getElementType(),
                                 bufTy.getEncoding(), bufTy.getMemorySpace(),
                                 /*mutableMemory*/ true, allocShape);
  }
  return gpu::MemDescType::get(bufferShape, bufTy.getElementType(),
                               bufTy.getEncoding(), bufTy.getMemorySpace(),
                               /*mutableMemory*/ true);
}

LoopLikeOpInterface getOuterWSLoop(LoopLikeOpInterface loop) {
  auto wsLoop = loop;
  while (wsLoop && !wsLoop->hasAttr(triton::kWarpSpecializeAttrName)) {
    wsLoop = wsLoop->getParentOfType<LoopLikeOpInterface>();
  }
  return wsLoop;
}

} // namespace mlir::triton::nvws
