#pragma once
#include "mlir/IR/BuiltinTypes.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Attributes.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/TritonGPUInterfaces.h"
#include "triton/Dialect/TritonNvidiaGPU/IR/Dialect.h"

namespace mlir::triton::nvidia_gpu {

constexpr inline int TMA_SIZE_BYTES = 128;
// Set by TMALowering on a run of consecutive device-side descriptor creates:
// all but the last copy without a fence, the last releases the whole run.
constexpr inline llvm::StringLiteral kTMADeferReleaseAttr =
    "ttng.defer_release";
constexpr inline llvm::StringLiteral kTMABatchedReleaseAttr =
    "ttng.batched_release";
// Ops allowed between the creates of such a run.
bool isTensormapReleaseRunMovable(Operation *op);
constexpr inline int TMA_ALIGN = 128;

inline bool isFp4Padded(Attribute encoding) {
  auto mmaEnc = dyn_cast<gpu::NVMMASharedEncodingAttr>(encoding);
  return mmaEnc && mmaEnc.getFp4Padded();
}

triton::gpu::SharedEncodingTrait
getEncodingFromDescriptor(Operation *op, RankedTensorType tensorType,
                          Value desc);

// Bytes one TMA load writes per CTA (no FP6 padding on release/3.8.x).
int64_t getDescriptorLoadBytes(triton::gpu::MemDescType memDescType);

bool hasCGABroadcast(gpu::MemDescType memDescType);

Value sextI16ToI32Indices(Value indices, OpBuilder &builder, Location loc);

bool hasCGABroadcast(gpu::MemDescType memDescType);

inline SmallVector<int64_t> getTMABlockShape(Attribute encoding,
                                             ArrayRef<int64_t> shapePerCTA,
                                             bool packedSize,
                                             gpu::TMAMode mode) {
  auto mmaEnc = cast<gpu::NVMMASharedEncodingAttr>(encoding);
  return triton::gpu::getTMABlockShape(
      shapePerCTA, mmaEnc.getElementBitWidth(), mmaEnc.getSwizzlingByteWidth(),
      mmaEnc.getFp4Padded(), mmaEnc.getTransposed(), packedSize, mode);
}

inline SmallVector<int64_t> getTMABlockShape(triton::gpu::MemDescType ty,
                                             bool packedSize,
                                             gpu::TMAMode mode) {
  auto shapePerCTA = gpu::getShapePerCTA(ty);
  return getTMABlockShape(ty.getEncoding(), shapePerCTA, packedSize, mode);
}

inline SmallVector<int64_t> getTMABlockShape(triton::TensorDescInterface ty,
                                             bool packedSize,
                                             gpu::TMAMode mode) {
  auto shapePerCTA = gpu::getShapePerCTA(ty.getSharedLayout(), ty.getShape());
  return getTMABlockShape(ty.getSharedLayout(), shapePerCTA, packedSize, mode);
}

FailureOr<int> getTMASwizzleMode(Location loc, triton::TensorDescInterface ty);
FailureOr<int> getTMAElementType(Location loc, triton::TensorDescInterface ty);

LogicalResult createTMADesc(Value tmaPtr, MakeTensorDescOp op,
                            OpBuilder &builder);

} // namespace mlir::triton::nvidia_gpu
