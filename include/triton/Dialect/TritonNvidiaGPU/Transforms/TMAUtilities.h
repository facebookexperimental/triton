#pragma once
#include "mlir/IR/BuiltinTypes.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Attributes.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/TritonGPUInterfaces.h"
#include "triton/Dialect/TritonNvidiaGPU/IR/TMAUtils.h"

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

inline bool isFp6Padded(Attribute encoding) {
  auto mmaEnc = dyn_cast<gpu::NVMMASharedEncodingAttr>(encoding);
  return mmaEnc && mmaEnc.isPaddedFp6();
}

triton::gpu::SharedEncodingTrait
getEncodingFromDescriptor(Operation *op, RankedTensorType tensorType,
                          Value desc);

int64_t getDescriptorLoadBytes(Operation *op, RankedTensorType tensorType,
                               Value desc);
int64_t getDescriptorLoadBytes(triton::gpu::MemDescType memDescType);

bool hasCGABroadcast(gpu::MemDescType memDescType);

Value sextI16ToI32Indices(Value indices, OpBuilder &builder, Location loc);

FailureOr<int> getTMASwizzleMode(Location loc, triton::TensorDescInterface ty);
FailureOr<int> getTMAElementType(Location loc, triton::TensorDescInterface ty);

LogicalResult createTMADesc(Value tmaPtr, MakeTensorDescOp op,
                            OpBuilder &builder);

} // namespace mlir::triton::nvidia_gpu
