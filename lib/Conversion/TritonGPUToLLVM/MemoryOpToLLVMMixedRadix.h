#ifndef TRITON_CONVERSION_TRITONGPU_TO_LLVM_MEMORYOPTOLLVMMIXEDRADIX_H
#define TRITON_CONVERSION_TRITONGPU_TO_LLVM_MEMORYOPTOLLVMMIXEDRADIX_H

#include "triton/Conversion/TritonGPUToLLVM/TargetInfoBase.h"
#include "triton/Conversion/TritonGPUToLLVM/Utility.h"

namespace mlir {

// local_load into a mixed-radix `regLayout`: each run that is contiguous in
// the buffer is one load.
SmallVector<Value> lowerMixedRadixLocalLoad(
    Location loc, const LinearLayout &regLayout,
    triton::gpu::MemDescType memDescTy, const SharedMemoryObject &smemObj,
    Type llvmElemTy, RewriterBase &rewriter, const TargetInfoBase &targetInfo);

// local_store of a mixed-radix `regLayout`: each run that is contiguous in the
// buffer is one store.
LogicalResult lowerMixedRadixLocalStore(
    Location loc, const LinearLayout &regLayout,
    triton::gpu::MemDescType memDescTy, const SharedMemoryObject &smemObj,
    ArrayRef<Value> inVals, Type llvmElemTy, RewriterBase &rewriter,
    const TargetInfoBase &targetInfo, std::optional<Value> clusterCTARank,
    std::optional<Value> barrierPtr);

} // namespace mlir

#endif // TRITON_CONVERSION_TRITONGPU_TO_LLVM_MEMORYOPTOLLVMMIXEDRADIX_H
