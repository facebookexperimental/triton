#include "MemoryOpToLLVMMixedRadix.h"
#include "triton/Conversion/TritonGPUToLLVM/TargetInfoBase.h"
#include "triton/Conversion/TritonGPUToLLVM/Utility.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/LinearLayoutConversions.h"

// The mixed-radix bodies of MemoryOpToLLVM's shared-memory lowerings.

namespace mlir {

using namespace mlir::triton;
using namespace mlir::triton::gpu;

// A view's logical offsets, added to each run's coordinates (empty for a whole
// buffer). They must be multiples of each extent's pow2 part: static subslices
// verify this, and runtime offsets are trusted, as for pow2 views.
static SmallVector<Value>
getMixedRadixViewOrigin(const SharedMemoryObject &smemObj,
                        MemDescType memDescTy) {
  // Compare shapes: getMaskSpanOffsets can be 0 for a view of an NPOT buffer.
  auto enc = memDescTy.getEncoding();
  if (dropPipeliningDim(memDescTy.getShape(), enc) ==
      dropPipeliningDim(memDescTy.getAllocShape(), enc))
    return {};
  return llvm::to_vector(
      dropPipeliningDim(ArrayRef(smemObj.getOffsets()), enc));
}

SmallVector<Value> lowerMixedRadixLocalLoad(
    Location loc, const LinearLayout &regLayout, MemDescType memDescTy,
    const SharedMemoryObject &smemObj, Type llvmElemTy, RewriterBase &rewriter,
    const TargetInfoBase &targetInfo) {
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  // Odd digits add rather than XOR, so they don't compose with the shared
  // layout: load each run that is contiguous there.
  LinearLayout toOffset =
      toLinearLayoutIgnoringPadding(memDescTy).pseudoinvert();
  int32_t run = getMixedRadixSharedRun(regLayout, toOffset,
                                       llvmElemTy.getIntOrFloatBitWidth());
  auto ptrTy =
      ptr_ty(rewriter.getContext(), targetInfo.getSharedAddressSpace());
  SmallVector<Value> outVals;
  forEachMixedRadixSharedRun(
      loc, rewriter, regLayout, toOffset, run,
      getMixedRadixViewOrigin(smemObj, memDescTy),
      [&](int32_t, Value offset, auto) {
        Value ptr = b.gep(ptrTy, llvmElemTy, smemObj.getBase(), offset);
        Value vec = b.load(vec_ty(llvmElemTy, run), ptr);
        llvm::append_range(outVals, unpackLLVector(loc, vec, rewriter));
      });
  return outVals;
}

LogicalResult lowerMixedRadixLocalStore(
    Location loc, const LinearLayout &regLayout, MemDescType memDescTy,
    const SharedMemoryObject &smemObj, ArrayRef<Value> inVals, Type llvmElemTy,
    RewriterBase &rewriter, const TargetInfoBase &targetInfo,
    std::optional<Value> clusterCTARank, std::optional<Value> barrierPtr) {
  // The verifier rejects mixed-radix remote stores.
  if (clusterCTARank || barrierPtr)
    return rewriter.notifyMatchFailure(
        loc, "mixed-radix remote shared-memory stores are not supported");
  MLIRContext *ctx = rewriter.getContext();
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  // Odd digits add rather than XOR, so they don't compose with the shared
  // layout: store each run that is contiguous there.
  LinearLayout toOffset =
      toLinearLayoutIgnoringPadding(memDescTy).pseudoinvert();
  int32_t run = getMixedRadixSharedRun(regLayout, toOffset,
                                       llvmElemTy.getIntOrFloatBitWidth());
  auto masks = regLayout.getFreeVariableMasks();
  auto ptrTy = ptr_ty(ctx, targetInfo.getSharedAddressSpace());
  forEachMixedRadixSharedRun(
      loc, rewriter, regLayout, toOffset, run,
      getMixedRadixViewOrigin(smemObj, memDescTy),
      [&](int32_t reg, Value offset, auto indices) {
        Value value = run == 1
                          ? inVals[reg]
                          : packLLVector(loc, inVals.slice(reg, run), rewriter);
        targetInfo.storeShared(
            rewriter, loc, b.gep(ptrTy, llvmElemTy, smemObj.getBase(), offset),
            value,
            emitCanonicalLayoutOwnerPredicate(loc, rewriter, regLayout, indices,
                                              masks));
      });
  return success();
}

} // namespace mlir
