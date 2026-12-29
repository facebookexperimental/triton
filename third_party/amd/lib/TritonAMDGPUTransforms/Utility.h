#ifndef TRITON_THIRD_PARTY_AMD_LIB_TRITONAMDGPUTRANSFORMS_UTILITY_H_
#define TRITON_THIRD_PARTY_AMD_LIB_TRITONAMDGPUTRANSFORMS_UTILITY_H_

#include "Dialect/TritonAMDGPU/IR/TargetFeatures.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/Value.h"
#include "triton/Dialect/TritonGPU/IR/Attributes.h"
#include "triton/Dialect/TritonGPU/Transforms/Schedule.h"
#include "triton/Tools/GenericSwizzling.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Debug.h"

using namespace mlir;

namespace mlir::triton::amdgpu {
// Returns failure when the mask cannot be represented by a scheduling barrier.
LogicalResult createSchedBarrier(OpBuilder &builder, Location loc,
                                 uint32_t mask);
void createWarpPipelineBegin(OpBuilder &builder, Location loc, StringRef label);
void createWarpPipelineBorder(OpBuilder &builder, Location loc,
                              StringRef marker, int priority);
} // namespace mlir::triton::amdgpu

inline void dumpScheduleDebug(triton::CoarseSchedule &schedule,
                              const char *debugType, llvm::StringRef msg) {
  DEBUG_WITH_TYPE(debugType, {
    llvm::dbgs() << "\n[" << debugType << "]: " << msg << "\n";
    schedule.dump();
  });
}

// DFS the def chain of 'defValue' starting from 'consumer' and will return the
// minimum found when accumulating countFunc(op) for all non control flow ops
// between value and the consumer. This function will traverse through for loop
// iterations and to the outside of the loop to find all its producers.
//    CountOp(Operation*) should return the value to accumulate for the
//    operation
// Returns 0 if there is an error traversing the def chain
int deduceMinCountOnDefChain(Value defValue, Operation *consumerOp,
                             llvm::function_ref<int(Operation *)> countFunc);

// Returns a padded shared encoding minimizing bank conflicts for a dot
// operand. Note the CDNA4 path requires both dotOpEnc (parent MFMA encoding's
// instruction shape) and useAsyncCopy.
triton::gpu::PaddedSharedEncodingAttr
composePaddedLayout(const triton::amdgpu::TargetFeatures &targetFeatures,
                    int opIdx, triton::gpu::TensorOrMemDesc srcTy,
                    ArrayRef<unsigned> sharedOrder,
                    triton::gpu::DotOperandEncodingAttr dotOpEnc = {},
                    bool useAsyncCopy = false);

/// Build the default shared encoding that AMD's TDM descriptor pipeline
/// would assign to a descriptor of the given shape and element type when
/// no upstream user (e.g., dot-operand consumer) constrains it further.
Attribute buildDefaultTDMDescriptorEncoding(
    MLIRContext *ctx, ArrayRef<int64_t> shape, ArrayRef<unsigned> order,
    triton::gpu::CGAEncodingAttr cgaLayout, Type elementType);

// Returns null when useAsyncCopy is false or when the operand's MFMA shape,
// kWidth, or element bitwidth fall outside the supported set.
triton::gpu::PaddedSharedEncodingAttr composePaddedLayoutForAsyncCopyCDNA4(
    triton::gpu::DotOperandEncodingAttr dotOpEnc,
    triton::gpu::TensorOrMemDesc srcTy, ArrayRef<unsigned> sharedOrder,
    bool useAsyncCopy, unsigned warpSize);

namespace mlir::triton::AMD {
class TargetInfo;
} // namespace mlir::triton::AMD

// The shared memory order the pipeliner gives a load of `srcTy`.
SmallVector<unsigned>
getLoadSharedOrder(triton::gpu::TensorOrMemDesc srcTy,
                   const triton::AMD::TargetInfo &targetInfo,
                   bool useAsyncCopy);

// The shared encoding the pipeliner gives a load of `srcTy` in `order` that
// feeds `dotOpEnc`.
triton::gpu::SharedEncodingTrait getDotOperandSharedEncoding(
    const triton::amdgpu::TargetFeatures &targetFeatures,
    triton::gpu::TensorOrMemDesc srcTy, ArrayRef<unsigned> order,
    triton::gpu::DotOperandEncodingAttr dotOpEnc, bool canUseAsyncCopy);

// Whether the pipeliner's direct-to-LDS copy of pointer tensor `srcTy` into
// `sharedEnc` lowers.
bool canLoadDirectToLdsInPipeline(RankedTensorType srcTy,
                                  triton::gpu::SharedEncodingTrait sharedEnc,
                                  const triton::AMD::TargetInfo &targetInfo);

// Returns the bank conflicts of a load or store between the register layout
// `reg` and the padded shared layout `padded`.
int bankConflictsMemDescPadded(const triton::LinearLayout &reg,
                               triton::gpu::PaddedSharedEncodingAttr padded,
                               int32_t bitwidth, int32_t numBanks = 32,
                               triton::gpu::LocalMemOpTile laneTile = {});

triton::gpu::SharedEncodingTrait
getEncodingFromDescriptor(Operation *op, RankedTensorType tensorType,
                          Value desc);

// Build the index encoding for TDM gather/scatter.
//
// Layout: BlockedLayout([1, M], [threadsPerWarp, 1], [1, numWarps], [0, 1])
// sliced along dim 0 to produce a 1D encoding. M is the max number of row
// indices per TDM instruction (256 bits / index element bitwidth). The
// freeVarMasks mechanism in the LLVM lowering adapts the number of active
// warps and gathers per warp to the actual problem size.
triton::gpu::SliceEncodingAttr
getTDMGatherScatterIndexEncoding(Operation *op, RankedTensorType indicesType);

// Emit an amdg.update_tensor_descriptor that advances `desc` by `addOffsets`
// (with clamp_bounds) and sets `pred` when non-null.  Returns the new
// descriptor.
Value createUpdateTDMDescriptorOp(OpBuilder &builder, Location loc, Value desc,
                                  ValueRange addOffsets, Value pred);

// Whether a transpose order swaps the two minor dimensions and leaves any
// batch dimensions alone.
inline bool swapsMinorDims(ArrayRef<int32_t> order) {
  int64_t rank = order.size();
  return rank >= 2 && order[rank - 2] == rank - 1 &&
         order[rank - 1] == rank - 2;
}

// Returns the given |inputValue|'s dot user result encoding and updates |opIdx|
// and |vecSize| with which dot operand |inputValue| is fed into if possible.
// By default only the two matrix operands qualify. The accumulator never
// qualifies, since it has no dot-operand layout. A caller whose layout
// composer handles scales itself sets |includeScales| and gets the raw
// operand number for a tt.dot_scaled scale: the mandatory a, b and c operands
// come first, so a scale is always numbered above 2, and which scale it is
// depends on whether the other scale is present. If |transposed| is non-null,
// it is flipped for every tt.trans on the way that swaps the two minor
// dimensions, so the caller knows which dimension of |inputValue| is K.
template <class T>
T getDotEncoding(Value inputValue, unsigned *opIdx, unsigned *vecSize,
                 bool *transposed = nullptr, bool includeScales = false) {
  if (!llvm::hasSingleElement(inputValue.getUses()))
    return nullptr;

  Operation *user = *inputValue.getUsers().begin();
  if (user->getNumResults() != 1 ||
      user->getBlock() != inputValue.getParentBlock())
    return nullptr;

  if (auto dotOp = dyn_cast<triton::DotOpInterface>(user)) {
    OpOperand &use = *inputValue.getUses().begin();
    // Operand 2 is the accumulator in both tt.dot and tt.dot_scaled, so a
    // number above 1 does not on its own make a value a scale. Match the
    // scale operands themselves.
    auto scaled = dyn_cast<triton::DotScaledOp>(user);
    bool isScale = scaled && (inputValue == scaled.getAScale() ||
                              inputValue == scaled.getBScale());
    if (use.getOperandNumber() > 1 && !(includeScales && isScale))
      return nullptr;
    *opIdx = use.getOperandNumber();
    auto operandType = cast<RankedTensorType>(inputValue.getType());
    *vecSize =
        triton::gpu::toLinearLayout(operandType).getNumConsecutiveInOut();
    auto dotType = cast<RankedTensorType>(dotOp->getResult(0).getType());
    return dyn_cast<T>(dotType.getEncoding());
  }
  if (auto trans = dyn_cast<triton::TransOp>(user);
      trans && transposed && swapsMinorDims(trans.getOrder()))
    *transposed = !*transposed;
  return getDotEncoding<T>(user->getResult(0), opIdx, vecSize, transposed,
                           includeScales);
}

#endif // TRITON_THIRD_PARTY_AMD_LIB_TRITONAMDGPUTRANSFORMS_UTILITY_H_
