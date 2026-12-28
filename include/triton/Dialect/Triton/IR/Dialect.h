#ifndef TRITON_DIALECT_TRITON_IR_DIALECT_H_
#define TRITON_DIALECT_TRITON_IR_DIALECT_H_

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlow.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Dialect.h"
#include "mlir/Interfaces/ControlFlowInterfaces.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "triton/Dialect/Triton/IR/Dialect.h.inc"
#include "triton/Dialect/Triton/IR/OpInterfaces.h"
#include "triton/Dialect/Triton/IR/OpsEnums.h.inc"

#define GET_ATTRDEF_CLASSES
#include "triton/Dialect/Triton/IR/AttrDefs.h.inc"

#include "triton/Dialect/Triton/IR/Traits.h"
#include "triton/Dialect/Triton/IR/Types.h"

#define GET_OP_CLASSES
#include "triton/Dialect/Triton/IR/Ops.h.inc"

namespace mlir {
namespace triton {

struct GlobalMemory : public SideEffects::Resource::Base<GlobalMemory> {
  StringRef getName() const final { return "<GlobalMemory>"; }
  SideEffects::Resource *getParent() const override { return nullptr; }
};

enum class CachePolicyOperation { Load, Store };

// Allows memory operations to validate cache policy attributes without
// depending on the dialect that defines the policy.
class DialectCachePolicyInterface
    : public DialectInterface::Base<DialectCachePolicyInterface> {
public:
  DialectCachePolicyInterface(Dialect *dialect) : Base(dialect) {}

  virtual LogicalResult
  verifyCachePolicy(Attribute cachePolicy, CachePolicyOperation operation,
                    function_ref<InFlightDiagnostic()> emitError) const = 0;
};

LogicalResult verifyCacheModifier(CacheModifier modifier,
                                  CachePolicyOperation operation,
                                  function_ref<InFlightDiagnostic()> emitError);
LogicalResult verifyCachePolicy(Operation *op, Attribute cachePolicy,
                                CachePolicyOperation operation);

// Dialects define how their types behave as inline assembly operands without
// exposing those types to the Triton dialect.
class DialectInlineAsmInterface
    : public DialectInterface::Base<DialectInlineAsmInterface> {
public:
  DialectInlineAsmInterface(Dialect *dialect) : Base(dialect) {}

  virtual void getOperandEffects(
      OpOperand &operand,
      SmallVectorImpl<MemoryEffects::EffectInstance> &effects) const = 0;
  virtual LogicalResult verifyOperand(OpOperand &operand,
                                      bool isPure) const = 0;
};

LogicalResult verifyInlineAsmOperands(Operation *op, bool isPure);

class DialectInferLayoutInterface
    : public DialectInterface::Base<DialectInferLayoutInterface> {
public:
  DialectInferLayoutInterface(Dialect *dialect) : Base(dialect) {}

  virtual LogicalResult
  inferTransOpEncoding(Attribute operandEncoding, ArrayRef<int64_t> shape,
                       ArrayRef<int32_t> order, Attribute &resultEncoding,
                       std::optional<Location> loc) const = 0;

  virtual LogicalResult
  inferReduceOpEncoding(Attribute operandEncoding, unsigned axis,
                        Attribute &resultEncoding,
                        std::optional<Location> loc) const = 0;

  virtual LogicalResult
  inferExpandDimsOpEncoding(Attribute operandEncoding, unsigned axis,
                            Attribute &resultEncoding,
                            std::optional<Location> loc) const = 0;

  virtual LogicalResult
  verifyBroadcastOpEncoding(RankedTensorType srcType,
                            RankedTensorType dstType) const = 0;

  // Note: This function only verifies the operand encoding.  It doesn't infer
  // the result encoding.
  virtual LogicalResult
  inferDotOpEncoding(Attribute operandEncoding, unsigned opIdx,
                     Attribute retEncoding,
                     std::optional<Location> loc) const = 0;

  // Tries to compute the encoding for the result of a reshape operation that
  // makes the reshape a "nop", i.e. the same GPU threads contain the same
  // elements as before the reshape using legacy layouts.  This is not always
  // possible (in which case we fallback to using LinearLayouts)
  // In the future we'll always use LinearLayouts
  virtual LogicalResult
  inferReshapeOpEncoding(ArrayRef<int64_t> srcShape, Attribute srcEnc,
                         ArrayRef<int64_t> dstShape, Attribute &dstEnc,
                         std::optional<Location> loc) const = 0;

  // Check if two layouts are structurally the same, even if their names are
  // different, optionally ignoring register broadcasting.
  virtual LogicalResult
  verifyLayoutsAreEqual(ArrayRef<int64_t> shape, Attribute expected,
                        Attribute got, std::optional<Location> loc,
                        bool ignoreRegBroadcast = false) const = 0;

  virtual LogicalResult
  inferDefaultJoinOpEncoding(Attribute srcEnc, Attribute &dstEnc,
                             ArrayRef<int64_t> shape,
                             std::optional<Location> loc) const = 0;

  virtual LogicalResult
  inferSplitOpEncoding(Attribute srcEnc, Attribute &dstEnc,
                       ArrayRef<int64_t> shape,
                       std::optional<Location> loc) const = 0;

  // Verify that the encoding are compatible to be used together in a dot
  // operation
  virtual LogicalResult
  verifyDotOpEncodingCompatibility(Operation *op, Attribute operandEncodingA,
                                   Attribute operandEncodingB) const = 0;

  // Verify that the operand and scale encodings are compatible to be used
  // together in a scaled dot operation. The scale encodings may be null, as
  // scales are optional.
  virtual LogicalResult verifyDotScaledOpEncodingCompatibility(
      Operation *op, Attribute operandEncodingA, Attribute operandEncodingB,
      Attribute scaleEncodingA, Attribute scaleEncodingB) const {
    return success();
  }

  virtual LogicalResult
  inferFp4ToFpOpEncoding(ArrayRef<int64_t> shape, int axis, Attribute inEnc,
                         Attribute &outEnc, bool fwdInference,
                         std::optional<Location> loc) const = 0;
};

class DialectVerifyTensorLayoutInterface
    : public DialectInterface::Base<DialectVerifyTensorLayoutInterface> {
public:
  DialectVerifyTensorLayoutInterface(Dialect *dialect) : Base(dialect) {}

  virtual LogicalResult
  verifyTensorLayout(Attribute layout, RankedTensorType type, Operation *op,
                     function_ref<InFlightDiagnostic()> emitError) const = 0;

  virtual LogicalResult
  verifyMemDescLayout(Attribute layout, Type type, Operation *op,
                      function_ref<InFlightDiagnostic()> emitError) const = 0;
};

// The order and per-thread vector Coalesce gives an NPOT dot operand's load,
// and the stages the target's pipeliner copies it to shared memory in (0 when
// it is not copied async).
struct NpotDotOperandAccess {
  SmallVector<unsigned> order;
  unsigned vector;
  unsigned asyncStages;
};

// The stages the pipeliner copies `load` to shared memory in: its loop's
// tt.num_stages, else `numStages`. It copies only loads in multi-stage loops,
// and only when `useAsyncCopy`; else 0.
unsigned getNpotAsyncCopyStages(LoadOp load, int numStages, bool useAsyncCopy);

class ModuleAxisInfoAnalysis;

// Implemented by the dialect of a target's MMA ops. The pad pass and the
// target's lowering ask the one whose prefix matches ttg.target.
class NpotTargetLegality : public DialectInterface::Base<NpotTargetLegality> {
public:
  NpotTargetLegality(Dialect *dialect) : Base(dialect) {}

  // The ttg.target prefix, e.g. "cuda" or "hip".
  virtual StringRef getTargetPrefix() const = 0;

  // Why `dot` can't be exact on `target` with `numWarps` warps, or
  // std::nullopt. `layout` is the mixed-radix layout of the dot's first NPOT
  // operand; `nonKDim` is the MMA M/N size the target's dot pass enforces, 0
  // if none.
  virtual std::optional<std::string>
  getDotUnsupportedReason(Operation *dot, const LinearLayout &layout,
                          StringRef target, int numWarps, int nonKDim,
                          int numStages, bool useAsyncCopy) const = 0;

  // Why an exact `dot` is slower than padded on `target` when its A and B are
  // accessed as `operands` say, or std::nullopt. `nonKDim` is as above.
  virtual std::optional<std::string>
  getDotSlowReason(Operation *dot, ArrayRef<NpotDotOperandAccess> operands,
                   int numWarps, int threadsPerWarp, int nonKDim,
                   StringRef target) const {
    return std::nullopt;
  }

  // Whether `dot`'s pow2 tile if `padded`, else its exact tile, exceeds the
  // target's register budget with `numWarps` warps; false without a model.
  virtual bool dotExceedsRegisterBudget(Operation *dot, bool padded,
                                        int numWarps, int numStages,
                                        bool useAsyncCopy,
                                        ModuleAxisInfoAnalysis &axisInfo,
                                        StringRef target) const {
    return false;
  }

  // Why a global-to-shared async `copy` of mixed-radix `layout` can't lower on
  // `target`, or std::nullopt.
  virtual std::optional<std::string>
  getAsyncCopyUnsupportedReason(Operation *copy, const LinearLayout &layout,
                                StringRef target) const = 0;

  // Why tensor descriptor `op` can't move its tile, of mixed-radix `layout`, on
  // `target`, or std::nullopt.
  virtual std::optional<std::string>
  getDescriptorUnsupportedReason(Operation *op, const LinearLayout &layout,
                                 StringRef target) const = 0;
};

// The ttg.target of `op`'s module, or "" if it has none.
StringRef getModuleTarget(Operation *op);

// Why the NpotTargetLegality matching `target` rejects `layout` at `nonKDim`,
// or std::nullopt; without one the dot isn't supported.
std::optional<std::string>
getNpotDotUnsupportedReason(Operation *dot, const LinearLayout &layout,
                            StringRef target, int numWarps, int nonKDim,
                            int numStages, bool useAsyncCopy);

// The same for the target's cost of an exact `dot` (see getDotSlowReason).
std::optional<std::string>
getNpotDotSlowReason(Operation *dot, ArrayRef<NpotDotOperandAccess> operands,
                     int numWarps, int threadsPerWarp, int nonKDim,
                     StringRef target);

// The same for whether `dot` exceeds the register budget (see
// dotExceedsRegisterBudget); false without an MMA target.
bool npotDotExceedsRegisterBudget(Operation *dot, bool padded, int numWarps,
                                  int numStages, bool useAsyncCopy,
                                  ModuleAxisInfoAnalysis &axisInfo,
                                  StringRef target);

// The same for a global-to-shared async `copy` of mixed-radix `layout`.
std::optional<std::string>
getNpotAsyncCopyUnsupportedReason(Operation *copy, const LinearLayout &layout);

// Whether store `op` takes getMixedRadixVector's predicated vector: unless its
// value is computed elementwise from a tt.load (also through control flow),
// whose layout a wider store would have to convert from.
bool npotStoreTakesPredicatedVector(Operation *op);

// The same for a tensor descriptor op on `target`.
std::optional<std::string>
getNpotDescriptorUnsupportedReason(Operation *op, const LinearLayout &layout,
                                   StringRef target);

// Descriptor gather and scatter have restrictions on the tile sizes.
LogicalResult verifyGatherScatterResultType(Operation *op,
                                            ShapedType resultType,
                                            ShapedType indicesType);
LogicalResult verifyGatherScatterOp(Operation *op, ShapedType blockType,
                                    ShapedType resultType,
                                    ShapedType indicesType);
LogicalResult verifyDescriptorLoadStoreOp(Operation *op,
                                          TensorDescInterface desc,
                                          ShapedType tensor);

// True for the MXFP6 scale element types (OCP FP6 e2m3/e3m2), which share
// the dense-packed K contract in the scaled-dot verifiers.
inline bool isMXFP6ScaleType(ScaleDotElemType type) {
  return type == ScaleDotElemType::E2M3 || type == ScaleDotElemType::E3M2;
}

LogicalResult deduceScaleFactor(ArrayRef<int64_t> lhsShape,
                                std::optional<ArrayRef<int64_t>> lhsScaleShape,
                                ScaleDotElemType lhsFormat, bool lhsKPack,
                                ArrayRef<int64_t> rhsShape,
                                std::optional<ArrayRef<int64_t>> rhsScaleShape,
                                ScaleDotElemType rhsFormat, bool rhsKPack,
                                int32_t &scaleFactor, std::string &errMsg);

} // namespace triton
} // namespace mlir

#endif // TRITON_IR_DIALECT_H_
