#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Interfaces/InferTypeOpInterface.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Support/LLVM.h"
#include "third_party/amd/include/Dialect/TritonAMDGPU/IR/Dialect.h"
#include "tlx/dialect/include/IR/Dialect.h"
#include "tlx/dialect/include/Transforms/Passes.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/Triton/IR/Utility.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/Transforms/PipeliningUtility.h"
#include "triton/Dialect/TritonNvidiaGPU/IR/Dialect.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/Support/LogicalResult.h"

namespace ttg = mlir::triton::gpu;
namespace ttng = mlir::triton::nvidia_gpu;

namespace mlir::triton::tlx {

#define GEN_PASS_DEF_TRITONTLXFIXUP
#include "tlx/dialect/include/Transforms/Passes.h.inc"

static SmallVector<int32_t> invertPermutation(ArrayRef<int32_t> order) {
  SmallVector<int32_t> inverse(order.size());
  for (auto [i, dim] : llvm::enumerate(order))
    inverse[dim] = i;
  return inverse;
}

// ---------------------------------------------------------------------------
// Placeholder (no_verify) layout propagation across encoding-uniform ops.
//
// tlx.local_load(layout=...) pins a #tlx.no_verify_layout<#linear> encoding on
// its result already in TTIR. Triton ops (broadcast/expand_dims/reduce/reshape)
// verify layouts through the DialectInferLayoutInterface, which honors
// no_verify (see verifyLayoutsAreEqual). But upstream MLIR arith/math
// elementwise ops (addf, mulf, select, cmpf, truncf, fma, ...) use the generic
// SameOperandsAndResultType-style verifier that compares tensor encodings
// literally and ignores no_verify. So when a pinned tensor meets a
// null-encoded, same-shape sibling at one of those ops, make_ttir's verifier
// would reject the module -- before the real layout resolution
// (tlx-propagate-layout / tlx-resolve-placeholder-layouts) runs in make_ttgir.
//
// This runs first in make_ttir (before the verifier) and stamps the placeholder
// encoding onto every same-shape operand/result of such ops so the module stays
// verifiable. The concrete layout is still resolved later.
static bool isEncodingUniformArithOp(Operation *op) {
  if (isa<arith::ConstantOp>(op))
    return false;
  if (!op->hasTrait<mlir::OpTrait::SameOperandsAndResultType>() &&
      !isa<arith::SelectOp, arith::CmpFOp, arith::CmpIOp, arith::ExtFOp,
           arith::TruncFOp, arith::ExtUIOp, arith::ExtSIOp, arith::TruncIOp,
           arith::SIToFPOp, arith::FPToSIOp, arith::BitcastOp>(op))
    return false;

  ArrayRef<int64_t> shape;
  bool haveShape = false;
  auto hasSameShape = [&](Type type) {
    auto tensorType = dyn_cast<RankedTensorType>(type);
    if (!tensorType)
      return true;
    if (!haveShape) {
      shape = tensorType.getShape();
      haveShape = true;
      return true;
    }
    return tensorType.getShape() == shape;
  };
  return llvm::all_of(op->getOperandTypes(), hasSameShape) &&
         llvm::all_of(op->getResultTypes(), hasSameShape) && haveShape;
}

static bool hasSameOperandsEncodingTrait(Operation *op) {
  return op->hasTrait<mlir::OpTrait::SameOperandsEncoding>() ||
         op->hasTrait<mlir::OpTrait::SameLoadStoreOperandsEncoding>();
}

static bool hasSameOperandsAndResultEncodingTrait(Operation *op) {
  return op->hasTrait<mlir::OpTrait::SameOperandsAndResultEncoding>() ||
         op->hasTrait<mlir::OpTrait::SameLoadStoreOperandsAndResultEncoding>();
}

static bool isPlaceholderEncoding(Attribute enc) {
  if (!enc)
    return false;
  // The deferred pin is marked by #tlx.no_verify_layout, which may be the top
  // wrapper (no_verify<user_layout<L>>), nested under user_layout (SMEM pin:
  // user_layout<no_verify<L>>), or nested inside a ttg encoding produced by
  // inference -- e.g. a reduce result slice<parent=no_verify<...>>. Scan the
  // whole attribute tree for no_verify. Deliberately keyed on no_verify (not a
  // bare user_layout) so a user_layout-only pin (which is not a deferred
  // placeholder) is left untouched by this fixup.
  if (hasNoVerifyLayout(enc))
    return true;
  bool found = false;
  enc.walkImmediateSubElements(
      [&](Attribute sub) { found |= isPlaceholderEncoding(sub); }, [](Type) {});
  return found;
}

static bool haveSamePhysicalLayout(RankedTensorType lhs, RankedTensorType rhs) {
  return lhs.getShape() == rhs.getShape() &&
         ttg::toLinearLayout(lhs) == ttg::toLinearLayout(rhs);
}

static bool isConcreteDistributed(Type ty) {
  auto tensorTy = dyn_cast<RankedTensorType>(ty);
  Attribute enc = tensorTy ? tensorTy.getEncoding() : Attribute();
  return enc && !hasNoVerifyLayout(enc) &&
         isa<ttg::DistributedEncodingTrait>(enc);
}

// Select the concrete type shared by one logical carried value and validate
// that every linked edge has the same tensor payload. The operation-specific
// reconcilers below still own edge mutation because SCF operations expose
// different carrier topologies and ttg.warp_predicate is not a
// RegionBranchOpInterface.
static LogicalResult findConcreteCarriedType(ArrayRef<Value> linked,
                                             Operation *owner,
                                             StringRef valueName,
                                             Type &target) {
  target = {};
  for (Value value : linked) {
    Type candidate = value.getType();
    if (!isConcreteDistributed(candidate))
      continue;
    if (target && target != candidate)
      return owner->emitError()
             << "conflicting concrete layouts for " << valueName;
    target = candidate;
  }
  if (!target)
    return success();

  auto targetTy = cast<RankedTensorType>(target);
  for (Value value : linked) {
    auto valueTy = dyn_cast<RankedTensorType>(value.getType());
    if (!valueTy || valueTy.getShape() != targetTy.getShape() ||
        valueTy.getElementType() != targetTy.getElementType())
      return owner->emitError()
             << valueName << " has inconsistent tensor payload type";
  }
  return success();
}

static bool retypeWithEncoding(Value v, Attribute enc) {
  auto t = dyn_cast<RankedTensorType>(v.getType());
  if (!t || t.getEncoding() == enc)
    return false;
  auto newTy = RankedTensorType::get(t.getShape(), t.getElementType(), enc);
  // A tensor arith.constant carries its type in the value attr too; rebuild it.
  if (auto cst = v.getDefiningOp<arith::ConstantOp>()) {
    if (auto dense = dyn_cast<DenseElementsAttr>(cst.getValue()))
      if (dense.isSplat())
        cst.setValueAttr(
            DenseElementsAttr::get(newTy, dense.getSplatValue<Attribute>()));
  }
  v.setType(newTy);
  return true;
}

// Inference here is a trial: a mismatch only means this handler cannot repair
// the op, and the module verifier will report anything still inconsistent.
// Don't let the trial's own diagnostic fail the pass.
template <typename Fn>
static auto trialInference(MLIRContext *ctx, Fn &&fn) -> decltype(fn()) {
  ScopedDiagnosticHandler handler(ctx, [](Diagnostic &) { return success(); });
  return fn();
}

// Whether stamping one result of `op` can contradict the op itself. A result
// inferred from still-unencoded operands (tt.reduce, tt.dot, tt.gather) or
// coupled to a sibling (tt.split) has no repair in the fixpoint below, and
// tt.join and ttg.local_gather verify their results against their operands
// without declaring an inference interface. The ops the fixpoint does repair
// are the exceptions:
// encoding-uniform and same-encoding ops propagate the encoding to their
// operands, expand_dims and trans reflect it through the view, and carried
// values each have an independent domain. Everything else with one tensor
// result (tl.arange, local_load, broadcast, reshape, ...) either chooses its
// layout freely or defers placeholder verification, so it can take the stamp.
static bool producerResultIsInferredOrCoupled(Operation *op) {
  if (!op || isEncodingUniformArithOp(op) ||
      hasSameOperandsAndResultEncodingTrait(op) ||
      isa<::mlir::triton::ExpandDimsOp, ::mlir::triton::TransOp, scf::ForOp,
          scf::WhileOp, scf::IfOp, ttg::WarpPredicateOp>(op))
    return false;
  if (isa<::mlir::triton::JoinOp, ttg::LocalGatherOp>(op) ||
      dyn_cast<InferTypeOpInterface>(op) ||
      op->getName().getStringRef() == "builtin.unrealized_conversion_cast")
    return true;
  return llvm::count_if(op->getResults(), [](Value v) {
           return isa<RankedTensorType>(v.getType());
         }) > 1;
}

// Give one call site a private copy of a shared @triton.jit helper before its
// tensor ABI is specialized.  Both concrete and deferred layout propagation
// use this path; keeping the cloning mechanics in one place also guarantees
// that their generated symbols cannot collide.
static void privatizeHelperForCall(::mlir::triton::CallOp call,
                                   ::mlir::triton::FuncOp callee,
                                   StringRef suffix,
                                   SymbolTableCollection &symbolTables) {
  auto &symbolTable = symbolTables.getSymbolTable(callee->getParentOp());
  OpBuilder b(callee);
  auto clone = cast<::mlir::triton::FuncOp>(b.clone(*callee.getOperation()));
  std::string base = (callee.getSymName() + suffix).str();
  std::string name = base;
  unsigned n = 0;
  while (symbolTable.lookup(name))
    name = base + "_" + std::to_string(n++);
  clone.setSymName(name);
  SymbolTable::setSymbolVisibility(clone, SymbolTable::Visibility::Private);
  symbolTable.insert(clone);
  call.setCalleeAttr(FlatSymbolRefAttr::get(callee.getContext(), name));
}

// Triton's Python frontend monomorphizes @triton.jit helpers with
// encoding-free tensor argument and result types. TLX primitives can
// nevertheless pass or produce concrete distributed values at a helper
// boundary (for example dot operands loaded from LDS or AMD MFMA
// accumulators). Repair that temporary ABI before the module verifier runs:
// infer helper inputs from concrete call operands, infer results from concrete
// return operands, update unreachable poison returns, and mirror the repaired
// types on calls.
static LogicalResult synchronizeConcreteHelperABI(ModuleOp mod, bool &changed) {
  // A frontend-monomorphized helper can be shared by call sites carrying
  // different concrete layouts. Privatize every concrete call while the
  // original ABI is still encoding-free; otherwise the first call would
  // specialize the shared function and make a later, equally valid layout
  // look like a conflict. Encoding-free callers retain the original.
  SmallVector<std::pair<::mlir::triton::CallOp, ::mlir::triton::FuncOp>>
      concreteClones;
  // Build the symbol-to-user index once. Calling getSymbolUses(callee, mod)
  // for each concrete call repeatedly walks the whole module and is quadratic
  // for large helper-heavy TLX kernels.
  SymbolTableCollection symbolTables;
  SymbolUserMap symbolUsers(symbolTables, mod);
  mod.walk([&](::mlir::triton::CallOp call) {
    if (!llvm::any_of(call.getOperandTypes(), isConcreteDistributed))
      return;
    auto callee = symbolTables.lookupNearestSymbolFrom<::mlir::triton::FuncOp>(
        call, call.getCalleeAttr());
    if (!callee || callee.getBody().empty())
      return;
    if (symbolUsers.getUsers(callee).size() > 1)
      concreteClones.emplace_back(call, callee);
  });
  for (auto [call, callee] : concreteClones) {
    privatizeHelperForCall(call, callee, "_tlxabi", symbolTables);
    changed = true;
  }

  bool inputConflict = false;
  mod.walk([&](::mlir::triton::CallOp call) {
    auto callee = symbolTables.lookupNearestSymbolFrom<::mlir::triton::FuncOp>(
        call, call.getCalleeAttr());
    if (!callee || callee.getBody().empty())
      return;

    SmallVector<Type> inputTypes(callee.getFunctionType().getInputs().begin(),
                                 callee.getFunctionType().getInputs().end());
    Block &entry = callee.getBody().front();
    bool signatureChanged = false;
    for (unsigned i = 0; i < call.getNumOperands() && i < inputTypes.size() &&
                         i < entry.getNumArguments();
         ++i) {
      Type actual = call.getOperand(i).getType();
      Type expected = inputTypes[i];
      Type target = isConcreteDistributed(actual)
                        ? actual
                        : (isConcreteDistributed(expected) ? expected : Type());
      if (!target)
        continue;

      auto targetTy = cast<RankedTensorType>(target);
      auto actualTy = dyn_cast<RankedTensorType>(actual);
      auto expectedTy = dyn_cast<RankedTensorType>(expected);
      if (!actualTy || !expectedTy ||
          actualTy.getShape() != targetTy.getShape() ||
          actualTy.getElementType() != targetTy.getElementType() ||
          expectedTy.getShape() != targetTy.getShape() ||
          expectedTy.getElementType() != targetTy.getElementType()) {
        call.emitError() << "helper argument " << i
                         << " has inconsistent tensor payload type";
        inputConflict = true;
        return;
      }
      if ((isConcreteDistributed(actual) && actual != target) ||
          (isConcreteDistributed(expected) && expected != target)) {
        call.emitError() << "conflicting concrete layouts for helper argument "
                         << i;
        inputConflict = true;
        return;
      }

      // A second call may still carry an encoding-free value after another
      // call specialized the shared callee. Bridge only this use instead of
      // changing the producer's type out from under its other users.
      if (actual != target) {
        OpBuilder b(call);
        Value converted = RequireLayoutOp::create(b, call.getLoc(), target,
                                                  call.getOperand(i));
        call.setOperand(i, converted);
        changed = true;
      }
      if (entry.getArgument(i).getType() != target) {
        entry.getArgument(i).setType(target);
        changed = true;
      }
      if (inputTypes[i] != target) {
        inputTypes[i] = target;
        signatureChanged = true;
      }
    }
    if (signatureChanged) {
      callee.setType(FunctionType::get(callee.getContext(), inputTypes,
                                       callee.getFunctionType().getResults()));
      changed = true;
    }
  });
  if (inputConflict)
    return failure();

  SmallVector<::mlir::triton::FuncOp> funcs;
  mod.walk([&](::mlir::triton::FuncOp func) { funcs.push_back(func); });
  for (auto func : funcs) {
    SmallVector<::mlir::triton::ReturnOp> returns;
    func.walk([&](::mlir::triton::ReturnOp ret) { returns.push_back(ret); });
    if (returns.empty() || func.getFunctionType().getNumResults() == 0)
      continue;

    SmallVector<Type> resultTypes(func.getFunctionType().getResults().begin(),
                                  func.getFunctionType().getResults().end());
    for (unsigned i = 0; i < resultTypes.size(); ++i) {
      Type target =
          isConcreteDistributed(resultTypes[i]) ? resultTypes[i] : Type();
      for (auto ret : returns) {
        if (i >= ret.getNumOperands())
          continue;
        Type candidate = ret.getOperand(i).getType();
        if (!isConcreteDistributed(candidate))
          continue;
        if (target && target != candidate)
          return ret.emitError()
                 << "conflicting concrete layouts for helper result " << i;
        target = candidate;
      }
      if (!target)
        continue;

      if (resultTypes[i] != target) {
        resultTypes[i] = target;
        changed = true;
      }
      auto targetTy = cast<RankedTensorType>(target);
      for (auto ret : returns) {
        if (i >= ret.getNumOperands())
          continue;
        Value operand = ret.getOperand(i);
        auto operandTy = dyn_cast<RankedTensorType>(operand.getType());
        if (!operandTy)
          continue;
        if (operandTy.getShape() != targetTy.getShape() ||
            operandTy.getElementType() != targetTy.getElementType())
          return ret.emitError() << "helper result " << i
                                 << " has inconsistent shape or element type";
        if (isConcreteDistributed(operandTy) && operandTy != targetTy)
          return ret.emitError()
                 << "conflicting concrete layouts for helper result " << i;
        if (operandTy != targetTy) {
          // Specialize this return edge without retyping its producer. A value
          // may also feed another result that intentionally remains
          // encoding-free (or deferred), so mutating the SSA value here can
          // silently change an unrelated result's ABI.
          OpBuilder b(ret);
          Value converted =
              RequireLayoutOp::create(b, ret.getLoc(), targetTy, operand);
          ret.setOperand(i, converted);
          changed = true;
        }
      }
    }

    if (func.getFunctionType().getResults() != ArrayRef<Type>(resultTypes)) {
      func.setType(FunctionType::get(
          func.getContext(), func.getFunctionType().getInputs(), resultTypes));
      changed = true;
    }
  }

  mod.walk([&](::mlir::triton::CallOp call) {
    auto callee = symbolTables.lookupNearestSymbolFrom<::mlir::triton::FuncOp>(
        call, call.getCalleeAttr());
    if (!callee)
      return;
    auto calleeResults = callee.getFunctionType().getResults();
    if (calleeResults.size() != call.getNumResults())
      return;
    for (unsigned i = 0; i < calleeResults.size(); ++i) {
      if (call.getResult(i).getType() != calleeResults[i]) {
        call.getResult(i).setType(calleeResults[i]);
        changed = true;
      }
    }
  });
  return success();
}

// Reconcile concrete layouts across verifier-uniform arith/math operations and
// Triton operations carrying explicit same-encoding traits.
static LogicalResult reconcileEncodingUniformOps(ModuleOp mod, bool &changed) {
  // A concrete tensor entering an encoding-uniform arith/math op fixes the
  // encoding of every same-shape tensor operand and result. The Python
  // frontend may have inferred those result types before a helper argument or
  // region edge acquired its concrete layout, so repair the op before MLIR's
  // SameOperandsAndResultType-style verifier compares the types. Bridge
  // operands per use rather than retyping their producers: one value may
  // intentionally feed consumers in different layout domains.
  bool elementwiseConflict = false;
  SmallVector<Operation *> encodingUniformOps;
  mod.walk([&](Operation *op) {
    if (isEncodingUniformArithOp(op))
      encodingUniformOps.push_back(op);
  });
  for (Operation *op : encodingUniformOps) {
    Attribute targetEncoding;
    auto inspectType = [&](Type type) {
      auto tensorTy = dyn_cast<RankedTensorType>(type);
      if (!tensorTy || !isConcreteDistributed(tensorTy))
        return;
      Attribute candidate = tensorTy.getEncoding();
      if (targetEncoding && targetEncoding != candidate) {
        op->emitError(
            "conflicting concrete layouts on encoding-uniform operation");
        elementwiseConflict = true;
        return;
      }
      targetEncoding = candidate;
    };
    for (Type type : op->getOperandTypes())
      inspectType(type);
    for (Type type : op->getResultTypes())
      inspectType(type);
    if (elementwiseConflict || !targetEncoding)
      continue;

    for (OpResult result : op->getResults()) {
      auto tensorTy = dyn_cast<RankedTensorType>(result.getType());
      if (!tensorTy || tensorTy.getEncoding() == targetEncoding)
        continue;
      result.setType(RankedTensorType::get(
          tensorTy.getShape(), tensorTy.getElementType(), targetEncoding));
      changed = true;
    }
    for (OpOperand &operand : op->getOpOperands()) {
      auto tensorTy = dyn_cast<RankedTensorType>(operand.get().getType());
      if (!tensorTy || tensorTy.getEncoding() == targetEncoding)
        continue;
      OpBuilder b(op);
      Type targetType = RankedTensorType::get(
          tensorTy.getShape(), tensorTy.getElementType(), targetEncoding);
      Value converted =
          RequireLayoutOp::create(b, op->getLoc(), targetType, operand.get());
      operand.set(converted);
      changed = true;
    }
  }
  if (elementwiseConflict)
    return failure();

  // Triton operations with an explicit same-encoding trait need the same
  // early repair. This notably covers tt.load/tt.store, whose pointer, value,
  // mask, and (for loads) result encodings must agree even though their
  // element types differ. Operand-only traits intentionally exclude results:
  // a reduction result, for example, has an inferred slice layout.
  bool traitConflict = false;
  SmallVector<Operation *> sameEncodingOps;
  mod.walk([&](Operation *op) {
    if (hasSameOperandsEncodingTrait(op) ||
        hasSameOperandsAndResultEncodingTrait(op))
      sameEncodingOps.push_back(op);
  });
  for (Operation *op : sameEncodingOps) {
    bool includeResults = hasSameOperandsAndResultEncodingTrait(op);
    Attribute targetEncoding;
    auto inspectType = [&](Type type) {
      auto tensorTy = dyn_cast<RankedTensorType>(type);
      if (!tensorTy || !isConcreteDistributed(tensorTy))
        return;
      Attribute candidate = tensorTy.getEncoding();
      if (targetEncoding && targetEncoding != candidate) {
        op->emitError(
            "conflicting concrete layouts on same-encoding operation");
        traitConflict = true;
        return;
      }
      targetEncoding = candidate;
    };
    for (Type type : op->getOperandTypes())
      inspectType(type);
    if (includeResults)
      for (Type type : op->getResultTypes())
        inspectType(type);
    if (traitConflict || !targetEncoding)
      continue;

    if (includeResults) {
      for (OpResult result : op->getResults()) {
        auto tensorTy = dyn_cast<RankedTensorType>(result.getType());
        if (!tensorTy || tensorTy.getEncoding() == targetEncoding)
          continue;
        result.setType(RankedTensorType::get(
            tensorTy.getShape(), tensorTy.getElementType(), targetEncoding));
        changed = true;
      }
    }
    for (OpOperand &operand : op->getOpOperands()) {
      auto tensorTy = dyn_cast<RankedTensorType>(operand.get().getType());
      if (!tensorTy || tensorTy.getEncoding() == targetEncoding)
        continue;
      OpBuilder b(op);
      Type targetType = RankedTensorType::get(
          tensorTy.getShape(), tensorTy.getElementType(), targetEncoding);
      Value converted =
          RequireLayoutOp::create(b, op->getLoc(), targetType, operand.get());
      operand.set(converted);
      changed = true;
    }
  }
  if (traitConflict)
    return failure();

  SmallVector<triton::amdgpu::ConcatOp> concats;
  mod.walk([&](triton::amdgpu::ConcatOp op) { concats.push_back(op); });
  for (auto op : concats) {
    if (op.getSources().empty() || op.getType().getEncoding())
      continue;
    auto sourceTy = cast<RankedTensorType>(op.getSources().front().getType());
    if (!isa_and_nonnull<ttg::DistributedEncodingTrait>(sourceTy.getEncoding()))
      continue;
    op.getResult().setType(
        op.getType().cloneWithEncoding(sourceTy.getEncoding()));
    changed = true;
  }

  // A constant-scale FP8 downcast is elementwise: its input and result share
  // one encoding. The op carries no same-encoding trait because a scale
  // operand, when present, has its own compact layout.
  SmallVector<triton::amdgpu::ScaledDowncastFp8Op> downcasts;
  mod.walk([&](triton::amdgpu::ScaledDowncastFp8Op op) {
    if (!op.getScale())
      downcasts.push_back(op);
  });
  for (auto op : downcasts) {
    auto inputTy = op.getInput().getType();
    auto outputTy = op.getOutput().getType();
    Attribute targetEncoding;
    if (isConcreteDistributed(inputTy))
      targetEncoding = inputTy.getEncoding();
    else if (isConcreteDistributed(outputTy))
      targetEncoding = outputTy.getEncoding();
    else if (inputTy.getEncoding())
      targetEncoding = inputTy.getEncoding();
    if (!targetEncoding)
      continue;
    if (outputTy.getEncoding() != targetEncoding) {
      op.getOutput().setType(outputTy.cloneWithEncoding(targetEncoding));
      changed = true;
    }
    if (inputTy.getEncoding() != targetEncoding) {
      OpBuilder b(op);
      op.getInputMutable().assign(RequireLayoutOp::create(
          b, op.getLoc(), inputTy.cloneWithEncoding(targetEncoding),
          op.getInput()));
      changed = true;
    }
  }
  return success();
}

static LogicalResult reconcileDotLayouts(ModuleOp mod, bool &changed) {
  // A concrete accumulator fixes a tt.dot result's layout. The Python
  // frontend constructs both with encoding-free types, so a helper or
  // predicated region may specialize C before D and trip DotOp's exact type
  // verifier. Mirror the accumulator type here; operand requirements are
  // synthesized later by TLXInsertRequireLayout.
  bool conflict = false;
  mod.walk([&](::mlir::triton::DotOp dot) {
    Type target = dot.getC().getType();
    if (!isConcreteDistributed(target) || dot.getType() == target)
      return;
    auto targetTy = cast<RankedTensorType>(target);
    auto resultTy = dyn_cast<RankedTensorType>(dot.getType());
    if (!resultTy || resultTy.getShape() != targetTy.getShape() ||
        resultTy.getElementType() != targetTy.getElementType()) {
      dot.emitError("dot result has inconsistent accumulator payload type");
      conflict = true;
      return;
    }
    if (isConcreteDistributed(resultTy) && resultTy != targetTy) {
      dot.emitError("dot result conflicts with concrete accumulator layout");
      conflict = true;
      return;
    }
    dot.getResult().setType(targetTy);
    changed = true;
  });
  return success(!conflict);
}

// Reconcile concrete tensor types across the carried-value domains of the SCF
// RegionBranch operations emitted by the Python frontend. The adapters remain
// explicit because scf.while has two independently typed domains and each SCF
// operation exposes different mutable incoming edges.
static LogicalResult reconcileRegionCarriedLayouts(ModuleOp mod,
                                                   bool &changed) {
  // Repair all four pieces of each scf.for-carried value together: init,
  // iter-arg, yield, and result.
  SmallVector<scf::ForOp> loops;
  mod.walk([&](scf::ForOp forOp) { loops.push_back(forOp); });
  for (scf::ForOp forOp : loops) {
    Block *body = forOp.getBody();
    auto yield =
        body ? dyn_cast<scf::YieldOp>(body->getTerminator()) : scf::YieldOp();
    unsigned numCarried = forOp.getNumRegionIterArgs();
    if (!yield || forOp.getInitArgs().size() != numCarried ||
        forOp.getNumResults() != numCarried ||
        yield.getNumOperands() != numCarried)
      continue;
    for (unsigned i = 0; i < numCarried; ++i) {
      SmallVector<Value> linked{
          forOp.getInitArgs()[i],
          forOp.getRegionIterArg(i),
          yield.getOperand(i),
          forOp.getResult(i),
      };
      Type target;
      std::string valueName = "loop-carried value " + std::to_string(i);
      if (failed(findConcreteCarriedType(linked, forOp, valueName, target)))
        return failure();
      if (!target)
        continue;

      Value init = forOp.getInitArgs()[i];
      if (init.getType() != target) {
        OpBuilder b(forOp);
        Value converted =
            RequireLayoutOp::create(b, forOp.getLoc(), target, init);
        forOp.setOperand(forOp.getNumControlOperands() + i, converted);
        changed = true;
      }
      if (forOp.getRegionIterArg(i).getType() != target) {
        forOp.getRegionIterArg(i).setType(target);
        changed = true;
      }
      Value yielded = yield.getOperand(i);
      if (yielded.getType() != target) {
        OpBuilder b(yield);
        Value converted =
            RequireLayoutOp::create(b, yield.getLoc(), target, yielded);
        yield.setOperand(i, converted);
        changed = true;
      }
      if (forOp.getResult(i).getType() != target) {
        forOp.getResult(i).setType(target);
        changed = true;
      }
    }
  }

  // scf.while has two independently typed loop-carried domains. The op inits,
  // before-region arguments, and after-region yield operands share one type;
  // the condition arguments, after-region arguments, and op results share
  // another. Keep each domain internally consistent without assuming that the
  // before and after types are equal.
  SmallVector<scf::WhileOp> whileOps;
  mod.walk([&](scf::WhileOp whileOp) { whileOps.push_back(whileOp); });
  for (scf::WhileOp whileOp : whileOps) {
    if (!whileOp.getBefore().hasOneBlock() || !whileOp.getAfter().hasOneBlock())
      continue;
    auto condition =
        dyn_cast<scf::ConditionOp>(whileOp.getBefore().front().getTerminator());
    auto yield =
        dyn_cast<scf::YieldOp>(whileOp.getAfter().front().getTerminator());
    unsigned numBefore = whileOp.getInits().size();
    unsigned numAfter = whileOp.getNumResults();
    if (!condition || !yield ||
        whileOp.getBeforeArguments().size() != numBefore ||
        yield.getNumOperands() != numBefore ||
        condition.getArgs().size() != numAfter ||
        whileOp.getAfterArguments().size() != numAfter)
      continue;

    for (unsigned i = 0; i < numBefore; ++i) {
      Value init = whileOp.getInits()[i];
      BlockArgument beforeArg = whileOp.getBeforeArguments()[i];
      Value yielded = yield.getOperand(i);
      Type target;
      std::string valueName = "while-before-carried value " + std::to_string(i);
      if (failed(findConcreteCarriedType({init, beforeArg, yielded}, whileOp,
                                         valueName, target)))
        return failure();
      if (!target)
        continue;
      if (init.getType() != target) {
        OpBuilder b(whileOp);
        Value converted =
            RequireLayoutOp::create(b, whileOp.getLoc(), target, init);
        whileOp->setOperand(i, converted);
        changed = true;
      }
      if (beforeArg.getType() != target) {
        beforeArg.setType(target);
        changed = true;
      }
      if (yielded.getType() != target) {
        OpBuilder b(yield);
        Value converted =
            RequireLayoutOp::create(b, yield.getLoc(), target, yielded);
        yield->setOperand(i, converted);
        changed = true;
      }
    }

    for (unsigned i = 0; i < numAfter; ++i) {
      Value forwarded = condition.getArgs()[i];
      BlockArgument afterArg = whileOp.getAfterArguments()[i];
      Value result = whileOp.getResult(i);
      Type target;
      std::string valueName = "while-after-carried value " + std::to_string(i);
      if (failed(findConcreteCarriedType({forwarded, afterArg, result}, whileOp,
                                         valueName, target)))
        return failure();
      if (!target)
        continue;
      if (forwarded.getType() != target) {
        OpBuilder b(condition);
        Value converted =
            RequireLayoutOp::create(b, condition.getLoc(), target, forwarded);
        condition->setOperand(i + 1, converted);
        changed = true;
      }
      if (afterArg.getType() != target) {
        afterArg.setType(target);
        changed = true;
      }
      if (result.getType() != target) {
        result.setType(target);
        changed = true;
      }
    }
  }

  // Keep scf.if result and yield edges in the same concrete layout domain.
  SmallVector<scf::IfOp> ifOps;
  mod.walk([&](scf::IfOp ifOp) { ifOps.push_back(ifOp); });
  for (scf::IfOp ifOp : ifOps) {
    if (ifOp.getNumResults() == 0 || !ifOp.getThenRegion().hasOneBlock() ||
        !ifOp.getElseRegion().hasOneBlock())
      continue;
    auto thenYield =
        dyn_cast<scf::YieldOp>(ifOp.getThenRegion().front().getTerminator());
    auto elseYield =
        dyn_cast<scf::YieldOp>(ifOp.getElseRegion().front().getTerminator());
    if (!thenYield || !elseYield ||
        thenYield.getNumOperands() != ifOp.getNumResults() ||
        elseYield.getNumOperands() != ifOp.getNumResults())
      continue;
    for (unsigned i = 0; i < ifOp.getNumResults(); ++i) {
      SmallVector<Value> linked{
          ifOp.getResult(i),
          thenYield.getOperand(i),
          elseYield.getOperand(i),
      };
      Type target;
      std::string valueName = "branch result " + std::to_string(i);
      if (failed(findConcreteCarriedType(linked, ifOp, valueName, target)))
        return failure();
      if (!target)
        continue;

      if (ifOp.getResult(i).getType() != target) {
        ifOp.getResult(i).setType(target);
        changed = true;
      }
      auto repairYield = [&](scf::YieldOp yield) {
        if (yield.getOperand(i).getType() == target)
          return;
        OpBuilder b(yield);
        Value converted = RequireLayoutOp::create(b, yield.getLoc(), target,
                                                  yield.getOperand(i));
        yield->setOperand(i, converted);
        changed = true;
      };
      repairYield(thenYield);
      repairYield(elseYield);
    }
  }
  return success();
}

static LogicalResult reconcileWarpPredicateLayouts(ModuleOp mod,
                                                   bool &changed) {
  // A warp-predicate result is a lane-wise merge of its init and yielded
  // value. If either edge acquires a concrete distributed layout through a
  // helper ABI or an explicit require_layout, repair all three types before
  // the TTIR verifier runs. The region captures its values rather than using
  // block arguments, so only the init/result/yield triple is linked here.
  SmallVector<ttg::WarpPredicateOp> predicates;
  mod.walk([&](ttg::WarpPredicateOp op) { predicates.push_back(op); });
  for (ttg::WarpPredicateOp predicateOp : predicates) {
    // Fixup runs before the module verifier. Leave malformed regions for the
    // op verifier instead of dereferencing an absent or multi-block body.
    if (!predicateOp.getRegion().hasOneBlock())
      continue;
    auto yield = dyn_cast<ttg::PredicateYieldOp>(
        predicateOp.getRegion().front().getTerminator());
    if (!yield ||
        predicateOp.getInits().size() != predicateOp.getNumResults() ||
        yield.getNumOperands() != predicateOp.getNumResults())
      continue;
    for (unsigned i = 0; i < predicateOp.getNumResults(); ++i) {
      SmallVector<Value> linked{
          predicateOp.getInits()[i],
          predicateOp.getResult(i),
          yield.getValues()[i],
      };
      Type target;
      std::string valueName = "predicated value " + std::to_string(i);
      if (failed(
              findConcreteCarriedType(linked, predicateOp, valueName, target)))
        return failure();
      if (!target)
        continue;

      Value init = predicateOp.getInits()[i];
      if (init.getType() != target) {
        OpBuilder b(predicateOp);
        Value converted =
            RequireLayoutOp::create(b, predicateOp.getLoc(), target, init);
        predicateOp->setOperand(i + 1, converted);
        changed = true;
      }
      if (predicateOp.getResult(i).getType() != target) {
        predicateOp.getResult(i).setType(target);
        changed = true;
      }
      Value yielded = yield.getValues()[i];
      if (yielded.getType() != target) {
        OpBuilder b(yield);
        Value converted =
            RequireLayoutOp::create(b, yield.getLoc(), target, yielded);
        yield->setOperand(i, converted);
        changed = true;
      }
    }
  }
  return success();
}

static LogicalResult reconcileConcreteLayouts(ModuleOp mod) {
  bool changed = true;
  unsigned iteration = 0;
  constexpr unsigned kMaxIterations = 64;
  while (changed) {
    changed = false;
    if (++iteration > kMaxIterations)
      return mod.emitError(
          "TLX concrete layout reconciliation did not converge");
    if (failed(synchronizeConcreteHelperABI(mod, changed)) ||
        failed(reconcileEncodingUniformOps(mod, changed)) ||
        failed(reconcileDotLayouts(mod, changed)) ||
        failed(reconcileRegionCarriedLayouts(mod, changed)) ||
        failed(reconcileWarpPredicateLayouts(mod, changed)))
      return failure();
  }
  return success();
}

static void appendForwardedValues(OpOperand &use,
                                  SmallVectorImpl<Value> &worklist) {
  Operation *user = use.getOwner();
  if (auto yield = dyn_cast<scf::YieldOp>(user)) {
    unsigned index = use.getOperandNumber();
    Operation *parent = yield->getParentOp();
    if (auto ifOp = dyn_cast<scf::IfOp>(parent)) {
      if (index < ifOp.getNumResults())
        worklist.push_back(ifOp.getResult(index));
    } else if (auto forOp = dyn_cast<scf::ForOp>(parent)) {
      if (index < forOp.getNumResults()) {
        worklist.push_back(forOp.getRegionIterArg(index));
        worklist.push_back(forOp.getResult(index));
      }
    } else if (auto whileOp = dyn_cast<scf::WhileOp>(parent)) {
      if (index < whileOp.getBeforeArguments().size())
        worklist.push_back(whileOp.getBeforeArguments()[index]);
    }
    return;
  }
  if (auto condition = dyn_cast<scf::ConditionOp>(user)) {
    unsigned index = use.getOperandNumber();
    auto whileOp = condition->getParentOfType<scf::WhileOp>();
    if (whileOp && index > 0) {
      --index;
      if (index < whileOp.getAfterArguments().size() &&
          index < whileOp.getNumResults()) {
        worklist.push_back(whileOp.getAfterArguments()[index]);
        worklist.push_back(whileOp.getResult(index));
      }
    }
    return;
  }
  if (auto forOp = dyn_cast<scf::ForOp>(user)) {
    unsigned index = use.getOperandNumber();
    if (index >= forOp.getNumControlOperands()) {
      index -= forOp.getNumControlOperands();
      if (index < forOp.getNumRegionIterArgs()) {
        worklist.push_back(forOp.getRegionIterArg(index));
        worklist.push_back(forOp.getResult(index));
      }
    }
    return;
  }
  if (auto whileOp = dyn_cast<scf::WhileOp>(user)) {
    unsigned index = use.getOperandNumber();
    if (index < whileOp.getBeforeArguments().size())
      worklist.push_back(whileOp.getBeforeArguments()[index]);
    return;
  }
  // An scf.if operand is its condition, not a value forwarded to its results.
  // An explicit release ends the pinned value's provenance by definition.
  if (isa<scf::IfOp, ReleaseLayoutOp>(user) || !isMemoryEffectFree(user))
    return;
  for (Value result : user->getResults())
    if (isa<RankedTensorType>(result.getType()))
      worklist.push_back(result);
}

static SmallVector<Value> collectForwardedValues(Value root) {
  SmallVector<Value> worklist{root};
  SmallVector<Value> visited;
  while (!worklist.empty()) {
    Value value = worklist.pop_back_val();
    if (llvm::is_contained(visited, value))
      continue;
    visited.push_back(value);
    for (OpOperand &use : value.getUses())
      appendForwardedValues(use, worklist);
  }
  return visited;
}

static bool flowsPreservingEncodingToValue(Value root, Value target) {
  SmallVector<Value> worklist{root};
  SmallVector<Value> visited;
  while (!worklist.empty()) {
    Value value = worklist.pop_back_val();
    if (llvm::is_contained(visited, value))
      continue;
    visited.push_back(value);
    if (value == target)
      return true;

    for (OpOperand &use : value.getUses()) {
      Operation *user = use.getOwner();
      if (isa<scf::YieldOp, scf::ForOp>(user)) {
        appendForwardedValues(use, worklist);
        continue;
      }
      if (!isEncodingUniformArithOp(user) &&
          !hasSameOperandsAndResultEncodingTrait(user))
        continue;
      for (Value result : user->getResults())
        if (isa<RankedTensorType>(result.getType()))
          worklist.push_back(result);
    }
  }
  return false;
}

// Upstream #11759 lets a broadcast result carry a concrete layout where the
// frontend then inserts an unrealized_conversion_cast to satisfy a pinned
// elementwise op's same-type constraint (e.g. blocked -> no_verify<mfma> on
// an accumulator scale). convert_to_ttgpuir has no materialization callback
// that produces or consumes the TLX wrapper, so the cast survives conversion
// and fails the pass manager. Replace such casts with an opaque
// ttg.require_layout: it survives conversion as the durable boundary that
// tlx-resolve-placeholder-layouts strips (making both sides concrete) before
// tlx-finalize-user-layouts lowers it to a convert_layout. Casts with a null
// side keep today's behavior (the converter materializes unencoded sources
// freely); only concrete-vs-wrapper pairs are bridged.
static bool replaceWrapperSpanningCasts(ModuleOp mod) {
  SmallVector<Operation *> casts;
  mod.walk([&](Operation *op) {
    if (op->getName().getStringRef() != "builtin.unrealized_conversion_cast")
      return;
    if (op->getNumOperands() != 1 || op->getNumResults() != 1)
      return;
    auto srcType = dyn_cast<RankedTensorType>(op->getOperand(0).getType());
    auto dstType = dyn_cast<RankedTensorType>(op->getResult(0).getType());
    if (!srcType || !dstType || srcType == dstType)
      return;
    if (srcType.getShape() != dstType.getShape() ||
        srcType.getElementType() != dstType.getElementType())
      return;
    Attribute srcEnc = srcType.getEncoding();
    Attribute dstEnc = dstType.getEncoding();
    if (!srcEnc || !dstEnc)
      return;
    if (!isPlaceholderEncoding(srcEnc) && !isPlaceholderEncoding(dstEnc))
      return;
    casts.push_back(op);
  });
  if (casts.empty())
    return false;
  OpBuilder builder(mod.getContext());
  for (Operation *op : casts) {
    builder.setInsertionPoint(op);
    Value boundary = ttg::RequireLayoutOp::create(
        builder, op->getLoc(), op->getResult(0).getType(), op->getOperand(0));
    op->getResult(0).replaceAllUsesWith(boundary);
    op->erase();
  }
  return true;
}

static LogicalResult reconcileVerifierLayouts(ModuleOp mod) {
  bool conflict = false;
  SymbolTableCollection symbolTables;
  // Concrete tlx.require_layout results are explicit local ownership anchors.
  // Track only those anchors and the encoding-uniform results derived from
  // them: an arbitrary concrete tensor type selected elsewhere in TTIR is not
  // authority to retag its producer graph.
  llvm::DenseSet<Value> concreteLayoutAnchors;
  mod.walk([&](RequireLayoutOp op) {
    auto type = dyn_cast<RankedTensorType>(op.getType());
    if (type && type.getEncoding() &&
        !isPlaceholderEncoding(type.getEncoding()))
      concreteLayoutAnchors.insert(op.getResult());
  });
  // Placeholders this fixpoint stamped on an unencoded producer to satisfy
  // one consumer, plus values derived only from those stamps. They are not
  // user pins: the value itself was never pinned, so a later consumer that
  // wants a different layout bridges its own use instead of conflicting with
  // the first consumer's choice. Keeping the stamp (rather than bridging
  // every shared value) is what lets a producer such as tl.arange adopt the
  // pin in place, with no layout conversion, even when another use reads it.
  llvm::DenseSet<Value> provisionalLayouts;
  auto retypeTracked = [&](Value v, Attribute enc, bool provisional) {
    bool retyped = retypeWithEncoding(v, enc);
    if (provisional && isPlaceholderEncoding(enc))
      provisionalLayouts.insert(v);
    else
      provisionalLayouts.erase(v);
    return retyped;
  };
  // Find a placeholder encoding among a set of linked values (values an op
  // requires to share one encoding). A real pin wins over a provisional
  // stamp. If two of them carry *different* pinned placeholders, that is a
  // user error (two conflicting tlx.local_load(layout=) pins meeting on one
  // op) -- report it instead of silently retagging one.
  auto findPlaceholder = [&](ArrayRef<Value> vs, Operation *op,
                             bool *provisional = nullptr) -> Attribute {
    Attribute enc;
    RankedTensorType selectedType;
    bool selectedProvisional = false;
    for (bool wantProvisional : {false, true}) {
      for (Value v : vs) {
        if (provisionalLayouts.contains(v) != wantProvisional)
          continue;
        auto t = dyn_cast<RankedTensorType>(v.getType());
        if (!t || !isPlaceholderEncoding(t.getEncoding()))
          continue;
        if (!wantProvisional && enc && enc != t.getEncoding() &&
            !haveSamePhysicalLayout(selectedType, t)) {
          op->emitError(
              "conflicting user-pinned layouts meet on this operation; "
              "insert tlx.release_layout to reconcile them before "
              "combining");
          conflict = true;
          return enc;
        }
        if (!enc) {
          enc = t.getEncoding();
          selectedType = t;
          selectedProvisional = wantProvisional;
        }
      }
      if (enc)
        break;
    }
    if (provisional)
      *provisional = selectedProvisional;
    return enc;
  };

  // Find the concrete layout required by an explicitly anchored value in an
  // encoding-uniform operation. Two distinct anchors are an ambiguous source
  // contract: neither one may silently override the other.
  auto findConcreteAnchor = [&](ArrayRef<Value> vs,
                                Operation *op) -> Attribute {
    Attribute enc;
    for (Value v : vs) {
      if (!concreteLayoutAnchors.contains(v))
        continue;
      auto type = cast<RankedTensorType>(v.getType());
      Attribute candidate = type.getEncoding();
      if (enc && enc != candidate) {
        op->emitError("conflicting explicit layouts meet on this operation; "
                      "insert tlx.release_layout before combining them");
        conflict = true;
        return {};
      }
      enc = candidate;
    }
    return enc;
  };

  bool changed = true;
  unsigned iter = 0;
  constexpr unsigned kMaxIter = 1000;
  // Give a linked value the placeholder encoding. Values defined by
  // arith.constant or tt.call cannot be retyped in place (rebuilding a
  // constant's value attr, or a call result bound to the callee signature,
  // leaves the IR inconsistent once resolve strips the wrapper), nor can a
  // select condition's producer -- bridge those to the consumer with a
  // require_layout convert. Block arguments, values that already have an
  // encoding, results the producer infers or couples to a sibling, and uses
  // for which the caller sets `forceBridge` are bridged the same way. Only an
  // unencoded value whose producer the fixpoint can repair, or which chooses
  // its layout freely, is retyped directly, and that stamp stays provisional
  // so another use wanting a different layout bridges instead of
  // conflicting. `user`/`operandIdx` identify the use to rewrite in the
  // bridge case.
  auto bridgeOrRetype = [&](Value v, Attribute enc, Operation *user,
                            unsigned operandIdx, bool forceBridge = false) {
    auto t = dyn_cast<RankedTensorType>(v.getType());
    if (!t || t.getEncoding() == enc)
      return;
    bool isConst = v.getDefiningOp<arith::ConstantOp>() != nullptr;
    bool isCall = v.getDefiningOp<::mlir::triton::CallOp>() != nullptr;
    // A function block argument belongs to the helper ABI. Retyping it from a
    // single internal use leaves the function signature (and every other call
    // site) inconsistent. Keep the ABI neutral and bridge only this use, just
    // as for call results and constants.
    bool isBlockArgument = isa<BlockArgument>(v);
    // A value that already has an encoding keeps the spelling its producer
    // gave it: a tt.dot result must match its accumulator, a view result is
    // inferred from its source, and a tlx.require_layout result is what the
    // user asked for. Retyping it is undone on the next iteration or
    // overrides the user's request, so bridge only this use. The same goes
    // for an unencoded result that inference or a sibling result has already
    // spoken for, even though no encoding shows it yet.
    bool hasEncoding = t.getEncoding() != nullptr;
    bool inferredOrCoupled =
        producerResultIsInferredOrCoupled(v.getDefiningOp());
    if (forceBridge || isConst || isCall || isBlockArgument || hasEncoding ||
        inferredOrCoupled) {
      OpBuilder b(user);
      auto convTy =
          RankedTensorType::get(t.getShape(), t.getElementType(), enc);
      Value conv = RequireLayoutOp::create(b, user->getLoc(), convTy, v);
      user->setOperand(operandIdx, conv);
      changed = true;
      return;
    }
    changed |= retypeTracked(v, enc, /*provisional=*/true);
  };
  while (changed) {
    changed = false;
    if (++iter > kMaxIter) {
      mod.emitError("TLX verifier layout reconciliation exceeded iteration "
                    "limit");
      return failure();
    }

    // Frontend-inserted wrapper-spanning casts cannot survive
    // convert_to_ttgpuir (see replaceWrapperSpanningCasts); replace them
    // before any handler reads through them. Runs every iteration because a
    // null side can acquire a concrete layout mid-fixpoint.
    changed |= replaceWrapperSpanningCasts(mod);

    // A helper can establish a pin internally and return it without receiving
    // any pinned argument. The frontend still gives that helper and its call
    // sites encoding-free result types. Synchronize those result ABIs from
    // the return operands before walking calls, including flattened aggregate
    // results and unreachable poison returns. Input-driven call
    // specialization below cannot discover this case because there is no
    // placeholder on the call operands.
    SmallVector<::mlir::triton::FuncOp> funcs;
    mod.walk([&](::mlir::triton::FuncOp func) { funcs.push_back(func); });
    for (auto func : funcs) {
      SmallVector<::mlir::triton::ReturnOp> returns;
      func.walk([&](::mlir::triton::ReturnOp ret) { returns.push_back(ret); });
      if (returns.empty() || func.getFunctionType().getNumResults() == 0)
        continue;

      SmallVector<Type> resultTypes(func.getFunctionType().getResults().begin(),
                                    func.getFunctionType().getResults().end());
      bool signatureChanged = false;
      for (unsigned i = 0; i < resultTypes.size(); ++i) {
        SmallVector<Value> candidates;
        for (auto ret : returns)
          if (i < ret.getNumOperands())
            candidates.push_back(ret.getOperand(i));
        Attribute enc = findPlaceholder(candidates, func);
        if (!enc)
          continue;

        auto declared = dyn_cast<RankedTensorType>(resultTypes[i]);
        if (!declared) {
          func.emitError() << "pinned helper result " << i
                           << " is not a ranked tensor";
          conflict = true;
          continue;
        }
        Type target = RankedTensorType::get(declared.getShape(),
                                            declared.getElementType(), enc);
        for (auto ret : returns) {
          if (i >= ret.getNumOperands())
            continue;
          Value operand = ret.getOperand(i);
          auto type = dyn_cast<RankedTensorType>(operand.getType());
          if (!type || type.getShape() != declared.getShape() ||
              type.getElementType() != declared.getElementType()) {
            ret.emitError() << "pinned helper result " << i
                            << " has inconsistent tensor payload type";
            conflict = true;
            continue;
          }
          if (type.getEncoding() && type.getEncoding() != enc) {
            ret.emitError()
                << "conflicting layout for pinned helper result " << i;
            conflict = true;
            continue;
          }
          if (type != target) {
            OpBuilder b(ret);
            Value converted =
                RequireLayoutOp::create(b, ret.getLoc(), target, operand);
            ret.setOperand(i, converted);
            changed = true;
          }
        }
        if (resultTypes[i] != target) {
          resultTypes[i] = target;
          signatureChanged = true;
        }
      }
      if (signatureChanged) {
        func.setType(FunctionType::get(func.getContext(),
                                       func.getFunctionType().getInputs(),
                                       resultTypes));
        changed = true;
      }
    }
    if (conflict)
      return failure();

    // Mirror repaired helper result types onto every call before result users
    // participate in this fixpoint iteration.
    mod.walk([&](::mlir::triton::CallOp call) {
      auto callee =
          symbolTables.lookupNearestSymbolFrom<::mlir::triton::FuncOp>(
              call, call.getCalleeAttr());
      if (!callee)
        return;
      auto results = callee.getFunctionType().getResults();
      if (results.size() != call.getNumResults())
        return;
      for (unsigned i = 0; i < results.size(); ++i)
        if (call.getResult(i).getType() != results[i]) {
          call.getResult(i).setType(results[i]);
          changed = true;
        }
    });

    // tt.calls whose shared helper callee must be privatized (cloned) before it
    // can be specialized. Collected during the walk and applied afterwards, so
    // we never insert into the module while traversing it.
    SymbolUserMap symbolUsers(symbolTables, mod);
    SmallVector<::mlir::triton::CallOp> pendingClones;
    mod.walk([&](Operation *op) {
      // arith/math elementwise, select, cmp: all same-shape tensor operands and
      // results must share the encoding.
      if (isEncodingUniformArithOp(op)) {
        SmallVector<Value> linked(op->getOperands());
        linked.append(op->getResults().begin(), op->getResults().end());
        bool provisional = false;
        Attribute enc = findPlaceholder(linked, op, &provisional);
        if (enc) {
          for (Value v : op->getResults())
            changed |= retypeTracked(v, enc, provisional);
          // Bridge concrete operands at the use. View inference restores the
          // producer's encoding if we replace it with the consumer's pin.
          bool isSelect = isa<arith::SelectOp>(op);
          for (auto en : llvm::enumerate(op->getOperands())) {
            Value operand = en.value();
            auto ty = dyn_cast<RankedTensorType>(operand.getType());
            if (ty)
              bridgeOrRetype(operand, enc, op, en.index(),
                             (isSelect && en.index() == 0) ||
                                 (ty.getEncoding() &&
                                  !isPlaceholderEncoding(ty.getEncoding())));
          }
          return;
        }

        enc = findConcreteAnchor(linked, op);
        if (!enc)
          return;

        // The operation owns its result types, so carrying the anchor forward
        // is safe. Operand producers remain untouched: bridge only this use so
        // helper calls, broadcasts, and other shared values keep their own
        // contracts and normal layout propagation can later fold a free
        // conversion or materialize a real one.
        for (Value v : op->getResults())
          changed |= retypeWithEncoding(v, enc);
        for (Value v : op->getResults())
          if (isa<RankedTensorType>(v.getType()))
            concreteLayoutAnchors.insert(v);
        for (auto en : llvm::enumerate(op->getOperands()))
          bridgeOrRetype(en.value(), enc, op, en.index(),
                         /*forceBridge=*/true);
        return;
      }
      // Ops declaring a same-encoding trait keep their ranked tensor values in
      // one layout domain. Use the trait rather than an op name so helper
      // specialization works for all current and future load/store operations.
      bool sameOperands = hasSameOperandsEncodingTrait(op);
      bool sameOperandsAndResults = hasSameOperandsAndResultEncodingTrait(op);
      if (sameOperands || sameOperandsAndResults) {
        SmallVector<Value> linked;
        for (Value operand : op->getOperands())
          if (isa<RankedTensorType>(operand.getType()))
            linked.push_back(operand);
        if (sameOperandsAndResults)
          for (Value result : op->getResults())
            if (isa<RankedTensorType>(result.getType()))
              linked.push_back(result);
        bool provisional = false;
        Attribute enc = findPlaceholder(linked, op, &provisional);
        if (enc) {
          if (sameOperandsAndResults)
            for (Value result : op->getResults())
              changed |= retypeTracked(result, enc, provisional);
          for (auto indexed : llvm::enumerate(op->getOperands()))
            if (isa<RankedTensorType>(indexed.value().getType()))
              bridgeOrRetype(indexed.value(), enc, op, indexed.index(),
                             /*forceBridge=*/true);
        }
        // Operand-only traits (e.g. tt.reduce) do not describe result layouts;
        // continue to the op's inference interface below.
        if (sameOperandsAndResults)
          return;
      }
      // scf.for: init / region iter-arg / yield operand / result of each
      // loop-carried value must share the encoding.
      if (auto forOp = dyn_cast<scf::ForOp>(op)) {
        auto yield = cast<scf::YieldOp>(forOp.getBody()->getTerminator());
        for (unsigned i = 0; i < forOp.getNumRegionIterArgs(); ++i) {
          Value initV = forOp.getInitArgs()[i];
          Value iterArg = forOp.getRegionIterArg(i);
          Value yieldV = yield.getOperand(i);
          Value resV = forOp.getResult(i);
          bool provisional = false;
          Attribute enc = findPlaceholder({initV, iterArg, yieldV, resV}, forOp,
                                          &provisional);
          if (!enc)
            continue;
          // init is an external operand and the yield operand is loop-body
          // produced -- either may be an arith.constant (tl.zeros) or a tt.call
          // result, so bridge those; the iter-arg and result are the loop's own
          // SSA values and are retyped in place.
          bridgeOrRetype(initV, enc, forOp, forOp.getNumControlOperands() + i);
          changed |= retypeTracked(iterArg, enc, provisional);
          bridgeOrRetype(yieldV, enc, yield, i);
          changed |= retypeTracked(resV, enc, provisional);
        }
        return;
      }
      // scf.while has separate before and after carried-value domains. The
      // initial operands / before arguments / after yields share one encoding;
      // condition arguments / after arguments / results share another.
      if (auto whileOp = dyn_cast<scf::WhileOp>(op)) {
        if (!whileOp.getBefore().hasOneBlock() ||
            !whileOp.getAfter().hasOneBlock())
          return;
        auto condition = dyn_cast<scf::ConditionOp>(
            whileOp.getBefore().front().getTerminator());
        auto yield =
            dyn_cast<scf::YieldOp>(whileOp.getAfter().front().getTerminator());
        unsigned numBefore = whileOp.getInits().size();
        unsigned numAfter = whileOp.getNumResults();
        if (!condition || !yield ||
            whileOp.getBeforeArguments().size() != numBefore ||
            yield.getNumOperands() != numBefore ||
            condition.getArgs().size() != numAfter ||
            whileOp.getAfterArguments().size() != numAfter)
          return;

        for (unsigned i = 0; i < numBefore; ++i) {
          Value init = whileOp.getInits()[i];
          Value beforeArg = whileOp.getBeforeArguments()[i];
          Value yielded = yield.getOperand(i);
          bool provisional = false;
          Attribute enc = findPlaceholder({init, beforeArg, yielded}, whileOp,
                                          &provisional);
          if (!enc)
            continue;
          bridgeOrRetype(init, enc, whileOp, i);
          changed |= retypeTracked(beforeArg, enc, provisional);
          bridgeOrRetype(yielded, enc, yield, i);
        }
        for (unsigned i = 0; i < numAfter; ++i) {
          Value forwarded = condition.getArgs()[i];
          Value afterArg = whileOp.getAfterArguments()[i];
          Value result = whileOp.getResult(i);
          bool provisional = false;
          Attribute enc = findPlaceholder({forwarded, afterArg, result},
                                          whileOp, &provisional);
          if (!enc)
            continue;
          bridgeOrRetype(forwarded, enc, condition, i + 1);
          changed |= retypeTracked(afterArg, enc, provisional);
          changed |= retypeTracked(result, enc, provisional);
        }
        return;
      }
      // scf.if: result / then-yield / else-yield of each value must share it.
      if (auto ifOp = dyn_cast<scf::IfOp>(op)) {
        auto thenY = cast<scf::YieldOp>(ifOp.thenBlock()->getTerminator());
        scf::YieldOp elseY =
            ifOp.elseBlock()
                ? cast<scf::YieldOp>(ifOp.elseBlock()->getTerminator())
                : nullptr;
        for (unsigned i = 0; i < ifOp.getNumResults(); ++i) {
          SmallVector<Value> linked{ifOp.getResult(i), thenY.getOperand(i)};
          if (elseY)
            linked.push_back(elseY.getOperand(i));
          bool provisional = false;
          Attribute enc = findPlaceholder(linked, ifOp, &provisional);
          if (!enc)
            continue;
          // The if result is the op's own SSA value (retype in place); the
          // branch yields are produced values that may be arith.constant /
          // tt.call results, so bridge them.
          changed |= retypeTracked(ifOp.getResult(i), enc, provisional);
          bridgeOrRetype(thenY.getOperand(i), enc, thenY, i);
          if (elseY)
            bridgeOrRetype(elseY.getOperand(i), enc, elseY, i);
        }
        return;
      }
      // A result-side user pin on transpose must be reflected through the
      // inverse permutation before normal forward type inference runs.
      if (auto trans = dyn_cast<::mlir::triton::TransOp>(op)) {
        auto srcTy = trans.getSrc().getType();
        auto resultType = cast<RankedTensorType>(trans.getType());
        Attribute srcEnc = srcTy.getEncoding();
        Attribute resultEnc = resultType.getEncoding();
        if (isPlaceholderEncoding(resultEnc)) {
          auto inverseOrder = invertPermutation(trans.getOrder());
          Attribute inferredSrcEnc;
          auto *layout = cast<::mlir::triton::DialectInferLayoutInterface>(
              &resultEnc.getDialect());
          if (succeeded(trialInference(op->getContext(), [&] {
                return layout->inferTransOpEncoding(
                    resultEnc, resultType.getShape(), inverseOrder,
                    inferredSrcEnc, trans.getLoc());
              }))) {
            // Inverse inference can linearize an existing MFMA encoding. Keep
            // physically equivalent ownership to avoid oscillating with an
            // encoding-uniform producer such as arith.truncf.
            Attribute srcPhysical = getEffectiveEncoding(srcEnc);
            Attribute inferredPhysical = getEffectiveEncoding(inferredSrcEnc);
            if (srcEnc != inferredSrcEnc &&
                isa_and_nonnull<ttg::DistributedEncodingTrait>(srcPhysical) &&
                isa_and_nonnull<ttg::DistributedEncodingTrait>(
                    inferredPhysical) &&
                haveSamePhysicalLayout(
                    srcTy.cloneWithEncoding(srcPhysical),
                    srcTy.cloneWithEncoding(inferredPhysical)))
              return;
            // The frontend can stamp the result pin onto a splat constant
            // source. A constant has no operands to contradict, and
            // retyping rebuilds its splat, so correct it in place rather
            // than leaving a conversion of a constant behind.
            if (auto cst = trans.getSrc().getDefiningOp<arith::ConstantOp>();
                cst && isa<DenseElementsAttr>(cst.getValue()) &&
                cast<DenseElementsAttr>(cst.getValue()).isSplat())
              changed |= retypeTracked(trans.getSrc(), inferredSrcEnc,
                                       /*provisional=*/true);
            else
              bridgeOrRetype(trans.getSrc(), inferredSrcEnc, trans, 0);
            return;
          }
        }
        if (srcEnc && (!resultEnc || isPlaceholderEncoding(resultEnc))) {
          bool provisional = provisionalLayouts.contains(trans.getSrc());
          if (provisional && resultEnc)
            return;
          auto *layout = cast<::mlir::triton::DialectInferLayoutInterface>(
              &srcEnc.getDialect());
          if (succeeded(trialInference(op->getContext(), [&] {
                return layout->inferTransOpEncoding(srcEnc, srcTy.getShape(),
                                                    trans.getOrder(), resultEnc,
                                                    trans.getLoc());
              })))
            changed |= retypeTracked(trans.getResult(), resultEnc, provisional);
          return;
        }
      }
      // A placeholder result on expand_dims fixes its operand's layout: the
      // slice of that layout along the inserted axis. Without this, retyping
      // the result alone (e.g. from an elementwise use of a pinned tensor)
      // leaves expand_dims failing its inferred-type check. Run it even when
      // the operand already has an encoding: a shared value stamped for one
      // axis or pin bridges this use to the slice it actually needs.
      if (auto expand = dyn_cast<::mlir::triton::ExpandDimsOp>(op)) {
        Attribute resultEnc = expand.getType().getEncoding();
        if (isPlaceholderEncoding(resultEnc)) {
          Attribute srcEnc;
          auto *layout = cast<::mlir::triton::DialectInferLayoutInterface>(
              &resultEnc.getDialect());
          if (succeeded(trialInference(op->getContext(), [&] {
                return layout->inferReduceOpEncoding(
                    resultEnc, expand.getAxis(), srcEnc, expand.getLoc());
              }))) {
            bridgeOrRetype(expand.getSrc(), srcEnc, expand, 0);
            return;
          }
        }
      }
      // ttg.warp_predicate has the same carried-value contract as scf.if:
      // every init/result/yield triple is one lane-wise value. Placeholder
      // layouts can first appear inside its region after helper
      // specialization, so keep this repair in the placeholder fixpoint (the
      // earlier concrete-ABI synchronization cannot see them yet).
      if (auto predicateOp = dyn_cast<ttg::WarpPredicateOp>(op)) {
        if (!predicateOp.getRegion().hasOneBlock())
          return;
        auto yield = dyn_cast<ttg::PredicateYieldOp>(
            predicateOp.getRegion().front().getTerminator());
        if (!yield ||
            predicateOp.getInits().size() != predicateOp.getNumResults() ||
            yield.getNumOperands() != predicateOp.getNumResults())
          return;
        for (unsigned i = 0; i < predicateOp.getNumResults(); ++i) {
          Value init = predicateOp.getInits()[i];
          Value result = predicateOp.getResult(i);
          Value yielded = yield.getValues()[i];
          bool provisional = false;
          Attribute enc = findPlaceholder({init, result, yielded}, predicateOp,
                                          &provisional);
          if (!enc)
            continue;
          bridgeOrRetype(init, enc, predicateOp, i + 1);
          changed |= retypeTracked(result, enc, provisional);
          bridgeOrRetype(yielded, enc, yield, i);
        }
        return;
      }
      // Re-infer any op whose operands acquired a layout after frontend
      // construction. Besides deferred placeholders, this covers a concrete
      // encoding propagated through control flow into a previously unencoded
      // view chain (for example MFMA loop results feeding join/trans/reshape).
      // Restrict concrete-layout repair to encoding-free results so an
      // explicit destination layout remains authoritative.
      Attribute operandEnc;
      Attribute placeholderOperandEnc;
      Value placeholderOperand;
      for (Value operand : op->getOperands())
        if (auto type = dyn_cast<RankedTensorType>(operand.getType())) {
          if (!operandEnc && type.getEncoding())
            operandEnc = type.getEncoding();
          if (isPlaceholderEncoding(type.getEncoding()) &&
              (!placeholderOperand ||
               (provisionalLayouts.contains(placeholderOperand) &&
                !provisionalLayouts.contains(operand)))) {
            placeholderOperandEnc = type.getEncoding();
            placeholderOperand = operand;
          }
        }
      bool inferenceProvisional =
          placeholderOperand && provisionalLayouts.contains(placeholderOperand);
      bool hasEncodingFreeResult = llvm::any_of(op->getResults(), [](Value v) {
        auto type = dyn_cast<RankedTensorType>(v.getType());
        return type && !type.getEncoding();
      });
      Attribute inferenceEnc =
          placeholderOperandEnc
              ? placeholderOperandEnc
              : (hasEncodingFreeResult ? operandEnc : Attribute());
      if (inferenceEnc && !isa<::mlir::triton::CallOp>(op)) {
        if (auto iface = dyn_cast<InferTypeOpInterface>(op)) {
          SmallVector<Type> inferred;
          if (succeeded(trialInference(op->getContext(),
                                       [&] {
                                         return iface.inferReturnTypes(
                                             op->getContext(), op->getLoc(),
                                             op->getOperands(),
                                             op->getAttrDictionary(),
                                             op->getPropertiesStorage(),
                                             op->getRegions(), inferred);
                                       })) &&
              inferred.size() == op->getNumResults()) {
            for (unsigned i = 0; i < inferred.size(); ++i) {
              Value result = op->getResult(i);
              auto resultTy = dyn_cast<RankedTensorType>(result.getType());
              // A stamp made for another consumer doesn't outrank a layout
              // this result already has.
              if (inferenceProvisional && resultTy && resultTy.getEncoding())
                continue;
              if (result.getType() != inferred[i]) {
                result.setType(inferred[i]);
                changed = true;
              }
              auto inferredTy = dyn_cast<RankedTensorType>(inferred[i]);
              if (inferenceProvisional && inferredTy &&
                  isPlaceholderEncoding(inferredTy.getEncoding()))
                provisionalLayouts.insert(result);
              else
                provisionalLayouts.erase(result);
            }
          }
          return;
        }
        if (auto reshape = dyn_cast<::mlir::triton::ReshapeOp>(op)) {
          auto srcTy = reshape.getSrc().getType();
          auto dstTy = reshape.getType();
          Attribute dstEnc = dstTy.getEncoding();
          if (inferenceProvisional && dstEnc)
            return;
          auto *layout = cast<::mlir::triton::DialectInferLayoutInterface>(
              &inferenceEnc.getDialect());
          if (succeeded(trialInference(op->getContext(), [&] {
                return layout->inferReshapeOpEncoding(
                    srcTy.getShape(), inferenceEnc, dstTy.getShape(), dstEnc,
                    reshape.getLoc());
              })))
            changed |= retypeTracked(reshape.getResult(), dstEnc,
                                     inferenceProvisional);
          return;
        }
        if (auto join = dyn_cast<::mlir::triton::JoinOp>(op)) {
          Attribute srcEnc = inferenceEnc;
          if (placeholderOperandEnc) {
            SmallVector<Value> linked{join.getLhs(), join.getRhs()};
            srcEnc = findPlaceholder(linked, op, &inferenceProvisional);
            if (!srcEnc)
              return;
            bridgeOrRetype(join.getLhs(), srcEnc, op, 0);
            bridgeOrRetype(join.getRhs(), srcEnc, op, 1);
          } else {
            auto lhsTy = join.getLhs().getType();
            auto rhsTy = join.getRhs().getType();
            if (!lhsTy.getEncoding() ||
                lhsTy.getEncoding() != rhsTy.getEncoding())
              return;
            srcEnc = lhsTy.getEncoding();
          }
          if (inferenceProvisional && join.getType().getEncoding())
            return;
          auto srcTy = join.getLhs().getType();
          Attribute dstEnc;
          auto *layout = cast<::mlir::triton::DialectInferLayoutInterface>(
              &srcEnc.getDialect());
          if (succeeded(trialInference(op->getContext(), [&] {
                return layout->inferDefaultJoinOpEncoding(
                    srcEnc, dstEnc, srcTy.getShape(), join.getLoc());
              })))
            changed |=
                retypeTracked(join.getResult(), dstEnc, inferenceProvisional);
          return;
        }
      }
      // tt.call to a @triton.jit helper carrying a pinned placeholder or a
      // concrete require_layout anchor. Specialize the encoding-stripped
      // callee signature, then let the fixpoint re-infer its body and
      // synchronize its return/call result types. The original pin remains
      // authoritative across the function boundary.
      if (auto callOp = dyn_cast<::mlir::triton::CallOp>(op)) {
        Attribute enc;
        for (Value a : callOp.getOperands())
          if (auto t = dyn_cast<RankedTensorType>(a.getType()))
            if (isPlaceholderEncoding(t.getEncoding()) ||
                concreteLayoutAnchors.contains(a)) {
              enc = t.getEncoding();
              break;
            }
        auto callee =
            enc ? symbolTables.lookupNearestSymbolFrom<::mlir::triton::FuncOp>(
                      callOp, callOp.getCalleeAttr())
                : ::mlir::triton::FuncOp();
        if (!callee)
          return;

        Block &entry = callee.getBody().front();

        // If the monomorphized helper is shared with other call sites (possibly
        // unpinned or pinned to a different layout), defer privatizing it:
        // clone a private copy after the walk and point this call at it, so
        // specializing never changes types out from under other callers or
        // toggles a shared callee between two pins across fixpoint iterations.
        if (symbolUsers.getUsers(callee).size() > 1) {
          pendingClones.push_back(callOp);
          return;
        }
        // Triton monomorphizes @triton.jit helpers with encoding-stripped
        // (null) signatures, so specialize params (entry block args +
        // FunctionType inputs) to the placeholder; nested helper calls and the
        // callee body (e.g. the reduction's tt.reduce) are re-inferred by the
        // fixpoint once their params are set.
        SmallVector<Type> newInputs(
            callee.getFunctionType().getInputs().begin(),
            callee.getFunctionType().getInputs().end());
        bool inputsChanged = false;
        for (unsigned i = 0; i < callOp.getNumOperands(); ++i) {
          Value operand = callOp.getOperand(i);
          Type at = operand.getType();
          auto rt = dyn_cast<RankedTensorType>(at);
          if (!rt || (!isPlaceholderEncoding(rt.getEncoding()) &&
                      !concreteLayoutAnchors.contains(operand)))
            continue;
          if (i < newInputs.size() && newInputs[i] != at) {
            newInputs[i] = at;
            inputsChanged = true;
          }
          if (i < entry.getNumArguments() &&
              entry.getArgument(i).getType() != at) {
            entry.getArgument(i).setType(at);
            changed = true;
          }
        }
        if (inputsChanged)
          changed = true;

        SmallVector<::mlir::triton::ReturnOp> rets;
        callee.walk([&](::mlir::triton::ReturnOp r) { rets.push_back(r); });
        SmallVector<Type> newResults(
            callee.getFunctionType().getResults().begin(),
            callee.getFunctionType().getResults().end());
        bool sigChanged = inputsChanged;
        for (unsigned i = 0; i < callOp.getNumResults(); ++i) {
          auto callRt =
              dyn_cast<RankedTensorType>(callOp.getResult(i).getType());
          // Reduction: mirror the callee's return operand once the fixpoint has
          // re-inferred it to a placeholder (slice of the pin).
          RankedTensorType retT;
          if (!rets.empty() && i < rets[0].getNumOperands())
            retT = dyn_cast<RankedTensorType>(rets[0].getOperand(i).getType());
          Type target;
          if (retT && isPlaceholderEncoding(retT.getEncoding())) {
            target = retT;
          } else if (callRt && !rets.empty() && i < rets[0].getNumOperands()) {
            // Elementwise: specialize only when the return value actually
            // descends from a surviving pinned argument with the same shape.
            // This avoids re-pinning a result derived from another argument
            // whose layout was released before a restructure.
            Value retV = rets[0].getOperand(i);
            for (unsigned argIdx = 0; argIdx < callOp.getNumOperands();
                 ++argIdx) {
              auto argT = dyn_cast<RankedTensorType>(
                  callOp.getOperand(argIdx).getType());
              if (!argT || !isPlaceholderEncoding(argT.getEncoding()) ||
                  argT.getShape() != callRt.getShape() ||
                  argIdx >= entry.getNumArguments() ||
                  !flowsPreservingEncodingToValue(entry.getArgument(argIdx),
                                                  retV))
                continue;
              target = RankedTensorType::get(callRt.getShape(),
                                             callRt.getElementType(),
                                             argT.getEncoding());
              break;
            }
          }
          if (!target)
            continue;
          if (callOp.getResult(i).getType() != target) {
            callOp.getResult(i).setType(target);
            changed = true;
          }
          if (i < newResults.size() && newResults[i] != target) {
            newResults[i] = target;
            sigChanged = true;
          }
          for (auto r : rets) {
            if (i < r.getNumOperands() && r.getOperand(i).getType() != target) {
              // Specialize only this return edge. The returned value may also
              // feed another result or an unrelated use, and constants cannot
              // be retyped without rebuilding their value attribute.
              OpBuilder b(r);
              Value converted = RequireLayoutOp::create(b, r.getLoc(), target,
                                                        r.getOperand(i));
              r.setOperand(i, converted);
              changed = true;
            }
          }
        }
        if (sigChanged) {
          callee.setType(
              FunctionType::get(callee.getContext(), newInputs, newResults));
          changed = true;
        }
        return;
      }
    });
    // Privatize shared helper callees collected during the walk. Cloning gives
    // each pinned call site its own copy of the helper, so specializing it
    // cannot change types out from under other callers.
    for (auto callOp : pendingClones) {
      auto callee =
          symbolTables.lookupNearestSymbolFrom<::mlir::triton::FuncOp>(
              callOp, callOp.getCalleeAttr());
      if (!callee)
        continue;
      privatizeHelperForCall(callOp, callee, "_tlxpin", symbolTables);
      changed = true;
    }
    // View inference can resolve a deferred layout to a concrete encoding
    // during this sweep. Its users (including arith casts) and helper return
    // ABIs must then participate in the same fixpoint: they were still
    // encoding-free when the initial concrete reconciliation ran.
    if (failed(synchronizeConcreteHelperABI(mod, changed)) ||
        failed(reconcileEncodingUniformOps(mod, changed)) ||
        failed(reconcileDotLayouts(mod, changed)) ||
        failed(reconcileRegionCarriedLayouts(mod, changed)) ||
        failed(reconcileWarpPredicateLayouts(mod, changed)))
      return failure();
  }
  return success();
}

// Record that a buffer op's contiguity requirement was promised against an
// author-chosen register layout, whose contiguous registers need not be
// neighbours in the tensor. The frontend marks accesses whose offsets already
// carry that placeholder, but pinned offsets passed to a @triton.jit helper
// only acquire one when this pass specializes the helper's encoding-free
// signature (and re-infers arithmetic on the argument). Only a
// #tlx.no_verify_layout placeholder counts: that TLX-owned wrapper is what a
// user-selected layout carries through TTIR (tlx.require_layout, pinned or not,
// and the explicit producers that materialize the same boundary). A concrete
// TritonGPU encoding selected elsewhere in TTIR, an unencoded Triton tensor,
// and a helper copy called with unpinned offsets (pinned call sites are
// privatized above) all stay unmarked.
static void markExplicitLayoutContiguity(ModuleOp mod) {
  auto mark = [](Operation *op, Value offsets, int32_t contiguity) {
    auto type = dyn_cast<RankedTensorType>(offsets.getType());
    if (contiguity <= 1 || !type || !isPlaceholderEncoding(type.getEncoding()))
      return;
    Builder b(op->getContext());
    op->setAttr("tlx.explicit_layout_contiguity", b.getUnitAttr());
    op->setAttr("tlx.preserve_layout", b.getUnitAttr());
  };
  mod.walk([&](Operation *op) {
    if (auto load = dyn_cast<triton::amdgpu::BufferLoadOp>(op))
      mark(op, load.getOffsets(), load.getContiguity());
    else if (auto load = dyn_cast<triton::amdgpu::BufferLoadToLocalOp>(op))
      mark(op, load.getOffsets(), load.getContiguity());
    else if (auto atomic = dyn_cast<triton::amdgpu::BufferAtomicRMWOp>(op))
      mark(op, atomic.getOffsets(), atomic.getContiguity());
  });
}

class TritonTLXFixupPass : public impl::TritonTLXFixupBase<TritonTLXFixupPass> {
  using impl::TritonTLXFixupBase<TritonTLXFixupPass>::TritonTLXFixupBase;

public:
  // validate the module and error early for unsupported cases
  LogicalResult verifyModule(ModuleOp &mod, bool tlx_2cta) {
    // ws should not capture RankedTensorType
    ttg::WarpSpecializeOp invalidWSOp = nullptr;
    auto result = mod.walk([&](ttg::WarpSpecializeOp op) {
      for (auto argType : op.getPartitionOp().getOperandTypes()) {
        if (isa<RankedTensorType>(argType)) {
          invalidWSOp = op;
          return WalkResult::interrupt();
        }
      }
      return WalkResult::advance();
    });
    if (result.wasInterrupted()) {
      return invalidWSOp.emitError() << "WarpSpecializeOp should not capture "
                                        "RankedTensorType. Try moving tensor "
                                        "computation into specific async task.";
    }

    if (tlx_2cta) {
      if (numCTAs > 1) {
        return mod.emitError()
               << "num_ctas should not be set for TLX 2cta mode";
      }

      // all the async_dot ops need to be either 1cta or 2cta together
      auto walkResult = mod.walk([&](ttng::TCGen5MMAOp tcgen05MMAOp) {
        if (!tcgen05MMAOp.getTwoCtas()) {
          tcgen05MMAOp.emitError()
              << "Expecting all dot ops to be 2cta together or 1cta together";
          return WalkResult::interrupt();
        }
        return WalkResult::advance();
      });
      if (walkResult.wasInterrupted()) {
        return failure();
      }
    } else {
      bool isClustered = false;
      if (!clusterDims.empty()) {
        // Ensure we have exactly 3 dimensions (X, Y, Z)
        if (clusterDims.size() != 3) {
          return mod.emitError()
                 << "Expected 3 cluster dimensions, got " << clusterDims.size();
        }
        isClustered = (clusterDims[0] * clusterDims[1] * clusterDims[2]) > 1;
      }
      // There should not be a mapa in unclustered mode
      if (!isClustered) {
        if (mod.walk([&](ttng::MapToRemoteBufferOp mapaOp) {
                 mapaOp.emitError()
                     << "Unexpected buffer remote view in 1cta mode";
                 return WalkResult::interrupt();
               })
                .wasInterrupted()) {
          return failure();
        }
      }
    }
    return success();
  }

  bool isAMD() const {
    // target is set up as f"hip:{options.arch}"
    return (target.getValue().find("hip:") == 0);
  }

  void runOnOperation() override {
    ModuleOp mod = getOperation();

    auto hasTLXTwoCTAs =
        mod.walk([&](Operation *op) {
             if (auto tcgen05MMAOp = dyn_cast<ttng::TCGen5MMAOp>(op)) {
               if (tcgen05MMAOp.getTwoCtas()) {
                 return WalkResult::interrupt();
               }
             } else if (auto tcgen05MMAScaledOp =
                            dyn_cast<ttng::TCGen5MMAScaledOp>(op)) {
               if (tcgen05MMAScaledOp.getTwoCtas()) {
                 return WalkResult::interrupt();
               }
             }
             return WalkResult::advance();
           })
            .wasInterrupted();

    if (failed(verifyModule(mod, hasTLXTwoCTAs))) {
      return signalPassFailure();
    }

    // First check if there is any TLX related op in the module. If not, do
    // nothing.
    auto tlxDialectName = TLXDialect::getDialectNamespace();
    WalkResult result = mod.walk([&](Operation *op) {
      // Ops directly in TLX Dialect
      if (op->getDialect()->getNamespace() == tlxDialectName) {
        return WalkResult::interrupt();
      }
      return WalkResult::advance();
    });
    auto hasTLXOps = result.wasInterrupted();

    auto hasExplicitLocalMemAccess =
        mod.walk([&](Operation *op) {
             // Ops that should not be in TTIR unless introduced by TLX
             if (isa<ttg::LocalLoadOp, ttg::LocalStoreOp,
                     ttng::AsyncTMACopyGlobalToLocalOp,
                     ttng::AsyncTMACopyLocalToGlobalOp, ttng::TMEMAllocOp,
                     ttng::TMEMLoadOp, ttng::TMEMStoreOp, ttng::TCGen5MMAOp>(
                     op)) {
               return WalkResult::interrupt();
             }
             return WalkResult::advance();
           })
            .wasInterrupted();

    auto hasWarpSpecOps = mod.walk([&](Operation *op) {
                               if (isa<ttg::WarpSpecializeOp, ttg::WarpYieldOp,
                                       ttg::WarpReturnOp>(op)) {
                                 return WalkResult::interrupt();
                               }
                               return WalkResult::advance();
                             })
                              .wasInterrupted();

    if (!hasTLXOps && !hasExplicitLocalMemAccess && !hasWarpSpecOps &&
        !hasTLXTwoCTAs) {
      return;
    }

    // Attach metadata to the module.
    Builder b(&getContext());
    mod->setAttr(kSkipGenericPipelineAttrName, b.getUnitAttr());
    mod->setAttr(ttg::AttrNumWarpsName, b.getI32IntegerAttr(numWarps));
    mod->setAttr(ttg::AttrNumThreadsPerWarp,
                 b.getI32IntegerAttr(threadsPerWarp));
    mod->setAttr(ttg::AttrNumCTAsName, b.getI32IntegerAttr(numCTAs));
    if (clusterDims.size() == 3) {
      mod->setAttr(ttg::AttrClusterDimX, b.getI32IntegerAttr(clusterDims[0]));
      mod->setAttr(ttg::AttrClusterDimY, b.getI32IntegerAttr(clusterDims[1]));
      mod->setAttr(ttg::AttrClusterDimZ, b.getI32IntegerAttr(clusterDims[2]));
    }
    mod->setAttr(ttg::AttrTargetName, b.getStringAttr(this->target.getValue()));
    if (hasTLXOps)
      mod->setAttr(AttrHasTLXOpsName, b.getBoolAttr(true));
    if (hasExplicitLocalMemAccess)
      mod->setAttr(AttrHasExplicitLocalMemAccessName, b.getBoolAttr(true));
    if (hasWarpSpecOps)
      mod->setAttr(AttrHasWarpSpecOpsName, b.getBoolAttr(true));
    if (hasTLXTwoCTAs) {
      mod->setAttr(AttrTLXEnablePairedCTAMMAName, b.getBoolAttr(true));
    }

    // Propagate the `exclusive` marker from `tlx.async_tasks(exclusive=True)`:
    // it enables the single-warp-specialize lowering, which requires the module
    // to contain exactly one warp_specialize op. Only NVIDIA consumes this; on
    // AMD `exclusive` is ignored.
    if (!isAMD()) {
      int numWarpSpecializeOps = 0;
      bool hasExclusiveWS = false;
      bool hasNoEndingClusterSync = false;
      bool hasLessRegMMA = false;
      bool hasNoWsHeaderTidReuse = false;
      std::optional<int32_t> mbarrierTryWaitSuspendNs;
      mod.walk([&](ttg::WarpSpecializeOp op) {
        ++numWarpSpecializeOps;
        if (op->hasAttr("tlx.exclusive"))
          hasExclusiveWS = true;
        if (op->hasAttr("tlx.no_ending_cluster_sync"))
          hasNoEndingClusterSync = true;
        if (op->hasAttr("tlx.less_reg_mma"))
          hasLessRegMMA = true;
        if (op->hasAttr("tlx.no_ws_header_tid_reuse"))
          hasNoWsHeaderTidReuse = true;
        if (auto attr = op->getAttrOfType<IntegerAttr>(
                "tlx.mbarrier_try_wait_suspend_ns")) {
          int32_t value = attr.getInt();
          if (!mbarrierTryWaitSuspendNs || value < *mbarrierTryWaitSuspendNs)
            mbarrierTryWaitSuspendNs = value;
        }
      });
      if (mbarrierTryWaitSuspendNs)
        mod->setAttr("tlx.mbarrier_try_wait_suspend_ns",
                     b.getI32IntegerAttr(*mbarrierTryWaitSuspendNs));
      // `less_reg_mma`: give every MMA its own SMEM operand address
      // computation instead of letting LLVM CSE one across distant MMAs. The
      // NVIDIA MMA lowering reads this off the module.
      if (hasLessRegMMA)
        mod->setAttr("tlx.less_reg_mma", b.getUnitAttr());
      // `no_ws_header_tid_reuse`: hacky knob for when PTXAS spills a %tid.x
      // that is computed in the warp-specialize header and kept live into the
      // tasks. The NVIDIA warp-specialize lowering reads this off the module.
      if (hasNoWsHeaderTidReuse)
        mod->setAttr("tlx.no_ws_header_tid_reuse", b.getUnitAttr());
      if (hasExclusiveWS) {
        if (numWarpSpecializeOps != 1) {
          mod.emitError()
              << "tlx.async_tasks(exclusive=True) requires exactly one "
                 "warp_specialize op in the module, but found "
              << numWarpSpecializeOps;
          return signalPassFailure();
        }
        ttg::setHasSingleWarpSpecialize(mod, /*value=*/true);
      }
      // `no_ending_cluster_sync`: the user handles the post-warp-specialize
      // sync, so mark the module to skip the compiler's cluster arrive/wait
      // before TMEM dealloc.
      if (hasNoEndingClusterSync)
        setUserPostWsSyncOnMod(mod, /*value=*/true);
    }

    // First specialize helper ABIs carrying concrete distributed values, then
    // reconcile explicit layouts across verifier-uniform operations so
    // make_ttir's verifier accepts the module. Placeholder (no_verify) layouts
    // pinned by tlx.local_load(layout=...) propagate through linked producer
    // graphs; concrete require_layout anchors constrain only their local
    // arithmetic chain and bridge mismatched inputs at the consuming use. Runs
    // after the ttg.num-warps metadata above is set, since validating a pinned
    // #linear layout needs it. Concrete conversions resolve in make_ttgir.
    if (failed(reconcileConcreteLayouts(mod)))
      return signalPassFailure();
    if (failed(reconcileVerifierLayouts(mod)))
      return signalPassFailure();
    markExplicitLayoutContiguity(mod);
  }
};

} // namespace mlir::triton::tlx
