/*
 * Copyright (c) 2023 NVIDIA Corporation & Affiliates. All rights reserved.
 *
 * Permission is hereby granted, free of charge, to any person obtaining
 * a copy of this software and associated documentation files
 * (the "Software"), to deal in the Software without restriction,
 * including without limitation the rights to use, copy, modify, merge,
 * publish, distribute, sublicense, and/or sell copies of the Software,
 * and to permit persons to whom the Software is furnished to do so,
 * subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be
 * included in all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
 * EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
 * MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
 * IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY
 * CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,
 * TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE
 * SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
 */

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Support/LLVM.h"
#include "nvidia/include/Dialect/NVGPU/IR/Dialect.h"
#include "tlx/dialect/include/IR/Dialect.h"
#include "triton/Analysis/Utility.h"
#include "triton/Conversion/TritonGPUToLLVM/TargetInfoBase.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/Triton/IR/Utility.h"
#include "triton/Dialect/TritonGPU/IR/Attributes.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/TritonGPUInterfaces.h"
#include "triton/Dialect/TritonGPU/Transforms/Utility.h"
#include "triton/Dialect/TritonNvidiaGPU/IR/Dialect.h"
#include "triton/Dialect/TritonNvidiaGPU/IR/NvmmaSmemAttrs.h"
#include "triton/Dialect/TritonNvidiaGPU/IR/TargetFeatures.h"
#include "triton/Dialect/TritonNvidiaGPU/IR/TensorMemoryUtils.h"
#include "triton/Dialect/TritonNvidiaGPU/IR/TritonNvidiaGPUOpInterfaces.cpp.inc"
#include "triton/Dialect/TritonNvidiaGPU/Transforms/TMAUtilities.h"
#include "triton/Tools/LayoutUtils.h"
#include "triton/Tools/StrUtil.h"
#include "triton/Tools/Sys/GetEnv.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/Support/Casting.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/MathExtras.h"
#include "llvm/Support/raw_ostream.h"

#include <limits>

using namespace mlir::triton::gpu;

namespace mlir {
namespace triton {
namespace nvidia_gpu {

namespace {

bool isClusterReduceType(Type type) {
  if (type.isF32())
    return true;
  auto tensorType = dyn_cast<RankedTensorType>(type);
  return tensorType && tensorType.hasStaticShape() &&
         tensorType.getRank() > 0 && tensorType.getElementType().isF32() &&
         tensorType.getNumElements() > 0;
}

bool dependsOnClusterAxis(Value value, int axis,
                          llvm::DenseSet<Value> &visited) {
  if (!visited.insert(value).second)
    return false;

  if (auto argument = dyn_cast<BlockArgument>(value)) {
    Operation *parent = argument.getOwner()->getParentOp();
    auto loop = dyn_cast_or_null<scf::ForOp>(parent);
    if (!loop)
      return !isa_and_nonnull<triton::FuncOp>(parent);
    if (argument == loop.getInductionVar())
      return dependsOnClusterAxis(loop.getLowerBound(), axis, visited) ||
             dependsOnClusterAxis(loop.getUpperBound(), axis, visited) ||
             dependsOnClusterAxis(loop.getStep(), axis, visited);
    unsigned index = argument.getArgNumber() - 1;
    auto yield = cast<scf::YieldOp>(loop.getBody()->getTerminator());
    return dependsOnClusterAxis(loop.getInitArgs()[index], axis, visited) ||
           dependsOnClusterAxis(yield.getResults()[index], axis, visited);
  }

  Operation *def = value.getDefiningOp();
  if (!def)
    return false;
  if (isa<triton::nvgpu::ClusterCTAIdOp, triton::CallOp>(def))
    return true;
  if (auto pid = dyn_cast<triton::GetProgramIdOp>(def))
    return pid.getAxisAsInt() == axis;
  if (auto loop = dyn_cast<scf::ForOp>(def)) {
    unsigned index = cast<OpResult>(value).getResultNumber();
    auto yield = cast<scf::YieldOp>(loop.getBody()->getTerminator());
    if (dependsOnClusterAxis(loop.getLowerBound(), axis, visited) ||
        dependsOnClusterAxis(loop.getUpperBound(), axis, visited) ||
        dependsOnClusterAxis(loop.getStep(), axis, visited) ||
        dependsOnClusterAxis(loop.getInitArgs()[index], axis, visited) ||
        dependsOnClusterAxis(yield.getResults()[index], axis, visited))
      return true;
  }
  if (auto ifOp = dyn_cast<scf::IfOp>(def)) {
    unsigned index = cast<OpResult>(value).getResultNumber();
    if (dependsOnClusterAxis(ifOp.getCondition(), axis, visited))
      return true;
    for (Region *region : {&ifOp.getThenRegion(), &ifOp.getElseRegion()}) {
      if (region->empty())
        continue;
      auto yield = cast<scf::YieldOp>(region->front().getTerminator());
      if (dependsOnClusterAxis(yield.getResults()[index], axis, visited))
        return true;
    }
  }
  // Captures inside unknown regions are not explicit operands. Without a
  // model for their control flow, uniform execution cannot be established.
  if (def->getNumRegions() != 0 && !isa<scf::ForOp, scf::IfOp>(def))
    return true;
  return llvm::any_of(def->getOperands(), [&](Value operand) {
    return dependsOnClusterAxis(operand, axis, visited);
  });
}

} // namespace

bool mayDependOnClusterRank(Value value, int axis) {
  llvm::DenseSet<Value> visited;
  return dependsOnClusterAxis(value, axis, visited);
}

LogicalResult ClusterReduceOp::verify() {
  unsigned arity = getPartials().size();
  if (arity < 1 || arity > 2)
    return emitOpError("requires one or two partial components");
  if (getNumResults() != arity)
    return emitOpError("requires one result for each partial component");

  Type componentType = getPartials().front().getType();
  if (!isClusterReduceType(componentType))
    return emitOpError(
        "requires scalar f32 or non-empty, positive-rank, statically shaped "
        "f32 tensors");
  for (auto [partial, result] : llvm::zip(getPartials(), getResults())) {
    if (partial.getType() != componentType || result.getType() != componentType)
      return emitOpError("requires equal operand and result types");
  }
  if (arity == 2 && !componentType.isF32())
    return emitOpError("two-component reductions require scalar f32 state");
  if (auto tensorType = dyn_cast<RankedTensorType>(componentType);
      tensorType && !tensorType.getEncoding())
    return emitOpError("tensor partials require an encoding");

  int64_t groupSize = getGroupSize();
  if (groupSize != 2 && groupSize != 4)
    return emitOpError("group_size must be 2 or 4");
  if (getClusterAxis() < 0 || getClusterAxis() > 2)
    return emitOpError("cluster_axis must be in the range [0, 2]");

  auto function = getOperation()->getParentOfType<triton::FuncOp>();
  if (!function)
    return emitOpError("must be contained in a tt.func");
  if (!triton::isKernel(cast<FunctionOpInterface>(function.getOperation())))
    return emitOpError("must be contained in a kernel tt.func");
  Block *entry = &function.getBody().front();
  if (getOperation()->getBlock() != entry) {
    auto loop =
        dyn_cast_or_null<scf::ForOp>(getOperation()->getBlock()->getParentOp());
    if (!loop || loop->getBlock() != entry)
      return emitOpError(
          "must be in the function entry block or one directly nested "
          "scf.for");
    for (Value bound :
         {loop.getLowerBound(), loop.getUpperBound(), loop.getStep()}) {
      if (mayDependOnClusterRank(bound, getClusterAxis()))
        return emitOpError(
            "loop bounds and step must not depend on cluster rank");
    }
  }
  auto module = getOperation()->getParentOfType<ModuleOp>();
  if (!module)
    return emitOpError("must be contained in a module");
  if (gpu::TritonGPUDialect::getNumCTAs(module) != 1)
    return emitOpError("requires logical ttg.num-ctas to equal 1");

  SmallVector<int> clusterDims = gpu::TritonGPUDialect::getClusterDims(module);
  for (unsigned axis = 0; axis < clusterDims.size(); ++axis) {
    int expected = axis == static_cast<unsigned>(getClusterAxis())
                       ? static_cast<int>(groupSize)
                       : 1;
    if (clusterDims[axis] != expected)
      return emitOpError()
             << "requires a one-dimensional physical cluster matching "
                "cluster_axis and group_size; got ("
             << clusterDims[0] << ", " << clusterDims[1] << ", "
             << clusterDims[2] << ")";
  }

  uint64_t elements =
      componentType.isF32()
          ? 1
          : cast<RankedTensorType>(componentType).getNumElements();
  uint64_t factor = static_cast<uint64_t>(groupSize - 1) * arity;
  if (elements > std::numeric_limits<int32_t>::max() / sizeof(float) / factor)
    return emitOpError("remote transaction byte count exceeds int32_t");
  return success();
}

LogicalResult ClusterReduceOp::verifyRegions() {
  Region &combine = getCombineOp();
  if (combine.empty() || !llvm::hasSingleElement(combine))
    return emitOpError("requires one non-empty single-block combine region");

  unsigned arity = getPartials().size();
  Block &block = combine.front();
  if (block.getNumArguments() != 2 * arity ||
      llvm::any_of(block.getArgumentTypes(),
                   [](Type type) { return !type.isF32(); }))
    return emitOpError(
        "combine region requires two f32 arguments per component");

  auto returnOp = dyn_cast<ClusterReduceReturnOp>(block.getTerminator());
  if (!returnOp || returnOp.getResults().size() != arity ||
      llvm::any_of(returnOp->getOperandTypes(),
                   [](Type type) { return !type.isF32(); }))
    return emitOpError(
        "combine region must return one f32 value per component");

  if (isa<RankedTensorType>(getPartials().front().getType())) {
    auto operations = block.without_terminator();
    if (!llvm::hasSingleElement(operations))
      return emitOpError(
          "tensor combine region must contain exactly one binary add, max, or "
          "min operation");
    Operation &combiner = *operations.begin();
    if (!isa<arith::AddFOp, arith::MaxNumFOp, arith::MaximumFOp,
             arith::MinNumFOp, arith::MinimumFOp>(combiner) ||
        combiner.getNumOperands() != 2 || combiner.getNumResults() != 1 ||
        !((combiner.getOperand(0) == block.getArgument(0) &&
           combiner.getOperand(1) == block.getArgument(1)) ||
          (combiner.getOperand(0) == block.getArgument(1) &&
           combiner.getOperand(1) == block.getArgument(0))) ||
        returnOp.getResults().front() != combiner.getResult(0))
      return emitOpError(
          "tensor combine region must be a direct binary add, max, or min of "
          "its two arguments");
  }

  WalkResult result = combine.walk([&](Operation *nested) {
    for (Value operand : nested->getOperands()) {
      Region *parent = operand.getParentRegion();
      if (parent != &combine && !combine.isAncestor(parent)) {
        nested->emitOpError(
            "cluster reduction combine region cannot capture values");
        return WalkResult::interrupt();
      }
    }
    if (!isa<ClusterReduceReturnOp>(nested) &&
        (!isMemoryEffectFree(nested) || !isSpeculatable(nested))) {
      nested->emitOpError(
          "cluster reduction combine operations must be pure and speculatable");
      return WalkResult::interrupt();
    }
    return WalkResult::advance();
  });
  return failure(result.wasInterrupted());
}

LogicalResult MapToRemoteBufferOp::verify() {
  // src and result should have the same type except MemorySpace
  MemDescType localType = getSrc().getType();
  MemDescType remoteType = getResult().getType();
  if (!(localType.getShape() == remoteType.getShape() &&
        localType.getElementType() == remoteType.getElementType() &&
        localType.getEncoding() == remoteType.getEncoding() &&
        localType.getMutableMemory() == remoteType.getMutableMemory() &&
        localType.getAllocShape() == remoteType.getAllocShape())) {
    return emitOpError() << "Local MemDesc not matching Remote MemDesc: "
                         << localType << " vs " << remoteType;
  }
  if (!isa<SharedMemorySpaceAttr>(localType.getMemorySpace())) {
    return emitOpError() << "Invalid memory space for local MemDesc: "
                         << localType;
  }
  if (!isa<SharedClusterMemorySpaceAttr>(remoteType.getMemorySpace())) {
    return emitOpError() << "Invalid memory space for remote MemDesc: "
                         << remoteType;
  }
  return success();
}

static LogicalResult verifyTcgen05Target(Operation *op) {
  auto targetInfo =
      TargetInfoBase::fromModuleOp(op->getParentOfType<ModuleOp>());
  if (targetInfo && !targetInfo->supportsTcgen05())
    return op->emitOpError("requires tcgen05 support");
  return success();
}

// -- PackedArithOp --
namespace {
constexpr llvm::StringLiteral Half = "hb";
constexpr llvm::StringLiteral X2 = "fhb";
constexpr llvm::StringLiteral Alternate = "542u";
constexpr llvm::StringLiteral AlternateResult = "54";

struct PackedArithSignatureRule {
  llvm::StringLiteral operations;
  StringRef resultTypes;
  StringRef operandTypes[3];
  llvm::StringLiteral modifiers;
  unsigned operandSuffixes;
};
} // namespace

static const PackedArithTypeInfo &getPackedArithTypeInfo(Type elementType) {
  static const struct {
    TypeID type;
    PackedArithTypeInfo info;
  } types[] = {
      {TypeID::get<Float32Type>(), {"f32x2", 2, 64, 'f'}},
      {TypeID::get<Float16Type>(), {"f16x2", 2, 32, 'h'}},
      {TypeID::get<BFloat16Type>(), {"bf16x2", 2, 32, 'b'}},
      {TypeID::get<Float8E5M2Type>(), {"e5m2x4", 4, 32, '5'}},
      {TypeID::get<Float8E4M3FNType>(), {"e4m3x4", 4, 32, '4'}},
      {TypeID::get<IntegerType>(), {"e2m1x4", 4, 16, '2'}},
      {TypeID::get<Float8E8M0FNUType>(), {"ue8m0x4", 4, 32, 'u'}},
  };
  for (const auto &type : types)
    if (elementType.getTypeID() == type.type)
      return type.info;
  llvm_unreachable("unsupported packed arithmetic element type");
}

static FailureOr<PackedArithInstructionSpec>
resolvePackedArithInstructionSpec(PackedArithOp op) {
  auto kind = op.getOpKind();
  const auto *result = &getPackedArithTypeInfo(op.getType().getElementType());
  SmallVector<const PackedArithTypeInfo *, 3> operands;
  for (Value operand : op.getOperands())
    operands.push_back(&getPackedArithTypeInfo(
        cast<RankedTensorType>(operand.getType()).getElementType()));

  // clang-format off
  static constexpr PackedArithSignatureRule signatures[] = {
      // operations       result           operands                     modifiers  suffixes
      {"add sub mul",    X2,              {"=", "="},                  "",        0},
      {"fma",            X2,              {"=", "=", "="},             "rn",      0},
      {"min max",        Half,            {"=", "="},                  "",        0},
      {"add sub",        "f",             {Half, "f"},                 "",        2},
      {"add sub",        "h",             {"f", "f"},                  "rz.ftz",  2},
      {"add sub",        "b",             {"f", "f"},                  "rz",      2},
      {"mul",            "h",             {"f", "f"},                  "ftz.rz",  2},
      {"mul",            "b",             {"f", "f"},                  "rz",      2},
      {"mul",            Half,            {"=", "!"},                  "",        2},
      {"fma",            "f",             {Half, "f", "f"},            "rn",      3},
      {"add sub",        AlternateResult, {Alternate, "="},            "",        1},
      {"mul",            AlternateResult, {Alternate, Alternate},      "",        2},
      {"fma",            AlternateResult, {Alternate, Alternate, "="}, "",        2},
  };
  // clang-format on

  auto matches = [result](StringRef types, const PackedArithTypeInfo *info) {
    if (types == "=")
      return info == result;
    if (types == "!")
      return info != result && Half.contains(info->kind);
    return types.contains(info->kind);
  };
  for (const PackedArithSignatureRule &signature : signatures) {
    if (!StringRef(signature.operations)
             .contains(stringifyPackedArithOpKind(kind)) ||
        !matches(signature.resultTypes, result))
      continue;
    auto types = ArrayRef(signature.operandTypes).take_front(operands.size());
    if (!llvm::all_of(llvm::zip_equal(operands, types), [&](auto pair) {
          return matches(std::get<1>(pair), std::get<0>(pair));
        }))
      continue;
    return PackedArithInstructionSpec{result, std::move(operands),
                                      signature.modifiers,
                                      signature.operandSuffixes};
  }
  return failure();
}

PackedArithInstructionSpec getPackedArithInstructionSpec(PackedArithOp op) {
  auto spec = resolvePackedArithInstructionSpec(op);
  assert(succeeded(spec) && "expected a verified packed arithmetic operation");
  return std::move(*spec);
}

static std::optional<unsigned> inferPackedArithFp4Axis(PackedArithOp op) {
  auto resultShape = op.getType().getShape();
  std::optional<unsigned> axis;
  for (Value operand : op.getOperands()) {
    auto type = cast<RankedTensorType>(operand.getType());
    if (!type.getElementType().isInteger(8))
      continue;
    if (type.getRank() != resultShape.size())
      return std::nullopt;
    auto shape = type.getShape();
    auto [sourceDim, resultDim] = llvm::mismatch(shape, resultShape);
    if (sourceDim == shape.end())
      return std::nullopt;
    unsigned differing = std::distance(shape.begin(), sourceDim);
    if (2 * *sourceDim != *resultDim ||
        !llvm::equal(shape.drop_front(differing + 1),
                     resultShape.drop_front(differing + 1)) ||
        (axis && *axis != differing))
      return std::nullopt;
    axis = differing;
  }
  return axis;
}

unsigned getPackedArithFp4Axis(PackedArithOp op) {
  auto axis = inferPackedArithFp4Axis(op);
  assert(axis && "expected a verified packed arithmetic operation with an "
                 "FP4 operand");
  return *axis;
}

LogicalResult PackedArithOp::verify() {
  unsigned expectedOperands = getOpKind() == PackedArithOpKind::FMA ? 3 : 2;
  if (getNumOperands() != expectedOperands)
    return emitOpError() << stringifyPackedArithOpKind(getOpKind())
                         << " expects " << expectedOperands
                         << " operands but got " << getNumOperands();

  auto tensorType = getResult().getType();
  const auto &resultInfo = getPackedArithTypeInfo(tensorType.getElementType());
  if (!isa_and_nonnull<DistributedEncodingTrait>(tensorType.getEncoding()))
    return emitOpError("requires a distributed tensor layout");

  auto instruction = resolvePackedArithInstructionSpec(*this);
  if (failed(instruction)) {
    auto diag = emitOpError()
                << "unsupported " << stringifyPackedArithOpKind(getOpKind())
                << " signature " << resultInfo.suffix << " <- (";
    llvm::interleaveComma(getOperands(), diag, [&](Value operand) {
      diag << getPackedArithTypeInfo(
                  cast<RankedTensorType>(operand.getType()).getElementType())
                  .suffix;
    });
    return diag << ")";
  }

  std::optional<unsigned> fp4Axis = inferPackedArithFp4Axis(*this);
  if (!fp4Axis && llvm::any_of(instruction->operands,
                               [](auto *info) { return info->isFP4(); }))
    return emitOpError("requires every fp4 operand to have the result shape "
                       "with the same single dimension halved");

  unsigned packWidth = resultInfo.lanes;
  unsigned resultRegisters = getUniqueElemsPerThread(tensorType);
  if (resultRegisters < packWidth || resultRegisters % packWidth != 0)
    return emitOpError() << "result layout must provide a multiple of "
                         << packWidth << " unique elements per thread";

  for (auto [index, operand] : llvm::enumerate(getOperands())) {
    auto operandType = cast<RankedTensorType>(operand.getType());
    const auto &operandInfo = *instruction->operands[index];
    if (operandInfo.isFP4()) {
      Attribute operandEncoding = operandType.getEncoding();
      Attribute expectedResultEncoding;
      if (isa_and_nonnull<DistributedEncodingTrait>(operandEncoding)) {
        auto *dialect =
            operandEncoding.getDialect()
                .getRegisteredInterface<triton::DialectInferLayoutInterface>();
        if (dialect &&
            failed(dialect->inferFp4ToFpOpEncoding(
                operandType.getShape(), *fp4Axis, operandEncoding,
                expectedResultEncoding, /*fwdInference=*/true, std::nullopt)))
          expectedResultEncoding = {};
      }
      if (!expectedResultEncoding ||
          !areLayoutsEquivalent(
              tensorType.getShape(),
              cast<LayoutEncodingTrait>(expectedResultEncoding),
              cast<LayoutEncodingTrait>(tensorType.getEncoding())))
        return emitOpError() << "fp4 operand " << index
                             << " must have a layout compatible with the "
                                "result";
      continue;
    }
    if (operandType.getShape() != tensorType.getShape())
      return emitOpError() << "operand " << index
                           << " must have the result shape "
                           << tensorType.getShape() << ", but got "
                           << operandType.getShape();
    if (!isa_and_nonnull<LayoutEncodingTrait>(operandType.getEncoding()) ||
        !areLayoutsEquivalent(
            tensorType.getShape(),
            cast<LayoutEncodingTrait>(operandType.getEncoding()),
            cast<LayoutEncodingTrait>(tensorType.getEncoding())))
      return emitOpError() << "operand " << index
                           << " must have a layout equivalent to the result";
  }

  return success();
}

// -- WarpGroupDotOp --
LogicalResult WarpGroupDotOp::inferReturnTypes(
    MLIRContext *context, std::optional<Location> location, ValueRange operands,
    DictionaryAttr attributes, PropertyRef properties, RegionRange regions,
    SmallVectorImpl<Type> &inferredReturnTypes) {
  // type is the same as the accumulator
  auto accTy = cast<RankedTensorType>(operands[2].getType());
  inferredReturnTypes.push_back(accTy);

  // verify encodings
  auto aEnc = cast<TensorOrMemDesc>(operands[0].getType()).getEncoding();
  auto bEnc = cast<MemDescType>(operands[1].getType()).getEncoding();
  auto retEnc = accTy.getEncoding();
  if (aEnc) {
    assert(bEnc);
    Dialect &dialect = aEnc.getDialect();
    auto interface = cast<DialectInferLayoutInterface>(&dialect);
    if (interface->inferDotOpEncoding(aEnc, 0, retEnc, location).failed())
      return failure();
    if (interface->inferDotOpEncoding(bEnc, 1, retEnc, location).failed())
      return failure();
  }
  return success();
}

LogicalResult WarpGroupDotOp::verify() {
  auto resTy = getD().getType();
  auto nvmmaEnc = dyn_cast<NvidiaMmaEncodingAttr>(resTy.getEncoding());
  if (!nvmmaEnc || !nvmmaEnc.isHopper())
    return emitOpError("WGMMA result layout must be Hopper NVMMA");

  if (!isa<NVMMASharedEncodingAttr, DotOperandEncodingAttr,
           SharedLinearEncodingAttr>(getA().getType().getEncoding()))
    return emitOpError("WGMMA A operand must have NVMMA shared or dot layout");
  if (!isa<NVMMASharedEncodingAttr, SharedLinearEncodingAttr>(
          getB().getType().getEncoding()))
    return emitOpError("WGMMA B operand must have NVMMA shared layout");

  // As for tcgen05 (verifyNpotMMAv5Tile): the checks below judge the view, but
  // a pow2 view of an NPOT allocation is described by the allocation's layout.
  // A buffer NPOT only in dim 0 (80x128) relies on MemDescType's radix-2 check.
  for (Value operand : {Value(getA()), Value(getB())})
    if (auto ty = dyn_cast<MemDescType>(operand.getType());
        ty && gpu::isPow2ViewOfNpotAlloc(ty))
      return emitOpError("NPOT WGMMA operand that is a pow2 view of an NPOT "
                         "allocation is not yet supported");

  auto numWarps = gpu::lookupNumWarps(getOperation());
  if (numWarps % 4)
    return emitOpError("WGMMA requires num_warps to be divisible by 4");

  auto retShapePerCTA = getShapePerCTA(resTy);
  int rank = retShapePerCTA.size();
  if (rank != 2)
    return emitOpError("WGMMA result shape must be 2D");
  if (retShapePerCTA[0] % 64 != 0)
    return emitOpError("WGMMA result M dimension must be divisible by 64");
  if (retShapePerCTA[1] % 8 != 0)
    return emitOpError("WGMMA result N dimension must be divisible by 8");
  unsigned instrN = nvmmaEnc.getInstrShape()[1];
  if (!llvm::isPowerOf2_32(instrN)) {
    MemDescType bTy = getB().getType();
    std::optional<NvmmaSmemAttrs> attrs = getMmaOperandSmemAttrs(bTy);
    if (attrs && !isMmaBTilingLegal(*attrs, bTy.getElementTypeBitWidth(),
                                    instrN, retShapePerCTA[1]))
      return emitOpError("WGMMA B operand has an n")
             << instrN << " tile that starts inside a swizzle pattern";
    unsigned instrK = nvmmaEnc.getInstrShape()[2];
    if (!hasMmaSmemDescriptor(bTy, {instrK, instrN}))
      return emitOpError("WGMMA B operand has no shared-memory descriptor "
                         "for k")
             << instrK << " x n" << instrN << " tiles";
  }
  // The lowering issues whole k atoms, so it holds accelerate-matmul's K rule.
  int64_t k = getA().getType().getShape().back();
  unsigned atomK = nvmmaEnc.getInstrShape()[2];
  if (!llvm::isPowerOf2_64(k) && !isMmaV3NpotKLegal(k, atomK))
    return emitOpError("NPOT K ")
           << k << " doesn't hold whole k" << atomK << " WGMMA atoms";

  // Verify MMA version is supported for operands.
  int mmaVersion = nvmmaEnc.getVersionMajor();
  if (!supportMMA(getA(), mmaVersion) || !supportMMA(getB(), mmaVersion))
    return emitOpError("unsupported MMA version for the given operands");

  auto aElemTy = getA().getType().getElementType();
  if (getMaxNumImpreciseAcc() < 32 &&
      (llvm::isa<Float8E5M2Type, Float8E4M3FNType>(aElemTy)) &&
      resTy.getElementType().isF32()) {
    return emitOpError("Cannot use F32 as the accumulator element type when "
                       "the max_num_imprecise_acc is less than 32");
  }

  if (auto aTensorTy = dyn_cast<RankedTensorType>(getA().getType())) {
    auto aDotOpEnc = cast<DotOperandEncodingAttr>(aTensorTy.getEncoding());
    unsigned kWidth = 32 / aTensorTy.getElementTypeBitWidth();
    if (aDotOpEnc.getKWidth() != kWidth) {
      return emitOpError("in-register LHS operand must have a kWidth of ")
             << kWidth << " but got " << aDotOpEnc.getKWidth();
    }
  }

  return success();
}

void WarpGroupDotOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  auto &a = getAMutable();
  auto &b = getBMutable();
  if (isa<MemDescType>(a.get().getType()))
    effects.push_back(makeShared<MemoryEffects::Read>(&a, SharedKind::Async));
  if (isa<MemDescType>(b.get().getType()))
    effects.push_back(makeShared<MemoryEffects::Read>(&b, SharedKind::Async));
}

bool WarpGroupDotOp::needsPartialAccumulator() {
  const auto &a = getA();
  const auto &d = getD();
  auto aTensorTy = cast<triton::gpu::TensorOrMemDesc>(a.getType());
  auto aElTy = cast<triton::gpu::TensorOrMemDesc>(a.getType()).getElementType();
  bool isFP8 = llvm::isa<Float8E5M2Type, Float8E4M3FNType, Float8E5M2FNUZType,
                         Float8E4M3FNUZType>(aElTy);
  bool accFP32 =
      cast<triton::gpu::TensorOrMemDesc>(d.getType()).getElementType().isF32();
  uint32_t maxNumImpreciseAcc = getMaxNumImpreciseAcc();
  return isFP8 && accFP32 && maxNumImpreciseAcc <= aTensorTy.getShape()[1];
}

// -- WarpGroupDotWaitOp --
LogicalResult WarpGroupDotWaitOp::inferReturnTypes(
    MLIRContext *context, std::optional<Location> location, ValueRange operands,
    DictionaryAttr attributes, PropertyRef properties, RegionRange regions,
    SmallVectorImpl<Type> &inferredReturnTypes) {
  for (Value operand : operands)
    inferredReturnTypes.push_back(operand.getType());
  return success();
}

LogicalResult WarpGroupDotWaitOp::verify() {
  if (getOperands().empty())
    return emitOpError("expected to be waiting on at least one dependency");
  return success();
}

// -- InitBarrierOp --
LogicalResult InitBarrierOp::verify() {
  if (getCount() < 1)
    return emitOpError("count must be greater than or equal to 1");
  auto barrierTy = cast<MemDescType>(getAlloc().getType());
  // We cannot place cluster barriers inside warp-specialize regions, and we
  // need to place a relaxed cluster barrier between barrier.init and the first
  // barrier use.
  bool crossCTA = barrierTy.getShape()[0] != gpu::lookupNumCTAs(getOperation());
  if (crossCTA &&
      getOperation()->getParentOfType<mlir::triton::gpu::WarpSpecializeOp>())
    return emitOpError("cannot be used inside `ttg.warp_specialize`");
  return success();
}

TypedValue<MemDescType> InitBarrierOp::getBarrier() { return getAlloc(); }

namespace {
std::optional<int64_t> getConstantNamedBarrierId(Value value) {
  // A statically known ID reaches the wrapper as a block argument when it is
  // passed into a partition as a `ttg.warp_specialize` capture, so resolve
  // through the capture before matching the constant. Without this, a reserved
  // user ID would escape validation and a constant compiler ID would be
  // misreported as dynamic.
  auto constant = mlir::triton::gpu::resolveWarpSpecializeCapture(value)
                      .getDefiningOp<arith::ConstantOp>();
  if (!constant)
    return std::nullopt;
  auto valueAttr = dyn_cast<IntegerAttr>(constant.getValue());
  if (!valueAttr)
    return std::nullopt;
  return valueAttr.getInt();
}

LogicalResult verifyNamedBarrierIdInHardwareRange(Operation *op, int64_t id) {
  if (id < 0 || id > 15)
    return op->emitOpError("named barrier ID must be in the range [0, 15]");
  return success();
}
} // namespace

LogicalResult UserNamedBarrierIdOp::verify() {
  std::optional<int64_t> id = getConstantNamedBarrierId(getValue());
  if (!id)
    return success();
  if (failed(verifyNamedBarrierIdInHardwareRange(getOperation(), *id)))
    return failure();
  if (*id == 0)
    return emitOpError("ID 0 is reserved for the compiler");
  if (*id == 1 || *id == 2)
    return emitOpError("IDs 1 and 2 are reserved for special lowering");
  return success();
}

LogicalResult CompilerNamedBarrierIdOp::verify() {
  std::optional<int64_t> id = getConstantNamedBarrierId(getValue());
  if (!id)
    return emitOpError("requires a constant named barrier ID");
  return verifyNamedBarrierIdInHardwareRange(getOperation(), *id);
}

// -- AsyncSharedStoreOp --
LogicalResult AsyncSharedStoreOp::verify() {
  // PTX defines weak shared::cluster st.async as UB for a one-CTA cluster.
  if (gpu::lookupNumCTAs(getOperation()) < 2)
    return emitOpError("requires at least two CTAs in the cluster");
  if (!getDst().getType().getMutableMemory())
    return emitOpError("cannot store into immutable memory");
  if (failed(triton::gpu::verifyMemoryOpTypes(*this, getSrc().getType(),
                                              getDst().getType())))
    return failure();

  auto srcTy = getSrc().getType();
  auto dstTy = getDst().getType();
  unsigned bitwidth = getIntOrFloatOrPtrBitWidth(srcTy.getElementType());

  auto regLayout = toLinearLayout(srcTy);
  auto sharedLayout = toLinearLayoutIgnoringPadding(dstTy);
  auto kBlock = StringAttr::get(getContext(), "block");
  auto cvt = invertAndComposeLocal(sharedLayout, regLayout, {kBlock});
  std::optional<int> maybeMaxVecElems;
  if (isPaddedEncoding(dstTy.getEncoding()))
    maybeMaxVecElems = getMinInterval(dstTy.getEncoding());
  auto vectorization =
      largestVectorisation(getContext(), cvt, bitwidth, maybeMaxVecElems);
  unsigned elemsPerVec = vectorization.first;
  if (elemsPerVec * bitwidth < 32)
    return emitOpError("requires a layout vectorizing stores to at least 32 "
                       "bits");
  return success();
}

TypedValue<MemDescType> AsyncSharedStoreOp::getBarrier() {
  return getMbarrier();
}

// -- FenceMBarrierInitReleaseClusterOp --
LogicalResult FenceMBarrierInitReleaseClusterOp::verify() {
  // FB: comment out these because we allow the op in frontend/ttir, where the
  // ir does not have tlx cluster dim yet int numCTAs =
  // triton::gpu::lookupNumCTAs(getOperation()); if (numCTAs <= 1)
  //   return emitOpError("requires ttg.num-ctas > 1");
  return success();
}

// -- ClusterArriveOp --
LogicalResult ClusterArriveOp::verify() {
  // FB: verifier intentionally relaxed. The numCTAs > 1 check is omitted
  // because the TLX frontend emits this op in frontend/ttir before the cluster
  // dim is known. The upstream #9456 "cannot be inside ttg.warp_specialize"
  // restriction is also NOT enforced here: Meta Triton's
  // automatic-warp-specialization and TLX Blackwell pipelines legitimately
  // place ttng.cluster_arrive inside a ttg.warp_specialize region, and Meta
  // Triton's ClusterArriveOpConversion lowers it there (all-warps wrapping).
  // Enforcing the restriction made PassManager::run fail across the Blackwell
  // autows/TLX targets.
  return success();
}

// -- ClusterWaitOp --
LogicalResult ClusterWaitOp::verify() {
  // FB: verifier intentionally relaxed (see ClusterArriveOp::verify).
  return success();
}

// -- TwoCTAPeerGatherOp --
LogicalResult TwoCTAPeerGatherOp::verify() {
  auto sourceType = dyn_cast<RankedTensorType>(getSrc().getType());
  auto resultType = dyn_cast<RankedTensorType>(getResult().getType());
  if (!sourceType || !resultType || sourceType.getRank() != 2 ||
      resultType.getRank() != 2)
    return emitOpError("requires rank-two source and result tensors");
  if (getNumCTAs() != 2)
    return emitOpError("currently supports exactly two CTAs");
  if (getSplitDim() < 0 || getSplitDim() >= sourceType.getRank())
    return emitOpError("split_dim must name a source dimension");
  if (sourceType.getShape()[getSplitDim()] % getNumCTAs() != 0)
    return emitOpError("split dimension must be evenly divisible by num_ctas");
  if (sourceType.getElementType() != resultType.getElementType() ||
      sourceType.getNumElements() != resultType.getNumElements())
    return emitOpError(
        "source and result must preserve element type and element count");
  return success();
}

// -- TwoCTAPeerRelayOp --
LogicalResult TwoCTAPeerRelayOp::verify() {
  auto type = getSrc().getType();
  if (!isa<SharedMemorySpaceAttr>(type.getMemorySpace()))
    return emitOpError("requires a shared-memory source");
  return success();
}

static LogicalResult verifyClusterIsMultiCTA(Operation *op) {
  int numCTAs = triton::gpu::lookupNumCTAs(op);
  // A two-CTA AutoWS kernel forms its pair through the module's cluster dims
  // rather than ttg.num-ctas, so take the larger of the two: the op is legal
  // whenever the launch actually has more than one CTA per cluster.
  if (auto mod = op->getParentOfType<ModuleOp>()) {
    auto dims = triton::gpu::TritonGPUDialect::getClusterDims(mod);
    numCTAs = std::max(numCTAs, dims[0] * dims[1] * dims[2]);
  }
  if (numCTAs <= 1)
    return op->emitOpError("requires more than one CTA per cluster, from "
                           "either ttg.num-ctas or ttg.cluster-dim-{x,y,z}");
  return success();
}

// -- ClusterBarrierOp --
LogicalResult ClusterBarrierOp::verify() {
  if (failed(verifyClusterIsMultiCTA(getOperation())))
    return failure();
  auto func = getOperation()->getParentOfType<FunctionOpInterface>();
  if (!func)
    return emitOpError("must be inside a kernel function");
  if (triton::isKernel(func))
    return success();
  // Inlineable Triton helpers are verified before the inliner moves their
  // bodies into the kernel.
  if (auto tritonFunc = dyn_cast<triton::FuncOp>(func.getOperation())) {
    auto noinline = tritonFunc->getAttrOfType<BoolAttr>("noinline");
    if (!noinline || !noinline.getValue())
      return success();
  }
  return emitOpError("must be inside a kernel function");
}

// -- InvalBarrierOp --
TypedValue<MemDescType> InvalBarrierOp::getBarrier() { return getAlloc(); }

static LogicalResult verifyBarrierFromCTA(Operation *op, Value barrier,
                                          std::optional<uint32_t> fromCTA) {
  if (!fromCTA)
    return success();

  auto barrierTy = cast<MemDescType>(barrier.getType());
  uint32_t numCTAs = gpu::lookupNumCTAs(op);
  if (*fromCTA >= numCTAs)
    return op->emitOpError("fromCTA must be in the range [0, num_ctas - 1]");

  auto expectedCGALayout =
      CGAEncodingAttr::get1DLayout(op->getContext(), numCTAs);
  if (barrierTy.getRank() != 1 || barrierTy.getNumElements() != numCTAs ||
      getCGALayout(barrierTy.getEncoding()) != expectedCGALayout)
    return op->emitOpError("fromCTA requires a 1D barrier with one element "
                           "per CTA and canonical CGA layout");
  return success();
}

template <typename BarrierOp>
static LogicalResult canonicalizeBarrierFromCTA(BarrierOp op,
                                                PatternRewriter &rewriter) {
  if (op.getFromCTA() != gpu::lookupNumCTAs(op) - 1)
    return failure();
  rewriter.modifyOpInPlace(op, [&] { op.setFromCTAAttr(IntegerAttr()); });
  return success();
}

// -- BarrierExpectOp --
LogicalResult BarrierExpectOp::verify() {
  if (failed(verifyBarrierFromCTA(*this, getAlloc(), getFromCTA())))
    return failure();
  if (getPerWarp()) {
    int numWarps = gpu::lookupNumWarps(*this);
    if (numWarps <= 1 || getSize() % numWarps != 0)
      return emitOpError("per_warp requires multiple warps and size divisible "
                         "by the warp count");
  }
  return success();
}

LogicalResult BarrierExpectOp::canonicalize(BarrierExpectOp op,
                                            PatternRewriter &rewriter) {
  if (succeeded(eraseIfPredicateIsFalse(op, rewriter)))
    return success();
  return canonicalizeBarrierFromCTA(op, rewriter);
}

bool BarrierExpectOp::isPerWarp() { return getPerWarp(); }

Value BarrierExpectOp::getPredicateOperand() { return getPred(); }

void BarrierExpectOp::setPredicateOperand(Value pred) {
  getPredMutable().assign(pred);
}

Type BarrierExpectOp::getPredicateOperandTypeLike() {
  return getPred().getType();
}
TypedValue<MemDescType> BarrierExpectOp::getBarrier() { return getAlloc(); }

// -- WaitBarrierOp --
// Forward declaration. The single Meta Triton-adapted definition lives below
// near verifyTMABarrierLayout; Meta Triton deliberately tolerates an unset CGA
// layout, so we keep that version rather than the upstream hard-failing one
// this cherry-pick carried.
static LogicalResult verifyBarrierCGALayout(Operation *op, Value barrier,
                                            CGAEncodingAttr expectedCGALayout,
                                            StringRef barrierName);

LogicalResult WaitBarrierOp::canonicalize(WaitBarrierOp op,
                                          PatternRewriter &rewriter) {
  // Dependencies keep allocations live even when the wait is predicated off.
  if (!op.getDeps().empty())
    return failure();
  return eraseIfPredicateIsFalse(op, rewriter);
}

Value WaitBarrierOp::getPredicateOperand() { return getPred(); }

void WaitBarrierOp::setPredicateOperand(Value pred) {
  getPredMutable().assign(pred);
}

Type WaitBarrierOp::getPredicateOperandTypeLike() {
  return IntegerType::get(getContext(), 1);
}
TypedValue<MemDescType> WaitBarrierOp::getBarrier() { return getAlloc(); }

// -- ArriveBarrierOp --
LogicalResult ArriveBarrierOp::verify() {
  if (getCount() < 1)
    return emitOpError("count must be greater than or equal to 1");
  // Frontends can set per_warp before the op is placed under a warp count, so
  // only check it once the count is known.
  if (getPerWarp()) {
    std::optional<int> numWarps = gpu::maybeLookupNumWarps(*this);
    if (numWarps && *numWarps <= 1)
      return emitOpError("per_warp requires multiple warps");
  }
  if (isMulticast()) {
    if (getPerThread())
      return emitOpError("multicast arrive does not support perThread");
    int physicalNumCTAs = triton::gpu::lookupPhysicalNumCTAs(getOperation());
    if (physicalNumCTAs <= 1)
      return emitOpError(
          "multicast arrive requires more than one CTA per cluster");
    if (!llvm::isPowerOf2_32(physicalNumCTAs))
      return emitOpError(
          "multicast arrive requires a power-of-two physical cluster size");
    uint32_t multicastCTA = getMulticastCTA();
    for (int ctaRank = 0; ctaRank < physicalNumCTAs; ++ctaRank) {
      if ((static_cast<uint32_t>(ctaRank) | multicastCTA) >=
          static_cast<uint32_t>(physicalNumCTAs))
        return emitOpError(
            "multicastCTA selects a CTA outside the physical cluster");
    }
    // Logical multi-CTA programs distribute a barrier across their CTAs.
    // ctas_per_cga instead runs one program per CTA, so each barrier stays
    // local even though its arrivals can multicast across the physical cluster.
    int layoutNumCTAs = triton::gpu::lookupNumCTAs(getOperation());
    auto expectedCGALayout =
        CGAEncodingAttr::get1DLayout(getContext(), layoutNumCTAs);
    if (failed(verifyBarrierCGALayout(*this, getAlloc(), expectedCGALayout,
                                      "multicast barrier")))
      return failure();
  }
  if (failed(verifyBarrierFromCTA(*this, getAlloc(), getFromCTA())))
    return failure();
  if (isMulticast() && getFromCTA() &&
      *getFromCTA() != gpu::lookupNumCTAs(getOperation()) - 1)
    return emitOpError("fromCTA cannot be combined with multicast arrive");
  return success();
}

LogicalResult ArriveBarrierOp::canonicalize(ArriveBarrierOp op,
                                            PatternRewriter &rewriter) {
  if (succeeded(eraseIfPredicateIsFalse(op, rewriter)))
    return success();
  return canonicalizeBarrierFromCTA(op, rewriter);
}

bool ArriveBarrierOp::isPerWarp() { return getPerWarp(); }

Value ArriveBarrierOp::getPredicateOperand() { return getPred(); }

void ArriveBarrierOp::setPredicateOperand(Value pred) {
  getPredMutable().assign(pred);
}

Type ArriveBarrierOp::getPredicateOperandTypeLike() {
  return IntegerType::get(getContext(), 1);
}

TypedValue<MemDescType> ArriveBarrierOp::getBarrier() { return getAlloc(); }
// -- VoteBallotSyncOp --
LogicalResult VoteBallotSyncOp::verify() {
  Type predType = getPred().getType();
  Type resultType = getResult().getType();

  bool predIsTensor = isa<RankedTensorType>(predType);
  bool resultIsTensor = isa<RankedTensorType>(resultType);

  // Both must be scalars or both must be tensors
  if (predIsTensor != resultIsTensor) {
    return emitOpError("predicate and result must both be scalars or both be "
                       "tensors, got pred=")
           << predType << " and result=" << resultType;
  }

  if (predIsTensor) {
    auto predTensorType = cast<RankedTensorType>(predType);
    auto resultTensorType = cast<RankedTensorType>(resultType);

    // Check element types
    if (!predTensorType.getElementType().isInteger(1)) {
      return emitOpError("tensor predicate must have i1 element type, got ")
             << predTensorType.getElementType();
    }
    if (!resultTensorType.getElementType().isInteger(32)) {
      return emitOpError("tensor result must have i32 element type, got ")
             << resultTensorType.getElementType();
    }

    // Shapes must match
    if (predTensorType.getShape() != resultTensorType.getShape()) {
      return emitOpError("predicate and result tensor shapes must match, got ")
             << predTensorType.getShape() << " vs "
             << resultTensorType.getShape();
    }

    // Encodings must match (if present)
    if (predTensorType.getEncoding() != resultTensorType.getEncoding()) {
      return emitOpError(
                 "predicate and result tensor encodings must match, got ")
             << predTensorType.getEncoding() << " vs "
             << resultTensorType.getEncoding();
    }
  } else {
    // Scalar case
    if (!predType.isInteger(1)) {
      return emitOpError("scalar predicate must be i1, got ") << predType;
    }
    if (!resultType.isInteger(32)) {
      return emitOpError("scalar result must be i32, got ") << resultType;
    }
  }

  return success();
}
// -- TMA operation verifiers --
static std::string formatCGALayout(CGAEncodingAttr cgaLayout) {
  std::string str;
  llvm::raw_string_ostream os(str);
  auto kBlock = StringAttr::get(cgaLayout.getContext(), "block");
  os << "[";
  llvm::interleaveComma(cgaLayout.getLinearLayout().getBases().lookup(kBlock),
                        os, [&](const auto &basis) {
                          os << "[";
                          llvm::interleaveComma(basis, os);
                          os << "]";
                        });
  os << "]";
  return os.str();
}

static LogicalResult verifyBarrierCGALayout(Operation *op, Value barrier,
                                            CGAEncodingAttr expectedCGALayout,
                                            StringRef barrierName) {
  auto barrierTy = cast<MemDescType>(barrier.getType());
  auto actualCGALayout = getCGALayout(barrierTy.getEncoding());
  // Meta Triton divergence: Meta Triton's TMA kernels commonly leave the
  // barrier CGA layout unset (empty block bases = the default single-CTA
  // layout) rather than spelling out the explicit form upstream emits. Treat an
  // unset layout as satisfying the expectation instead of hard-failing (mirrors
  // verifyTMAEncoding's skip-when-no-encoding behavior below). This keeps the
  // check meaningful for barriers that DO carry an explicit CGA layout.
  auto kBlock = StringAttr::get(op->getContext(), "block");
  if (actualCGALayout.getLinearLayout().getBases().lookup(kBlock).empty())
    return success();
  if (actualCGALayout != expectedCGALayout)
    return op->emitOpError() << barrierName << " cga_layout must be "
                             << formatCGALayout(expectedCGALayout) << ", got "
                             << formatCGALayout(actualCGALayout);
  return success();
}

static LogicalResult verifyTMABarrierLayout(Operation *op, Value barrier) {
  auto twoCTAsAttr =
      op->getParentOfType<ModuleOp>()->getAttrOfType<BoolAttr>(AttrTwoCTAsName);
  if (!twoCTAsAttr)
    return success();

  auto ctx = op->getContext();
  int numCTAs = gpu::lookupNumCTAs(op);
  auto barrierTy = cast<MemDescType>(barrier.getType());
  auto actualCGALayout = getCGALayout(barrierTy.getEncoding());
  auto oneCTACGALayout = CGAEncodingAttr::get1DLayout(ctx, numCTAs);
  if (actualCGALayout == oneCTACGALayout)
    return success();

  if (twoCTAsAttr.getValue()) {
    auto kBlock = StringAttr::get(ctx, "block");
    auto dim = standardOutDimNames(ctx, /*rank=*/1)[0];
    auto twoCTACGALayout = CGAEncodingAttr::get(
        ctx, LinearLayout::zeros1D(2, kBlock, dim) *
                 LinearLayout::identity1D(numCTAs / 2, kBlock, dim));
    if (actualCGALayout == twoCTACGALayout)
      return success();
    return op->emitOpError() << "TMA barrier cga_layout must be "
                             << formatCGALayout(oneCTACGALayout) << " or "
                             << formatCGALayout(twoCTACGALayout) << ", got "
                             << formatCGALayout(actualCGALayout);
  }

  return op->emitOpError() << "TMA barrier cga_layout must be "
                           << formatCGALayout(oneCTACGALayout) << ", got "
                           << formatCGALayout(actualCGALayout);
}

static LogicalResult verifyTMAEncoding(Operation *op, TensorDescInterface desc,
                                       MemDescType memDesc) {
  auto nvmma = dyn_cast<NVMMASharedEncodingAttr>(memDesc.getEncoding());
  if (!nvmma)
    return op->emitOpError("TMA descriptor must have NVMMA shared layout");
  if (nvmma.getRank() != memDesc.getRank())
    return op->emitOpError("TMA shared memory and layout ranks must match");
  auto descBlockEnc = desc.getSharedLayout();
  auto descEnc = dyn_cast_if_present<NVMMASharedEncodingAttr>(descBlockEnc);
  // If the descriptor has no encoding yet (e.g., before
  // optimize-descriptor-encoding pass), skip the match check.
  if (descBlockEnc) {
    // NOTE: Cannot do descEnc != enc as the encodings may differ in rank for
    // rank-reducing loads
    if (!descEnc || descEnc.getTransposed() != nvmma.getTransposed() ||
        descEnc.getSwizzlingByteWidth() != nvmma.getSwizzlingByteWidth() ||
        descEnc.getElementBitWidth() != nvmma.getElementBitWidth() ||
        descEnc.isPaddedFp4() != nvmma.isPaddedFp4()) {
      return op->emitOpError("TMA descriptor layout must match shared layout, "
                             "but got descriptor layout ")
             << descEnc << " and shared memory layout " << nvmma;
    }
    if (descEnc.getPadding() != nvmma.getPadding())
      return op->emitOpError(
          "TMA descriptor and shared memory packing must match");
  }
  if (nvmma.isPaddedFp6()) {
    bool store = isa<AsyncTMACopyLocalToGlobalOp>(op);
    auto required = store ? NVMmaPadding::B6P2x16 : NVMmaPadding::B6x16P32;
    if (nvmma.getPadding() != required)
      return op->emitOpError(
          "FP6 loads require b6x16_p32 and stores require b6p2x16");
    if (!memDesc.getElementType().isInteger(8) || !isa<TensorDescType>(desc) ||
        (!store && !isa<AsyncTMACopyGlobalToLocalOp>(op)))
      return op->emitOpError(
          "FP6 only supports tiled TMA loads and stores with byte storage");
    auto swizzle = nvmma.getSwizzlingByteWidth();
    auto shape = desc.getShape();
    auto width = gpu::getShapePerCTA(nvmma, shape).back();
    if (width == 64) {
      if (!store || swizzle || shape.size() < 2 || shape.size() > 5 ||
          shape.back() != width || memDesc.getShape() != shape ||
          nvmma != descEnc)
        return op->emitOpError("64-value FP6 TMA requires a matching "
                               "unswizzled rank-2 to rank-5 store");
    } else if (width < 128 || (swizzle ? swizzle : width) != 128)
      return op->emitOpError("FP6 TMA requires a 128-value box");
  }
  if (nvmma.getTransposed())
    return op->emitOpError("TMA descriptor layout must not be transposed");
  auto splits = nvmma.getCGALayout().getCTASplitNum();
  // Gather/scatter get row positions from the x-offsets layout.
  unsigned firstDim = isa<AsyncTMAGatherOp, AsyncTMAScatterOp>(op) ? 1 : 0;
  for (unsigned dim = firstDim; dim < memDesc.getRank(); ++dim)
    if (memDesc.getDimSize(dim) < splits[dim])
      return op->emitOpError(
                 "TMA shared-memory shape must cover every CTA split")
             << ": dimension " << dim << " has size " << memDesc.getDimSize(dim)
             << " but " << splits[dim] << " CTA splits";
  if (!triton::tools::isNpotAllowed())
    return success();
  TMAMode mode =
      isa<TensorDescIm2ColType>(desc) ? TMAMode::Im2Col : TMAMode::Tiled;
  if (auto reason = getNpotTMAUnsupportedReason(memDesc, mode))
    return op->emitOpError(*reason);
  return success();
}

// A box lands densely in shared memory (PTX ISA 5.5.7). getTMABlockShape caps
// each box dim at 256 and sets a swizzled inner box to the swizzle span, so
// those cuTensorMapEncodeTiled boxDim rules (cuda.h) hold by construction.
std::optional<std::string> getNpotTMAUnsupportedReason(MemDescType ty,
                                                       TMAMode mode) {
  // The box rules below judge the view, but its layout is the allocation's.
  if (gpu::isPow2ViewOfNpotAlloc(ty))
    return "NPOT TMA to a pow2 view of an NPOT allocation is not yet supported";
  SmallVector<int64_t> shape = getShapePerCTA(ty);
  if (llvm::all_of(shape, llvm::isPowerOf2_64))
    return std::nullopt;
  auto nvmma = dyn_cast<NVMMASharedEncodingAttr>(ty.getEncoding());
  if (!nvmma || nvmma.getTransposed() ||
      nvmma.getPadding() != NVMmaPadding::None || mode != TMAMode::Tiled)
    return "NPOT TMA tile needs a tiled, untransposed, unpadded NVMMA layout";
  auto kBlock = StringAttr::get(ty.getContext(), "block");
  if (nvmma.getCGALayout().getLinearLayout().getInDimSize(kBlock) != 1)
    return "NPOT TMA tile across CTAs is not yet supported";
  auto boxOf = [&](ArrayRef<int64_t> tile) {
    return triton::gpu::getTMABlockShape(
        tile, nvmma.getElementBitWidth(), nvmma.getSwizzlingByteWidth(),
        /*fp4Padded=*/false, /*isTransposed=*/false, /*packedSize=*/true,
        /*emitError=*/nullptr, mode);
  };
  auto pow2Shape =
      getNpotPow2AllocShape(dropPipeliningDim(ty.getAllocShape(), nvmma));
  auto box = boxOf(shape);
  auto pow2AllocBox = boxOf(pow2Shape);
  if (failed(box) || failed(pow2AllocBox) ||
      failed(nvmmaSharedToLinearLayout(pow2Shape, nvmma, mode,
                                       /*disableSwizzle=*/false,
                                       /*emitErrors=*/false)))
    return "NPOT TMA tile has no NVMMA shared layout";
  for (auto [dim, extent, size, pow2AllocSize] :
       llvm::enumerate(shape, *box, *pow2AllocBox)) {
    // PTX ISA 5.5.3.1: the whole box is copied, so boxes must tile the extent.
    if (extent % size != 0)
      return ("NPOT TMA box " + Twine(size) + " does not divide extent " +
              Twine(extent))
          .str();
    // Below dim 0, a box narrower than the layout's would change its pitch.
    if (dim != 0 && size != pow2AllocSize)
      return "NPOT TMA box pitch differs from its shared layout";
  }
  // cuTensorMapEncodeTiled (cuda.h): the inner box spans a multiple of 16 B.
  if (box->back() * nvmma.getElementBitWidth() % 128 != 0)
    return "NPOT TMA box inner dimension is not a multiple of 16 bytes";
  return std::nullopt;
}

static LogicalResult verifyAsyncTMALoadOp(Operation *op,
                                          TensorDescInterface desc,
                                          TypedValue<MemDescType> barrier,
                                          MemDescType resultType) {
  if (failed(verifyTMABarrierLayout(op, barrier)))
    return failure();
  if (!resultType.getMutableMemory())
    return op->emitOpError("cannot store into immutable memory");
  if (failed(verifyTMAEncoding(op, desc, resultType)))
    return failure();
  auto block = StringAttr::get(op->getContext(), "block");
  uint32_t barrierMask =
      toLinearLayout(barrier.getType()).getFreeVariableMasks().lookup(block);
  auto shape =
      dropPipeliningDim(resultType.getShape(), resultType.getEncoding());
  auto allocation = toLinearLayoutIgnoringPadding(resultType);
  for (auto [bit, basis] : llvm::enumerate(allocation.getBases().lookup(block)))
    for (auto [component, size] : llvm::zip_equal(basis, shape))
      if (component >= size && (bit || barrierMask > 1))
        return op->emitOpError(
            "TMA destination and completion barrier must belong to the same "
            "CTA or a CTA pair");
  return success();
}

static LogicalResult verifyAsyncTMAStoreOp(Operation *op,
                                           TypedValue<TensorDescType> desc,
                                           MemDescType srcType) {
  Attribute srcEnc = srcType.getEncoding();
  // `cp.async.bulk.tensor` to global memory and `cp.reduce.async.bulk.tensor`
  // do not support fp4_padded operands.
  if (isFp4Padded(srcEnc))
    return op->emitOpError("does not support fp4_padded operands");
  if (NVMMASharedEncodingAttr::isPackedFp6(srcEnc))
    return op->emitOpError("does not support fp6_padded operands");
  auto shape = dropPipeliningDim(srcType.getShape(), srcEnc);
  auto allocation = toLinearLayoutIgnoringPadding(srcType);
  auto block = StringAttr::get(op->getContext(), "block");
  for (const auto &basis : allocation.getBases().lookup(block))
    for (auto [component, size] : llvm::zip_equal(basis, shape))
      if (component >= size)
        return op->emitOpError(
            "source subview may have an origin in another CTA");
  return verifyTMAEncoding(op, desc.getType(), srcType);
}

static LogicalResult verifyAsyncTMAGatherScatterOp(Operation *op,
                                                   ShapedType blockType,
                                                   MemDescType memDescType,
                                                   ShapedType indicesType) {
  if (blockType.getRank() != 2)
    return op->emitOpError("descriptor block must be a 2D tensor, but got ")
           << blockType;
  if (blockType.getShape()[0] != 1)
    return op->emitOpError("descriptor block must have exactly 1 row, but got ")
           << blockType;
  if (failed(verifyGatherScatterResultType(op, memDescType, indicesType)))
    return failure();

  if (memDescType.getShape()[1] != blockType.getShape()[1])
    return op->emitOpError("result tensor number of columns must match block (")
           << blockType.getShape()[1] << "), but got " << memDescType;
  if (memDescType.getElementType() != blockType.getElementType())
    return op->emitOpError("result tensor element type must match block (")
           << blockType.getElementType() << "), but got " << memDescType;

  auto xOffsetsType = cast<RankedTensorType>(indicesType);
  if (xOffsetsType.getEncoding()) {
    auto xCoordsLayout = triton::gpu::toLinearLayout(xOffsetsType);
    auto kLane = StringAttr::get(op->getContext(), "lane");
    if (getContigPerThread(xOffsetsType).front() < 4)
      return op->emitOpError(
          "x offsets must have at least 4 contiguous elements per thread");
    unsigned threadsPerWarp = xCoordsLayout.getInDimSize(kLane);
    if (xCoordsLayout.getFreeVariableMasks()[kLane] != (threadsPerWarp - 1))
      return op->emitOpError("x offsets must be broadcasted across each warp");
    auto kBlock = StringAttr::get(op->getContext(), "block");
    auto kDim0 = StringAttr::get(op->getContext(), "dim0");
    auto rowsCGA = getCGALayout(memDescType.getEncoding())
                       .getLinearLayout()
                       .sublayout({kBlock}, {kDim0});
    auto xOffsetsCGA =
        getCGALayout(xOffsetsType.getEncoding()).getLinearLayout();
    if (rowsCGA != xOffsetsCGA)
      return op->emitOpError(
          "x offsets must have the same row CGA layout as the memdesc");
  }
  return success();
}

// Helper to determine if the descriptor type is for im2col mode
static bool isIm2ColDescriptor(Type descType) {
  return isa<TensorDescIm2ColType>(descType);
}

static LogicalResult verifyAsyncTMACoords(Operation *op, ValueRange coords,
                                          TensorDescInterface desc,
                                          bool isIm2Col) {
  unsigned blockRank = desc.getShape().size();

  if (isIm2Col) {
    // For IM2COL mode, coordinates are for the full tensor (3D-5D)
    // not the 2D block shape
    if (coords.size() < 3)
      return op->emitOpError(
                 "IM2COL mode requires at least 3D coordinates, but got ")
             << coords.size() << "D";
    if (coords.size() > 5)
      return op->emitOpError(
                 "IM2COL mode supports at most 5D coordinates, but got ")
             << coords.size() << "D";
  } else {
    // For TILED mode, coordinates must match the block rank
    if (coords.size() != blockRank) {
      return op->emitOpError("expected ")
             << blockRank << " coordinates, but got " << coords.size();
    }
    if (coords.size() < 1 || coords.size() > 5)
      return op->emitOpError("must have between 1 and 5 coordinates");
  }
  return success();
}

static LogicalResult verifyAsyncTMACoords(Operation *op, ValueRange coords,
                                          TensorDescInterface desc,
                                          TensorMode tensorMode) {
  unsigned blockRank = desc.getBlockType().getRank();

  if (tensorMode == TensorMode::IM2COL) {
    if (coords.size() < 3)
      return op->emitOpError(
                 "IM2COL mode requires at least 3D coordinates, but got ")
             << coords.size() << "D";
    if (coords.size() > 5)
      return op->emitOpError(
                 "IM2COL mode supports at most 5D coordinates, but got ")
             << coords.size() << "D";
  } else {
    if (coords.size() != blockRank) {
      return op->emitOpError("expected ")
             << blockRank << " coordinates, but got " << coords.size();
    }
    if (coords.size() < 1 || coords.size() > 5)
      return op->emitOpError("must have between 1 and 5 coordinates");
  }
  return success();
}

static LogicalResult verifyTMAMode(Operation *op, TensorMode tensorMode,
                                   ValueRange coords, ValueRange offsets) {
  if (tensorMode == TensorMode::IM2COL) {
    if (offsets.empty())
      return op->emitOpError("IM2COL mode requires offsets to be provided");

    // For IM2COL mode, the number of offsets should be coord.size() - 2
    // 4D tensors (4 coords) need 2 offsets, 5D tensors (5 coords) need 3
    // offsets
    size_t expectedOffsets = coords.size() - 2;
    if (offsets.size() != expectedOffsets) {
      return op->emitOpError("IM2COL mode with ")
             << coords.size() << "D coordinates requires " << expectedOffsets
             << " offsets, but got " << offsets.size();
    }
  } else {
    // TILED mode should not have offsets
    if (!offsets.empty())
      return op->emitOpError("TILED mode does not support offsets");
  }
  return success();
}

bool AsyncTMAReduceOp::isSupportedReduceKind(DescriptorReduceKind kind,
                                             Type elementType) {
  bool isInt32 = elementType.isInteger(32);
  bool isInt32Or64 = isInt32 || elementType.isInteger(64);
  bool isNotSignedInt64 =
      elementType.isInteger(64) && !elementType.isSignedInteger();
  bool isF16OrBF16 = elementType.isF16() || elementType.isBF16();
  switch (kind) {
  case DescriptorReduceKind::ADD:
    return isInt32 || isNotSignedInt64 || elementType.isF32() || isF16OrBF16;
  case DescriptorReduceKind::MIN:
  case DescriptorReduceKind::MAX:
    return isInt32Or64 || isF16OrBF16;
  case DescriptorReduceKind::AND:
  case DescriptorReduceKind::OR:
  case DescriptorReduceKind::XOR:
    return isInt32Or64;
  case DescriptorReduceKind::INC:
  case DescriptorReduceKind::DEC:
    return false;
  case DescriptorReduceKind::NONE:
    break;
  }
  llvm_unreachable("unexpected reduce kind for async_tma_reduce");
}

static LogicalResult verifyTMACachePolicy(Operation *op, Attribute attr) {
  if (attr) {
    if (auto policy = dyn_cast<triton::CachePolicyAttr>(attr)) {
      if (policy.getCacheModifier() != triton::CacheModifier::NONE)
        return op->emitOpError("TMA operations do not support cache modifiers");
    } else if (auto policy = dyn_cast<CachePolicyAttr>(attr)) {
      if (policy.getCacheModifier() != triton::CacheModifier::NONE)
        return op->emitOpError("TMA operations do not support cache modifiers");
      if (policy.getL1() != CacheEvictionPriority::NONE)
        return op->emitOpError(
            "TMA operations do not support L1 eviction policies");
      if (policy.getL2PrefetchSize())
        return op->emitOpError(
            "TMA operations do not support L2 prefetch size");
    } else {
      return op->emitOpError("unsupported TMA cache policy attribute ") << attr;
    }
  }
  return success();
}

// -- AsyncBulkCopyGlobalToLocalOp --
BulkCopyLayout getBulkCopyLayout(gpu::MemDescType type) {
  auto layout = toLinearLayout(type);
  auto block = StringAttr::get(type.getContext(), "block");
  unsigned broadcastMask = layout.getFreeVariableMasks().lookup(block);
  unsigned splitMask = (layout.getInDimSize(block) - 1) & ~broadcastMask;
  unsigned numTiles = 1u << llvm::popcount(splitMask);
  unsigned elementBytes = getIntOrFloatOrPtrBitWidth(type.getElementType()) / 8;
  return {unsigned(type.getNumElements() / numTiles) * elementBytes, splitMask,
          broadcastMask};
}

int64_t AsyncBulkCopyGlobalToLocalOp::getNumBytesPerCTA() {
  auto layout = getBulkCopyLayout(getDst().getType());
  return getNumBytes() / (1u << llvm::popcount(layout.splitMask));
}

static LogicalResult verifyBulkCopy(Operation *op, gpu::MemDescType sharedTy,
                                    PointerType ptrTy, int64_t numBytes,
                                    bool isStore) {
  StringRef role = isStore ? "source" : "destination";
  auto emitOpError = [&](const Twine &message) {
    return op->emitOpError(message);
  };
  if (!isa<SharedMemorySpaceAttr>(sharedTy.getMemorySpace()))
    return emitOpError(role + " must be in shared memory");
  if (!isStore && !sharedTy.getMutableMemory())
    return emitOpError("cannot copy into immutable memory");
  auto encoding = cast<SharedEncodingTrait>(sharedTy.getEncoding());
  if (isa<PartitionedSharedEncodingAttr>(encoding))
    return emitOpError(
        "cannot span separately allocated shared-memory partitions");
  if (isPaddedEncoding(encoding))
    return emitOpError("does not support padded shared-memory layouts");
  if (encoding.getAlignment() < 16)
    return emitOpError(role + " layout must guarantee 16-byte alignment");
  unsigned elementBytes =
      getIntOrFloatOrPtrBitWidth(sharedTy.getElementType()) / 8;
  if (!elementBytes)
    return emitOpError(role + " elements must occupy at least one byte");

  auto linear = toLinearLayout(sharedTy);
  if (linear.getNumOutDims() != sharedTy.getRank())
    return emitOpError(role + " must select a single shared-memory buffer");
  auto withinView = [&](ArrayRef<int32_t> basis) {
    return llvm::all_of(
        llvm::zip_equal(basis, sharedTy.getShape()),
        [](auto pair) { return std::get<0>(pair) < std::get<1>(pair); });
  };
  auto block = StringAttr::get(op->getContext(), "block");
  if (!llvm::all_of(linear.getBases().lookup(block), withinView))
    return emitOpError(role + " view must not slice across CTAs");
  auto layout = getBulkCopyLayout(sharedTy);
  unsigned elements = layout.bytesPerCTA / elementBytes;
  auto offset = StringAttr::get(op->getContext(), "offset");
  // The low offset bits must cover exactly the view; higher bits select its
  // origin. This admits dense swizzled tiles (copied in physical byte order),
  // but rejects strided or swizzled subviews with holes. No inverse is needed.
  for (auto [bit, basis] : llvm::enumerate(linear.getBases().lookup(offset))) {
    if (withinView(basis) != ((uint64_t{1} << bit) < elements))
      return emitOpError(role +
                         " view must be contiguous in physical shared memory");
  }
  if (layout.bytesPerCTA < 16)
    return emitOpError(role + " view must contain at least 16 bytes per CTA");
  if (ptrTy.getAddressSpace() != PtrAddrSpace::Global)
    return emitOpError(isStore ? "requires a global-memory destination pointer"
                               : "requires a global-memory source pointer");
  unsigned numTiles = 1u << llvm::popcount(layout.splitMask);
  if (numBytes <= 0 || numBytes % (16 * numTiles))
    return emitOpError(
        "total byte count must be a positive multiple of 16 times "
        "the number of distinct CTA tiles");
  if ((numBytes / numTiles) > layout.bytesPerCTA)
    return emitOpError("total byte count exceeds the " + role +
                       " view capacity");
  if (linear.getInDimSize(block) > 1 &&
      (numBytes / numTiles) != layout.bytesPerCTA)
    return emitOpError("multi-CTA copies must fill the entire " + role +
                       " view");
  return success();
}

LogicalResult AsyncBulkCopyGlobalToLocalOp::verify() {
  if (failed(verifyBulkCopy(*this, getDst().getType(), getSrc().getType(),
                            getNumBytes(), /*isStore=*/false)))
    return failure();
  auto block = StringAttr::get(getContext(), "block");
  if (toLinearLayout(getBarrier().getType())
          .getFreeVariableMasks()
          .lookup(block))
    return emitOpError("requires a separate completion barrier in each CTA");
  return success();
}

int64_t AsyncBulkCopyLocalToGlobalOp::getNumBytesPerCTA() {
  auto layout = getBulkCopyLayout(getSrc().getType());
  return getNumBytes() / (1u << llvm::popcount(layout.splitMask));
}

LogicalResult AsyncBulkCopyLocalToGlobalOp::verify() {
  return verifyBulkCopy(*this, getSrc().getType(), getDst().getType(),
                        getNumBytes(), /*isStore=*/true);
}

LogicalResult
AsyncBulkCopyLocalToGlobalOp::canonicalize(AsyncBulkCopyLocalToGlobalOp op,
                                           PatternRewriter &rewriter) {
  return eraseIfPredicateIsFalse(op, rewriter);
}

Value AsyncBulkCopyLocalToGlobalOp::getPredicateOperand() { return getPred(); }

void AsyncBulkCopyLocalToGlobalOp::setPredicateOperand(Value pred) {
  getPredMutable().assign(pred);
}

Type AsyncBulkCopyLocalToGlobalOp::getPredicateOperandTypeLike() {
  return getPred().getType();
}

LogicalResult
AsyncBulkCopyGlobalToLocalOp::canonicalize(AsyncBulkCopyGlobalToLocalOp op,
                                           PatternRewriter &rewriter) {
  return eraseIfPredicateIsFalse(op, rewriter);
}

Value AsyncBulkCopyGlobalToLocalOp::getPredicateOperand() { return getPred(); }

void AsyncBulkCopyGlobalToLocalOp::setPredicateOperand(Value pred) {
  getPredMutable().assign(pred);
}

Type AsyncBulkCopyGlobalToLocalOp::getPredicateOperandTypeLike() {
  return getPred().getType();
}

// -- AsyncTMACopyGlobalToLocalOp --
LogicalResult
AsyncTMACopyGlobalToLocalOp::canonicalize(AsyncTMACopyGlobalToLocalOp op,
                                          PatternRewriter &rewriter) {
  return eraseIfPredicateIsFalse(op, rewriter);
}

LogicalResult AsyncTMACopyGlobalToLocalOp::verify() {
  // Do not silently accept obsolete attributes in generic textual IR.
  if ((*this)->hasAttr("cache") || (*this)->hasAttr("evict"))
    return emitOpError(
        "use cachePolicy instead of legacy cache/evict attributes");
  if (getIsVolatile())
    return emitOpError("volatile TMA loads are not supported");
  if (failed(verifyTMACachePolicy(*this, getCachePolicyAttr())))
    return failure();
  auto descType = getDesc().getType();
  bool isIm2Col = isIm2ColDescriptor(descType);
  auto descInterface = cast<TensorDescInterface>(descType);

  if (failed(verifyAsyncTMACoords(*this, getCoord(), descInterface, isIm2Col)))
    return failure();
  auto resultType = getResult().getType();
  if (failed(verifyDescriptorLoadStoreOp(*this, descType, resultType)))
    return failure();
  if (failed(verifyAsyncTMALoadOp(*this, descInterface, getBarrier(),
                                  getResult().getType())))
    return failure();
  if (failed(verifyTMAMode(*this,
                           isIm2Col ? TensorMode::IM2COL : TensorMode::TILED,
                           getCoord(), getOffsets())))
    return failure();
  if (getMulticast() && !getMulticastTargets() && !hasCGABroadcast(resultType))
    return emitOpError(
        "multicast requires the shared layout to broadcast across CTAs");
  return success();
}

Value AsyncTMACopyGlobalToLocalOp::getPredicateOperand() { return getPred(); }

void AsyncTMACopyGlobalToLocalOp::setPredicateOperand(Value pred) {
  getPredMutable().assign(pred);
}

Type AsyncTMACopyGlobalToLocalOp::getPredicateOperandTypeLike() {
  return getPred().getType();
}

// -- AsyncTMACopyLocalToGlobalOp --
LogicalResult AsyncTMACopyLocalToGlobalOp::verify() {
  if (failed(verifyTMACachePolicy(*this, getCachePolicyAttr())))
    return failure();
  // Store ops only support TILED mode
  if (failed(verifyAsyncTMACoords(*this, getCoord(), getDesc().getType(),
                                  /*isIm2Col=*/false)))
    return failure();
  MemDescType srcType = getSrc().getType();
  if (failed(verifyDescriptorLoadStoreOp(*this, getDesc().getType(), srcType)))
    return failure();
  return verifyAsyncTMAStoreOp(*this, getDesc(), srcType);
}

// -- AsyncStoreOp --
FailureOr<std::string> AsyncStoreOp::getReducePtxType(DescriptorReduceKind kind,
                                                      Type elementType,
                                                      bool isSigned) {
  bool isInt32 = elementType.isInteger(32);
  bool isInt64 = elementType.isInteger(64);
  bool isF16OrBF16 = elementType.isF16() || elementType.isBF16();
  std::string width = isInt32 ? "32" : "64";
  switch (kind) {
  case DescriptorReduceKind::ADD:
    // Integer ADD is the same on signed and unsigned bits; 64-bit only has u64.
    if (isInt32)
      return std::string(isSigned ? "s32" : "u32");
    if (isInt64)
      return std::string("u64");
    if (elementType.isF32())
      return std::string("f32");
    if (elementType.isF64())
      return std::string("f64");
    if (isF16OrBF16)
      return std::string(elementType.isF16() ? "noftz.f16" : "noftz.bf16");
    break;
  case DescriptorReduceKind::MIN:
  case DescriptorReduceKind::MAX:
    if (isInt32 || isInt64)
      return (isSigned ? "s" : "u") + width;
    if (isF16OrBF16)
      return std::string(elementType.isF16() ? "f16" : "bf16");
    break;
  case DescriptorReduceKind::AND:
  case DescriptorReduceKind::OR:
  case DescriptorReduceKind::XOR:
    if (isInt32 || isInt64)
      return "b" + width;
    break;
  case DescriptorReduceKind::INC:
  case DescriptorReduceKind::DEC:
    if (isInt32 && !isSigned)
      return std::string("u32");
    break;
  case DescriptorReduceKind::NONE:
    break;
  }
  return failure();
}

LogicalResult AsyncStoreOp::verify() {
  if (getStoreReduce() == DescriptorReduceKind::NONE)
    return success();
  Type srcElemTy = getSrc().getType().getElementType();
  Type dstElemTy = cast<PointerType>(getDst().getType()).getPointeeType();
  if (srcElemTy != dstElemTy)
    return emitOpError("reduction source and destination element types must "
                       "match, got ")
           << srcElemTy << " and " << dstElemTy;
  if (failed(getReducePtxType(getStoreReduce(), srcElemTy,
                              getStoreReduceSigned())))
    return emitOpError("unsupported reduce kind ")
           << stringifyDescriptorReduceKind(getStoreReduce())
           << " for element type " << srcElemTy
           << (getStoreReduceSigned() ? " (signed)" : "");
  return success();
}

void AsyncStoreOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  // The bulk copy engine reads the source through the async proxy. Tagging the
  // read lets membar and proxy-fence insertion order it after generic writes.
  effects.emplace_back(MemoryEffects::Read::get(), &getSrcMutable(),
                       SharedKindAttr::get(getContext(), SharedKind::Async),
                       SharedMemory::get());
  if (getStoreReduce() != DescriptorReduceKind::NONE)
    effects.emplace_back(MemoryEffects::Read::get(), &getDstMutable(),
                         GlobalMemory::get());
  effects.emplace_back(MemoryEffects::Write::get(), &getDstMutable(),
                       GlobalMemory::get());
}

// -- AsyncTMAReduceOp --
LogicalResult AsyncTMAReduceOp::verify() {
  // Reduce ops only support TILED mode
  if (failed(verifyAsyncTMACoords(*this, getCoord(), getDesc().getType(),
                                  /*isIm2Col=*/false)))
    return failure();
  MemDescType srcType = getSrc().getType();
  if (failed(verifyDescriptorLoadStoreOp(*this, getDesc().getType(), srcType)))
    return failure();
  if (failed(verifyAsyncTMAStoreOp(*this, getDesc(), srcType)))
    return failure();
  Type elementType = getDesc().getType().getBlockType().getElementType();
  if (!isSupportedReduceKind(getKind(), elementType))
    return emitOpError("unsupported reduce kind ")
           << stringifyDescriptorReduceKind(getKind()) << " for element type "
           << elementType;
  return success();
}

// -- AsyncTMAGatherOp --
LogicalResult AsyncTMAGatherOp::canonicalize(AsyncTMAGatherOp op,
                                             PatternRewriter &rewriter) {
  return eraseIfPredicateIsFalse(op, rewriter);
}

LogicalResult AsyncTMAGatherOp::verify() {
  if (failed(verifyTMACachePolicy(*this, getCachePolicyAttr())))
    return failure();
  auto resultType = getResult().getType();
  if (failed(verifyAsyncTMALoadOp(*this, getDesc().getType(), getBarrier(),
                                  resultType)))
    return failure();
  // `tile::gather4` does not support fp4_padded operands.
  if (isFp4Padded(getResult().getType().getEncoding()))
    return emitOpError("does not support fp4_padded operands");
  if (isFp6Padded(getResult().getType().getEncoding()))
    return emitOpError("does not support fp6_padded operands");
  if (getMulticast() && !hasCGABroadcast(resultType))
    return emitOpError(
        "multicast requires the shared layout to broadcast across CTAs");
  return verifyAsyncTMAGatherScatterOp(
      *this, getDesc().getType().getSignlessBlockType(), resultType,
      getXOffsets().getType());
}

Value AsyncTMAGatherOp::getPredicateOperand() { return getPred(); }

void AsyncTMAGatherOp::setPredicateOperand(Value pred) {
  getPredMutable().assign(pred);
}

Type AsyncTMAGatherOp::getPredicateOperandTypeLike() {
  return getPred().getType();
}

// -- AsyncTMAScatter --
LogicalResult AsyncTMAScatterOp::verify() {
  if (failed(verifyTMACachePolicy(*this, getCachePolicyAttr())))
    return failure();
  auto srcType = getSrc().getType();
  if (failed(verifyAsyncTMAStoreOp(*this, getDesc(), srcType)))
    return failure();
  return verifyAsyncTMAGatherScatterOp(
      *this, getDesc().getType().getSignlessBlockType(), srcType,
      getXOffsets().getType());
}

// -- TCGen5MMAOp --

// barrier-and-pred := `,` ssa-value `[` ssa-value `]`
// barriers-and-preds := (barrier-and-pred)*
static ParseResult
parseBarriersAndPreds(OpAsmParser &p,
                      SmallVectorImpl<OpAsmParser::UnresolvedOperand> &barriers,
                      SmallVectorImpl<OpAsmParser::UnresolvedOperand> &preds) {
  while (succeeded(p.parseOptionalComma())) {
    if (p.parseOperand(barriers.emplace_back()) || p.parseLSquare() ||
        p.parseOperand(preds.emplace_back()) || p.parseRSquare())
      return failure();
  }
  return success();
}
static void printBarriersAndPreds(OpAsmPrinter &p, Operation *op,
                                  OperandRange barriers, OperandRange preds) {
  assert(barriers.size() == preds.size());
  for (auto [barrier, pred] : llvm::zip(barriers, preds)) {
    p << ", " << barrier << '[' << pred << ']';
  }
}

// token := `[` (ssa-value (`,` ssa-value)*)? `]`
// dep-operand := token?
static ParseResult
parseToken(OpAsmParser &p, std::optional<OpAsmParser::UnresolvedOperand> &dep,
           Type &token) {
  if (failed(p.parseOptionalLSquare()))
    return success();
  token = p.getBuilder().getType<AsyncTokenType>();
  if (succeeded(p.parseOptionalRSquare()))
    return success();
  if (p.parseOperand(dep.emplace()) || p.parseRSquare())
    return failure();
  return success();
}
static void printToken(OpAsmPrinter &p, Operation *op, Value dep, Type token) {
  if (!token)
    return;
  p << '[';
  if (dep)
    p << dep;
  p << ']';
}

namespace {
enum class MMADTypeKind { tf32, f16, f8f6f4, i8 };
} // namespace

static std::string strMMADTypeKind(MMADTypeKind kind) {
  switch (kind) {
  case MMADTypeKind::tf32:
    return "tf32";
  case MMADTypeKind::f16:
    return "f16";
  case MMADTypeKind::f8f6f4:
    return "f8f6f4";
  case MMADTypeKind::i8:
    return "i8";
  }
  llvm_unreachable("unknown mma dtype kind");
}

static std::optional<std::pair<MMADTypeKind, SmallVector<Type>>>
getMMAv5DTypeKindAndAcc(Type t) {
  MLIRContext *ctx = t.getContext();
  // https://docs.nvidia.com/cuda/parallel-thread-execution/#tcgen05-kind-shapes
  if (t.isF32()) {
    return {{MMADTypeKind::tf32, {Float32Type::get(ctx)}}};
  }
  if (t.isF16()) {
    return {
        {MMADTypeKind::f16, {Float16Type::get(ctx), Float32Type::get(ctx)}}};
  }
  if (t.isBF16()) {
    return {{MMADTypeKind::f16, {Float32Type::get(ctx)}}};
  }
  // TODO: float6 and explicit float4 types are not supported yet.
  // FIXME: i8 is used to represent float4 types.
  if (isa<FloatType>(t) && llvm::is_contained(std::array<unsigned, 3>{4, 6, 8},
                                              t.getIntOrFloatBitWidth())) {
    return {
        {MMADTypeKind::f8f6f4, {Float16Type::get(ctx), Float32Type::get(ctx)}}};
  }
  if (t.isInteger(8)) {
    return {{MMADTypeKind::i8, {IntegerType::get(ctx, 32)}}};
  }
  return std::nullopt;
}

static LogicalResult verifyMMADType(Operation *op, Type a, Type b, Type d) {
  auto akind = getMMAv5DTypeKindAndAcc(a);
  auto bkind = getMMAv5DTypeKindAndAcc(b);
  if (!akind)
    return op->emitOpError("unsupported LHS operand dtype: ") << a;
  if (!bkind)
    return op->emitOpError("unsupported RHS operand dtype: ") << b;
  if (akind->first != bkind->first) {
    return op->emitOpError(
               "LHS and RHS operand dtypes kinds don't match: LHS kind is ")
           << strMMADTypeKind(akind->first) << " but RHS kind is "
           << strMMADTypeKind(bkind->first);
  }
  if (!llvm::is_contained(akind->second, d) ||
      !llvm::is_contained(bkind->second, d)) {
    InFlightDiagnostic diag =
        op->emitOpError("unsupported accumulator dtype for operand types ")
        << a << " and " << b << ", accumulator dtype is " << d
        << " but must be one of [";
    llvm::interleaveComma(akind->second, diag, [&](Type t) { diag << t; });
    diag << "]";
    return diag;
  }
  return success();
}

static LogicalResult verifyCompletionBarrierLayout(Operation *op,
                                                   Value barrier) {
  auto ctx = op->getContext();
  auto numCTAs = gpu::lookupNumCTAs(op);
  auto barrierTy = cast<MemDescType>(barrier.getType());
  auto actualCGALayout = getCGALayout(barrierTy.getEncoding());
  auto kBlock = StringAttr::get(ctx, "block");
  auto dim = standardOutDimNames(ctx, /*rank=*/1)[0];
  auto localLayout =
      CGAEncodingAttr::get(ctx, LinearLayout::zeros1D(numCTAs, kBlock, dim));
  if (actualCGALayout == localLayout)
    return success();
  return verifyBarrierCGALayout(op, barrier,
                                CGAEncodingAttr::get1DLayout(ctx, numCTAs),
                                "completion barrier");
}

std::optional<std::string>
getTcgen05IllegalShapeReason(Tcgen05Kind kind, bool aInTmem, bool bMNMajor,
                             bool twoCTAs, unsigned m, unsigned n) {
  StringRef kindName;
  switch (kind) {
  case Tcgen05Kind::F16OrTF32:
    kindName = "f16/tf32";
    break;
  case Tcgen05Kind::F8F6F4:
    kindName = "f8f6f4";
    break;
  case Tcgen05Kind::I8:
    kindName = "i8";
    break;
  case Tcgen05Kind::BlockScaled:
    kindName = "block-scaled";
    break;
  }
  std::string reason;
  llvm::raw_string_ostream os(reason);
  os << "tcgen05.mma kind " << kindName << (aInTmem ? " TS" : " SS")
     << (bMNMajor ? " MN-major B" : " K-major B")
     << (twoCTAs ? " cta_group::2" : " cta_group::1") << " per-CTA M=" << m;
  bool blockScaledM128 = kind == Tcgen05Kind::BlockScaled && !twoCTAs;
  if (blockScaledM128 ? m != 128 : (m != 64 && m != 128)) {
    os << " is not a legal M";
    return reason;
  }
  // TS at M=128 (or 2-CTA), MN-major 8-bit B and i8 double the N step.
  bool doubled =
      (aInTmem && (m == 128 || twoCTAs)) || kind == Tcgen05Kind::I8 ||
      (bMNMajor &&
       (kind == Tcgen05Kind::F8F6F4 || kind == Tcgen05Kind::BlockScaled));
  unsigned step = (twoCTAs ? 16 : 8) * (doubled ? 2 : 1);
  bool i8N8 = kind == Tcgen05Kind::I8 && !twoCTAs && n == 8;
  if (i8N8 || (n >= step && n <= 256 && n % step == 0))
    return std::nullopt;
  os << " requires N to be a multiple of " << step << " in [" << step
     << ", 256], got N=" << n;
  return reason;
}

unsigned getTcgen05InstrK(unsigned bitwidth, unsigned blockM, int64_t k,
                          bool supports2xFp8, bool supportsK96) {
  // 2xfp8 requires M = 128 for 1CTA or 256 for 2CTA, which corresponds to
  // blockM == 128. Its K=64 must divide K, or the last MMA reads past K.
  if (supports2xFp8 && bitwidth == 8 && blockM == 128 && k % 64 == 0)
    return 64;
  // Only an NPOT K is a multiple of 96, so pow2 K keeps its K=64 tiling.
  if (supportsK96 && bitwidth == 4 && k % 96 == 0)
    return 96;
  return 256 / bitwidth;
}

std::optional<std::string> getNpotMMAv5TileUnsupportedReason(
    Tcgen05Kind kind, bool aInTmem, bool bMNMajor, bool twoCTAs,
    unsigned blockM, unsigned blockN, ArrayRef<int64_t> ctaShape, int64_t k,
    unsigned bitwidth, bool supportsK96) {
  // 2x fp8 is used only when 64 divides K, so the base instruction K decides.
  unsigned instrK = getTcgen05InstrK(bitwidth, blockM, k, false, supportsK96);
  if (k % instrK != 0)
    return ("NPOT MMAv5 K=" + Twine(k) +
            " is unsupported: tcgen05.mma takes K in steps of " + Twine(instrK))
        .str();
  if (instrK == 96 && (aInTmem || blockM != 128))
    return std::string("NPOT MMAv5 K=96 is not yet supported with A in tensor "
                       "memory or blockM=64");
  if (!llvm::isPowerOf2_64(ctaShape[0]))
    return std::string("NPOT MMAv5 M is not yet supported");
  unsigned n = std::min<unsigned>(blockN, ctaShape[1]);
  if (auto reason = getTcgen05IllegalShapeReason(kind, aInTmem, bMNMajor,
                                                 twoCTAs, blockM, n))
    return ("NPOT MMAv5 shape " + Twine(blockM) + "x" + Twine(n) +
            " is unsupported: " + *reason)
        .str();
  if (ctaShape[1] % n != 0)
    return std::string("NPOT MMAv5 N that is not a multiple of the "
                       "instruction N is not yet supported");
  if (auto reason = getNpotTMemNUnsupportedReason(blockM, llvm::PowerOf2Ceil(n),
                                                  ctaShape[1], twoCTAs))
    return "NPOT MMAv5 N is not yet supported: " + *reason;
  // An ISA-legal block-scaled N also needs the NPOT TMEM plan for B's scales.
  if (kind == Tcgen05Kind::BlockScaled && !llvm::isPowerOf2_64(ctaShape[1])) {
    if (auto reason = getNpotTMemScalesUnsupportedReason(
            ctaShape[1], llvm::isPowerOf2_64(k), !twoCTAs))
      return ("NPOT MMAv5 block-scaled N=" + Twine(ctaShape[1]) +
              " is not yet supported: " + *reason)
          .str();
  }
  return std::nullopt;
}

// NPOT memdesc shapes only verify under TRITON_ALLOW_NPOT, so POT is untouched.
static LogicalResult verifyNpotMMAv5Tile(Operation *op, Tcgen05Kind kind,
                                         MemDescType a, MemDescType b,
                                         MemDescType d, int64_t k,
                                         unsigned bitwidth,
                                         bool supportsK96 = false) {
  // The tile checks judge the instruction, but a pow2 operand view of an NPOT
  // allocation is described by the allocation's layout.
  if (gpu::isPow2ViewOfNpotAlloc(a) || gpu::isPow2ViewOfNpotAlloc(b))
    return op->emitOpError("NPOT MMAv5 operand that is a pow2 view of an NPOT "
                           "allocation is not yet supported");
  auto dEnc = cast<TensorMemoryEncodingAttr>(d.getEncoding());
  auto ctaShape =
      getShapePerCTA(dEnc.getCGALayout().getCTASplitNum(), d.getShape());
  if (llvm::isPowerOf2_64(ctaShape[0]) && llvm::isPowerOf2_64(ctaShape[1]) &&
      llvm::isPowerOf2_64(k))
    return success();
  auto bAttrs = getNvmmaSmemAttrs(b);
  bool aInTmem = isa<TensorMemoryEncodingAttr>(a.getEncoding());
  bool twoCTAs = getModuleTwoCTAs(op) || tlx::tlxEnablePairedMMA(op);
  unsigned instrN = getTcgen05InstrN(
      kind, aInTmem, getMmaOperandSmemAttrs(b), twoCTAs, dEnc.getBlockM(),
      dEnc.getBlockN(), ctaShape[1], b.getElementTypeBitWidth());
  if (auto reason = getNpotMMAv5TileUnsupportedReason(
          kind, aInTmem, /*bMNMajor=*/!bAttrs || !bAttrs->transposed, twoCTAs,
          dEnc.getBlockM(), instrN, ctaShape, k, bitwidth, supportsK96))
    return op->emitOpError(*reason);
  // A K=96 step reads 48 bytes of each row: a 64-byte swizzle row holds only
  // K=96, while 128-byte rows continue across sectors in absolute mode.
  auto splitsK96 = [&](MemDescType operand) {
    auto attrs = getNvmmaSmemAttrs(operand);
    return !attrs || (attrs->swizzlingByteWidth != 128 &&
                      k > 2 * attrs->swizzlingByteWidth);
  };
  if (getTcgen05InstrK(bitwidth, dEnc.getBlockM(), k, false, supportsK96) ==
          96 &&
      (splitsK96(a) || splitsK96(b)))
    return op->emitOpError("NPOT MMAv5 K=96 is not yet supported with an "
                           "operand swizzle row narrower than K");
  return success();
}

std::optional<Tcgen05Kind> getTcgen05Kind(Type t) {
  auto kind = getMMAv5DTypeKindAndAcc(t);
  if (!kind)
    return std::nullopt;
  return kind->first == MMADTypeKind::f8f6f4 ? Tcgen05Kind::F8F6F4
         : kind->first == MMADTypeKind::i8   ? Tcgen05Kind::I8
                                             : Tcgen05Kind::F16OrTF32;
}

static Type getMMAFormatType(MLIRContext *ctx, ScaleDotElemType scaleType) {
  switch (scaleType) {
  case ScaleDotElemType::E4M3:
    return Float8E4M3FNType::get(ctx);
  case ScaleDotElemType::E5M2:
    return Float8E5M2Type::get(ctx);
  case ScaleDotElemType::E2M3:
    return Float6E2M3FNType::get(ctx);
  case ScaleDotElemType::E3M2:
    return Float6E3M2FNType::get(ctx);
  case ScaleDotElemType::E2M1:
    return Float4E2M1FNType::get(ctx);
  case ScaleDotElemType::BF16:
    return BFloat16Type::get(ctx);
  case ScaleDotElemType::FP16:
    return Float16Type::get(ctx);
  }
  llvm_unreachable("Unsupported type.");
}

Type TCGen5MMAOp::getAElementType() {
  return getAType() ? getMMAFormatType(getContext(), *getAType())
                    : getA().getType().getElementType();
}

Type TCGen5MMAOp::getBElementType() {
  return getBType() ? getMMAFormatType(getContext(), *getBType())
                    : getB().getType().getElementType();
}

static LogicalResult verifyMMAOperandPacking(Operation *op, MemDescType mem,
                                             Type type) {
  if (!isa<SharedMemorySpaceAttr>(mem.getMemorySpace()))
    return success();
  auto enc = dyn_cast<NVMMASharedEncodingAttr>(mem.getEncoding());
  if ((enc && enc.getPadding() == NVMmaPadding::B6P2x16) ||
      NVMMASharedEncodingAttr::isPackedFp6(mem.getEncoding()) !=
          isa<Float6E2M3FNType, Float6E3M2FNType>(type))
    return op->emitOpError("FP6 MMA operands require b6x16_p32 storage and an "
                           "explicit FP6 format");
  return success();
}

LogicalResult TCGen5MMAOp::verify() {
  if (failed(verifyTcgen05Target(getOperation())))
    return failure();
  for (auto barrier : getBarriers()) {
    auto barrierTy = cast<MemDescType>(barrier.getType());
    // Meta Triton divergence: Meta Triton's TLX / warp-spec paths emit
    // multi-dimensional tc_gen5_mma barriers (e.g. 1x1xi64). Only run the
    // completion-barrier layout check on the rank-1 form; leave Meta Triton's
    // higher-rank barriers unchecked here as before.
    if (barrierTy.getRank() == 1) {
      if (failed(verifyCompletionBarrierLayout(getOperation(), barrier)))
        return failure();
    }
  }
  Type atype = getAElementType();
  Type btype = getBElementType();
  for (auto [mem, type, format] :
       {std::tuple{getA().getType(), atype, getAType()},
        std::tuple{getB().getType(), btype, getBType()}}) {
    if (failed(verifyMMAOperandPacking(*this, mem, type)))
      return failure();
    if (format &&
        (!isa<Float6E2M3FNType, Float6E3M2FNType, Float8E4M3FNType,
              Float8E5M2Type>(type) ||
         (!mem.getElementType().isInteger(8) && mem.getElementType() != type)))
      return emitOpError(
          "explicit MMA format must match the FP6 or FP8 operand storage");
  }
  Type dtype = getD().getType().getElementType();
  if (failed(verifyMMADType(*this, atype, btype, dtype)))
    return failure();

  auto kind = getMMAv5DTypeKindAndAcc(atype)->first;
  int64_t minK = kind == MMADTypeKind::tf32  ? 8
                 : kind == MMADTypeKind::f16 ? 16
                                             : 32;
  int64_t k = getA().getType().getDimSize(1);
  if (k < minK)
    return emitOpError("K dimension must be at least ")
           << minK << " for " << atype << " operands, but got " << k;

  auto aEnc = getA().getType().getEncoding();
  if (!isa<NVMMASharedEncodingAttr, SharedLinearEncodingAttr,
           TensorMemoryEncodingAttr>(aEnc))
    return emitOpError(
        "LHS operand must have a NVMMAShared or TensorMemory encoding");
  auto bEnc = getB().getType().getEncoding();
  if (!isa<NVMMASharedEncodingAttr, SharedLinearEncodingAttr>(bEnc))
    return emitOpError("RHS operand must have a NVMMAShared encoding");
  auto retType = getD().getType();
  auto retEnc = cast<TensorMemoryEncodingAttr>(retType.getEncoding());

  // Check colStride of TMEM operands
  if (auto tmem = dyn_cast<TensorMemoryEncodingAttr>(aEnc)) {
    if (tmem.getColStride() != 1)
      return emitOpError("The col stride of the LHS operand must be 1");
    if (tmem.getFp4Padded())
      return emitOpError(
          "fp4_padded tensor memory LHS is only supported by scaled MMA");
  }
  if (retEnc.getColStride() != 32 / retType.getElementTypeBitWidth())
    return emitOpError("The col stride of the return operand must be 32 / ")
           << retType.getElementTypeBitWidth() << " but got "
           << retEnc.getColStride();
  // The maximum size of a MMA instruction is 128x256
  auto ctaShape = getShapePerCTA(retEnc.getCGALayout().getCTASplitNum(),
                                 retType.getShape());
  auto instrSizeN = std::min<unsigned>(retEnc.getBlockN(), ctaShape[1]);
  if (instrSizeN > 256)
    return emitOpError("The block size of the return operand must be less than "
                       "or equal to 256");

  auto aCGA = getCGALayout(aEnc).getLinearLayout();
  auto bCGA = getCGALayout(bEnc).getLinearLayout();
  auto outDims = standardOutDimNames(getContext(), 2);
  if (aCGA.getOutDimSize(outDims[1]) != 1) {
    return emitOpError("LHS CTASplit along K should be 1, but got ")
           << aCGA.getOutDimSize(outDims[1]);
  }
  if (bCGA.getOutDimSize(outDims[0]) != 1) {
    return emitOpError("RHS CTASplit along K should be 1, but got ")
           << bCGA.getOutDimSize(outDims[0]);
  }

  // NOTE(TLX): upstream's twoCTAs CGA-basis and LHS-encoding twoCTA-match
  // checks are also disabled here: TLX two-CTA mode sets the op flag without
  // propagating twoCTAs into the encodings (see below), so it violates them
  // by design. Re-enable together with the checks below once TLX adopts
  // upstream's CGAEncodingAttr convention.

  // if (getTwoCtas()) {
  // Once we have a `block` dimension in TMEM, we can look at this via the
  // associated LL
  // NOTE(TLX): CTASplitNum verification is disabled because TLX two-CTA
  // mode intentionally keeps shared memory CTASplitNum as [1,1] to avoid
  // triggering upstream CTA distribution passes (PlanCTA, AccelerateMatmul).
  // The upstream checks require {2,1} for LHS, {1,2} for RHS, and {2,1}
  // for the return value, which is incompatible with TLX's approach.
  // TODO: Re-enable once TLX adopts upstream's CGAEncodingAttr convention.
  //
  // auto checkSplitNum = [&](ArrayRef<unsigned> splitNum,
  //                          std::string_view name,
  //                          ArrayRef<unsigned> expected) -> LogicalResult {
  //   if (splitNum != expected) {
  //     return emitOpError("The op is two CTAs but the split num of the ")
  //            << name << " is not " << expected << ". Got " << splitNum;
  //   }
  //   return success();
  // };
  // if (failed(checkSplitNum(getCTASplitNum(aEnc), "LHS", {2, 1})))
  //   return failure();
  // if (failed(checkSplitNum(getCTASplitNum(bEnc), "RHS", {1, 2})))
  //   return failure();
  // if (failed(checkSplitNum(getCTASplitNum(retEnc), "returned value",
  //                          {2, 1})))
  //   return failure();

  // NOTE(TLX): twoCTAs encoding checks disabled — TLX does not propagate
  // twoCTAs into TensorMemoryEncodingAttr. See comment above.
  // if (!retEnc.getTwoCTAs())
  //   return emitOpError(
  //       "The returned value's encoding must have twoCTA=true to be used "
  //       "in a twoCTA matmul");
  // if (auto tmemEnc = dyn_cast<TensorMemoryEncodingAttr>(aEnc)) {
  //   if (!tmemEnc.getTwoCTAs())
  //     return emitOpError(
  //         "The LHS operand's encoding must have twoCTA=true to be used "
  //         "in a twoCTA matmul");
  // }
  // }

  return verifyNpotMMAv5Tile(
      *this, *getTcgen05Kind(atype), getA().getType(), getB().getType(),
      retType, getA().getType().getDimSize(1),
      getA().getType().getElementType().getIntOrFloatBitWidth());
}

void TCGen5MMAOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  // The op reads the accumulator if `useD` is not known to be false.
  APInt useD;
  if (!matchPattern(getUseD(), m_ConstantInt(&useD)) || !useD.isZero()) {
    effects.emplace_back(MemoryEffects::Read::get(), &getDMutable(),
                         TensorMemory::get());
  }
  effects.emplace_back(MemoryEffects::Write::get(), &getDMutable(),
                       TensorMemory::get());

  if (isa<SharedMemorySpaceAttr>(getA().getType().getMemorySpace())) {
    effects.push_back(
        makeShared<MemoryEffects::Read>(&getAMutable(), SharedKind::Async));

  } else {
    effects.emplace_back(MemoryEffects::Read::get(), &getAMutable(),
                         TensorMemory::get());
  }
  effects.push_back(
      makeShared<MemoryEffects::Read>(&getBMutable(), SharedKind::Async));
  for (auto &barrierMutable : getBarriersMutable())
    effects.push_back(
        makeShared<MemoryEffects::Write>(&barrierMutable, SharedKind::Barrier));
}

bool TCGen5MMAOp::verifyOutputDims() {
  if (getTwoCtas()) {
    // Here we have to relax the verification to support two possibilities
    // - For TLX 2CTA:
    //  - Full MMA shape: [2M, K] x [K, N] -> [2M, N]
    //  - Each CTA: [M, K] x [K, N/2] -> [M, N]. We're verifying each CTA here.
    // - For non TLX 2CTA: each CTA has [M, K] x [K, N] -> [M, N]
    // We cannot rely on module attr to differentiate them here because this
    // verification can run before Fixup pass. If we want to be as accurate as
    // possible, we should have a tlxTwoCTAs flag on MMA Op in the future
    auto aShape = getA().getType().getShape();
    auto bShape = getB().getType().getShape();
    auto dShape = getD().getType().getShape();
    return dShape[dShape.size() - 2] == aShape[aShape.size() - 2] &&
           (dShape[dShape.size() - 1] == bShape[bShape.size() - 1] /* non TLX*/
            || dShape[dShape.size() - 1] ==
                   2 * bShape[bShape.size() - 1] /* TLX 2CTA*/);
  }
  // 1cta case still delegates to default verifiers
  return DotOpInterfaceTrait::verifyOutputDims();
}

Value TCGen5MMAOp::useAccumulator() { return getUseD(); }

void TCGen5MMAOp::setUseAccumulator(Value flag) {
  getUseDMutable().assign(flag);
}

ValueRange TCGen5MMAOp::getCompletionBarriers() { return getBarriers(); }
ValueRange TCGen5MMAOp::getCompletionBarrierPreds() {
  return getBarrierPreds();
}

static void appendMulticastDesc(SmallVectorImpl<Value> &descs,
                                TypedValue<MemDescType> desc) {
  descs.push_back(desc);
}

SmallVector<Value> TCGen5MMAOp::getCompletionDescs() {
  SmallVector<Value> descs;
  if (getMulticast()) {
    appendMulticastDesc(descs, getA());
    appendMulticastDesc(descs, getB());
  }
  return descs;
}

void TCGen5MMAOp::addCompletionBarrier(Value barrier, Value pred) {
  getBarrierPredsMutable().append(pred);
  getBarriersMutable().append(barrier);
}

void TMAStoreTokenWaitOp::addBarrier(Value barrier, Value pred) {
  getBarriersMutable().append(barrier);
  getBarrierPredsMutable().append(pred);
  (*this)->removeAttr(kPlannedPendingCount);
}

void TMAStoreTokenWaitOp::addToken(Value token, Value idx) {
  getNvwsTokensMutable().append(token);
  getNvwsTokenIndicesMutable().append(idx);
  (*this)->removeAttr(kPlannedPendingCount);
}

void TMAStoreTokenWaitOp::trySetPlannedPendingCount(int count) {
  // Barrierful waits (carrying barriers or deferred nvws tokens) rotate
  // differently and must use program-order counting, so the planned ring
  // count does not apply to them.
  if (!getBarriers().empty() || !getNvwsTokens().empty())
    return;
  (*this)->setAttr(kPlannedPendingCount,
                   IntegerAttr::get(IntegerType::get(getContext(), 32), count));
}

// nvws-tokens-and-indices := (`nvws_token` ssa-value `[` ssa-value `]`)*
static ParseResult parseNvwsTokensAndIndices(
    OpAsmParser &p, SmallVectorImpl<OpAsmParser::UnresolvedOperand> &nvwsTokens,
    SmallVectorImpl<OpAsmParser::UnresolvedOperand> &nvwsTokenIndices) {
  while (succeeded(p.parseOptionalKeyword("nvws_token"))) {
    if (p.parseOperand(nvwsTokens.emplace_back()) || p.parseLSquare() ||
        p.parseOperand(nvwsTokenIndices.emplace_back()) || p.parseRSquare())
      return failure();
  }
  return success();
}

static void printNvwsTokensAndIndices(OpAsmPrinter &p, Operation *op,
                                      OperandRange nvwsTokens,
                                      OperandRange nvwsTokenIndices) {
  assert(nvwsTokens.size() == nvwsTokenIndices.size());
  for (auto [tok, idx] : llvm::zip(nvwsTokens, nvwsTokenIndices)) {
    p << " nvws_token " << tok << '[' << idx << ']';
  }
}

TypedValue<MemDescType> TCGen5MMAOp::getAccumulator() { return getD(); }

void TCGen5MMAOp::setAccumulator(Value accum) { getDMutable().assign(accum); }

Value TCGen5MMAOp::getPredicate() { return getPred(); }

void TCGen5MMAOp::setPredicate(Value pred) { getPredMutable().assign(pred); }

Value TCGen5MMAOp::getPredicateOperand() { return getPredicate(); }

void TCGen5MMAOp::setPredicateOperand(Value pred) { setPredicate(pred); }

Type TCGen5MMAOp::getPredicateOperandTypeLike() { return getPred().getType(); }

void TCGen5MMAOp::build(OpBuilder &builder, OperationState &state, Type token,
                        Value a, Value b, Value d, Value accDep, Value useD,
                        Value pred, bool twoCtas, bool multicast,
                        ValueRange barriers, ValueRange barrierPreds,
                        bool isAsync, bool isUnsigned,
                        ScaleDotElemTypeAttr aType,
                        ScaleDotElemTypeAttr bType) {
  if (!barriers.empty()) {
    isAsync = true;
  }
  build(builder, state, token, a, b, d, accDep, useD, pred, barriers,
        barrierPreds, isAsync ? builder.getUnitAttr() : UnitAttr(),
        twoCtas ? builder.getUnitAttr() : UnitAttr(),
        multicast ? builder.getUnitAttr() : UnitAttr(),
        isUnsigned ? builder.getUnitAttr() : UnitAttr(), aType, bType);
}

bool TCGen5MMAOp::isAsync() { return getIsAsync(); }

// -- TCGen5CommitOp --
LogicalResult TCGen5CommitOp::canonicalize(TCGen5CommitOp op,
                                           PatternRewriter &rewriter) {
  return eraseIfPredicateIsFalse(op, rewriter);
}

LogicalResult TCGen5CommitOp::verify() {
  if (failed(verifyTcgen05Target(getOperation())))
    return failure();
  auto module = (*this)->getParentOfType<ModuleOp>();
  if (getEarlyARelease() && module->hasAttr(gpu::AttrTargetName) &&
      !TargetFeatures::fromModuleOp(module).supportsEarlyARelease())
    return emitOpError("Early A release requires Rubin");
  auto numDescs = getDescs().size();
  if (numDescs > 4)
    return emitOpError("expected 0 to 4 descriptors, got ") << numDescs;
  if (failed(verifyCompletionBarrierLayout(getOperation(), getBarrier())))
    return failure();
  return success();
}

Value TCGen5CommitOp::getPredicateOperand() { return getPred(); }

void TCGen5CommitOp::setPredicateOperand(Value pred) {
  getPredMutable().assign(pred);
}

Type TCGen5CommitOp::getPredicateOperandTypeLike() {
  return IntegerType::get(getContext(), 1);
}

// -- TCGen5MMAScaledOp --

static Type getScaledMMAOperandType(Type elementType,
                                    ScaleDotElemType scaleType) {
  if (scaleType != ScaleDotElemType::E2M3 &&
      scaleType != ScaleDotElemType::E3M2 && isa<FloatType>(elementType))
    return elementType;
  return getMMAFormatType(elementType.getContext(), scaleType);
}

static bool isScaledMMATransposed(MemDescType type, bool isLhs) {
  auto shared = getNvmmaSmemAttrs(type);
  return shared && (isLhs ? shared->transposed : !shared->transposed);
}

static LogicalResult
verifyScaleBlockRepOrder(TCGen5MMAScaledOp op,
                         TensorMemoryScalesEncodingAttr encoding, bool isA) {
  auto aScaleType = cast<MemDescType>(op.getAScale().getType());
  auto bScaleType = cast<MemDescType>(op.getBScale().getType());
  auto expectedOrder = getTensorMemoryScalesBlockRepOrder(
      op.getOperation(), isA, op.getAType(), op.getBType(),
      aScaleType.getElementType(), bScaleType.getElementType());
  if (encoding.getBlockRepOrder() != expectedOrder) {
    StringRef operandName = isA ? "A" : "B";
    StringRef expectedOrderName =
        expectedOrder == TensorMemoryScalesBlockRepOrder::K_THEN_MN ? "kThenMn"
                                                                    : "mnThenK";
    return op.emitOpError()
           << operandName
           << " scales in tensor memory must use "
              "#ttng.tensor_memory_scales_encoding<blockRepOrder = "
           << expectedOrderName << ">";
  }
  return success();
}

static LogicalResult verifyScaledLHSOperand(Operation *op, Type elementType,
                                            TensorMemoryEncodingAttr encoding,
                                            ScaleDotElemType aType,
                                            ScaleDotElemType bType) {
  if (isMXFP6ScaleType(aType)) {
    if (!elementType.isInteger(8))
      return op->emitOpError(
          "expected e2m3/e3m2 LHS operand to have i8 storage");
    return success();
  }

  if (aType == ScaleDotElemType::E2M1) {
    if (!elementType.isInteger(8) && !isa<PackedFloat4E2M1Type>(elementType))
      return op->emitOpError("expected e2m1 LHS operand to have i8 storage");
    if (encoding.getFp4Padded() &&
        !llvm::is_contained({ScaleDotElemType::E4M3, ScaleDotElemType::E5M2},
                            bType))
      return op->emitOpError("can only use fp4_padded LHS when RHS is float8");
    if (llvm::is_contained({ScaleDotElemType::E4M3, ScaleDotElemType::E5M2},
                           bType) &&
        !encoding.getFp4Padded())
      return op->emitOpError(
          "expected e2m1 LHS operand to be fp4_padded when RHS is float8");
    return success();
  }

  if (isa<Float8E4M3FNType, Float8E5M2Type>(elementType)) {
    if (!llvm::is_contained({ScaleDotElemType::E4M3, ScaleDotElemType::E5M2},
                            aType)) {
      return op->emitOpError(
          "expected float8 LHS operand to have e4m3 or e5m2 format");
    }
    return success();
  }

  return op->emitOpError("unsupported LHS operand type for scaled MMA");
}
LogicalResult TCGen5MMAScaledOp::verify() {
  if (failed(verifyTcgen05Target(getOperation())))
    return failure();
  for (auto barrier : getBarriers()) {
    auto barrierTy = cast<MemDescType>(barrier.getType());
    // Meta Triton divergence (see TCGen5MMAOp::verify): rank-1 form only.
    if (barrierTy.getRank() == 1) {
      if (failed(verifyCompletionBarrierLayout(getOperation(), barrier)))
        return failure();
    }
  }
  Type atype =
      getScaledMMAOperandType(getA().getType().getElementType(), getAType());
  Type btype =
      getScaledMMAOperandType(getB().getType().getElementType(), getBType());
  for (auto [mem, type] : {std::pair{getA().getType(), atype},
                           std::pair{getB().getType(), btype}}) {
    if (failed(verifyMMAOperandPacking(*this, mem, type)))
      return failure();
  }
  Type dtype = getD().getType().getElementType();
  if (failed(verifyMMADType(*this, atype, btype, dtype)))
    return failure();
  auto enc = dyn_cast<TensorMemoryEncodingAttr>(getD().getType().getEncoding());
  if (!enc) {
    return emitOpError(
        "expected accumulator layout to be a TensorMemoryLayout");
  }
  if (enc.getFp4Padded())
    return emitOpError("accumulator layout must not be fp4_padded");
  bool isTwoCTAM64 = getTwoCtas() && enc.getBlockM() == 64 &&
                     enc.getCtaMode() == TensorMemoryCTAMode::TwoCTA_RHS;
  if (enc.getBlockM() != 128 && !isTwoCTAM64)
    return emitOpError(
        "only supports blockM=128 or two-CTA blockM=64 with TwoCTA_RHS");
  if (isTwoCTAM64 && (getBlockK() != 128 || getBlockN() != 64)) {
    return emitOpError(
        "M64 two-CTA scaled MMA only supports K=128 and per-CTA N=64");
  }
  if (isTwoCTAM64 &&
      isa<SharedMemorySpaceAttr>(getBScale().getType().getMemorySpace())) {
    int numWarps = lookupNumWarps(getOperation());
    if (numWarps < 4 || !llvm::isPowerOf2_32(numWarps)) {
      return emitOpError()
             << "scale lowering requires a power-of-two MMA partition with at "
                "least 4 warps; got "
             << numWarps;
    }
  }
  if (auto lhsEnc =
          dyn_cast<TensorMemoryEncodingAttr>(getA().getType().getEncoding())) {
    if (failed(verifyScaledLHSOperand(getOperation(),
                                      getA().getType().getElementType(), lhsEnc,
                                      getAType(), getBType())))
      return failure();
  }
  auto aScaleType = cast<MemDescType>(getAScale().getType());
  auto bScaleType = cast<MemDescType>(getBScale().getType());
  int64_t k = getBlockK();
  int64_t minK = 32;
  bool fp4Padded = false;
  if (getAType() == ScaleDotElemType::E2M1 &&
      getBType() == ScaleDotElemType::E2M1) {
    // Match getMXFPKind in MMAv5.cpp: only mxf8f6f4 supports transpose.
    auto aAttrs = isa<TensorMemoryEncodingAttr>(getA().getType().getEncoding())
                      ? std::nullopt
                      : getNvmmaSmemAttrs(getA().getType());
    auto bAttrs = getNvmmaSmemAttrs(getB().getType());
    bool transposed = isScaledMMATransposed(getA().getType(), /*isLhs=*/true) ||
                      isScaledMMATransposed(getB().getType(), /*isLhs=*/false);
    bool isUE4M3 = isa<Float8E4M3FNType>(aScaleType.getElementType()) &&
                   isa<Float8E4M3FNType>(bScaleType.getElementType());
    bool isUE5M3 = aScaleType.getElementType().isInteger(8) &&
                   bScaleType.getElementType().isInteger(8) &&
                   aScaleType.getShape().back() * 16 == k &&
                   bScaleType.getShape().back() * 16 == k;
    if (transposed && (isUE4M3 || isUE5M3))
      return emitOpError("mxf4nvf4 does not support transposed operands");
    minK = transposed ? 32 : 64;
    fp4Padded = (aAttrs && aAttrs->fp4Padded) || (bAttrs && bAttrs->fp4Padded);
  }
  if (k < minK)
    return emitOpError("K dimension must be at least ")
           << minK << " for this scaled MMA, but got " << k;

  auto isScaleBlockRepOrderRelevant = [](MemDescType scaleType) {
    auto shapePerCTA = getShapePerCTA(scaleType);
    assert(shapePerCTA.size() >= 2);
    int64_t rowsPerCTA = shapePerCTA[shapePerCTA.size() - 2];
    int64_t scalesPerCTA = shapePerCTA.back();
    return rowsPerCTA > 128 && scalesPerCTA > 4;
  };
  auto verifyScaleEncoding = [&](MemDescType scaleType,
                                 bool isA) -> LogicalResult {
    if (!isa<TensorMemorySpaceAttr>(scaleType.getMemorySpace()))
      return success();
    bool isOrderRelevant = isScaleBlockRepOrderRelevant(scaleType);
    auto encoding =
        dyn_cast<TensorMemoryScalesEncodingAttr>(scaleType.getEncoding());
    if (isTwoCTAM64 && !isA &&
        (!encoding ||
         encoding.getCtaMode() != TensorMemoryCTAMode::TwoCTA_RHS)) {
      return emitOpError()
             << "two-CTA blockM=64 B scales in tensor memory must use "
                "#ttng.tensor_memory_scales_encoding<ctaMode = twocta_rhs>";
    }
    if (!encoding) {
      if (!isOrderRelevant)
        return success();
      return emitOpError() << (isA ? "A" : "B")
                           << " scales in tensor memory must use "
                              "#ttng.tensor_memory_scales_encoding";
    }
    if (!isOrderRelevant && encoding.getBlockRepOrder() ==
                                TensorMemoryScalesBlockRepOrder::MN_THEN_K)
      return success();
    return verifyScaleBlockRepOrder(*this, encoding, isA);
  };
  if (failed(verifyScaleEncoding(aScaleType, /*isA=*/true)) ||
      failed(verifyScaleEncoding(bScaleType, /*isA=*/false)))
    return failure();
  unsigned mmaSizeN = getMMAv5InstructionN(getD().getType());
  // A padded accumulator has no CGA split along N.
  if (isa<TensorMemorySpaceAttr>(bScaleType.getMemorySpace()) &&
      mmaSizeN > getD().getType().getDimSize(1) &&
      mmaSizeN > bScaleType.getDimSize(0)) {
    if (bScaleType.getRank() != 2)
      return emitOpError("expected rank-2 B scales for MMA with padded N");
    if (bScaleType.getDimSize(0) != bScaleType.getAllocShape()[0])
      return emitOpError(
          "cannot expand the row dimension of a B scale subview");
    auto dims = standardOutDimNames(getContext(), 2);
    auto scaleEncoding = bScaleType.getEncoding();
    auto allocShape =
        dropPipeliningDim(bScaleType.getAllocShape(), scaleEncoding);
    auto expectedType =
        MemDescType::get({mmaSizeN, allocShape[1]}, bScaleType.getElementType(),
                         scaleEncoding, bScaleType.getMemorySpace());
    if (getTmemAllocSizes(bScaleType).numRows <
            getTmemAllocSizes(expectedType).numRows ||
        ensureLayoutNotLargerThan(toLinearLayout(expectedType), dims,
                                  allocShape) !=
            toLinearLayout(allocShape, scaleEncoding))
      return emitOpError("B scale layout does not reserve the rows required by "
                         "the MMA instruction");
  }
  // The FP4 kinds (minK 64) step K in 4-bit units; unpadded they take K=96
  // where the target has it.
  auto mod = (*this)->getParentOfType<ModuleOp>();
  bool supportsK96 =
      minK == 64 && mod->hasAttr(gpu::AttrTargetName) &&
      TargetFeatures::fromModuleOp(mod).supportsK96Tcgen05MMA() && !fp4Padded;
  return verifyNpotMMAv5Tile(*this, Tcgen05Kind::BlockScaled, getA().getType(),
                             getB().getType(), getD().getType(), getBlockK(),
                             minK == 64 ? 4 : 8, supportsK96);
}

void TCGen5MMAScaledOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  // The op reads the accumulator if `useD` is not known to be false.
  APInt useD;
  if (!matchPattern(getUseD(), m_ConstantInt(&useD)) || !useD.isZero()) {
    effects.emplace_back(MemoryEffects::Read::get(), &getDMutable(),
                         TensorMemory::get());
  }
  effects.emplace_back(MemoryEffects::Write::get(), &getDMutable(),
                       TensorMemory::get());

  if (isa<SharedMemorySpaceAttr>(getA().getType().getMemorySpace())) {
    effects.push_back(
        makeShared<MemoryEffects::Read>(&getAMutable(), SharedKind::Async));

  } else {
    effects.emplace_back(MemoryEffects::Read::get(), &getAMutable(),
                         TensorMemory::get());
  }
  effects.push_back(
      makeShared<MemoryEffects::Read>(&getBMutable(), SharedKind::Async));
  effects.emplace_back(MemoryEffects::Read::get(), &getAScaleMutable(),
                       TensorMemory::get());
  effects.emplace_back(MemoryEffects::Read::get(), &getBScaleMutable(),
                       TensorMemory::get());
  for (auto &barrierMutable : getBarriersMutable())
    effects.push_back(
        makeShared<MemoryEffects::Write>(&barrierMutable, SharedKind::Barrier));
}

bool TCGen5MMAScaledOp::verifyDims() {
  auto aKdim = getBlockK();
  auto bShape = getB().getType().getShape();
  bool transB = isScaledMMATransposed(getB().getType(), /*isLhs=*/false);
  auto bKdim = bShape[bShape.size() - 2];
  if (getBType() == ScaleDotElemType::E2M1 && !transB)
    bKdim *= 2;
  // fp6 shapes count logical values, consumed in groups of 16 values
  // (the MXFP6Tensor storage group), same as the tl.dot_scaled contract.
  // aKdim/bKdim already hold the logical K dim for both transposed and
  // non-transposed layouts (unlike e2m1, fp6 has no packing factor to
  // adjust), so the % 16 check applies regardless of transpose.
  if (isMXFP6ScaleType(this->getAType())) {
    if (aKdim % 16 != 0)
      return false;
  }
  if (isMXFP6ScaleType(this->getBType())) {
    if (bKdim % 16 != 0)
      return false;
  }

  return aKdim == bKdim;
}

bool TCGen5MMAScaledOp::verifyOutputDims() {
  auto shape = getD().getType().getShape();
  int aMdim = getBlockM();
  int bNdim = getBlockN();
  if (aMdim != shape[shape.size() - 2])
    return false;
  // For 2-CTA TLX mode, output N should be 2 * B's N dimension
  if (getTwoCtas()) {
    return shape.back() == bNdim || shape.back() == 2 * bNdim;
  }
  return bNdim == shape.back();
}

Value TCGen5MMAScaledOp::useAccumulator() { return getUseD(); }

void TCGen5MMAScaledOp::setUseAccumulator(Value flag) {
  getUseDMutable().assign(flag);
}

ValueRange TCGen5MMAScaledOp::getCompletionBarriers() { return getBarriers(); }
ValueRange TCGen5MMAScaledOp::getCompletionBarrierPreds() {
  return getBarrierPreds();
}

SmallVector<Value> TCGen5MMAScaledOp::getCompletionDescs() {
  SmallVector<Value> descs;
  if (getMulticast()) {
    appendMulticastDesc(descs, getA());
    appendMulticastDesc(descs, getB());
    appendMulticastDesc(descs, getAScale());
    appendMulticastDesc(descs, getBScale());
  }
  return descs;
}

void TCGen5MMAScaledOp::addCompletionBarrier(Value barrier, Value pred) {
  getBarrierPredsMutable().append(pred);
  getBarriersMutable().append(barrier);
}

TypedValue<MemDescType> TCGen5MMAScaledOp::getAccumulator() { return getD(); }

void TCGen5MMAScaledOp::setAccumulator(Value accum) {
  getDMutable().assign(accum);
}

Value TCGen5MMAScaledOp::getPredicate() { return getPred(); }

void TCGen5MMAScaledOp::setPredicate(Value pred) {
  getPredMutable().assign(pred);
}

Value TCGen5MMAScaledOp::getPredicateOperand() { return getPredicate(); }

void TCGen5MMAScaledOp::setPredicateOperand(Value pred) { setPredicate(pred); }

Type TCGen5MMAScaledOp::getPredicateOperandTypeLike() {
  return getPred().getType();
}

int64_t TCGen5MMAScaledOp::getBlockM() {
  ArrayRef<int64_t> shape = getA().getType().getShape();
  int64_t blockM = shape[shape.size() - 2];
  bool transA = isScaledMMATransposed(getA().getType(), /*isLhs=*/true);
  if (this->getAType() == ScaleDotElemType::E2M1 && transA)
    blockM *= 2;
  return blockM;
}

int64_t TCGen5MMAScaledOp::getBlockN() {
  ArrayRef<int64_t> shape = getB().getType().getShape();
  int64_t blockN = shape[shape.size() - 1];
  bool transB = isScaledMMATransposed(getB().getType(), /*isLhs=*/false);
  if (this->getBType() == ScaleDotElemType::E2M1 && transB)
    blockN *= 2;
  return blockN;
}

int64_t TCGen5MMAScaledOp::getBlockK() {
  ArrayRef<int64_t> shape = getA().getType().getShape();
  int64_t blockK = shape[shape.size() - 1];
  bool transA = isScaledMMATransposed(getA().getType(), /*isLhs=*/true);
  if (this->getAType() == ScaleDotElemType::E2M1 && !transA)
    blockK *= 2;
  if (isMXFP6ScaleType(this->getAType())) {
    // fp6 blockK counts logical values in groups of 16 values.
    // Precondition, not a user-facing check: verifyDims() rejects
    // non-%16 blockK for fp6 (transposed or not), so this can only
    // fire on unverified IR built by transforms.
    assert(blockK % 16 == 0);
  }
  return blockK;
}

void TCGen5MMAScaledOp::build(OpBuilder &builder, OperationState &state,
                              Type token, Value a, Value b, Value d,
                              Value accDep, Value aScale, Value bScale,
                              ScaleDotElemType aType, ScaleDotElemType bType,
                              Value useD, Value pred, bool twoCTAs,
                              ValueRange barriers, ValueRange barrierPreds,
                              bool isAsync, bool multicast) {
  MLIRContext *ctx = builder.getContext();
  if (!barriers.empty()) {
    isAsync = true;
  }
  build(builder, state, token, a, b, d, accDep, aScale, bScale,
        ScaleDotElemTypeAttr::get(ctx, aType),
        ScaleDotElemTypeAttr::get(ctx, bType), useD, pred, barriers,
        barrierPreds, isAsync ? builder.getUnitAttr() : UnitAttr(),
        twoCTAs ? builder.getUnitAttr() : UnitAttr(),
        multicast ? builder.getUnitAttr() : UnitAttr());
}

bool TCGen5MMAScaledOp::isAsync() { return getIsAsync(); }

// -- TMEMWaitOp --
LogicalResult TMEMWaitOp::verify() {
  return verifyTcgen05Target(getOperation());
}

// -- TMEMStoreOp --
static LogicalResult verifyTMEMOperand(Operation *op, RankedTensorType type,
                                       MemDescType memdesc, StringRef regName) {
  if (type.getRank() != 2)
    return op->emitOpError(regName) << " must be a 2D tensor";
  if (tlx::hasNoVerifyLayout(type.getEncoding()) ||
      tlx::hasNoVerifyLayout(memdesc.getEncoding()))
    return success();
  // Skip verification for placeholder layouts - they will be resolved later
  if (isa<triton::tlx::DummyTMEMLayoutAttr>(memdesc.getEncoding()))
    return success();
  if (!type.getEncoding())
    return success();
  // Skip verification for placeholder layouts - they will be resolved later
  if (isa<triton::tlx::DummyRegisterLayoutAttr>(type.getEncoding()))
    return success();
  // An NPOT tensor has only the chunked plan, so report why it doesn't apply.
  if (!llvm::all_of(type.getShape(), llvm::isPowerOf2_64))
    return success(succeeded(
        computeTMemLdStEncodingInfo(type, memdesc, getContextualMaxNReg(op),
                                    [op] { return op->emitOpError(); })));
  // TLX lets a task of 1 or 2 warps access a TMEM row slice held in the lanes
  // of its own warps: the compatibility check reads only the warp bases the
  // layout has and rejects rows outside those warps. Require at least 4 warps
  // only for layouts that check rejects.
  if (isDistributedLayoutTMemCompatible(op, type, memdesc))
    return success();
  if (gpu::lookupNumWarps(op) < 4)
    return op->emitOpError(regName)
           << " register layout must have at least 4 warps";

  // isDistributedLayoutTMemCompatible has a coverage gap for
  // getTmemLoadLayoutSplitLongM layouts. Fall back to checking if the current
  // layout matches any of the compatible layouts enumerated by
  // getTmemCompatibleLayouts.
  SmallVector<DistributedEncodingTrait> layouts;
  // Compatible layouts only exist for a power-of-two warp count >= 4;
  // with anything else there is nothing to enumerate, so go straight to
  // the error below instead of crashing.
  if (int numWarps = lookupNumWarps(op);
      numWarps >= 4 && llvm::isPowerOf2_32(numWarps))
    layouts = getTmemCompatibleLayouts(op, type, memdesc);
  auto encoding =
      dyn_cast<triton::gpu::LayoutEncodingTrait>(type.getEncoding());
  if (encoding) {
    for (auto &layout : layouts) {
      if (triton::gpu::areLayoutsEquivalent(
              type.getShape(), encoding,
              cast<triton::gpu::LayoutEncodingTrait>(layout)))
        return success();
    }
  }

  // If it failed, give the user a hint
  InFlightDiagnostic diag = op->emitOpError(regName);
  diag.attachNote() << "Got: " << type.getEncoding();
  for (Attribute layout : layouts)
    diag.attachNote() << "potential TMEM layout: " << layout;
  return diag;
}

LogicalResult TMEMStoreOp::canonicalize(TMEMStoreOp op,
                                        PatternRewriter &rewriter) {
  return eraseIfPredicateIsFalse(op, rewriter);
}

LogicalResult TMEMStoreOp::verify() {
  if (failed(verifyTcgen05Target(getOperation())))
    return failure();
  if (!isa<triton::nvidia_gpu::TensorMemoryEncodingAttr,
           TensorMemoryScalesEncodingAttr, triton::tlx::DummyTMEMLayoutAttr>(
          getDst().getType().getEncoding()))
    return emitOpError("should use tensor memory encoding.");
  if (!getDst().getType().getMutableMemory()) {
    return emitOpError("Cannot store into an immutable alloc");
  }
  if (failed(verifyTMEMOperand(*this, getSrc().getType(), getDst().getType(),
                               "source")))
    return failure();
  return triton::gpu::verifyMemoryOpTypes(*this, getSrc().getType(),
                                          getDst().getType());
}

Value TMEMStoreOp::getPredicateOperand() { return getPred(); }

void TMEMStoreOp::setPredicateOperand(Value pred) {
  getPredMutable().assign(pred);
}

Type TMEMStoreOp::getPredicateOperandTypeLike() { return getPred().getType(); }

// -- TMEMLoadOp --
LogicalResult TMEMLoadOp::verify() {
  if (failed(verifyTcgen05Target(getOperation())))
    return failure();
  if (!isa<triton::nvidia_gpu::TensorMemorySpaceAttr>(
          getSrc().getType().getMemorySpace()))
    return emitOpError("source must be a tensor memory buffer.");
  if (!isa<triton::nvidia_gpu::TensorMemoryEncodingAttr>(
          getSrc().getType().getEncoding()))
    return emitOpError("should use tensor memory encoding.");
  if (failed(verifyTMEMOperand(*this, getType(), getSrc().getType(), "result")))
    return failure();

  // Validate reduction-related attributes
  auto redOp = getRedOp();
  bool hasRed = getRed() != nullptr;
  bool useAbs = getAbs().value_or(false);
  bool useNaN = getNaN().value_or(false);

  // redOp and red result must be consistent
  if (redOp && !hasRed)
    return emitOpError("redOp is set but 'red' result is not present");
  if (hasRed && !redOp)
    return emitOpError("'red' result is present but redOp is not set");

  // abs and NaN require redOp
  if (useAbs && !redOp)
    return emitOpError("'abs' requires 'redOp' to be set");
  if (useNaN && !redOp)
    return emitOpError("'NaN' requires 'redOp' to be set");

  // abs and NaN require floating-point element type
  Type elemTy = getSrc().getType().getElementType();
  if (useAbs && !elemTy.isF32())
    return emitOpError("'abs' requires floating-point element type (f32)");
  if (useNaN && !elemTy.isF32())
    return emitOpError("'NaN' requires floating-point element type (f32)");

  // Validate reduction conditions
  if (redOp) {
    auto maxnreg = getContextualMaxNReg(*this);
    if (!supportsTMemLoadReduce(getType(), getSrc().getType(), maxnreg,
                                [&]() { return emitOpError(); }))
      return failure();
  }

  return triton::gpu::verifyMemoryOpTypes(*this, getSrc().getType(), getType());
}

// -- TMEMAllocOp --
LogicalResult TMEMAllocOp::verify() {
  if (failed(verifyTcgen05Target(getOperation())))
    return failure();
  // Accept TensorMemoryEncodingAttr, TensorMemoryScalesEncodingAttr,
  // or DummyTMEMLayoutAttr (placeholder for deferred layout resolution)
  if (!isa<TensorMemoryEncodingAttr, TensorMemoryScalesEncodingAttr,
           triton::tlx::DummyTMEMLayoutAttr>(getType().getEncoding()))
    return emitOpError("should use tensor memory encoding");
  if (getSrc() &&
      failed(verifyTMEMOperand(*this, getSrc().getType(), getType(), "source")))
    return failure();
  return triton::gpu::verifyAllocOp(*this, getSrc(), getType());
}

void TMEMAllocOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  Operation *op = getOperation();
  // If allocation is immutable, mark it as no side effect allow things like
  // CSE, DCE to work in early compiler passes.
  // After the memory offset is computed, we attach the true side effect to the
  // op.
  if (!getType().getMutableMemory() && !op->hasAttr("tensor_memory_col_offset"))
    return;
  OpResult alloc = getOperation()->getOpResult(0);
  effects.emplace_back(MemoryEffects::Allocate::get(), alloc,
                       TensorMemory::get());
  if (getSrc())
    effects.emplace_back(MemoryEffects::Write::get(), alloc,
                         TensorMemory::get());
}

LogicalResult TMEMShiftOp::verify() {
  auto bufferTy = getBuffer().getType();
  if (!isa<TensorMemorySpaceAttr>(bufferTy.getMemorySpace()))
    return emitOpError("buffer must be in tensor memory");
  if (!bufferTy.getMutableMemory())
    return emitOpError("buffer must be mutable");
  if (bufferTy.getRank() != 2)
    return emitOpError("buffer must be rank 2");
  if (!isa<TensorMemoryEncodingAttr>(bufferTy.getEncoding()))
    return emitOpError("buffer must use the standard tensor memory encoding");

  TMemAllocation alloc = getTmemAllocSizes(bufferTy);
  if (alloc.numRows != 128)
    return emitOpError("buffer must occupy 128 physical TMEM rows, but got ")
           << alloc.numRows;
  // A shift instruction covers 32 bytes, or eight physical TMEM columns.
  constexpr int kShiftColumns = 8;
  if (alloc.numCols % kShiftColumns != 0)
    return emitOpError("buffer physical column count must be a multiple of ")
           << kShiftColumns << ", but got " << alloc.numCols;
  return success();
}

// -- TMEMCopyOp --
Value TMEMCopyOp::getPredicateOperand() { return getPred(); }

void TMEMCopyOp::setPredicateOperand(Value pred) {
  getPredMutable().assign(pred);
}

Type TMEMCopyOp::getPredicateOperandTypeLike() {
  return IntegerType::get(getContext(), 1);
}

LogicalResult TMEMCopyOp::verify() {
  if (failed(verifyTcgen05Target(getOperation())))
    return failure();
  if (!isa<triton::gpu::SharedMemorySpaceAttr>(
          getSrc().getType().getMemorySpace()))
    return emitOpError("The source must be a shared memory buffer");

  auto srcTy = cast<triton::gpu::MemDescType>(getSrc().getType());
  auto dstTy = cast<triton::gpu::MemDescType>(getDst().getType());

  if (!getDst().getType().getMutableMemory()) {
    return emitOpError("Cannot copy into an immutable alloc");
  }
  auto sharedEnc =
      dyn_cast<triton::gpu::SharedEncodingTrait>(srcTy.getEncoding());
  if (sharedEnc.getAlignment() < 16) {
    return emitOpError("Source must have at least 16-byte alignment to be "
                       "representable in a matrix descriptor.");
  }
  // Meta Triton divergence: Meta Triton's TMEMCopy supports flexible
  // multi-dimensional SMEM source shapes (e.g. 5D TMA scale loads) into a
  // DummyTMEMLayoutAttr destination whose deferred layout is resolved later.
  // Such swizzled multi-dim sources have no representable linear layout yet
  // (toLinearLayout would report_fatal_error "Illegal shared layout"), so skip
  // the upstream cga-layout equality check entirely when the destination layout
  // is still a placeholder.
  if (!isa<triton::tlx::DummyTMEMLayoutAttr>(dstTy.getEncoding())) {
    auto shmemLl = toLinearLayout(srcTy);
    auto tmemLl = toLinearLayout(dstTy);

    // The upstream cga-layout equality check uses invertAndCompose, which
    // requires matching out-dim names AND shmem out-dim sizes >= tmem out-dim
    // sizes (its internal assertion). Meta Triton's flexible multi-dimensional
    // scale SMEM sources can have incompatible per-dimension shapes, so only
    // run the check when the out-dims are compatible (the rank-equal case
    // upstream assumes).
    bool compatibleOutDims =
        llvm::equal(shmemLl.getOutDimNames(), tmemLl.getOutDimNames());
    if (compatibleOutDims) {
      for (auto dim : tmemLl.getOutDimNames()) {
        if (shmemLl.getOutDimSize(dim) < tmemLl.getOutDimSize(dim)) {
          compatibleOutDims = false;
          break;
        }
      }
    }
    if (compatibleOutDims) {
      auto kBlock = StringAttr::get(srcTy.getContext(), "block");
      auto cvt = tmemLl.invertAndCompose(shmemLl);
      if (!cvt.isTrivialOver(kBlock))
        return emitOpError("The source and destination must have the same cga "
                           "layout. Got source: ")
               << shmemLl.toString()
               << " and destination: " << tmemLl.toString();
    }
  }

  // Fp4 we could lift if we needed
  auto nvmmaEnc =
      dyn_cast<triton::gpu::NVMMASharedEncodingAttr>(srcTy.getEncoding());
  if (nvmmaEnc && (nvmmaEnc.getTransposed() || nvmmaEnc.isPaddedFp4())) {
    return emitOpError("The source should not be transposed or padded");
  }
  if (isa<triton::tlx::DummyTMEMLayoutAttr>(getDst().getType().getEncoding())) {
    return success();
  } else if (isa<TensorMemoryScalesEncodingAttr>(
                 getDst().getType().getEncoding())) {
    if (nvmmaEnc && nvmmaEnc.getSwizzlingByteWidth() != 0) {
      return emitOpError("The source should not be swizzled for now");
    }
  } else {
    if (getSrc().getType().getShape() != getDst().getType().getShape()) {
      return emitOpError(
          "The source and destination must have the same shape.");
    }
    auto tmemEnc = dyn_cast<triton::nvidia_gpu::TensorMemoryEncodingAttr>(
        getDst().getType().getEncoding());
    if (!tmemEnc) {
      return emitOpError("Incorrect tmem layout.");
    }
    if (tmemEnc.getBlockM() != 128) {
      return emitOpError("Tmem layout must have blockM=128.");
    }
    if (nvmmaEnc && nvmmaEnc.getSwizzlingByteWidth() == 0) {
      return emitOpError("Source layout should be swizzled.");
    }
    // When we lift this, we should make sure we handle unpacked cleanly
    if (getIntOrFloatOrPtrBitWidth(srcTy.getElementType()) != 32) {
      return emitOpError("Source element type should be 32-bit.");
    }
    auto tmemLl = toLinearLayout(dstTy);
    auto kCol = StringAttr::get(getContext(), "col");
    auto colBases = tmemLl.getBases().lookup(kCol);
    auto firstHole = llvm::find_if(colBases, [](ArrayRef<int32_t> basis) {
      return llvm::all_of(basis,
                          [](int32_t component) { return component == 0; });
    });
    if (std::distance(colBases.begin(), firstHole) < 2)
      return emitOpError("The destination must have at least 128 contiguous "
                         "bits per TMEM row.");
  }
  // Given that we want to support flexible input SMEM shapes, kinds of shape
  // checking we can do here are limited. For simplicity, shape checking is
  // omitted.
  return success();
}

// -- TMEMSubSliceOp --
LogicalResult TMEMSubSliceOp::verify() {
  if (failed(verifyTcgen05Target(getOperation())))
    return failure();
  auto srcTy = cast<triton::gpu::MemDescType>(getSrc().getType());
  auto dstTy = cast<triton::gpu::MemDescType>(getResult().getType());

  if (!isa<triton::nvidia_gpu::TensorMemorySpaceAttr>(srcTy.getMemorySpace()))
    return emitOpError("The source must be a tensor memory buffer.");
  if (!isa<triton::nvidia_gpu::TensorMemorySpaceAttr>(dstTy.getMemorySpace()))
    return emitOpError("The destination must be a tensor memory buffer.");
  if (srcTy.getElementType() != dstTy.getElementType())
    return emitOpError(
        "The source and result must have the same element type.");

  Attribute srcEncoding = srcTy.getEncoding();
  Attribute dstEncoding = dstTy.getEncoding();
  if (!isa<triton::nvidia_gpu::TensorMemoryEncodingAttr,
           TensorMemoryScalesEncodingAttr, triton::tlx::DummyTMEMLayoutAttr>(
          srcEncoding))
    return emitOpError("The source must be a tensor memory buffer.");
  if (!isa<triton::nvidia_gpu::TensorMemoryEncodingAttr,
           TensorMemoryScalesEncodingAttr, triton::tlx::DummyTMEMLayoutAttr>(
          dstEncoding))
    return emitOpError("The destination must be a tensor memory buffer.");

  if (auto encoding =
          dyn_cast<triton::nvidia_gpu::TensorMemoryEncodingAttr>(srcEncoding)) {
    if (!llvm::is_contained({64, 128}, encoding.getBlockM())) {
      return emitOpError("The source tensor memory descriptor must have a "
                         "128xN or 64xN layout, got block_m=")
             << encoding.getBlockM();
    }
    auto dstTmemEncoding =
        dyn_cast<triton::nvidia_gpu::TensorMemoryEncodingAttr>(dstEncoding);
    if (!dstTmemEncoding)
      return emitOpError("The destination must use the same TMEM encoding kind "
                         "as the source.");
    if (dstTmemEncoding.getBlockM() != encoding.getBlockM() ||
        dstTmemEncoding.getCGALayout() != encoding.getCGALayout() ||
        dstTmemEncoding.getColStride() != encoding.getColStride())
      return emitOpError("The destination must have the same block size and "
                         "CTASplit size as the source.");
  } else if (auto scaleEncoding =
                 dyn_cast<TensorMemoryScalesEncodingAttr>(srcEncoding)) {
    auto dstScaleEncoding =
        dyn_cast<TensorMemoryScalesEncodingAttr>(dstEncoding);
    if (!dstScaleEncoding)
      return emitOpError("The destination must use the same TMEM encoding kind "
                         "as the source.");
    if (dstScaleEncoding.getCGALayout() != scaleEncoding.getCGALayout())
      return emitOpError(
          "The destination must have the same CTASplit size as the source.");
  } else {
    if (!isa<triton::tlx::DummyTMEMLayoutAttr>(dstEncoding))
      return emitOpError("The destination must use the same TMEM encoding kind "
                         "as the source.");
  }
  if (srcTy.getRank() != dstTy.getRank() ||
      (srcTy.getRank() != 2 && srcTy.getRank() != 3))
    return emitOpError("The source and result must both be 2D or 3D tensor "
                       "memory buffers.");
  int64_t dim = getDim();
  if (dim < 0 || dim >= srcTy.getRank())
    return emitOpError("The slice dimension must be within the descriptor "
                       "rank.");
  int64_t sliceDim = dim;
  SmallVector<int64_t> changedDims;
  for (int64_t axis = 0; axis < srcTy.getRank(); ++axis)
    if (dstTy.getDimSize(axis) != srcTy.getDimSize(axis))
      changedDims.push_back(axis);
  // Beta IR historically numbers the two TMEM layout dimensions as 0 and 1,
  // even when a leading pipeline dimension is present.
  if (srcTy.getRank() == 3 && dim < 2 && changedDims.size() == 1) {
    int64_t legacySliceDim = srcTy.getRank() - 2 + dim;
    if (changedDims.front() == legacySliceDim)
      sliceDim = legacySliceDim;
  }
  for (int axis = 0; axis < srcTy.getRank(); ++axis)
    if (axis != sliceDim && dstTy.getDimSize(axis) != srcTy.getDimSize(axis))
      return emitOpError("The result must have the same size as the source in "
                         "the dimensions that are not being sliced.");
  auto srcShape = srcTy.getShape();
  auto dstShape = dstTy.getShape();
  auto offset = getOffset();
  if (offset < 0 || int64_t(offset) + dstShape[sliceDim] > srcShape[sliceDim]) {
    return emitError("The split offset may not exceed the source shape");
  }
  // A BLOCK_M=64 2-CTA accumulator keeps the right half of each blockN block
  // in TMEM rows 64-127, so only whole blockN blocks are column ranges of the
  // buffer.
  if (auto encoding = dyn_cast<TensorMemoryEncodingAttr>(srcEncoding);
      encoding && encoding.getCtaMode() == TensorMemoryCTAMode::TwoCTA_RHS &&
      sliceDim == srcTy.getRank() - 1 &&
      (dstShape[sliceDim] % encoding.getBlockN() != 0 ||
       offset % encoding.getBlockN() != 0))
    return emitOpError("cannot take an N subslice of a two-CTA (twocta_rhs) "
                       "accumulator");

  if (isa<triton::tlx::DummyTMEMLayoutAttr>(srcEncoding))
    return success();
  if (srcTy.getRank() == 3 && sliceDim == 0)
    return success();

  srcShape = dropPipeliningDim(srcShape, srcTy.getEncoding());
  dstShape = dropPipeliningDim(dstShape, dstTy.getEncoding());
  dim = sliceDim - (srcTy.getRank() - srcShape.size());
  // A row slice within one block holds the rows in the TMEM lanes of a group
  // of whole warps (slices of whole blocks select columns instead).
  auto tmemEncoding = dyn_cast<TensorMemoryEncodingAttr>(srcEncoding);
  if (dim == 0 && tmemEncoding && dstShape[0] < tmemEncoding.getBlockM()) {
    int64_t blockM = tmemEncoding.getBlockM();
    int64_t minRows = blockM == 128 ? 32 : 16;
    int64_t rows = dstShape[0];
    bool twoCTAs = tmemEncoding.getTwoCTAs() ||
                   tmemEncoding.getCtaMode() != TensorMemoryCTAMode::DEFAULT;
    if (srcShape[0] > blockM || twoCTAs || !llvm::isPowerOf2_64(rows) ||
        rows < minRows || offset % rows != 0)
      return emitOpError("A row slice must cover a power of two of at least ")
             << minRows << " rows of a single-CTA " << blockM
             << "-row block, at a multiple of its size";
  }
  // A slice can feed tcgen05 as an accumulator, so allow an NPOT width only if
  // the most permissive form (SS, K-major B, f16) issues it; the consumer's
  // verifier checks its own form.
  if (!llvm::isPowerOf2_64(dstShape[dim])) {
    auto tmemEnc = dyn_cast<TensorMemoryEncodingAttr>(dstEncoding);
    // Rows are M and scales columns follow K; neither is lowered for NPOT yet.
    if (dim == 0 || !tmemEnc)
      return emitOpError("NPOT tmem_subslice extent ")
             << dstShape[dim] << " in dim " << dim << " is not yet supported";
    if (auto reason = getTcgen05IllegalShapeReason(
            Tcgen05Kind::F16OrTF32, /*aInTmem=*/false, /*bMNMajor=*/false,
            getModuleTwoCTAs(*this) || tlx::tlxEnablePairedMMA(*this),
            tmemEnc.getBlockM(),
            std::min<unsigned>(tmemEnc.getBlockN(), dstShape[1])))
      return emitOpError("NPOT tmem_subslice width ")
             << dstShape[1] << " is unsupported: " << *reason;
  }
  auto srcLL = toLinearLayout(srcTy);
  // Masking with w - 1 misses carries for an NPOT width w (offset 32, w 96:
  // 32 & 95 == 0), so mask with its pow2 alloc shape.
  if (offset & (llvm::PowerOf2Ceil(dstShape[dim]) - 1)) {
    // An unaligned slice can carry through the logical bits between its
    // lowest set offset bit and the highest bit changed by the slice. For
    // example, an N-slice at offset 208 with size 256 spans [208, 463], so
    // it needs consecutive [0, 16], [0, 32], ..., [0, 256] bases in one
    // physical TMEM address dimension. The other set offset bits contribute
    // only to the translated base pointer.
    unsigned firstBit = llvm::countr_zero(static_cast<uint32_t>(offset));
    uint64_t last = uint64_t(offset) + dstShape[dim] - 1;
    unsigned lastBit = llvm::Log2_64(uint64_t(offset) ^ last);
    unsigned numBits = lastBit - firstBit + 1;
    auto hasContiguousBases = [&](StringAttr inDim) {
      const auto &bases = srcLL.getBases().lookup(inDim);
      for (unsigned start = 0; start + numBits <= bases.size(); ++start) {
        bool contiguous = true;
        for (unsigned bit = 0; bit < numBits; ++bit) {
          const auto &basis = bases[start + bit];
          contiguous &= basis[1 - dim] == 0 &&
                        basis[dim] == (int64_t{1} << (firstBit + bit));
        }
        if (contiguous)
          return true;
      }
      return false;
    };
    auto kRow = StringAttr::get(getContext(), "row");
    auto kCol = StringAttr::get(getContext(), "col");
    if (!hasContiguousBases(kRow) && !hasContiguousBases(kCol))
      return emitError("The split offset may not touch the tile");
  }
  auto isTrimmed = [&](ArrayRef<int32_t> basis) {
    return basis[dim] >= dstShape[dim];
  };
  auto kBlock = StringAttr::get(getContext(), "block");
  if (llvm::any_of(srcLL.getBases().lookup(kBlock), isTrimmed))
    return emitOpError("The result may not be sliced across CTAs.");

  auto dims = standardOutDimNames(getContext(), 2);
  auto logical = static_cast<int32_t>(offset);
  SmallVector<std::pair<StringAttr, int32_t>> logicalOffset = {
      {dims[0], dim == 0 ? logical : 0}, {dims[1], dim == 1 ? logical : 0}};
  auto rowCol = srcLL.pseudoinvert().apply(logicalOffset);
  if (uint64_t(rowCol[1].second) * srcTy.getElementTypeBitWidth() % 32 != 0)
    return emitOpError(
        "The split offset must be 32-bit aligned in tensor memory.");

  return success();
}

void TMEMSubSliceOp::build(OpBuilder &builder, OperationState &state,
                           Value alloc, int offset, int size) {
  build(builder, state, alloc, offset, size, 1);
}

void TMEMSubSliceOp::build(OpBuilder &builder, OperationState &state,
                           Value alloc, int offset, int size, int dim) {
  auto allocTy = cast<triton::gpu::MemDescType>(alloc.getType());
  SmallVector<int64_t> shape(allocTy.getShape());
  unsigned sliceDim = dim;
  shape[sliceDim] = size;
  Attribute newEncoding = allocTy.getEncoding();
  if (dim == shape.size() - 1) {
    auto encoding = dyn_cast<triton::nvidia_gpu::TensorMemoryEncodingAttr>(
        allocTy.getEncoding());
    if (encoding) {
      unsigned newBlockN = std::min<unsigned>(encoding.getBlockN(), size);
      newEncoding = triton::nvidia_gpu::TensorMemoryEncodingAttr::get(
          builder.getContext(), encoding.getBlockM(), newBlockN,
          encoding.getColStride(), encoding.getCGALayout(),
          encoding.getTwoCTAs(), encoding.getCtaMode(),
          encoding.getFp4Padded());
    }
  }
  auto subsliceType = gpu::MemDescType::get(
      shape, allocTy.getElementType(), newEncoding, allocTy.getMemorySpace(),
      allocTy.getMutableMemory(), allocTy.getAllocShape());
  build(builder, state, subsliceType, alloc, offset, dim);
}

// -- SubtiledRegionOp --
void lowerSubtiledRegion(SubtiledRegionOp op) {
  OpBuilder builder(op);
  Location loc = op.getLoc();

  unsigned nTiles = op.getNumTiles();
  Block &tileBlock = op.getTileRegion().front();
  unsigned numPerTile = op.getNumPerTilePositions();
  unsigned numShared = op.getSharedArgs().size();
  unsigned numTileArgs = tileBlock.getNumArguments();
  bool hasTileIndex = (numTileArgs == numPerTile + numShared + 1);

  auto tileYield = cast<SubtiledRegionYieldOp>(tileBlock.getTerminator());
  unsigned numTileYields = tileYield.getResults().size();
  SmallVector<SmallVector<Value>> perTileResults(numTileYields);

  for (unsigned t = 0; t < nTiles; ++t) {
    IRMapping tileMapping;
    for (unsigned j = 0; j < numPerTile; ++j)
      tileMapping.map(tileBlock.getArgument(j),
                      op.getPerTileArgs()[j * nTiles + t]);
    for (unsigned j = 0; j < numShared; ++j)
      tileMapping.map(tileBlock.getArgument(numPerTile + j),
                      op.getSharedArgs()[j]);
    if (hasTileIndex) {
      Value tileIdxConst =
          arith::ConstantOp::create(builder, loc, builder.getI32IntegerAttr(t));
      tileMapping.map(tileBlock.getArgument(numTileArgs - 1), tileIdxConst);
    }

    for (Operation &tileOp : tileBlock.without_terminator())
      builder.clone(tileOp, tileMapping);

    for (unsigned j = 0; j < numTileYields; ++j)
      perTileResults[j].push_back(
          tileMapping.lookupOrDefault(tileYield.getResults()[j]));
  }

  unsigned resultIdx = 0;
  for (unsigned j = 0; j < numTileYields; ++j)
    for (unsigned t = 0; t < nTiles; ++t)
      op.getResult(resultIdx++).replaceAllUsesWith(perTileResults[j][t]);

  op.erase();
}

BlockArgument SubtiledRegionOp::addSharedArg(Value value) {
  Block &tileBlock = getTileRegion().front();
  unsigned numPerTile = getNumPerTilePositions();
  unsigned numShared = getSharedArgs().size();
  bool hasTileIndex =
      (tileBlock.getNumArguments() == numPerTile + numShared + 1);

  getSharedArgsMutable().append(value);

  unsigned insertPos = hasTileIndex ? tileBlock.getNumArguments() - 1
                                    : tileBlock.getNumArguments();
  return tileBlock.insertArgument(insertPos, value.getType(), getLoc());
}

BlockArgument SubtiledRegionOp::addPerTilePosition(ValueRange perTileValues) {
  unsigned nTiles = getNumTiles();
  assert(perTileValues.size() == nTiles &&
         "addPerTilePosition: expected exactly numTiles values");
  Block &tileBlock = getTileRegion().front();
  unsigned numPerTile = getNumPerTilePositions(); // K positions before append
  // perTileArgs is grouped by position ([j*nTiles + t]); appending nTiles
  // values at the end forms a new position K with operands [K*nTiles + t]. Use
  // the segment-aware MutableOperandRange::append so operandSegmentSizes stays
  // in sync (AttrSizedOperandSegments), mirroring removePerTilePosition's
  // erase.
  getPerTileArgsMutable().append(perTileValues);
  // The new per-tile block arg goes right after the existing per-tile block
  // args (index numPerTile), before the shared args and the optional tileIdx.
  return tileBlock.insertArgument(numPerTile, perTileValues[0].getType(),
                                  getLoc());
}

bool SubtiledRegionOp::hasTileIndex() {
  Block &tileBlock = getTileRegion().front();
  unsigned numPerTile = getNumPerTilePositions();
  unsigned numShared = getSharedArgs().size();
  return tileBlock.getNumArguments() == numPerTile + numShared + 1;
}

BlockArgument SubtiledRegionOp::getTileIndexArg() {
  if (!hasTileIndex())
    return nullptr;
  Block &tileBlock = getTileRegion().front();
  return tileBlock.getArgument(tileBlock.getNumArguments() - 1);
}

void SubtiledRegionOp::removePerTilePosition(unsigned posIdx) {
  unsigned nTiles = getNumTiles();
  assert(posIdx < getNumPerTilePositions() &&
         "removePerTilePosition: position out of range");
  Block &tileBlock = getTileRegion().front();
  // Erase the position's numTiles operands [posIdx*nTiles, (posIdx+1)*nTiles).
  // The op uses AttrSizedOperandSegments, so go through the segment-aware
  // MutableOperandRange::erase (NOT Operation::eraseOperand, which would desync
  // operandSegmentSizes). The block remains [perTile.., shared.., tileIdx?] and
  // remaining per-tile positions keep their [j*nTiles+t] layout.
  getPerTileArgsMutable().erase(posIdx * nTiles, nTiles);
  tileBlock.eraseArgument(posIdx);
}

LogicalResult SubtiledRegionOp::verify() {
  unsigned nTiles = getNumTiles();
  if (nTiles == 0)
    return emitOpError("numTiles must be at least 1");

  // 1. perTileArgs size must be divisible by numTiles.
  if (getPerTileArgs().size() % nTiles != 0)
    return emitOpError("perTileArgs has ")
           << getPerTileArgs().size()
           << " operands which is not divisible by numTiles=" << nTiles;

  // 2. Tile region terminates with SubtiledRegionYieldOp.
  auto &tileBlock = getTileRegion().front();
  if (!isa<SubtiledRegionYieldOp>(tileBlock.getTerminator()))
    return emitOpError("tile region must terminate with "
                       "'ttng.subtiled_region_yield'");

  // 3. Tile yield count * numTiles must match op result count.
  auto tileYield = cast<SubtiledRegionYieldOp>(tileBlock.getTerminator());
  unsigned numTileYields = tileYield.getResults().size();
  if (numTileYields * nTiles != getNumResults())
    return emitOpError("tile yields ")
           << numTileYields << " values * " << nTiles
           << " tiles = " << numTileYields * nTiles << " but op has "
           << getNumResults() << " results";

  // 4. Result types must match tile yield types (repeated per tile).
  for (unsigned j = 0; j < numTileYields; ++j) {
    Type yieldType = tileYield.getResults()[j].getType();
    for (unsigned t = 0; t < nTiles; ++t) {
      unsigned resultIdx = j * nTiles + t;
      if (getResult(resultIdx).getType() != yieldType)
        return emitOpError("result ")
               << resultIdx << " has type " << getResult(resultIdx).getType()
               << " but tile yield " << j << " has type " << yieldType;
    }
  }

  // 5. Tile block arg count must match perTile + shared + optional tileIdx.
  unsigned numPerTile = getNumPerTilePositions();
  unsigned numShared = getSharedArgs().size();
  unsigned numTileArgs = tileBlock.getNumArguments();
  if (numTileArgs != numPerTile + numShared &&
      numTileArgs != numPerTile + numShared + 1)
    return emitOpError("tile region has ")
           << numTileArgs << " block arguments but expected "
           << numPerTile + numShared << " or " << numPerTile + numShared + 1
           << " (with tile index)";

  // 6. Validate tile index type if present.
  bool hasTileIndex = (numTileArgs == numPerTile + numShared + 1);
  if (hasTileIndex) {
    Type lastArgType = tileBlock.getArgument(numTileArgs - 1).getType();
    if (!lastArgType.isInteger(32))
      return emitOpError("tile index argument must be i32 but got ")
             << lastArgType;
  }

  return success();
}

void SubtiledRegionOp::print(OpAsmPrinter &p) {
  if (!getPerTileArgs().empty()) {
    p << " per_tile(";
    llvm::interleaveComma(getPerTileArgs(), p,
                          [&](Value v) { p.printOperand(v); });
    p << " : ";
    llvm::interleaveComma(getPerTileArgs().getTypes(), p,
                          [&](Type t) { p.printType(t); });
    p << ")";
  }

  if (!getSharedArgs().empty()) {
    p << " shared(";
    llvm::interleaveComma(getSharedArgs(), p,
                          [&](Value v) { p.printOperand(v); });
    p << " : ";
    llvm::interleaveComma(getSharedArgs().getTypes(), p,
                          [&](Type t) { p.printType(t); });
    p << ")";
  }

  p.printOptionalAttrDict((*this)->getAttrs(), {getOperandSegmentSizeAttr()});

  p << " tile";
  p.printRegion(getTileRegion(), /*printEntryBlockArgs=*/true);

  if (getNumResults() > 0) {
    p << " -> (";
    llvm::interleaveComma(getResultTypes(), p, [&](Type t) { p.printType(t); });
    p << ")";
  }
}

ParseResult SubtiledRegionOp::parse(OpAsmParser &parser,
                                    OperationState &result) {
  SmallVector<OpAsmParser::UnresolvedOperand> perTileOperands;
  SmallVector<Type> perTileTypes;
  SmallVector<OpAsmParser::UnresolvedOperand> sharedOperands;
  SmallVector<Type> sharedTypes;

  if (succeeded(parser.parseOptionalKeyword("per_tile"))) {
    if (parser.parseLParen() || parser.parseOperandList(perTileOperands) ||
        parser.parseColonTypeList(perTileTypes) || parser.parseRParen())
      return failure();
  }

  if (succeeded(parser.parseOptionalKeyword("shared"))) {
    if (parser.parseLParen() || parser.parseOperandList(sharedOperands) ||
        parser.parseColonTypeList(sharedTypes) || parser.parseRParen())
      return failure();
  }

  if (parser.parseOptionalAttrDict(result.attributes))
    return failure();

  if (parser.resolveOperands(perTileOperands, perTileTypes,
                             parser.getCurrentLocation(), result.operands) ||
      parser.resolveOperands(sharedOperands, sharedTypes,
                             parser.getCurrentLocation(), result.operands))
    return failure();

  result.addAttribute(SubtiledRegionOp::getOperandSegmentSizeAttr(),
                      parser.getBuilder().getDenseI32ArrayAttr(
                          {static_cast<int32_t>(perTileOperands.size()),
                           static_cast<int32_t>(sharedOperands.size())}));

  if (parser.parseKeyword("tile"))
    return failure();
  SmallVector<OpAsmParser::Argument> tileArgs;
  if (parser.parseArgumentList(tileArgs, OpAsmParser::Delimiter::Paren,
                               /*allowType=*/true))
    return failure();
  Region *tileRegion = result.addRegion();
  if (parser.parseRegion(*tileRegion, tileArgs))
    return failure();

  if (succeeded(parser.parseOptionalArrow())) {
    SmallVector<Type> resultTypes;
    if (parser.parseLParen() || parser.parseTypeList(resultTypes) ||
        parser.parseRParen())
      return failure();
    result.addTypes(resultTypes);
  }

  return success();
}

// -- TensormapCreateOp --
LogicalResult TensormapCreateOp::verify() {
  auto rank = getBoxDim().size();
  if (getGlobalDim().size() != rank) {
    return emitError("Rank mismatch for global dim. Got ")
           << getGlobalDim().size() << " but expected " << rank;
  }
  if (getGlobalStride().size() + 1 != rank) {
    return emitError("Rank mismatch for global stride. Got ")
           << getGlobalStride().size() << " but expected " << rank - 1;
  }
  if (getElementStride().size() != rank) {
    return emitError("Rank mismatch for element stride. Got ")
           << getElementStride().size() << " but expected " << rank;
  }
  return success();
}

// -- CLCTryCancelSyncOp --
LogicalResult CLCTryCancelSyncOp::verify() {
  auto tensorType = dyn_cast<RankedTensorType>(getResponse().getType());
  if (!tensorType || tensorType.getRank() != 1)
    return emitOpError("response must be a rank-one tensor");
  if (tensorType.getShape() != ArrayRef<int64_t>{2})
    return emitOpError("response must have shape [2]");
  if (!tensorType.getElementType().isInteger(64))
    return emitOpError("response element type must be i64");
  return success();
}

// -- CLCTryCancelOp --
static LogicalResult verifyCLCResultMemdesc(Location loc, MemDescType desc) {
  auto int_ty = dyn_cast<IntegerType>(desc.getElementType());
  if (!int_ty || int_ty.getWidth() != 64) {
    return emitError(loc)
           << "Expected CLC result buffer to have type int64, but got"
           << desc.getElementType();
  }
  auto layout = desc.getEncoding();
  auto rank = desc.getRank();
  if (rank != 1 || desc.getDimSize(0) != 2) {
    return emitError(loc) << "Expected CLC result buffer to have rank 1 and a "
                             "single dimension equal to 2, but got "
                          << desc.getShape() << ".";
  }
  if (!isContiguousSharedMemoryLayout(desc))
    return emitError(loc)
           << "CLC result buffer must have a contiguous shared-memory layout "
              "without subviews";
  auto cgaLayout = getCGALayout(layout);
  auto kBlock = StringAttr::get(cgaLayout.getContext(), "block");
  if (!llvm::all_of(cgaLayout.getLinearLayout().getBases().lookup(kBlock),
                    [](const auto &basis) {
                      return llvm::all_of(basis,
                                          [](auto base) { return base == 0; });
                    }))
    return emitError(loc) << "Expected CLC result buffer cga_layout bases to "
                             "be all zeros. Got "
                          << formatCGALayout(cgaLayout);
  return success();
}

LogicalResult CLCTryCancelOp::verify() {
  if (failed(verifyCLCResultMemdesc(getLoc(), getResult().getType())))
    return failure();
  return verifyCompletionBarrierLayout(getOperation(), getMbarrier());
}

TypedValue<MemDescType> CLCTryCancelOp::getBarrier() { return getMbarrier(); }

LogicalResult CLCLoadResultOp::verify() {
  return verifyCLCResultMemdesc(getLoc(), getSrc().getType());
}

SmallVector<uint16_t> getCTABroadcastMasks(bool twoCTAs, ValueRange descs) {
  SmallVector<uint16_t> broadcastMasks;
  if (!descs.empty()) {
    auto kBlock = StringAttr::get(descs.front().getContext(), "block");
    for (Value desc : descs) {
      auto descTy = cast<gpu::MemDescType>(desc.getType());
      uint16_t broadcastBits =
          toLinearLayout(descTy).getFreeVariableMasks().lookup(kBlock);
      if (twoCTAs)
        broadcastBits |= 1;
      if (broadcastBits)
        broadcastMasks.push_back(broadcastBits);
    }
  } else if (twoCTAs) {
    broadcastMasks.push_back(1);
  }
  return broadcastMasks;
}

TMAMulticastMaskEncoding getTMAMulticastMaskEncoding(int numCTAs,
                                                     uint16_t broadcastBits) {
  uint32_t varyingBits = broadcastBits & (numCTAs - 1);
  return {(numCTAs - 1u) ^ varyingBits, getGroupZeroMask(varyingBits)};
}

} // namespace nvidia_gpu
} // namespace triton
} // namespace mlir

#define GET_OP_CLASSES
#include "triton/Dialect/TritonNvidiaGPU/IR/Ops.cpp.inc"
