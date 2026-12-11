#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "tlx/dialect/include/IR/Dialect.h"
#include "triton/Analysis/AxisInfo.h"
#include "triton/Conversion/TritonToTritonGPU/Passes.h"
#include "triton/Dialect/Triton/IR/Utility.h"
#include "triton/Dialect/TritonGPU/Transforms/Partition.h"
#include "triton/Dialect/TritonGPU/Transforms/Passes.h"
#include "triton/Dialect/TritonNvidiaGPU/IR/Dialect.h"
#include "llvm/ADT/ScopeExit.h"

using namespace mlir;
using namespace triton;
using namespace triton::gpu;
namespace ttng = triton::nvidia_gpu;
namespace tlx = mlir::triton::tlx;

namespace {
constexpr StringLiteral kComputationPartitionType = "computation";
constexpr StringLiteral kReductionPartitionType = "reduction";
} // namespace

//===----------------------------------------------------------------------===//
// relayoutWarps
//===----------------------------------------------------------------------===//

using RunPipelineFn = function_ref<LogicalResult(OpPassManager &, ModuleOp)>;

// Take the body of a partition into a new `tt.func`. We can use this to run a
// full compiler pipeline on the partition.
static OwningOpRef<ModuleOp> takeIntoFunction(ModuleAxisInfoAnalysis &axisInfo,
                                              Region *partition, int numWarps) {
  // Forward the module attributes (target, number of threads per warp, etc.)
  // onto the container module.
  ModuleOp mod = axisInfo.getModuleOp();
  OwningOpRef<ModuleOp> container = ModuleOp::create(mod.getLoc());
  Block *containerBlock = container->getBody();

  auto b = OpBuilder::atBlockBegin(containerBlock);
  FunctionType funcType = b.getFunctionType(partition->getArgumentTypes(), {});
  auto containerFunc = FuncOp::create(b, mod.getLoc(), "container", funcType);
  containerFunc.getBody().takeBody(*partition);
  container.get()->setAttrs(mod->getAttrs());
  container.get()->setAttr(AttrNumWarpsName, b.getI32IntegerAttr(numWarps));

  // Replace `ttg.warp_return` with `tt.return` to make the IR valid.
  containerFunc.walk([&](WarpReturnOp op) {
    b.setInsertionPoint(op);
    ReturnOp::create(b, op.getLoc());
    op.erase();
  });

  // This should make valid IR.
  if (failed(mlir::verify(*container)))
    llvm::report_fatal_error("expected partition region to make valid IR");

  // Attach axis info properties.
  auto wsOp = partition->getParentOfType<WarpSpecializeOp>();
  auto *funcInfo =
      axisInfo.getFuncData(wsOp->getParentOfType<FunctionOpInterface>());
  assert(funcInfo && "expected to find function axis info");
  for (auto [i, capture] :
       llvm::enumerate(wsOp.getPartitionOp().getExplicitCaptures())) {
    AxisInfo info = funcInfo->lookup(capture);
    containerFunc.setArgAttr(i, "tt.contiguity",
                             b.getI64IntegerAttr(info.getContiguity(0)));
    containerFunc.setArgAttr(i, "tt.divisibility",
                             b.getI64IntegerAttr(info.getDivisibility(0)));
    containerFunc.setArgAttr(i, "tt.constancy",
                             b.getI64IntegerAttr(info.getConstancy(0)));
  }

  return container;
}

// Take the partition body out of the container module and function.
static void extractPartitionBody(OwningOpRef<ModuleOp> container,
                                 Region *partition) {
  auto containerFunc = cast<FuncOp>(container->lookupSymbol("container"));

  // Rewrite the returns.
  containerFunc.walk([](ReturnOp op) {
    OpBuilder b(op);
    WarpReturnOp::create(b, op.getLoc());
    op.erase();
  });

  partition->takeBody(containerFunc.getBody());
}

// Reset the layouts of operations in a region and re-run layout assignment.
static LogicalResult relayoutWarps(ModuleAxisInfoAnalysis &axisInfo,
                                   Region *partition, int prevNumWarps,
                                   int newNumWarps, RunPipelineFn runPipeline) {
  OwningOpRef<ModuleOp> container =
      takeIntoFunction(axisInfo, partition, prevNumWarps);

  // Start by removing all tensor encodings.
  mlir::AttrTypeReplacer replacer;
  replacer.addReplacement(
      [](RankedTensorType ty) { return ty.cloneWithEncoding({}); });
  // But don't remove them from the tensors inside descriptors.
  replacer.addReplacement([](TensorDescType ty) -> std::pair<Type, WalkResult> {
    return {ty, WalkResult::skip()};
  });
  replacer.recursivelyReplaceElementsIn(*container, /*replaceAttrs=*/false,
                                        /*replaceLocs=*/false,
                                        /*replaceTypes=*/true);

  ModuleOp mod = axisInfo.getModuleOp();
  auto target = mod->getAttrOfType<StringAttr>(AttrTargetName);
  if (!target)
    return mlir::emitError(mod.getLoc(), "module missing target specification");
  int threadsPerWarp = TritonGPUDialect::getThreadsPerWarp(mod);
  int numCTAs = TritonGPUDialect::getNumCTAs(mod);

  // Enable `convert-triton-to-tritongpu` to rematerialize source layouts for
  // TTG dialect operations. They will get cleared later.
  OpPassManager pm;
  pm.addPass(
      createConvertTritonToTritonGPU({target.str(), newNumWarps, threadsPerWarp,
                                      numCTAs, /*enableSourceRemat=*/true}));
  pm.addPass(createRelayoutTritonGPU());
  if (failed(runPipeline(pm, *container)))
    return failure();
  // Clear source rematerializations by propagating the source layout.
  container->walk([](UnrealizedConversionCastOp op) {
    op.getResult(0).replaceAllUsesWith(op.getOperand(0));
    op.erase();
  });

  pm.clear();
  pm.addPass(createTritonGPUCoalesce());
  pm.addPass(createTritonGPURemoveLayoutConversions({0}));
  pm.addPass(createTritonGPUOptimizeThreadLocality());
  pm.addPass(createTritonGPUAccelerateMatmul());
  pm.addPass(createTritonGPURemoveLayoutConversions({0}));
  if (failed(runPipeline(pm, *container)))
    return failure();

  extractPartitionBody(std::move(container), partition);
  return success();
}

//===----------------------------------------------------------------------===//
// optimizePartitionWarps
//===----------------------------------------------------------------------===//

// Get the number of i32 registers required to store a tensor.
static unsigned getTensorNumI32Regs(RankedTensorType ty) {
  unsigned numElems = getTotalElemsPerThread(ty) *
                      product(getThreadsPerWarp(ty)) *
                      product(getWarpsPerCTA(ty));
  unsigned elSize = getIntOrFloatOrPtrBitWidth(ty.getElementType());
  return numElems * elSize / 32;
}

static LogicalResult optimizePartitionNumWarps(ModuleAxisInfoAnalysis &axisInfo,
                                               WarpSpecializeOp wsOp,
                                               RunPipelineFn runPipeline) {
  // The warp budget below does not count replicas.
  if (wsOp.getPartitionNumReplicas())
    return success();
  // Extremely rough estimate of the number of registers needed per partition.
  // For each partition, get the number of i32 registers used by the largest
  // tensor value.
  //
  // Because the partition region is isolated from above, we could in theory
  // compile it to PTX and read the number of registers that got allocated.
  SmallVector<unsigned> maxTensorRegs;
  // Whether a partition contains any tensor at all (including single-element
  // ones). This gates layout relayout when the warp count changes, and is kept
  // separate from the register-budget estimate below: a single-element tensor
  // (e.g. the scalar broadcast AutoWS synthesizes for a dynamic-persistent tile
  // id) must be relayouted if its partition's warps change, but must NOT
  // reclassify an otherwise non-tensor partition into the tensor register
  // class.
  SmallVector<bool> partitionHasTensor;
  for (Region *partition : wsOp.getPartitionRegions()) {
    unsigned &tensorRegs = maxTensorRegs.emplace_back(0);
    bool &hasTensor = partitionHasTensor.emplace_back(false);

    partition->walk([&](Operation *op) {
      for (Type type :
           llvm::concat<Type>(op->getOperandTypes(), op->getResultTypes())) {
        if (auto tensor = dyn_cast<RankedTensorType>(type)) {
          hasTensor = true;
          // A single-element tensor is logically a scalar and carries no
          // meaningful tensor register footprint, so ignore it for the budget.
          if (tensor.getNumElements() <= 1)
            continue;
          tensorRegs = std::max(tensorRegs, getTensorNumI32Regs(tensor));
        }
      }
    });
    // Assume that the largest tensor accounts for half of the registers used
    // by a warpgroup.
    tensorRegs *= 2;
  }

  // Reduce the number of warps used by partitions. For partitions with no
  // tensor computations, always reduce them to 1 warp.
  //
  // We can't use `nvvm.setmaxnreg` because this requires a known value for
  // `maxnreg` on the kernel, which is currently controlled by the frontend.
  // Thus, assume PTXAS will evenly distribute the total pool of registers
  // across all warps.
  //
  // If the compiler could control that, then we could allow non-uniform
  // register distributions, mostly beneficial for single-warp warpgroups that
  // just do some artihmetic.
  constexpr unsigned nTotalRegs = 1 << 16; // for Blackwell SMs
  const unsigned threadsPerWarp =
      TritonGPUDialect::getThreadsPerWarp(axisInfo.getModuleOp());
  const unsigned defaultNumWarps = lookupNumWarps(wsOp);

  SmallVector<int32_t> partitionNumWarps =
      llvm::to_vector(wsOp.getPartitionNumWarps());

  // Determine if a partition has a lower limit on the number of warps.
  SmallVector<int32_t> minWarpsForPartition(partitionNumWarps.size(), 1);
  for (auto [minWarps, region] :
       llvm::zip(minWarpsForPartition, wsOp.getPartitionRegions())) {
    region->walk([minWarps = &minWarps](Operation *op) {
      *minWarps = std::max(*minWarps, ttng::getMinWarpsForOp(op));
    });
  }

  bool changed;
  do {
    changed = false;

    // Assuming even distribution of registers, given the total number of warps
    // currently allocated, we can guess the number of registers PTXAS will
    // distribute to each warp.
    //
    // For example, given 18 warps and a tensor<128x256xf32> contained in an
    // 8-warp partition, we have (nTotalRegs/32/18) = ~113 regs per thread, and
    // the tensor requires 128 regs per thread in its partition. In this case,
    // nothing can be done.
    //
    // However, given a tensor<128x128xf32>, this requires only 64 regs per
    // thread in 8 warps. If we reduce the size of the warp to 4, the overall
    // regs per thread increases to (nTotalRegs/32/14) = ~146 regs per thread,
    // while the tensor now requires 128 regs per thread. This works.
    //
    // The next iteration sees ~170 regs per thread, but the tensor will require
    // 256, which is too many. So the algorithm stops at 4 warps. Evidently, if
    // there are other partitions that can be reduced, we have to iterate this
    // algorithm.
    int32_t curTotalNumWarps = std::accumulate(
        partitionNumWarps.begin(), partitionNumWarps.end(), defaultNumWarps);

    for (auto [minWarps, numWarps, tensorRegs] :
         llvm::zip(minWarpsForPartition, partitionNumWarps, maxTensorRegs)) {
      if (numWarps <= minWarps)
        continue;
      // Check if reducing the number of warps will still fit the tensor. If it
      // didn't fit to begin with, it won't fit after shrinking.
      unsigned reqRegsPerThread = tensorRegs / threadsPerWarp / (numWarps / 2);
      unsigned nextTotalNumWarps = curTotalNumWarps - (numWarps / 2);
      unsigned nextRegsPerThread =
          nTotalRegs / threadsPerWarp / nextTotalNumWarps;
      if (reqRegsPerThread <= nextRegsPerThread) {
        numWarps /= 2;
        changed = true;
        break;
      }
    }
  } while (changed);

  // Read partition types if available for type-aware warp assignment.
  SmallVector<StringRef> partitionTypes;
  if (auto typesAttr =
          wsOp->getAttrOfType<ArrayAttr>(kPartitionTypesAttrName)) {
    for (Attribute attr : typesAttr) {
      if (auto strAttr = dyn_cast<StringAttr>(attr))
        partitionTypes.push_back(strAttr.getValue());
      else
        partitionTypes.push_back("");
    }
  }

  // Apply type-aware warp assignment overrides BEFORE relayout.
  // This ensures layouts are computed with the correct warp counts.
  //
  // For bwd FA (has reduction): computation partition gets 8 warps.
  // With reduction=4 (TMEM floor), gemm=1, load=1, computation=8,
  // total = 14, within the 16 warp budget.
  //
  // The types array comes from the scheduler and may be longer than
  // partitionNumWarps: it also covers the default region, and empty partitions
  // may have been removed. Rather than assume a fixed role position (dependent
  // 2-CTA attention appends a one-warp relay partition after computation), look
  // the role up per region and key the warp overrides off that.
  //
  // The lookup is positional, not a real role map: it assumes the surviving
  // regions are the LAST partitionNumWarps.size() entries of partitionTypes,
  // i.e. that any extra entries sit at the front. That holds for the default
  // region, and today for removed-empty partitions, but it is an invariant of
  // the scheduler's emission order rather than something checked here. If a
  // partition were ever dropped from the middle or the end, every role label
  // would shift and a warp override could land on the wrong partition. The
  // !isTwoCTA guard below bounds the blast radius; a genuine role map keyed by
  // region would remove the assumption.
  std::optional<size_t> partitionTypeOffset;
  if (partitionTypes.size() >= partitionNumWarps.size())
    partitionTypeOffset = partitionTypes.size() - partitionNumWarps.size();
  auto getPartitionType = [&](size_t partitionIdx) -> StringRef {
    if (!partitionTypeOffset)
      return {};
    size_t typeIdx = partitionIdx + *partitionTypeOffset;
    return typeIdx < partitionTypes.size() ? partitionTypes[typeIdx]
                                           : StringRef();
  };

  bool hasReduction = false;
  bool hasComputation = false;
  ModuleOp mod = axisInfo.getModuleOp();
  bool isTwoCTA = mod->hasAttr(ttng::AttrTwoCTAsName);
  // The type list also includes the default region, which may carry the only
  // reduction/computation role. Scan the complete list for pattern detection,
  // but use getPartitionType() for per-specialized-region assignments.
  for (StringRef type : partitionTypes) {
    if (type == kReductionPartitionType)
      hasReduction = true;
    if (type == kComputationPartitionType)
      hasComputation = true;
  }

  if (hasReduction && hasComputation && !partitionNumWarps.empty()) {
    for (size_t idx = 0; idx < partitionNumWarps.size(); ++idx) {
      StringRef type = getPartitionType(idx);
      if (type == kComputationPartitionType && !isTwoCTA)
        partitionNumWarps[idx] = 8;
    }
  }

  auto minRegAttr = mod->getAttrOfType<IntegerAttr>(AttrMinRegAutoWSName);
  auto maxRegAttr = mod->getAttrOfType<IntegerAttr>(AttrMaxRegAutoWSName);
  bool hasMax = !!maxRegAttr;
  int minRegAutoWS = minRegAttr ? minRegAttr.getInt() : 24;
  int maxRegAutoWS = hasMax ? maxRegAttr.getInt() : -1;

  SmallVector<int32_t> estRegUsage(partitionNumWarps.size());
  for (auto [partition, newNumWarps, prevNumWarps, tensorRegs, hasTensor,
             estRegs] : llvm::zip(wsOp.getPartitionRegions(), partitionNumWarps,
                                  wsOp.getPartitionNumWarps(), maxTensorRegs,
                                  partitionHasTensor, estRegUsage)) {
    // When both min and max are provided, use the current heuristic.
    // When only min is provided (the default), tensor partitions get -1
    // (sentinel for "split leftover evenly") while non-tensor partitions
    // get the fixed minRegAutoWS allocation.
    estRegs = hasMax ? (tensorRegs ? maxRegAutoWS : minRegAutoWS)
                     : (tensorRegs ? -1 : minRegAutoWS);

    // Layouts need to be reassigned if the number of warps changed and the
    // partition contains any tensor (even a single-element broadcast tensor,
    // which is excluded from tensorRegs above but still needs relayout).
    if (newNumWarps == prevNumWarps || !hasTensor)
      continue;
    // We need to reassign layouts.
    if (failed(relayoutWarps(axisInfo, partition, prevNumWarps, newNumWarps,
                             runPipeline)))
      return failure();
  }
  wsOp.setRequestedRegisters(estRegUsage);
  wsOp.setPartitionNumWarps(partitionNumWarps);
  return success();
}

//===----------------------------------------------------------------------===//
// Pass Definition
//===----------------------------------------------------------------------===//

namespace mlir::triton::gpu {
#define GEN_PASS_DEF_TRITONGPUOPTIMIZEPARTITIONWARPS
#include "triton/Dialect/TritonGPU/Transforms/Passes.h.inc"
} // namespace mlir::triton::gpu

namespace {
struct OptimizePartitionWarps
    : triton::gpu::impl::TritonGPUOptimizePartitionWarpsBase<
          OptimizePartitionWarps> {
  using TritonGPUOptimizePartitionWarpsBase::
      TritonGPUOptimizePartitionWarpsBase;

  void runOnOperation() override;
  bool shouldBail(ModuleOp &mod) const {
    auto hasManualWarpSpec =
        mod->getAttrOfType<BoolAttr>(tlx::AttrHasWarpSpecOpsName);
    return hasManualWarpSpec != nullptr && hasManualWarpSpec.getValue() == true;
  }
};
} // namespace

void OptimizePartitionWarps::runOnOperation() {
  ModuleOp m = getOperation();
  if (shouldBail(m))
    return;

  SmallVector<WarpSpecializeOp> wsOps;
  getOperation().walk([&](WarpSpecializeOp wsOp) { wsOps.push_back(wsOp); });

  if (wsOps.empty()) {
    return;
  }

  ModuleAxisInfoAnalysis axisInfo(getOperation());
  auto runPipelineFn = [&](OpPassManager &pm, ModuleOp container) {
    // The module must be directly nested under the current op for `runPipeline`
    // to work.
    getOperation().push_back(container);
    llvm::scope_exit remove([&] { container->remove(); });
    return runPipeline(pm, container);
  };

  for (auto wsOp : wsOps) {
    if (failed(optimizePartitionNumWarps(axisInfo, wsOp, runPipelineFn))) {
      return signalPassFailure();
    }
  }
}
