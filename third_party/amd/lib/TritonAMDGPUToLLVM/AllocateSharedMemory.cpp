#include "Analysis/AMDGPUAllocation.h"
#include "Dialect/TritonAMDGPU/IR/Dialect.h"
#include "TargetInfo.h"
#include "TritonAMDGPUToLLVM/Passes.h"
#include "triton/Analysis/Allocation.h"
#include "triton/Analysis/Utility.h"
#include "triton/Conversion/TritonGPUToLLVM/AllocateSharedMemoryUtility.h"
#include "triton/Dialect/TritonGPU/Transforms/Utility.h"
#include "llvm/Support/MathExtras.h"

using namespace mlir;
using namespace mlir::triton;
using namespace mlir::triton::AMD;

namespace mlir::triton {
#define GEN_PASS_DEF_ALLOCATEAMDGPUSHAREDMEMORY
#include "TritonAMDGPUToLLVM/Passes.h.inc"
} // namespace mlir::triton

namespace {

struct AllocateAMDGPUSharedMemory
    : public mlir::triton::impl::AllocateAMDGPUSharedMemoryBase<
          AllocateAMDGPUSharedMemory> {
  AllocateAMDGPUSharedMemory(StringRef arch) { this->arch = arch.str(); }

  void runOnOperation() override {
    ModuleOp mod = getOperation();
    if (failed(mlir::triton::gpu::verifyNpotTypesSupported(mod)))
      return signalPassFailure();

    std::string archGenerationName = this->arch;
    AMD::TargetInfo targetInfo(archGenerationName);
    // Get partition size from target info
    size_t partitionSize = targetInfo.getSharedMemoryPartitionSize();

    auto allocationFn = [&targetInfo](Operation *op) {
      return AMDAllocationAnalysisScratchSizeFn(op, targetInfo);
    };

    ModuleAllocation allocation(mod, allocationFn, partitionSize);

    mlir::triton::gpu::attachAllocationSizeAndOffsetAttr(mod, allocation);
    if (targetInfo.getISAFamily() == triton::amdgpu::ISAFamily::CDNA5)
      reserveLdsWriteDrainScratch(mod, allocation.getSharedMemorySize());
  }

private:
  static void reserveLdsWriteDrainScratch(ModuleOp mod, size_t sharedBytes) {
    Operation *drain = nullptr;
    mod.walk([&](triton::amdgpu::LdsWriteDrainOp op) {
      drain = op;
      return WalkResult::interrupt();
    });
    if (!drain)
      return;
    Builder builder(mod.getContext());
    constexpr size_t bytesPerLane = 4;
    size_t offset = llvm::alignTo(sharedBytes, bytesPerLane);
    size_t scratchBytes =
        bytesPerLane * triton::gpu::TritonGPUDialect::getThreadsPerWarp(mod);
    SmallVector<SharedMemoryReservation> reservations;
    if (offset > sharedBytes)
      reservations.push_back(
          {"alignment", sharedBytes, offset - sharedBytes, drain});
    reservations.push_back({"lds_write_drain", offset, scratchBytes, drain});
    mod->setAttr(triton::amdgpu::kLdsWriteDrainOffsetAttrName,
                 builder.getI32IntegerAttr(offset));
    mod->setAttr("ttg.shared",
                 builder.getI32IntegerAttr(offset + scratchBytes));
    appendSharedMemoryReservations(mod, reservations);
  }
};

} // namespace

namespace mlir::triton {
std::unique_ptr<OperationPass<ModuleOp>>
createAllocateAMDGPUSharedMemoryPass(StringRef arch) {
  return std::make_unique<AllocateAMDGPUSharedMemory>(arch);
}
} // namespace mlir::triton
