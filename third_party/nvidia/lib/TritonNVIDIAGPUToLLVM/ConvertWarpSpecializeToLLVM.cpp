#include "Dialect/NVGPU/IR/Dialect.h"
#include "TargetInfo.h"
#include "Utility.h"
#include "mlir/Analysis/TopologicalSortUtils.h"
#include "mlir/Conversion/ReconcileUnrealizedCasts/ReconcileUnrealizedCasts.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/LLVMIR/NVVMDialect.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/ImplicitLocOpBuilder.h"
#include "mlir/Pass/PassManager.h"
#include "tlx/dialect/include/IR/Dialect.h"
#include "triton/Conversion/TritonGPUToLLVM/Passes.h"
#include "triton/Conversion/TritonGPUToLLVM/TypeConverter.h"
#include "triton/Conversion/TritonGPUToLLVM/Utility.h"
#include "triton/Conversion/TritonGPUToLLVM/WarpSpecializeUtility.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonNvidiaGPU/IR/Dialect.h"
#include "triton/Dialect/TritonNvidiaGPU/IR/NamedBarrier.h"
#include "llvm/Support/Regex.h"

namespace mlir::triton {
#define GEN_PASS_DEF_CONVERTWARPSPECIALIZETOLLVM
#include "TritonNVIDIAGPUToLLVM/Passes.h.inc"
} // namespace mlir::triton

using namespace mlir;
using namespace mlir::triton;
using namespace mlir::triton::gpu;

static constexpr const char kDisableSetMaxRegisterAttr[] =
    "tti.disable_setmaxregister";

//===----------------------------------------------------------------------===//
// Utilities
//===----------------------------------------------------------------------===//

class NVIDIAWarpSpecializeBarrierHelper : public WarpSpecializeBarrierHelper {
public:
  NVIDIAWarpSpecializeBarrierHelper(unsigned numThreadsPerWarp,
                                    ArrayRef<int32_t> partitionBarrierIds)
      : numThreadsPerWarp(numThreadsPerWarp),
        partitionBarrierIds(partitionBarrierIds) {}

  bool isBarrierOp(Operation *op) const override {
    return isa<NVVM::BarrierOp>(op);
  }

  bool isBarrierHandleOp(Operation *op) const override {
    return isa<mlir::triton::nvgpu::WarpGroupBarrierIdOp>(op);
  }

  Type getBarrierHandleType(MLIRContext *ctx) const override {
    return IntegerType::get(ctx, 32);
  }

  FailureOr<Value>
  getBarrierHandle(TritonLLVMIRRewriter &b,
                   std::optional<unsigned> partitionIdx) override {
    unsigned barIdx;
    if (!partitionIdx) {
      barIdx = nvidia_gpu::kDefaultWarpGroupBarrierId;
    } else {
      if (*partitionIdx >= partitionBarrierIds.size())
        return mlir::emitError(b.getLoc(),
                               "missing named barrier ID for warp group "
                               "partition ")
               << *partitionIdx;
      barIdx = partitionBarrierIds[*partitionIdx];
    }
    return b.i32_val(barIdx);
  }

  FailureOr<Value> getReplicaBarrierHandle(TritonLLVMIRRewriter &b,
                                           WarpSpecializeOp ws,
                                           unsigned partitionIdx,
                                           unsigned firstIdx,
                                           unsigned numReplicas) override {
    if (firstIdx + numReplicas > partitionBarrierIds.size())
      return mlir::emitError(b.getLoc(),
                             "missing named barrier IDs for the replicas of "
                             "warp group partition ")
             << partitionIdx;
    ArrayRef<int32_t> ids =
        ArrayRef(partitionBarrierIds).slice(firstIdx, numReplicas);
    int32_t startId = (*ws.getWarpGroupStartIds())[partitionIdx];
    unsigned replicaThreads =
        ws.getPartitionNumWarps()[partitionIdx] * numThreadsPerWarp;
    Value tid = NVVM::ThreadIdXOp::create(b, b.getLoc(), b.getI32Type());
    Value replica = b.udiv(b.sub(tid, b.i32_val(startId * numThreadsPerWarp)),
                           b.i32_val(replicaThreads));
    replica = LLVM::NVIDIA::shuffleIdx(b.getLoc(), b, replica, 0);
    // Consecutive IDs (the default assignment) are the first ID plus the
    // replica; IDs the allocator spread around user barriers are selected.
    bool consecutive = llvm::all_of(llvm::enumerate(ids), [&](auto it) {
      return it.value() == ids.front() + (int32_t)it.index();
    });
    if (consecutive)
      return Value(b.add(b.i32_val(ids.front()), replica));
    Value handle = b.i32_val(ids.front());
    for (auto [i, id] : llvm::enumerate(ids.drop_front()))
      handle =
          b.select(b.icmp_eq(replica, b.i32_val(i + 1)), b.i32_val(id), handle);
    return handle;
  }

  void createBarrier(TritonLLVMIRRewriter &b, unsigned numWarps,
                     Value handle) override {
    unsigned numThreads = numWarps * numThreadsPerWarp;
    // If a partition has only 1 warp, use `bar.warp.sync`.
    if (numThreads == 32) {
      LLVM::NVIDIA::createSyncWarp(b.getLoc(), b);
    } else {
      // Only this partition's warps reach the barrier, and all lanes of each
      // of them do, so it is warp-uniform and the aligned `bar.sync` is legal.
      // A ptxas bug in 13.0-13.5 miscompiles the non-aligned
      // `barrier.sync id, count` form here into wrong results. Revisit once a
      // fixed ptxas ships.
      NVVM::BarrierOp::create(b, b.getLoc(), handle, b.i32_val(numThreads));
    }
  }

private:
  unsigned numThreadsPerWarp;
  SmallVector<int32_t> partitionBarrierIds;
};

//===----------------------------------------------------------------------===//
// lowerWarpSpecialize
//===----------------------------------------------------------------------===//

static void createRegRealloc(TritonLLVMIRRewriter &b, int curRegs,
                             int adjRegs) {
  // nvvm.setmaxregister requires the per-thread register count to be in the
  // range [24, 256] (a multiple of 8). Clamp both ends: below-minimum requests
  // (e.g. from a do-nothing padding partition) would otherwise emit an illegal
  // setmaxregister and fail the verifier.
  curRegs = std::clamp(curRegs, 24, 256);
  adjRegs = std::clamp(adjRegs, 24, 256);
  // Round to a multiple of 8 (hardware requirement).
  adjRegs = adjRegs / 8 * 8;
  curRegs = curRegs / 8 * 8;
  // Skip if no change is needed - generating inc/dec with same value is wrong
  if (curRegs == adjRegs)
    return;
  auto action = adjRegs < curRegs ? NVVM::SetMaxRegisterAction::decrease
                                  : NVVM::SetMaxRegisterAction::increase;
  NVVM::SetMaxRegisterOp::create(b, b.getLoc(), adjRegs, action);
}

static LogicalResult lowerWarpSpecialize(LLVM::LLVMFuncOp func,
                                         const NVIDIA::TargetInfo &targetInfo) {
  SmallVector<WarpSpecializeOp> wsOps;
  func.walk([&](WarpSpecializeOp op) { wsOps.push_back(op); });
  // Nothing to do. This kernel is not warp specialized.
  if (wsOps.empty())
    return success();

  // Before lowering away `ttg.warp_specialize`, lower warp group barriers.
  auto module = cast<ModuleOp>(func->getParentOp());
  unsigned threadsPerWarp = TritonGPUDialect::getThreadsPerWarp(module);
  unsigned defaultNumWarps = lookupNumWarps(func);

  auto totalNumWarpsAttr =
      module->getAttrOfType<IntegerAttr>("ttg.total-num-warps");
  if (!totalNumWarpsAttr) {
    return mlir::emitError(module.getLoc(),
                           "module missing 'ttg.total-num-warps' attribute");
  }

  // Determine how many registers the worker warps can surrender before they
  // begin execution.
  auto maxnreg = func->getParentOfType<ModuleOp>()->getAttrOfType<IntegerAttr>(
      AttrMaxRegistersName);
  // Disable dynamic register allocation if requested
  bool emitDynamicRegRealloc = llvm::none_of(wsOps, [](WarpSpecializeOp ws) {
    return ws->hasAttr(kDisableSetMaxRegisterAttr);
  });

  int lowRegs = -1;
  int defRegs = -1;
  if (emitDynamicRegRealloc && maxnreg) {
    int numWorkerWarps = totalNumWarpsAttr.getInt() - defaultNumWarps;
    int startRegs = maxnreg.getInt();

    // First determine how many extra registers the default warp group can get
    // if the workers surrender the maximum number of registers.
    lowRegs = 24;
    int extraRegs = (startRegs - lowRegs) * numWorkerWarps / defaultNumWarps;
    defRegs = (startRegs + extraRegs) / 8 * 8;

    // If the default warp group goes over 256 registers, the workers don't need
    // to give up this much.
    if (defRegs > 256) {
      defRegs = 256;
      int giveRegs = (defRegs - startRegs) * defaultNumWarps / numWorkerWarps;
      lowRegs = (startRegs - giveRegs) / 8 * 8;
    }
  }

  // Attempt to elide captures of trivial computations by hoisting them into the
  // header or rematerializing them into each partition.
  elideTrivialCaptures(func, wsOps);
  bool direct = canDirectDispatch(wsOps);

  TritonLLVMIRRewriter b(func.getLoc(), func.getContext());
  // Keep the kernel arguments in the header so they dominate every warp group.
  Block *header = &func.getBody().front();
  Block *entry = b.splitBlock(header, header->begin());
  Block *switchLoop = b.createBlock(entry);
  b.setInsertionPointToStart(header);

  // `tlx.async_tasks(no_ws_header_tid_reuse=True)` is a hacky tuning knob. By
  // default the warp ID comes from a plain %tid.x read, and LLVM CSEs the
  // partitions' own %tid.x reads into it, so %tid.x is computed in this header
  // and kept live all the way into the partitions. For unknown reasons, PTXAS
  // may then decide to spill it to local memory. With the knob set, %tid.x is
  // read and turned into the warp ID inside one opaque inline-PTX block, so
  // each partition reads %tid.x on its own instead.
  Value wid;
  auto mod = func->getParentOfType<ModuleOp>();
  if (mod && mod->hasAttr("tlx.no_ws_header_tid_reuse")) {
    PTXBuilder widBuilder;
    auto &widInstr = *widBuilder.create(
        "{\n mov.u32 $0, %tid.x;\n shr.u32 $0, $0, " +
        std::to_string(llvm::Log2_32(threadsPerWarp)) + ";\n}");
    widInstr({widBuilder.newOperand("=r")}, /*onlyAttachMLIRArgs=*/true);
    wid = widBuilder.launch(b, b.getLoc(), b.getI32Type(),
                            /*hasSideEffect=*/false);
  } else {
    // This is the absolute thread ID.
    Value tid = NVVM::ThreadIdXOp::create(b, b.getLoc(), b.getI32Type());
    wid = b.udiv(tid, b.i32_val(threadsPerWarp));
  }
  // Tell PTXAS this value is warp-uniform.
  wid = targetInfo.shuffleIdx(b, b.getLoc(), wid, 0);
  Value isDefault = b.icmp_ult(wid, b.i32_val(defaultNumWarps));
  if (tlx::hasClusterSyncKernelInit(func)) {
    // There was a cluster sync inserted by compiler for kernel init, and it
    // would only be executed by default warps. We now need to insert an arrive
    // for non default warps to unblock default warps. Note this instruction is
    // at kernel beginning shared by all warps, and we use `isDefault` as
    // predicate here to select only non default warps
    PTXBuilder ptxBuilder;
    auto clusterArriveOp =
        *ptxBuilder.create("@!$0 barrier.cluster.arrive.relaxed.aligned;");
    clusterArriveOp({ptxBuilder.newOperand(isDefault, "b")},
                    /*onlyAttachMLIRArgs=*/true);
    auto voidTy = void_ty(b.getContext());
    ptxBuilder.launch(b, func.getLoc(), voidTy);
  }
  LLVM::CondBrOp::create(
      b, b.getLoc(), isDefault, entry, ValueRange{}, switchLoop, ValueRange{},
      std::pair<uint32_t, uint32_t>{
          static_cast<uint32_t>(defaultNumWarps),
          static_cast<uint32_t>(totalNumWarpsAttr.getInt() - defaultNumWarps)});

  b.setInsertionPointToStart(entry);
  if (emitDynamicRegRealloc && maxnreg)
    createRegRealloc(b, maxnreg.getInt(), defRegs);

  WarpSpecializeCallbacks callbacks;
  if (auto regs = wsOps.front().getActualRegisters();
      direct && emitDynamicRegRealloc && regs) {
    // AllocateWarpGroups assigns a single limit to each hardware warpgroup.
    llvm::DenseMap<int, int> representatives;
    representatives.try_emplace(lowRegs, -1);
    for (auto [i, cap] : llvm::enumerate(regs->drop_front()))
      callbacks.workerRegisterPartitions.push_back(
          representatives.try_emplace(std::min(256, cap), i).first->second);
  }
  callbacks.createAllBarrier = [](TritonLLVMIRRewriter &b, unsigned barIdx) {
    assert(barIdx <= nvidia_gpu::kLastNamedBarrierId && "not enough barriers");
    NVVM::BarrierOp::create(b, b.getLoc(), b.i32_val(barIdx), Value{},
                            /*aligned=*/false);
  };

  callbacks.reallocRegisters = [&](TritonLLVMIRRewriter &b, WarpSpecializeOp ws,
                                   RegisterReallocPhase phase,
                                   unsigned regionNumber) {
    if (!emitDynamicRegRealloc)
      return;

    if (phase == RegisterReallocPhase::SwitchLoopStart) {
      if (maxnreg)
        createRegRealloc(b, maxnreg.getInt(), lowRegs);
      return;
    }

    if (auto actRegs = ws.getActualRegisters()) {
      switch (phase) {
      case RegisterReallocPhase::WorkerPartitionStart:
        createRegRealloc(b, lowRegs, (*actRegs)[regionNumber + 1]);
        break;
      case RegisterReallocPhase::WorkerPartitionEnd:
        createRegRealloc(b, (*actRegs)[regionNumber + 1], lowRegs);
        break;
      case RegisterReallocPhase::DefaultPartitionStart:
        createRegRealloc(b, defRegs, actRegs->front());
        break;
      case RegisterReallocPhase::DefaultPartitionEnd:
        createRegRealloc(b, actRegs->front(), defRegs);
        break;
      default:
        break;
      }
    }
  };

  if (failed(lowerWarpSpecializeCommon(
          func, wsOps, direct, switchLoop, wid, defaultNumWarps,
          totalNumWarpsAttr.getInt(), targetInfo, callbacks,
          LLVM::NVIDIA::kWarpSpecializeCTABarrierId)))
    return failure();

  // Meta Triton runs NVGPUToLLVM before this pass (upstream #9535 is
  // reverted), so freeTMAlloc put the tensor memory teardown barrier only on
  // the default warp group's return. Direct dispatch gives the workers their
  // own return, so hold them there until the default warp group has freed
  // tensor memory, as the generic dispatcher's exit barrier does.
  auto tmemSize = module->getAttrOfType<IntegerAttr>("ttg.tensor_memory_size");
  if (direct && tmemSize && tmemSize.getInt() > 0 &&
      !hasSingleWarpSpecialize(module)) {
    func.walk([&](LLVM::ReturnOp ret) {
      b.setInsertionPoint(ret);
      callbacks.createAllBarrier(b, LLVM::NVIDIA::kWarpSpecializeCTABarrierId);
    });
  }
  return success();
}

//===----------------------------------------------------------------------===//
// Pass Definition
//===----------------------------------------------------------------------===//

// Whether `op`, in a lowered predicated region, synchronizes the CTA or the
// cluster. Warps that skip the region would never reach it. Inline PTX is
// matched by mnemonic, which cannot see PTX assembled at run time.
static bool isCTABarrier(Operation *op) {
  if (isa<NVVM::BarrierOp, NVVM::BarrierArriveOp, NVVM::BarrierReductionOp,
          NVVM::ClusterArriveOp, NVVM::ClusterArriveRelaxedOp,
          NVVM::ClusterWaitOp, mlir::gpu::BarrierOp>(op))
    return true;
  if (auto intrinsic = dyn_cast<LLVM::CallIntrinsicOp>(op))
    return intrinsic.getIntrin().starts_with("llvm.nvvm.barrier");
  if (auto inlineAsm = dyn_cast<LLVM::InlineAsmOp>(op)) {
    // bar.sync, barrier.cta.arrive, barrier.cluster.wait, ... but not
    // mbarrier.*, whose arrivals are per thread.
    static const llvm::Regex barrierMnemonic(
        "(^|[^A-Za-z0-9_.])(bar|barrier)\\.(sync|arrive|red|cta|cluster)");
    return barrierMnemonic.match(inlineAsm.getAsmString());
  }
  return false;
}

// Lower each `ttg.warp_predicate`, whose body is already LLVM, to a branch
// around the body. TritonGPUToLLVM admits only a scalar wave-uniform predicate
// and no carried values on NVIDIA, so the region needs no merge values. It
// rejects every other form before this pass runs, so leave those alone.
static LogicalResult lowerWarpPredicates(ModuleOp mod) {
  SmallVector<triton::gpu::WarpPredicateOp> ops;
  mod.walk([&](triton::gpu::WarpPredicateOp op) {
    if (op.getPredicate().getType().isInteger(1) && op.getInits().empty() &&
        op.getWaveUniform().value_or(false))
      ops.push_back(op);
  });
  for (triton::gpu::WarpPredicateOp op : ops) {
    // Lowering can introduce synchronization that the TTGIR verifier never
    // saw, for example in a layout conversion or inline asm. Warps that skip
    // the body would never reach such a barrier.
    WalkResult barrier = op.getRegion().walk([](Operation *nested) {
      return isCTABarrier(nested) ? WalkResult::interrupt()
                                  : WalkResult::advance();
    });
    if (barrier.wasInterrupted())
      return op.emitError("lowered body may not contain CTA barriers");

    IRRewriter rewriter(op);
    Block *entry = op->getBlock();
    Block *merge = rewriter.splitBlock(entry, op->getIterator());
    // The verifier keeps the body a single block that ends in the yield, so
    // the passes that converted it cannot have split it.
    Block *body = &op.getRegion().front();
    auto yield = cast<triton::gpu::PredicateYieldOp>(body->getTerminator());
    rewriter.setInsertionPoint(yield);
    rewriter.replaceOpWithNewOp<LLVM::BrOp>(yield, ValueRange{}, merge);
    rewriter.inlineRegionBefore(op.getRegion(), merge);
    rewriter.setInsertionPointToEnd(entry);
    LLVM::CondBrOp::create(rewriter, op.getLoc(), op.getPredicate(), body,
                           merge);
    rewriter.eraseOp(op);
  }
  return success();
}

namespace {
struct ConvertWarpSpecializeToLLVM
    : public mlir::triton::impl::ConvertWarpSpecializeToLLVMBase<
          ConvertWarpSpecializeToLLVM> {
  void runOnOperation() override {
    ModuleOp mod = getOperation();
    if (failed(lowerWarpPredicates(mod)))
      return signalPassFailure();

    // FIXME: Assume warp specialization only happens on Blackwell.
    NVIDIA::TargetInfo targetInfo(/*computeCapability=*/100, /*ptxVersion=*/87);

    // Convert types and cleanup unrealized conversions.
    mlir::LowerToLLVMOptions option(&getContext());
    option.overrideIndexBitwidth(32);
    TritonGPUToLLVMTypeConverter typeConverter(&getContext(), option,
                                               targetInfo);
    mod.walk([&](Operation *op) {
      if (isa<WarpSpecializeOp, WarpSpecializePartitionsOp, WarpYieldOp>(op))
        convertOpTypes(op, typeConverter);
    });
    OpPassManager pm;
    pm.addPass(createReconcileUnrealizedCastsPass());
    if (failed(runPipeline(pm, mod)))
      return signalPassFailure();

    unsigned threadsPerWarp = TritonGPUDialect::getThreadsPerWarp(mod);
    SmallVector<int32_t> partitionBarrierIds =
        nvidia_gpu::getWarpSpecializeBarrierIds(mod);
    if (partitionBarrierIds.empty()) {
      unsigned maxPartitions = 0;
      mod.walk([&](WarpSpecializeOp op) {
        maxPartitions =
            std::max<unsigned>(maxPartitions, op.getTotalPartitionReplicas());
      });
      if (nvidia_gpu::kFirstPartitionBarrierId + maxPartitions - 1 >
          nvidia_gpu::kLastNamedBarrierId) {
        mod.emitError("not enough named barriers for warp-specialize "
                      "partitions");
        return signalPassFailure();
      }
      for (unsigned i = 0; i < maxPartitions; ++i)
        partitionBarrierIds.push_back(nvidia_gpu::kFirstPartitionBarrierId + i);
    }
    NVIDIAWarpSpecializeBarrierHelper barrierHelper(threadsPerWarp,
                                                    partitionBarrierIds);
    if (failed(lowerWarpSpecializeBarriers(mod, barrierHelper)))
      return signalPassFailure();

    SmallVector<LLVM::LLVMFuncOp> kernels;
    for (auto func : mod.getOps<LLVM::LLVMFuncOp>()) {
      if (func.getLinkage() == LLVM::Linkage::External)
        kernels.push_back(func);
    }
    for (LLVM::LLVMFuncOp kernel : kernels)
      if (failed(lowerWarpSpecialize(kernel, targetInfo)))
        return signalPassFailure();
  }
};
} // namespace
