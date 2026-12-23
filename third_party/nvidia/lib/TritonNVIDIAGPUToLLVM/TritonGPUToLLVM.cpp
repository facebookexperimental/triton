#include "Dialect/NVGPU/IR/Dialect.h"
#include "PatternTritonGPUOpToLLVM.h"
#include "TritonNVIDIAGPUToLLVM/Passes.h"
#include "mlir/Conversion/ArithToLLVM/ArithToLLVM.h"
#include "mlir/Conversion/ControlFlowToLLVM/ControlFlowToLLVM.h"
#include "mlir/Conversion/GPUToNVVM/GPUToNVVMPass.h"
#include "mlir/Conversion/MathToLLVM/MathToLLVM.h"
#include "mlir/Conversion/UBToLLVM/UBToLLVM.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Arith/Transforms/Passes.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlow.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/LLVMIR/NVVMDialect.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "mlir/Transforms/Passes.h"
#include "tlx/dialect/include/IR/Dialect.h"
#include "triton/Analysis/Allocation.h"
#include "triton/Analysis/AxisInfo.h"
#include "triton/Analysis/Membar.h"
#include "triton/Conversion/TritonGPUToLLVM/AllocateSharedMemoryUtility.h"
#include "triton/Conversion/TritonGPUToLLVM/Passes.h"
#include "triton/Conversion/TritonGPUToLLVM/PatternTritonGPUOpToLLVM.h"
#include "triton/Conversion/TritonGPUToLLVM/TypeConverter.h"
#include "triton/Conversion/TritonGPUToLLVM/Utility.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonInstrument/IR/Dialect.h"
#include "triton/Dialect/TritonNvidiaGPU/IR/Dialect.h"
#include "triton/Dialect/TritonNvidiaGPU/IR/NamedBarrier.h"
#include "triton/Dialect/TritonNvidiaGPU/Transforms/ClusterBarrierInsertion.h"
#include "triton/Dialect/TritonNvidiaGPU/Transforms/ClusterBarrierMbarAllocator.h"
#include "triton/Dialect/TritonNvidiaGPU/Transforms/Passes.h"
#include "triton/Tools/Sys/GetEnv.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/IR/Value.h"

namespace ttng = mlir::triton::nvidia_gpu;

namespace mlir::triton {
#define GEN_PASS_DEF_CONVERTTRITONGPUTOLLVM
#include "TritonNVIDIAGPUToLLVM/Passes.h.inc"
} // namespace mlir::triton

using namespace mlir;
using namespace mlir::triton::NVIDIA;

namespace {

class NvidiaLLVMConversionTarget : public ConversionTarget {
public:
  explicit NvidiaLLVMConversionTarget(MLIRContext &ctx)
      : ConversionTarget(ctx) {
    // This base is shared by scoped partial conversions, so only list IR that
    // is valid throughout every phase of this pass.
    addLegalDialect<LLVM::LLVMDialect>();
    addLegalDialect<NVVM::NVVMDialect>();
    addLegalOp<ModuleOp, UnrealizedConversionCastOp>();
  }
};

class TritonLLVMConversionTarget : public NvidiaLLVMConversionTarget {
public:
  explicit TritonLLVMConversionTarget(MLIRContext &ctx)
      : NvidiaLLVMConversionTarget(ctx) {
    // CF is lowered after the axis-info-dependent patterns have finished.
    addLegalDialect<cf::ControlFlowDialect>();
    // The custom NVGPU dialect is LLVM-level IR lowered by a subsequent pass.
    addLegalDialect<triton::nvgpu::NVGPUDialect>();

    // Leave extension dialects (e.g., proton) unclassified so partial
    // conversion can preserve them for their own downstream lowering passes.
    addIllegalDialect<triton::TritonDialect, triton::gpu::TritonGPUDialect,
                      triton::nvidia_gpu::TritonNvidiaGPUDialect,
                      triton::instrument::TritonInstrumentDialect,
                      mlir::gpu::GPUDialect>();

    // Warp specialization and warp ID are lowered by subsequent passes.
    addLegalOp<triton::gpu::WarpIdOp, triton::gpu::WarpSpecializeOp,
               triton::gpu::WarpYieldOp,
               triton::gpu::WarpSpecializePartitionsOp,
               triton::gpu::WarpReturnOp>();
    // Predicated regions are lowered by ConvertWarpSpecializeToLLVM after
    // their bodies have been converted to LLVM.
    addLegalOp<triton::gpu::WarpPredicateOp, triton::gpu::PredicateYieldOp>();
    // TCGen5GlobalAllocOp survives until NVGPUToLLVM, despite its dialect
    // otherwise being illegal at this stage.
    addLegalOp<triton::nvidia_gpu::TCGen5GlobalAllocOp>();
    // Preserve scope ancestry until memory lowering has finished.
    addLegalOp<triton::gpu::ThreadScopeOp, triton::gpu::ThreadYieldOp>();
  }
};

// Memory lowering no longer needs scope ownership. Inline the CFG directly,
// forwarding yields through continuation block arguments.
void inlineThreadScopes(ModuleOp mod) {
  llvm::SmallVector<triton::gpu::ThreadScopeOp> scopes;
  mod.walk<WalkOrder::PostOrder>(
      [&](triton::gpu::ThreadScopeOp scope) { scopes.push_back(scope); });

  // Splitting blocks invalidates the walk's sibling iterators.
  IRRewriter rewriter(mod.getContext());
  for (auto scope : scopes) {
    Block *before = scope->getBlock();
    Block *after = rewriter.splitBlock(before, Block::iterator(scope));
    for (Type type : scope.getResultTypes())
      after->addArgument(type, scope.getLoc());

    for (Block &block : scope.getBody()) {
      if (auto yield =
              dyn_cast<triton::gpu::ThreadYieldOp>(block.getTerminator())) {
        rewriter.setInsertionPoint(yield);
        rewriter.replaceOpWithNewOp<cf::BranchOp>(yield, after,
                                                  yield.getValues());
      }
    }
    rewriter.mergeBlocks(&scope.getBody().front(), before);
    rewriter.inlineRegionBefore(scope.getBody(), after);
    rewriter.replaceOp(scope, after->getArguments());
  }
}

void createSharedMemoryGlobal(ModuleOp mod, LLVMTypeConverter &typeConverter) {
  OpBuilder builder(mod.getBodyRegion());
  Type elemTy = typeConverter.convertType(builder.getIntegerType(8));
  // A zero-sized array with external linkage represents dynamic shared memory.
  // Request 16-byte alignment because 4xi32 is the widest supported access.
  auto arrayTy = LLVM::LLVMArrayType::get(elemTy, 0);
  LLVM::GlobalOp::create(
      builder, mod.getLoc(), arrayTy, /*isConstant=*/false,
      LLVM::Linkage::External, "global_smem", /*value=*/Attribute(),
      /*alignment=*/16, static_cast<unsigned>(NVVM::NVVMMemorySpace::Shared));
}

void propagatePointerAlignment(ModuleOp mod) {
  Builder builder(mod.getContext());
  mod.walk([&](LLVM::LLVMFuncOp funcOp) {
    for (unsigned i = 0; i < funcOp.getNumArguments(); ++i) {
      // Only original Triton pointers carry this attribute, not descriptors.
      if (!funcOp.getArgAttr(i, "tt.pointee_type"))
        continue;
      auto attr = funcOp.getArgAttrOfType<IntegerAttr>(i, "tt.divisibility");
      if (!attr)
        continue;
      auto alignment = attr.getValue().getZExtValue();
      // AxisInfo gives poison pointer arguments a maximal divisor.
      if (alignment == 1 || alignment > llvm::Value::MaximumAlignment)
        continue;
      auto alignName = LLVM::LLVMDialect::getAlignAttrName();
      auto existing = funcOp.getArgAttrOfType<IntegerAttr>(i, alignName);
      if (!existing || existing.getValue().ult(alignment))
        funcOp.setArgAttr(i, alignName, builder.getI64IntegerAttr(alignment));
    }
  });
}

struct ConvertTritonGPUToLLVM
    : public triton::impl::ConvertTritonGPUToLLVMBase<ConvertTritonGPUToLLVM> {
  using ConvertTritonGPUToLLVMBase::ConvertTritonGPUToLLVMBase;

  ConvertTritonGPUToLLVM(int32_t computeCapability)
      : ConvertTritonGPUToLLVMBase({computeCapability}) {}
  ConvertTritonGPUToLLVM(int32_t computeCapability, int32_t ptxVersion)
      : ConvertTritonGPUToLLVMBase({computeCapability, ptxVersion}) {}
  ConvertTritonGPUToLLVM(int32_t computeCapability, int32_t ptxVersion,
                         bool enableTreeReduction)
      : ConvertTritonGPUToLLVMBase(
            {computeCapability, ptxVersion, enableTreeReduction}) {}

  void runOnOperation() override;

private:
  LogicalResult lowerFunctions(ModuleOp mod, LLVMTypeConverter &typeConverter,
                               TargetInfo &targetInfo);
  void populateConversionPatterns(LLVMTypeConverter &typeConverter,
                                  RewritePatternSet &patterns,
                                  ModuleAxisInfoAnalysis &axisInfoAnalysis,
                                  TargetInfo &targetInfo);
  LogicalResult lowerTritonGPUOps(ModuleOp mod,
                                  LLVMTypeConverter &typeConverter,
                                  TargetInfo &targetInfo);
  LogicalResult lowerControlFlow(ModuleOp mod,
                                 LLVMTypeConverter &typeConverter);
  void finalizeModule(ModuleOp mod);

  static bool isMovableInitDependency(Operation *op) {
    if (auto alloc = dyn_cast<triton::gpu::LocalAllocOp>(op))
      return !alloc.getSrc();
    return op->getNumRegions() == 0 && isPure(op);
  }

  static bool isEntryInitPrologueOp(Operation *op) {
    if (isa<ttng::InitBarrierOp, ttng::TCGen5GlobalAllocOp>(op))
      return true;
    if (auto alloc = dyn_cast<ttng::TMEMAllocOp>(op))
      return !alloc.getSrc();
    return isMovableInitDependency(op);
  }

  LogicalResult validateExplicitEntryBarInit(ttng::InitBarrierOp init) {
    Block *entry = init->getBlock();
    SetVector<Operation *> dependencies;
    SmallVector<Value> worklist(init->getOperands());
    while (!worklist.empty()) {
      Value value = worklist.pop_back_val();
      if (auto arg = dyn_cast<BlockArgument>(value)) {
        if (arg.getOwner() != entry)
          return init.emitOpError("explicit cluster initialization has a "
                                  "non-entry dependency");
        continue;
      }
      Operation *def = value.getDefiningOp();
      if (!dependencies.insert(def))
        continue;
      if (def->getBlock() != entry || !isMovableInitDependency(def))
        return init.emitOpError("explicit cluster initialization cannot safely "
                                "hoist an effectful or non-entry dependency");
      llvm::append_range(worklist, def->getOperands());
    }
    for (Operation &op : *entry) {
      if (&op == init.getOperation())
        break;
      if (!isEntryInitPrologueOp(&op))
        return init.emitOpError(
            "explicit cluster initialization must precede "
            "effectful execution; later-phase initialization "
            "is unsupported");
      if (auto previous = dyn_cast<ttng::InitBarrierOp>(op);
          previous && previous.getAlloc() == init.getAlloc())
        return init.emitOpError("explicit cluster barrier reinitialization "
                                "is unsupported");
    }
    return success();
  }

  // Push entry-block mbarrier init ops early enough to preserve the
  // mbarrier-init -> cluster-sync -> TMEM-alloc sequence. Barrier init ops in
  // WS partition bodies are local pipeline barriers; they do not participate in
  // this kernel-entry cluster synchronization point.
  LogicalResult ensureEarlyEntryBarInit(ModuleOp &mod,
                                        SetVector<Operation *> &barInitOps,
                                        bool validateMotion) {
    FunctionOpInterface funcOp = nullptr;
    mod.walk([&](FunctionOpInterface op) {
      if (triton::isKernel(op) && !op.isExternal()) {
        funcOp = op;
        return WalkResult::interrupt();
      }
      return WalkResult::advance();
    });
    assert(funcOp && "Expecting to find a kernel func but got none.");
    Block *entryBlock = &funcOp.getFunctionBody().front();

    // Move all mbar init ops (and their deps) to the beginning of the block
    SetVector<Operation *> opsToMove;
    SmallVector<Operation *> worklist(barInitOps.begin(), barInitOps.end());
    while (!worklist.empty()) {
      auto *op = worklist.pop_back_val();
      if (!opsToMove.insert(op))
        continue;
      for (Value operand : op->getOperands()) {
        if (auto *defOp = operand.getDefiningOp()) {
          if (validateMotion && (defOp->getBlock() != entryBlock ||
                                 !isMovableInitDependency(defOp)))
            return op->emitOpError("cluster initialization cannot safely hoist "
                                   "an effectful or non-entry dependency");
          if (defOp->getBlock() == entryBlock)
            worklist.push_back(defOp);
        }
      }
    }
    SmallVector<Operation *> opsInBlockOrder;
    for (auto &op : *entryBlock) {
      if (opsToMove.contains(&op))
        opsInBlockOrder.push_back(&op);
    }
    Operation *insertPt = nullptr;
    for (auto *op : opsInBlockOrder) {
      if (!insertPt)
        op->moveBefore(entryBlock, entryBlock->begin());
      else
        op->moveAfter(insertPt);
      insertPt = op;
    }

    // Check the block again to make sure all entry-block mbar init ops are
    // earlier than the first entry-block TMEM allocation op.
    Operation *firstTMEMAlloc = nullptr;
    for (auto &op : *entryBlock) {
      if (isa<ttng::TCGen5GlobalAllocOp, ttng::TMEMAllocOp>(&op)) {
        firstTMEMAlloc = &op;
        break;
      }
    }
    if (firstTMEMAlloc) {
      for (auto *op : barInitOps) {
        if (!op->isBeforeInBlock(firstTMEMAlloc)) {
          op->emitError() << "Barrier init is not before TMEM allocation. "
                             "Cannot insert cluster sync between them.";
          return failure();
        }
      }
    }

    return success();
  }

  // Return the operand or result Value of a given op if the Value is used for
  // cross CTA mbarrier arrival. This function assumes the kernel has cluster
  // size larger than 1.
  std::optional<SetVector<Value>> getRemoteBarrier(Operation *op) {
    if (auto mapaOp = llvm::dyn_cast<ttng::MapToRemoteBufferOp>(op)) {
      // plain cross CTA mbarrier arrive and cross CTA DSMEM store/copy need
      // mapa to map mbarrier addr explicitly
      llvm::SetVector<Value> bars;
      bars.insert(mapaOp.getResult());
      return bars;
    } else if (auto remoteStore =
                   llvm::dyn_cast<triton::gpu::AsyncRemoteShmemStoreOp>(op)) {
      // st.async / red.async into a peer CTA complete bytes on the peer's
      // mbarrier, which the lowering maps from the local barrier operand.
      llvm::SetVector<Value> bars;
      bars.insert(remoteStore.getBarrier());
      return bars;
    } else if (auto remoteCopy =
                   llvm::dyn_cast<triton::gpu::AsyncRemoteShmemCopyOp>(op)) {
      // cp.async.bulk into a peer CTA likewise completes on its mbarrier.
      llvm::SetVector<Value> bars;
      bars.insert(remoteCopy.getBarrier());
      return bars;
    } else if (auto tmaLoadOp =
                   llvm::dyn_cast<ttng::AsyncTMACopyGlobalToLocalOp>(op)) {
      // If it's a TMA load with multicast, the mbar signal is multicasted too
      if (tmaLoadOp.getMulticastTargets()) {
        llvm::SetVector<Value> bars;
        bars.insert(tmaLoadOp.getBarrier());
        return bars;
      }
    } else if (auto asyncCLCTryCancelOp =
                   llvm::dyn_cast<ttng::AsyncCLCTryCancelOp>(op)) {
      // If it's AsyncCLCTryCancelOp, the signal will be broadcasted to other
      // CTAs only when .multicast::cluster::all is specified, which is true now
      // no matter what cluster size is. Since we're assuming cluster size > 1,
      // we should consider the barrier here as remote barrier.
      llvm::SetVector<Value> bars;
      bars.insert(asyncCLCTryCancelOp.getMbarAlloc());
      return bars;
    } else if (auto clcTryCancelOp = llvm::dyn_cast<ttng::CLCTryCancelOp>(op)) {
      // The core Triton CLC scheduler also multicasts its response and
      // completion signal when an explicit physical cluster is configured.
      // All CTAs must finish initializing their local completion barriers
      // before the lead CTA can issue the request.
      llvm::SetVector<Value> bars;
      bars.insert(clcTryCancelOp.getMbarrier());
      return bars;
    } else if (auto tcgen5CommitOp = llvm::dyn_cast<ttng::TCGen5CommitOp>(op)) {
      // As of now, there're only three sources to have a tcgen05.commit
      // instruction:
      // 1. Front end supplied a TCGen5CommitOp directly
      // 2. When lowering gen5 TMEMCopy to llvm, compiler inserts inline ptx
      // 3. When lowering gen5 MMA to llvm, compiler inserts inline ptx
      // And the eventual tcgen05.commit has .multicast::cluster to broadcast
      // mbar signals to multiple CTAs only under 2cta mode.
      // https://github.com/facebookexperimental/triton/blob/70d488dc45ca7e75432b0352cb9dd07b602a82cf/third_party/nvidia/lib/TritonNVIDIAGPUToLLVM/DotOpToLLVM/MMAv5.cpp#L327
      // Although it's valid
      // to have .multicast::cluster for 1cta mode too, there's currently no
      // support for it.

      // Cases 1 and 2 will read module attribute for 2cta mode, case 3 will
      // read module attr or op arg for 2cta mode, which are equivalent since
      // all tcgen05 ops have to be consistent with module attr on this.

      // Case 1: explicit TCGen5CommitOp from front end or earlier passes
      if (!tcgen5CommitOp.getDescs().empty()) {
        llvm::SetVector<Value> bars;
        bars.insert(tcgen5CommitOp.getBarrier());
        return bars;
      }
    } else if (llvm::isa<ttng::MMAv5OpInterface>(op)) {
      // case 3 for gen5 commit: a commit inline ptx will be generated for each
      // barrier on the gen5 MMA op. If the mod is in 2cta mode, the commit op
      // can multicast bar signals.
      if (tlx::tlxEnablePairedMMA(op)) {
        llvm::SetVector<Value> bars;
        // TODO: move getBarriers() into MMAv5OpInterface to simplify this
        if (auto mma = llvm::dyn_cast<ttng::TCGen5MMAOp>(op)) {
          for (auto bar : mma.getBarriers()) {
            bars.insert(bar);
          }
        } else {
          // "assert" it's a scaled MMA op so that we crash explicitly if new
          // MMAv5OpInterface is added
          auto scaledMMA = llvm::cast<ttng::TCGen5MMAScaledOp>(op);
          for (auto bar : scaledMMA.getBarriers()) {
            bars.insert(bar);
          }
        }
        return bars;
      }
    }

    return std::nullopt;
  }

  // If the kernel is clustered, insert cluster sync properly to
  // bootstrap remote bars or tmem
  LogicalResult maybeInsertClusterSync(ModuleOp &mod,
                                       SetVector<Operation *> &coveredInitOps) {
    SetVector<Operation *> explicitInitOps;
    LogicalResult status = success();
    mod.walk([&](ttng::InitBarrierOp init) {
      if (!init.getBCluster())
        return;
      explicitInitOps.insert(init);
      auto func = init->getParentOfType<triton::FuncOp>();
      if (computeCapability < 90) {
        init.emitOpError(
            "explicit cluster initialization requires NVIDIA SM90+");
        status = failure();
      } else if (!func || !triton::isKernel(func) ||
                 init->getBlock() != &func.front()) {
        init.emitOpError(
            "explicit cluster initialization requires unconditional "
            "kernel-entry placement after inlining");
        status = failure();
      } else if (failed(validateExplicitEntryBarInit(init))) {
        status = failure();
      }
    });
    if (failed(status))
      return failure();
    if (triton::gpu::lookupPhysicalNumCTAs(mod) <= 1) {
      return success();
    }

    // Explicit cluster scope owns the bootstrap independently of consumers.
    // Only default-scope kernels need the legacy consumer-based inference.
    if (explicitInitOps.empty()) {
      bool hasRemoteBar = false;
      bool hasMulticastArrive = false;
      mod.walk([&](Operation *op) {
        if (auto arrive = dyn_cast<ttng::ArriveBarrierOp>(op);
            arrive && arrive.isMulticast()) {
          hasMulticastArrive = true;
          return WalkResult::interrupt();
        }
        if (getRemoteBarrier(op).has_value()) {
          hasRemoteBar = true;
          return WalkResult::interrupt();
        }
        return WalkResult::advance();
      });
      if (!hasRemoteBar && !hasMulticastArrive && !tlx::tlxEnablePairedMMA(mod))
        return success();
    }

    // Find the kernel entry block and collect entry-block barrier inits.
    // Only entry-block barriers need the cluster fence+sync for cross-CTA
    // visibility. Barriers inside WS partition bodies are local pipeline
    // barriers that don't participate in cross-CTA communication.
    // Legacy lowering tests can already contain LLVM kernels.
    FunctionOpInterface funcOp = nullptr;
    mod.walk([&](FunctionOpInterface op) {
      if (triton::isKernel(op) && !op.isExternal()) {
        funcOp = op;
        return WalkResult::interrupt();
      }
      return WalkResult::advance();
    });
    assert(funcOp && "Expecting to find a kernel func.");
    Block *entryBlock = &funcOp.getFunctionBody().front();

    SetVector<Operation *> entryBarInitOps;
    for (auto &op : *entryBlock) {
      // Do not pull later local initialization into an explicit bootstrap.
      // Legacy callers retain their existing entry-block selection behavior.
      if (!explicitInitOps.empty() && !isEntryInitPrologueOp(&op))
        break;
      if (isa<ttng::InitBarrierOp>(op))
        entryBarInitOps.insert(&op);
    }

    for (Operation *init : explicitInitOps) {
      if (!entryBarInitOps.contains(init))
        return init->emitOpError("explicit cluster initialization requires the "
                                 "designated kernel-entry bootstrap owner");
    }
    if (entryBarInitOps.empty())
      return success();

    if (failed(ensureEarlyEntryBarInit(mod, entryBarInitOps,
                                       !explicitInitOps.empty())))
      return failure();

    ttng::InitBarrierOp lastBarInitOp;
    for (auto it = entryBlock->rbegin(), e = entryBlock->rend(); it != e;
         ++it) {
      if (entryBarInitOps.contains(&*it)) {
        lastBarInitOp = cast<ttng::InitBarrierOp>(*it);
        break;
      }
    }

    OpBuilder builder(lastBarInitOp);
    builder.setInsertionPointAfter(lastBarInitOp);
    // need to insert fence to make mbar init visible to cluster
    auto fence = ttng::FenceMBarrierInitReleaseClusterOp::create(
        builder, lastBarInitOp.getLoc());
    tlx::setClusterSyncBootstrap(fence);
    // need to insert cluster arrive and wait to prevent CTA_X from arriving
    // CTA_Y's bar before CTA_Y inits it, as shown in ptx doc examples:
    // https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-mbarrier-test-wait-try-wait
    auto arrive = ttng::ClusterArriveOp::create(builder, lastBarInitOp.getLoc(),
                                                /*relaxed=*/true);
    auto wait = ttng::ClusterWaitOp::create(builder, lastBarInitOp.getLoc());
    tlx::setClusterSyncBootstrap(arrive);
    tlx::setClusterSyncBootstrap(wait);
    coveredInitOps.insert(entryBarInitOps.begin(), entryBarInitOps.end());
    // mark mod attr so that WS lowering is aware of this cluster sync point
    tlx::setClusterSyncKernelInitOnMod(mod, true);
    return success();
  }
};

// A predicated region on NVIDIA supports what the FA correction rescale
// needs: register math and tensor memory loads and stores through views. Each
// warp runs the whole body or skips it, and every one of these operations is
// executed and completed by the warp itself, so warps that skip the body
// cannot change its result. Anything else, such as a store deduplicated to one
// representative thread, an MMA or TMA issued once for the CTA, or a call,
// could. A per-thread mbarrier arrive would not, but the rescale does not need
// one, and membar puts a CTA barrier before one that follows a memory access.
static bool isAllowedInPredicatedRegion(Operation *op) {
  if (isa<arith::ArithDialect, math::MathDialect>(op->getDialect()))
    return true;
  return isa<triton::ElementwiseInlineAsmOp, triton::SplatOp,
             triton::ExpandDimsOp, triton::BroadcastOp,
             triton::gpu::ConvertLayoutOp, triton::gpu::MemDescIndexOp,
             triton::gpu::MemDescSubsliceOp, ttng::TMEMSubSliceOp,
             ttng::TMEMLoadOp, ttng::TMEMStoreOp, ttng::TMEMWaitOp,
             triton::gpu::PredicateYieldOp>(op);
}

static LogicalResult validateWarpPredicates(ModuleOp mod) {
  WalkResult result = mod.walk([&](triton::gpu::WarpPredicateOp predicateOp) {
    // A scalar predicate that every lane of a warp agrees on, such as
    // tlx.warp_any, keeps warp-collective instructions (tcgen05.ld/st/wait,
    // shuffles) well defined.
    if (!predicateOp.getPredicate().getType().isInteger(1) ||
        !predicateOp.getWaveUniform().value_or(false)) {
      predicateOp.emitError("per-lane and non-wave-uniform predicates are not "
                            "yet supported in predicated regions on NVIDIA");
      return WalkResult::interrupt();
    }
    if (!predicateOp.getInits().empty()) {
      predicateOp.emitError(
          "carried values are not yet supported in predicated regions on "
          "NVIDIA");
      return WalkResult::interrupt();
    }
    WalkResult unsupported = predicateOp.getRegion().walk([&](Operation *op) {
      if (isAllowedInPredicatedRegion(op))
        return WalkResult::advance();
      predicateOp.emitError("operation ")
          << op->getName()
          << " is not yet supported in predicated regions on NVIDIA";
      return WalkResult::interrupt();
    });
    return unsupported.wasInterrupted() ? WalkResult::interrupt()
                                        : WalkResult::advance();
  });
  return failure(result.wasInterrupted());
}

// PTX requires mbarrier.inval before a barrier's shared memory is used for
// another purpose (PTX ISA, "mbarrier.inval"). A kernel does not reuse its
// shared memory after returning, so invalidating right before the return is
// unnecessary; warp-specialized kernels otherwise end with one thread
// invalidating every barrier serially. Kernels using programmatic dependent
// launch keep their invals, since a dependent grid can start before they exit.
static void eraseKernelExitMBarrierInvals(ModuleOp mod) {
  bool usesGridDependency =
      mod.walk([](Operation *op) {
           return isa<triton::GridDependencyWaitOp,
                      triton::GridDependencyLaunchDependentsOp>(op)
                      ? WalkResult::interrupt()
                      : WalkResult::advance();
         })
          .wasInterrupted();
  if (usesGridDependency)
    return;
  mod.walk([](triton::ReturnOp ret) {
    auto func = dyn_cast<triton::FuncOp>(ret->getParentOp());
    if (!func || !triton::isKernel(func))
      return;
    for (Operation *op = ret->getPrevNode(); op;) {
      Operation *prev = op->getPrevNode();
      if (isa<ttng::InvalBarrierOp>(op)) {
        op->erase();
      } else if (!(isPure(op) && op->getNumRegions() == 0) &&
                 !isa<triton::gpu::LocalDeallocOp, ttng::TMAStoreWaitOp>(op)) {
        break;
      }
      op = prev;
    }
  });
}

void ConvertTritonGPUToLLVM::runOnOperation() {
  MLIRContext *context = &getContext();
  ModuleOp mod = getOperation();
  eraseKernelExitMBarrierInvals(mod);
  triton::encodeSharedMemoryBreakdown(mod);
  TargetInfo targetInfo(computeCapability, ptxVersion);

  mlir::LowerToLLVMOptions option(context);
  option.overrideIndexBitwidth(32);
  TritonGPUToLLVMTypeConverter typeConverter(context, option, targetInfo);

  if (triton::tools::isNpotAllowed()) {
    auto hasNpotType = [](Type type) {
      ArrayRef<int64_t> shape;
      if (auto tensor = dyn_cast<RankedTensorType>(type))
        shape = tensor.getShape();
      else if (auto memDesc = dyn_cast<triton::gpu::MemDescType>(type)) {
        auto layout =
            dyn_cast<triton::gpu::LayoutEncodingTrait>(memDesc.getEncoding());
        // A rank-one layout can count barriers, not tile elements.
        if (!layout || layout.getRank() < 2)
          return false;
        shape = triton::gpu::dropPipeliningDim(memDesc.getShape(), layout);
      }
      return llvm::any_of(
          shape, [](int64_t d) { return d > 0 && !llvm::isPowerOf2_64(d); });
    };
    WalkResult npot = mod.walk([&](Operation *op) {
      return llvm::any_of(op->getResultTypes(), hasNpotType)
                 ? WalkResult::interrupt()
                 : WalkResult::advance();
    });
    if (npot.wasInterrupted())
      mod->setAttr("ttg.has_npot_shape", BoolAttr::get(context, true));
  }

  if (failed(validateWarpPredicates(mod)) ||
      failed(lowerFunctions(mod, typeConverter, targetInfo))) {
    signalPassFailure();
    return;
  }

  // The shared-memory global must exist before call and return conversion so
  // those patterns can resolve each function's shared-memory base address.
  createSharedMemoryGlobal(mod, typeConverter);

  // CF was kept while ModuleAxisInfoAnalysis was in use.
  // Lower it after all axis-info-dependent patterns have finished.
  if (failed(lowerTritonGPUOps(mod, typeConverter, targetInfo)) ||
      failed(lowerControlFlow(mod, typeConverter))) {
    signalPassFailure();
    return;
  }

  finalizeModule(mod);

  // Fold temporary aggregate packing before the pass-boundary verifier walks
  // these large struct types. The normal verifier still checks the cleaned IR.
  RewritePatternSet patterns(mod.getContext());
  LLVM::InsertValueOp::getCanonicalizationPatterns(patterns, mod.getContext());
  (void)applyPatternsGreedily(
      mod, std::move(patterns),
      GreedyRewriteConfig().setUseTopDownTraversal(true));
}

LogicalResult ConvertTritonGPUToLLVM::lowerFunctions(
    ModuleOp mod, LLVMTypeConverter &typeConverter, TargetInfo &targetInfo) {
  NvidiaLLVMConversionTarget target(*mod.getContext());
  target.addIllegalOp<triton::FuncOp>();
  RewritePatternSet patterns(mod.getContext());
  mlir::triton::populateFuncOpConversionPattern(
      typeConverter, patterns, targetInfo, patternBenefitDefault);
  return applyPartialConversion(mod, target, std::move(patterns));
}

void ConvertTritonGPUToLLVM::populateConversionPatterns(
    LLVMTypeConverter &typeConverter, RewritePatternSet &patterns,
    ModuleAxisInfoAnalysis &axisInfoAnalysis, TargetInfo &targetInfo) {
  const int benefit = patternBenefitPrioritizeOverLLVMConversions;
  mlir::triton::NVIDIA::populateConvertLayoutOpToLLVMPatterns(
      typeConverter, targetInfo, patterns, benefit);
  mlir::triton::NVIDIA::populateTensorMemorySubviewOpToLLVMPattern(
      typeConverter, patterns, patternBenefitNvidiaTensorCoreSubviewPattern);
  mlir::triton::NVIDIA::populateTMAToLLVMPatterns(
      typeConverter, targetInfo, axisInfoAnalysis, patterns, benefit);
  populateDotOpToLLVMPatterns(typeConverter, patterns, computeCapability,
                              benefit);
  populateElementwiseOpToLLVMPatterns(typeConverter, patterns, axisInfoAnalysis,
                                      computeCapability, targetInfo, benefit);
  populateClampFOpToLLVMPattern(typeConverter, patterns, axisInfoAnalysis,
                                computeCapability,
                                patternBenefitClampOptimizedPattern);
  populateLoadStoreOpToLLVMPatterns(typeConverter, targetInfo,
                                    computeCapability, patterns,
                                    axisInfoAnalysis, benefit);
  mlir::triton::populateReduceOpToLLVMPatternsWithOptions(
      typeConverter, patterns, targetInfo, benefit, enableTreeReduction);
  mlir::triton::populateScanOpToLLVMPatterns(typeConverter, patterns,
                                             targetInfo, benefit);
  mlir::triton::populateGatherOpToLLVMPatterns(typeConverter, patterns,
                                               targetInfo, benefit);
  populateBarrierOpToLLVMPatterns(typeConverter, patterns, benefit, targetInfo);
  populateClusterOpsToLLVMPatterns(typeConverter, patterns, benefit,
                                   targetInfo);
  mlir::triton::populateHistogramOpToLLVMPatterns(typeConverter, patterns,
                                                  targetInfo, benefit);
  mlir::triton::populatePrintOpToLLVMPattern(typeConverter, patterns,
                                             targetInfo, benefit);
  mlir::triton::populateControlFlowOpToLLVMPattern(typeConverter, patterns,
                                                   targetInfo, benefit);
  mlir::triton::NVIDIA::populateSPMDOpToLLVMPattern(typeConverter, patterns,
                                                    benefit);
  mlir::triton::populateSPMDOpToLLVMPattern(typeConverter, patterns, targetInfo,
                                            benefit);
  // TODO(thomas): this should probably be done in a separate step to not
  // interfere with our own lowering of arith ops. Add arith/math's patterns
  // to help convert scalar expression to LLVM.
  mlir::arith::populateCeilFloorDivExpandOpsPatterns(patterns);
  mlir::arith::populateArithToLLVMConversionPatterns(typeConverter, patterns);
  mlir::populateMathToLLVMConversionPatterns(typeConverter, patterns);
  mlir::populateGpuToNVVMConversionPatterns(typeConverter, patterns);
  mlir::ub::populateUBToLLVMConversionPatterns(typeConverter, patterns);
  mlir::triton::populateViewOpToLLVMPatterns(typeConverter, patterns,
                                             targetInfo, benefit);
  mlir::triton::populateAssertOpToLLVMPattern(typeConverter, patterns,
                                              targetInfo, benefit);
  mlir::triton::NVIDIA::populateMemoryOpToLLVMPatterns(
      typeConverter, targetInfo, patterns, axisInfoAnalysis, benefit);
  mlir::triton::NVIDIA::populateTensorMemoryOpToLLVMPattern(typeConverter,
                                                            patterns, benefit);
  mlir::triton::populateMakeRangeOpToLLVMPattern(typeConverter, targetInfo,
                                                 patterns, benefit);
  mlir::triton::NVIDIA::populateTCGen5MMAOpToLLVMPattern(
      typeConverter, patterns, benefit, targetInfo);
  mlir::triton::NVIDIA::populateFp4ToFpToLLVMPatterns(typeConverter, patterns,
                                                      targetInfo, benefit);
  mlir::triton::populateInstrumentationToLLVMPatterns(typeConverter, patterns,
                                                      targetInfo);
  mlir::triton::populateFpSanToLLVMPatterns(typeConverter, patterns);
  mlir::triton::populateGSanToLLVMPatterns(typeConverter, patterns,
                                           axisInfoAnalysis, targetInfo);
}

LogicalResult ConvertTritonGPUToLLVM::lowerTritonGPUOps(
    ModuleOp mod, LLVMTypeConverter &typeConverter, TargetInfo &targetInfo) {
  ModuleAxisInfoAnalysis axisInfoAnalysis(mod);
  // Infer all call sites before turning divisibility into an LLVM contract.
  propagatePointerAlignment(mod);
  RewritePatternSet patterns(mod.getContext());
  populateConversionPatterns(typeConverter, patterns, axisInfoAnalysis,
                             targetInfo);
  TritonLLVMConversionTarget target(*mod.getContext());
  return applyPartialConversion(mod, target, std::move(patterns));
}

LogicalResult
ConvertTritonGPUToLLVM::lowerControlFlow(ModuleOp mod,
                                         LLVMTypeConverter &typeConverter) {
  inlineThreadScopes(mod);
  MLIRContext *context = mod.getContext();
  NvidiaLLVMConversionTarget target(*context);
  target.addIllegalDialect<cf::ControlFlowDialect>();
  RewritePatternSet patterns(context);
  mlir::cf::populateControlFlowToLLVMConversionPatterns(typeConverter,
                                                        patterns);
  return applyPartialConversion(mod, target, std::move(patterns));
}

void ConvertTritonGPUToLLVM::finalizeModule(ModuleOp mod) {
  // Fold CTAId when there is only one CTA, under either cluster model.
  if (triton::gpu::lookupPhysicalNumCTAs(mod) == 1) {
    mod.walk([](triton::nvgpu::ClusterCTAIdOp id) {
      OpBuilder builder(id);
      Value zero = LLVM::createConstantI32(id->getLoc(), builder, 0);
      id.replaceAllUsesWith(zero);
    });
  }

  // elect.sync with membermask=-1 returns the same predicate in a convergence
  // region, but CSE will not deduplicate it because it has side effects.
  mod.walk([](Block *block) {
    NVVM::ElectSyncOp first = nullptr;
    for (auto &op : llvm::make_early_inc_range(*block)) {
      if (auto elect = dyn_cast<NVVM::ElectSyncOp>(&op)) {
        if (!first)
          first = elect;
        else {
          elect.replaceAllUsesWith(first.getResult());
          elect.erase();
        }
      }
    }
  });

  fixUpLoopAnnotation(mod);
  // Ensure warp-group code is isolated from above.
  makeAllWarpGroupsIsolatedFromAbove(mod);
}

} // anonymous namespace

namespace mlir::triton {

std::unique_ptr<OperationPass<ModuleOp>> createConvertTritonGPUToLLVMPass() {
  return std::make_unique<ConvertTritonGPUToLLVM>();
}
std::unique_ptr<OperationPass<ModuleOp>>
createConvertTritonGPUToLLVMPass(int32_t computeCapability) {
  return std::make_unique<ConvertTritonGPUToLLVM>(computeCapability);
}
std::unique_ptr<OperationPass<ModuleOp>>
createConvertTritonGPUToLLVMPass(int32_t computeCapability,
                                 int32_t ptxVersion) {
  return std::make_unique<ConvertTritonGPUToLLVM>(computeCapability,
                                                  ptxVersion);
}

std::unique_ptr<OperationPass<ModuleOp>>
createConvertTritonGPUToLLVMPass(int32_t computeCapability, int32_t ptxVersion,
                                 bool enableTreeReduction) {
  return std::make_unique<ConvertTritonGPUToLLVM>(computeCapability, ptxVersion,
                                                  enableTreeReduction);
}

} // namespace mlir::triton
