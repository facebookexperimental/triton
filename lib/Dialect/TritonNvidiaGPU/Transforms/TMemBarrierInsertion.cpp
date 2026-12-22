#include "triton/Analysis/Allocation.h"
#include "triton/Analysis/Membar.h"
#include "triton/Analysis/Utility.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonNvidiaGPU/IR/Dialect.h"
#include "triton/Dialect/TritonNvidiaGPU/IR/TensorMemoryUtils.h"
#include "triton/Dialect/TritonNvidiaGPU/Transforms/MBarrierUtilities.h"
#include "triton/Dialect/TritonNvidiaGPU/Transforms/Passes.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Interfaces/ControlFlowInterfaces.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"

#include <limits>
#include <memory>
#include <optional>
#include <utility>

namespace mlir {
namespace triton {
namespace nvidia_gpu {

#define GEN_PASS_DEF_TRITONNVIDIAGPUTMEMBARRIERINSERTIONPASS
#include "triton/Dialect/TritonNvidiaGPU/Transforms/Passes.h.inc"

namespace {

// TMEM loads and stores require completion through tmem_wait.
static bool needsTMemWait(Operation *op) {
  if (isa<TMEMLoadOp, TMEMStoreOp>(op))
    return true;
  auto alloc = dyn_cast<TMEMAllocOp>(op);
  return alloc && alloc.getSrc();
}

// tcgen05.wait::{ld,st} only completes the executing thread's own
// tcgen05.ld/st, so it orders a hazard only when every word accessed by both
// operations is accessed by the same single thread at both endpoints. Any other
// hazard also needs the threads to synchronize, even two threads of one warp.
// TODO: A hazard that stays within one warp but crosses threads only needs that
// warp to synchronize. Consider bar.warp.sync instead of a CTA barrier.
class TMemThreadOwnership {
public:
  explicit TMemThreadOwnership(BufferRegionAnalysis &regions)
      : regions(regions) {}

  bool isSameThread(Operation *lhsOp, Operation *rhsOp,
                    Allocation *allocation) {
    // Function summaries and different WS regions may have different issuers.
    if (getIssuerRegion(lhsOp) != getIssuerRegion(rhsOp) ||
        lhsOp->getParentOfType<FunctionOpInterface>() !=
            allocation->getOperation())
      return false;
    auto [it, inserted] = sameThreads.try_emplace({lhsOp, rhsOp}, false);
    if (!inserted)
      return it->second;
    const Info *lhs = getInfo(lhsOp);
    const Info *rhs = getInfo(rhsOp);
    if (!lhs || !rhs)
      return false;
    for (const auto &a : lhs->footprint->regionInfo.views)
      for (const auto &b : rhs->footprint->regionInfo.views) {
        assert(a.allocationFrame && a.allocationFrame == b.allocationFrame &&
               "TMEM allocations share a module frame");
        assert(!a.affineCTAOffset && !b.affineCTAOffset &&
               "TMEM views do not shift CTA coordinates");
        if (a.region.baseOffset == b.region.baseOffset &&
            lhs->threads == rhs->threads &&
            lhs->npotThreads == rhs->npotThreads)
          continue;
        for (const auto &[cta, addresses] : a.region.ctaAddresses)
          for (const auto &[otherCTA, otherAddresses] : b.region.ctaAddresses) {
            if (cta != otherCTA)
              continue;
            auto overlap = addresses.intersection(otherAddresses);
            // Descriptor offsets use integer addition, not layout XOR.
            for (uint32_t address : overlap) {
              if (lhs->getThread(address - a.region.baseOffset) !=
                  rhs->getThread(address - b.region.baseOffset))
                return false;
            }
          }
      }
    return it->second = true;
  }

private:
  // The region whose threads issue `op`. A predicated region's body runs on
  // threads of the region that contains it, which access the same words there.
  static Region *getIssuerRegion(Operation *op) {
    Region *region = op->getParentRegion();
    while (isa<gpu::WarpPredicateOp>(region->getParentOp()))
      region = region->getParentOp()->getParentRegion();
    return region;
  }

  struct Info {
    // (row, word column) -> (lane, warp).
    LinearLayout threads;
    const BufferRegionFootprint *footprint;
    // An NPOT access's chunked plan has no single linear layout, so it keeps
    // word -> (lane, warp) instead of `threads`.
    DenseMap<uint32_t, SmallVector<std::pair<StringAttr, int32_t>>>
        npotThreads = {};

    SmallVector<std::pair<StringAttr, int32_t>>
    getThread(uint32_t address) const {
      if (!npotThreads.empty())
        return npotThreads.lookup(address);
      auto dims = llvm::to_vector<2>(threads.getInDimNames());
      return threads.apply({{dims[0], int32_t(address >> 16)},
                            {dims[1], int32_t(address & 0xffff)}});
    }
  };

  static LinearLayout getThreadLayout(RankedTensorType regTy,
                                      gpu::MemDescType memTy) {
    auto layout = computeTMemLdStLayout(regTy, memTy);
    assert(succeeded(layout) && "TMEM layout must have been verified");
    auto *ctx = regTy.getContext();
    auto lane = StringAttr::get(ctx, "lane");
    auto warp = StringAttr::get(ctx, "warp");
    auto row = StringAttr::get(ctx, "row");
    auto col = StringAttr::get(ctx, "col");

    // Match the footprint's 32-bit words. Packed elements may share a word.
    unsigned bitwidth = memTy.getElementTypeBitWidth();
    unsigned elementsPerWord = 32 / bitwidth;
    auto rows = layout->getOutDimSize(row);
    auto cols = layout->getOutDimSize(col) / elementsPerWord;
    auto toWords = LinearLayout::identity1D(rows, row, row) *
                   LinearLayout::zeros1D(elementsPerWord, col, col) *
                   LinearLayout::identity1D(cols, col, col);
    auto accesses = layout->compose(toWords);

    // Complete the image after the real inputs so the inverse prefers them.
    auto padding = StringAttr::get(ctx, "padding");
    auto completion = LinearLayout::identity1D(rows, padding, row) *
                      LinearLayout::identity1D(cols, padding, col);
    return accesses.concatIns(completion)
        .pseudoinvert()
        .sublayout({row, col}, {lane, warp});
  }

  const Info *getInfo(Operation *op) {
    auto [it, inserted] = info.try_emplace(op);
    if (!inserted)
      return it->second.get();
    RankedTensorType regTy;
    Value mem;
    if (auto load = dyn_cast<TMEMLoadOp>(op)) {
      regTy = load.getType();
      mem = load.getSrc();
    } else if (auto store = dyn_cast<TMEMStoreOp>(op)) {
      regTy = store.getSrc().getType();
      mem = store.getDst();
    } else if (auto alloc = dyn_cast<TMEMAllocOp>(op)) {
      regTy = alloc.getSrc().getType();
      mem = alloc.getResult();
    } else {
      return nullptr;
    }
    auto *footprint = regions.getFootprint(mem);
    if (!footprint)
      return nullptr;
    // computeTMemLdStLayout has no NPOT form; take each word's thread from the
    // plan the lowering emits. A word two threads touch is unknown, as below.
    if (!llvm::all_of(regTy.getShape(), llvm::isPowerOf2_64)) {
      auto addresses = getTMemLdStThreadAddresses(
          regTy, cast<gpu::MemDescType>(mem.getType()),
          getContextualMaxNReg(op));
      if (failed(addresses))
        return nullptr;
      auto lane = StringAttr::get(op->getContext(), "lane");
      auto warp = StringAttr::get(op->getContext(), "warp");
      Info npot{LinearLayout::empty(), footprint};
      for (auto [thread, words] : llvm::enumerate(*addresses)) {
        SmallVector<std::pair<StringAttr, int32_t>> owner = {
            {lane, int32_t(thread % 32)}, {warp, int32_t(thread / 32)}};
        for (uint32_t word : words) {
          auto [entry, fresh] = npot.npotThreads.try_emplace(word, owner);
          if (!fresh && entry->second != owner)
            return nullptr;
        }
      }
      if (npot.npotThreads.empty())
        return nullptr;
      // Equal maps only prove same-thread ownership if no word is unknown.
      for (const auto &view : footprint->regionInfo.views)
        for (const auto &ctaAddresses : view.region.ctaAddresses)
          for (uint32_t word : ctaAddresses.second)
            if (!npot.npotThreads.contains(word - view.region.baseOffset))
              return nullptr;
      it->second = std::make_unique<Info>(std::move(npot));
      return it->second.get();
    }
    auto threads =
        getThreadLayout(regTy, cast<gpu::MemDescType>(mem.getType()));
    // A non-surjective inverse hides other threads accessing the same word.
    if (!threads.isSurjective())
      return nullptr;
    it->second = std::make_unique<Info>(Info{std::move(threads), footprint});
    return it->second.get();
  }

  BufferRegionAnalysis &regions;
  DenseMap<Operation *, std::unique_ptr<Info>> info;
  DenseMap<std::pair<Operation *, Operation *>, bool> sameThreads;
};

static bool isTensorMemory(Value value) {
  auto memDescType = dyn_cast<gpu::MemDescType>(value.getType());
  return memDescType &&
         isa<TensorMemorySpaceAttr>(memDescType.getMemorySpace());
}

static BlockInfo getTMemAccesses(Operation *op, BufferRegionAnalysis &regions) {
  BlockInfo accesses;
  for (const MemoryAccess &access : getMemoryAccesses(op)) {
    if (!isTensorMemory(access.value))
      continue;
    // Footprints preserve TMEM rows and columns; a full interval makes unknown
    // footprints alias all TMEM.
    AllocationSlice slice(Interval<size_t>{});
    slice.physicalFootprint = regions.getFootprint(access.value);
    if (access.isRead)
      accesses.syncReadSlices[slice].insert(op);
    if (access.isWrite)
      accesses.syncWriteSlices[slice].insert(op);
  }
  return accesses;
}

// Wait: Complete outstanding TMEM accesses with tmem_wait.
// Publication: Wait + require a rendezvous between issuing warps if needed.
enum class TMemBoundary { None, Wait, Publication };

static TMemBoundary getTMemBoundary(Operation *op,
                                    DivergentControlFlow &divergence) {
  // Assumptions do not publish pending TMEM accesses.
  if (isa<LLVM::AssumeOp>(op))
    return TMemBoundary::None;
  if (auto barrier = dyn_cast<gpu::MBarrierOpInterface>(op);
      barrier && barrier.isPerWarp())
    return TMemBoundary::Wait;
  // Every thread arrives for itself, and the barrier completes only after all
  // of them do, so each thread only completes its own accesses. A named
  // barrier that counts and is executed by every thread of the region is its
  // own rendezvous.
  if (arrivesFromEveryThread(op))
    return TMemBoundary::Wait;
  if (isa<NamedBarrierArriveOp, NamedBarrierWaitOp>(op) &&
      countsEveryThread(op) && !divergence.isUnderDivergentBranch(op))
    return TMemBoundary::Wait;
  // An acquire does not publish earlier TMEM accesses. Keep them pending.
  if (isa<WaitBarrierOp>(op))
    return TMemBoundary::None;
  // Defer completion at CTA barriers until a hazard or boundary needs it.
  if (isa<gpu::BarrierOp>(op))
    return TMemBoundary::None;
  // SCF has been lowered. Complete accesses before every CFG and WS edge,
  // including entering or skipping a predicated region, which lowers to a
  // conditional branch on NVIDIA. Its yield is ReturnLike.
  if (isa<BranchOpInterface, gpu::WarpPredicateOp, gpu::WarpSpecializeOp,
          gpu::WarpSpecializePartitionsOp, gpu::WarpYieldOp, gpu::WarpReturnOp>(
          op) ||
      op->hasTrait<OpTrait::ReturnLike>())
    return TMemBoundary::Wait;
  // A following 2CTA MMA needs completion before the cluster rendezvous.
  if (auto barrier = dyn_cast<ClusterBarrierOp>(op))
    return barrier.getRelaxed() ? TMemBoundary::None : TMemBoundary::Wait;
  if (auto atomic = dyn_cast<AtomicOpInterface>(op))
    if (atomic.getMemSemantic() == MemSemantic::RELEASE ||
        atomic.getMemSemantic() == MemSemantic::ACQUIRE_RELEASE)
      return TMemBoundary::Publication;
  if (auto barrier = dyn_cast<gpu::MBarrierOpInterface>(op))
    if (!barrier.getBarriers().empty()) {
      bool publishes = hasSharedAccess(op, gpu::SharedKind::Barrier, RW::Write);
      return publishes ? TMemBoundary::Publication : TMemBoundary::Wait;
    }
  // Volatile loads still access only global memory.
  if (isa<triton::LoadOp>(op))
    return TMemBoundary::None;
  // Shared-memory fences and copy-group waits do not publish TMEM accesses.
  if (isa<FenceAsyncSharedOp, FenceMBarrierInitReleaseClusterOp,
          gpu::AsyncCommitGroupOp, gpu::AsyncWaitOp, TMAStoreWaitOp>(op))
    return TMemBoundary::None;

  auto memory = dyn_cast<MemoryEffectOpInterface>(op);
  if (!memory)
    return isMemoryEffectFree(op) ? TMemBoundary::None
                                  : TMemBoundary::Publication;
  SmallVector<MemoryEffects::EffectInstance> effects;
  memory.getEffects(effects);
  auto boundary = TMemBoundary::None;
  for (const auto &effect : effects) {
    Value value = effect.getValue();
    // Opaque effects can hide synchronization in inline assembly or externs.
    if (!value) {
      if (isa<SideEffects::DefaultResource>(effect.getResource()))
        return TMemBoundary::Publication;
    } else if (isTensorMemory(value) &&
               isa<MemoryEffects::Free>(effect.getEffect())) {
      boundary = TMemBoundary::Wait;
    }
  }
  return boundary;
}

class TMemSyncAnalysis : public MembarAnalysis {
public:
  using MembarAnalysis::MembarAnalysis;

  triton::BarrierStages getBarrierStages(Operation *op) override {
    auto stages = MembarAnalysis::getBarrierStages(op);
    // MMA completion is ordered by the TMEM publication/wait logic below;
    // the generic trailing stage would wrongly claim the MMA's
    // tensor-memory effects.
    if (isa<MMAv5OpInterface>(op))
      stages.afterMemoryEffects = false;
    return stages;
  }

  void run(FunctionOpInterface function, FuncMapT &funcMap) {
    MembarAnalysis::run(function, funcMap);
    // Place waits after the fixed point so revisits can replace earlier plans.
    OpBuilder builder(function.getContext());
    for (auto &[op, kinds] : waitsBefore) {
      builder.setInsertionPoint(op);
      for (TMEMWaitKind kind : kinds)
        TMEMWaitOp::create(builder, op->getLoc(), kind);
    }
  }

private:
  static BlockInfo::SliceMapT &accesses(BlockInfo &info, TMEMWaitKind kind) {
    return kind == TMEMWaitKind::LOAD ? info.syncReadSlices
                                      : info.syncWriteSlices;
  }

  bool hasHazard(const BlockInfo &incomplete, const BlockInfo &effects,
                 TMEMWaitKind kind, bool needsBarrier = true) {
    bool isRead = kind == TMEMWaitKind::LOAD;
    const auto &slices =
        isRead ? incomplete.syncReadSlices : incomplete.syncWriteSlices;
    auto intersects = [&](const BlockInfo::SliceMapT &other, bool rhsIsRead) {
      return BlockInfo::isIntersected(slices, other, isRead, rhsIsRead,
                                      needsBarrier ? filter : MembarFilterFn{},
                                      nullptr, &allocation);
    };
    return (!isRead && intersects(effects.syncReadSlices, true)) ||
           intersects(effects.syncWriteSlices, false);
  }

  void waitBeforeBarrier(TMEMWaitKind kind) {
    auto &before = accesses(beforeBarrier, kind);
    if (before.empty())
      return;
    assert(lastBarrier && "completion needs a remembered rendezvous");
    waitsBefore[lastBarrier].push_back(kind);
    before.clear();
  }

  void waitNow(Operation *op, TMEMWaitKind kind, BlockInfo &pending) {
    if (accesses(beforeBarrier, kind).empty() &&
        accesses(afterBarrier, kind).empty())
      return;
    waitsBefore[op].push_back(kind);
    // A wait after lastBarrier restores its preceding accesses for publication.
    // Later accesses are already in pending.
    auto &before = accesses(beforeBarrier, kind);
    for (auto &[slice, ops] : before)
      accesses(pending, kind)[slice].insert(ops.begin(), ops.end());
    before.clear();
    accesses(afterBarrier, kind).clear();
  }

  void rememberBarrier(Operation *op, MembarInfo &info) {
    lastBarrier = op;
    info.sync();
    beforeBarrier.join(afterBarrier);
    afterBarrier.sync();
  }

  // Add waits before the saved barrier + now
  void flush(Operation *op, BlockInfo &pending) {
    for (TMEMWaitKind kind : {TMEMWaitKind::LOAD, TMEMWaitKind::STORE}) {
      waitBeforeBarrier(kind);
      waitNow(op, kind, pending);
    }
    lastBarrier = nullptr;
  }

  bool requiresThreadSync(const BlockInfo &pending,
                          const BlockInfo &effects) override {
    // Pending accesses require a rendezvous before publication.
    return effects.threadDemands.hasDemand &&
           (!pending.syncReadSlices.empty() ||
            !pending.syncWriteSlices.empty());
  }

  // A divergent branch can skip what it guards in only some threads of the
  // region, and a rendezvous that only some of them reach deadlocks. Publish
  // pending accesses before the branch if a guarded operation publishes.
  bool publishesUnderBranch(Operation *branch) {
    if (!divergence.isDivergentBranch(branch))
      return false;
    auto it = branchPublishes.find(branch);
    if (it != branchPublishes.end())
      return it->second;
    bool publishes = false;
    divergence.walkSkippable(branch, [&](Operation *op) {
      publishes |= getTMemBoundary(op, divergence) == TMemBoundary::Publication;
    });
    return branchPublishes[branch] = publishes;
  }

  void update(Operation *op, MembarInfo *info, FuncMapT *funcMap,
              OpBuilder *builder) override {
    waitsBefore.erase(op);
    BlockInfo &pending = info->pending;

    if (auto barrier = dyn_cast<gpu::BarrierOp>(op);
        barrier && barrier.isWarp()) {
      // Complete each warp's accesses before its rendezvous, retaining
      // dependencies on other warps for later hazards and publications.
      flush(op, pending);
      return;
    }

    // Choose the barrier before placing waits.
    auto syncBefore = [&](const BlockInfo &effects) {
      if (Operation *barrier = syncIfNeeded(op, effects, info, builder))
        rememberBarrier(barrier, *info);
    };

    if (auto call = dyn_cast<CallOpInterface>(op)) {
      auto summary = getCallSummary(call, *funcMap);
      assert(summary && "expected callee summary");
      syncBefore(summary->entryBlockInfo);
      flush(op, pending);
      // TMEM addresses are assigned across the module; no frame offset.
      info->applyCallSummary(*summary);
      return;
    }

    BlockInfo effects = getTMemAccesses(op, regions);
    auto stages = getBarrierStages(op);
    if (stages.hasBarrier()) {
      assert(effects.syncReadSlices.empty() &&
             effects.syncWriteSlices.empty() &&
             "barrier stages must not access tensor memory");
      rememberBarrier(op, *info);
    }

    auto boundary = getTMemBoundary(op, divergence);
    if (boundary == TMemBoundary::Publication || publishesUnderBranch(op))
      effects.threadDemands.hasDemand = true;

    syncBefore(effects);

    if (boundary != TMemBoundary::None) {
      flush(op, pending);
    } else {
      for (TMEMWaitKind kind : {TMEMWaitKind::LOAD, TMEMWaitKind::STORE}) {
        if (hasHazard(beforeBarrier, effects, kind))
          waitBeforeBarrier(kind);
        // Thread-local hazards still need completion before the next access.
        if (hasHazard(beforeBarrier, effects, kind, /*needsBarrier=*/false) ||
            hasHazard(afterBarrier, effects, kind, /*needsBarrier=*/false))
          waitNow(op, kind, pending);
      }
    }

    if (!info->allPathsFromEntrySynced)
      info->entryBlockInfo.join(effects);

    // MMA, copies and shifts complete through mbarriers. Other TMEM effects
    // need ordering, but only loads and stores need tmem_wait.
    if (!isa<MMAv5OpInterface, TMEMCopyOp, TMEMShiftOp>(op))
      pending.join(effects);
    if (needsTMemWait(op))
      afterBarrier.join(effects);
  }

  // Planed tmem_wait insertions
  DenseMap<Operation *, SmallVector<TMEMWaitKind, 2>> waitsBefore;
  // Whether an operation that a divergent branch guards publishes.
  DenseMap<Operation *, bool> branchPublishes;
  Operation *lastBarrier = nullptr;
  // Incomplete TMEM accesses before `lastBarrier`
  BlockInfo beforeBarrier;
  // Incomplete TMEM accesses after `lastBarrier`
  BlockInfo afterBarrier;
  // pending: Accesses that may still need cross-thread ordering
  // Invariant: afterBarrier \subset pending at the end of update
};

static LogicalResult runTMemAnalysis(ModuleOp mod) {
  auto solver = createDataFlowSolver();
  auto *regions = solver->load<BufferRegionAnalysis>(
      BufferRegionAnalysis::Mode::TensorMemoryOnly);
  if (failed(solver->initializeAndRun(mod)))
    return failure();
  TMemThreadOwnership ownership(*regions);
  auto filter = [&](Operation *lhs, Operation *rhs, bool /*lhsIsRead*/,
                    bool /*rhsIsRead*/, Allocation *allocation,
                    const AllocationSlice &, const AllocationSlice &) {
    // A completion wait orders thread-local RAW, WAR, and WAW dependencies.
    return ownership.isSameThread(lhs, rhs, allocation);
  };
  ModuleAllocation allocation(mod);
  ModuleMembarAnalysis analysis(allocation, std::move(filter));
  analysis.runAnalysis<TMemSyncAnalysis>(*regions);
  return success();
}

} // namespace

struct TMemBarrierInsertionPass
    : public impl::TritonNvidiaGPUTMemBarrierInsertionPassBase<
          TMemBarrierInsertionPass> {
  using impl::TritonNvidiaGPUTMemBarrierInsertionPassBase<
      TMemBarrierInsertionPass>::TritonNvidiaGPUTMemBarrierInsertionPassBase;

  void runOnOperation() override {
    ModuleOp mod = getOperation();
    if (!mod.walk([](Operation *op) {
              return needsTMemWait(op) ? WalkResult::interrupt()
                                       : WalkResult::advance();
            })
             .wasInterrupted())
      return;
    if (failed(runTMemAnalysis(mod)))
      return signalPassFailure();
  }
};

} // namespace nvidia_gpu
} // namespace triton
} // namespace mlir
