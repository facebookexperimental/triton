#include "TritonAMDGPUToLLVM/Passes.h"

#include "AsyncUtility.h"
#include "ScheduleMembar.h"
#include "TargetInfo.h"
#include "TritonAMDGPUToLLVM/MembarUtility.h"
#include "third_party/amd/include/Analysis/AMDGPUAllocation.h"
#include "third_party/amd/include/Dialect/TritonAMDGPU/IR/Dialect.h"
#include "triton/Analysis/Allocation.h"
#include "triton/Analysis/BufferRegion.h"
#include "triton/Analysis/Membar.h"
#include "llvm/ADT/MapVector.h"
#include <map>

namespace mlir::triton {
#define GEN_PASS_DEF_TRITONAMDGPUMEMBAR
#include "TritonAMDGPUToLLVM/Passes.h.inc"
} // namespace mlir::triton

namespace mlir::triton {
namespace {

// With asyncmark tracking, an async copy writes LDS until an async wait
// completes it; a workgroup barrier does not (AMDGPUAsyncOperations.rst). When
// the allocator gives a dead buffer's bytes to another buffer or to scratch, a
// copy into the dead buffer may still be in flight, and nothing in the program
// orders it against the new owner's accesses: a barrier Membar puts there
// waits for nothing the copy wrote, and an earlier barrier may already have
// cleared Membar's view of the copy. Before the first such access, wait for
// every copy in this wave, then rendezvous so no wave's copy is outstanding.
class InFlightCopyDrain {
public:
  explicit InFlightCopyDrain(Allocation *allocation)
      : allocation(allocation) {}

  void run(FunctionOpInterface func) {
    Region &body = func.getFunctionBody();
    if (body.empty())
      return;
    // Forward dataflow over the CFG. Membar runs after scf-to-cf, so structured
    // control flow only appears in tests.
    DenseMap<Block *, InFlightCopies> blockEntry;
    SmallVector<Block *> worklist{&body.front()};
    blockEntry[&body.front()] = {};
    while (!worklist.empty()) {
      Block *block = worklist.pop_back_val();
      InFlightCopies state = blockEntry[block];
      for (Operation &op : *block)
        transfer(&op, state, /*record=*/false);
      for (Block *successor : block->getSuccessors()) {
        auto [it, inserted] = blockEntry.try_emplace(successor, state);
        if (inserted || join(it->second, state))
          worklist.push_back(successor);
      }
    }
    for (Block &block : body) {
      auto it = blockEntry.find(&block);
      if (it == blockEntry.end())
        continue;
      InFlightCopies state = it->second;
      for (Operation &op : block)
        transfer(&op, state, /*record=*/true);
    }
    for (auto [op, commitFirst] : drains) {
      OpBuilder builder(op);
      // A wait completes only committed copies.
      if (commitFirst)
        gpu::AsyncCommitGroupOp::create(builder, op->getLoc(), ValueRange{});
      gpu::AsyncWaitOp::create(builder, op->getLoc(), ValueRange{}, 0);
      gpu::BarrierOp::create(builder, op->getLoc(), gpu::AddrSpace::Local);
    }
  }

private:
  // For each buffer an async copy may still be writing: the fewest commit
  // groups closed after the latest copy into it on any path (0: uncommitted).
  using InFlightCopies = std::map<Allocation::BufferId, unsigned>;
  static constexpr unsigned kMaxClosedGroups = 64;

  // Copies that complete through an mbarrier are not tracked by asyncmarks.
  static std::optional<Value> getAsyncCopyDest(Operation *op) {
    if (auto copy = dyn_cast<amdgpu::BufferLoadToLocalOp>(op))
      return copy.getDest();
    if (auto copy = dyn_cast<gpu::AsyncCopyGlobalToLocalOp>(op))
      if (!copy.getBarrier())
        return copy.getResult();
    return std::nullopt;
  }

  // Returns true if `into` changed.
  static bool join(InFlightCopies &into, const InFlightCopies &other) {
    bool changed = false;
    for (auto [id, closedGroups] : other) {
      auto [it, inserted] = into.try_emplace(id, closedGroups);
      if (!inserted && closedGroups < it->second) {
        it->second = closedGroups;
        changed = true;
      }
      changed |= inserted;
    }
    return changed;
  }

  // The explicit shared-memory buffers and the scratch buffer `op` accesses.
  SmallVector<Allocation::BufferId> getAccessedBuffers(Operation *op) const {
    SmallVector<Allocation::BufferId> buffers;
    for (const auto &access : triton::getMemoryAccesses(op)) {
      auto memdesc = cast<gpu::MemDescType>(access.value.getType());
      if (!isa<gpu::SharedMemorySpaceAttr>(memdesc.getMemorySpace()))
        continue;
      llvm::append_range(buffers,
                         allocation->getAllBufferIdsWithAliases(access.value));
    }
    // A call's allocation belongs to the callee.
    if (!isa<CallOpInterface>(op)) {
      auto scratch = allocation->getBufferId(op);
      if (scratch != Allocation::InvalidBufferId &&
          !allocation->isVirtualBuffer(scratch))
        buffers.push_back(scratch);
    }
    return buffers;
  }

  // Overlapping intervals of two distinct buffers mean disjoint lifetimes, so
  // a copy into the other buffer outlived it.
  bool conflicts(Operation *op, const InFlightCopies &state) const {
    if (state.empty())
      return false;
    for (Allocation::BufferId accessed : getAccessedBuffers(op)) {
      auto interval = allocation->getAllocatedInterval(accessed);
      for (auto [copied, closedGroups] : state)
        if (copied != accessed &&
            interval.intersects(allocation->getAllocatedInterval(copied)))
          return true;
    }
    return false;
  }

  void transfer(Operation *op, InFlightCopies &state, bool record) {
    // Drain before a region op rather than inside it: a region may be
    // divergent (warp_predicate), where a rendezvous would hang.
    bool conflict = conflicts(op, state);
    if (!conflict && op->getNumRegions() != 0)
      op->walk([&](Operation *nested) {
        conflict |= nested != op && conflicts(nested, state);
      });
    if (conflict) {
      if (record)
        drains[op] = llvm::any_of(state, [](auto entry) {
          return entry.second == 0;
        });
      state.clear();
    }
    if (std::optional<Value> dest = getAsyncCopyDest(op)) {
      for (auto id : allocation->getAllBufferIdsWithAliases(*dest))
        state[id] = 0;
    } else if (isa<gpu::AsyncCommitGroupOp>(op)) {
      for (auto &entry : state)
        entry.second = std::min(entry.second + 1, kMaxClosedGroups);
    } else if (auto wait = dyn_cast<gpu::AsyncWaitOp>(op)) {
      // wait.asyncmark(N) leaves at most the N most recent groups outstanding.
      unsigned outstanding = wait.getNum();
      std::erase_if(state, [&](const auto &entry) {
        return entry.second > outstanding;
      });
    } else if (auto wait = dyn_cast<amdgpu::AsyncWaitOp>(op)) {
      if (wait.getNumInst() == 0)
        state.clear();
    }
    // Control flow inside region ops is not modeled: afterwards, assume every
    // nested copy may be in flight and uncommitted, and that nested waits
    // completed nothing. A nested access racing a nested copy is not repaired.
    op->walk([&](Operation *nested) {
      if (nested == op)
        return;
      if (std::optional<Value> dest = getAsyncCopyDest(nested))
        for (auto id : allocation->getAllBufferIdsWithAliases(*dest))
          state[id] = 0;
    });
  }

  Allocation *allocation;
  // Ops to drain before, and whether uncommitted copies need a commit first.
  llvm::MapVector<Operation *, bool> drains;
};

class AMDMembarAnalysis : public AMD::AMDMembarAnalysis {
public:
  using AMD::AMDMembarAnalysis::AMDMembarAnalysis;

protected:
  // Consume the earlier wait-count pass's scope proof before merging state.
  CompletionSync getCompletionSync(Operation *op) override {
    if (isa<gpu::AsyncWaitOp, amdgpu::AsyncWaitOp, amdgpu::AsyncTDMWait,
            amdgpu::AsyncTDMIntrinsicWait>(op)) {
      if (auto scope = op->getAttrOfType<StringAttr>(
              amdgpu::kAsyncCompletionScopeAttrName))
        return scope.getValue() == "shared" ? CompletionSync::Shared
                                            : CompletionSync::All;
    }
    // Preserve the default classification for IR that has not gone through
    // UpdateAsyncWaitCount, including standalone Membar analysis tests.
    return AMD::AMDMembarAnalysis::getCompletionSync(op);
  }
};

struct TritonAMDGPUMembar
    : public impl::TritonAMDGPUMembarBase<TritonAMDGPUMembar> {
  using TritonAMDGPUMembarBase::TritonAMDGPUMembarBase;

  void runOnOperation() override {
    ModuleOp mod = getOperation();
    AMD::TargetInfo targetInfo(gfxArch);
    if (targetInfo.getISAFamily() == amdgpu::ISAFamily::Unknown) {
      mod.emitError("unsupported target: '") << gfxArch << "'";
      signalPassFailure();
      return;
    }

    auto allocationFn = [&targetInfo](Operation *op) {
      return AMD::AMDAllocationAnalysisScratchSizeFn(op, targetInfo);
    };
    ModuleAllocation allocation(mod, allocationFn,
                                targetInfo.getSharedMemoryPartitionSize());

    if (targetInfo.requiresAliasInfoForAsyncOps())
      AMD::annotateLocalLoadsSyncedViaAsyncWait(mod);

    if (targetInfo.useAsyncMarks())
      mod.walk([&](FunctionOpInterface func) {
        if (Allocation *funcAllocation = allocation.getFuncData(func))
          InFlightCopyDrain(funcAllocation).run(func);
      });

    ModuleMembarAnalysis membarPass(
        allocation, AMD::getMembarFilter(targetInfo.useAsyncMarks()),
        AMD::getWarpLocalScratchSync());
    membarPass.run<AMDMembarAnalysis>();
    // Reschedule local rendezvous while waits and memory effects are explicit,
    // before ConSan and LLVM lowering.
    AMD::scheduleMembarBarriers(mod);
  }
};

} // namespace
} // namespace mlir::triton
