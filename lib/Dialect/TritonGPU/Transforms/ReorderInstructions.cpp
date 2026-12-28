#include "mlir/Analysis/SliceAnalysis.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Interfaces/InferTypeOpInterface.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "mlir/Transforms/Passes.h"
#include "mlir/Transforms/RegionUtils.h"
#include "triton/Analysis/Utility.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/Transforms/Passes.h"
#include "triton/Dialect/TritonGPU/Transforms/TritonGPUConversion.h"
#include "triton/Dialect/TritonGPU/Transforms/Utility.h"
#include "triton/Dialect/TritonNvidiaGPU/IR/Dialect.h"

namespace mlir {
namespace triton {
namespace gpu {

#define GEN_PASS_DEF_TRITONGPUREORDERINSTRUCTIONS
#include "triton/Dialect/TritonGPU/Transforms/Passes.h.inc"

static bool willIncreaseRegisterPressure(Operation *op) {
  if (isa<triton::gpu::LocalLoadOp>(op))
    return true;
  auto cvt = dyn_cast<triton::gpu::ConvertLayoutOp>(op);
  if (!cvt)
    return false;
  if (mlir::isa<triton::gpu::DotOperandEncodingAttr>(
          cvt.getType().getEncoding()))
    return true;
  return false;
}

// Ops that only group or complete asynchronous work this execution region
// issued itself. None of them signals another region. Work that may write
// blocks through the write on its own issue op when that op is in the crossed
// interval, a load legally placed before a completion wasn't reading earlier
// work's result, and read-only asynchronous work changes nothing. A token
// wait that arrives on a barrier is a release, not a plain completion.
static bool completesOwnAsyncWork(Operation *op) {
  if (auto wait = dyn_cast<nvidia_gpu::TMAStoreTokenWaitOp>(op))
    return wait.getBarriers().empty() && wait.getNvwsTokens().empty();
  return op->hasTrait<OpTrait::MemWaitOpTrait>() ||
         isa<AsyncCommitGroupOp, nvidia_gpu::WarpGroupDotWaitOp,
             nvidia_gpu::TMEMWaitOp>(op);
}

// Return true if this pass must not move a memory access across `op`.
//
// The walk visits regions op by op. Asking `getEffectsRecursively` about a
// whole region instead loses every real write in it as soon as one nested op
// has unknown effects, and waits are exactly the ops a refill loop contains.
//
// A declared write blocks, and so does a free: using a buffer after its
// deallocation is undefined, and an allocation moved in front of a dealloc
// can't reuse the freed slot. An allocation on its own makes a fresh buffer
// and changes no existing memory, so it doesn't block; where an initializer
// is exposed in the effects it appears as a separate write.
//
// Unknown effects block too, apart from the completions above, and those
// still block a store moving earlier. Synchronization that names no memory
// falls in this bucket: named barriers, cluster arrive/wait/barrier, CTA
// barriers and fences, alongside calls and region-bearing ops without
// recursive effects. A named or cluster release can hand a buffer to a
// concurrently running partition or peer CTA whose writes aren't in the
// scanned region at all, so naming no memory doesn't make it harmless. Ops
// that do declare effects are trusted, which is the usual MLIR contract;
// mbarrier arrives and waits, for instance, declare a barrier write.
static bool hasBlockingSideEffect(Operation *op, bool completionsBlock) {
  if (op->hasTrait<OpTrait::HasRecursiveMemoryEffects>())
    return llvm::any_of(op->getRegions(), [&](Region &region) {
      return llvm::any_of(region, [&](Block &block) {
        return llvm::any_of(block, [&](Operation &nested) {
          return hasBlockingSideEffect(&nested, completionsBlock);
        });
      });
    });
  auto iface = dyn_cast<MemoryEffectOpInterface>(op);
  if (!iface)
    return completionsBlock || !completesOwnAsyncWork(op);
  SmallVector<MemoryEffects::EffectInstance> effects;
  iface.getEffects(effects);
  return llvm::any_of(effects, [](MemoryEffects::EffectInstance effect) {
    return !isa<MemoryEffects::Read, MemoryEffects::Allocate>(
        effect.getEffect());
  });
}

// Return true if there is a blocking side effect on any path between start
// and end ops. This assumes start dominates end.
static bool crossesBlockingOp(Operation *start, Operation *end,
                              bool completionsBlock) {
  auto ancestor = start->getBlock()->findAncestorOpInBlock(*end);
  // Couldn't find an ancestor in the same block, conservatively assume true.
  if (!ancestor)
    return true;
  Operation *nextOp = start->getNextNode();
  while (nextOp) {
    if (nextOp == end)
      return false;
    if (hasBlockingSideEffect(nextOp, completionsBlock))
      return true;
    if (nextOp == ancestor)
      return false;
    nextOp = nextOp->getNextNode();
  }
  assert(false && "op doesn't dominate other");
  return true;
}

// Moved next to `user`, a load of mutable shared memory reads every write
// between its old position and `user`: those before the enclosing op of
// `user`, and, for a loop, the writes of every earlier iteration. The scan
// stays in the load's own region, so a release to a concurrent partition or
// peer CTA has to block the move on its own.
static bool sinkingCrossesWrite(Operation *op, Operation *user) {
  auto load = dyn_cast<triton::gpu::LocalLoadOp>(op);
  if (!load || !load.getSrc().getType().getMutableMemory())
    return false;
  Operation *ancestor = op->getBlock()->findAncestorOpInBlock(*user);
  return !ancestor ||
         crossesBlockingOp(op, ancestor, /*completionsBlock=*/false) ||
         hasBlockingSideEffect(ancestor, /*completionsBlock=*/false);
}

class TritonGPUReorderInstructionsPass
    : public impl::TritonGPUReorderInstructionsBase<
          TritonGPUReorderInstructionsPass> {
public:
  TritonGPUReorderInstructionsPass() = default;

  Operation *getFirstUse(Operation *op) {
    std::vector<Operation *> users;
    for (auto user : op->getUsers()) {
      if (Operation *ancestor = op->getBlock()->findAncestorOpInBlock(*user))
        users.push_back(ancestor);
    }
    auto minOpIt =
        llvm::min_element(users, [](mlir::Operation *a, mlir::Operation *b) {
          return a->isBeforeInBlock(b);
        });
    return minOpIt != users.end() ? *minOpIt : nullptr;
  }

  void runOnOperation() override {
    ModuleOp m = getOperation();
    mlir::DominanceInfo dom(m);
    // sink conversion after the last dealloc
    // before the first use ancestor in its block
    m.walk([&](triton::gpu::ConvertLayoutOp op) {
      auto curr = mlir::Block::iterator(op);
      auto end = op->getBlock()->end();
      for (; curr != end && &*curr != getFirstUse(op); curr++)
        if (isa<triton::gpu::LocalDeallocOp>(&*curr))
          op->moveAfter(&*curr);
    });
    // Sink conversions into loops when they will increase
    // register pressure
    DenseMap<Operation *, Operation *> opToMove;
    auto moveAfter = [](Operation *lhs, Operation *rhs) {
      lhs->moveAfter(rhs);
    };
    m.walk([&](Operation *op) {
      if (!willIncreaseRegisterPressure(op))
        return;
      auto user_begin = op->user_begin();
      auto user_end = op->user_end();
      if (std::distance(user_begin, user_end) != 1)
        return;
      if (user_begin->getParentOfType<scf::ForOp>() ==
          op->getParentOfType<scf::ForOp>())
        return;
      if (sinkingCrossesWrite(op, *user_begin))
        return;
      opToMove.insert({op, *user_begin});
    });
    for (auto &kv : opToMove)
      kv.first->moveBefore(kv.second);
    // Move alloc(load) immediately after dependent load
    m.walk([&](triton::gpu::LocalAllocOp op) {
      if (!op.getSrc())
        return;
      Operation *argOp = op.getSrc().getDefiningOp();
      if (!argOp)
        return;
      // Don't hoist alloc if the src is a scalar as this may increase smem
      // pressure for no benefits.
      if (isa<arith::ConstantOp, triton::SplatOp>(argOp))
        return;
      // Keep the store after waits that complete earlier asynchronous reads.
      if (crossesBlockingOp(argOp, op, /*completionsBlock=*/true))
        return;
      moveAfter(op, argOp);
    });
    // Move transpositions just after their definition
    opToMove.clear();
    m.walk([&](triton::TransposeOpInterface op) {
      Operation *argOp = op.getSrc().getDefiningOp();
      if (!argOp)
        return;
      moveAfter(op, argOp);
    });
    // Move `dot` operand so that conversions to opIdx=1 happens after
    // conversions to opIdx=0
    m.walk([&](triton::gpu::LocalLoadOp op) {
      auto dstEncoding = mlir::dyn_cast<triton::gpu::DotOperandEncodingAttr>(
          op.getType().getEncoding());
      if (!dstEncoding)
        return;
      int opIdx = dstEncoding.getOpIdx();
      if (opIdx != 1)
        return;
      if (!op->hasOneUse())
        return;
      auto dotUser = dyn_cast<triton::DotOp>(*op->user_begin());
      if (!dotUser)
        return;
      auto AOp =
          dotUser.getOperand(0).getDefiningOp<triton::gpu::LocalLoadOp>();
      if (!AOp)
        return;
      // Check that the conversion to OpIdx=1 happens before and can be moved
      // after the conversion to OpIdx=0.
      if (!dom.dominates(op.getOperation(), AOp.getOperation()))
        return;
      if (crossesBlockingOp(op, AOp, /*completionsBlock=*/false))
        return;
      moveAfter(op, AOp);
    });
    return;
  }
};

} // namespace gpu
} // namespace triton
} // namespace mlir
