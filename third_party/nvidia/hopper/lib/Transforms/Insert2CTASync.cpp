// Insert cross-CTA synchronization for 2-CTA MMA operations.
//
// This pass implements the "arrive remote, wait local" pattern for 2-CTA
// TCGen5 MMA operations. When two CTAs cooperatively execute an MMA instruction
// (tcgen05.mma.cta_group::2), each CTA loads half of the B operand. Before
// issuing the MMA, the leader CTA (even-ranked) must know that both CTAs have
// finished loading their B halves.
//
// The pattern:
//   1. Both CTAs arrive on the leader CTA's cross-CTA barrier
//   2. Only the leader CTA waits on the barrier
//   3. Both CTAs issue the 2-CTA MMA (hardware synchronizes execution)
//
// Pipeline placement: This pass runs AFTER all WS-related passes
// (pipeline, optimize_partition_warps, hoist_tmem_alloc, etc.) to avoid
// scheduling/pipeline interference — the barrier ops won't be reordered
// or erased by subsequent WS passes.
//
// Reference: fbcode/generative_recommenders/ops/triton/triton_addmm.py

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/ImplicitLocOpBuilder.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/Pass.h"
#include "nvidia/hopper/include/Transforms/Passes.h"
#include "nvidia/include/Dialect/NVGPU/IR/Dialect.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/Transforms/PipeliningUtility.h"
#include "triton/Dialect/TritonGPU/Transforms/Utility.h"
#include "triton/Dialect/TritonNvidiaGPU/IR/Dialect.h"
#include "llvm/Support/Debug.h"

using namespace mlir;
namespace ttg = triton::gpu;
namespace ttng = triton::nvidia_gpu;
namespace nvgpu = triton::nvgpu;

#define DEBUG_TYPE "nvgpu-insert-2cta-sync"
#define DBGS() (llvm::dbgs() << "[" DEBUG_TYPE "]: ")
#define LDBG(X) LLVM_DEBUG(DBGS() << X << "\n")

namespace mlir {
#define GEN_PASS_DEF_NVGPUINSERT2CTASYNC
#include "nvidia/hopper/include/Transforms/Passes.h.inc"
} // namespace mlir

namespace {

static Value castToI64(OpBuilder &builder, Location loc, Value value) {
  auto i64Ty = builder.getI64Type();
  Type type = value.getType();
  if (type.isIndex())
    return arith::IndexCastOp::create(builder, loc, i64Ty, value);
  auto intTy = dyn_cast<IntegerType>(type);
  assert(intTy && "expected index or integer loop value");
  unsigned width = intTy.getWidth();
  if (width == 64)
    return value;
  if (width < 64)
    return arith::ExtUIOp::create(builder, loc, i64Ty, value);
  return arith::TruncIOp::create(builder, loc, i64Ty, value);
}

static Value computeLoopIterIndex(OpBuilder &builder, Location loc,
                                  scf::ForOp forOp) {
  Value iv = forOp.getInductionVar();
  Value lb = forOp.getLowerBound();
  Value step = forOp.getStep();
  Value offset = arith::SubIOp::create(builder, loc, iv, lb);
  Value iterIdx = arith::DivUIOp::create(builder, loc, offset, step);
  return castToI64(builder, loc, iterIdx);
}

static Value computeLoopTripCount(OpBuilder &builder, Location loc,
                                  scf::ForOp forOp) {
  Value lb = forOp.getLowerBound();
  Value ub = forOp.getUpperBound();
  Value step = forOp.getStep();
  Value distance = arith::SubIOp::create(builder, loc, ub, lb);
  Value one;
  if (step.getType().isIndex())
    one = arith::ConstantIndexOp::create(builder, loc, 1);
  else
    one = arith::ConstantIntOp::create(
        builder, loc, 1, cast<IntegerType>(step.getType()).getWidth());
  Value numerator = arith::AddIOp::create(
      builder, loc, distance, arith::SubIOp::create(builder, loc, step, one));
  Value tripCount = arith::DivUIOp::create(builder, loc, numerator, step);
  return castToI64(builder, loc, tripCount);
}

// Find an scf.while after-region argument which advances by one on every
// iteration. AutoWS adds such an accumulation counter to persistent loops.
// The condition can forward only an ordered subset of the before-region
// arguments, so map the after argument back through scf.condition before
// looking up its corresponding scf.yield operand. With `requireZeroInit`, the
// counter must also start at 0.
static Value findWhileIterationCounter(scf::WhileOp whileOp,
                                       bool requireZeroInit = false) {
  auto forwarded = whileOp.getConditionOp().getArgs();
  auto yielded = whileOp.getYieldedValues();
  for (BlockArgument afterArg : whileOp.getAfterArguments()) {
    unsigned afterIdx = afterArg.getArgNumber();
    if (afterIdx >= forwarded.size())
      continue;
    auto beforeArg = dyn_cast<BlockArgument>(forwarded[afterIdx]);
    if (!beforeArg || beforeArg.getOwner() != whileOp.getBeforeBody() ||
        beforeArg.getArgNumber() >= yielded.size())
      continue;
    if (requireZeroInit &&
        !matchPattern(whileOp.getInits()[beforeArg.getArgNumber()], m_Zero()))
      continue;

    auto add = yielded[beforeArg.getArgNumber()].getDefiningOp<arith::AddIOp>();
    if (!add)
      continue;
    Value increment;
    if (add.getLhs() == afterArg)
      increment = add.getRhs();
    else if (add.getRhs() == afterArg)
      increment = add.getLhs();
    else
      continue;
    auto one = increment.getDefiningOp<arith::ConstantIntOp>();
    if (one && one.value() == 1)
      return afterArg;
  }
  return {};
}

static Value computeClampedTripCount(OpBuilder &builder, Location loc,
                                     scf::ForOp forOp) {
  Value tripCount = computeLoopTripCount(builder, loc, forOp);
  Value nonEmpty =
      arith::CmpIOp::create(builder, loc, arith::CmpIPredicate::slt,
                            forOp.getLowerBound(), forOp.getUpperBound());
  Value zero = arith::ConstantIntOp::create(builder, loc, 0, 64);
  return arith::SelectOp::create(builder, loc, nonEmpty, tripCount, zero);
}

// Replaces `whileOp`; returns the new after-region argument.
static BlockArgument appendWhileCounter(
    scf::WhileOp whileOp,
    function_ref<Value(OpBuilder &, Location, BlockArgument)> next) {
  Location loc = whileOp.getLoc();
  OpBuilder builder(whileOp);
  Value zero = arith::ConstantIntOp::create(builder, loc, 0, 64);
  SmallVector<Value> inits(whileOp.getInits());
  inits.push_back(zero);
  SmallVector<Type> resultTypes(whileOp.getResultTypes());
  resultTypes.push_back(builder.getI64Type());
  auto newWhile = scf::WhileOp::create(builder, loc, resultTypes, inits);
  newWhile->setAttrs(whileOp->getAttrs());
  newWhile.getBefore().takeBody(whileOp.getBefore());
  newWhile.getAfter().takeBody(whileOp.getAfter());
  BlockArgument beforeArg =
      newWhile.getBeforeBody()->addArgument(builder.getI64Type(), loc);
  newWhile.getConditionOp().getArgsMutable().append(beforeArg);
  BlockArgument afterArg =
      newWhile.getAfterBody()->addArgument(builder.getI64Type(), loc);
  scf::YieldOp yield = newWhile.getYieldOp();
  builder.setInsertionPoint(yield);
  yield.getResultsMutable().append(next(builder, loc, afterArg));
  whileOp.replaceAllUsesWith(newWhile.getResults().drop_back());
  whileOp.erase();
  return afterArg;
}

static bool isDefinedInside(Value v, Operation *loop) {
  Operation *def = v.getDefiningOp();
  if (!def)
    def = cast<BlockArgument>(v).getOwner()->getParentOp();
  return loop->isAncestor(def);
}

// Persistent split-K tiles run different numbers of MMA-loop iterations, so
// the linearized index drifts from the barrier phase and the CTA pair
// deadlocks. Carry a running i64 count of MMA-loop iterations through the
// enclosing persistent loop; returns its block-argument number, or nullopt
// when the trip count is invariant or the nest is unsupported. Replaces the
// persistent scf.for, so run it before collecting ops.
static std::optional<unsigned> addRunningIterCount(scf::ForOp inner) {
  Operation *outer = inner->getParentOp();
  if (!isa<scf::ForOp, scf::WhileOp>(outer))
    return std::nullopt;
  if (auto whileOp = dyn_cast<scf::WhileOp>(outer))
    if (inner->getParentRegion() != &whileOp.getAfter())
      return std::nullopt;
  if (!llvm::any_of(ValueRange{inner.getLowerBound(), inner.getUpperBound(),
                               inner.getStep()},
                    [&](Value v) { return isDefinedInside(v, outer); }))
    return std::nullopt;
  // The barrier lives outside the warp_specialize op, or at kernel entry
  // without warp specialization (see runOnOperation), so the persistent loop
  // must be the only loop between it and the MMA loop.
  for (Operation *parent = outer->getParentOp();
       parent && !isa<ttg::WarpSpecializeOp, triton::FuncOp>(parent);
       parent = parent->getParentOp())
    if (isa<scf::ForOp, scf::WhileOp>(parent))
      return std::nullopt;

  if (auto forOp = dyn_cast<scf::ForOp>(outer)) {
    OpBuilder builder(outer);
    Value zero = arith::ConstantIntOp::create(builder, inner.getLoc(), 0, 64);
    IRRewriter rewriter(forOp);
    auto newLoop = cast<scf::ForOp>(*forOp.replaceWithAdditionalYields(
        rewriter, zero, /*replaceInitOperandUsages=*/false,
        [&](OpBuilder &b, Location loc, ArrayRef<BlockArgument> newArgs) {
          Value tripCount = computeClampedTripCount(b, loc, inner);
          return SmallVector<Value>{
              arith::AddIOp::create(b, loc, newArgs[0], tripCount)};
        }));
    return newLoop.getRegionIterArgs().back().getArgNumber();
  }

  BlockArgument afterArg = appendWhileCounter(
      cast<scf::WhileOp>(outer),
      [&](OpBuilder &b, Location loc, BlockArgument arg) -> Value {
        Value tripCount = computeClampedTripCount(b, loc, inner);
        return arith::AddIOp::create(b, loc, arg, tripCount);
      });
  return afterArg.getArgNumber();
}

// Without warp specialization the cross-CTA barrier lives for the whole
// kernel, so every scf.while around a 2-CTA MMA contributes to its phase.
// AutoWS gives persistent while loops an iteration counter; add one where it
// is missing.
static void addWhileIterationCounters(Operation *mma) {
  for (Operation *parent = mma->getParentOp();
       parent && !isa<triton::FuncOp>(parent); parent = parent->getParentOp()) {
    auto whileOp = dyn_cast<scf::WhileOp>(parent);
    if (!whileOp ||
        findWhileIterationCounter(whileOp, /*requireZeroInit=*/true))
      continue;
    BlockArgument counter = appendWhileCounter(
        whileOp, [](OpBuilder &b, Location loc, BlockArgument arg) -> Value {
          Value one = arith::ConstantIntOp::create(b, loc, 1, 64);
          return arith::AddIOp::create(b, loc, arg, one);
        });
    parent = counter.getOwner()->getParentOp();
  }
}

// MMA loop -> block argument number of its running iteration count in the
// enclosing persistent loop body (see addRunningIterCount).
using RunningIterCounts = DenseMap<Operation *, unsigned>;

// Linearized iteration index across the loops that execute within the lifetime
// of the barrier. phaseScope is the operation containing the barrier
// allocation; loops outside it reinitialize the barrier and must not
// contribute. Returns null when no enclosing loop contributes an index.
// With `requireExact`, refuse nests where the index can miss rendezvous
// instead of leaving them to a best-effort index. A refusal is an error unless
// `quiet`, in which case the caller falls back to another sync.
static FailureOr<Value>
computeLinearBarrierIter(OpBuilder &builder, Location loc, Operation *mma,
                         Operation *phaseScope, const RunningIterCounts &counts,
                         bool requireExact, bool quiet = false) {
  auto refuse = [&](const Twine &msg) -> FailureOr<Value> {
    if (quiet) {
      LDBG("2-CTA MMA sync at " << loc << ": " << msg.str());
      return failure();
    }
    return mma->emitError(msg);
  };
  if (auto inner = dyn_cast<scf::ForOp>(mma->getParentOp())) {
    auto it = counts.find(inner);
    if (it != counts.end() && phaseScope->isProperAncestor(inner)) {
      Value base = inner->getBlock()->getArgument(it->second);
      Value iter = computeLoopIterIndex(builder, loc, inner);
      return Value(arith::AddIOp::create(builder, loc, base, iter));
    }
  }
  Value linearIter;
  Value stride = arith::ConstantIntOp::create(builder, loc, 1, 64);
  // The scf.for whose trip count is the current stride.
  scf::ForOp strideLoop;
  for (Operation *parent = mma->getParentOp(); parent && parent != phaseScope;
       parent = parent->getParentOp()) {
    Value iter;
    Value tripCount;
    if (auto forOp = dyn_cast<scf::ForOp>(parent)) {
      iter = computeLoopIterIndex(builder, loc, forOp);
      tripCount = computeLoopTripCount(builder, loc, forOp);
    } else if (auto whileOp = dyn_cast<scf::WhileOp>(parent)) {
      // The rendezvous barriers start at phase 0, so only a zero-based counter
      // gives the right slot and phase. This also keeps the index on the same
      // counter the per-tile gate checks for.
      Value counter =
          findWhileIterationCounter(whileOp, /*requireZeroInit=*/true);
      if (!counter) {
        if (requireExact)
          return refuse(
              "2-CTA MMA sync: no iteration counter in an enclosing scf.while; "
              "the cross-CTA barrier phase cannot be derived");
        LDBG("Could not derive persistent while iteration for MMA at " << loc);
        break;
      }
      iter = castToI64(builder, loc, counter);
    } else {
      // A conditional region inside a loop can skip rendezvous that the
      // loop's iteration index still counts.
      if (requireExact && parent->getNumRegions() != 0) {
        for (Operation *above = parent->getParentOp();
             above && above != phaseScope; above = above->getParentOp())
          if (isa<scf::ForOp, scf::WhileOp>(above))
            return refuse(
                "2-CTA MMA sync: a conditional region inside an enclosing "
                "loop can skip rendezvous; the cross-CTA barrier phase cannot "
                "be derived");
      }
      continue;
    }

    // iter * stride counts the earlier rendezvous only if the inner loop runs
    // the same number of iterations in every iteration of this loop. A
    // varying count gives a wrong phase and a deadlocked CTA pair, so refuse
    // the nests addRunningIterCount does not handle.
    if (strideLoop &&
        llvm::any_of(ValueRange{strideLoop.getLowerBound(),
                                strideLoop.getUpperBound(),
                                strideLoop.getStep()},
                     [&](Value v) { return isDefinedInside(v, parent); }))
      return refuse(
          "2-CTA MMA sync: the trip count of an enclosing loop changes "
          "between iterations of an outer loop in an unsupported loop nest; "
          "the cross-CTA barrier phase cannot be derived");

    Value contribution = arith::MulIOp::create(builder, loc, iter, stride);
    linearIter = linearIter ? arith::AddIOp::create(builder, loc, contribution,
                                                    linearIter)
                                  .getResult()
                            : contribution;
    if (!tripCount) {
      // A while loop has no trip count to scale the outer loops by.
      if (requireExact)
        for (Operation *above = parent->getParentOp();
             above && above != phaseScope; above = above->getParentOp())
          if (isa<scf::ForOp, scf::WhileOp>(above))
            return refuse(
                "2-CTA MMA sync: an scf.while nested in another loop; the "
                "cross-CTA barrier phase cannot be derived");
      break;
    }
    stride = arith::MulIOp::create(builder, loc, stride, tripCount);
    strideLoop = cast<scf::ForOp>(parent);
  }

  return linearIter;
}

// Slot and phase for a `depth`-deep barrier array, matching how the operand
// SMEM buffers rotate: slot = iter % depth, phase = (iter / depth) & 1.
struct SlotAndPhase {
  Value slot;  // i32 in [0, depth)
  Value phase; // i32, 0 or 1
};

static SlotAndPhase computeSlotAndPhase(OpBuilder &builder, Location loc,
                                        Value linearIter, unsigned depth) {
  auto i32Ty = builder.getI32Type();
  if (!linearIter) {
    Value zero = arith::ConstantIntOp::create(builder, loc, 0, 32);
    return {zero, zero};
  }
  Value one = arith::ConstantIntOp::create(builder, loc, 1, 64);
  Value depthVal = arith::ConstantIntOp::create(builder, loc, depth, 64);
  Value slot = arith::RemUIOp::create(builder, loc, linearIter, depthVal);
  Value gen = arith::DivUIOp::create(builder, loc, linearIter, depthVal);
  Value phase = arith::AndIOp::create(builder, loc, gen, one);
  return {arith::TruncIOp::create(builder, loc, i32Ty, slot),
          arith::TruncIOp::create(builder, loc, i32Ty, phase)};
}

// Buffer count of the allocation behind `v`. Returns 0 when it is not a view
// into a buffer array -- i.e. a single, non-rotating buffer.
static unsigned getAllocDepth(Value v) {
  auto idxOp = mlir::getMemDescBufferIndex(v);
  if (!idxOp)
    return 0;

  // Finding memdesc_index establishes that this is a view into a buffer
  // array. Its source's leading dimension is the buffer depth.
  auto srcTy = cast<ttg::MemDescType>(idxOp.getSrc().getType());
  return srcTy.getShape().front();
}

// The cross-CTA barrier must rotate over as many slots as the MMA's operand
// SMEM buffers: the follower CTA can run ahead by up to that depth (its loads
// are gated on the leader's MMA releasing a slot), and a shallower barrier
// would let it lap the phase bit and deadlock the pair. Mirrors TLX, which
// allocates its 2-CTA barrier with NUM_SMEM_BUFFERS slots.
static unsigned getOperandPipelineDepth(ttng::MMAv5OpInterface mma) {
  // Floor of 1: operands that are not multi-buffered cannot be produced ahead,
  // so the follower cannot drift and a single slot is correct.
  unsigned depth = 1;
  auto consider = [&](Value v) { depth = std::max(depth, getAllocDepth(v)); };
  consider(mma.getA());
  consider(mma.getB());
  // The MMA's completion barriers are allocated at the same channel depth.
  for (Value bar : mma.getCompletionBarriers())
    consider(bar);

  // Cross-check the planner's own annotation when it is still present; they
  // are emitted together, so a mismatch means something rewrote one of them.
  if (auto idxOp = mlir::getMemDescBufferIndex(mma.getB())) {
    if (auto *allocOp = idxOp.getSrc().getDefiningOp()) {
      if (auto copies = allocOp->getAttrOfType<IntegerAttr>("buffer.copy")) {
        unsigned annotated = copies.getInt();
        if (annotated > depth) {
          // Should not happen (both are emitted from the planner's numCopies),
          // but trust the larger value: too few slots deadlocks the CTA pair.
          allocOp->emitWarning()
              << "buffer.copy=" << annotated << " exceeds allocation depth "
              << depth << "; 2-CTA sync uses buffer.copy";
          depth = annotated;
        }
      }
    }
  }
  return depth;
}

// The warp_specialize-wide set of values aliasing `base`: the value itself,
// or, for a partition argument, the capture and every partition's argument.
static SmallVector<Value> getCaptureAliases(Value base) {
  if (auto arg = dyn_cast<BlockArgument>(base))
    if (auto partOp = dyn_cast<ttg::WarpSpecializePartitionsOp>(
            arg.getOwner()->getParentOp())) {
      unsigned n = arg.getArgNumber();
      SmallVector<Value> aliases{partOp.getExplicitCaptures()[n]};
      for (Region &region : partOp.getPartitionRegions())
        aliases.push_back(region.getArgument(n));
      return aliases;
    }
  return {base};
}

// True when the barrier `bar` waits on completes cooperative 2-CTA TMA
// copies, i.e. it is the leader-side readiness barrier of an operand ring.
static bool isCooperativeTMABarrier(Value bar) {
  Value base = bar;
  if (auto view = base.getDefiningOp<ttg::MemDescIndexOp>())
    base = view.getSrc();
  SmallVector<Value> worklist = getCaptureAliases(base);
  while (!worklist.empty()) {
    Value v = worklist.pop_back_val();
    for (OpOperand &use : v.getUses()) {
      Operation *user = use.getOwner();
      if (isa<ttg::MemDescIndexOp, ttng::MapToRemoteBufferOp>(user)) {
        worklist.push_back(user->getResult(0));
        continue;
      }
      if (auto copy = dyn_cast<ttng::AsyncTMACopyGlobalToLocalOp>(user))
        if (copy.getBarrier() == v && copy.getTwoCta())
          return true;
    }
  }
  return false;
}

// True when the buffer behind a 2-CTA MMA operand is written only by
// cooperative 2-CTA TMA copies. Their transaction completes on the leader's
// barrier with both CTAs' bytes, so the leader's own wait already proves the
// follower's half has landed. Captures into warp_specialize partitions are
// followed into every partition's view of the same buffer.
static bool fedOnlyByCooperativeTMA(Value operand) {
  Value base = operand;
  while (Operation *def = base.getDefiningOp()) {
    if (!isa<ttg::MemDescTransOp, ttg::MemDescReshapeOp, ttg::MemDescSubsliceOp,
             ttg::MemDescIndexOp>(def))
      break;
    base = def->getOperand(0);
  }
  if (auto arg = dyn_cast<BlockArgument>(base))
    if (!isa<ttg::WarpSpecializePartitionsOp>(arg.getOwner()->getParentOp()))
      return false;
  SmallVector<Value> worklist = getCaptureAliases(base);
  DenseSet<Value> visited(worklist.begin(), worklist.end());
  bool sawWriter = false;
  while (!worklist.empty()) {
    Value v = worklist.pop_back_val();
    for (OpOperand &use : v.getUses()) {
      Operation *user = use.getOwner();
      if (isa<ttg::MemDescTransOp, ttg::MemDescReshapeOp,
              ttg::MemDescSubsliceOp, ttg::MemDescIndexOp>(user)) {
        worklist.push_back(user->getResult(0));
        continue;
      }
      if (auto copy = dyn_cast<ttng::AsyncTMACopyGlobalToLocalOp>(user)) {
        if (copy.getResult() != v || !copy.getTwoCta())
          return false;
        sawWriter = true;
        continue;
      }
      // A buffer captured into the partitions is also written through each
      // partition's block argument; check those writers too.
      if (auto partOp = dyn_cast<ttg::WarpSpecializePartitionsOp>(user)) {
        unsigned n = use.getOperandNumber();
        for (Region &region : partOp.getPartitionRegions())
          if (visited.insert(region.getArgument(n)).second)
            worklist.push_back(region.getArgument(n));
        continue;
      }
      if (isa<ttng::MMAv5OpInterface, ttg::LocalDeallocOp>(user))
        continue;
      return false;
    }
  }
  return sawWriter;
}

// True when `v` has the same value in every iteration of `loop`: it is defined
// outside, or computed inside only by pure ops from such values.
static bool isLoopInvariant(Value v, scf::ForOp loop) {
  if (!isDefinedInside(v, loop))
    return true;
  Operation *def = v.getDefiningOp();
  if (!def || def->getNumRegions() != 0 || !isMemoryEffectFree(def))
    return false;
  return llvm::all_of(def->getOperands(), [&](Value operand) {
    return isLoopInvariant(operand, loop);
  });
}

// True when the MMA's accumulator buffer is the same for the whole `loop`, so
// the wait that frees it comes before the loop.
static bool accumulatorChosenOutside(ttng::MMAv5OpInterface mma,
                                     scf::ForOp loop) {
  Value acc = mma.getAccumulator();
  if (auto view = acc.getDefiningOp<ttg::MemDescIndexOp>())
    return isLoopInvariant(view.getSrc(), loop) &&
           isLoopInvariant(view.getIndex(), loop);
  return !isDefinedInside(acc, loop);
}

// Insert the "arrive remote, wait local" cross-CTA sync ops before a 2-CTA
// MMA, or before `anchor` when given. The barrier must be allocated
// externally (before the containing loop if the MMA is in a loop).
//
// With `clusterBarrierFallback` (only outside warp specialization, where every
// thread of both CTAs reaches the MMA), a loop nest whose barrier phase cannot
// be derived gets a full cluster barrier before the MMA instead of an error.
static LogicalResult
insertSyncBeforeMMA(ttng::MMAv5OpInterface mma, Value barrierAlloc,
                    Operation *phaseScope, unsigned baseIdx, unsigned depth,
                    const RunningIterCounts &counts, bool requireExact,
                    Operation *anchor = nullptr,
                    bool clusterBarrierFallback = false) {
  MLIRContext *ctx = mma->getContext();
  Location loc = mma->getLoc();
  if (!anchor)
    anchor = mma;
  OpBuilder builder(anchor);
  auto i32Ty = builder.getI32Type();

  // This MMA owns `depth` consecutive slots starting at baseIdx, rotating with
  // its operand buffers so a follower CTA that runs ahead lands on a distinct
  // slot instead of lapping a single barrier's phase bit.
  // A null iteration means no enclosing loop contributes an index, so there is
  // a single rendezvous: slot 0, phase 0.
  FailureOr<Value> maybeLinearIter =
      computeLinearBarrierIter(builder, loc, anchor, phaseScope, counts,
                               requireExact, clusterBarrierFallback);
  if (failed(maybeLinearIter)) {
    if (!clusterBarrierFallback)
      return failure();
    // Each CTA waited for its own operand loads, so a cluster barrier also
    // tells the leader that the peer's tiles have landed.
    // As below, a register-written B half needs its fence before the arrive.
    if (mma->hasAttr(ttng::AttrTwoCTARegisterBName))
      ttng::FenceAsyncSharedOp::create(builder, loc, /*bCluster=*/true);
    ttng::ClusterArriveOp::create(builder, loc, /*relaxed=*/false);
    ttng::ClusterWaitOp::create(builder, loc);
    LDBG("Inserted cluster barrier before MMA at " << loc);
    return success();
  }
  Value linearIter = *maybeLinearIter;
  SlotAndPhase sp = computeSlotAndPhase(builder, loc, linearIter, depth);
  Value idx = arith::ConstantIntOp::create(builder, loc, baseIdx, 32);
  idx = arith::AddIOp::create(builder, loc, idx, sp.slot);
  Value barrierView =
      triton::createSingleBufferView(builder, barrierAlloc, idx);

  // Get CTA rank within the cluster.
  Value ctaRank = nvgpu::ClusterCTAIdOp::create(builder, loc, i32Ty);

  // Compute leader CTA rank: leader = ctaRank & ~1 (even-ranked CTA in the
  // pair). For a cluster with dims [2,1,1], CTA 0 is leader for CTAs {0,1}.
  Value negTwo = arith::ConstantIntOp::create(builder, loc, -2, 32);
  Value leaderRank = arith::AndIOp::create(builder, loc, ctaRank, negTwo);

  // Map barrier to leader CTA's shared memory via mapa instruction.
  // The result type uses SharedClusterMemorySpace to indicate it refers
  // to another CTA's shared memory.
  auto barrierDescType = cast<ttg::MemDescType>(barrierView.getType());
  auto remoteBarType = ttg::MemDescType::get(
      barrierDescType.getShape(), barrierDescType.getElementType(),
      barrierDescType.getEncoding(),
      ttng::SharedClusterMemorySpaceAttr::get(ctx),
      barrierDescType.getMutableMemory(), barrierDescType.getAllocShape());
  Value remoteBar = ttng::MapToRemoteBufferOp::create(
      builder, loc, remoteBarType, barrierView, leaderRank);

  // Order this CTA's generic writes of its split B half before the arrive that
  // lets the leader's MMA read it.
  if (mma->hasAttr(ttng::AttrTwoCTARegisterBName))
    ttng::FenceAsyncSharedOp::create(builder, loc, /*bCluster=*/true);

  // Both CTAs arrive on leader's barrier (count=1 each, total=2).
  ttng::ArriveBarrierOp::create(builder, loc, remoteBar, /*count=*/1u);

  // Only leader CTA waits: pred = (ctaRank % 2 == 0).
  Value two = arith::ConstantIntOp::create(builder, loc, 2, 32);
  Value zero = arith::ConstantIntOp::create(builder, loc, 0, 32);
  Value ctaMod2 = arith::RemUIOp::create(builder, loc, ctaRank, two);
  Value isLeader = arith::CmpIOp::create(builder, loc, arith::CmpIPredicate::eq,
                                         ctaMod2, zero);

  // Leader waits on LOCAL barrier (not the remote-mapped one).
  // PTX mbarrier.try_wait only supports .shared (local), not .shared::cluster.
  // The local barrier IS the leader's barrier — both CTAs arrived on it via
  // the remote mapping, so the leader can wait on it locally.
  ttng::WaitBarrierOp::create(builder, loc, barrierView, sp.phase, isLeader);

  LDBG("Inserted cross-CTA sync before MMA at " << loc);
  return success();
}

// The peer CTA arrives on these barriers remotely, so they must be initialized
// before the kernel-entry cluster rendezvous: an init next to the MMA can race
// the peer's first remote arrival, which is then lost (deadlock).
static Value createEntryBarrierAlloc(Operation *anyOp, unsigned numBarriers) {
  auto funcOp = anyOp->getParentOfType<triton::FuncOp>();
  Block &entry = funcOp.getBody().front();
  ImplicitLocOpBuilder rewriter(funcOp.getLoc(), &entry, entry.begin());
  Value barrierAlloc =
      triton::createScalarAlloc(rewriter, rewriter.getI64Type(), numBarriers);
  for (unsigned i = 0; i < numBarriers; ++i) {
    Value view = triton::createSingleBufferView(rewriter, barrierAlloc, i);
    ttng::InitBarrierOp::create(rewriter, view, /*arriveCount=*/2);
  }
  rewriter.setInsertionPoint(entry.getTerminator());
  for (unsigned i = 0; i < numBarriers; ++i) {
    Value view = triton::createSingleBufferView(rewriter, barrierAlloc, i);
    ttng::InvalBarrierOp::create(rewriter, view);
  }
  ttg::LocalDeallocOp::create(rewriter, barrierAlloc);
  return barrierAlloc;
}

struct Insert2CTASync : public impl::NVGPUInsert2CTASyncBase<Insert2CTASync> {

  void runOnOperation() override {
    ModuleOp moduleOp = getOperation();

    if (!ttg::isPhysicalCluster(moduleOp))
      return;

    // Skip TLX kernels — they manage their own cross-CTA sync via
    // explicit barrier ops in the kernel.
    if (moduleOp->hasAttr("tlx.has_tlx_ops"))
      return;

    // Collect 2-CTA MMA ops that need cross-CTA sync insertion.
    SmallVector<ttng::MMAv5OpInterface> twoCTAMMAOps;
    moduleOp->walk([&](ttng::MMAv5OpInterface mma) {
      if (mma.getTwoCtas())
        twoCTAMMAOps.push_back(mma);
    });

    if (twoCTAMMAOps.empty())
      return;

    // Outside warp specialization, a loop nest whose barrier phase cannot be
    // derived falls back to a cluster barrier. That only matches the leader's
    // rendezvous when the cluster is exactly one CTA pair.
    bool singlePairCluster = ttg::lookupPhysicalNumCTAs(moduleOp) == 2;

    // Rewrite persistent loops before anything below keys ops by loop.
    RunningIterCounts counts;
    for (auto mma : twoCTAMMAOps) {
      auto inner = dyn_cast<scf::ForOp>(mma->getParentOp());
      if (!inner || counts.count(inner))
        continue;
      if (std::optional<unsigned> argNo = addRunningIterCount(inner))
        counts[inner] = *argNo;
    }
    for (auto mma : twoCTAMMAOps) {
      if (mma->getParentOfType<ttg::WarpSpecializeOp>() ||
          counts.count(mma->getParentOp()))
        continue;
      addWhileIterationCounters(mma);
    }

    LDBG("Found " << twoCTAMMAOps.size() << " 2-CTA MMA ops");

    // Group MMAs by their containing scf.for loop. Allocate one cross-CTA
    // barrier slot per MMA in each loop.
    DenseMap<Operation *, SmallVector<ttng::MMAv5OpInterface>> loopToMMAs;
    SmallVector<ttng::MMAv5OpInterface> nonLoopMMAs;

    for (auto mma : twoCTAMMAOps) {
      auto forOp = mma->getParentOfType<scf::ForOp>();
      if (forOp)
        loopToMMAs[forOp.getOperation()].push_back(mma);
      else
        nonLoopMMAs.push_back(mma);
    }

    // Helper: check if an op is inside the default region of a
    // WarpSpecializeOp (as opposed to a partition region).
    auto isInDefaultRegion = [](Operation *op,
                                ttg::WarpSpecializeOp wsOp) -> bool {
      Region *defaultRegion = &wsOp.getDefaultRegion();
      return defaultRegion->isAncestor(op->getParentRegion());
    };

    // Process MMAs inside loops.
    for (auto &[loopOp, mmas] : loopToMMAs) {
      auto forOp = cast<scf::ForOp>(loopOp);

      // Allocate cross-CTA barrier. In the post-WS path (Meta WS),
      // the loop is nested inside a WarpSpecializeOp. The barrier
      // alloc+init must be placed BEFORE the WarpSpecializeOp (so thread 0
      // from the producer warp group initializes it).
      Value barrierAlloc;
      Operation *phaseScope;
      // Each MMA gets `depth` consecutive slots, where depth is its operand
      // pipeline depth: that is the furthest a follower CTA can drift.
      SmallVector<unsigned> depths;
      unsigned numBarriers = 0;
      for (auto mma : mmas) {
        unsigned d = getOperandPipelineDepth(mma);
        depths.push_back(d);
        numBarriers += d;
      }
      auto wsOp = forOp->getParentOfType<ttg::WarpSpecializeOp>();
      // When every MMA in the K loop is an unscaled MMA reading only
      // cooperative TMA tiles, the operand handoff needs no rendezvous. One per
      // K loop entry (tile) of a K loop nested in a tile loop (an scf.for, or
      // the scf.while of a dynamic persistent / CLC schedule) still orders the
      // leader's MMAs after the follower's accumulator is free, so the
      // accumulator must be selected outside the K loop.
      // Under an scf.while tile loop the per-tile index comes from the
      // while's zero-based +1 iteration counter (the accumulator counter
      // AutoWS threads through a persistent loop); without one, every tile
      // would reuse slot 0 and phase 0, so keep the per-step rendezvous.
      auto whileTileLoop = dyn_cast_or_null<scf::WhileOp>(forOp->getParentOp());
      bool tileLoopOk =
          isa_and_nonnull<scf::ForOp>(forOp->getParentOp()) ||
          (whileTileLoop &&
           forOp->getParentRegion() == &whileTileLoop.getAfter() &&
           findWhileIterationCounter(whileTileLoop, /*requireZeroInit=*/true));
      bool perTile = wsOp && tileLoopOk &&
                     llvm::all_of(mmas, [&](ttng::MMAv5OpInterface mma) {
                       return isa<ttng::TCGen5MMAOp>(mma.getOperation()) &&
                              mma->getParentOp() == forOp &&
                              accumulatorChosenOutside(mma, forOp) &&
                              fedOnlyByCooperativeTMA(mma.getA()) &&
                              fedOnlyByCooperativeTMA(mma.getB());
                     });
      // Every wait in the K loop must be an operand-readiness wait (or the
      // tagged relay): any other one, such as an accumulator wait, would sit
      // after the per-tile rendezvous. WS gives each channel its own barrier
      // array, so checking the barrier's allocation is enough. An untagged
      // remote arrive is a relay that still needs the per-step rendezvous.
      if (perTile)
        forOp.walk([&](Operation *op) {
          if (op->hasAttr(ttng::AttrTwoCTARelayName))
            return;
          if (auto wait = dyn_cast<ttng::WaitBarrierOp>(op))
            if (!isCooperativeTMABarrier(wait.getAlloc()))
              perTile = false;
          if (auto arrive = dyn_cast<ttng::ArriveBarrierOp>(op))
            if (isa<ttng::SharedClusterMemorySpaceAttr>(
                    arrive.getAlloc().getType().getMemorySpace()))
              perTile = false;
        });
      // AutoWS's tagged relay must sit directly in this K loop; a peeled or
      // nested copy would keep a per-step rendezvous that relies on it.
      if (perTile) {
        Region *region = forOp->getParentRegion();
        while (!isa<ttg::WarpSpecializePartitionsOp, ttg::WarpSpecializeOp>(
            region->getParentOp()))
          region = region->getParentOp()->getParentRegion();
        region->walk([&](Operation *op) {
          if (op->hasAttr(ttng::AttrTwoCTARelayName) &&
              op->getParentOp() != forOp)
            perTile = false;
        });
      }
      // The follower arrives for a tile once its own accumulator buffer is
      // free, so it can run ahead of the leader by the accumulator depth.
      if (perTile)
        for (auto mma : mmas)
          numBarriers =
              std::max({numBarriers, 2u, getAllocDepth(mma.getAccumulator())});
      if (!wsOp) {
        // No warp specialization: allocate at kernel entry (see
        // createEntryBarrierAlloc), so the phase counts every enclosing loop.
        barrierAlloc = createEntryBarrierAlloc(forOp, numBarriers);
        phaseScope = forOp->getParentOfType<triton::FuncOp>();
      } else if (isInDefaultRegion(mmas[0], wsOp)) {
        // Post-WS path, MMA in default region: The default region can
        // implicitly capture values defined before the WarpSpecializeOp,
        // so no explicit capture is needed. Just allocate+init before wsOp
        // and inval+dealloc after.
        Location loc = wsOp->getLoc();
        ImplicitLocOpBuilder rewriter(loc, wsOp);
        barrierAlloc = triton::createScalarAlloc(
            rewriter, rewriter.getI64Type(), numBarriers);
        for (unsigned i = 0; i < numBarriers; ++i) {
          Value initView =
              triton::createSingleBufferView(rewriter, barrierAlloc, i);
          rewriter.create<ttng::InitBarrierOp>(initView, /*arriveCount=*/2);
        }

        // Inval and dealloc AFTER the WarpSpecializeOp.
        rewriter.setInsertionPointAfter(wsOp);
        for (unsigned i = 0; i < numBarriers; ++i) {
          Value invalView =
              triton::createSingleBufferView(rewriter, barrierAlloc, i);
          rewriter.create<ttng::InvalBarrierOp>(invalView);
        }
        rewriter.create<ttg::LocalDeallocOp>(barrierAlloc);
        // The peer arrives on these barriers remotely: initialize them in the
        // entry block even when the specialization follows an early return.
        Operation *insertAfter = nullptr;
        triton::moveBarrierInitsToEntryBlock(barrierAlloc, insertAfter);
        phaseScope = wsOp->getParentOp();
      } else {
        // Post-WS path, MMA in a partition region (IsolatedFromAbove):
        // Must capture the barrier explicitly into the partition.
        Location loc = wsOp->getLoc();
        ImplicitLocOpBuilder rewriter(loc, wsOp);
        barrierAlloc = triton::createScalarAlloc(
            rewriter, rewriter.getI64Type(), numBarriers);
        for (unsigned i = 0; i < numBarriers; ++i) {
          Value initView =
              triton::createSingleBufferView(rewriter, barrierAlloc, i);
          rewriter.create<ttng::InitBarrierOp>(initView, /*arriveCount=*/2);
        }

        // Inval and dealloc AFTER the WarpSpecializeOp.
        rewriter.setInsertionPointAfter(wsOp);
        for (unsigned i = 0; i < numBarriers; ++i) {
          Value invalView =
              triton::createSingleBufferView(rewriter, barrierAlloc, i);
          rewriter.create<ttng::InvalBarrierOp>(invalView);
        }
        rewriter.create<ttg::LocalDeallocOp>(barrierAlloc);
        // The peer arrives on these barriers remotely: initialize them in the
        // entry block even when the specialization follows an early return.
        Operation *insertAfter = nullptr;
        triton::moveBarrierInitsToEntryBlock(barrierAlloc, insertAfter);

        // Capture barrier into WarpSpecializeOp partition regions.
        auto partOp = wsOp.getPartitionOp();
        partOp->insertOperands(partOp->getNumOperands(), barrierAlloc);
        Value capturedBarrier;
        for (Region *region : wsOp.getPartitionRegions()) {
          BlockArgument arg = region->addArgument(barrierAlloc.getType(), loc);
          if (region->isAncestor(mmas[0]->getParentRegion()))
            capturedBarrier = arg;
        }
        assert(capturedBarrier && "MMA not found in any partition region");
        barrierAlloc = capturedBarrier;
        phaseScope = wsOp->getParentOp();
      }

      if (perTile) {
        LDBG("  cooperative operands: one rendezvous per K loop entry");
        // AutoWS's per-step relay only gated the follower for the per-step
        // rendezvous; without it the follower needs no readiness signal.
        SmallVector<Operation *> relay;
        for (Operation &op : forOp.getBody()->without_terminator())
          if (op.hasAttr(ttng::AttrTwoCTARelayName))
            relay.push_back(&op);
        for (Operation *op : relay)
          op->erase();
        if (failed(insertSyncBeforeMMA(mmas.front(), barrierAlloc, phaseScope,
                                       /*baseIdx=*/0, /*depth=*/numBarriers,
                                       RunningIterCounts(),
                                       /*requireExact=*/false, forOp)))
          return signalPassFailure();
        continue;
      }

      unsigned baseIdx = 0;
      for (auto [mma, depth] : llvm::zip(mmas, depths)) {
        LDBG("  MMA slots [" << baseIdx << ", " << baseIdx + depth << ")");
        if (failed(insertSyncBeforeMMA(mma, barrierAlloc, phaseScope, baseIdx,
                                       depth, counts, /*requireExact=*/!wsOp,
                                       /*anchor=*/nullptr,
                                       /*clusterBarrierFallback=*/!wsOp &&
                                           singlePairCluster)))
          return signalPassFailure();
        baseIdx += depth;
      }
    }

    // Process standalone MMAs (rare: single-iteration epilogue).
    for (auto mma : nonLoopMMAs) {
      Value barrierAlloc;
      Operation *phaseScope;
      auto wsOp = mma->getParentOfType<ttg::WarpSpecializeOp>();
      if (wsOp) {
        // A software-pipelined loop can leave prologue/epilogue MMA copies
        // directly in a partition region.  They still need a barrier created
        // at kernel-entry scope; a partition-local init can race a peer CTA's
        // first remote arrival. Find the top-level operation containing the
        // WarpSpecializeOp so a surrounding loop, when present, is included in
        // the barrier lifetime.
        Location loc = wsOp->getLoc();
        Operation *lifetimeAnchor = wsOp;
        auto funcOp = wsOp->getParentOfType<triton::FuncOp>();
        while (lifetimeAnchor->getParentOp() != funcOp)
          lifetimeAnchor = lifetimeAnchor->getParentOp();
        barrierAlloc = triton::createBarrierAlloc(
            lifetimeAnchor, /*numBarriers=*/1, /*arriveCount=*/2);
        Operation *insertAfter = nullptr;
        triton::moveBarrierInitsToEntryBlock(barrierAlloc, insertAfter);
        phaseScope = lifetimeAnchor->getParentOp();

        if (!isInDefaultRegion(mma, wsOp)) {
          auto partOp = wsOp.getPartitionOp();
          partOp->insertOperands(partOp->getNumOperands(), barrierAlloc);
          Value capturedBarrier;
          for (Region *region : wsOp.getPartitionRegions()) {
            BlockArgument arg =
                region->addArgument(barrierAlloc.getType(), loc);
            if (region->isAncestor(mma->getParentRegion()))
              capturedBarrier = arg;
          }
          assert(capturedBarrier && "MMA not found in any partition region");
          barrierAlloc = capturedBarrier;
        }
      } else {
        barrierAlloc = createEntryBarrierAlloc(mma, /*numBarriers=*/1);
        phaseScope = mma->getParentOfType<triton::FuncOp>();
      }
      if (failed(insertSyncBeforeMMA(mma, barrierAlloc, phaseScope,
                                     /*baseIdx=*/0, /*depth=*/1, counts,
                                     /*requireExact=*/!wsOp, /*anchor=*/nullptr,
                                     /*clusterBarrierFallback=*/!wsOp &&
                                         singlePairCluster)))
        return signalPassFailure();
    }
  }
};

} // anonymous namespace
