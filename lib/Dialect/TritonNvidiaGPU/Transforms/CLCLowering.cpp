// CLC (Cluster Launch Control) tile-scheduler lowering.
//
// Implements Stages 1, 2 and 4 of the design in
// docs/design/triton-clc-tile-scheduler.md:
//
//   Stage 1 (clc-split):        ttng.clc_advance -> ttng.clc_try_cancel_async
//                               (-> !ttg.async.token) + ttng.clc_read
//   Stage 2 (clc-hoist):        promote ttng.clc_try_cancel_async to the top of
//                               its block so the CLC latency overlaps compute
//                               (or to just after a long K loop)
//   Stage 4 (clc-materialize):  token form -> response buffer + completion
//                               mbarrier + low-level try_cancel/expect (issue)
//                               and wait/load/decode (read), with a
//                               loop-carried phase. Explicit clusters also get
//                               an empty barrier that guards response reuse.
//
// Stage 3 (AutoWS handling) is intentionally NOT here; it lands in a follow-up
// branch and slots between Stage 2 and Stage 4. The CUDA-style ctas_per_cga
// path is supported because it keeps num-ctas == 1 and assigns a distinct
// program id to each CTA. Triton's num-ctas > 1 path remains unsupported.
//
// The separate upstream clc=True path below lowers clc_try_cancel_sync to
// low-level CLC for a single, unclustered CTA. It does not use these scheduler
// stages; it can coexist with upstream warp specialization, but not Meta
// AutoWS.

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/RegionUtils.h"
#include "third_party/nvidia/include/Dialect/NVGPU/IR/Dialect.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/Triton/IR/DiscardableAttributes.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/Transforms/Partition.h"
#include "triton/Dialect/TritonGPU/Transforms/PipeliningUtility.h"
#include "triton/Dialect/TritonGPU/Transforms/Utility.h"
#include "triton/Dialect/TritonNvidiaGPU/IR/Dialect.h"
#include "triton/Dialect/TritonNvidiaGPU/Transforms/Passes.h"
#include "triton/Tools/Sys/GetEnv.h"

namespace mlir {
namespace triton {
namespace nvidia_gpu {

#define GEN_PASS_DEF_TRITONNVIDIAGPUCLCSPLITPASS
#define GEN_PASS_DEF_TRITONNVIDIAGPUCLCHOISTPASS
#define GEN_PASS_DEF_TRITONNVIDIAGPUCLCMATERIALIZEPASS
#define GEN_PASS_DEF_TRITONNVIDIAGPULOWERCLCPASS
#include "triton/Dialect/TritonNvidiaGPU/Transforms/Passes.h.inc"

namespace ttg = triton::gpu;
namespace ttng = ::mlir::triton::nvidia_gpu;

namespace {

// A CLC response is 16 bytes; the low-level ops require a rank-1 memdesc of
// exactly 2 x i64 (see verifyCLCResultMemdesc).
constexpr int kClcResponseBytes = 16;

int getExplicitClusterSize(ModuleOp mod) {
  if (ttg::TritonGPUDialect::getNumCTAs(mod) != 1)
    return 1;
  auto dims = ttg::TritonGPUDialect::getClusterDims(mod);
  return dims[0] * dims[1] * dims[2];
}

Value createClcResponseAlloc(OpBuilder &b, Location loc) {
  MLIRContext *ctx = b.getContext();
  auto cga = ttg::CGAEncodingAttr::get1CTALayout(ctx, /*rank=*/1);
  SmallVector<unsigned> order{0};
  Attribute enc = ttg::SwizzledSharedEncodingAttr::get(
      ctx, /*vec=*/1, /*perPhase=*/1, /*maxPhase=*/1, order, cga);
  auto memSpace = ttg::SharedMemorySpaceAttr::get(ctx);
  auto ty = ttg::MemDescType::get({2}, b.getI64Type(), enc, memSpace,
                                  /*mutableMemory=*/true);
  return ttg::LocalAllocOp::create(b, loc, ty);
}

//===--------------------------------------------------------------------===//
// Stage 1 - split clc_advance into the token form.
//===--------------------------------------------------------------------===//
struct CLCSplitPass
    : public impl::TritonNvidiaGPUCLCSplitPassBase<CLCSplitPass> {
  void runOnOperation() override {
    ModuleOp mod = getOperation();
    // clc=True runs this pass once, before ToCLC, with a one-shot marker. Do
    // not let the upstream conversion consume a kernel that already uses any
    // fbtriton CLC op (whether high-level or low-level). The normal split pass
    // later in the pipeline remains unchanged for tl.clc_tile_scheduler().
    if (mod->hasAttr("ttg.verify-clc-opt-in")) {
      bool foundCLC = false;
      mod.walk([&](Operation *op) {
        if (foundCLC)
          return;
        if (isa<CLCTryCancelSyncOp, CLCTryCancelOp, CLCLoadResultOp,
                CLCIsCanceledOp, CLCGetProgramIdOp, CLCAdvanceOp,
                CLCTryCancelAsyncOp, CLCReadOp>(op)) {
          op->emitError("clc=True cannot be combined with existing CLC ops; "
                        "use tl.clc_tile_scheduler() instead");
          foundCLC = true;
        }
      });
      if (foundCLC)
        return signalPassFailure();
      mod->removeAttr("ttg.verify-clc-opt-in");
      return;
    }

    MLIRContext *ctx = &getContext();
    auto tokTy = ttg::AsyncTokenType::get(ctx);
    SmallVector<Type> readTys{
        IntegerType::get(ctx, 1), IntegerType::get(ctx, 32),
        IntegerType::get(ctx, 32), IntegerType::get(ctx, 32)};
    getOperation().walk([&](CLCAdvanceOp adv) {
      OpBuilder b(adv);
      auto issue = CLCTryCancelAsyncOp::create(b, adv.getLoc(), tokTy);
      auto read = CLCReadOp::create(b, adv.getLoc(), readTys,
                                    ValueRange{issue.getToken()});
      adv->replaceAllUsesWith(read->getResults());
      adv->erase();
    });
  }
};

//===--------------------------------------------------------------------===//
// Stage 2 - hoist clc_try_cancel_async to overlap the CLC latency.
//
// clc_try_cancel_async has no operands, so within its block it can move to the
// front freely; that places the issue above the tile's compute (loop-body top)
// so the request resolves while the tile is computed. The move is restricted to
// the persistent-loop body (the scf.while after-region), the only block whose
// front is a safe issue point -- an arbitrary block's front may hold required
// setup. TODO: cross-basic-block hoisting / unification (e.g. clc_advance in
// both arms of an if/else) is a follow-up; see the design doc.
//
// A tile whose K loop is long gets the issue right after that loop instead. A
// claim fails while a higher-priority kernel (e.g. NCCL) is pending, and the
// CTA then exits after its current tile. Issued at the top of a long tile, the
// claim commits every CTA that starts a tile in that window to exiting a whole
// tile later, and a CTA launched onto a freed SM claims a second tile at once,
// before the other freed SMs get one. Issued after the K loop, the claim
// overlaps the epilogue (and, under AutoWS, the MMAs the loads run ahead of).
// TRITON_CLC_LATE_ISSUE_MIN_K_STEPS sets the K loop length (default 128; 0
// always issues at the top); small tiles lose 1-3% alone at 16-64 steps. Only
// warp-specialized loops get it: without a load partition running ahead, the
// round trip is exposed.
//===--------------------------------------------------------------------===//
static int64_t getLateIssueMinKSteps() {
  std::string env =
      triton::tools::getStrEnv("TRITON_CLC_LATE_ISSUE_MIN_K_STEPS");
  int64_t steps = 128;
  if (!env.empty() && StringRef(env).getAsInteger(10, steps))
    return 128;
  return steps;
}

// The last scf.for before `issue` in its block that holds exactly one MMA (a
// GEMM K loop; FA's KV loop has two and little slack to hide the claim) and
// runs at least `minSteps` iterations (constant bounds only), or null.
static scf::ForOp findLongKLoop(Operation *issue, int64_t minSteps) {
  if (minSteps <= 0)
    return nullptr;
  for (Operation *op = issue->getPrevNode(); op; op = op->getPrevNode()) {
    auto forOp = dyn_cast<scf::ForOp>(op);
    if (!forOp)
      continue;
    auto lb = getConstantIntValue(forOp.getLowerBound());
    auto ub = getConstantIntValue(forOp.getUpperBound());
    auto step = getConstantIntValue(forOp.getStep());
    if (!lb || !ub || !step || *step <= 0 ||
        (*ub - *lb + *step - 1) / *step < minSteps)
      continue;
    int numMMAs = 0;
    forOp->walk([&](DotOpInterface) { ++numMMAs; });
    if (numMMAs == 1)
      return forOp;
  }
  return nullptr;
}

struct CLCHoistPass
    : public impl::TritonNvidiaGPUCLCHoistPassBase<CLCHoistPass> {
  void runOnOperation() override {
    int64_t minSteps = getLateIssueMinKSteps();
    getOperation().walk([&](CLCTryCancelAsyncOp issue) {
      Block *blk = issue->getBlock();
      auto whileOp = dyn_cast<scf::WhileOp>(blk->getParentOp());
      if (!whileOp || blk != &whileOp.getAfter().front())
        return;
      scf::ForOp kLoop = whileOp->hasAttr(kWarpSpecializeAttrName)
                             ? findLongKLoop(issue, minSteps)
                             : nullptr;
      if (kLoop) {
        issue->moveAfter(kLoop);
        return;
      }
      if (&blk->front() != issue.getOperation())
        issue->moveBefore(&blk->front());
    });
  }
};

//===--------------------------------------------------------------------===//
// Stage 4 - materialize the token form into mbarrier ops.
//===--------------------------------------------------------------------===//
struct CLCMaterializePass
    : public impl::TritonNvidiaGPUCLCMaterializePassBase<CLCMaterializePass> {
  void runOnOperation() override {
    ModuleOp mod = getOperation();

    // Triton's num-ctas path gives one program id to the whole cluster. CLC
    // currently supports either a single CTA or the CUDA-style ctas_per_cga
    // path, where num-ctas stays 1 and ttg.cluster-dim-* describes the physical
    // cluster whose CTAs each have their own program id.
    if (ttg::TritonGPUDialect::getNumCTAs(mod) != 1) {
      bool hasCLC = false;
      mod.walk([&](Operation *op) {
        if (isa<CLCTryCancelAsyncOp, CLCReadOp, CLCAdvanceOp>(op))
          hasCLC = true;
      });
      if (hasCLC) {
        mod.emitError("CLC tile scheduler does not support Triton's num-ctas "
                      "cluster semantics; use num-ctas == 1, optionally with "
                      "explicit ctas_per_cga cluster dimensions");
        return signalPassFailure();
      }
      return;
    }

    SmallVector<CLCReadOp> reads;
    mod.walk([&](CLCReadOp read) { reads.push_back(read); });
    for (CLCReadOp read : reads)
      if (failed(materialize(read)))
        return signalPassFailure();
  }

  LogicalResult materialize(CLCReadOp read) {
    auto issue = read.getToken().getDefiningOp<CLCTryCancelAsyncOp>();
    if (!issue)
      return read.emitError("clc_read token is not from clc_try_cancel_async");

    auto whileOp = read->getParentOfType<scf::WhileOp>();
    if (!whileOp || issue->getParentOfType<scf::WhileOp>() != whileOp)
      return read.emitError("CLC fetch must live in a single persistent "
                            "scf.while (Stage 3 / cross-region CLC not yet "
                            "supported in this branch)");

    Location loc = read.getLoc();
    OpBuilder b(whileOp);
    Type i32 = b.getI32Type();
    int clusterSize = getExplicitClusterSize(read->getParentOfType<ModuleOp>());

    // Loop-carried phase, initialized to 0.
    Value zero =
        arith::ConstantIntOp::create(b, loc, /*value=*/0, /*width=*/32);
    scf::WhileOp newLoop =
        replaceWhileOpWithNewSignature(b, whileOp, {zero}, {i32});
    whileOp->erase();

    // Response buffer + completion mbarrier, allocated before the loop. When
    // AutoWS has already placed the loop in a worker partition, hoist the
    // clustered CLC *allocations* before the enclosing specialization. Only the
    // allocations move -- the tile-id computation and every other CLC op stay
    // inside the loop. Besides extending the allocations' lifetime across the
    // specialized loop, this keeps the cluster init rendezvous outside the
    // partition: cluster sync nested in a WS partition is only executed by that
    // partition's warps and would deadlock.
    Operation *allocAnchor = newLoop;
    bool hoistedBeforeWarpSpecialize = false;
    if (clusterSize > 1)
      if (auto ws = newLoop->getParentOfType<ttg::WarpSpecializeOp>()) {
        allocAnchor = ws;
        hoistedBeforeWarpSpecialize = true;
      }
    b.setInsertionPoint(allocAnchor);
    Value resp = createClcResponseAlloc(b, loc);
    Value barAlloc = createBarrierAlloc(allocAnchor, /*numBarriers=*/1);
    Value bar = createSingleBufferView(b, barAlloc, 0);
    Value emptyBar;
    if (clusterSize > 1) {
      Value emptyBarAlloc =
          createBarrierAlloc(allocAnchor, /*numBarriers=*/1, clusterSize);
      emptyBar = createSingleBufferView(b, emptyBarAlloc, 0);

      // The CLC response is multicast to every CTA's completion barrier, and
      // every CTA later arrives on rank zero's empty barrier through cluster
      // shared memory. Barriers hoisted before AutoWS are published by the
      // backend's entry init fence and cluster rendezvous, which only covers
      // the entry block, so move their inits there; adding another rendezvous
      // here would omit worker warps and deadlock. Non-WS/nested allocations
      // still need an explicit publication point.
      if (hoistedBeforeWarpSpecialize) {
        Operation *insertAfter = nullptr;
        moveBarrierInitsToEntryBlock(barAlloc, insertAfter);
        moveBarrierInitsToEntryBlock(emptyBarAlloc, insertAfter);
      } else {
        FenceMBarrierInitReleaseClusterOp::create(b, loc);
        ClusterArriveOp::create(b, loc, /*relaxed=*/false);
        ClusterWaitOp::create(b, loc);
      }
    }

    // Forward the phase from the before-region into the after-region and read
    // it back as the wait phase.
    Value phaseBefore = newLoop.getBeforeArguments().back();
    Value phaseAfter = newLoop.getAfterArguments().back();
    auto condOp =
        cast<scf::ConditionOp>(newLoop.getBefore().front().getTerminator());
    condOp.getArgsMutable().append(phaseBefore);

    // Materialize the issue: barrier_expect + clc_try_cancel.
    OpBuilder ib(issue);
    if (emptyBar) {
      // The first wait passes immediately because an initialized mbarrier has
      // phase 0. Later waits block until every CTA has consumed the previous
      // multicast response and arrived on the lead CTA's empty barrier.
      Value rank =
          mlir::triton::nvgpu::ClusterCTAIdOp::create(ib, issue.getLoc(), i32);
      Value zero = arith::ConstantIntOp::create(ib, issue.getLoc(), 0, 32);
      Value isLeader = arith::CmpIOp::create(
          ib, issue.getLoc(), arith::CmpIPredicate::eq, rank, zero);
      Value one = arith::ConstantIntOp::create(ib, issue.getLoc(), 1, 32);
      Value emptyPhase =
          arith::XOrIOp::create(ib, issue.getLoc(), phaseAfter, one);
      WaitBarrierOp::create(ib, issue.getLoc(), emptyBar, emptyPhase, isLeader);
    }
    Value pred = arith::ConstantIntOp::create(ib, issue.getLoc(), /*value=*/1,
                                              /*width=*/1);
    BarrierExpectOp::create(ib, issue.getLoc(), bar, kClcResponseBytes, pred);
    CLCTryCancelOp::create(ib, issue.getLoc(), resp, bar);

    // Materialize the read: wait_barrier + clc_load_result + decode.
    OpBuilder rb(read);
    WaitBarrierOp::create(rb, loc, bar, phaseAfter);
    Value clcResult = CLCLoadResultOp::create(rb, loc, resp);
    Value isValid = CLCIsCanceledOp::create(rb, loc, clcResult);
    Value x = CLCGetProgramIdOp::create(rb, loc, clcResult, 0);
    Value y = CLCGetProgramIdOp::create(rb, loc, clcResult, 1);
    Value z = CLCGetProgramIdOp::create(rb, loc, clcResult, 2);
    if (emptyBar) {
      // Remote mbarrier waits are illegal, so all CTAs arrive on rank zero's
      // empty barrier and only rank zero waits on its local view above. Skip
      // the final arrival when cancellation failed because the loop exits and
      // the response storage will not be reused.
      // TODO: Represent this response-buffer release with an explicit op that
      // links resp and emptyBar, then let ProxyFenceInsertion place the fence.
      FenceAsyncSharedOp::create(rb, loc, /*bCluster=*/false);
      Value zero = arith::ConstantIntOp::create(rb, loc, 0, 32);
      auto emptyBarTy = cast<ttg::MemDescType>(emptyBar.getType());
      auto remoteBarTy = ttg::MemDescType::get(
          emptyBarTy.getShape(), emptyBarTy.getElementType(),
          emptyBarTy.getEncoding(),
          SharedClusterMemorySpaceAttr::get(rb.getContext()),
          emptyBarTy.getMutableMemory(), emptyBarTy.getAllocShape());
      Value remoteEmptyBar =
          MapToRemoteBufferOp::create(rb, loc, remoteBarTy, emptyBar, zero);
      ArriveBarrierOp::create(rb, loc, remoteEmptyBar, /*count=*/1, isValid);
    }
    read->replaceAllUsesWith(ValueRange{isValid, x, y, z});
    read->erase();
    issue->erase();

    // Toggle the phase once per iteration in the loop yield.
    auto yieldOp =
        cast<scf::YieldOp>(newLoop.getAfter().front().getTerminator());
    OpBuilder yb(yieldOp);
    Value one = arith::ConstantIntOp::create(yb, yieldOp.getLoc(), /*value=*/1,
                                             /*width=*/32);
    Value toggled =
        arith::XOrIOp::create(yb, yieldOp.getLoc(), phaseAfter, one);
    yieldOp.getResultsMutable().append(toggled);

    // Worker partition regions are isolated from above. Thread the hoisted CLC
    // state through their explicit capture list after all materialized uses
    // have been created, matching the capture construction in WSSpecialize.
    if (auto ws = dyn_cast<ttg::WarpSpecializeOp>(allocAnchor)) {
      SmallVector<Value> captures{resp, bar, emptyBar};
      auto partitions = ws.getPartitionOp();
      for (Value capture : captures) {
        if (!capture)
          continue;
        partitions->insertOperands(partitions.getNumOperands(), capture);
        for (Region *region : ws.getPartitionRegions()) {
          BlockArgument arg =
              region->addArgument(capture.getType(), capture.getLoc());
          replaceAllUsesInRegionWith(capture, arg, *region);
        }
      }
    }

    return success();
  }
};

// The clc=True route is restricted to one CTA. Use the existing fbtriton
// one-CTA layout rather than constructing cluster-distributed CLC storage.
static ttg::MemDescType getResponseType(MLIRContext *ctx) {
  Attribute memorySpace = ttg::SharedMemorySpaceAttr::get(ctx);
  auto cgaLayout = ttg::CGAEncodingAttr::get1CTALayout(ctx, /*rank=*/1);
  auto encoding =
      ttg::SwizzledSharedEncodingAttr::get(ctx, 1, 1, 1, {0}, cgaLayout);
  return ttg::MemDescType::get({2}, IntegerType::get(ctx, 64), encoding,
                               memorySpace, /*mutableMemory=*/true);
}

static ttg::MemDescType getBarrierType(MLIRContext *ctx) {
  Attribute memorySpace = ttg::SharedMemorySpaceAttr::get(ctx);
  auto cgaLayout = ttg::CGAEncodingAttr::get1CTALayout(ctx, /*rank=*/1);
  auto encoding =
      ttg::SwizzledSharedEncodingAttr::get(ctx, 1, 1, 1, {0}, cgaLayout);
  return ttg::MemDescType::get({1}, IntegerType::get(ctx, 64), encoding,
                               memorySpace,
                               /*mutableMemory=*/true);
}

static LogicalResult lowerSite(ttng::CLCTryCancelSyncOp issue) {
  auto oldLoop = issue->getParentOfType<scf::WhileOp>();
  if (!oldLoop)
    return issue.emitOpError("expected to be nested in an scf.while");
  if (!issue.getResponse().hasOneUse())
    return issue.emitOpError(
        "expected response to have exactly one ttg.local_alloc user");
  auto markerAlloc =
      dyn_cast<ttg::LocalAllocOp>(*issue.getResponse().getUsers().begin());
  if (!markerAlloc)
    return issue.emitOpError("expected response user to be ttg.local_alloc");
  if (!markerAlloc.getResult().hasOneUse())
    return issue.emitOpError(
        "expected response marker to have exactly one ttng.clc_load_result "
        "user");
  auto markerLoad = dyn_cast<ttng::CLCLoadResultOp>(
      *markerAlloc.getResult().getUsers().begin());
  if (!markerLoad)
    return issue.emitOpError(
        "expected response marker user to be ttng.clc_load_result");
  MLIRContext *ctx = oldLoop.getContext();
  auto loc = issue.getLoc();
  OpBuilder builder(oldLoop);

  auto response = ttg::LocalAllocOp::create(builder, loc, getResponseType(ctx),
                                            Value(), 16);
  auto barrier = ttg::LocalAllocOp::create(builder, loc, getBarrierType(ctx));
  ttng::InitBarrierOp::create(builder, loc, barrier, 1);
  auto phaseZero = arith::ConstantIntOp::create(builder, loc, 0, 32);
  auto one = arith::ConstantIntOp::create(builder, loc, 1, 32);
  auto pred = arith::ConstantIntOp::create(builder, loc, 1, 1);

  SmallVector<Value> newOperands{phaseZero};
  SmallVector<Type> newResultTypes{builder.getI32Type()};
  auto loop = mlir::replaceWhileOpWithNewSignature(builder, oldLoop,
                                                   newOperands, newResultTypes);
  oldLoop.erase();

  auto beforePhase = loop.getBeforeArguments().back();
  loop.getConditionOp().getArgsMutable().append(beforePhase);

  auto afterPhase = loop.getAfterArguments().back();
  auto yield = loop.getYieldOp();
  builder.setInsertionPoint(yield);
  Value nextPhase =
      arith::XOrIOp::create(builder, yield.getLoc(), afterPhase, one);
  yield.getResultsMutable().append(nextPhase);

  builder.setInsertionPoint(issue);
  // fromCTA is added in upstream #10926, not yet in fbtriton.
  ttng::BarrierExpectOp::create(builder, loc, barrier, 16, pred);
  ttng::CLCTryCancelOp::create(builder, loc, response, barrier);

  builder.setInsertionPoint(markerLoad);
  ttng::WaitBarrierOp::create(builder, markerLoad.getLoc(), barrier, afterPhase,
                              pred);
  markerLoad.getSrcMutable().set(response);

  markerAlloc.erase();
  issue.erase();

  builder.setInsertionPointAfter(loop);
  ttng::InvalBarrierOp::create(builder, loop.getLoc(), barrier);
  ttg::LocalDeallocOp::create(builder, loop.getLoc(), barrier);
  ttg::LocalDeallocOp::create(builder, loop.getLoc(), response);
  return success();
}

class TritonNvidiaGPULowerCLCPass
    : public impl::TritonNvidiaGPULowerCLCPassBase<
          TritonNvidiaGPULowerCLCPass> {
public:
  using Base =
      impl::TritonNvidiaGPULowerCLCPassBase<TritonNvidiaGPULowerCLCPass>;
  using Base::Base;

  void runOnOperation() override {
    ModuleOp mod = getOperation();
    SmallVector<ttng::CLCTryCancelSyncOp> issues;
    mod.walk([&](ttng::CLCTryCancelSyncOp issue) { issues.push_back(issue); });
    if (issues.empty())
      return;

    // Only the upstream-generated WS path is supported. Meta AutoWS carries
    // partition types on its WS op, while manually authored TLX WS is marked
    // on the module before the automatic WS pass runs.
    auto manualWS = mod->getAttrOfType<BoolAttr>("tlx.has_warp_spec_ops");
    bool hasUnsupportedWS = manualWS && manualWS.getValue();
    mod.walk([&](ttg::WarpSpecializeOp ws) {
      hasUnsupportedWS |= ws->hasAttr(kPartitionTypesAttrName);
    });
    if (hasUnsupportedWS) {
      issues.front().emitError("clc=True does not support Meta AutoWS or "
                               "manually authored warp specialization; use "
                               "tl.clc_tile_scheduler()");
      return signalPassFailure();
    }

    auto dims = ttg::TritonGPUDialect::getClusterDims(mod);
    for (ttng::CLCTryCancelSyncOp issue : issues) {
      if (ttg::lookupNumCTAs(issue) != 1) {
        issue.emitError("clc=True supports only num_ctas=1; use "
                        "tl.clc_tile_scheduler() for clustered CLC");
        return signalPassFailure();
      }
      if (dims[0] != 1 || dims[1] != 1 || dims[2] != 1) {
        issue.emitError("clc=True does not support a physical CTA cluster; "
                        "use tl.clc_tile_scheduler()");
        return signalPassFailure();
      }
      if (failed(lowerSite(issue)))
        return signalPassFailure();
    }
  }
};

} // namespace

} // namespace nvidia_gpu
} // namespace triton
} // namespace mlir
