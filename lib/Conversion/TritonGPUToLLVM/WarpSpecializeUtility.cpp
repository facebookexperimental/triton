#include "triton/Conversion/TritonGPUToLLVM/WarpSpecializeUtility.h"
#include "mlir/Analysis/TopologicalSortUtils.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/LLVMIR/LLVMTypes.h"
#include "mlir/Dialect/LLVMIR/NVVMDialect.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/ImplicitLocOpBuilder.h"
#include "mlir/IR/OperationSupport.h"
#include "tlx/dialect/include/IR/Dialect.h"
#include "triton/Conversion/TritonGPUToLLVM/Utility.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "llvm/ADT/MapVector.h"

using namespace mlir;
using namespace mlir::triton;
using namespace mlir::triton::gpu;

//===----------------------------------------------------------------------===//
// lowerWarpSpecializeBarriers
//===----------------------------------------------------------------------===//

LogicalResult WarpSpecializeBarrierHelper::createBarrier(
    TritonLLVMIRRewriter &b, unsigned numWarps,
    std::optional<unsigned> partitionIdx) {
  FailureOr<Value> handle = getBarrierHandle(b, partitionIdx);
  if (failed(handle))
    return failure();
  createBarrier(b, numWarps, *handle);
  return success();
}

FailureOr<Value> WarpSpecializeBarrierHelper::getReplicaBarrierHandle(
    TritonLLVMIRRewriter &b, WarpSpecializeOp ws, unsigned partitionIdx,
    unsigned firstIdx, unsigned numReplicas) {
  return mlir::emitError(b.getLoc(),
                         "replicated partitions are not supported on this "
                         "target");
}

static std::string mangleFunctionName(StringRef name) {
  return (name + "_ws").str();
}

static LogicalResult
lowerBarrierHandle(Operation *op, std::optional<unsigned> partitionIdx,
                   WarpSpecializeBarrierHelper &barrierHelper) {
  TritonLLVMIRRewriter b(op->getLoc(), op);
  FailureOr<Value> handle = barrierHelper.getBarrierHandle(b, partitionIdx);
  if (failed(handle))
    return failure();
  assert(op->getNumResults() == 1 && "barrier handle op must have one result");
  op->getResult(0).replaceAllUsesWith(*handle);
  op->erase();
  return success();
}

static LogicalResult lowerBarrier(Operation *op, unsigned numWarps,
                                  std::optional<unsigned> partitionIdx,
                                  WarpSpecializeBarrierHelper &barrierHelper) {
  TritonLLVMIRRewriter b(op->getLoc(), op);
  if (failed(barrierHelper.createBarrier(b, numWarps, partitionIdx)))
    return failure();
  op->erase();
  return success();
}

static LogicalResult lowerCallOp(LLVM::CallOp callOp, unsigned numWarps,
                                 std::optional<unsigned> partitionIdx,
                                 WarpSpecializeBarrierHelper &barrierHelper) {
  TritonLLVMIRRewriter b(callOp->getLoc(), callOp);
  FailureOr<Value> handle = barrierHelper.getBarrierHandle(b, partitionIdx);
  if (failed(handle))
    return failure();
  // Forward the barrier handle.
  callOp.setCallee(mangleFunctionName(*callOp.getCallee()));
  callOp.getCalleeOperandsMutable().append(*handle);
  return success();
}

// The replicas of a partition run the same code, so its barriers use a handle
// computed at the region entry from the executing replica.
static LogicalResult
lowerReplicatedPartitionBarriers(WarpSpecializeOp ws, unsigned partitionIdx,
                                 unsigned firstBarrierIdx, unsigned numReplicas,
                                 const DenseSet<StringAttr> &innerFunctions,
                                 WarpSpecializeBarrierHelper &barrierHelper) {
  Region *partition = ws.getPartitionRegions()[partitionIdx];
  unsigned numWarps = ws.getPartitionNumWarps()[partitionIdx];
  TritonLLVMIRRewriter b(ws.getLoc(), ws.getContext());
  b.setInsertionPointToStart(&partition->front());
  FailureOr<Value> handle = barrierHelper.getReplicaBarrierHandle(
      b, ws, partitionIdx, firstBarrierIdx, numReplicas);
  if (failed(handle))
    return failure();

  SmallVector<Operation *> toErase;
  partition->walk([&](Operation *op) {
    if (barrierHelper.isBarrierHandleOp(op)) {
      op->getResult(0).replaceAllUsesWith(*handle);
      toErase.push_back(op);
    } else if (barrierHelper.isBarrierOp(op)) {
      TritonLLVMIRRewriter b(op->getLoc(), op);
      barrierHelper.createBarrier(b, numWarps, *handle);
      toErase.push_back(op);
    } else if (auto callOp = dyn_cast<LLVM::CallOp>(op)) {
      if (!innerFunctions.contains(callOp.getCalleeAttr().getAttr()))
        return;
      callOp.setCallee(mangleFunctionName(*callOp.getCallee()));
      callOp.getCalleeOperandsMutable().append(*handle);
    }
  });
  for (Operation *op : toErase)
    op->erase();
  return success();
}

static LogicalResult
lowerKernelBarriers(LLVM::LLVMFuncOp func,
                    const DenseSet<StringAttr> &innerFunctions,
                    WarpSpecializeBarrierHelper &barrierHelper) {
  unsigned defaultNumWarps = lookupNumWarps(func);

  // Turn all barrier ops into warp group barriers.
  // HACK: Right now, higher-level passes generate all barriers that we
  // interpret as warp group barriers, but they generate explicit warp group
  // barriers.
  SmallVector<WarpSpecializeOp> wsOps;
  WalkResult result = func.walk<mlir::WalkOrder::PreOrder>([&](Operation *op) {
    // Walk into default regions but not partition regions.
    if (auto wsOp = dyn_cast<WarpSpecializePartitionsOp>(op)) {
      wsOps.push_back(wsOp.getParentOp());
      return WalkResult::skip();
    }
    if (barrierHelper.isBarrierHandleOp(op)) {
      auto result = lowerBarrierHandle(op, /*partitionIdx=*/{}, barrierHelper);
      return succeeded(result) ? WalkResult::skip() : WalkResult::interrupt();
    }
    if (barrierHelper.isBarrierOp(op)) {
      auto barRes =
          lowerBarrier(op, defaultNumWarps, /*partitionIdx=*/{}, barrierHelper);
      // Since this is a PreOrder walk, we have to return skip() on success so
      // we do not attempt to visit the regions in the now deleted op.
      return barRes.succeeded() ? WalkResult::skip() : WalkResult::interrupt();
    }
    if (auto callOp = dyn_cast<LLVM::CallOp>(op)) {
      if (!innerFunctions.contains(callOp.getCalleeAttr().getAttr()))
        return WalkResult::advance();
      return WalkResult(lowerCallOp(callOp, defaultNumWarps,
                                    /*partitionIdx=*/{}, barrierHelper));
    }
    return WalkResult::advance();
  });
  if (result.wasInterrupted())
    return failure();

  // Each partition executes simultaneously, so each will get a different
  // barrier ID, but note this means there is a maximum of 16 barriers. Each
  // replica of a replicated partition gets its own.
  for (WarpSpecializeOp op : wsOps) {
    for (auto [idx, partition] : llvm::enumerate(op.getPartitionRegions())) {
      unsigned numWarps = op.getPartitionNumWarps()[idx];
      unsigned barrierIdx = op.getPartitionReplicaOffset(idx);
      unsigned numReplicas = op.getPartitionReplicaCount(idx);
      if (numReplicas > 1) {
        if (failed(lowerReplicatedPartitionBarriers(op, idx, barrierIdx,
                                                    numReplicas, innerFunctions,
                                                    barrierHelper)))
          return failure();
        continue;
      }
      WalkResult result = partition->walk([&](Operation *op) {
        if (barrierHelper.isBarrierHandleOp(op))
          return WalkResult(lowerBarrierHandle(op, barrierIdx, barrierHelper));
        if (barrierHelper.isBarrierOp(op)) {
          return WalkResult(
              lowerBarrier(op, numWarps, barrierIdx, barrierHelper));
        }
        if (auto callOp = dyn_cast<LLVM::CallOp>(op)) {
          if (!innerFunctions.contains(callOp.getCalleeAttr().getAttr()))
            return WalkResult::advance();
          return WalkResult(
              lowerCallOp(callOp, numWarps, barrierIdx, barrierHelper));
        }
        return WalkResult::advance();
      });
      if (result.wasInterrupted())
        return failure();
    }
  }

  return success();
}

static LogicalResult
lowerInnerFunctionBarriers(LLVM::LLVMFuncOp func,
                           const DenseSet<StringAttr> &innerFunctions,
                           WarpSpecializeBarrierHelper &barrierHelper) {
  // Append a barrier handle argument.
  LLVM::LLVMFunctionType type = func.getFunctionType();
  SmallVector<Type> newArgTypes = to_vector(type.getParams());
  newArgTypes.push_back(barrierHelper.getBarrierHandleType(type.getContext()));
  func.setFunctionType(LLVM::LLVMFunctionType::get(
      type.getReturnType(), newArgTypes, type.isVarArg()));
  Value handle = func.getBody().addArgument(newArgTypes.back(), func.getLoc());

  // Mangle the function to distinguish it from non-warp-specialized versions.
  func.setSymName(mangleFunctionName(func.getSymName()));
  if (ArrayAttr argAttrs = func.getArgAttrsAttr()) {
    SmallVector<Attribute> newArgAttrs = to_vector(argAttrs.getValue());
    newArgAttrs.push_back(DictionaryAttr::get(func.getContext(), {}));
    func.setArgAttrsAttr(ArrayAttr::get(func.getContext(), newArgAttrs));
  }

  // Lower barrier ops.
  auto numWarpsAttr = func->getAttrOfType<IntegerAttr>("ws_num_warps");
  if (!numWarpsAttr) {
    return func.emitError("function missing '") << "ws_num_warps"
                                                << "' attribute";
  }
  unsigned numWarps = numWarpsAttr.getInt();

  func.walk([&](Operation *op) {
    if (barrierHelper.isBarrierHandleOp(op)) {
      assert(op->getNumResults() == 1 &&
             "barrier handle op must have one result");
      op->getResult(0).replaceAllUsesWith(handle);
      op->erase();
    } else if (barrierHelper.isBarrierOp(op)) {
      TritonLLVMIRRewriter b(op->getLoc(), op);
      barrierHelper.createBarrier(b, numWarps, handle);
      op->erase();
    } else if (auto callOp = dyn_cast<LLVM::CallOp>(op)) {
      if (!innerFunctions.contains(callOp.getCalleeAttr().getAttr()))
        return;
      callOp.setCallee(mangleFunctionName(*callOp.getCallee()));
      callOp.getCalleeOperandsMutable().append(handle);
    }
  });

  return success();
}

LogicalResult mlir::triton::lowerWarpSpecializeBarriers(
    ModuleOp module, WarpSpecializeBarrierHelper &barrierHelper) {
  SmallVector<LLVM::LLVMFuncOp> wsKernels;
  // Find all kernels and the warp specialize ops in them.
  for (LLVM::LLVMFuncOp func : module.getOps<LLVM::LLVMFuncOp>()) {
    WalkResult result =
        func.walk([&](WarpSpecializeOp op) { return WalkResult::interrupt(); });
    // Nothing to do. This kernel is not warp specialized.
    if (!result.wasInterrupted())
      continue;
    if (func.getLinkage() != LLVM::Linkage::External) {
      return func.emitError(
          "only top-level kernel functions can be warp-specialized");
    }
    wsKernels.push_back(func);
  }
  // No warp specialization found.
  if (wsKernels.empty()) {
    WalkResult result = module.walk([&](Operation *op) {
      if (!barrierHelper.isBarrierHandleOp(op))
        return WalkResult::advance();
      return WalkResult(
          lowerBarrierHandle(op, /*partitionIdx=*/{}, barrierHelper));
    });
    if (result.wasInterrupted())
      return failure();
    return success();
  }

  DenseSet<StringAttr> innerFunctions;
  for (LLVM::LLVMFuncOp func : module.getOps<LLVM::LLVMFuncOp>()) {
    if (func.getLinkage() != LLVM::Linkage::External)
      innerFunctions.insert(func.getSymNameAttr());
  }

  for (LLVM::LLVMFuncOp func : wsKernels) {
    if (failed(lowerKernelBarriers(func, innerFunctions, barrierHelper)))
      return failure();
  }

  for (LLVM::LLVMFuncOp func : module.getOps<LLVM::LLVMFuncOp>()) {
    if (func.getLinkage() == LLVM::Linkage::External)
      continue;
    if (failed(lowerInnerFunctionBarriers(func, innerFunctions, barrierHelper)))
      return failure();
  }

  return success();
}

//===----------------------------------------------------------------------===//
// convertOpTypes
//===----------------------------------------------------------------------===//

void mlir::triton::convertOpTypes(Operation *op,
                                  const TypeConverter &typeConverter) {
  ImplicitLocOpBuilder b(op->getLoc(), op);
  // WarpSpecializePartitionsOp exists in a region that must only contain a
  // single op. This also means that we know that its operands always dominate
  // the enclosing WarpSpecializeOp, so we can insert the casts there instead.
  if (isa<WarpSpecializePartitionsOp>(op))
    b.setInsertionPoint(op->getParentOp());
  SmallVector<Value> operands = llvm::to_vector(op->getOperands());
  for (Value &operand : operands) {
    Type type = typeConverter.convertType(operand.getType());
    if (type != operand.getType()) {
      operand =
          UnrealizedConversionCastOp::create(b, type, operand).getResult(0);
    }
  }
  op->setOperands(operands);

  for (Region &region : op->getRegions()) {
    b.setInsertionPointToStart(&region.front());
    for (BlockArgument arg : llvm::to_vector(region.getArguments())) {
      Type type = typeConverter.convertType(arg.getType());
      BlockArgument newArg = region.addArgument(type, arg.getLoc());
      auto cast = UnrealizedConversionCastOp::create(b, arg.getType(), newArg);
      arg.replaceAllUsesWith(cast.getResult(0));
      region.eraseArgument(0);
    }
  }

  SmallVector<Type> resultTypes;
  (void)typeConverter.convertTypes(op->getResultTypes(), resultTypes);
  if (TypeRange(resultTypes) == op->getResultTypes())
    return;
  OperationState state(op->getLoc(), op->getName(), op->getOperands(),
                       resultTypes, op->getAttrs());
  for (Region &region : op->getRegions())
    state.addRegion()->takeBody(region);
  b.setInsertionPoint(op);
  Operation *newOp = b.create(state);

  SmallVector<Value> results;
  for (auto [i, result, type] :
       llvm::enumerate(newOp->getResults(), op->getResultTypes())) {
    auto cast = UnrealizedConversionCastOp::create(b, type, result);
    op->getResult(i).replaceAllUsesWith(cast.getResult(0));
  }
  op->erase();
}

//===----------------------------------------------------------------------===//
// elideTrivialCaptures
//===----------------------------------------------------------------------===//

// The opaque zero TMEM base (NVGPUToLLVM createTMAlloc). It reads only a
// special register, so it is safe to rematerialize in every partition.
static bool isTMemOpaqueZero(Operation *op) {
  auto asmOp = dyn_cast<LLVM::InlineAsmOp>(op);
  return asmOp && op->getNumOperands() == 0 &&
         asmOp.getAsmString() == mlir::triton::kTMemOpaqueZeroAsm;
}

// Whether REGION issues tcgen05 MMAs, which is where a literal TMEM address
// costs an R2UR per instruction. MMAv5 lowers to inline PTX today; NVVM
// tcgen05.mma ops are accepted too, so moving that lowering to NVVM keeps the
// rematerialization (test/Conversion/tmem_opaque_zero_mma_partition.mlir runs
// the real MMAv5 lowering and fails if the MMA partition loses it).
static bool regionIssuesMMA(Region &region) {
  return region
      .walk([](Operation *op) {
        auto asmOp = dyn_cast<LLVM::InlineAsmOp>(op);
        bool isMMA =
            asmOp
                ? asmOp.getAsmString().contains("tcgen05.mma")
                : op->getName().getStringRef().starts_with("nvvm.tcgen05.mma");
        return isMMA ? WalkResult::interrupt() : WalkResult::advance();
      })
      .wasInterrupted();
}

static LogicalResult findTrivialSubcomputation(LLVM::LLVMFuncOp func,
                                               Value capture,
                                               SetVector<Operation *> &ops) {
  SetVector<Value> worklist;
  worklist.insert(capture);
  for (unsigned i = 0; i != worklist.size(); ++i) {
    Value capture = worklist[i];
    // Check for a kernel argument.
    if (auto arg = dyn_cast<BlockArgument>(capture)) {
      if (arg.getOwner() == &func.getBody().front())
        continue;
      // Otherwise, this is some other block argument that cannot be elided.
      return failure();
    }

    Operation *op = capture.getDefiningOp();
    // Check if the defining op can be rematerialized. At the LLVM level,
    // checking for pure is probably a good enough heuristic.
    if (isPure(op) || isTMemOpaqueZero(op)) {
      ops.insert(op);
      worklist.insert(op->operand_begin(), op->operand_end());
      continue;
    }
    // The op cannot be rematerialized.
    return failure();
  }

  // Cap the number of ops that can be rematerialized.
  // FIXME: This is arbitrary.
  return success(ops.size() <= 16);
}

void mlir::triton::elideTrivialCaptures(LLVM::LLVMFuncOp func,
                                        ArrayRef<WarpSpecializeOp> wsOps) {
  // The goal is to completely eliminate captures by hoisting or rematerializing
  // computations. We could minimize captures by rematerializing
  // subcomputations, but that is much more complicated. Prefer rematerializing
  // because that reduces liveranges. If subgraphs are duplicated more than
  // once, we will rely on CSE to clean them up.
  SetVector<Operation *> subgraph;
  DenseMap<Region *, Value> opaqueZeroPerRegion;
  for (WarpSpecializeOp wsOp : wsOps) {
    auto partOp = wsOp.getPartitionOp();
    llvm::BitVector toErase(partOp.getNumOperands());
    for (auto [i, capture] : llvm::enumerate(partOp.getExplicitCaptures())) {
      subgraph.clear();
      if (failed(findTrivialSubcomputation(func, capture, subgraph)))
        continue;
      toErase.set(i);
      subgraph = topologicalSort(subgraph);

      // The opaque zero TMEM base is shared by every capture of a partition:
      // clone it once at the partition entry and put the rest after it.
      Operation *opaque = nullptr;
      for (Operation *op : subgraph)
        if (isTMemOpaqueZero(op))
          opaque = op;
      for (Region *region : wsOp.getPartitionRegions()) {
        OpBuilder b(region);
        IRMapping mapping;
        if (opaque) {
          Value &shared = opaqueZeroPerRegion[region];
          if (!shared) {
            OpBuilder zb(region);
            shared = regionIssuesMMA(*region)
                         ? zb.clone(*opaque)->getResult(0)
                         : LLVM::ConstantOp::create(zb, opaque->getLoc(),
                                                    zb.getI32Type(), 0)
                               .getResult();
          }
          mapping.map(opaque->getResult(0), shared);
          b.setInsertionPointAfter(shared.getDefiningOp());
        }
        for (Operation *op : subgraph) {
          if (op == opaque)
            continue;
          b.clone(*op, mapping);
        }
        Value remat = capture;
        if (!subgraph.empty()) {
          unsigned resultIdx = cast<OpResult>(capture).getResultNumber();
          remat = mapping.lookup(subgraph.back())->getResult(resultIdx);
        }
        region->getArgument(i).replaceAllUsesWith(remat);
      }
    }

    partOp->eraseOperands(toErase);
    for (Region *region : wsOp.getPartitionRegions()) {
      region->front().eraseArguments(toErase);
    }
  }
}

/// Disable LICM (Loop Invariant Code Motion) for a loop. This prevents LLVM
/// from hoisting code out of the switch loop generated by the
/// `ttg.warp_specialize` lowering, which could result in long liveranges and
/// cause register spilling in partition regions.
static void disableLICM(LLVM::BrOp latchBr) {
  Builder b(latchBr.getContext());
  MLIRContext *ctx = b.getContext();
  auto licmMD = LLVM::LoopLICMAttr::get(ctx, b.getBoolAttr(true), {});
  auto loopMD =
      LLVM::LoopAnnotationAttr::get(b.getContext(), {}, {}, {}, {}, {}, licmMD,
                                    {}, {}, {}, {}, {}, {}, {}, {}, {});
  latchBr.setLoopAnnotationAttr(loopMD);
}

//===----------------------------------------------------------------------===//
// lowerWarpSpecializeCommon
//===----------------------------------------------------------------------===//

static void forEachCapture(TritonLLVMIRRewriter &b, WarpSpecializeOp ws,
                           ValueRange captures,
                           const TargetInfoBase &targetInfo,
                           llvm::function_ref<void(Value, Value)> access) {
  if (captures.empty())
    return;
  auto type = LLVM::LLVMStructType::getLiteral(
      b.getContext(), llvm::to_vector(captures.getTypes()), /*isPacked=*/true);
  Value base = LLVM::getSharedMemoryBase(b.getLoc(), b, targetInfo, ws);
  auto ptrTy = ptr_ty(b.getContext(), targetInfo.getSharedAddressSpace());
  for (auto [i, value] : llvm::enumerate(captures))
    access(value, b.gep(ptrTy, type, base,
                        ArrayRef<LLVM::GEPArg>{0, static_cast<int32_t>(i)}));
}

static void rewritePartitionRegion(WarpSpecializeOp ws, Region &partition,
                                   Block *resume,
                                   const TargetInfoBase &targetInfo,
                                   const WarpSpecializeCallbacks &callbacks,
                                   unsigned barrierId, bool direct) {
  TritonLLVMIRRewriter b(ws.getLoc(), &partition.front().front());
  if (!direct)
    callbacks.reallocRegisters(b, ws,
                               RegisterReallocPhase::WorkerPartitionStart,
                               partition.getRegionNumber());
  bool hasClusterSyncKernelCleanup = tlx::hasClusterSyncKernelCleanup(ws);
  forEachCapture(
      b, ws, partition.getArguments(), targetInfo, [&](Value arg, Value ptr) {
        b.replaceAllUsesWith(arg, b.load(arg.getType(), ptr, /*align=*/1));
      });
  partition.front().eraseArguments(0, partition.getNumArguments());

  // Capture storage can be reused as soon as all workers have read it.
  if (!direct || ws.getPartitionOp().getNumOperands())
    callbacks.createAllBarrier(b, barrierId);

  for (Block &block : partition) {
    auto ret = dyn_cast<WarpReturnOp>(block.getTerminator());
    if (!ret)
      continue;
    b.setInsertionPoint(ret);
    auto br = b.replaceOpWithNewOp<LLVM::BrOp>(ret, resume);
    if (!direct) {
      b.setInsertionPoint(br);
      callbacks.createAllBarrier(b, barrierId);
      callbacks.reallocRegisters(b, ws,
                                 RegisterReallocPhase::WorkerPartitionEnd,
                                 partition.getRegionNumber());
      disableLICM(br);
    }
    if (hasClusterSyncKernelCleanup) {
      // If there was a cluster sync point before tmem de-alloc, it would
      // block default warps. Non default warps should arrive at the end of
      // its region to unblock.
      b.setInsertionPoint(br);
      NVVM::ClusterArriveOp::create(b, b.getLoc(),
                                    UnitAttr::get(b.getContext()));
    }
  }
}

static void rewriteDefaultRegion(WarpSpecializeOp ws,
                                 const TargetInfoBase &targetInfo,
                                 const WarpSpecializeCallbacks &callbacks,
                                 unsigned barrierId, bool direct) {
  Block *before = ws->getBlock();
  TritonLLVMIRRewriter b(ws.getLoc(), ws);
  Block *after = b.splitBlock(before, ws->getIterator());
  b.setInsertionPointToEnd(before);
  auto partOp = ws.getPartitionOp();
  forEachCapture(
      b, ws, partOp.getOperands(), targetInfo,
      [&](Value value, Value ptr) { b.store(value, ptr, /*align=*/1); });
  callbacks.createAllBarrier(b, barrierId);
  callbacks.reallocRegisters(b, ws, RegisterReallocPhase::DefaultPartitionStart,
                             0);
  if (!direct || partOp.getNumOperands())
    callbacks.createAllBarrier(b, barrierId);
  for (Type type : ws.getResultTypes())
    after->addArgument(type, ws.getLoc());
  for (Block &block : ws.getDefaultRegion())
    if (auto yield = dyn_cast<WarpYieldOp>(block.getTerminator())) {
      b.setInsertionPoint(yield);
      b.replaceOpWithNewOp<LLVM::BrOp>(yield, yield.getOperands(), after);
    }
  b.mergeBlocks(&ws.getDefaultRegion().front(), before);
  b.inlineRegionBefore(ws.getDefaultRegion(), after);
  b.setInsertionPointToStart(after);
  callbacks.createAllBarrier(b, barrierId);
  callbacks.reallocRegisters(b, ws, RegisterReallocPhase::DefaultPartitionEnd,
                             0);
  b.replaceOp(ws, after->getArguments());
}

bool mlir::triton::canDirectDispatch(ArrayRef<WarpSpecializeOp> sites) {
  if (sites.size() != 1)
    return false;
  Block *site = sites.front()->getBlock();
  DominanceInfo dom;
  return !site->isReachable(site) &&
         llvm::all_of(site->getParent()->getOps<LLVM::ReturnOp>(),
                      [&](LLVM::ReturnOp ret) {
                        return dom.dominates(site, ret->getBlock());
                      });
}

using WarpRoute = std::pair<unsigned, Block *>;

// Every possible warp reaching this dispatch has a destination in routes.
static void dispatchByWarpId(TritonLLVMIRRewriter &b, Value wid,
                             ArrayRef<WarpRoute> routes) {
  Block *otherwise = routes.front().second;
  SmallVector<int32_t> values;
  SmallVector<Block *> destinations;
  for (auto [warp, dest] : routes.drop_front()) {
    if (dest != otherwise) {
      values.push_back(warp);
      destinations.push_back(dest);
    }
  }
  if (values.empty())
    LLVM::BrOp::create(b, b.getLoc(), otherwise);
  else
    LLVM::SwitchOp::create(b, b.getLoc(), wid, otherwise, ValueRange(), values,
                           destinations,
                           SmallVector<ValueRange>(values.size()));
}

static void lowerDirectWarpSpecialize(WarpSpecializeOp ws, Block *workers,
                                      Value wid, unsigned defaultNumWarps,
                                      unsigned numWorkers,
                                      const TargetInfoBase &targetInfo,
                                      const WarpSpecializeCallbacks &callbacks,
                                      unsigned barrierId) {
  TritonLLVMIRRewriter b(ws.getLoc(), ws.getContext());
  Block *exit =
      b.createBlock(workers->getParent(), std::next(workers->getIterator()));

  // Warp allocation assigns every worker to a partition, including padding.
  SmallVector<unsigned> partitionForWarp(numWorkers);
  for (auto [i, count, start] :
       llvm::enumerate(ws.getPartitionNumWarps(), *ws.getWarpGroupStartIds()))
    llvm::fill(
        MutableArrayRef(partitionForWarp).slice(start - defaultNumWarps, count),
        i);

  // Keep different register limits on separate CFG paths through the payload.
  // Subpartitions sharing a hardware warpgroup adjust at the same instruction.
  llvm::MapVector<int32_t, SmallVector<unsigned>> groups;
  const auto &registerPartitions = callbacks.workerRegisterPartitions;
  for (auto [i, partition] : llvm::enumerate(partitionForWarp)) {
    int32_t representative =
        registerPartitions.empty() ? -1 : registerPartitions[partition];
    groups[representative].push_back(i);
  }

  SmallVector<WarpRoute> starts(numWorkers);
  auto regions = ws.getPartitionRegions();
  SmallVector<Block *> finishes(regions.size());
  for (const auto &[representative, members] : groups) {
    Block *start = b.createBlock(exit);
    Block *finish = b.createBlock(exit);
    SmallVector<WarpRoute> routes;
    for (unsigned i : members) {
      unsigned warp = defaultNumWarps + i;
      unsigned partition = partitionForWarp[i];
      starts[i] = {warp, start};
      finishes[partition] = finish;
      routes.emplace_back(warp, &regions[partition]->front());
    }
    b.setInsertionPointToStart(start);
    if (representative >= 0)
      callbacks.reallocRegisters(
          b, ws, RegisterReallocPhase::WorkerPartitionStart, representative);
    dispatchByWarpId(b, wid, routes);
    b.setInsertionPointToStart(finish);
    callbacks.createAllBarrier(b, barrierId);
    if (representative >= 0)
      callbacks.reallocRegisters(
          b, ws, RegisterReallocPhase::WorkerPartitionEnd, representative);
    LLVM::BrOp::create(b, b.getLoc(), exit);
  }

  b.setInsertionPointToStart(workers);
  callbacks.reallocRegisters(b, ws, RegisterReallocPhase::SwitchLoopStart, 0);
  callbacks.createAllBarrier(b, barrierId);
  dispatchByWarpId(b, wid, starts);

  for (auto [region, finish] : llvm::zip_equal(regions, finishes)) {
    rewritePartitionRegion(ws, *region, finish, targetInfo, callbacks,
                           barrierId,
                           /*direct=*/true);
    b.inlineRegionBefore(*region, exit);
  }

  rewriteDefaultRegion(ws, targetInfo, callbacks, barrierId, /*direct=*/true);
  b.setInsertionPointToStart(exit);
  LLVM::ReturnOp::create(b, b.getLoc(), ValueRange());
}

static void rewritePartitionRegions(WarpSpecializeOp ws, Block *switchLoop,
                                    const TargetInfoBase &targetInfo,
                                    const WarpSpecializeCallbacks &callbacks,
                                    Block *exitBlock, unsigned barrierId) {
  TritonLLVMIRRewriter b(ws.getLoc(), ws.getContext());
  for (Region *partition : ws.getPartitionRegions()) {
    // Load the explicit captures from shared memory and replace the block args
    // if there are any.
    b.setInsertionPointToStart(&partition->front());

    callbacks.reallocRegisters(b, ws,
                               RegisterReallocPhase::WorkerPartitionStart,
                               partition->getRegionNumber());

    if (partition->getNumArguments()) {
      auto captureType = LLVM::LLVMStructType::getLiteral(
          b.getContext(), llvm::to_vector(partition->getArgumentTypes()),
          /*isPacked=*/true);
      Value capturePtr =
          LLVM::getSharedMemoryBase(b.getLoc(), b, targetInfo, ws);
      LLVM::LLVMPointerType ptrTy =
          ptr_ty(b.getContext(), targetInfo.getSharedAddressSpace());
      for (auto [i, arg] :
           llvm::zip(llvm::seq<int32_t>(partition->getNumArguments()),
                     partition->getArguments())) {
        Value ptr =
            b.gep(ptrTy, captureType, capturePtr, ArrayRef<LLVM::GEPArg>{0, i});
        // Each thread in the warp group needs a copy of the value.
        Value value = b.load(arg.getType(), ptr, /*align=*/1);
        arg.replaceAllUsesWith(value);
      }
      partition->front().eraseArguments([](auto) { return true; });
    }

    // The shared memory is only live for the entry into the region, so put
    // another barrier here.
    callbacks.createAllBarrier(b, barrierId);

    bool hasClusterSyncKernelCleanup = tlx::hasClusterSyncKernelCleanup(ws);

    // Rewrite all warp returns.
    partition->walk([&](WarpReturnOp op) {
      TritonLLVMIRRewriter b(op.getLoc(), op);
      // no need to restore register at region end
      if (hasClusterSyncKernelCleanup) {
        // If there was a cluster sync point before tmem de-alloc, it would
        // block default warps. Non default warps should arrive at the end of
        // its region to unblock.
        b.setInsertionPoint(op);
        NVVM::ClusterArriveOp::create(b, b.getLoc(),
                                      UnitAttr::get(b.getContext()));
      }
      // directly jump to exit/ret instead of going back to switchLoop
      b.replaceOpWithNewOp<LLVM::BrOp>(op, exitBlock);
    });
  }
}

static LogicalResult lowerSingleWarpSpecialize(
    LLVM::LLVMFuncOp func, ArrayRef<WarpSpecializeOp> wsOps, Block *switchLoop,
    Value wid, MLIRContext *ctx, unsigned defaultNumWarps,
    unsigned totalNumWarps, const TargetInfoBase &targetInfo,
    const WarpSpecializeCallbacks &callbacks, unsigned barrierId) {
  // Single-WS dispatch sends each worker warp to one partition and then exits,
  // so a second region (e.g. one synthesized for a cluster sync) would never
  // run its worker partitions.
  if (wsOps.size() != 1)
    return mlir::emitError(func.getLoc(),
                           "single-warp-specialize lowering requires exactly "
                           "one warp_specialize op, but found ")
           << wsOps.size();
  // this is the block of ret
  Block *switchExit = new Block;
  TritonLLVMIRRewriter b(func.getLoc(), ctx);
  LLVM::LLVMPointerType ptrTy = ptr_ty(ctx, targetInfo.getSharedAddressSpace());

  b.setInsertionPointToStart(switchLoop);
  callbacks.reallocRegisters(b, wsOps[0], RegisterReallocPhase::SwitchLoopStart,
                             0);
  callbacks.createAllBarrier(b, barrierId);

  // Pull the partition regions out. Switch based on the state ID to the right
  // partition.
  SmallVector<Block *> partitionBlocks;
  SmallVector<int32_t> partitionStates;
  int32_t partitionStateCounter = 0;
  // This represents the data that the default warp group will fill into the
  // state pointer before entering each `warp_specialize` region, which maps
  // a warp ID to a state ID in the switch.
  int32_t maxNumWarps = totalNumWarps - defaultNumWarps;
  SmallVector<SmallVector<int32_t>> warpToState(
      wsOps.size(), SmallVector<int32_t>(maxNumWarps, -1));
  SmallVector<DenseMap<int, Block *>> startWarpToBlock(
      wsOps.size(), DenseMap<int, Block *>());

  for (size_t i = 0; i < wsOps.size(); ++i) {
    WarpSpecializeOp op = wsOps[i];
    auto &stateMap = warpToState[i];
    auto &targetBlockMap = startWarpToBlock[i];
    rewritePartitionRegions(op, switchLoop, targetInfo, callbacks, switchExit,
                            barrierId);
    for (auto [idx, partition, partitionNumWarps, startId] :
         llvm::enumerate(op.getPartitionRegions(), op.getPartitionNumWarps(),
                         *op.getWarpGroupStartIds())) {
      // build the map of start warp id to target block for more efficient cases
      // where we bypass SMEM based state id
      targetBlockMap[startId] = &partition->front();

      // Every replica of the partition runs its region.
      unsigned numWarps = partitionNumWarps * op.getPartitionReplicaCount(idx);
      partitionStates.push_back(partitionStateCounter++);
      partitionBlocks.push_back(&partition->front());
      for (int32_t &stateId :
           MutableArrayRef(stateMap).slice(startId - defaultNumWarps, numWarps))
        stateId = partitionStates.back();
    }
  }

  if (partitionStateCounter > std::numeric_limits<uint8_t>::max()) {
    return mlir::emitError(func.getLoc(),
                           "FIXME: too many warp group partitions");
  }

  // Splice them in reverse order so the IR is easier to read.
  Region::BlockListType &funcBlocks = func.getBody().getBlocks();
  for (Block *block : llvm::reverse(partitionBlocks)) {
    Region *region = block->getParent();
    funcBlocks.splice(std::next(switchLoop->getIterator()),
                      region->getBlocks());
  }

  // Default destination.
  Block *defaultBlock = new Block;
  funcBlocks.insert(std::next(switchLoop->getIterator()), defaultBlock);
  b.setInsertionPointToStart(defaultBlock);
  callbacks.createAllBarrier(b, barrierId);
  callbacks.createAllBarrier(b, barrierId);
  auto latchBr = LLVM::BrOp::create(b, b.getLoc(), switchLoop);
  disableLICM(latchBr);

  // Exit state.
  funcBlocks.insert(std::next(defaultBlock->getIterator()), switchExit);
  partitionBlocks.push_back(switchExit);
  partitionStates.push_back(partitionStateCounter);

  // Dispatch directly from `wid` (no SMEM state id).
  b.setInsertionPointToEnd(switchLoop);
  // in this mode we do not rely on SMEM based state id
  assert(startWarpToBlock.size() == 1 && "Expecting exactly 1 WS Op");
  auto targetBlockMap = startWarpToBlock[0];
  SmallVector<int> startIds;
  for (const auto &KV : targetBlockMap)
    startIds.push_back(KV.first);
  llvm::sort(startIds);

  // Dispatch each worker warp to its partition directly from `wid`, with no
  // SMEM state involved. Every worker warp is covered by a partition (padding
  // included), and each partition branches to the exit block on completion,
  // so there is no exit case here.
  //
  //   if wid >= widN:       jump to blkN     (largest start id first)
  //   elif wid >= wid{N-1}: jump to blk{N-1}
  //   ...
  //   else:                 jump to blk0     (smallest start id == the first
  //                                           worker warp)
  Block *dispatch = switchLoop;
  unsigned remaining = startIds.size();
  for (int startWarpId : llvm::reverse(startIds)) {
    Block *target = targetBlockMap[startWarpId];
    if (--remaining == 0) {
      // Smallest start id == first worker warp, so `wid >= startWarpId`
      // holds for every worker: branch unconditionally.
      LLVM::BrOp::create(b, b.getLoc(), target);
      break;
    }
    Block *next = new Block;
    funcBlocks.insert(std::next(dispatch->getIterator()), next);
    LLVM::CondBrOp::create(
        b, b.getLoc(), b.icmp_uge(wid, b.i32_val(startWarpId)), target, next);
    dispatch = next;
    b.setInsertionPointToEnd(dispatch);
  }

  // Now add synchronization around the default regions.
  for (size_t i = 0; i < wsOps.size(); ++i) {
    WarpSpecializeOp ws = wsOps[i];
    Block *before = ws->getBlock();
    Block *after = before->splitBlock(ws->getIterator());
    TritonLLVMIRRewriter b(ws.getLoc(), OpBuilder::atBlockEnd(before));
    // The single-WS path dispatches from `wid`, so per-warp state IDs are not
    // published to SMEM.
    // Store the captures if there are any.
    auto partOp = ws.getPartitionOp();
    if (partOp.getNumOperands()) {
      auto captureType = LLVM::LLVMStructType::getLiteral(
          b.getContext(), llvm::to_vector(partOp.getOperandTypes()),
          /*isPacked=*/true);
      Value capturePtr =
          LLVM::getSharedMemoryBase(b.getLoc(), b, targetInfo, ws);
      for (auto [j, arg] :
           llvm::zip(llvm::seq<int32_t>(partOp.getNumOperands()),
                     partOp.getOperands())) {
        Value ptr =
            b.gep(ptrTy, captureType, capturePtr, ArrayRef<LLVM::GEPArg>{0, j});
        b.store(arg, ptr, /*align=*/1);
      }
    }

    // First barrier releases the waiting warpgroups. The second barrier ensures
    // they have read the captures before the memory is released upon entry.
    callbacks.createAllBarrier(b, barrierId);
    callbacks.reallocRegisters(b, ws,
                               RegisterReallocPhase::DefaultPartitionStart, 0);
    callbacks.createAllBarrier(b, barrierId);
    LLVM::BrOp::create(b, b.getLoc(), &ws.getDefaultRegion().front());

    ws.getDefaultRegion().walk([&](WarpYieldOp op) mutable {
      TritonLLVMIRRewriter b(op.getLoc(), op);
      // default partition does not need to re-alloc if there's only one WS Op
      b.replaceOpWithNewOp<LLVM::BrOp>(op, op.getOperands(), after);
    });
    after->getParent()->getBlocks().splice(after->getIterator(),
                                           ws.getDefaultRegion().getBlocks());

    // Replace the results.
    auto outputs = after->addArguments(
        ws.getResultTypes(),
        SmallVector<Location>(ws.getNumResults(), ws.getLoc()));
    ws.replaceAllUsesWith(outputs);
    ws.erase();
  }

  // The single-WS path's partitions branch to the exit block directly, so no
  // exit signaling is needed here; emitting the release barrier would
  // deadlock, since no worker loops back to observe it.
  b.setInsertionPointToStart(switchExit);
  LLVM::ReturnOp::create(b, b.getLoc(), ValueRange());

  return success();
}

LogicalResult mlir::triton::lowerWarpSpecializeCommon(
    LLVM::LLVMFuncOp func, ArrayRef<WarpSpecializeOp> wsOps, bool direct,
    Block *switchLoop, Value wid, unsigned defaultNumWarps,
    unsigned totalNumWarps, const TargetInfoBase &targetInfo,
    const WarpSpecializeCallbacks &callbacks, unsigned switchLoopBarrierIdx) {

  auto mod = func->getParentOfType<ModuleOp>();
  if (hasSingleWarpSpecialize(mod))
    return lowerSingleWarpSpecialize(
        func, wsOps, switchLoop, wid, func.getContext(), defaultNumWarps,
        totalNumWarps, targetInfo, callbacks, switchLoopBarrierIdx);

  int32_t numWorkers = totalNumWarps - defaultNumWarps;
  if (direct) {
    lowerDirectWarpSpecialize(wsOps.front(), switchLoop, wid, defaultNumWarps,
                              numWorkers, targetInfo, callbacks,
                              switchLoopBarrierIdx);
    return success();
  }
  TritonLLVMIRRewriter b(func.getLoc(), func.getContext());
  Type int8Type = b.getIntegerType(8);
  auto ptrTy = ptr_ty(b.getContext(), targetInfo.getSharedAddressSpace());

  b.setInsertionPointToStart(switchLoop);
  callbacks.reallocRegisters(b, wsOps[0], RegisterReallocPhase::SwitchLoopStart,
                             0);
  callbacks.createAllBarrier(b, switchLoopBarrierIdx);
  Value statePtr = LLVM::getSharedMemoryBase(b.getLoc(), b, targetInfo, func);
  Value relWid = b.sub(wid, b.i32_val(defaultNumWarps));

  // The default warp group will populate the state pointer with the state ID
  // for all warps.
  // %warp_state_ptr = getelementptr ptr %state_tr[%rel_wid]
  // %warp_state = load i8 %warp_state_ptr
  Value warpStatePtr = b.gep(ptrTy, int8Type, statePtr, relWid);
  // All threads in a warp reading from the same smem address will not create
  // bank conflicts and is better than predicated load.
  Value warpState = b.load(int8Type, warpStatePtr);

  // Pull the partition regions out. Switch based on the state ID to the right
  // partition.
  SmallVector<Block *> partitionBlocks;
  // This represents the data that the default warp group will fill into the
  // state pointer before entering each `warp_specialize` region, which maps
  // a warp ID to a state ID in the switch.
  SmallVector<SmallVector<int32_t>> warpToState(
      wsOps.size(), SmallVector<int32_t>(numWorkers));

  for (size_t i = 0; i < wsOps.size(); ++i) {
    WarpSpecializeOp op = wsOps[i];
    auto &stateMap = warpToState[i];
    for (auto [partition, partitionNumWarps, startId] :
         llvm::zip(op.getPartitionRegions(), op.getPartitionNumWarps(),
                   *op.getWarpGroupStartIds())) {
      rewritePartitionRegion(op, *partition, switchLoop, targetInfo, callbacks,
                             switchLoopBarrierIdx, /*direct=*/false);
      int32_t state = partitionBlocks.size();
      partitionBlocks.push_back(&partition->front());
      llvm::fill(MutableArrayRef(stateMap).slice(startId - defaultNumWarps,
                                                 partitionNumWarps),
                 state);
    }
  }

  int32_t exitState = partitionBlocks.size();
  if (exitState > std::numeric_limits<uint8_t>::max()) {
    return mlir::emitError(func.getLoc(),
                           "FIXME: too many warp group partitions");
  }

  // Splice them in reverse order so the IR is easier to read.
  for (Block *block : llvm::reverse(partitionBlocks))
    b.inlineRegionBefore(*block->getParent(), func.getBody(),
                         std::next(switchLoop->getIterator()));

  // Every worker has a partition at each site. The only other command is exit.
  Block *switchExit =
      b.createBlock(&func.getBody(), std::next(switchLoop->getIterator()));

  // Create the switch.
  b.setInsertionPointToEnd(switchLoop);
  SmallVector<APInt> caseValues;
  for (int32_t state : llvm::seq(partitionBlocks.size()))
    caseValues.push_back(APInt(8, state));
  LLVM::SwitchOp::create(b, b.getLoc(), warpState, switchExit, ValueRange(),
                         caseValues, partitionBlocks,
                         SmallVector<ValueRange>(partitionBlocks.size()));

  // Now add synchronization around the default regions.
  for (size_t i = 0; i < wsOps.size(); ++i) {
    WarpSpecializeOp ws = wsOps[i];
    auto &stateMap = warpToState[i];
    TritonLLVMIRRewriter b(ws.getLoc(), ws);
    Type int8Type = b.getIntegerType(8);
    Value statePtrWs =
        LLVM::getSharedMemoryBase(b.getLoc(), b, targetInfo, func);
    for (auto [j, state] : llvm::enumerate(stateMap)) {
      Value stateVal = b.i8_val(state);
      b.store(stateVal, b.gep(ptrTy, int8Type, statePtrWs, LLVM::GEPArg(j)));
    }

    rewriteDefaultRegion(ws, targetInfo, callbacks, switchLoopBarrierIdx,
                         /*direct=*/false);
  }

  // Signal all warp groups to exit.
  func.walk([&](LLVM::ReturnOp op) {
    TritonLLVMIRRewriter b(op.getLoc(), op);
    Type int8Type = b.getIntegerType(8);
    Value statePtrExit =
        LLVM::getSharedMemoryBase(b.getLoc(), b, targetInfo, func);
    Value cst = b.i8_val(exitState);
    for (int32_t i : llvm::seq(numWorkers))
      b.store(cst, b.gep(ptrTy, int8Type, statePtrExit, LLVM::GEPArg(i)));
    callbacks.createAllBarrier(b, switchLoopBarrierIdx);
  });
  b.setInsertionPointToStart(switchExit);
  LLVM::ReturnOp::create(b, b.getLoc(), ValueRange());

  return success();
}
