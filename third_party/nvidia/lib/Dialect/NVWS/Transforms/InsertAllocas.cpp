#include "Utilities.h"
#include "lib/Dialect/TritonGPU/Transforms/WarpSpecialization/PartitionAttrs.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/UB/IR/UBOps.h"
#include "mlir/Support/DebugStringHelper.h"
#include "mlir/Transforms/Passes.h"
#include "nvidia/include/Dialect/NVWS/IR/Dialect.h"
#include "nvidia/include/Dialect/NVWS/Transforms/Passes.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/Triton/IR/OpInterfaces.h"
#include "triton/Dialect/Triton/IR/Utility.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/Transforms/Partition.h"
#include "triton/Dialect/TritonGPU/Transforms/PartitionBuilder.h"
#include "triton/Dialect/TritonGPU/Transforms/PipeliningUtility.h"
#include "triton/Dialect/TritonGPU/Transforms/Schedule.h"
#include "triton/Dialect/TritonGPU/Transforms/Utility.h"
#include "triton/Dialect/TritonNvidiaGPU/IR/Dialect.h"
#include "triton/Dialect/TritonNvidiaGPU/Transforms/TMAUtilities.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallVector.h"

namespace mlir {
namespace triton {

#define GEN_PASS_DEF_NVWSINSERTALLOCAS
#include "nvidia/include/Dialect/NVWS/Transforms/Passes.h.inc"

namespace {

using namespace mlir;
using namespace triton::gpu;
using namespace triton::nvidia_gpu;
using namespace triton::nvws;

struct ProducedValueInfo {
  SetVector<int> partitions;
  Value result;
};

SmallVector<ProducedValueInfo> getProducedValues(Operation *op,
                                                 Block *loopBody) {
  SmallVector<ProducedValueInfo> producedValues;

  if (!hasPartition(op))
    return {};

  // For ops without regions, all results share the same partition IDs
  auto partitionOutputs = op->getNumRegions() == 0
                              ? SmallVector<SetVector<int>, 4>(
                                    op->getNumResults(), getPartitionIds(op))
                              : getPartitionOutputs(op);

  for (auto result : op->getResults()) {
    if (isa<AsyncTokenType>(result.getType()))
      continue;
    producedValues.push_back(
        {partitionOutputs[result.getResultNumber()], result});
  }

  return producedValues;
};

template <typename AllocOp, typename LoadOp>
std::optional<std::pair<AllocOp, LoadOp>> isLoadAndAlloc(Value result) {
  auto alloc = result.getDefiningOp<AllocOp>();
  if (!alloc || !alloc.getSrc())
    return std::nullopt;
  if (auto load = alloc.getSrc().template getDefiningOp<LoadOp>();
      load && getPartitionIds(alloc) == getPartitionIds(load)) {
    // if alloc and load are in different partitions, they are treated as two
    // different producer operations.
    return std::make_pair(alloc, load);
  }
  return std::nullopt;
}

// if result is defined by descriptor_load followed by alloc, return the alloc
// and the load ops as a pair.
template <typename AllocOp> auto isDescLoadAndAlloc(Value result) {
  return isLoadAndAlloc<AllocOp, triton::DescriptorOpInterface>(result);
}

template <typename AllocOp> auto isGlobalLoadAndAlloc(Value result) {
  return isLoadAndAlloc<AllocOp, triton::LoadOp>(result);
}

RankedTensorType getTensorTypeFromScalar(OpBuilder &builder, Value scalar) {
  auto mod = scalar.getParentRegion()->getParentOfType<ModuleOp>();
  auto nWarps = lookupNumWarps(mod);
  auto threadsPerWarp = triton::gpu::TritonGPUDialect::getThreadsPerWarp(mod);
  int CTAs = triton::gpu::TritonGPUDialect::getNumCTAs(mod);
  Attribute encoding = getDefaultBlockedEncoding(builder.getContext(), {1},
                                                 nWarps, threadsPerWarp, CTAs);
  return RankedTensorType::get({1}, scalar.getType(), encoding);
}

MemDescType withMutableMemory(MemDescType type, bool mutableMemory) {
  if (type.getMutableMemory() == mutableMemory)
    return type;
  return MemDescType::get(type.getShape(), type.getElementType(),
                          type.getEncoding(), type.getMemorySpace(),
                          mutableMemory, type.getAllocShape());
}

template <typename OpT> OpT setTagIfPresent(OpT op, std::optional<int> wsTag) {
  if (wsTag)
    setWarpSpecializeTag(op, *wsTag);
  return op;
}

template <typename OpT, typename... Args>
OpT createInto(OpBuilder &builder, Location loc,
               std::optional<SetVector<int>> partitionSet,
               StageCluster stageCluster, std::optional<int> wsTag,
               Args &&...args) {
  auto op = triton::gpu::createInto<OpT>(
      builder, loc, partitionSet, stageCluster, std::forward<Args>(args)...);
  return setTagIfPresent(op, wsTag);
}

static void copyTmemInitPlacementAttrs(Operation *from, Operation *to) {
  for (StringRef name :
       {StringRef(kPartitionAttrName), StringRef(kLoopStageAttrName),
        StringRef(kLoopClusterAttrName), StringRef(kWarpSpecializeTagAttrName),
        StringRef("async_task_id")}) {
    if (Attribute attr = from->getAttr(name))
      to->setAttr(name, attr);
  }
}

static bool isTmemInitPlacementAttr(StringRef name) {
  return name == kPartitionAttrName || name == kLoopStageAttrName ||
         name == kLoopClusterAttrName || name == kWarpSpecializeTagAttrName ||
         name == "async_task_id";
}

static bool isTmemMemDescAlias(Operation *op) {
  StringRef name = op->getName().getStringRef();
  return name == "ttg.memdesc_index" || name == "ttg.memdesc_subview" ||
         name == "ttg.memdesc_subslice" || name == "ttg.memdesc_trans" ||
         name == "ttg.memdesc_reinterpret" || name == "ttg.memdesc_reshape";
}

static bool isUsedInMultiplePartitions(TMEMAllocOp alloc) {
  SetVector<int> partitions;
  bool hasRootOwner = false;
  auto addOwner = [&](Operation *op) {
    if (!hasPartition(op)) {
      hasRootOwner = true;
    } else {
      SetVector<int> ids = getPartitionIds(op);
      partitions.insert(ids.begin(), ids.end());
    }
    return partitions.size() + static_cast<unsigned>(hasRootOwner) > 1;
  };
  auto addUseOwner = [&](OpOperand &use) {
    Operation *user = use.getOwner();
    if (!hasPartition(user)) {
      hasRootOwner = true;
    } else {
      SetVector<int> ids = getPartitionIds(&use);
      partitions.insert(ids.begin(), ids.end());
    }
    return partitions.size() + static_cast<unsigned>(hasRootOwner) > 1;
  };

  if (addOwner(alloc))
    return true;

  SmallVector<Value, 4> worklist{alloc.getResult()};
  DenseSet<Value> seen;
  while (!worklist.empty()) {
    Value value = worklist.pop_back_val();
    if (!seen.insert(value).second)
      continue;
    for (OpOperand &use : value.getUses()) {
      Operation *user = use.getOwner();
      if (isTmemMemDescAlias(user) && user->getNumResults() == 1 &&
          isa<MemDescType>(user->getResult(0).getType())) {
        worklist.push_back(user->getResult(0));
        continue;
      }
      if (addUseOwner(use))
        return true;
    }
  }
  return false;
}

// Make TMEM initialization an ordinary memory access before InsertSemas. The
// backing allocation is hoisted, while the explicit store remains at the
// sourceful allocation's original scheduled point.
void normalizeSourcefulTmemAlloc(TMEMAllocOp alloc) {
  assert(alloc.getSrc() && "expected a sourceful TMEM allocation");

  Operation *anchor = alloc;
  if (auto parentFor = alloc->getParentOfType<scf::ForOp>()) {
    if (auto wsLoop = getOuterWSLoop(parentFor))
      anchor = wsLoop;
  }

  OpBuilder allocBuilder(anchor);
  MemDescType backingType = withMutableMemory(alloc.getType(), true);
  auto backing =
      TMEMAllocOp::create(allocBuilder, alloc.getLoc(), backingType, Value());
  // Physical allocation metadata stays on the backing. ODS segment sizes are
  // reconstructed by the tokenless/sourceless builder and must not be copied.
  for (NamedAttribute attr : alloc->getAttrs()) {
    StringRef name = attr.getName().strref();
    if (isTmemInitPlacementAttr(name) || name == "operandSegmentSizes" ||
        name == "resultSegmentSizes")
      continue;
    backing->setAttr(attr.getName(), attr.getValue());
  }

  if (Value token = alloc.getToken(); token && !token.use_empty()) {
    Value poison =
        ub::PoisonOp::create(allocBuilder, alloc.getLoc(), token.getType());
    token.replaceAllUsesWith(poison);
  }

  OpBuilder storeBuilder(alloc);
  auto pred =
      arith::ConstantIntOp::create(storeBuilder, alloc.getLoc(), true, 1);
  auto store = TMEMStoreOp::create(storeBuilder, alloc.getLoc(),
                                   backing.getResult(), alloc.getSrc(), pred);
  copyTmemInitPlacementAttrs(alloc, pred);
  copyTmemInitPlacementAttrs(alloc, store);

  if (alloc.getType() == backing.getType()) {
    alloc.getResult().replaceAllUsesWith(backing.getResult());
  } else {
    replaceUsesAndPropagateType(storeBuilder, alloc, backing.getResult());
  }
  alloc.erase();
}

static triton::DescriptorStoreOp findDescriptorStoreConsumer(Value value,
                                                             Operation *user) {
  if (auto store = dyn_cast<triton::DescriptorStoreOp>(user)) {
    return store.getSrc() == value ? store : triton::DescriptorStoreOp();
  }

  auto convert = dyn_cast<ConvertLayoutOp>(user);
  if (!convert || convert.getSrc() != value)
    return {};

  Value converted = convert.getResult();
  for (Operation *convertUser : converted.getUsers()) {
    if (auto store = dyn_cast<triton::DescriptorStoreOp>(convertUser)) {
      if (store.getSrc() == converted)
        return store;
    }
  }

  return {};
}

static Attribute getDescriptorStoreConsumerEncoding(
    RankedTensorType tensorType,
    const DenseMap<int, SmallVector<OpOperand *>> &usesPerPartition) {
  Attribute descriptorEncoding;

  for (const auto &entry : usesPerPartition) {
    for (OpOperand *use : entry.second) {
      auto store = findDescriptorStoreConsumer(use->get(), use->getOwner());
      if (!store)
        continue;

      Attribute encoding =
          getEncodingFromDescriptor(store, tensorType, store.getDesc());
      if (descriptorEncoding && descriptorEncoding != encoding)
        return {};
      descriptorEncoding = encoding;
    }
  }

  return descriptorEncoding;
}

Value createCommunicationBuffer(
    OpBuilder &builder, ProducedValueInfo &producedValue,
    const DenseMap<int, SmallVector<OpOperand *>> &usesPerPartition) {
  auto result = producedValue.result;

  auto getDescriptorBackedMemDescType =
      [](Value result, triton::DescriptorOpInterface descOp) {
        auto allocTy = cast<MemDescType>(result.getType());
        auto tensorType =
            cast<RankedTensorType>(descOp->getResult(0).getType());
        auto encoding =
            getEncodingFromDescriptor(descOp, tensorType, descOp.getDesc());
        return MemDescType::get(
            tensorType.getShape(), tensorType.getElementType(), encoding,
            allocTy.getMemorySpace(), allocTy.getMutableMemory());
      };

  auto getSmemDescType = [](RankedTensorType tensorType, Value tensorResult,
                            Attribute encodingOverride = {}) {
    Attribute SharedMemorySpace =
        SharedMemorySpaceAttr::get(tensorType.getContext());
    Operation *defOp = tensorResult ? tensorResult.getDefiningOp() : nullptr;
    Attribute encoding = encodingOverride
                             ? encodingOverride
                             : (defOp && !isa<scf::ForOp>(defOp)
                                    ? getSharedEncoding(defOp)
                                    : getSharedEncoding(tensorType));
    return MemDescType::get(tensorType.getShape(), tensorType.getElementType(),
                            encoding, SharedMemorySpace);
  };

  MemDescType memDescType;
  if (auto opt = isDescLoadAndAlloc<LocalAllocOp>(result)) {
    memDescType = getDescriptorBackedMemDescType(result, opt->second);
  } else if (result.getDefiningOp<LocalAllocOp>()) {
    memDescType = dyn_cast<MemDescType>(result.getType());
  } else if (auto tensorType = dyn_cast<RankedTensorType>(result.getType())) {
    Attribute descriptorEncoding =
        getDescriptorStoreConsumerEncoding(tensorType, usesPerPartition);
    memDescType = getSmemDescType(tensorType, result, descriptorEncoding);
  } else if (isa<FloatType, IntegerType>(result.getType())) {
    auto tensorType = getTensorTypeFromScalar(builder, result);
    memDescType = getSmemDescType(tensorType, Value());
  } else {
    std::string msg = "createSemaphores: unsupported produced value type: " +
                      mlir::debugString(result.getType());
    llvm::report_fatal_error(msg.c_str());
  }

  auto allocBufType = withMutableMemory(memDescType, true);
  auto alloc = triton::nvws::createAlloc(builder, result.getLoc(), allocBufType,
                                         Value());
  return alloc->getResult(0);
}

int getTxCount(Operation *descOp) {
  auto getTensorTypeAndDesc =
      [](Operation *op) -> std::pair<RankedTensorType, Value> {
    if (auto loadOp = dyn_cast<triton::DescriptorLoadOp>(op)) {
      return {loadOp.getType(), loadOp.getDesc()};
    } else if (auto gatherOp = dyn_cast<triton::DescriptorGatherOp>(op)) {
      return {gatherOp.getType(), gatherOp.getDesc()};
    } else {
      llvm_unreachable("Unsupported operation type");
    }
  };
  auto [tensorType, desc] = getTensorTypeAndDesc(descOp);
  return getDescriptorLoadBytes(descOp, tensorType, desc);
}

void createNVWSDescriptorLoadOp(OpBuilder &builder, Operation *ttDescLoadOp,
                                Value dataBuf,
                                SetVector<int> const &producerPartitions,
                                Location loc) {
  auto txCount = getTxCount(ttDescLoadOp);
  if (auto descLoad = dyn_cast<triton::DescriptorLoadOp>(ttDescLoadOp)) {
    auto newDescLoad = triton::nvws::DescriptorLoadOp::create(
        builder, loc, descLoad.getDesc(), descLoad.getIndices(), txCount,
        dataBuf, descLoad.getCachePolicyAttr());
    newDescLoad->setAttrs(descLoad->getAttrs());
    setPartition(newDescLoad, producerPartitions);
  } else if (auto descGather =
                 dyn_cast<triton::DescriptorGatherOp>(ttDescLoadOp)) {
    auto newDescGather = triton::nvws::DescriptorGatherOp::create(
        builder, loc, descGather.getDesc(), descGather.getXOffsets(),
        descGather.getYOffset(), txCount, dataBuf);
    newDescGather->setAttrs(descGather->getAttrs());
    setPartition(newDescGather, producerPartitions);
  } else {
    llvm_unreachable("unknown descriptor op.");
  }
}

StageCluster getStageClusterForProducer(Value producedValue) {
  if (auto arg = dyn_cast<BlockArgument>(producedValue)) {
    Value prevProducedValue;
    do {
      prevProducedValue = producedValue;
      auto terminator = arg.getOwner()->getTerminator();
      if (!isa<scf::YieldOp>(terminator)) {
        return {};
      }
      producedValue = terminator->getOperand(arg.getArgNumber() - 1);
      arg = dyn_cast<BlockArgument>(producedValue);
    } while (arg && prevProducedValue != producedValue);
  }

  if (auto opt = isDescLoadAndAlloc<LocalAllocOp>(producedValue)) {
    return getStageCluster(opt->second);
  } else if (auto opt = isGlobalLoadAndAlloc<LocalAllocOp>(producedValue)) {
    return getStageCluster(opt->second);
  } else if (auto op = producedValue.getDefiningOp()) {
    return getStageCluster(op);
  } else {
    return {};
  }
}

SmallVector<Operation *>
createSemaphoreProducer(OpBuilder &builder, Value dataBuf,
                        ProducedValueInfo producedValue,
                        std::optional<int> wsTag = std::nullopt) {
  auto loc = producedValue.result.getLoc();
  Value result = producedValue.result;
  StageCluster stageCluster = getStageClusterForProducer(result);

  // Elect a partition to store the result in the communication buffer.
  SetVector<int> producerPartitions;
  producerPartitions.insert(producedValue.partitions.front());

  SmallVector<Operation *> staleOps;
  if (auto opt = isDescLoadAndAlloc<LocalAllocOp>(result)) {
    auto [alloc, descOp] = *opt;
    createNVWSDescriptorLoadOp(builder, descOp, dataBuf, producerPartitions,
                               loc);
    staleOps.push_back(alloc);
    staleOps.push_back(descOp);
  } else if (auto opt = isGlobalLoadAndAlloc<LocalAllocOp>(result)) {
    auto [alloc, load] = *opt;
    (void)load;
    // Meta schedules the regular load/local_alloc producer independently from
    // its MMA consumers. NVWS represents that channel as the original load
    // followed by an explicit store into the managed semaphore buffer.
    createInto<LocalStoreOp>(builder, loc, producerPartitions, stageCluster,
                             wsTag, alloc.getSrc(), dataBuf);
    staleOps.push_back(alloc);
  } else if (auto alloc = result.getDefiningOp<LocalAllocOp>()) {
    createInto<LocalStoreOp>(builder, loc, producerPartitions, stageCluster,
                             wsTag, alloc.getSrc(), dataBuf);
    staleOps.push_back(alloc);
  } else if (isa<RankedTensorType>(result.getType())) {
    if (auto descOp = result.getDefiningOp<triton::DescriptorOpInterface>()) {
      createNVWSDescriptorLoadOp(builder, descOp, dataBuf, producerPartitions,
                                 loc);
      staleOps.push_back(descOp);
    } else {
      createInto<LocalStoreOp>(builder, loc, producerPartitions, stageCluster,
                               wsTag, result, dataBuf);
    }
  } else if (isa<FloatType, IntegerType>(result.getType())) {
    auto tensorType = getTensorTypeFromScalar(builder, result);
    auto splatOp =
        createInto<triton::SplatOp>(builder, loc, producerPartitions,
                                    stageCluster, wsTag, tensorType, result);
    createInto<LocalStoreOp>(builder, loc, producerPartitions, stageCluster,
                             wsTag, splatOp, dataBuf);
  } else {
    std::string msg =
        "createSemaphoreProducer: unsupported produced value type: " +
        mlir::debugString(result.getType());
    llvm::report_fatal_error(msg.c_str());
  }

  return staleOps;
}

StageCluster getFirstUseStageCluster(const SetVector<Value> &producedResults,
                                     std::function<bool(Operation *)> filterUse,
                                     scf::ForOp forOp) {
  CoarseSchedule coarseSchedule;
  if (!forOp || failed(coarseSchedule.deSerialize(forOp)) ||
      producedResults.empty()) {
    return std::nullopt;
  }

  SmallVector<Operation *> ops;
  for (auto res : producedResults) {
    if (auto blockArg = dyn_cast<BlockArgument>(res)) {
      // If the producer is a block argument, this means we need to communicate
      // iteration arguments from the producer partition in the previous
      // iteration to the consumer partition in the current iteration. There
      // must be only one produced result in this case.
      assert(producedResults.size() == 1);
      auto block = blockArg.getOwner();
      auto forOp = cast<scf::ForOp>(block->getParentOp());
      auto opnd = forOp.getYieldedValues()[blockArg.getArgNumber() - 1];
      auto op = opnd.getDefiningOp();
      auto stageCluster = getStageCluster(op);
      return stageCluster;
    }
    auto op = res.getDefiningOp();
    ops.push_back(op);
  }

  auto firstOp =
      triton::getFirstUseOfPipelinedOp(ops, forOp, coarseSchedule, filterUse);
  if (!firstOp)
    return std::nullopt;
  return getStageCluster(firstOp);
}

void createSemaphoreConsumer(OpBuilder &builder, scf::ForOp loop, Value dataBuf,
                             const SetVector<Value> &results,
                             int consumerPartition,
                             SmallVector<OpOperand *> &uses,
                             std::optional<int> wsTag = std::nullopt) {

  // The vector "results" contains either
  // 1. One of local_load(desc_load()) or desc_load()
  // 2. Both of them
  assert(results.size() == 1 || results.size() == 2);
  auto loc = results[0].getLoc();

  scf::ForOp scheduledLoop;
  loop->walk([&](scf::ForOp op) {
    if (op->hasAttr(mlir::triton::kScheduledMaxStageAttrName)) {
      scheduledLoop = op;
    }
  });

  auto filterUse = [&](Operation *user) {
    if (hasPartition(user)) {
      return llvm::is_contained(getPartitionIds(user), consumerPartition);
    } else {
      return false;
    }
  };

  // Only use results defined inside the scheduled loop to place the load.
  SetVector<Value> resultsInScheduledLoop;
  for (Value v : results) {
    if (Operation *defOp = v.getDefiningOp()) {
      if (scheduledLoop && defOp != scheduledLoop &&
          scheduledLoop->isAncestor(defOp))
        resultsInScheduledLoop.insert(v);
    }
  }

  auto stageClusterEnter =
      getFirstUseStageCluster(resultsInScheduledLoop, filterUse, scheduledLoop);
  SetVector<int> consumerPartitions;
  consumerPartitions.insert(consumerPartition);
  if (!stageClusterEnter) {
    for (OpOperand *use : uses) {
      if (getPartitionIds(use) != consumerPartitions)
        continue;
      if (auto stageCluster = getStageCluster(use->getOwner())) {
        stageClusterEnter = stageCluster;
        break;
      }
    }
  }

  auto replaceUsesWithLocalLoad = [&](Value result, StageCluster stageCluster) {
    auto loadOp =
        createInto<LocalLoadOp>(builder, loc, consumerPartitions, stageCluster,
                                wsTag, result.getType(), dataBuf);

    for (auto use : uses) {
      if (use->get() == result) {
        use->set(loadOp.getResult());
      }
    }
  };

  for (auto result : results) {
    if (auto localAlloc = result.getDefiningOp<LocalAllocOp>()) {
      auto callback = [&](Operation *oldOp, Operation *newOp) {
        assert(llvm::is_contained(getPartitionIds(oldOp), consumerPartition));
        setPartition(newOp, consumerPartitions);
      };
      replaceUsesAndPropagateType(builder, localAlloc, dataBuf, callback);
    } else if (isa<RankedTensorType>(result.getType())) {
      replaceUsesWithLocalLoad(result, stageClusterEnter);
    } else if (isa<FloatType, IntegerType>(result.getType())) {
      auto tensorType = getTensorTypeFromScalar(builder, result);
      auto localLoadOp = createInto<LocalLoadOp>(
          builder, loc, consumerPartitions, stageClusterEnter, wsTag,
          tensorType, dataBuf);
      auto scalar =
          createInto<triton::UnsplatOp>(builder, loc, consumerPartitions,
                                        stageClusterEnter, wsTag, localLoadOp);
      for (auto use : uses) {
        use->set(scalar);
      }
    } else {
      std::string msg =
          "createSemaphoreConsumer: unsupported produced value type: " +
          mlir::debugString(result.getType());
      llvm::report_fatal_error(msg.c_str());
    }
  }
}

Operation *getEarliestUserInBlock(Block *block, ArrayRef<OpOperand *> uses) {
  OpOperand *use =
      *llvm::min_element(uses, [block](OpOperand *lhs, OpOperand *rhs) {
        auto lhsOwner = block->findAncestorOpInBlock(*lhs->getOwner());
        auto rhsOwner = block->findAncestorOpInBlock(*rhs->getOwner());
        return lhsOwner->isBeforeInBlock(rhsOwner);
      });
  return block->findAncestorOpInBlock(*use->getOwner());
}

bool insertSemaphoresForUses(
    OpBuilder &builder, scf::ForOp loop, Block *block,
    ProducedValueInfo producedValue,
    DenseMap<int, SetVector<Value>> &resultsPerPartition,
    DenseMap<int, SmallVector<OpOperand *>> &usesPerPartition,
    std::optional<int> wsTag = std::nullopt) {
  if (resultsPerPartition.empty()) {
    return false;
  }

  Value dataBuf;
  {
    OpBuilder::InsertionGuard g(builder);
    auto wsLoop = getOuterWSLoop(loop);
    builder.setInsertionPoint(wsLoop);
    dataBuf =
        createCommunicationBuffer(builder, producedValue, usesPerPartition);
  }

  auto staleOps =
      createSemaphoreProducer(builder, dataBuf, producedValue, wsTag);

  for (auto [consumerPartition, results] : resultsPerPartition) {
    OpBuilder::InsertionGuard g(builder);
    auto earliestUser =
        getEarliestUserInBlock(block, usesPerPartition[consumerPartition]);
    builder.setInsertionPoint(earliestUser);
    createSemaphoreConsumer(builder, loop, dataBuf, results, consumerPartition,
                            usesPerPartition[consumerPartition], wsTag);
  }

  for (auto op : staleOps) {
    op->erase();
  }

  return true;
}

bool insertSemaphores(OpBuilder &builder, scf::ForOp loop, Block *block,
                      ProducedValueInfo producedValue) {
  // Collect uses of local_alloc(desc_load()) or desc_load() results by each
  // partition
  DenseMap<int, SetVector<Value>> resultsPerPartition;
  DenseMap<int, SmallVector<OpOperand *>> usesPerPartition;
  auto processResultUses = [&](Value result) {
    for (auto &use : result.getUses()) {
      auto user = use.getOwner();
      // if use is outside ttg.ws, it may not have partition ids, skip it
      if (!hasPartition(user))
        continue;
      auto userPartitions = getPartitionIds(&use);
      for (auto id : producedValue.partitions) {
        userPartitions.remove(id);
      }
      for (auto id : userPartitions) {
        resultsPerPartition[id].insert(result);
        usesPerPartition[id].push_back(&use);
      }
    }
  };

  processResultUses(producedValue.result);

  if (auto opt = isDescLoadAndAlloc<LocalAllocOp>(producedValue.result)) {
    // Process the register use as well
    auto alloc = opt->first;
    processResultUses(alloc.getSrc());
  }

  return insertSemaphoresForUses(builder, loop, block, producedValue,
                                 resultsPerPartition, usesPerPartition);
}

bool insertLoopResultSemaphores(OpBuilder &builder, scf::ForOp loop) {
  auto wsTag = getWarpSpecializeTag(loop);
  auto partitionOutputs = getPartitionOutputs(loop);
  bool changed = false;

  for (auto [idx, result] : llvm::enumerate(loop.getResults())) {
    if (!isa<RankedTensorType>(result.getType()))
      continue;
    if (idx >= partitionOutputs.size())
      continue;

    ProducedValueInfo producedValue{partitionOutputs[idx], result};
    DenseMap<int, SetVector<Value>> resultsPerPartition;
    DenseMap<int, SmallVector<OpOperand *>> usesPerPartition;

    for (auto &use : result.getUses()) {
      Operation *user = use.getOwner();
      if (!hasPartition(user))
        continue;
      if (wsTag) {
        auto userTag = getWarpSpecializeTag(user);
        if (!userTag || *userTag != *wsTag)
          continue;
      }
      if (loop->getBlock() != user->getBlock() &&
          !loop->getBlock()->findAncestorOpInBlock(*user))
        continue;

      auto userPartitions = getPartitionIds(&use);
      for (auto id : producedValue.partitions)
        userPartitions.remove(id);
      for (auto id : userPartitions) {
        resultsPerPartition[id].insert(result);
        usesPerPartition[id].push_back(&use);
      }
    }

    OpBuilder::InsertionGuard g(builder);
    builder.setInsertionPointAfter(loop);
    changed |=
        insertSemaphoresForUses(builder, loop, loop->getBlock(), producedValue,
                                resultsPerPartition, usesPerPartition, wsTag);
  }

  return changed;
}

} // namespace

class NVWSInsertAllocas
    : public triton::impl::NVWSInsertAllocasBase<NVWSInsertAllocas> {
public:
  void runOnFunction(triton::FuncOp func) {
    SmallVector<scf::ForOp> loops;
    func.walk([&](scf::ForOp loop) {
      if (loop->hasAttr(triton::kWarpSpecializeAttrName) && hasPartition(loop))
        loops.push_back(loop);
    });

    if (loops.empty())
      return;

    // Canonicalize sourceful TMEM allocations only when ownership crosses a
    // partition boundary. Same-partition allocations need no semaphore and
    // keep their compact sourceful representation.
    SmallVector<TMEMAllocOp> sourcefulTmemAllocs;
    func.walk([&](TMEMAllocOp alloc) {
      if (alloc.getSrc() && isUsedInMultiplePartitions(alloc))
        sourcefulTmemAllocs.push_back(alloc);
    });
    for (TMEMAllocOp alloc : sourcefulTmemAllocs)
      normalizeSourcefulTmemAlloc(alloc);

    for (scf::ForOp loop : loops) {
      // Communicate iter_args across partitions
      loop.walk([&](scf::ForOp forOp) {
        // Communicate tensor arguments in iter_args from producer partition in
        // current iteration to consumer partition in previous iteration or
        // initial value
        for (auto arg : forOp.getRegionIterArgs()) {
          if (isa<RankedTensorType, FloatType, IntegerType>(arg.getType())) {
            auto producerPartition =
                getPartitionOutputs(forOp)[arg.getArgNumber() - 1];
            ProducedValueInfo producedValue{producerPartition, arg};
            OpBuilder builder(forOp);
            builder.setInsertionPointToStart(forOp.getBody());
            insertSemaphores(builder, loop, forOp.getBody(), producedValue);
          }
        }
      });

      // To handle cases where desc_load result in registers is used as is in
      // addition to being consumed by local_alloc op, we process
      // local_alloc(desc_load()) first, followed by remaining register uses of
      // desc_load results.
      SmallVector<Operation *> memoryOps;
      loop.walk([&](Operation *op) {
        if (op->getNumResults() > 0 &&
            (isDescLoadAndAlloc<LocalAllocOp>(op->getResult(0)) ||
             isa<LocalAllocOp>(op))) {
          memoryOps.push_back(op);
        }
      });

      for (auto op : memoryOps) {
        auto producedValues = getProducedValues(op, loop.getBody());
        for (auto producedValue : producedValues) {
          OpBuilder builder(op);
          insertSemaphores(builder, loop, op->getBlock(), producedValue);
        }
      }

      // handle non-tmem ops in the loop, including uses of desc_load results.
      DenseSet<Operation *> preExistingOps;
      loop.walk([&](Operation *op) { preExistingOps.insert(op); });
      loop.walk([&](Operation *op) {
        if (!preExistingOps.contains(op))
          return WalkResult::advance();
        if (op == loop || op->hasTrait<OpTrait::MemDescViewTrait>() ||
            isa<MMAv5OpInterface, TMEMAllocOp, TMEMStoreOp>(op)) {
          return WalkResult::advance();
        }
        auto producedValues = getProducedValues(op, loop.getBody());
        for (auto producedValue : producedValues) {
          OpBuilder builder(op);
          builder.setInsertionPointAfter(op);
          insertSemaphores(builder, loop, op->getBlock(), producedValue);
        }
        return WalkResult::advance();
      });

      OpBuilder builder(loop);
      insertLoopResultSemaphores(builder, loop);
    }
  }

  void runOnOperation() override {
    getOperation().walk([&](triton::FuncOp func) { runOnFunction(func); });
  }
};

} // namespace triton
} // namespace mlir
