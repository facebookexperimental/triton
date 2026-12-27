#include "CodePartitionUtility.h"
#include "TMEMUtils.h"
#include "WSBarrierAnalysis.h"
#include "WarpSpecializationPipeline.h"
#include "mlir/Analysis/SliceAnalysis.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/UB/IR/UBOps.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Interfaces/InferTypeOpInterface.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/Passes.h"
#include "mlir/Transforms/RegionUtils.h"
#include "nvidia/hopper/include/Transforms/Passes.h"
#include "nvidia/include/Dialect/NVWS/IR/Dialect.h"
#include "triton/Analysis/BufferRegion.h"
#include "triton/Analysis/Utility.h"
#include "triton/Dialect/Triton/IR/Utility.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/Transforms/Partition.h"
#include "triton/Dialect/TritonGPU/Transforms/PipeliningUtility.h"
#include "triton/Dialect/TritonGPU/Transforms/TritonGPUConversion.h"
#include "triton/Dialect/TritonGPU/Transforms/Utility.h"
#include "triton/Dialect/TritonInstrument/IR/Dialect.h"
#include "triton/Dialect/TritonNvidiaGPU/IR/Dialect.h"
#include "triton/Dialect/TritonNvidiaGPU/Transforms/TMAUtilities.h"
#include "triton/Tools/Sys/GetEnv.h"
#include "llvm/ADT/MapVector.h"
#include <unordered_set>

namespace tt = mlir::triton;
namespace ttg = mlir::triton::gpu;
namespace tti = mlir::triton::instrument;
namespace ttng = ::mlir::triton::nvidia_gpu;
namespace ttnvws = ::mlir::triton::nvws;
namespace mlir {

#define DEBUG_TYPE "nvgpu-ws-code-partition"
#define DBGS() (llvm::dbgs() << "[" DEBUG_TYPE "]: ")
#define LDBG(X) LLVM_DEBUG(DBGS() << X << "\n")

// After insertAsyncComm creates WSBarrier endpoints with dstTask, inject the
// channelGraph computed from the full set of channels.
static void
injectChannelGraphOnWSBarrierEndpoints(triton::FuncOp &funcOp,
                                       ArrayRef<Channel *> channels) {
  auto graph = buildChannelGraph(channels);
  auto regionInfo = buildWSBarrierOrderedRegionRanges(funcOp, graph);
  if (graph.empty())
    return;
  funcOp.walk([&](Operation *op) {
    if (!isWSBarrierEndpoint(op))
      return;
    auto constraints = op->getAttrOfType<DictionaryAttr>("constraints");
    if (!constraints)
      return;
    auto wsAttr = WSBarrierAttr::parse(constraints);
    if (!wsAttr.dstTask)
      return;
    auto taskIds = getAsyncTaskIds(op);
    if (taskIds.size() != 1)
      return;
    int srcTask = taskIds[0];
    int dstTask = wsAttr.dstTask.getInt();
    auto it = graph.find({srcTask, dstTask});
    if (it != graph.end()) {
      auto regionIt = regionInfo.find(op);
      std::optional<int> parentId;
      std::optional<int> minRegionId;
      std::optional<int> maxRegionId;
      if (regionIt != regionInfo.end()) {
        parentId = regionIt->second.parentId;
        minRegionId = regionIt->second.minRegionId;
        maxRegionId = regionIt->second.maxRegionId;
      }
      op->setAttr("constraints",
                  injectChannelGraph(funcOp.getContext(), constraints,
                                     it->second, parentId, minRegionId,
                                     maxRegionId));
    }
  });
}

/// Lower token annotations by injecting inline ConsumerWaitOp/ConsumerReleaseOp
/// into the tile body. Used for multi-task SubtiledRegionOps that are lowered
/// before doTokenLowering runs (the inline ops survive into warp partitions
/// and get converted to mbarriers by doTokenLowering later).
/// If `op` is inside a SubtiledRegionOp's tile region, return that op.
static ttng::SubtiledRegionOp getEnclosingSubtiledRegionTile(Operation *op) {
  for (Operation *parent = op->getParentOp(); parent;
       parent = parent->getParentOp()) {
    if (auto subtiled = dyn_cast<ttng::SubtiledRegionOp>(parent)) {
      if (op->getParentRegion() == &subtiled.getTileRegion())
        return subtiled;
      return nullptr;
    }
  }
  return nullptr;
}

namespace {

unsigned getNumBuffersOrDefault(scf::ForOp forOp, unsigned numBuffers) {
  // Use the attribute attached to the loop if it exists otherwise use the
  // global control.
  if (!forOp->hasAttr(mlir::triton::kNumStagesAttrName))
    return numBuffers;
  return mlir::cast<IntegerAttr>(
             forOp->getAttr(mlir::triton::kNumStagesAttrName))
      .getInt();
}

// Get the bufferIdx and phase for the last iteration of the immediate scope.
std::pair<Value, Value>
getOutOfScopeBufferIdxAndPhase(OpBuilderWithAsyncTaskIds &builder,
                               Operation *op, unsigned numBuffers,
                               const DenseSet<Operation *> &regionsWithChannels,
                               ReuseConfig *config, int reuseGroupIdx) {
  // Get the current in-scope accumulation count for op.
  Value accumCnt =
      getAccumCount(builder, op, regionsWithChannels, config, reuseGroupIdx);

  // Get the out-of-scope accumulation count.
  assert(isa<BlockArgument>(accumCnt) &&
         "Expected accumCnt to be a block argument");
  auto bbArg = dyn_cast<BlockArgument>(accumCnt);
  Operation *bbAargOwner = bbArg.getOwner()->getParentOp();
  if (auto forOp = dyn_cast<scf::ForOp>(bbAargOwner)) {
    accumCnt = forOp.getResult(bbArg.getArgNumber() - 1);
  } else if (auto whileOp = dyn_cast<scf::WhileOp>(bbAargOwner)) {
    if (bbArg.getOwner() == whileOp.getBeforeBody()) {
      auto slot =
          getLoopCarriedSlot(cast<LoopLikeOpInterface>(whileOp.getOperation()),
                             bbArg.getArgNumber());
      assert(slot.result && "expected accumCnt while arg to have a result");
      accumCnt = slot.result;
    } else {
      accumCnt = whileOp.getResult(bbArg.getArgNumber());
    }
  } else {
    llvm_unreachable("Unexpected block argument owner");
  }

  // The accumulation count is one past the last iteration. Subtract one to get
  // the last valid iteration index.
  auto loc = bbAargOwner->getLoc();
  Value one = builder.createWithAsyncTaskIds<arith::ConstantIntOp>(loc, 1, 64);
  accumCnt = builder.createWithAsyncTaskIds<arith::SubIOp>(loc, accumCnt, one);

  return getBufferIdxAndPhase(builder, op->getLoc(), accumCnt, numBuffers);
}

// Find transitive users of the root op. Track through control flow ops (such as
// yield) to get to the real users.
void getTransitiveUsers(Value root,
                        SetVector<std::pair<Operation *, unsigned>> &users) {
  for (Operation *userOp : root.getUsers()) {
    if (auto yieldOp = dyn_cast<scf::YieldOp>(userOp)) {
      for (OpOperand &operand : yieldOp->getOpOperands()) {
        if (operand.get() == root) {
          Operation *parentOp = yieldOp->getParentOp();
          if (auto whileOp = dyn_cast<scf::WhileOp>(parentOp)) {
            getTransitiveUsers(
                whileOp.getBeforeArguments()[operand.getOperandNumber()],
                users);
          } else {
            auto result = parentOp->getResult(operand.getOperandNumber());
            getTransitiveUsers(result, users);
          }
        }
      }
    } else if (auto condOp = dyn_cast<scf::ConditionOp>(userOp)) {
      auto whileOp = cast<scf::WhileOp>(condOp->getParentOp());
      for (OpOperand &operand : condOp.getArgsMutable()) {
        if (operand.get() == root) {
          unsigned resultIdx = operand.getOperandNumber() - 1;
          getTransitiveUsers(whileOp.getResult(resultIdx), users);
          getTransitiveUsers(whileOp.getAfterArguments()[resultIdx], users);
        }
      }
    } else {
      // find operand index of root
      unsigned operandIndex = 0;
      for (OpOperand &operand : userOp->getOpOperands()) {
        if (operand.get() == root) {
          break;
        }
        operandIndex++;
      }
      assert(operandIndex < userOp->getNumOperands() &&
             "root is not an operand of userOp");
      users.insert({userOp, operandIndex});
    }
  }
}

// When traversing MMAv5, producerOp can be either the defining op of operand
// A or the accumulator.
void createChannel(Operation *producerOp, mlir::DominanceInfo &dom,
                   SmallVector<std::unique_ptr<Channel>> &channels,
                   bool opndAOfGen5, unsigned producerNumBuffers) {
  // For TMEM channels, op is MMAv5 op, producerOp can be either A operand
  // or accumulator.
  auto producerTaskIds = getAsyncTaskIds(producerOp);
  auto producerTaskId = producerTaskIds.front();
  for (auto result : producerOp->getResults()) {
    if (result.use_empty()) {
      continue;
    }

    SetVector<std::pair<Operation *, unsigned>> users;
    getTransitiveUsers(result, users);
    LDBG("getTransitiveUsers returns " << users.size());
    for (auto user : users) {
      auto userOp = user.first;
      if (producerOp == userOp && !opndAOfGen5)
        continue;
      // rule out users that are not dominated by op
      if (producerOp->getBlock() != userOp->getBlock()) {
        if (!dom.properlyDominates(producerOp->getParentOp(), userOp)) {
          continue;
        }
      } else {
        if (!dom.properlyDominates(producerOp, userOp) && producerOp != userOp)
          continue;
      }

      auto consumerTaskIds = getAsyncTaskIds(userOp);
      if (consumerTaskIds.empty())
        continue;
      // Remove producer task id from consumerTaskIds.
      auto iter = std::remove(consumerTaskIds.begin(), consumerTaskIds.end(),
                              producerTaskId);
      consumerTaskIds.erase(iter, consumerTaskIds.end());

      // Add a channel from the single producer task to consumerTaskIds.
      if (consumerTaskIds.size() > 0) {
        DataChannelKind channelKind = DataChannelKind::SMEM;
        if (isa<ttng::TMEMAllocOp, ttng::TMEMStoreOp, ttng::MMAv5OpInterface>(
                producerOp)) {
          channelKind = DataChannelKind::TMEM;
        } else if (auto tAllocOp = dyn_cast<ttg::LocalAllocOp>(producerOp)) {
          channelKind = DataChannelKind::SMEM;
        } else {
          channelKind = DataChannelKind::REG;
        }

        if (isa<scf::ForOp>(userOp)) {
          LDBG("createChannel with dstOp ForOp: producerId "
               << producerTaskId << " number of consumerIds "
               << consumerTaskIds.size());
          auto *tSrc = userOp->getOperand(user.second).getDefiningOp();
          if (isa<scf::ForOp>(tSrc)) {
            LDBG("createChannel with srcOp ForOp");
            continue;
          }
        }
        channels.push_back(std::make_unique<Channel>(
            producerTaskId, consumerTaskIds, userOp, user.second,
            producerNumBuffers, channels.size(), channelKind));
        channels.back()->srcName =
            getOutermostNameFromLoc(producerOp->getLoc());
      }
    }
  }
}

// Can be one end of the channel.
static bool isChannelAnchorOp(Operation *op) {
  if (isa<tt::LoadOp>(op) ||
      isa<mlir::triton::DotOpInterface, ttng::TMEMStoreOp>(op))
    return true;
  // Local alloc op with a register operand can be the producer of a channel.
  if (auto allocOp = dyn_cast<ttg::LocalAllocOp>(op)) {
    if (allocOp.getSrc())
      return true;
  }
  if (auto allocOp = dyn_cast<ttng::TMEMAllocOp>(op)) {
    if (allocOp.getSrc())
      return true;
  }
  // Any computation tensor op?
  if (dyn_cast<arith::ConstantOp>(op) || dyn_cast<scf::IfOp>(op) ||
      dyn_cast<scf::ForOp>(op))
    return false;
  for (auto result : op->getResults()) {
    if (auto tensorType = dyn_cast<RankedTensorType>(result.getType()))
      return true;
  }
  return false;
}

// Loads will be in producer warp groups. For now, we only allow a single
// warp group/task for a producer. For each LoadOp, create a channel from it
// to any direct user which belongs to a different taskId.
void collectAsyncChannels(SmallVector<std::unique_ptr<Channel>> &channels,
                          triton::FuncOp &funcOp, unsigned numBuffers) {
  mlir::DominanceInfo dom(funcOp);
  funcOp.walk([&](Operation *producerOp) {
    // FIXME: It is possible that a local_alloc can start a channel, when a
    // gemm's operand is in smem and comes from local_alloc.
    if (isChannelAnchorOp(producerOp)) {
      auto producerTaskIds = getAsyncTaskIds(producerOp);
      if (producerTaskIds.empty() || producerTaskIds.size() > 1) {
        LLVM_DEBUG({
          LDBG(" ignoring ops without async task id or with multiple task "
               "ids: ");
          producerOp->dump();
        });
        return;
      }
      auto producerTaskId = producerTaskIds.front();
      unsigned producerNumBuffers = numBuffers;
      if (auto forOp = producerOp->getParentOfType<scf::ForOp>()) {
        producerNumBuffers = getNumBuffersOrDefault(forOp, numBuffers);
      }

      // If the consumer is in a different task, create a channel.
      createChannel(producerOp, dom, channels, false, producerNumBuffers);
    }
  });

  LLVM_DEBUG({
    LDBG("\n\n");
    LDBG(channels.size() << " async channels:");
    for (unsigned i = 0; i < channels.size(); i++) {
      const auto &channel = channels[i];
      LDBG("channel [" << i << "]  " << to_string(channel->channelKind));
      LDBG("producer op: " << channel->relation.first);
      channel->getSrcOp()->dump();
      for (auto &asyncTaskId : channel->relation.second)
        LDBG("consumer: " << asyncTaskId);
      channel->getDstOp()->dump();
      LDBG("numBuffers: " << channel->getNumBuffers() << "\n");
    }
  });
}

Operation *getUniqueActualConsumer(Operation *consumerOp) {
  auto consumers = getActualConsumers(consumerOp);
  return consumers.size() == 1 ? consumers[0] : consumerOp;
}

Operation *getUniqueActualConsumer(Operation *consumerOp, AsyncTaskId taskId) {
  auto consumers = getActualConsumers(consumerOp);
  if (consumers.size() == 1)
    return consumers[0];
  // Check to see if there is only one consumer with the specific taskId.
  Operation *uniqOp = nullptr;
  for (auto *op : consumers) {
    SmallVector<AsyncTaskId> asyncTasks = getAsyncTaskIds(op);
    assert(asyncTasks.size() > 0);
    if (asyncTasks.size() > 1)
      return consumerOp;
    if (asyncTasks[0] == taskId) {
      if (uniqOp)
        return consumerOp;
      uniqOp = op;
    }
  }
  return uniqOp ? uniqOp : consumerOp;
}

static Operation *getLastOpInBlock(DenseSet<Operation *> &ops) {
  Operation *tailConsumer = nullptr;
  Operation *first = *(ops.begin());
  auto cBlock = first->getParentOp();
  bool inOneBlock = true;
  DenseSet<Operation *> blocks;
  for (auto *op : ops) {
    blocks.insert(op->getParentOp());
    if (op->getParentOp() != cBlock) {
      inOneBlock = false;
      break;
    }
  }
  // The ops sit in a loop body: an scf.for body, or the after region of a
  // dynamic persistent scf.while whose K loop folded away.
  auto bodyOf = [&](Operation *parent) -> Block * {
    assert((isa<scf::ForOp, scf::WhileOp>(parent)));
    for (auto *op : ops)
      if (op->getParentOp() == parent)
        return op->getBlock();
    llvm_unreachable("no op in the parent loop");
  };
  if (inOneBlock) {
    for (auto &op : reverse(bodyOf(cBlock)->getOperations())) {
      if (ops.count(&op)) {
        tailConsumer = &op;
        break;
      }
    }
    return tailConsumer;
  }
  // Handle ops in different blocks: find the last op in the last block.
  // find the last block in blocks
  auto *lastB = *(blocks.begin());
  for (auto *block : blocks) {
    if (block == lastB)
      continue;
    if (appearsBefore(lastB, block))
      lastB = block;
  }
  for (auto &op : reverse(bodyOf(lastB)->getOperations())) {
    if (ops.count(&op)) {
      tailConsumer = &op;
      break;
    }
  }
  return tailConsumer;
}

// Reorder operations in epilogs to pack ops on a dependency chain as close as
// possible.
void reorderEpilogOps(const SmallVector<Channel *> &channels,
                      triton::FuncOp funcOp) {

  llvm::SetVector<Block *> epliogBlocks;
  funcOp->walk([&](Operation *op) {
    if (isa<tt::DescriptorStoreOp, tt::StoreOp>(op)) {
      epliogBlocks.insert(op->getBlock());
    }
  });

  auto lastInBlockOperand = [](Operation *op) {
    Operation *lastOperandOp = nullptr;
    for (auto opnd : op->getOperands()) {
      if (auto defOp = opnd.getDefiningOp()) {
        if (defOp->getBlock() != op->getBlock())
          continue;
        if (!lastOperandOp || !defOp->isBeforeInBlock(lastOperandOp))
          lastOperandOp = defOp;
      }
    }
    return lastOperandOp;
  };

  auto firstInBlockUser = [](Operation *op) {
    Operation *firstUser = nullptr;
    for (Operation *user : op->getUsers()) {
      if (user->getBlock() != op->getBlock())
        continue;
      if (!firstUser || user->isBeforeInBlock(firstUser))
        firstUser = user;
    }
    return firstUser;
  };

  for (auto block : epliogBlocks) {
    LLVM_DEBUG({
      LDBG("\n");
      LDBG("reordering epilog block");
      block->dump();
      LDBG("\n");
    });
    // Find the last scf::ForOp in the block
    SetVector<Operation *> epilogOps;
    std::map<AsyncTaskId, SmallVector<Operation *>> channelOps;
    for (Operation &op : reverse(*block)) {
      if (isa<scf::ForOp, scf::IfOp>(op))
        break;
      // Never treat the block terminator (e.g. scf.yield) as an epilog op.
      // When the epilogue store lives inside the loop body, the terminator is
      // block.back() and would otherwise be swept into epilogOps; a channel
      // consumer whose forward slice reaches the loop-carried yield (e.g. the
      // tmem_load accumulator token) then moves scf.yield out of terminator
      // position, leaving the block without a valid terminator.
      if (op.hasTrait<OpTrait::IsTerminator>())
        continue;
      epilogOps.insert(&op);
    }

    // Bail out if there's any barrier ops in epilogOps
    bool hasBarrierOps = false;
    for (auto op : epilogOps) {
      if (isa<ttng::WaitBarrierOp, ttng::ArriveBarrierOp,
              ttng::NamedBarrierArriveOp, ttng::NamedBarrierWaitOp,
              ttng::AsyncCopyMbarrierArriveOp, gpu::BarrierOp>(op)) {
        hasBarrierOps = true;
        break;
      }
    }

    if (hasBarrierOps)
      continue;

    for (auto channel : channels) {
      if (epilogOps.contains(channel->getDstOp()))
        channelOps[channel->relation.first].push_back(channel->getDstOp());
    }

    // createBuffer inserts local_store ops in producer order, but TMA store
    // consumers execute in descriptor_store order. Preserve that order for
    // stores to the same descriptor so buffer reuse and wait rotation see the
    // same sequence on both sides of the channel. With early TMA store
    // lowering the consumer is already an async_tma_copy_local_to_global.
    auto restoreDescriptorStoreProducerOrder = [&]() {
      DenseMap<Operation *, unsigned> opOrder;
      unsigned order = 0;
      for (Operation &op : *block)
        opOrder[&op] = order++;

      auto getStoreDesc = [](Operation *op) -> Value {
        if (auto store = dyn_cast<tt::DescriptorStoreOp>(op))
          return store.getDesc();
        if (auto copy = dyn_cast<ttng::AsyncTMACopyLocalToGlobalOp>(op))
          return copy.getDesc();
        return nullptr;
      };
      auto getDescriptorStore = [&](Operation *op) -> Operation * {
        if (getStoreDesc(op))
          return op;
        for (Operation *user : op->getUsers()) {
          if (getStoreDesc(user))
            return user;
        }
        return nullptr;
      };

      using StoreChannel = std::pair<Operation *, Channel *>;
      llvm::MapVector<Value, SmallVector<StoreChannel>> channelsByDesc;
      for (auto *channel : channels) {
        Operation *dstOp = channel->getDstOp();
        if (!epilogOps.contains(dstOp))
          continue;
        Operation *store = getDescriptorStore(dstOp);
        if (!store || store->getBlock() != block)
          continue;
        Operation *srcOp = channel->getSrcOp();
        if (!srcOp || srcOp->getBlock() != block)
          continue;
        channelsByDesc[getStoreDesc(store)].push_back({store, channel});
      }

      auto canMoveAfter = [](Operation *op, Operation *insertAfter) {
        if (!op || !insertAfter || op == insertAfter)
          return false;
        if (op->getBlock() != insertAfter->getBlock())
          return false;
        if (insertAfter->isBeforeInBlock(op))
          return false;
        for (Operation *user : op->getUsers()) {
          if (user->getBlock() != op->getBlock())
            continue;
          if (op->isBeforeInBlock(user) && !insertAfter->isBeforeInBlock(user))
            return false;
        }
        return true;
      };

      for (auto &[desc, storeChannels] : channelsByDesc) {
        if (storeChannels.size() < 2)
          continue;
        llvm::stable_sort(storeChannels,
                          [&](const StoreChannel &a, const StoreChannel &b) {
                            return opOrder[a.first] < opOrder[b.first];
                          });

        Operation *prevSrcOp = nullptr;
        for (auto &[store, channel] : storeChannels) {
          Operation *srcOp = channel->getSrcOp();
          if (canMoveAfter(srcOp, prevSrcOp))
            srcOp->moveAfter(prevSrcOp);
          prevSrcOp = srcOp;
        }
      }
    };

    // Streamlining reorders ops by their SSA operands alone. That is safe for
    // a register chain, but a memory consumer has no SSA edge to its producer
    // when the producer writes into a buffer instead of returning a value
    // (nvws.descriptor_load fills an SMEM buffer and yields nothing). Hoisting
    // such a consumer next to its last operand can lift it *above* its
    // producer, inverting the channel; insertAsyncComm then sees a
    // consumer-before-producer pair it has no way to synchronize. Refuse to
    // hoist an op above another op that touches one of the same underlying
    // buffers. Sinking, and ops with no memdesc operand, are unaffected.
    auto hoistsAcrossMemoryOp = [&](Operation *op, Operation *insertAfter) {
      if (!insertAfter->isBeforeInBlock(op))
        return false;
      DenseSet<Value> roots;
      for (Value v : op->getOperands())
        if (isa<ttg::MemDescType>(v.getType()))
          roots.insert(mlir::getMemDescRoot(v));
      if (roots.empty())
        return false;
      for (Operation *cur = insertAfter->getNextNode(); cur && cur != op;
           cur = cur->getNextNode()) {
        if (isMemDescView(cur))
          continue;
        for (Value v : cur->getOperands())
          if (isa<ttg::MemDescType>(v.getType()) &&
              roots.contains(mlir::getMemDescRoot(v)))
            return true;
      }
      return false;
    };

    // A TMA staging write has no memdesc operand, so hoistsAcrossMemoryOp
    // misses it. The staging allocs later share a ring of K copies, so a write
    // hoisted above an earlier TMA op can overwrite a slot that op still reads.
    auto isTMAStoreLike = [](Operation *op) {
      return isa<ttng::AsyncTMACopyLocalToGlobalOp, ttng::AsyncTMAReduceOp>(op);
    };
    auto hoistsStagingWriteAcrossTMAOp = [&](Operation *op,
                                             Operation *insertAfter) {
      auto alloc = dyn_cast<ttg::LocalAllocOp>(op);
      if (!alloc || !alloc.getSrc() || !insertAfter->isBeforeInBlock(op))
        return false;
      if (llvm::none_of(op->getUsers(), isTMAStoreLike))
        return false;
      for (Operation *cur = insertAfter->getNextNode(); cur && cur != op;
           cur = cur->getNextNode())
        if (isTMAStoreLike(cur))
          return true;
      return false;
    };

    // Streamline ops on a channel chain.
    // Starting with producers with smaller task ids, moving forward
    // dependencies of the consumer ops close to the them.
    for (auto item : channelOps) {
      for (auto op : item.second) {
        SetVector<Operation *> forwardSlice;
        (void)getForwardSlice(op, &forwardSlice);
        for (auto &depOp : reverse(forwardSlice)) {
          if (!epilogOps.contains(depOp))
            continue;
          // push depOp to be right after its operands
          auto lastOpndOp = lastInBlockOperand(depOp);
          if (lastOpndOp && !hoistsAcrossMemoryOp(depOp, lastOpndOp) &&
              !hoistsStagingWriteAcrossTMAOp(depOp, lastOpndOp))
            depOp->moveAfter(lastOpndOp);
        }
      }
    }

    // Group store ops based on types.
    SmallVector<SmallVector<Operation *, 2>, 2> storeBuckets(2);
    for (auto op : reverse(epilogOps)) {
      if (isa<tt::DescriptorStoreOp>(op))
        storeBuckets[0].push_back(op);
      if (isa<tt::StoreOp>(op))
        storeBuckets[1].push_back(op);
    }

    if (storeBuckets[0].size() != storeBuckets[1].size()) {
      restoreDescriptorStoreProducerOrder();
      continue;
    }

    // Reorder store operations in the sequence:
    //   bucket[0][N], bucket[1][N],
    //   bucket[0][N-1], bucket[1][N-1],
    //   ...
    //   bucket[0][0], bucket[1][0].
    //
    // This ordering aligns with the expected producer pattern, where
    // producers of bucket[0][0], bucket[1][0], ... complete earlier than
    // those of bucket[0][1], bucket[1][1], and so on. By reordering the
    // stores in this manner, we ensure that operations finish as early as
    // possible overall.
    SmallVector<Operation *> storeOps;
    bool changed = true;
    while (changed) {
      changed = false;
      for (auto &store : storeBuckets) {
        if (!store.empty()) {
          storeOps.push_back(store.back());
          store.pop_back();
          changed = true;
        }
      }
    }

    assert(storeBuckets[0].empty() && storeBuckets[1].empty() &&
           "All stores must have been processed");

    // Reorder stores op physically based on the computed
    for (unsigned i = 1; i < storeOps.size(); i++) {
      storeOps[i]->moveBefore(storeOps[i - 1]);
    }

    // Streamline ops on a store chain
    // For each store op, move backward dependencies close to the op.
    // Start from the last store op backwards and move backward slice to
    // before each op. This guarantees that the backward slice of each op is
    // scheduled as late as possible.
    for (auto storeOp : storeOps) {
      BackwardSliceOptions opt;
      opt.omitBlockArguments = true;
      SetVector<Operation *> backwardSlice;
      (void)getBackwardSlice(storeOp, &backwardSlice, opt);
      for (auto &depOp : reverse(backwardSlice)) {
        if (!epilogOps.contains(depOp))
          continue;
        // push depOp to be right before its first user
        auto firstUser = firstInBlockUser(depOp);
        if (firstUser)
          depOp->moveBefore(firstUser);
      }
    }

    restoreDescriptorStoreProducerOrder();

    LLVM_DEBUG({
      LDBG("\n");
      LDBG("reordered epilog block");
      block->dump();
      LDBG("\n");
    });
  }

  LLVM_DEBUG({
    LDBG("\n");
    LDBG("after reordering epilog ops");
    funcOp.dump();
    LDBG("\n");
  });
}

} // namespace

// Find top-level ops which contain at least one channel. If a channel's
// getSrcOp() and getDstOp() belong to the inner loop, the outer loop will be
// part of asyncTaskOps.
SmallVector<Operation *>
getTaskTopRegion(triton::FuncOp funcOp,
                 const SmallVector<Channel *> &channels) {
  SmallVector<Operation *> asyncTaskOps;
  auto isAsyncTaskTopOp = [&](Operation *taskTopOp) -> bool {
    for (auto c : channels) {
      Operation *producer = c->getSrcOp(), *consumer = c->getDstOp();
      while (producer && !isa<triton::FuncOp>(producer->getParentOp())) {
        producer = producer->getParentOp();
      }
      while (consumer && !isa<triton::FuncOp>(consumer->getParentOp())) {
        consumer = consumer->getParentOp();
      }
      if (producer == taskTopOp && consumer == taskTopOp)
        return true;
    }
    return false;
  };
  for (auto &block : funcOp.getBody().getBlocks()) {
    for (Operation &bodyOp : block.getOperations()) {
      Operation *op = &bodyOp;
      if (op->getNumRegions() <= 0)
        continue;
      // If this op does not contain both a producer taskId and a consumer
      // taskId, continue.
      if (getAsyncTaskIds(op).size() == 1)
        continue;
      if (isAsyncTaskTopOp(op))
        asyncTaskOps.push_back(op);
    }
  }

  LLVM_DEBUG({
    LDBG("\nTop Task Bodies");
    for (auto op : asyncTaskOps) {
      LDBG("\nTask Body:");
      op->dump();
    }
  });
  return asyncTaskOps;
}

// Create an allocation to hold the mbarriers.
namespace {

Value createBarrierAlloc(triton::FuncOp funcOp, unsigned distance,
                         StringRef srcName = "", unsigned arriveCount = 1) {
  OpBuilder builder(funcOp);
  builder.setInsertionPointToStart(&(funcOp.getBody().front()));
  Attribute sharedMemorySpace =
      triton::gpu::SharedMemorySpaceAttr::get(funcOp.getContext());
  Location loc = funcOp.getLoc();
  auto context = funcOp.getContext();
  if (!srcName.empty())
    loc = NameLoc::get(StringAttr::get(context, srcName), loc);
  auto numCTAs = triton::gpu::lookupNumCTAs(funcOp);
  auto barrierCGALayout = ttg::CGAEncodingAttr::get1DLayout(context, numCTAs);
  auto barrierEncoding = ttg::SwizzledSharedEncodingAttr::get(
      context, 1, 1, 1, {0}, barrierCGALayout);
  Type barrierMemDescType =
      ttg::MemDescType::get({distance, numCTAs}, builder.getI64Type(),
                            barrierEncoding, sharedMemorySpace,
                            /*mutableMemory=*/true);
  Type singleBarrierMemDescType =
      ttg::MemDescType::get({numCTAs}, builder.getI64Type(), barrierEncoding,
                            sharedMemorySpace, /*mutableMemory=*/true);
  Value barrierAlloc = mlir::triton::gpu::LocalAllocOp::create(
      builder, loc, barrierMemDescType, Value(), /*alignment=*/8);
  barrierAlloc.getDefiningOp()->setAttr(kWarpSpecializeGeneratedBarrierAttrName,
                                        builder.getUnitAttr());
  for (unsigned i = 0; i < distance; i++) {
    Value idx = arith::ConstantIntOp::create(builder, loc, i, 32);
    Value barrierView = ttg::MemDescIndexOp::create(
        builder, loc, singleBarrierMemDescType, barrierAlloc, idx);
    ttng::InitBarrierOp::create(builder, funcOp->getLoc(), barrierView,
                                arriveCount);
  }
  return barrierAlloc;
}

// Historical name: returns the MMAv5 op that produces this TMEM channel,
// including scaled MMA, or nullptr when the producer does not feed an MMAv5
// accumulator.
static Operation *ProducerIsGen5(Operation *producerOp) {
  if (isa<ttng::MMAv5OpInterface>(producerOp))
    return producerOp;
  Operation *allocOp = producerOp;
  if (auto tmSt = dyn_cast<ttng::TMEMStoreOp>(producerOp)) {
    allocOp = tmSt.getDst().getDefiningOp();
  }
  for (auto user : allocOp->getUsers()) {
    if (auto mmaOp = dyn_cast<ttng::MMAv5OpInterface>(user)) {
      if (mmaOp.getAccumulator() == allocOp->getResult(0))
        return user;
    }
  }
  return nullptr;
}

// Return the buffered TMA descriptor load producing this allocation-backed
// channel.
static Operation *findTMAProducer(Channel *ch) {
  Operation *producerOp = ch->getSrcOp();
  return dyn_cast_or_null<ttnvws::DescriptorLoadOp>(producerOp) ? producerOp
                                                                : nullptr;
}

// Handle buffer index and phase computation for operations outside loops
// (epilogue/prologue). Returns a pair of (bufferIdx, phase).
static std::pair<Value, Value> getBufferIdxAndPhaseForOutsideLoopOps(
    OpBuilderWithAsyncTaskIds &builder, Operation *user, Channel *channel,
    Operation *oldAllocOp, unsigned numBuffers,
    const DenseSet<Operation *> &regionsWithChannels, ReuseConfig *config,
    int reuseGrp) {
  Value bufferIdx;
  Value _phase;

  // For operations outside loops (epilogue), compute the
  // correct bufferIdx and phase based on the parent loop's final
  // iteration. Find the parent loop that this
  // operation came from by walking up the IR.
  Operation *opInsideLoop = nullptr;

  // Look at the channel's source operation, which is where
  // the data was produced, to find the
  // loop that produced the data being consumed in the epilogue.
  if (channel) {
    if (auto srcOp = channel->getSrcOp()) {
      if (srcOp->getParentOfType<scf::ForOp>()) {
        opInsideLoop = srcOp;
      }
    }
  }

  // If channel doesn't have a source in a loop, try the
  // allocation's operand
  if (!opInsideLoop && oldAllocOp->getNumOperands() > 0) {
    if (auto defOp = oldAllocOp->getOperand(0).getDefiningOp()) {
      if (defOp->getParentOfType<scf::ForOp>()) {
        opInsideLoop = defOp;
      }
    }
  }

  if (opInsideLoop) {
    // Determine if this is a prologue or epilogue operation
    bool isPrologue = false;

    // Check if this is an initialization operation (prologue)
    // TMEMAlloc without src operand indicates the buffer needs
    // initialization from a constant (like tl.zeros()), which should
    // happen before the loop
    if (auto tmemAlloc = dyn_cast<ttng::TMEMAllocOp>(oldAllocOp)) {
      if (!tmemAlloc.getSrc()) {
        // No src means this needs explicit initialization before the loop
        isPrologue = true;
      }
    }

    auto parentLoop = opInsideLoop->getParentOfType<LoopLikeOpInterface>();
    if (isPrologue) {
      // For prologue operations (initialization), use initial values
      // and place before the loop
      if (parentLoop) {
        builder.setInsertionPoint(parentLoop);
      }
      bufferIdx = builder.createWithAsyncTaskIds<arith::ConstantIntOp>(
          user->getLoc(), 0, 32);
      _phase = builder.createWithAsyncTaskIds<arith::ConstantIntOp>(
          user->getLoc(), 0, 1);
    } else {
      // For epilogue operations, compute final loop values
      // and place after the loop to avoid forward references
      if (parentLoop) {
        builder.setInsertionPointAfter(parentLoop);
      }
      std::tie(bufferIdx, _phase) =
          getOutOfScopeBufferIdxAndPhase(builder, opInsideLoop, numBuffers,
                                         regionsWithChannels, config, reuseGrp);
    }
    // Restore insertion point to user
    builder.setInsertionPoint(user);
  } else if (reuseGrp >= 0 && channel) {
    // No enclosing loop anywhere, but this allocation is the shared circular
    // buffer of a reuse group: every member owns a distinct slot. accumCnt is 0
    // (no iteration) and getStaggeredAccumCnt adds the member's group position,
    // which is what keeps the data partitions of an epilogue store apart.
    // `channel` must be the channel that owns `user`, not the group
    // representative, or all users collapse onto the representative's slot.
    getBufferIdxAndPhase(builder, user, numBuffers, regionsWithChannels,
                         bufferIdx, _phase, config, reuseGrp, channel);
  } else {
    // Fallback: if we can't find a parent loop, use constant 0
    // (this should only happen for operations truly outside any loop)
    bufferIdx = builder.createWithAsyncTaskIds<arith::ConstantIntOp>(
        user->getLoc(), 0, 32);
    _phase = builder.createWithAsyncTaskIds<arith::ConstantIndexOp>(
        user->getLoc(), 0);
  }

  return {bufferIdx, _phase};
}

// Check if a channel needs token-based synchronization by examining if
// actual consumers are inside loops when endpoints are outside loops
static bool checkConsumersInLoops(Channel *channel) {
  auto *srcOp = channel->getSrcOp();
  auto *dstOp = channel->getDstOp();

  // Special case when srcOp or dstOp is scf.for;
  // we need to check if operations inside the loop need sync
  bool srcIsLoop = isa<LoopLikeOpInterface>(srcOp);
  bool dstIsLoop = isa<LoopLikeOpInterface>(dstOp);

  if (srcIsLoop || dstIsLoop) {
    // When the channel endpoints are loop operations themselves,
    // we need to look inside the loops to determine if sync is needed
    LDBG("createToken: channel "
         << channel->uniqID << " has loop as endpoint (srcIsLoop=" << srcIsLoop
         << ", dstIsLoop=" << dstIsLoop
         << ") - proceeding with token creation");
    // Fall through to create tokens
    return false;
  }

  // Normal case: check if ops are outside loops
  bool producerOutsideLoop =
      srcOp && !srcOp->getParentOfType<LoopLikeOpInterface>();
  bool consumerOutsideLoop =
      dstOp && !dstOp->getParentOfType<LoopLikeOpInterface>();

  // If both producer and consumer ops are outside loops, check if actual
  // consumers are inside loops. This handles both cases:
  // 1. Multiple consumer task IDs in different loops
  // 2. Single consumer task ID but actual consumer is inside a loop
  if (producerOutsideLoop && consumerOutsideLoop) {
    // Collect all destination operations
    SmallVector<Operation *> dstOps;
    if (channel->channelKind == DataChannelKind::SMEMAlloc) {
      auto *cAlloc = static_cast<AllocChannel *>(channel);
      cAlloc->getDstOps(dstOps);
    } else {
      dstOps.push_back(dstOp);
    }

    // Check if actual consumers (with the consumer task IDs) are inside
    // loops
    bool hasConsumersInLoops = false;

    // For each consumer task ID, check if operations with that task ID are
    // in loops
    for (auto consumerTaskId : channel->relation.second) {
      // Check actual consumers from dstOps
      for (auto *dst : dstOps) {
        auto consumers = getActualConsumers(dst);
        for (auto *consumer : consumers) {
          auto consumerTasks = getAsyncTaskIds(consumer);
          // Check if this consumer has the task ID we're looking for
          if (std::find(consumerTasks.begin(), consumerTasks.end(),
                        consumerTaskId) != consumerTasks.end()) {
            // Check if this consumer is inside a loop
            if (consumer->getParentOfType<LoopLikeOpInterface>()) {
              hasConsumersInLoops = true;
              LDBG("createToken: found consumer with task "
                   << consumerTaskId << " inside loop for channel "
                   << channel->uniqID);
              break;
            }
          }
        }
        if (hasConsumersInLoops)
          break;
      }
      if (hasConsumersInLoops)
        break;
    }
    return hasConsumersInLoops;
  }

  return false;
}

/// Return true when every consumer in `consumerTaskId` can use an MMAv5 inline
/// completion barrier. Channels that reuse a physical slot must agree on the
/// mode, so one scalar consumer makes the whole task token-based even when
/// single-copy channels retain separate tokens.
static bool taskUsesOnlyGen5Consumers(ArrayRef<Channel *> channels,
                                      AsyncTaskId consumerTaskId) {
  bool foundConsumer = false;
  for (Channel *channel : channels) {
    if (!llvm::is_contained(channel->relation.second, consumerTaskId))
      continue;

    SmallVector<Operation *> dstOps;
    if (channel->channelKind == DataChannelKind::SMEMAlloc)
      static_cast<AllocChannel *>(channel)->getDstOps(dstOps);
    else
      dstOps.push_back(channel->getDstOp());

    for (Operation *dst : dstOps) {
      for (Operation *consumer : getActualConsumers(dst)) {
        if (!llvm::is_contained(getAsyncTaskIds(consumer), consumerTaskId))
          continue;
        foundConsumer = true;
        if (!isa<ttng::MMAv5OpInterface>(consumer))
          return false;
      }
    }
  }
  assert(foundConsumer && "expected a consumer for the channel task");
  return true;
}

void createToken(
    const DenseMap<Channel *, SmallVector<Channel *>>
        &channelsGroupedByConsumers,
    const SmallVector<Channel *> &orderedChannels, triton::FuncOp funcOp,
    const DenseMap<Channel *, std::pair<Operation *, Operation *>> &copyOpMap,
    DenseMap<Channel *, CommChannel> &tokenMap, ReuseConfig *config) {
  OpBuilder builder(funcOp);
  builder.setInsertionPointToStart(&(funcOp.getBody().front()));

  // First pass: ensure all representative channels are processed first
  // This prevents issues where non-representative channels are processed
  // before their representative, leaving them without CommChannels
  SmallVector<Channel *> processOrder;
  DenseSet<Channel *> processed;

  // Add all representative channels first
  for (auto *key : orderedChannels) {
    auto it = channelsGroupedByConsumers.find(key);
    if (it == channelsGroupedByConsumers.end())
      continue;
    Channel *channel = it->second.front();
    int reuseGrp = channelInReuseGroup(channel, config);
    if (reuseGrp >= 0) {
      auto *repChannel = config->getGroup(reuseGrp)->channels[0];
      if (channel == repChannel && !processed.count(channel)) {
        processOrder.push_back(channel);
        processed.insert(channel);
      }
    } else if (!processed.count(channel)) {
      // Not in a reuse group, process normally
      processOrder.push_back(channel);
      processed.insert(channel);
    }
  }

  // Add non-representative channels
  for (auto *key : orderedChannels) {
    auto it = channelsGroupedByConsumers.find(key);
    if (it == channelsGroupedByConsumers.end())
      continue;
    Channel *channel = it->second.front();
    if (!processed.count(channel)) {
      processOrder.push_back(channel);
      processed.insert(channel);
    }
  }

  for (auto *channel : processOrder) {
    auto it = channelsGroupedByConsumers.find(channel);
    LLVM_DEBUG({
      LDBG("createToken key:");
      LDBG("consumer: ");
      channel->getDstOp()->dump();
      LDBG("producer: ");
      channel->getSrcOp()->dump();
    });
    assert(it != channelsGroupedByConsumers.end());

    // For each reuse group, choose a representative channel.
    int reuseGrp = channelInReuseGroup(channel, config);
    if (reuseGrp >= 0) {
      auto *repChannel = config->getGroup(reuseGrp)->channels[0];
      if (channel != repChannel) {
        // This channel is in a reuse group but is not the representative.
        // The representative should have already been processed in the first
        // pass.
        auto repIt = tokenMap.find(repChannel);
        assert(repIt != tokenMap.end() &&
               "Representative channel should have been processed first");
        // The representative classified every channel in the reuse group.
        tokenMap[channel] = repIt->second;
        continue;
      }
    }

    CommChannel commChannel;
    auto producerOp = it->second.front()->getSrcOp();
    auto dstOp = it->second.front()->getDstOp();

    // Pre-allocate TMA barrier if any channel in the group has a TMA producer.
    // Also check all channels in the reuse group, not just the consumer group.
    bool hasTMAProducer = false;
    // First check channels grouped by consumer
    for (auto *c : it->second) {
      if (findTMAProducer(c)) {
        hasTMAProducer = true;
        break;
      }
    }
    // Also check all channels in the reuse group (if applicable)
    if (!hasTMAProducer && reuseGrp >= 0) {
      for (auto *c : config->getGroup(reuseGrp)->channels) {
        if (findTMAProducer(c)) {
          hasTMAProducer = true;
          break;
        }
      }
    }
    if (hasTMAProducer) {
      commChannel.producerBarrier = createBarrierAlloc(
          funcOp, channel->getNumBuffers(), channel->srcName);
    }
    // If channel is from an MMAv5 op, pre-allocate the inline barrier used by
    // its commit path.
    bool hasProdBar = false;
    if (isa<ttng::MMAv5OpInterface>(producerOp)) {
      commChannel.producerBarrier = createBarrierAlloc(
          funcOp, channel->getNumBuffers(), channel->srcName);
      hasProdBar = true;
    }
    SmallVector<Channel *> channelsForComm;
    if (reuseGrp >= 0) {
      auto *group = config->getGroup(reuseGrp);
      channelsForComm.append(group->channels.begin(), group->channels.end());
    } else {
      channelsForComm.push_back(channel);
    }
    SmallVector<Channel *> channelsForClassification = channelsForComm;
    int physicalReuseGrp =
        channelInReuseGroup(channel, config, /*reuseBarrier=*/false);
    if (reuseGrp < 0 && physicalReuseGrp >= 0) {
      channelsForClassification.clear();
      auto *group = config->getGroup(physicalReuseGrp);
      channelsForClassification.append(group->channels.begin(),
                                       group->channels.end());
    }

    // Check if the channel group needs token-based synchronization.
    // Reuse groups share one CommChannel, so this must consider every channel
    // in the group. Otherwise the representative channel can drop consumer task
    // IDs that only appear on another logical buffer sharing the same SMEM
    // circular pool.
    for (auto *commSourceChannel : channelsForComm) {
      checkConsumersInLoops(commSourceChannel);
      auto sourceDstOp = commSourceChannel->getDstOp();
      for (auto consumerAsyncTaskId : commSourceChannel->relation.second) {
        if (commChannel.tokens.count(consumerAsyncTaskId) &&
            commChannel.consumerBarriers.count(consumerAsyncTaskId))
          continue;

        bool useGen5Barrier = taskUsesOnlyGen5Consumers(
            channelsForClassification, consumerAsyncTaskId);

        // It is possible that this channel has two consumer taskIds.
        // We can have multiple consumer ops for AllocChannel, or one consumer
        // op has multiple actual consumers. Here we collect all consumer ops.
        DenseSet<Operation *> actualConsumers;
        SmallVector<Operation *> dstOps;
        if (commSourceChannel->channelKind == DataChannelKind::SMEMAlloc) {
          auto *cAlloc = static_cast<AllocChannel *>(commSourceChannel);
          cAlloc->getDstOps(dstOps);
        } else {
          dstOps.push_back(sourceDstOp);
        }
        for (auto *dst : dstOps) {
          auto consumers = getActualConsumers(dst);
          for (auto *t : consumers) {
            SmallVector<AsyncTaskId> asyncTasks = getAsyncTaskIds(t);

            // Handle operations that belong to multiple tasks (e.g., boundary
            // ops) Only include if this consumer belongs to the task we're
            // processing
            if (asyncTasks.empty()) {
              LLVM_DEBUG({
                LDBG("Skipping operation with no async tasks");
                t->dump();
              });
              continue;
            }

            if (std::find(asyncTasks.begin(), asyncTasks.end(),
                          consumerAsyncTaskId) != asyncTasks.end()) {
              actualConsumers.insert(t);
            }
          }
        }
        assert(!actualConsumers.empty());
        Operation *consumerOp =
            *actualConsumers.begin(); // getLastOpInBlock(actualConsumers);

        LLVM_DEBUG({
          LDBG("-- createToken: useGen5Barrier = "
               << useGen5Barrier << " channel " << commSourceChannel->uniqID);
          commSourceChannel->getSrcOp()->dump();
          sourceDstOp->dump();
          consumerOp->dump();
        });
        // Need token only when we are not using inline barriers
        if ((!hasProdBar || !useGen5Barrier) &&
            !commChannel.tokens.count(consumerAsyncTaskId)) {
          ttnvws::TokenLoadType tokenLoadType;
          auto copyOp = commSourceChannel->getSrcOp();
          if (isa<ttg::AsyncCopyGlobalToLocalOp>(copyOp)) {
            tokenLoadType = ttnvws::TokenLoadType::AsyncLoadOp;
          } else if (findTMAProducer(commSourceChannel)) {
            tokenLoadType = ttnvws::TokenLoadType::TMALoadOp;
          } else if (isa<ttg::LocalStoreOp>(copyOp)) {
            tokenLoadType = ttnvws::TokenLoadType::LocalStoreOp;
          } else if (isa<ttng::TMEMLoadOp>(copyOp) ||
                     isa<ttng::TMEMStoreOp>(consumerOp)) {
            // Wrap-around channel: tmem_load signals tmem_store that the
            // buffer has been consumed and can be overwritten.
            tokenLoadType = ttnvws::TokenLoadType::TmemLoadOp;
          } else if (isa<ttng::TMEMLoadOp>(consumerOp)) {
            tokenLoadType = ttnvws::TokenLoadType::TmemLoadOp;
          } else if (isa<ttng::MMAv5OpInterface>(consumerOp)) {
            // For operand A of MMAv5, we have tmem_store + MMA.
            tokenLoadType = ttnvws::TokenLoadType::TmemLoadOp;
          } else {
            llvm_unreachable("Unexpected load type");
          }
          Value v;
          Location tokenLoc = funcOp.getLoc();
          if (!commSourceChannel->srcName.empty())
            tokenLoc = NameLoc::get(StringAttr::get(funcOp.getContext(),
                                                    commSourceChannel->srcName),
                                    tokenLoc);
          v = ttnvws::CreateTokenOp::create(builder, tokenLoc,
                                            commSourceChannel->getNumBuffers(),
                                            tokenLoadType);
          commChannel.tokens[consumerAsyncTaskId] = v;
        }

        if (useGen5Barrier &&
            !commChannel.consumerBarriers.count(consumerAsyncTaskId)) {
          Value v =
              createBarrierAlloc(funcOp, commSourceChannel->getNumBuffers(),
                                 commSourceChannel->srcName);
          commChannel.consumerBarriers[consumerAsyncTaskId] = v;
        }
      }
    }

    // Channels in the group share the same set of tokens.
    for (auto &c : it->second) {
      tokenMap[c] = commChannel;
    }
    // For channels in the same reuse group as channel, use the same token.
    // If the channel has a single buffer, still uses different tokens.
    if (reuseGrp >= 0) {
      for (auto *reuse : config->getGroup(reuseGrp)->channels)
        tokenMap[reuse] = commChannel;
    }
  }

  LLVM_DEBUG({
    llvm::dbgs() << "Communication Channels: \n";
    for (auto &item : tokenMap) {
      llvm::dbgs() << "\ndata channel: \n";
      llvm::dbgs() << *item.first->getSrcOp() << "\n";
      llvm::dbgs() << *item.first->getDstOp() << "\n";
      llvm::dbgs() << "communication channel: \n";
      for (auto &kv : item.second.tokens) {
        llvm::dbgs() << "token: " << kv.first << " " << kv.second << "\n";
      }
      if (item.second.producerBarrier)
        llvm::dbgs() << "producer barrier: " << *item.second.producerBarrier
                     << "\n";
      for (auto &kv : item.second.consumerBarriers)
        llvm::dbgs() << "consumer barrier: " << kv.first << " " << kv.second
                     << "\n";
    }
  });
}

static Value hoistLocalAlloc(
    OpBuilderWithAsyncTaskIds &builder, Operation *oldAlloc,
    std::function<void(Operation *, Operation *)> rewriteCallback = nullptr) {

  Type oldAllocType;

  if (auto localAlloc = dyn_cast<ttg::LocalAllocOp>(oldAlloc)) {
    oldAllocType = localAlloc.getType();
  } else if (auto tmemAlloc = dyn_cast<ttng::TMEMAllocOp>(oldAlloc)) {
    oldAllocType = tmemAlloc.getType();
  } else {
    llvm_unreachable("Unexpected alloc type");
  }

  // If the alloc is already hoisted, return the buffer.
  if (isa<triton::FuncOp>(oldAlloc->getParentOp())) {
    return oldAlloc->getResult(0);
  }

  auto allocDescType = cast<triton::gpu::MemDescType>(oldAllocType);
  SmallVector<int64_t> shape(allocDescType.getShape());
  Type memdescType = ttg::MemDescType::get(
      shape, allocDescType.getElementType(), allocDescType.getEncoding(),
      allocDescType.getMemorySpace(), /*mutableMemory*/ true);
  Operation *newAlloc;
  if (auto localAlloc = dyn_cast<ttg::LocalAllocOp>(oldAlloc)) {
    newAlloc =
        ttg::LocalAllocOp::create(builder, oldAlloc->getLoc(), memdescType);
  } else if (auto tmemAlloc = dyn_cast<ttng::TMEMAllocOp>(oldAlloc)) {
    if (tmemAlloc.getToken()) {
      newAlloc =
          ttng::TMEMAllocOp::create(builder, oldAlloc->getLoc(), memdescType,
                                    tmemAlloc.getToken().getType(), Value());
    } else {
      newAlloc = ttng::TMEMAllocOp::create(builder, oldAlloc->getLoc(),
                                           memdescType, mlir::Type(), Value());
    }
  } else {
    llvm_unreachable("Unexpected alloc type");
  }

  auto newBuf = newAlloc->getResult(0);
  auto originTaskIds = builder.getAsyncTaskIds();
  auto originLoopScheduleInfo = builder.getLoopScheduleInfo();
  builder.setAsyncTaskIdsFromOp(oldAlloc);
  if (auto localAlloc = dyn_cast<ttg::LocalAllocOp>(oldAlloc)) {
    builder.setLoopScheduleInfoFromOp(oldAlloc);
    if (localAlloc.getSrc() != nullptr) {
      auto storeOp = builder.createWithAsyncTaskIds<ttg::LocalStoreOp>(
          oldAlloc->getLoc(), localAlloc.getSrc(), newBuf);
      storeOp->moveBefore(oldAlloc);
    }
    mlir::triton::replaceUsesAndPropagateType(builder, oldAlloc, newBuf,
                                              rewriteCallback);
  } else if (auto tmemAlloc = dyn_cast<ttng::TMEMAllocOp>(oldAlloc)) {
    builder.setLoopScheduleInfoFromOp(tmemAlloc);
    if (tmemAlloc.getSrc() != nullptr) {
      auto pred = builder.createWithAsyncTaskIds<arith::ConstantIntOp>(
          oldAlloc->getLoc(), 1, 1);
      auto storeOp = builder.createWithAsyncTaskIds<ttng::TMEMStoreOp>(
          oldAlloc->getLoc(), newBuf, tmemAlloc.getSrc(), pred);
      pred->moveBefore(oldAlloc);
      storeOp->moveBefore(oldAlloc);
    }
    oldAlloc->replaceAllUsesWith(newAlloc);
  }
  builder.setAsynTaskIdsFromArray(originTaskIds);
  builder.setLoopScheduleInfoFromInfo(originLoopScheduleInfo);
  oldAlloc->erase();
  return newBuf;
}

// After doConvertDescriptorLoadsToNVWS, a value that was produced by a TMA
// descriptor load no longer appears as a `tt.descriptor_load`: it is a
// local_load of an SMEM buffer written by an `nvws.descriptor_load`. Return
// that nvws load (or null) so register-channel code can treat such a value like
// the pre-conversion `tt::DescriptorLoadOp` -- otherwise these paths silently
// dead-end (wrong SMEM encoding / spurious TMEM promotion) once the conversion
// runs ahead of buffer allocation.
static ttnvws::DescriptorLoadOp getConvertedDescriptorLoad(Operation *srcOp) {
  auto localLoad = dyn_cast_or_null<ttg::LocalLoadOp>(srcOp);
  if (!localLoad)
    return nullptr;
  for (Operation *user : localLoad.getSrc().getUsers())
    if (auto nvwsLoad = dyn_cast<ttnvws::DescriptorLoadOp>(user))
      return nvwsLoad;
  return nullptr;
}

/// Return true unless every transitive use of `root` is known to preserve the
/// allocation and its contents. Reusing a source-bearing allocation aliases
/// its storage, so a write or free through any memdesc view would change the
/// new consumer's value or lifetime. Region-bearing and region-branching users
/// are rejected conservatively because this analysis does not follow their
/// control-flow aliases.
static bool hasTransitiveInvalidatingEffect(Value root);

// Create a local buffer for register channels. Return the allocated buffer and
// the new producer (reloaded value).
static std::pair<Value, Value>
createLocalAlloc(OpBuilderWithAsyncTaskIds &builder, Channel *channel,
                 bool useTMEM) {
  auto srcResult = channel->getSrcOperand();
  auto srcOp = channel->getSrcOp();
  auto dstOp = channel->getDstOp();
  auto tensorType = dyn_cast<RankedTensorType>(srcResult.getType());
  auto context = builder.getContext();

  // Get basic information from tensorType
  auto order = ttg::getOrderForMemory(tensorType);
  auto CGALayout = ttg::getCGALayout(tensorType.getEncoding());
  auto elemType = tensorType.getElementType();

  // Check the consumer type
  auto actualConsumers = getActualConsumers(dstOp);
  LLVM_DEBUG({
    DBGS() << "actual consumers: \n";
    for (auto consumerOp : actualConsumers) {
      DBGS() << *consumerOp << "\n";
    }
  });

  Value buffer;
  Value newProducer;

  if (useTMEM) {
    // Get shape, layout and type of the complete buffer
    auto shape = tensorType.getShape();
    SmallVector<int64_t> bufferShape(shape.begin(), shape.end());
    bufferShape.push_back(1);
    Attribute tensorMemorySpace = ttng::TensorMemorySpaceAttr::get(context);
    auto blockM = bufferShape[0];
    auto elemType = tensorType.getElementType();
    unsigned elemBitWidth = elemType.getIntOrFloatBitWidth();
    unsigned colStride = 32 / elemBitWidth;
    auto encoding = ttng::TensorMemoryEncodingAttr::get(
        context, blockM, bufferShape[1], colStride,
        ttg::CGAEncodingAttr::get1CTALayout(context, 2),
        /*twoCTAs=*/false, ttng::TensorMemoryCTAMode::DEFAULT);
    Type memdescType =
        ttg::MemDescType::get(bufferShape, elemType, encoding,
                              tensorMemorySpace, /*mutableMemory*/ true);
    Location allocLoc =
        channel->srcName.empty()
            ? srcOp->getLoc()
            : replaceOutermostNameLoc(srcOp->getLoc(), channel->srcName);
    auto allocOp = ttng::TMEMAllocOp::create(
        builder, allocLoc, memdescType, builder.getType<ttg::AsyncTokenType>(),
        /*src=*/Value());
    newProducer = TMEM1DAllocator(builder).replaceWith1DTMEM(
        dyn_cast<mlir::OpResult>(srcResult), channel->relation.first, dstOp,
        allocOp);
    buffer = allocOp->getResult(0);
  } else {
    auto originTaskIds = builder.getAsyncTaskIds();
    auto originLoopScheduleInfo = builder.getLoopScheduleInfo();
    builder.setAsyncTaskIdsFromOp(srcOp);
    tt::DescriptorStoreOp tmaStore;
    bool requireMMASharedEncoding =
        llvm::any_of(actualConsumers, [&](Operation *op) {
          // convert_layout
          if (isa<ttg::ConvertLayoutOp>(op)) {
            for (auto *user : op->getUsers()) {
              // Do not reuse the current order for TMA store desc. Subsequent
              // codegen for TMA store does not handle mismatching order well.
              if ((tmaStore = dyn_cast<tt::DescriptorStoreOp>(user))) {
                return false;
              }
            }
          }
          // Do not reuse the current order for TMA store desc. Subsequent
          // codegen for TMA store does not handle mismatching order well.
          if ((tmaStore = dyn_cast<tt::DescriptorStoreOp>(op))) {
            return false;
          }
          return isa<mlir::triton::DotOpInterface>(op);
        });

    // Get shape, layout and type of a slice
    auto sliceShape = tensorType.getShape();
    Attribute sharedLayout;
    if (requireMMASharedEncoding) {
      sharedLayout = ttg::NVMMASharedEncodingAttr::get(
          context, sliceShape, order, CGALayout, elemType,
          /*fp4Padded*/ false);
    } else if (tmaStore) {
      sharedLayout = ttng::getEncodingFromDescriptor(tmaStore, tensorType,
                                                     tmaStore.getDesc());
    } else if (auto nvwsLoad = getConvertedDescriptorLoad(srcOp)) {
      // TMA descriptor load (converted to nvws.descriptor_load before buffer
      // allocation): use the descriptor's shared encoding.
      sharedLayout = ttng::getEncodingFromDescriptor(nvwsLoad, tensorType,
                                                     nvwsLoad.getDesc());
    } else {
      // Create an unswizzled layout for now.
      // TODO: optimize it based on the consumer.
      sharedLayout = ttg::SwizzledSharedEncodingAttr::get(context, 1, 1, 1,
                                                          order, CGALayout);
    }

    Attribute sharedMemorySpace =
        triton::gpu::SharedMemorySpaceAttr::get(context);
    // Create a single-slot buffer here; multi-buffering is added later by
    // createBufferForAllocs.
    Type memdescType =
        ttg::MemDescType::get(sliceShape, elemType, sharedLayout,
                              sharedMemorySpace, /*mutableMemory*/ true);
    Location allocLoc =
        channel->srcName.empty()
            ? srcOp->getLoc()
            : replaceOutermostNameLoc(srcOp->getLoc(), channel->srcName);
    auto allocOp = ttg::LocalAllocOp::create(builder, allocLoc, memdescType);
    buffer = allocOp->getResult(0);

    // Generate the local store
    builder.setLoopScheduleInfoFromOp(srcOp);
    auto storeOp = builder.createWithAsyncTaskIds<ttg::LocalStoreOp>(
        srcOp->getLoc(), srcResult, allocOp);
    storeOp->moveAfter(srcOp);

    // local load
    builder.setAsyncTaskIdsFromOp(dstOp);
    builder.setLoopScheduleInfoFromOp(dstOp);
    auto loadOp = builder.createWithAsyncTaskIds<ttg::LocalLoadOp>(
        srcOp->getLoc(), srcResult.getType(), allocOp, Value());
    loadOp->moveBefore(dstOp);
    dstOp->replaceUsesOfWith(srcResult, loadOp->getResult(0));
    newProducer = loadOp->getResult(0);
    builder.setAsynTaskIdsFromArray(originTaskIds);
    builder.setLoopScheduleInfoFromInfo(originLoopScheduleInfo);
  }

  return {buffer, newProducer};
}

static ttg::LocalAllocOp hoistLocalAllocMultiBuffer(OpBuilder &builder,
                                                    ttg::LocalAllocOp oldAlloc,
                                                    int numBuffers) {
  auto oldRetType = oldAlloc.getType();
  auto allocDescType = cast<triton::gpu::MemDescType>(oldRetType);
  SmallVector<int64_t> shape = {oldRetType.getShape().begin(),
                                oldRetType.getShape().end()};
  if (numBuffers >= 1) {
    shape.insert(shape.begin(), numBuffers);
  }

  Type memdescType = ttg::MemDescType::get(
      shape, allocDescType.getElementType(), allocDescType.getEncoding(),
      allocDescType.getMemorySpace(), allocDescType.getMutableMemory());
  return ttg::LocalAllocOp::create(builder, oldAlloc.getLoc(), memdescType);
}

ttng::TMEMAllocOp createTMemAllocMultiBuffer(OpBuilder &builder,
                                             ttng::TMEMAllocOp oldTMemAllocOp,
                                             int numBuffers) {
  auto oldRetType = oldTMemAllocOp.getType();
  SmallVector<int64_t> shape = {oldRetType.getShape().begin(),
                                oldRetType.getShape().end()};
  // We can still use subView in createTMEMCopy even if numBuffers is 1.
  if (numBuffers >= 1) {
    shape.insert(shape.begin(), numBuffers);
  }
  Type accMemDescType = triton::gpu::MemDescType::get(
      shape, oldRetType.getElementType(), oldRetType.getEncoding(),
      oldRetType.getMemorySpace(), /*mutableMemory=*/true);
  return ttng::TMEMAllocOp::create(
      builder, oldTMemAllocOp.getLoc(), accMemDescType,
      builder.getType<ttg::AsyncTokenType>(), /*src=*/Value());
}

// Create a buffer array for each producer op, if the producer is in a ForOp,
// the buffer array will contain numBuffers.
DenseMap<Channel *, Value> createBuffer(const SmallVector<Channel *> &channels,
                                        triton::FuncOp funcOp) {

  DenseMap<Channel *, Value> bufferMap;
  MLIRContext *context = funcOp.getContext();

  // Sort channels by the positions of producer op.
  llvm::DenseMap<Operation *, uint64_t> order;
  uint64_t nextId = 0;
  funcOp->walk<WalkOrder::PreOrder>(
      [&](Operation *op) { order[op] = nextId++; });

  SmallVector<Channel *> orderedChannels = channels;
  // Reorder channels associated with one entry based on program order of the
  // producers.
  llvm::sort(orderedChannels, [&](Channel *a, Channel *b) {
    auto resultA = dyn_cast<mlir::OpResult>(a->getSrcOperand());
    auto resultB = dyn_cast<mlir::OpResult>(b->getSrcOperand());
    auto srcOpA = resultA.getDefiningOp();
    auto srcOpB = resultB.getDefiningOp();
    if (srcOpA != srcOpB)
      return order[srcOpA] < order[srcOpB]; // program order
    return resultA.getResultNumber() <
           resultB.getResultNumber(); // tie-break within same op
  });

  LLVM_DEBUG({
    LDBG("\n\n");
    LDBG(orderedChannels.size() << " ordered channels:");
    for (unsigned i = 0; i < orderedChannels.size(); i++) {
      const auto &channel = orderedChannels[i];
      LDBG("ordered channel [" << i << "]  "
                               << to_string(channel->channelKind));
    }
  });

  OpBuilderWithAsyncTaskIds builder(funcOp->getContext());
  Operation *lastHoistedAlloc = nullptr;
  auto setHoistInsertionPoint = [&]() {
    if (lastHoistedAlloc)
      builder.setInsertionPointAfter(lastHoistedAlloc);
    else
      builder.setInsertionPointToStart(&(funcOp.getBody().front()));
  };
  auto updateHoistInsertionPoint = [&](Value buffer) {
    Operation *defOp = buffer.getDefiningOp();
    if (defOp && defOp->getBlock() == &funcOp.getBody().front() &&
        (!lastHoistedAlloc || lastHoistedAlloc->isBeforeInBlock(defOp)))
      lastHoistedAlloc = defOp;
  };
  llvm::MapVector<Channel *, SmallVector<Channel *>> channelsGroupedByProducers;

  // Group channels by source values
  // Do not group if they are in different blocks.
  llvm::MapVector<Value, SmallVector<Channel *>> repChannelsForValue;
  for (auto *channelInOrder : orderedChannels) {
    auto srcValue = channelInOrder->getSrcOperand();
    // Find the repChannel for channelInOrder, by checking srcValue and block.
    Channel *repCh = nullptr;
    if (repChannelsForValue.count(srcValue)) {
      for (auto *tCh : repChannelsForValue[srcValue]) {
        if (tCh->getDstOp()->getBlock() ==
            channelInOrder->getDstOp()->getBlock()) {
          repCh = tCh;
          break;
        }
      }
      if (repCh)
        channelsGroupedByProducers[repCh].push_back(channelInOrder);
    }
    // create a new entry
    if (!repCh) {
      repChannelsForValue[srcValue].push_back(channelInOrder);
      channelsGroupedByProducers[channelInOrder].push_back(channelInOrder);
    }
  }

  // Map every channel by its current consumer op so that, when hoisting a
  // producer alloc rewrites/erases a memdesc-view consumer (e.g. an outer-block
  // `memdesc_trans` that shares a hoisted `local_alloc` with an inner-loop
  // MMA), we can repoint the affected channels at the freshly created view op
  // instead of leaving them with a dangling op pointer. This is the cross-block
  // analogue of the shared-`memdesc_trans` producer case; the view is
  // metadata-only and `replaceUsesAndPropagateType` recreates it on the new
  // buffer.
  DenseMap<Operation *, SmallVector<Channel *>> consumerToChannels;
  for (auto *c : channels)
    consumerToChannels[c->getDstOp()].push_back(c);
  auto remapConsumerChannels = [&](Operation *oldUser, Operation *newUser) {
    auto it = consumerToChannels.find(oldUser);
    if (it == consumerToChannels.end())
      return;
    // Copy out before mutating the map (insert below may rehash and invalidate
    // `it`).
    SmallVector<Channel *> affected = it->second;
    consumerToChannels.erase(oldUser);
    for (auto *c : affected) {
      if (c->op == oldUser)
        c->op = newUser;
    }
    consumerToChannels[newUser].append(affected.begin(), affected.end());
  };

  mlir::DominanceInfo dom(funcOp);
  LDBG("channels in group");
  for (auto &[repChannel, channels] : channelsGroupedByProducers) {
    auto srcValue = repChannel->getSrcOperand();
    // Find a common place for all users of the producer, which would be the
    // common dominator.
    std::unordered_set<Channel *> mutuallyNonDominatingUsers;
    for (auto user : channels) {
      LLVM_DEBUG(user->getDstOp()->dump());
      auto it = mutuallyNonDominatingUsers.begin();
      while (it != mutuallyNonDominatingUsers.end()) {
        if (dom.properlyDominates(user->getDstOp(), (*it)->getDstOp())) {
          it = mutuallyNonDominatingUsers.erase(it);
        } else if (dom.properlyDominates((*it)->getDstOp(), user->getDstOp())) {
          break;
        } else {
          ++it;
        }
      }
      if (it == mutuallyNonDominatingUsers.end())
        mutuallyNonDominatingUsers.insert(user);
    }

    auto *channel = channels.front();
    if (mutuallyNonDominatingUsers.size() == 1) {
      // Find the common parent of this user and c
      channel = *mutuallyNonDominatingUsers.begin();
    } else {
      // Check if this is a static allocation outside loops
      auto *allocOp = channel->getAllocOp();
      if (!allocOp) {
        // Try to get alloc from srcOp for SMEM/TMEM channels
        auto srcOp = channel->getSrcOp();
        if (auto localAlloc = dyn_cast<ttg::LocalAllocOp>(srcOp)) {
          allocOp = localAlloc;
        } else if (auto tmemAlloc = dyn_cast<ttng::TMEMAllocOp>(srcOp)) {
          allocOp = tmemAlloc;
        }
      }
      bool isOutsideLoop = allocOp && !allocOp->getParentOfType<scf::ForOp>();

      if (isOutsideLoop) {
        // Static allocation outside loops - multiple consumers in different
        // sequential loops can share this buffer without pipelining.
        // Just pick the first channel, no special handling needed.
        LLVM_DEBUG({
          LDBG("Non-dominating consumers for static allocation outside loops");
          LDBG("Allocation: ");
          allocOp->dump();
          LDBG("Using first channel without pipelining");
        });
        channel = channels.front();
      } else {
        assert(false && "Non-dominating consumers unsupported");
      }
    }

    auto srcOp = channel->getSrcOp();
    auto dstOp = channel->getDstOp();
    unsigned numBuffers = channel->getNumBuffers();
    Value buffer;

    LLVM_DEBUG({
      DBGS() << "\n";
      LDBG("Creating buffers for channel [" << channel->uniqID << "] "
                                            << to_string(channel->channelKind));
      LDBG("Producer:");
      DBGS() << *srcOp << "\n";
      LDBG("Consumer:");
      DBGS() << *dstOp << "\n";
    });

    setHoistInsertionPoint();

    Value newProducer;

    // For TMEM channel, multi-buffer TMEM alloc
    if (channel->channelKind == DataChannelKind::TMEM) {
      // Move TMEM alloc to the beginning of the function.
      if (auto oldAlloc = dyn_cast<ttng::TMEMAllocOp>(srcOp)) {
        // Save the source tensor's defining op before hoisting erases oldAlloc.
        Operation *srcDefOp =
            oldAlloc.getSrc() ? oldAlloc.getSrc().getDefiningOp() : nullptr;
        buffer = hoistLocalAlloc(builder, oldAlloc);
        // For TMEM allocs with a source value, replace the alloc's underlying
        // file location with the source tensor's, keeping the alloc's name.
        if (srcDefOp) {
          buffer.getDefiningOp()->setLoc(srcDefOp->getLoc());
        }
      } else if (auto mmaOp = dyn_cast<ttng::MMAv5OpInterface>(srcOp)) {
        auto oldAlloc = mmaOp.getAccumulator().getDefiningOp();
        buffer = hoistLocalAlloc(builder, oldAlloc);
      } else if (auto storeOp = dyn_cast<ttng::TMEMStoreOp>(srcOp)) {
        auto oldAlloc = storeOp.getDst().getDefiningOp();
        buffer = hoistLocalAlloc(builder, oldAlloc);
      } else if (auto loadOp = dyn_cast<ttng::TMEMLoadOp>(dstOp)) {
        auto oldAlloc = loadOp.getSrc().getDefiningOp();
        buffer = hoistLocalAlloc(builder, oldAlloc);
      } else
        llvm_unreachable("Unexpected srcOp type");
    } else if (channel->channelKind == DataChannelKind::SMEM) {
      // Move LocalAlloc to the beginning of the function. Hoisting rewrites the
      // alloc's memdesc-view users (e.g. memdesc_trans) onto the new buffer;
      // repoint any channels that referenced those views so sibling channel
      // groups sharing this producer are not left with a dangling consumer op.
      if (auto oldAlloc = dyn_cast<ttg::LocalAllocOp>(srcOp)) {
        buffer = hoistLocalAlloc(builder, oldAlloc, remapConsumerChannels);
      } else {
        llvm_unreachable("Unexpected srcOp type");
      }
    } else if (auto tensorType =
                   dyn_cast<RankedTensorType>(srcValue.getType())) {
      int cc = getNVIDIAComputeCapability(funcOp->getParentOfType<ModuleOp>());
      // Keep TMA-descriptor-loaded 1-D values (e.g. the m/Di softmax metadata)
      // in SMEM rather than promoting them to TMEM. After conversion these
      // appear as a local_load of an nvws.descriptor_load buffer; otherwise
      // such a channel overflows the 512-column TMEM limit in FA backward.
      bool useTMEM = cc >= 100 && tensorType.getShape().size() == 1 &&
                     tensorType.getElementType().isIntOrFloat() &&
                     !getConvertedDescriptorLoad(srcOp);
      auto res = createLocalAlloc(builder, channel, useTMEM);
      buffer = res.first;
      newProducer = res.second;
    } else {
      llvm_unreachable("Unexpected result type");
    }
    updateHoistInsertionPoint(buffer);

    LLVM_DEBUG({
      LDBG("resulting buffer:");
      DBGS() << buffer << "\n";
    });

    // Channels in the group share the same buffer.
    for (auto c : channels) {
      bufferMap[c] = buffer;
    }

    // Replace all rest consumers with the loadOp
    if (newProducer) {
      for (auto c : channels) {
        auto dstOp = c->getDstOp();
        assert(c->relation.second == channel->relation.second &&
               "channels sharing the same producer must be in the same task");
        dstOp->replaceUsesOfWith(dstOp->getOperand(c->getDstOperandIdx()),
                                 newProducer);
      }
    }
  }
  // Deduplicate namelocs for allocs created from the same source expression.
  SmallPtrSet<Operation *, 16> seenAllocs;
  DenseMap<Location, SmallVector<Operation *>> locToAllocs;
  for (auto &[channel, buffer] : bufferMap) {
    if (auto *defOp = buffer.getDefiningOp()) {
      if (isa<ttg::LocalAllocOp, ttng::TMEMAllocOp>(defOp) &&
          seenAllocs.insert(defOp).second) {
        locToAllocs[defOp->getLoc()].push_back(defOp);
      }
    }
  }
  auto *ctx = funcOp.getContext();
  for (auto &[loc, allocs] : locToAllocs) {
    if (allocs.size() > 1) {
      for (unsigned i = 0; i < allocs.size(); i++) {
        allocs[i]->setLoc(appendToNameLoc(loc, "_" + std::to_string(i), ctx));
      }
    }
  }
  return bufferMap;
}

// Update bufferMap and allocOp of channels.
static void updateChannelSharingAlloc(
    DenseMap<Channel *, SmallVector<Channel *>> &channelsSharingAlloc,
    Value buffer, Channel *channel, DenseMap<Channel *, Value> &bufferMap) {
  for (auto &kv : channelsSharingAlloc) {
    bool found = false;
    for (auto *tCh : kv.second) {
      if (tCh == channel) {
        found = true;
        break;
      }
    }
    if (found) {
      for (auto *tCh : kv.second) {
        if (tCh == channel)
          continue;
        // Update other channels in the group.
        if (tCh->channelKind == DataChannelKind::TMEMAlloc) {
          ttng::TmemAllocChannel *tmemChannel =
              static_cast<ttng::TmemAllocChannel *>(tCh);
          tmemChannel->allocOp = buffer.getDefiningOp();
        } else {
          AllocChannel *smemChannel = static_cast<AllocChannel *>(tCh);
          smemChannel->allocOp = buffer.getDefiningOp();
        }
        bufferMap[tCh] = buffer;
      }
      break;
    }
  }
}

// Need to rewrite type of the buffers to contain copies. Also all uses
// of the buffers need bufferIdx.
DenseMap<Channel *, Value> createBufferForAllocs(
    DenseMap<Channel *, SmallVector<Channel *>> &channelsGroupedByProducers,
    const SmallVector<Channel *> &orderedChannels, triton::FuncOp funcOp,
    ReuseConfig *config, DenseSet<Operation *> &regionsWithChannels) {

  DenseMap<Channel *, Value> bufferMap;
  MLIRContext *context = funcOp.getContext();
  OpBuilder builder(funcOp);
  builder.setInsertionPointToStart(&(funcOp.getBody().front()));
#if 0
  DenseSet<Channel *> visited;
  for (auto &item : channelsGroupedByProducers) {
    auto &channels = item.second;
    for (auto c : channels) {
      assert(!visited.contains(c));
      visited.insert(c);
    }
  }
#endif
  DenseMap<Channel *, SmallVector<Channel *>> channelsSharingAlloc;
  DenseSet<Channel *> handled;
  for (unsigned i = 0; i < orderedChannels.size(); ++i) {
    auto *ch = orderedChannels[i];
    if (handled.count(ch))
      continue;
    auto *alloc = ch->getAllocOp();
    assert(alloc);
    channelsSharingAlloc[ch].push_back(ch);
    handled.insert(ch);
    for (unsigned j = i + 1; j < orderedChannels.size(); ++j) {
      if (orderedChannels[j]->getAllocOp() == alloc) {
        channelsSharingAlloc[ch].push_back(orderedChannels[j]);
        handled.insert(orderedChannels[j]);
      }
    }
  }
  for (auto *channelInOrder : orderedChannels) {
    if (!channelsGroupedByProducers.contains(channelInOrder))
      continue;
    auto &channels = channelsGroupedByProducers[channelInOrder];
    auto *channel = channels.front();
    // Check to see if we have handled the allocOp.
    if (bufferMap.count(channel))
      continue;

    unsigned numBuffers = channel->getNumBuffers();
    Value buffer;
    Operation *oldAllocOp = nullptr;

    // Create multi-buffer allocs here. Do not modify channel yet.
    if (channel->channelKind == DataChannelKind::TMEMAlloc) {
      ttng::TmemAllocChannel *tmemChannel =
          static_cast<ttng::TmemAllocChannel *>(channel);
      oldAllocOp = tmemChannel->allocOp;
      OpBuilderWithAsyncTaskIds builder(oldAllocOp);
      buffer = createTMemAllocMultiBuffer(
          builder, cast<ttng::TMEMAllocOp>(tmemChannel->allocOp), numBuffers);
    } else { // must be SMEMAlloc
      AllocChannel *smemChannel = static_cast<AllocChannel *>(channel);
      oldAllocOp = smemChannel->allocOp;
      OpBuilderWithAsyncTaskIds builder(oldAllocOp);
      buffer = hoistLocalAllocMultiBuffer(
          builder, cast<ttg::LocalAllocOp>(smemChannel->allocOp), numBuffers);
    }
    buffer.getDefiningOp()->setAttr("buffer.copy",
                                    oldAllocOp->getAttr("buffer.copy"));
    buffer.getDefiningOp()->setAttr("buffer.id",
                                    oldAllocOp->getAttr("buffer.id"));
    if (oldAllocOp->getAttr("buffer.offset"))
      buffer.getDefiningOp()->setAttr("buffer.offset",
                                      oldAllocOp->getAttr("buffer.offset"));
    if (oldAllocOp->getAttr("buffer.tmaStaging"))
      buffer.getDefiningOp()->setAttr("buffer.tmaStaging",
                                      oldAllocOp->getAttr("buffer.tmaStaging"));
    if (oldAllocOp->getAttr("allocation.reuseTarget"))
      buffer.getDefiningOp()->setAttr(
          "allocation.reuseTarget",
          oldAllocOp->getAttr("allocation.reuseTarget"));
    if (oldAllocOp->getAttr("allocation.shareGroup"))
      buffer.getDefiningOp()->setAttr(
          "allocation.shareGroup",
          oldAllocOp->getAttr("allocation.shareGroup"));
    SmallVector<Operation *> users;
    for (auto *user : oldAllocOp->getResult(0).getUsers())
      users.push_back(user);
    DenseMap<Operation *, Value> userToBufIdx;
    int reuseGrp = channelInReuseGroup(channel, config);

    // One allocation can back several channels (one producer/consumer pair per
    // data partition or epilogue subtile). Slot selection is per channel, so a
    // user must be attributed to the channel it actually belongs to; `channel`
    // is only the group representative.
    SmallVector<Channel *> allocChannels;
    for (auto *c : orderedChannels)
      if (c->getAllocOp() == oldAllocOp)
        allocChannels.push_back(c);
    auto ownerChannelFor = [&](Operation *user) -> Channel * {
      for (auto *c : allocChannels)
        if (c->getSrcOp() == user || c->getDstOp() == user)
          return c;
      return channel;
    };

    bool isOperandDTmem = false;
    if (channel->channelKind == DataChannelKind::TMEMAlloc) {
      auto *tmemCh = static_cast<ttng::TmemAllocChannel *>(channel);
      isOperandDTmem = tmemCh->isOperandD;
    }

    for (auto *user : users) {
      Value bufferIdx;
      Value _phase = Value();
      OpBuilderWithAsyncTaskIds builder(user);
      builder.clearLoopScheduleInfo();
      if (isOperandDTmem) {
        // For operandD TMEM users inside a loop with a loop-carried
        // accumulator token (inner k-loop), the buffer index should not
        // rotate within that loop. Pass the inner ForOp itself as the 'op'
        // to getBufferIdxAndPhase so that getAccumCount looks up to the
        // outer loop for the accumCnt. The builder stays at the user's
        // position with its task IDs, so arith ops are per-task.
        auto innerFor = user->getParentOfType<scf::ForOp>();
        if (innerFor && hasLoopCarriedAccToken(oldAllocOp, innerFor)) {
          getBufferIdxAndPhase(builder, innerFor.getOperation(), numBuffers,
                               regionsWithChannels, bufferIdx, _phase, config,
                               reuseGrp, channel);
        } else if (innerFor) {
          getBufferIdxAndPhase(builder, user, numBuffers, regionsWithChannels,
                               bufferIdx, _phase, config, reuseGrp, channel);
        } else if (user->getParentOfType<scf::WhileOp>()) {
          // OperandD user directly in a persistent scf.while after region
          // (e.g. the gemm's peeled k=0 MMA or the epilogue's tmem_load).
          // These must rotate with the while-carried accumulator counter so
          // the writer and reader agree on the buffer slot across persistent
          // iterations. getAccumCount resolves `user` to the while's
          // accumulator accumCnt.
          getBufferIdxAndPhase(builder, user, numBuffers, regionsWithChannels,
                               bufferIdx, _phase, config, reuseGrp, channel);
        } else {
          std::tie(bufferIdx, _phase) = getBufferIdxAndPhaseForOutsideLoopOps(
              builder, user, ownerChannelFor(user), oldAllocOp, numBuffers,
              regionsWithChannels, config, reuseGrp);
        }
      } else if (auto forOp = user->getParentOfType<scf::ForOp>()) {
        // Check if the channel's producer (local_store) is in an outer loop
        // while the user (consumer) is in an inner loop. This happens for Q
        // buffers in persistent FA: Q is loaded in the outer tile loop but
        // consumed inside the inner KV loop. The buffer index/phase must
        // use the outer loop's accumCnt, not the inner KV loop's.
        // Detect this by checking if the producer op is NOT inside the
        // user's immediate parent ForOp.
        Operation *producerOp = channel->getSrcOp();
        bool producerInOuterScope =
            producerOp && !forOp->isAncestor(producerOp);
        LDBG("createBufferForAllocs user: producerInOuterScope="
             << producerInOuterScope << " channel=" << channel->uniqID
             << " numBuffers=" << numBuffers << " user=");
        LLVM_DEBUG(user->getLoc().print(llvm::dbgs()));
        LLVM_DEBUG(llvm::dbgs() << "\n");
        if (producerOp) {
          LDBG("  producerOp=");
          LLVM_DEBUG(producerOp->getLoc().print(llvm::dbgs()));
          LLVM_DEBUG(llvm::dbgs() << "\n");
        }
        LDBG("  forOp=");
        LLVM_DEBUG(forOp->getLoc().print(llvm::dbgs()));
        LLVM_DEBUG(llvm::dbgs() << "\n");
        if (producerInOuterScope) {
          LDBG("  -> using forOp as op for getBufferIdxAndPhase");
          // User is in a deeper loop than the producer. Pass the inner
          // ForOp as 'op' so getAccumCount looks up to the outer loop
          // for the accumCnt.
          getBufferIdxAndPhase(builder, forOp.getOperation(), numBuffers,
                               regionsWithChannels, bufferIdx, _phase, config,
                               reuseGrp, channel);
        } else {
          getBufferIdxAndPhase(builder, user, numBuffers, regionsWithChannels,
                               bufferIdx, _phase, config, reuseGrp, channel);
        }
      } else if (user->getParentOfType<scf::WhileOp>()) {
        // Channel user directly in a persistent scf.while after region: rotate
        // with the while-carried accumCnt (getAccumCount resolves `user` to it)
        // rather than treating it as a truly-outside-loop op.
        getBufferIdxAndPhase(builder, user, numBuffers, regionsWithChannels,
                             bufferIdx, _phase, config, reuseGrp, channel);
      } else {
        // For operations outside loops (epilogue), compute the
        // correct bufferIdx and phase based on the parent loop's final
        // iteration. Find the parent loop that this
        // operation came from by walking up the IR.
        std::tie(bufferIdx, _phase) = getBufferIdxAndPhaseForOutsideLoopOps(
            builder, user, ownerChannelFor(user), oldAllocOp, numBuffers,
            regionsWithChannels, config, reuseGrp);
      }
      userToBufIdx[user] = bufferIdx;
    }
    for (auto *user : oldAllocOp->getResult(0).getUsers()) {
      LLVM_DEBUG({
        LDBG("\nuser for oldAlloc ");
        user->dump();
      });
    }
    // Make modifications to IR and channels.
    for (auto *user : users) {
      Value bufferIdx = userToBufIdx[user];
      OpBuilderWithAsyncTaskIds builder(user);
      // Replace TMEM accesses.
      if (channel->channelKind == DataChannelKind::TMEMAlloc) {
        auto newTMemAllocOp = cast<ttng::TMEMAllocOp>(buffer.getDefiningOp());
        auto srcView = createBufferView(builder, newTMemAllocOp, bufferIdx);
        auto oldTMemAllocOp = cast<ttng::TMEMAllocOp>(oldAllocOp);
        user->replaceUsesOfWith(oldTMemAllocOp->getResult(0), srcView);
      } else {
        auto newSAllocOp = cast<ttg::LocalAllocOp>(buffer.getDefiningOp());
        auto srcView = createBufferView(builder, newSAllocOp, bufferIdx);
        auto oldSAllocOp = cast<ttg::LocalAllocOp>(oldAllocOp);
        user->replaceUsesOfWith(oldSAllocOp->getResult(0), srcView);
      }
    }
    // There is a special case where channels can share the same allocOp.
    if (channel->channelKind == DataChannelKind::TMEMAlloc) {
      ttng::TmemAllocChannel *tmemChannel =
          static_cast<ttng::TmemAllocChannel *>(channel);
      tmemChannel->allocOp = buffer.getDefiningOp();

      auto oldTMemAllocOp = cast<ttng::TMEMAllocOp>(oldAllocOp);
      auto newTMemAllocOp = cast<ttng::TMEMAllocOp>(buffer.getDefiningOp());
      if (oldTMemAllocOp.getToken())
        oldTMemAllocOp.getToken().replaceAllUsesWith(newTMemAllocOp.getToken());
    } else {
      AllocChannel *smemChannel = static_cast<AllocChannel *>(channel);
      smemChannel->allocOp = buffer.getDefiningOp();
    }
    updateChannelSharingAlloc(channelsSharingAlloc, buffer, channel, bufferMap);
    oldAllocOp->erase();
    for (auto *user : buffer.getDefiningOp()->getResult(0).getUsers()) {
      LLVM_DEBUG({
        LDBG("\nuser for newAlloc ");
        user->dump();
      });
    }
    // Channels in the group share the same buffer.
    for (auto c : channels) {
      bufferMap[c] = buffer;

      LLVM_DEBUG({
        LDBG("\nchannel after buffer creation: "
             << static_cast<int>(c->channelKind) << " ");
        c->getAllocOp()->dump();
      });

      if (c->getSrcOp()) {
        LLVM_DEBUG(c->getSrcOp()->dump());
      } else
        LDBG("no SrcOp");
      if (c->getDstOp()) {
        LLVM_DEBUG(c->getDstOp()->dump());
      } else
        LDBG("no DstOp");
    }
  }
  unsigned groupId = 0;
  for (unsigned idx = 0; idx < config->getGroupSize(); ++idx) {
    // TODO: add reinterpret logic
    for (auto *c : config->getGroup(idx)->channels) {
      bufferMap[c].getDefiningOp()->setAttr(
          "allocation.shareGroup",
          IntegerAttr::get(IntegerType::get(context, 32), groupId));
    }
    ++groupId;
  }
  return bufferMap;
}

// Replace a standalone tcgen05_commit (placed after a loop for a D-channel
// where MMA is the producer) with a wait on the MMA's existing inline A/B
// consumer_release barrier followed by an arrive on the D barrier. This avoids
// the global tcgen05_commit fence, enabling per-MMA completion tracking in
// data-partitioned loops.
//
// In the data-partitioned case, multiple MMAs run inside the loop and each has
// an inline completion barrier from its A/B consumer_release channel. Instead
// of creating a tcgen05_commit (a global fence that commits ALL pending MMAs),
// generate a wait on the specific MMA's A/B barrier (from the final iteration)
// + arrive on the D barrier for per-MMA completion tracking.
//
// The caller must set the builder's insertion point, async task IDs, and loop
// schedule info before calling this function.
//
// Returns true if the replacement was performed, false if the MMA doesn't have
// an inline A/B barrier (caller should fall back to creating a commit).
static bool replaceCommitWithBarrierSync(
    OpBuilderWithAsyncTaskIds &builder, ttng::MMAv5OpInterface mmaOp,
    Value dBarrierAlloc, int dReuseGroupIdx, Value abBarrierAlloc,
    unsigned abNumBuffers, int abReuseGroupIdx,
    DenseSet<Operation *> &regionsWithChannels, ReuseConfig *config) {

  // Compute the final-iteration buffer index and phase for the A/B barrier.
  auto [abBufIdx, finalPhase] = getOutOfScopeBufferIdxAndPhase(
      builder, mmaOp.getOperation(), abNumBuffers, regionsWithChannels, config,
      abReuseGroupIdx);

  auto loc = mmaOp->getLoc();

  // Index into the A/B barrier array for the final iteration.
  Value abBarrier =
      getBarrierForPipelineStage(builder, abBarrierAlloc, abBufIdx);

  // Zero-extend phase from i1 to i32 for WaitBarrierOp.
  Value phase = builder.createWithAsyncTaskIds<arith::ExtUIOp>(
      loc, builder.getI32Type(), finalPhase);

  // Wait on the MMA's A/B barrier from the final iteration.
  builder.createWithAsyncTaskIds<ttng::WaitBarrierOp>(loc, abBarrier, phase);

  // Compute D barrier buffer index. The D barrier may have a different number
  // of buffers than the A/B barrier (e.g., D has 1 buffer while A/B has 3)
  // because the D channel and A/B channel have different pipeline depths
  // (the default partition can cause the D channel to have fewer buffers).
  auto dAllocType = cast<ttg::MemDescType>(dBarrierAlloc.getType());
  unsigned dNumBuffers = dAllocType.getShape()[0];

  Value dBufIdx;
  if (dNumBuffers == abNumBuffers) {
    dBufIdx = abBufIdx;
  } else if (dNumBuffers == 1) {
    dBufIdx = builder.createWithAsyncTaskIds<arith::ConstantIntOp>(loc, 0, 32);
  } else {
    auto [idx, unused] = getOutOfScopeBufferIdxAndPhase(
        builder, mmaOp.getOperation(), dNumBuffers, regionsWithChannels, config,
        dReuseGroupIdx);
    dBufIdx = idx;
  }

  // Arrive on the D barrier.
  Value dBarrier = getBarrierForPipelineStage(builder, dBarrierAlloc, dBufIdx);
  builder.createWithAsyncTaskIds<ttng::ArriveBarrierOp>(loc, dBarrier,
                                                        /*count=*/1);
  return true;
}

// Make an MMAv5 op fully asynchronous by de-synchronizing it. This leverages
// its inline barrier to synchronize with both the producer (TMA load) and the
// consumer (TMEM load). Return the WaitBarrierOp inserted before the consumer
// (TMEM load). If the inline barrier is used for A/B operands of the MMA,
// insert WaitBarrier as ProducerAquire; If it is used for D operand, insert
// WaitBarrier as ConsumerWait.
// Set up inline barrier for MMAv5 based on barrierAlloc. When asProducerAcquire
// is false, mmaOp is the producer, producerOrConsumer is the consumer, and
// we will add WaitBarrier as consumerWait in the same partition as
// producerOrConsumer. When asProducerAcquire is true, mmaOp is the consumer,
// producerOrConsumer is the producer.
// addCompletionBarrier is the logic for deciding if the barrier should be
// directly set by the MMA operation. If False we should have generated
// a tcgen05.commit Operation instead.
ttng::WaitBarrierOp
desyncMMAv5Op(OpBuilderWithAsyncTaskIds &builder, ttng::MMAv5OpInterface mmaOp,
              Value barrierAlloc, Value bufferIdx, Value inPhase,
              Operation *producerOrConsumer, bool asProducerAcquire,
              bool addCompletionBarrier, DictionaryAttr waitConstraints = {},
              bool releaseOnLastIterOnly = false,
              Operation *completionMmaOverride = nullptr) {
  // Attach the barrier as an operand of the mma op, either as producerCommit
  // or consumerRelease.
  builder.setInsertionPoint(mmaOp.getOperation());
  builder.setAsyncTaskIdsFromOp(mmaOp.getOperation());
  builder.setLoopScheduleInfoFromOp(mmaOp.getOperation());
  if (addCompletionBarrier) {
    auto completionMma = mmaOp;
    if (completionMmaOverride) {
      completionMma = dyn_cast<ttng::MMAv5OpInterface>(completionMmaOverride);
      assert(completionMma && "completion override must be an MMAv5 op");
      builder.setInsertionPoint(completionMma.getOperation());
      builder.setAsyncTaskIdsFromOp(completionMma.getOperation());
      builder.setLoopScheduleInfoFromOp(completionMma.getOperation());
    }
    auto consumerBarrier =
        getBarrierForPipelineStage(builder, barrierAlloc, bufferIdx);
    // assert(mmaOp.getBarriers().empty() && "mmaOp should not have barriers");
    Value pred;
    if (releaseOnLastIterOnly) {
      // The released input is loop-invariant across the MMA's (inner) loop —
      // its producer lives in an enclosing loop, so the buffer is loaded once
      // per outer iteration and read by every inner iteration. Arriving the
      // consumer-release (EMPTY) every inner iteration lets the producer
      // overwrite the single buffer before the last inner iteration reads it.
      // Fire the release only on the last inner iteration so it acts as a
      // single per-outer-iteration release (matches the hand-written TLX
      // kernel's per-KV-block k/v release on the epilogue MMA).
      auto forOp = completionMma->template getParentOfType<scf::ForOp>();
      assert(forOp && "releaseOnLastIterOnly requires an enclosing loop");
      Value nextIv = builder.createWithAsyncTaskIds<arith::AddIOp>(
          completionMma->getLoc(), forOp.getInductionVar(), forOp.getStep());
      pred = builder.createWithAsyncTaskIds<arith::CmpIOp>(
          completionMma->getLoc(), arith::CmpIPredicate::sge, nextIv,
          forOp.getUpperBound());
    } else {
      pred = builder.createWithAsyncTaskIds<arith::ConstantIntOp>(
          completionMma->getLoc(), true, 1);
    }
    completionMma.addCompletionBarrier(consumerBarrier, pred);
    completionMma.setIsAsync(true);
  }
  mmaOp.setIsAsync(true);

  // Create a wait_barrier before producerOrConsumer. When asProducerAcquire is
  // true this wait_barrier serves as producer_acquire. When asProducerAcquire
  // is false this wait_barrier serves as consumer_wait.
  builder.setInsertionPoint(producerOrConsumer);
  builder.setAsyncTaskIdsFromOp(producerOrConsumer);
  // Use the actual consumer's stage/cluster, not the memdesc_trans prep op's.
  // producerOrConsumer may be a memdesc_trans/memdesc_index at stage 0, but
  // the real consumer (e.g. dQ/dK MMA) may be at stage 1. The wait_barrier
  // must be in the same SWP stage as the actual consumer to avoid off-by-one
  // barrier count mismatches that cause deadlock.
  auto *actualConsumer = getUniqueActualConsumer(producerOrConsumer);
  builder.setLoopScheduleInfoFromOp(actualConsumer);
  auto producerBarrier =
      getBarrierForPipelineStage(builder, barrierAlloc, bufferIdx);
  // curPhase = curPhase xor True for emptyBarrier.
  Value phase = inPhase;
  auto loc = producerOrConsumer->getLoc();
  if (asProducerAcquire) {
    Value _1_1b =
        builder.createWithAsyncTaskIds<arith::ConstantIntOp>(loc, 1, 1);
    // Creating phase for producerOrConsumer.
    phase = builder.createWithAsyncTaskIds<mlir::arith::XOrIOp>(loc, inPhase,
                                                                _1_1b);
  }
  // Use zero extension (ExtUIOp) instead of sign extension (ExtSIOp)
  // When phase is i1 with value 1, ExtSIOp produces -1 (all bits set)
  // because the sign bit is 1. ExtUIOp correctly produces 1.
  phase = builder.createWithAsyncTaskIds<arith::ExtUIOp>(
      loc, builder.getI32Type(), phase);
  auto waitOp = builder.createWithAsyncTaskIds<ttng::WaitBarrierOp>(
      loc, producerBarrier, phase, /*pred=*/Value(), /*deps=*/ValueRange{},
      waitConstraints);
  builder.clearLoopScheduleInfo();
  return waitOp;
}

LogicalResult replaceBufferReuse(triton::FuncOp funcOp, ReuseConfig *config) {
  // Collapse every reuse group: rewrite each non-representative channel's
  // allocation onto the representative's allocation and erase it. We iterate
  // config->groups directly -- the source of truth for what must be collapsed
  // -- rather than the post-merge channel lists. Channels merged into a shared
  // consumer group during consumer-merging are removed from orderedChannels, so
  // iterating those lists would skip them and leave their duplicate physical
  // buffers alive (SMEM OOM, e.g. subtiled-region epilogue staging). Iterating
  // groups visits every non-representative channel regardless of merge state.
  DenseSet<Operation *> handledAllocs;
  for (unsigned reuseGrp = 0; reuseGrp < config->getGroupSize(); ++reuseGrp) {
    auto *group = config->getGroup(reuseGrp);
    if (group->channels.size() <= 1)
      continue;
    // The no-offset / biggest-type channel is the representative; its
    // allocation is kept and every other channel in the group folds into it.
    auto *repCh = group->channels[0];
    for (size_t ci = 1; ci < group->channels.size(); ++ci) {
      Channel *channel = group->channels[ci];
      if (channel->getAllocOp() == repCh->getAllocOp())
        continue;
      if (handledAllocs.count(channel->getAllocOp()))
        continue;
      LLVM_DEBUG({
        LDBG("replace users for channel with alloc "
             << channel->getAllocOp() << " in reuseGrp " << reuseGrp);
        channel->getAllocOp()->dump();
      });
      handledAllocs.insert(channel->getAllocOp());
      if (channel->channelKind == DataChannelKind::SMEMAlloc) {
        if (channel->getAllocOp()->getResult(0).getType() ==
            repCh->getAllocOp()->getResult(0).getType()) {
          // Types match - can do simple replacement
          SmallVector<Operation *> users;
          for (auto *user : channel->getAllocOp()->getResult(0).getUsers()) {
            users.push_back(user);
          }
          for (auto *user : users) {
            user->replaceUsesOfWith(channel->getAllocOp()->getResult(0),
                                    repCh->getAllocOp()->getResult(0));
          }
          channel->getAllocOp()->erase();
          // The alloc (and endpoints reached through it) is now dangling; mark
          // the channel so later reuse-group walks don't deref freed ops.
          channel->defunct = true;
          continue;
        }
        // Types don't match for SMEM - cannot reinterpret SMEM like TMEM
        // Skip buffer reuse for this SMEM channel
        LLVM_DEBUG({
          LDBG("Type mismatch in SMEM reuse group "
               << reuseGrp << " - skipping buffer reuse");
          LDBG("Channel " << channel->uniqID << " type: "
                          << channel->getAllocOp()->getResult(0).getType());
          LDBG("Representative channel "
               << repCh->uniqID
               << " type: " << repCh->getAllocOp()->getResult(0).getType());
        });
        continue;
      }

      // Only TMEM channels reach here
      if (channel->channelKind != DataChannelKind::TMEMAlloc) {
        LDBG("Skipping non-TMEM channel " << channel->uniqID
                                          << " in buffer reuse");
        assert(false && "Only TMEMAlloc channels should reach this point");
      }

      // Verify that both channel and representative allocations are TMEM
      // sliceAndReinterpretMDTMEM only works with TMEM allocations
      bool channelIsTMEM = isa<ttng::TMEMAllocOp>(channel->getAllocOp());
      bool repChIsTMEM = isa<ttng::TMEMAllocOp>(repCh->getAllocOp());

      // Skip non-TMEM channels — buffer reuse currently only supports TMEM.
      // SMEM channels may share buffer.id from epilogue fusion but are handled
      // by AllocateSharedMemoryNv's liveness-based allocation.
      if (!channelIsTMEM || !repChIsTMEM)
        continue;

      // Collect all users of the allocation
      SmallVector<Operation *> users;
      for (auto *user : channel->getAllocOp()->getResult(0).getUsers()) {
        users.push_back(user);
      }

      // Single pass: create reinterpret ops and replace uses
      for (auto *user : users) {
        OpBuilderWithAsyncTaskIds builder(user->getContext());
        builder.setInsertionPoint(user);
        builder.setAsyncTaskIdsFromOp(user);
        int64_t offset = getTmemBufferOffset(channel->getAllocOp());

        // Try primary representative
        auto reinter = sliceAndReinterpretMDTMEM(
            builder, repCh->getAllocOp(), channel->getAllocOp(), user, offset);

        // If primary fails, try alternative representatives
        if (!reinter) {
          for (unsigned groupIdx = 0; groupIdx < config->getGroupSize();
               ++groupIdx) {
            auto *altRepCh = config->getGroup(groupIdx)->channels[0];
            if (altRepCh == repCh)
              continue;

            reinter =
                sliceAndReinterpretMDTMEM(builder, altRepCh->getAllocOp(),
                                          channel->getAllocOp(), user, offset);

            if (reinter) {
              LDBG("Using alternative TMEM allocation from group " << groupIdx);
              break;
            }
          }
        }

        if (!reinter) {
          channel->getAllocOp()->emitError(
              "Failed to allocate TMEM buffer: out of bounds. "
              "Cannot fall back to SMEM for TMEM/TMA allocations. "
              "Channel ID: ")
              << channel->uniqID << ", offset: " << offset;
          repCh->getAllocOp()->emitRemark(
              "Representative channel that caused the failure");
          return failure();
        }

        LLVM_DEBUG({
          LDBG("replace users for channel user ");
          user->dump();
        });
        user->replaceUsesOfWith(channel->getAllocOp()->getResult(0),
                                reinter->getResult(0));
        LLVM_DEBUG({
          LDBG("replace users for channel user after replacing ");
          user->dump();
        });
      }

      // All users were successfully replaced, safe to erase
      channel->getAllocOp()->erase();
      // The alloc (and endpoints reached through it) is now dangling; mark the
      // channel so later reuse-group walks don't deref freed ops.
      channel->defunct = true;
    }
  }
  return success();
}

// Resolve the planner `buffer.id` carried by a channel buffer value. The id is
// stamped on the allocating op (local_alloc / tmem_alloc); look through
// effect-free single-operand view ops (subslice/subview/reinterpret) to reach
// it. Returns nullopt when the id cannot be resolved (e.g. block arguments or
// ops without the stamp); callers treat that as unknown.
static std::optional<int> getGuardedBufferId(Value buffer) {
  Operation *op = buffer.getDefiningOp();
  // Stop at anything with memory effects: a copy materializes a different
  // buffer, so its source's id must not be attributed to it.
  while (op && !op->getAttrOfType<IntegerAttr>("buffer.id")) {
    if (!mlir::isMemoryEffectFree(op) || op->getNumOperands() != 1 ||
        op->getNumResults() != 1)
      return std::nullopt;
    Value src = op->getOperand(0);
    if (!isa<ttg::MemDescType>(src.getType()) ||
        !isa<ttg::MemDescType>(op->getResult(0).getType()))
      return std::nullopt;
    op = src.getDefiningOp();
  }
  if (!op)
    return std::nullopt;
  return (int)op->getAttrOfType<IntegerAttr>("buffer.id").getInt();
}

static void collectChannelSyncValues(const CommChannel &comm,
                                     DenseSet<Value> &syncValues) {
  for (auto &kv : comm.tokens)
    syncValues.insert(kv.second);
  if (comm.producerBarrier)
    syncValues.insert(*comm.producerBarrier);
  for (auto &kv : comm.consumerBarriers)
    syncValues.insert(kv.second);
}

static bool channelSharesSync(const CommChannel &comm,
                              const DenseSet<Value> &syncValues) {
  for (auto &kv : comm.tokens)
    if (syncValues.contains(kv.second))
      return true;
  if (comm.producerBarrier && syncValues.contains(*comm.producerBarrier))
    return true;
  for (auto &kv : comm.consumerBarriers)
    if (syncValues.contains(kv.second))
      return true;
  return false;
}

// Guarded buffer ids for endpoints created for `channels`: each channel's own
// buffer id, plus the ids of any channels sharing a token or barrier alloc
// with them. Channels sharing a barrier interact through its phase protocol,
// so an endpoint on the shared barrier guards all of them. Channels whose id
// cannot be resolved are skipped (unknown); the stamped set stays sound.
static SmallVector<int>
getGuardedBufferIds(ArrayRef<Channel *> channels,
                    const DenseMap<Channel *, CommChannel> &tokenMap,
                    const DenseMap<Channel *, Value> &bufferMap) {
  DenseSet<Value> syncValues;
  for (Channel *ch : channels) {
    auto it = tokenMap.find(ch);
    if (it != tokenMap.end())
      collectChannelSyncValues(it->second, syncValues);
  }
  SmallVector<int> ids;
  DenseSet<int> seen;
  auto addChannel = [&](Channel *ch) {
    auto it = bufferMap.find(ch);
    if (it == bufferMap.end())
      return;
    if (auto id = getGuardedBufferId(it->second))
      if (seen.insert(*id).second)
        ids.push_back(*id);
  };
  for (Channel *ch : channels)
    addChannel(ch);
  if (!syncValues.empty()) {
    for (auto &kv : tokenMap) {
      if (channelSharesSync(kv.second, syncValues))
        addChannel(kv.first);
    }
  }
  return ids;
}

static SmallVector<int>
getGuardedBufferIds(Channel *channel,
                    const DenseMap<Channel *, CommChannel> &tokenMap,
                    const DenseMap<Channel *, Value> &bufferMap) {
  return getGuardedBufferIds(ArrayRef<Channel *>(&channel, 1), tokenMap,
                             bufferMap);
}

static SmallVector<int>
getGuardedBufferIds(Channel *first, Channel *second,
                    const DenseMap<Channel *, CommChannel> &tokenMap,
                    const DenseMap<Channel *, Value> &bufferMap) {
  Channel *channels[2] = {first, second};
  return getGuardedBufferIds(ArrayRef<Channel *>(channels, 2), tokenMap,
                             bufferMap);
}

// Lower producers for channels. Here channels are grouped in
// "channelsGroupedByConsumers". tokenMap tracks the set of tokens for each
// channel.
LogicalResult insertAsyncComm(
    triton::FuncOp funcOp,
    const DenseMap<Channel *, SmallVector<Channel *>>
        &channelsGroupedByConsumers,
    const SmallVector<Channel *> &orderedChannels,
    const DenseMap<Channel *, CommChannel> &tokenMap,
    const DenseMap<Channel *, DenseMap<int, Value>> &barrierAllocMap,
    const DenseMap<Channel *, Value> &bufferMap,
    const DenseMap<Channel *, std::pair<Operation *, Operation *>> &copyOpMap,
    DenseSet<Operation *> &regionsWithChannels, ReuseConfig *config) {

  // SubtiledRegionOp is a sequencing marker, not a control flow boundary.
  // Skip it when walking parent chains so that ops inside it are treated
  // as being at the same nesting level as the parent block.
  auto getEffectiveParentOp = [](Operation *op) -> Operation * {
    Operation *parent = op->getParentOp();
    while (parent && isa<ttng::SubtiledRegionOp>(parent))
      parent = parent->getParentOp();
    return parent;
  };

  // Find the operation that is along producer's parent chain, and its parent
  // is the same op as producer's parent. Here p is producer, and c is consumer.
  auto getSameLevelOp = [&](Operation *p, Operation *c) -> Operation * {
    Operation *op = c;
    // Go along consumer's parent chain until it is in the same scope as
    // producer, return the current scope of consumer.
    while (!isa<triton::FuncOp>(op)) {
      if (getEffectiveParentOp(op) == getEffectiveParentOp(p)) {
        // When the match is due to SubtiledRegionOp transparency,
        // return the SubtiledRegionOp itself (the structural ancestor
        // in the shared parent block), not the op inside it.
        while (auto subtiled = op->getParentOfType<ttng::SubtiledRegionOp>()) {
          if (subtiled->getParentOp() == getEffectiveParentOp(p))
            op = subtiled;
          else
            break;
        }
        return op;
      }
      op = op->getParentOp();
    }
    op = p;
    // Go along producer's parent chain until it is in the same scope as
    // consumer, return the current scope of producer.
    while (!isa<triton::FuncOp>(op)) {
      if (getEffectiveParentOp(c) == getEffectiveParentOp(op)) {
        while (auto subtiled = c->getParentOfType<ttng::SubtiledRegionOp>()) {
          if (subtiled->getParentOp() == getEffectiveParentOp(op))
            c = subtiled.getOperation();
          else
            break;
        }
        return c;
      }
      op = op->getParentOp();
    }
    llvm_unreachable("Failed to find consumer's same level Op with producer");
  };

  // 0: same scope, -1: A in nested scope, 1: B in nested scope
  auto isAinNestedRegion = [&](Operation *A, Operation *B) -> int {
    if (A->getBlock() == B->getBlock())
      return 0;
    Operation *op = A;
    while (!isa<triton::FuncOp>(op)) {
      if (getEffectiveParentOp(op) == getEffectiveParentOp(B)) {
        return -1;
      }
      op = op->getParentOp();
    }
    op = B;
    while (!isa<triton::FuncOp>(op)) {
      if (getEffectiveParentOp(op) == getEffectiveParentOp(A)) {
        return 1;
      }
      op = op->getParentOp();
    }
    llvm_unreachable("error in isAinNestedRegion");
  };

  mlir::DominanceInfo dom(funcOp);
  mlir::PostDominanceInfo pdom(funcOp);
  auto consumerReleaseHeuristic = [&](Operation *p, Operation *c,
                                      int consumerAsyncTaskId) -> Operation * {
    if (c->getBlock() != p->getBlock())
      return getSameLevelOp(p, c);

    // Find a common place for all users of the consumer, which would be the
    // common post dominator.
    auto actualConsumers = getActualConsumers(c);
    std::unordered_set<Operation *> mutuallyNonDominatingUsers;
    for (auto user : actualConsumers) {
      auto it = mutuallyNonDominatingUsers.begin();
      while (it != mutuallyNonDominatingUsers.end()) {
        if (pdom.properlyPostDominates(user, *it)) {
          it = mutuallyNonDominatingUsers.erase(it);
        } else if (pdom.properlyPostDominates(*it, user)) {
          break;
        } else {
          ++it;
        }
      }
      if (it == mutuallyNonDominatingUsers.end())
        mutuallyNonDominatingUsers.insert(user);
    }

    if (mutuallyNonDominatingUsers.size() == 1) {
      // Find the common parent of this user and c
      auto user = *mutuallyNonDominatingUsers.begin();
      while (user && user->getParentOp() != c->getParentOp())
        user = user->getParentOp();
      assert(user && "Failed to find common parent of this user and c");
      return user;
    }

    for (auto &op : reverse(c->getBlock()->getOperations())) {
      auto asyncTasks = getAsyncTaskIds(&op);
      if (asyncTasks.size() == 1 && asyncTasks[0] == consumerAsyncTaskId)
        return &op;
    }

    return nullptr;
  };

  // Maps each MMAv5 op to the A/B channel where it is the consumer,
  // so D-channel processing can look up the correct barrier and reuse group.
  DenseMap<Operation *, Channel *> mmaAbChannelMap;

  // Postpone TMEM channels until all SMEM channels are processed.
  // TODO: Reorder the channels in channelsGroupedByConsumers in dependency
  // order. This is to ensure that we insert the synchronization primitives for
  // dependent before using it.
  SmallVector<std::pair<Channel *, SmallVector<Channel *>>>
      orderedChannelsGroupedByConsumers;
  for (auto *key : orderedChannels) {
    if (key->channelKind == DataChannelKind::SMEMAlloc ||
        key->channelKind == DataChannelKind::SMEM ||
        key->channelKind == DataChannelKind::REG) {
      auto kv = channelsGroupedByConsumers.find(key);
      orderedChannelsGroupedByConsumers.push_back({key, kv->second});
    }
  }
  for (auto *key : orderedChannels) {
    if (key->channelKind == DataChannelKind::TMEMAlloc) {
      auto kv = channelsGroupedByConsumers.find(key);
      orderedChannelsGroupedByConsumers.push_back({key, kv->second});
    }
  }

  // Asymmetric subtiled channels (producer inside a ttng.subtiled_region, N
  // flat consumers outside) appear as N sibling AllocChannels that share the
  // SAME in-body template producer and the SAME reuse-group token, but land in
  // separate consumer groups (distinct flat consumer ops). The producer-side
  // ProducerAcquire/Commit live in the shared tile body and after lowering
  // replicate once per tile, so they must be emitted by exactly ONE sibling;
  // the others would double-arrive the barrier (and re-run the in-body view
  // rewire / per-tile-position removal). This set records (tile region, token)
  // pairs already emitted so later siblings skip producer-side emission while
  // still emitting their own flat consumer wait/release.
  DenseSet<std::pair<Operation *, const void *>> emittedSubtiledProducerTokens;

  // Inside->outside subtiled channels whose numTiles siblings are DISTINCT
  // single-copy buffers (not a reuse group) need a PER-TILE producer token so
  // each replicated tile acquires/commits only its own sibling's barrier. That
  // single per-tile acquire/commit is emitted once per region; this set records
  // regions already emitted so later siblings skip producer-side emission.
  DenseSet<Operation *> emittedSubtiledPerTileProducer;
  // Region -> its per-tile producer token block arg. Persists across sibling
  // iterations so the position is added exactly once and later siblings reuse
  // it (a per-iteration cache would re-add a dead position each sibling).
  DenseMap<Operation *, BlockArgument> perTileProducerTokenCache;

  // Channels whose consuming MMA had its completion arrival elided by the
  // whole-TMEM-overwrite proof below. Every channel of a reuse group shares
  // one CommChannel (see createToken), so `consumerBarriers` is pooled across
  // the group: removing an arrival is only safe if no other channel in the
  // group later waits on that barrier. The reuse-sync paths do exactly that
  // when their partner's consumer is a gen5 MMA, and the partner is chosen
  // after this decision has been made, so it cannot be pre-checked here. Keep
  // the set and reject the pairing where it would be used, rather than
  // emitting a wait on an arrival that no longer happens.
  DenseSet<Channel *> elidedCompletionArrival;

  // Go through each channel group.
  for (auto kv : orderedChannelsGroupedByConsumers) {
    // Find head and tail ops.
    DenseSet<Operation *> producerOps;
    DenseSet<Operation *> consumerOps;
    DenseSet<Operation *> actualConsumerOps;
    for (auto &c : kv.second) {
      producerOps.insert(c->getSrcOp());
      if (c->channelKind == DataChannelKind::SMEMAlloc) {
        auto *cAlloc = static_cast<AllocChannel *>(c);
        SmallVector<Operation *> dsts;
        cAlloc->getDstOps(dsts);
        for (auto *dst : dsts) {
          consumerOps.insert(dst);
          auto consumers = getActualConsumers(dst);
          for (auto *t : consumers) {
            consumerOps.insert(t);
            actualConsumerOps.insert(t);
          }

          // If the consumer is subsequently used to perform a TMA store, we
          // would like to skip actually loading the value and just directly
          // copy it from SMEM to global memory. To make this possible, the TMA
          // store should be treated as a consumer of the channel, so that the
          // consumer release barrier is placed after the TMA store is
          // completed. Note that this is best effort, if we miss the TMA store,
          // the result will incur a performance hit, but still be correct.
          if (llvm::isa<ttg::LocalLoadOp>(dst)) {
            for (auto user : dst->getUsers()) {
              // Advance past any layout conversions, because we will be storing
              // directly from memory anyway.
              while (llvm::isa<ttg::ConvertLayoutOp>(user) && user->hasOneUse())
                user = *user->getUsers().begin();
              // Handle descriptor store/reduce or early lowered TMA
              // store/reduce
              if (llvm::isa<tt::DescriptorStoreOp,
                            ttng::AsyncTMACopyLocalToGlobalOp,
                            ttng::AsyncTMAReduceOp>(user)) {
                consumerOps.insert(user);
                actualConsumerOps.insert(user);
              }
            }
          }
        }
      } else {
        consumerOps.insert(c->getDstOp());
        consumerOps.insert(getUniqueActualConsumer(c->getDstOp()));
        actualConsumerOps.insert(getUniqueActualConsumer(c->getDstOp()));
      }
    }

    // If any actual consumer is a TMA store-like op, follow its token
    // result to find TMAStoreTokenWaitOp and add it to actualConsumerOps.
    // This enables barrier fusion for the early-lowered TMA store/reduce
    // pattern (local_alloc → async_tma_copy/reduce → token_wait).
    DenseSet<Operation *> additionalConsumerOps;
    for (auto *op : actualConsumerOps) {
      if (llvm::isa<ttng::AsyncTMACopyLocalToGlobalOp, ttng::AsyncTMAReduceOp>(
              op)) {
        for (auto user : op->getUsers()) {
          if (llvm::isa<ttng::TMAStoreTokenWaitOp>(user)) {
            additionalConsumerOps.insert(user);
          }
        }
      }
    }
    for (auto *op : additionalConsumerOps) {
      consumerOps.insert(op);
      actualConsumerOps.insert(op);
    }

    // Assuming all ops are under the same block.
    auto getFirstOpInBlock =
        [&](const DenseSet<Operation *> &ops) -> Operation * {
      Operation *first = *(ops.begin());
      auto block = first->getBlock();
      Operation *headOp = nullptr;
      for (auto &op : block->getOperations()) {
        if (ops.count(&op)) {
          headOp = &op;
          break;
        }
      }
      return headOp;
    };
    auto appearsBefore = [&](Operation *A, Operation *B) -> bool {
      assert(A->getBlock() == B->getBlock());
      auto block = A->getBlock();
      int AIdx = -1, BIdx = -1, cnt = 0;
      for (auto &op : block->getOperations()) {
        if (&op == A) {
          AIdx = cnt;
        }
        if (&op == B) {
          BIdx = cnt;
        }
        ++cnt;
      }
      assert(AIdx >= 0 && BIdx >= 0);
      return AIdx < BIdx;
    };

    // Find head producer
    Operation *frontSrcOp = kv.second.front()->getSrcOp();
    if (!frontSrcOp) {
      auto *fc = kv.second.front();
      funcOp.emitError()
          << "warp specialization: could not resolve the producer of "
          << to_string(fc->channelKind) << " channel #" << fc->uniqID << " ('"
          << fc->srcName
          << "'). Its producer most likely lives inside a ttng.subtiled_region "
             "whose shared per-tile buffer position was consumed by another "
             "channel; this subtiled-region channel topology is not supported.";
      return failure();
    }
    auto producerBlock = frontSrcOp->getBlock();
    Operation *headProducer = nullptr;
    for (auto &op : producerBlock->getOperations()) {
      if (producerOps.contains(&op)) {
        headProducer = &op;
        break;
      }
    }
    // Find tail producer
    Operation *tailProducer = nullptr;
    for (auto &op : reverse(producerBlock->getOperations())) {
      if (producerOps.contains(&op)) {
        tailProducer = &op;
        break;
      }
    }

    // Find head consumer and tail consumer
    Operation *frontDstOp = kv.second.front()->getDstOp();
    if (!frontDstOp) {
      auto *fc = kv.second.front();
      funcOp.emitError()
          << "warp specialization: could not resolve the consumer of "
          << to_string(fc->channelKind) << " channel #" << fc->uniqID << " ('"
          << fc->srcName
          << "'). Its consumer most likely lives inside a ttng.subtiled_region "
             "whose shared per-tile buffer position was consumed by another "
             "channel; this subtiled-region channel topology is not supported.";
      return failure();
    }
    auto consumerBlock = frontDstOp->getBlock();
    Operation *headConsumer = nullptr;
    for (auto &op : consumerBlock->getOperations()) {
      if (consumerOps.contains(&op)) {
        headConsumer = &op;
        break;
      }
    }
    Operation *tailConsumer = nullptr;
    for (auto &op : reverse(consumerBlock->getOperations())) {
      if (consumerOps.contains(&op)) {
        tailConsumer = &op;
        break;
      }
    }

    // We have one set of tokens for each channel group.
    // Check if token exists (may not exist for channels we skipped in
    // createToken)
    auto tokenIt = tokenMap.find(kv.second.front());
    if (tokenIt == tokenMap.end()) {
      // Token doesn't exist - this is expected for allocations outside loops
      // that don't need async synchronization. Skip comm insertion.
      LDBG("insertAsyncComm: skipping channel group (no token) for "
           << kv.first->getAllocOp() << " - likely allocation outside loop");
      continue;
    }
    auto &commChannel = tokenIt->second;
    auto masterChannel = kv.first;

    SmallVector<AsyncTaskId> asyncTaskP;
    asyncTaskP.push_back(masterChannel->relation.first);
    SmallVector<AsyncTaskId> &asyncTaskC = masterChannel->relation.second;
    SmallVector<AsyncTaskId> asyncTasksPC = asyncTaskP;
    asyncTasksPC.insert(asyncTasksPC.end(), asyncTaskC.begin(),
                        asyncTaskC.end());

    OpBuilderWithAsyncTaskIds builder(headProducer->getContext());
    if (auto funcOp = dyn_cast<triton::FuncOp>(headProducer->getParentOp())) {
      builder.setInsertionPointToStart(&(funcOp.getBody().front()));
    } else {
      builder.setInsertionPoint(headProducer->getParentOp());
    }
    builder.setAsynTaskIdsFromArray(asyncTasksPC);

    SmallVector<ttnvws::DescriptorLoadOp> tmaLoads;
    // Go through all channels in this channel group.
    for (auto &c : kv.second) {
      if (auto *tmaLoadOp = findTMAProducer(c)) {
        auto tmaLoad = cast<ttnvws::DescriptorLoadOp>(tmaLoadOp);
        tmaLoads.push_back(tmaLoad);
      }
    }

    Value bufferIdx;
    Value phase = Value();
    DenseSet<Operation *> tOps;
    for (auto tOp : tmaLoads)
      tOps.insert(tOp.getOperation());
    tOps.insert(headProducer);
    Operation *tmaHeadProducer = getFirstOpInBlock(tOps);

    auto withSameTask = [&](Operation *A, Operation *B) -> bool {
      auto aTasks = getAsyncTaskIds(A);
      auto bTasks = getAsyncTaskIds(B);
      return aTasks == bTasks;
    };

    // Return whether `before(logicalIter)` is guaranteed to execute before
    // `after(logicalIter + logicalIterDistance)` after software-pipeline
    // expansion.  An op at stage S executes logical iteration
    // `kernelIter + maxStage - S`, so the two ops' kernel-iteration distance
    // is `logicalIterDistance + afterStage - beforeStage`.  Operations in the
    // same expanded kernel iteration are ordered by cluster, then by their
    // original order within the cluster.  Missing schedule annotations provide
    // no ordering proof, so fail closed.
    auto orderedByPipelineSchedule = [&](Operation *before, Operation *after,
                                         int64_t logicalIterDistance) -> bool {
      auto beforeStage =
          before->getAttrOfType<IntegerAttr>(tt::kLoopStageAttrName);
      auto afterStage =
          after->getAttrOfType<IntegerAttr>(tt::kLoopStageAttrName);
      auto beforeCluster =
          before->getAttrOfType<IntegerAttr>(tt::kLoopClusterAttrName);
      auto afterCluster =
          after->getAttrOfType<IntegerAttr>(tt::kLoopClusterAttrName);
      if (!beforeStage || !afterStage || !beforeCluster || !afterCluster)
        return false;

      int64_t kernelIterDistance =
          logicalIterDistance + afterStage.getInt() - beforeStage.getInt();
      if (kernelIterDistance != 0)
        return kernelIterDistance > 0;
      if (beforeCluster.getInt() != afterCluster.getInt())
        return beforeCluster.getInt() < afterCluster.getInt();
      return before->getBlock() == after->getBlock() &&
             appearsBefore(before, after);
    };

    // Consecutive same-task MMAs may write one operand-D allocation without a
    // channel between them.  In that case the forward channel ends at the
    // first writer while the loop-carried backward channel starts at the last
    // writer.  Treat the two endpoints as one in-place accumulator chain when
    // pairing the forward/backward channels below.
    auto inSameOperandDWriterChain = [&](Operation *first,
                                         Operation *last) -> bool {
      if (first == last)
        return true;
      if (first->getBlock() != last->getBlock() ||
          !appearsBefore(first, last) || !withSameTask(first, last))
        return false;
      auto firstMma = dyn_cast<ttng::MMAv5OpInterface>(first);
      auto lastMma = dyn_cast<ttng::MMAv5OpInterface>(last);
      if (!firstMma || !lastMma)
        return false;
      auto underlyingAlloc = [](Value value) -> Operation * {
        while (auto index = value.getDefiningOp<ttg::MemDescIndexOp>())
          value = index.getSrc();
        return value.getDefiningOp();
      };
      Operation *firstAlloc = underlyingAlloc(firstMma.getAccumulator());
      Operation *lastAlloc = underlyingAlloc(lastMma.getAccumulator());
      return firstAlloc && firstAlloc == lastAlloc &&
             isa<ttng::TMEMAllocOp>(firstAlloc);
    };

    // Return the backward channel if found.
    // Assume chF is a forward channel where producer and consumer are in the
    // same block.
    auto isForwardOfChannelLoop = [&](Channel *chF) -> Channel * {
      if (chF->channelKind != DataChannelKind::TMEMAlloc)
        return nullptr;
      ttng::TmemAllocChannel *tmemChannel =
          static_cast<ttng::TmemAllocChannel *>(chF);
      if (!tmemChannel->isOperandD)
        return nullptr;
      // Check for a cycle, a channel from chF->getDstOp to an op prior to
      // chF->getSrcOp and all users are in the same block.
      for (auto *ch : orderedChannels) {
        if (ch == chF)
          continue;
        // Compare the cached allocOp pointers first: getSrcOp()/getDstOp() on a
        // TMEMAlloc channel walk the allocOp's use-list (findTmemStartEnd), so
        // calling them on a channel whose alloc was already erased dereferences
        // freed memory (non-deterministic SIGSEGV). A stale channel's allocOp
        // pointer never equals the live chF's, so this cheap pointer check
        // short-circuits before any op is dereferenced.
        if (ch->getAllocOp() == chF->getAllocOp() &&
            withSameTask(ch->getDstOp(), chF->getSrcOp()) &&
            inSameOperandDWriterChain(chF->getDstOp(), ch->getSrcOp()) &&
            chF->getSrcOp()->getBlock() == ch->getSrcOp()->getBlock() &&
            chF->getSrcOp()->getBlock() == ch->getDstOp()->getBlock()) {
          if (appearsBefore(ch->getDstOp(), chF->getSrcOp()))
            return ch;
        }
      }
      return nullptr;
    };
    // Assume chB is a backward channel where producer and consumer are in the
    // same block.
    auto isBackwardOfChannelLoop = [&](Channel *chB) -> bool {
      if (chB->channelKind != DataChannelKind::TMEMAlloc)
        return false;
      ttng::TmemAllocChannel *tmemChannel =
          static_cast<ttng::TmemAllocChannel *>(chB);
      if (!tmemChannel->isOperandD)
        return false;
      // Check for a cycle, a channel from an op after chB->getDstOp to
      // chB->getSrcOp and all users are in the same block.
      for (auto *ch : orderedChannels) {
        if (ch == chB)
          continue;
        // See isForwardOfChannelLoop: compare cached allocOp pointers before
        // getSrcOp()/getDstOp() so a stale channel (alloc already erased) is
        // filtered out before findTmemStartEnd dereferences freed memory.
        if (ch->getAllocOp() == chB->getAllocOp() &&
            withSameTask(ch->getSrcOp(), chB->getDstOp()) &&
            inSameOperandDWriterChain(ch->getDstOp(), chB->getSrcOp()) &&
            chB->getSrcOp()->getBlock() == ch->getSrcOp()->getBlock() &&
            chB->getSrcOp()->getBlock() == ch->getDstOp()->getBlock()) {
          if (appearsBefore(chB->getDstOp(), ch->getSrcOp()))
            return true;
        }
      }
      return false;
    };
    Operation *nestedInsertionTarget = nullptr;
    // Check to see if producer and consumer are in the same block.
    bool producerInNestedRegion = false, consumerInNestedRegion = false;
    if (headProducer->getBlock() != headConsumer->getBlock()) {
      LDBG("different blocks for channel " << masterChannel->uniqID);
      int regionCmp = isAinNestedRegion(headProducer, headConsumer);
      if (regionCmp < 0) {
        // A/producer in nested region. Lift up headProducer till it is
        // in the same scope as headConsumer.
        //
        // Besides MMAv5 / SubtiledRegion producers, the operand-D accumulator
        // whose final in-loop writer is a `tmem_store` read by a post-loop
        // `tmem_load` is also supported (e.g. HSTU reduce_dq: the gen5 MMA
        // accumulates into the dq TMEM, a correction partition does a
        // read-modify-write `tmem_store`, and the epilogue reads the corrected
        // value). The store — not the upstream MMA — is this channel's real
        // producer, so it is synchronized via the token path (ProducerCommit
        // after the loop / ConsumerWait at the epilogue), not a gen5 completion
        // barrier. `createToken` leaves `producerBarrier` unset for this
        // shape (the producer is not an MMAv5 op), so lifting the buffer/phase
        // computation to the loop level here is all that is required; assert
        // that invariant so a future producerBarrier path is not silently
        // dropped.
        bool isOperandDTmemStore = false;
        if (!isa<ttng::MMAv5OpInterface>(headProducer) &&
            !headProducer->getParentOfType<ttng::SubtiledRegionOp>() &&
            masterChannel->channelKind == DataChannelKind::TMEMAlloc &&
            isa<ttng::TMEMStoreOp>(headProducer) &&
            isa<ttng::TMEMLoadOp>(headConsumer)) {
          auto *tmemCh = static_cast<ttng::TmemAllocChannel *>(masterChannel);
          isOperandDTmemStore =
              tmemCh->isOperandD && !commChannel.producerBarrier;
        }
        assert((isa<ttng::MMAv5OpInterface>(headProducer) ||
                headProducer->getParentOfType<ttng::SubtiledRegionOp>() ||
                isOperandDTmemStore) &&
               "Only MMAv5, SubtiledRegionOp-nested, or operand-D tmem_store "
               "producers supported");
        nestedInsertionTarget = getSameLevelOp(headConsumer, headProducer);
        producerInNestedRegion = true;
      } else if (regionCmp > 0) {
        // B/consumer in nested region. Lift up headConsumer till it is
        // in the same scope as headProducer.
        nestedInsertionTarget = getSameLevelOp(tmaHeadProducer, headConsumer);
        consumerInNestedRegion = true;
      }
    } else {
      // Check to see if consumer appears later than producer (loop-carried).
      if (!appearsBefore(headProducer, headConsumer)) {
        // Guard channels (isSameIterGuard) are loop-carried backward edges
        // (tmem_load → tmem_store) that don't have a matching forward
        // channel in the operand D forward/backward pair pattern.
        // Skip them here; their synchronization is handled in the
        // hasGuardChannel block when processing the tmem_store's main
        // operand D channel.
        if (masterChannel->channelKind == DataChannelKind::TMEMAlloc) {
          auto *tmemCh = static_cast<ttng::TmemAllocChannel *>(masterChannel);
          if (tmemCh->isSameIterGuard) {
            LDBG("Skip guard channel " << masterChannel->uniqID
                                       << " (handled via hasGuardChannel)");
            continue;
          }
        }
        // We will combine this channel with the other channel associated with
        // the same value (gen5 operandD).
        // -- Both channels are in the same block
        // -- One channel is a forward edge, the other is a back edge.
        // When handling the forward edge, we put a consumer release with gen5
        // and a consumer wait prior to gen5, we also put a producer acquire
        // before the srcOp of the channel and a producer commit after the
        // srcOp. Instead, we need to move the producer acquire to be prior to
        // the dstOp of the backward channel. We will have:
        //   tmem_load(dstOp of channel B) ...
        //   tmem_store(srcOp of channel F) ...
        //   gen5(srcOp of channel B, dstOp of channel F)
        // We should emit:
        //   producer_acquire
        //   tmem_load(dstOp of channel B) ...
        //   tmem_store(srcOp of channel F)
        //   producer_commit ...
        //   consumer_wait (gen5 partition)
        //   gen5 consumer_release (srcOp of channel B, dstOp of channel F)
        assert(isBackwardOfChannelLoop(masterChannel));
        LDBG("Skip consumer before producer for channel "
             << masterChannel->uniqID);
        continue;
      }
    }
    Operation *producerAcquireForChannelLoop = nullptr;
    Channel *backwardChannelForLoop = nullptr;
    if (headProducer->getBlock() == headConsumer->getBlock()) {
      auto *bwdCh = isForwardOfChannelLoop(masterChannel);
      if (bwdCh) {
        producerAcquireForChannelLoop = bwdCh->getDstOp();
        backwardChannelForLoop = bwdCh;
      }
    }
    // Collapsed chained-accumulator channel (T279388065): the forward commit is
    // on the LAST writer (headProducer), but the reuse/empty producer_acquire
    // must precede the FIRST (fresh-overwrite) writer so the whole chain waits
    // for the consumer's read of the previous iteration. Honor acquireBeforeOp.
    if (!producerAcquireForChannelLoop &&
        masterChannel->channelKind == DataChannelKind::TMEMAlloc) {
      auto *tmemCh = static_cast<ttng::TmemAllocChannel *>(masterChannel);
      if (tmemCh->acquireBeforeOp &&
          tmemCh->acquireBeforeOp->getBlock() == headProducer->getBlock())
        producerAcquireForChannelLoop = tmemCh->acquireBeforeOp;
    }
    int reuseGrp = channelInReuseGroup(masterChannel, config);

    // 2-buffer reuse group handling: determine if producer_acquire needs to
    // be moved for correct synchronization across reused buffers.
    // Use reuseBarrier=false to find reuse groups even with single-copy
    // buffers.
    Channel *earlyChannelForReuseSync = nullptr;
    // Sibling channels for the N>2 same-block chain's wrap-around dependency
    // (epilogue subtiling): emitted at headProducer with the master's phase.
    SmallVector<Channel *> wrapAroundChannelsForReuseSync;
    // Whole-allocation overwrite owner ("hub") case: packed siblings whose data
    // is live across the owner's repeated-overwrite loop. These need a
    // cross-iteration back-edge emitted before that loop using the sibling's
    // own phase, not the owner's inner phase. In FA persistent this covers m_ij
    // / l_i0 read once per tile in the epilogue.
    SmallVector<Channel *> wholeOverwriteBackedgeSiblings;
    // Inner-loop siblings that start at the whole-overwrite owner's first TMEM
    // column. Their EMPTY acquire executes at the owner's stage and order.
    SmallVector<Channel *> wholeOverwriteInnerSiblings;
    // True when masterChannel is the representative of a reuse group whose
    // producer overwrites the whole physical buffer. Used by a debug-only
    // verifier in the emission step to ensure no packed sibling's backward
    // barrier is silently dropped. [[maybe_unused]]: only read inside an
    // assert(), which is compiled out under NDEBUG.
    [[maybe_unused]] bool masterIsWholeAllocationOverwriteOwner = false;
    int reuseGrp2 = channelInReuseGroup(masterChannel, config,
                                        /*reuseBarrier=*/false);
    if (reuseGrp2 >= 0 && !producerAcquireForChannelLoop) {
      auto *group = config->getGroup(reuseGrp2);
      if (group->channels.size() == 2 && verifyReuseGroup2(group)) {
        auto [earlyChannel, lateChannel] = orderReuseGroup2(group);
        if (masterChannel == lateChannel &&
            needExplicitReuseWait(earlyChannel, lateChannel)) {
          // Move the late buffer's producer_acquire to before the early
          // buffer's producer so that the shared token ensures the late
          // buffer's consumer_release completes before the early buffer is
          // overwritten. The early channel's producer must be in the same
          // block and appear before the late channel's head producer.
          // Additionally, the late channel's consumer must be in the same
          // block as the early channel's producer — otherwise they are in
          // different partitions and the reuse ordering is already handled
          // implicitly (e.g., in the FWD persistent kernel where the
          // tmem_store and MMA are in separate task partitions).
          auto *earlyProducer = earlyChannel->getSrcOp();
          auto *lateConsumer = lateChannel->getDstOp();
          if (earlyProducer->getBlock() == headProducer->getBlock() &&
              lateConsumer->getBlock() == earlyProducer->getBlock() &&
              appearsBefore(earlyProducer, headProducer)) {
            producerAcquireForChannelLoop = earlyProducer;
            LLVM_DEBUG({
              LDBG("reuse group: move producer_acquire for late channel "
                   << masterChannel->uniqID << " before early channel "
                   << earlyChannel->uniqID << " producer");
              producerAcquireForChannelLoop->dump();
            });
          }
          // Track the early channel so we can insert an intra-iteration
          // reuse sync: the late channel's producer must wait for the early
          // channel's consumer to finish reading from the shared buffer
          // before overwriting it.
          earlyChannelForReuseSync = earlyChannel;
        }
      } else if (group->channels.size() > 2 || verifyReuseGroupN(group)) {
        // N-buffer reuse group handling: N > 2, or a 2-channel SMEM
        // epilogue-subtile group admitted by verifyReuseGroupN (SMEM,
        // single-copy, producers same block — also covers the 2-channel SMEM
        // epilogue; the real-reuse 2-channel case went to A2 above). The body
        // dispatches A6 whole-allocation-overwrite hub, then A3 same-block
        // chain (and, after the 3-group fix commit, A5 cross-partition).
        bool allSingleCopy = llvm::all_of(group->channels, [](Channel *ch) {
          return ch->getNumBuffers() == 1;
        });
        auto ownerIt = llvm::find_if(group->channels, [](Channel *ch) {
          return isWholeAllocationOverwriteReuseOwner(ch);
        });
        // A6 (whole-allocation-overwrite hub) targets SPATIAL PACKING: siblings
        // packed at DISTINCT `buffer.offset`s within the owner's columns (e.g.
        // FA-fwd alpha/m_ij/l_i0 at offsets 64/65/66 inside the QK
        // accumulator). A group whose channels all share the SAME offset is
        // full-overlap TEMPORAL reuse (e.g. FA-bwd {dpT,dq,dsT}, all offset 0)
        // and must NOT be routed to A6 even when it has a useC=false owner — it
        // needs the same-block reuse chain (A3) / cross-partition (A5) barrier
        // below, or dq's async overwrite races dk's async read of dsT.
        // (Column-range overlap can't distinguish them — the owner spans the
        // packed siblings' columns in both cases; and block-based
        // verifyReuseGroupCrossPartition is unusable here since partitions are
        // still async_task_id tags in one block.)
        llvm::DenseSet<int64_t> bufferOffsets;
        for (auto *ch : group->channels) {
          auto *a = ch->getAllocOp();
          bufferOffsets.insert(a ? getTmemBufferOffset(a) : 0);
        }
        bool isSpatialPacking = bufferOffsets.size() >= 2;
        if (allSingleCopy && ownerIt != group->channels.end() &&
            isSpatialPacking) {
          Channel *owner = *ownerIt;
          // Whole-allocation overwrite owner ("hub") case: the representative's
          // producer overwrites the entire physical allocation each iteration,
          // clobbering every packed sibling's columns. When processing the
          // owner, collect packed siblings that need a backward edge so the
          // next overwrite waits for their cross-partition consumers to finish
          // reading.
          if (masterChannel == owner) {
            masterIsWholeAllocationOverwriteOwner = true;
            int ownerProducerTask = owner->relation.first;
            scf::ForOp ownerOverwriteLoop =
                headProducer->getParentOfType<scf::ForOp>();
            auto hasConsumerOutsideTask = [](Channel *ch, int task) {
              return llvm::any_of(
                  ch->relation.second,
                  [task](int consumerTask) { return consumerTask != task; });
            };
            auto isProducedWithinOverwriteLoop =
                [ownerOverwriteLoop](Channel *ch) {
                  Operation *producer = ch->getSrcOp();
                  return ownerOverwriteLoop && producer &&
                         ownerOverwriteLoop->isProperAncestor(producer);
                };
            auto [ownerLo, ownerHi] = getTmemColumnRange(owner);
            for (Channel *sibling : group->channels) {
              if (sibling == owner)
                continue;
              // Skip siblings all of whose consumers are in the owner
              // producer's own partition (e.g. the P matrix consumed by the
              // PV MMA in the same gemm partition) - program
              // order orders those.
              if (!hasConsumerOutsideTask(sibling, ownerProducerTask))
                continue;
              // Most siblings produced within the owner's overwrite loop are
              // ordered by their own per-iteration barriers.  A narrower
              // sibling starting at the owner's first column is different:
              // its own acquire occurs at the later sibling producer, so it
              // does not stop the earlier whole-allocation owner from
              // clobbering the previous sibling value.  Make the owner acquire
              // that sibling's EMPTY barrier too.  This is the qK/dQ edge in
              // FA-bwd; P begins at a different column and does not qualify.
              if (isProducedWithinOverwriteLoop(sibling)) {
                auto [siblingLo, siblingHi] = getTmemColumnRange(sibling);
                if (siblingLo == ownerLo && siblingHi < ownerHi)
                  wholeOverwriteInnerSiblings.push_back(sibling);
                continue;
              }
              // Siblings produced outside the loop may remain live until its
              // epilogue, so the next repeated overwrite waits at outer
              // cadence using the sibling's phase.
              wholeOverwriteBackedgeSiblings.push_back(sibling);
            }
          }
        } else if (allSingleCopy) {
          // Same-block linear chain (e.g. epilogue subtiling where N subtiles
          // share a single SMEM buffer and are stored/loaded sequentially).
          // Each channel i > 0 must wait for channel i-1's consumer to finish
          // reading from the shared buffer before overwriting it.
          //
          // All source ops must be in the same block to establish program
          // order. Skip defunct channels (alloc folded into a reuse
          // representative and erased): their endpoints are dangling and
          // getSrcOp() returns null; the representative covers their space.
          bool allSameBlock = true;
          if (group->channels.size() > 1) {
            Block *refBlock = nullptr;
            for (Channel *ch : group->channels) {
              if (ch->defunct)
                continue;
              Operation *src = ch->getSrcOp();
              if (!src)
                continue;
              if (!refBlock) {
                refBlock = src->getBlock();
              } else if (src->getBlock() != refBlock) {
                allSameBlock = false;
                break;
              }
            }
          }
          // A TMEM reuse group with >= 3 buffers is a temporal, full-overlap
          // reuse of ONE TMEM slot by >= 3 producers (e.g. FA-bwd
          // {dpT,dsT,dq}). Its correctness depends on a unique total
          // write/read order of the slot, which we derive as the dependency
          // chain (orderReuseGroupChain). If no unique chain order exists
          // (ambiguous or cyclic producer/consumer ordering — e.g. the dq MMA
          // emitted before the dk read of dsT), NEITHER reuse path can emit a
          // correct WAR: the A5 cross-partition path silently mis-syncs, and
          // the A3 same-block path emits a barrier on a later same-partition op
          // and deadlocks. Require the chain and fail loudly at compile time
          // instead. (Spatial packing — distinct buffer.offsets, handled by A6
          // above — is excluded: those siblings are independent, not a chain.)
          bool isTmemGroup = llvm::all_of(group->channels, [](Channel *ch) {
            return ch->channelKind == DataChannelKind::TMEM ||
                   ch->channelKind == DataChannelKind::TMEMAlloc;
          });
          if (isTmemGroup && !isSpatialPacking && group->channels.size() >= 3 &&
              orderReuseGroupChain(group).empty()) {
            // Name the offending group + its members so the failure is
            // self-diagnosing (which buffer.id / which allocs / their locs).
            std::string detail;
            llvm::raw_string_ostream os(detail);
            if (auto *a0 = group->channels.front()->getAllocOp())
              if (auto id = a0->getAttrOfType<IntegerAttr>("buffer.id"))
                os << " buffer.id=" << id.getInt();
            os << " members=" << group->channels.size() << " [";
            for (auto *ch : group->channels) {
              if (auto *a = ch->getAllocOp()) {
                os << " {off=" << getTmemBufferOffset(a) << " ";
                a->getLoc().print(os);
                os << "}";
              }
            }
            os << " ]";
            funcOp.emitError(llvm::Twine(
                "TMEM reuse group with >= 3 buffers has no unique "
                "dependency-chain order: the shared TMEM slot's producers and "
                "consumers are not totally ordered, so a correct reuse barrier "
                "cannot be emitted (this would otherwise deadlock or "
                "miscompile). Order the slot's writers/readers into a chain - "
                "e.g. ensure dk reads dsT before dq overwrites the shared "
                "slot." +
                detail));
            return failure();
          }
          if (verifyReuseGroupCrossPartition(group)) {
            // A5: cross-partition dependency-chain reuse (e.g. FA-bwd
            // {dpT,dsT,dq}). Producers span >1 partition but share one block at
            // this code-partition stage. DECOUPLED from the A3 same-block
            // chain: it emits no per-consecutive wrap-around barriers. Two
            // ingredients:
            //
            //  (1) Ordering dpT -> dsT -> dq is *enforced by inherent edges*,
            //  so
            //      the shared TMEM slot is written/read strictly in that order
            //      within a tile:
            //        - dpT -> dsT is a data dependency (dsT is computed from
            //        dpT
            //          in the computation partition: read dpT, then store dsT),
            //          so dsT's write necessarily follows dpT's read.
            //        - dsT -> dq is gemm-partition program order within the
            //        same
            //          SWP stage: the dk MMA reads dsT before the dq MMA
            //          overwrites the slot, and consecutive tcgen05 MMAs
            //          execute in issue order, so dq's write necessarily
            //          follows dsT's read.
            //      No explicit barrier is needed for these middle edges.
            //
            //  (2) The only non-inherent edge is the cross-iteration WAR: the
            //      NEXT tile's first write (dpT) must wait for the PREVIOUS
            //      tile's last read (dq) before reusing the slot. This is
            //      emitted exactly like the 2-buffer A2 case, applied to the
            //      chain ENDPOINTS — early = first buffer (dpT), late = last
            //      buffer (dq): relocate the late channel's producer_acquire
            //      ahead of the early channel's producer so the shared slot's
            //      empty barrier (flipped by dq's consumer release) gates the
            //      dpT overwrite; and record the early channel so the late
            //      writer also intra-waits the early reader (subsumed by
            //      program order, kept for parity with A2).
            SmallVector<Channel *> ordered = orderReuseGroupChain(group);
            if (ordered.size() == group->channels.size()) {
              Channel *firstCh = ordered.front(); // dpT
              Channel *lastCh = ordered.back();   // dq
              if (masterChannel == lastCh &&
                  needExplicitReuseWait(firstCh, lastCh)) {
                auto *earlyProducer = firstCh->getSrcOp();
                auto *lateConsumer = lastCh->getDstOp();
                if (earlyProducer->getBlock() == headProducer->getBlock() &&
                    lateConsumer->getBlock() == earlyProducer->getBlock() &&
                    appearsBefore(earlyProducer, headProducer)) {
                  producerAcquireForChannelLoop = earlyProducer;
                }
                earlyChannelForReuseSync = firstCh;
              }
            } else {
              LDBG("Cross-partition N-reuse: no unique dependency-chain order; "
                   "falling back to per-channel barriers");
            }
          } else if (allSameBlock) {
            // Order channels by producer program order.
            SmallVector<Channel *> ordered(group->channels.begin(),
                                           group->channels.end());
            llvm::sort(ordered, [&](Channel *a, Channel *b) {
              return appearsBefore(a->getSrcOp(), b->getSrcOp());
            });
            // Verify that consumer order matches producer order. If they
            // disagree, the dependency chain will create a deadlock (e.g.,
            // producer stores c01 before c00 but consumer reads c00 first).
            //
            // Skip this check when channels go through SubtiledRegionOps:
            // getSrcOp/getDstOp return the template ops inside the tile body
            // which are the same for all subtile channels.  The ordering is
            // controlled by tile_mappings during lowering, not by program
            // order of the template ops.
            bool hasSubtiledSrc = llvm::any_of(ordered, [](Channel *ch) {
              return ch->getSrcOp() &&
                     ch->getSrcOp()
                             ->getParentOfType<ttng::SubtiledRegionOp>() !=
                         nullptr;
            });
            bool hasSubtiledDst = llvm::any_of(ordered, [](Channel *ch) {
              return ch->getDstOp() &&
                     ch->getDstOp()
                             ->getParentOfType<ttng::SubtiledRegionOp>() !=
                         nullptr;
            });
            if (!hasSubtiledSrc && !hasSubtiledDst) {
              for (size_t i = 1; i < ordered.size(); i++) {
                auto *prevConsumer = ordered[i - 1]->getDstOp();
                auto *curConsumer = ordered[i]->getDstOp();
                if (prevConsumer->getBlock() == curConsumer->getBlock() &&
                    !appearsBefore(prevConsumer, curConsumer)) {
                  curConsumer->emitError(
                      "N-buffer reuse group: producer and consumer orderings "
                      "are "
                      "inconsistent. Producer order has channel " +
                      Twine(ordered[i - 1]->uniqID) + " before channel " +
                      Twine(ordered[i]->uniqID) +
                      ", but consumer order is reversed. This would cause a "
                      "deadlock in the intra-iteration reuse dependency "
                      "chain.");
                  return failure();
                }
              }
              // Find masterChannel's position in the ordered list.
              for (size_t i = 1; i < ordered.size(); i++) {
                if (ordered[i] == masterChannel) {
                  auto *earlyChannel = ordered[i - 1];
                  if (needExplicitReuseWait(earlyChannel, masterChannel)) {
                    auto *earlyProducer = earlyChannel->getSrcOp();
                    if (earlyProducer->getBlock() == headProducer->getBlock() &&
                        appearsBefore(earlyProducer, headProducer)) {
                      auto *lateConsumer = masterChannel->getDstOp();
                      if (lateConsumer->getBlock() ==
                          earlyProducer->getBlock()) {
                        producerAcquireForChannelLoop = earlyProducer;
                      }
                    }
                    earlyChannelForReuseSync = earlyChannel;
                  }
                  break;
                }
              }
              // Wrap-around dependency: the first channel in program order
              // must wait for the last channel's consumer from the previous
              // iteration. Without this, the first channel's producer can
              // overwrite the shared SMEM buffer while the last channel's
              // TMA is still reading from the previous iteration.
              if (ordered[0] == masterChannel) {
                wrapAroundChannelsForReuseSync.push_back(ordered.back());
              }
            } // end if (!hasSubtiledSrc && !hasSubtiledDst)
          } // end if (cross-partition A5) / else if (allSameBlock A3)
        } // end else if (allSingleCopy)
      } // end else if (group->channels.size() > 2)
    }
    builder.clearLoopScheduleInfo();
    if (nestedInsertionTarget) {
      // If the producer is nested we need to pull the buffer + index
      // calculation to the lift-up headProducer.
      if (producerInNestedRegion) {
        Operation *idxAnchor = nestedInsertionTarget;
        // Inside->outside subtiled channel: the producer lives in a
        // ttng.subtiled_region, but this sibling's flat consumer may be
        // scheduled BEFORE that region (the addmm bias straddle). The outer
        // bufferIdx/phase is a pure function of the loop-carried accumCnt
        // (which dominates the whole loop body), so materializing it at the
        // earliest endpoint changes only the def location, not the value.
        // Anchor before the flat consumer when it precedes the region so the
        // def dominates its consumer_wait/release.
        if (getEnclosingSubtiledRegionTile(headProducer) &&
            !getEnclosingSubtiledRegionTile(headConsumer)) {
          Operation *flatConsumerAnchor =
              getSameLevelOp(headProducer, headConsumer);
          if (flatConsumerAnchor &&
              flatConsumerAnchor->getBlock() ==
                  nestedInsertionTarget->getBlock() &&
              appearsBefore(flatConsumerAnchor, nestedInsertionTarget))
            idxAnchor = flatConsumerAnchor;
        }
        builder.setInsertionPoint(idxAnchor);
      } else {
        assert(consumerInNestedRegion);
        builder.setInsertionPoint(tmaHeadProducer);
      }
      LLVM_DEBUG({
        LDBG("call getBufferIdxAndPhase3 ");
        nestedInsertionTarget->dump();
      });
      getBufferIdxAndPhase(builder, nestedInsertionTarget,
                           kv.second.front()->getNumBuffers(),
                           regionsWithChannels, bufferIdx, phase, config,
                           reuseGrp, masterChannel);
    } else if (headProducer->getParentOfType<scf::ForOp>() ||
               headProducer->getParentOfType<scf::WhileOp>()) {
      // headProducer can be local_store but bufferIdx will be used
      // by tmaLoad as well. A producer directly in a persistent scf.while
      // after region (e.g. the dynamic-persistent tile-id broadcast slot)
      // also needs the accumCnt-derived buffer index/phase so the mbarrier
      // parity toggles across persistent iterations; getBufferIdxAndPhase ->
      // getAccumCount resolves the counter from the while's after-region args.
      if (producerAcquireForChannelLoop) {
        builder.setInsertionPoint(producerAcquireForChannelLoop);
      } else {
        builder.setInsertionPoint(tmaHeadProducer);
      }
      LLVM_DEBUG({
        LDBG("call getBufferIdxAndPhase2 ");
        headProducer->dump();
      });
      getBufferIdxAndPhase(builder, headProducer,
                           kv.second.front()->getNumBuffers(),
                           regionsWithChannels, bufferIdx, phase, config,
                           reuseGrp, masterChannel);
    } else if (reuseGrp >= 0) {
      // Producer is outside any loop but shares one barrier array with the
      // other members of its reuse group (buffer.copy > 1 -- see
      // channelInReuseGroup). There is no iteration to count, so accumCnt is 0,
      // but the members must still land on distinct slots; getStaggeredAccumCnt
      // supplies the member's group position.
      builder.setInsertionPoint(tmaHeadProducer);
      getBufferIdxAndPhase(builder, headProducer,
                           kv.second.front()->getNumBuffers(),
                           regionsWithChannels, bufferIdx, phase, config,
                           reuseGrp, masterChannel);
    } else {
      // Producer is truly outside any loop, create phase and bufferIdx here.
      bufferIdx = builder.createWithAsyncTaskIds<arith::ConstantIntOp>(
          headProducer->getLoc(), 0, 32);
      phase = builder.createWithAsyncTaskIds<arith::ConstantIntOp>(
          headProducer->getLoc(), 0, 1);
    }

    // For SMEM channels whose producer/consumer ops live inside a
    // SubtiledRegionOp, EVERY SMEM-rotation value (the staging-buffer slot and
    // the shared barrier's bufferIdx/phase) is computed INSIDE the tile body
    // from the op's builtin tileIdx block arg, with accumCnt and the
    // representative multibuffer alloc threaded in as shared args. lowering
    // replaces tileIdx with `arith.constant t` per tile, so producer-tile-t and
    // consumer-tile-t independently agree on
    //   slot = (accumCnt + t) % numBuffers   (accumCnt advances by
    //   numTiles/iter)
    // by construction -- no operand matching, which is what made the prior
    // threaded-count approach permute the producer/consumer mapping and corrupt
    // data. columnOffset (global TMA N-coord) and the data leaf stay per-tile
    // operands. Computed once per SubtiledRegionOp (producer and consumer are
    // distinct ops); the body's SMEM-store dest / TMA-copy source is rewired to
    // the in-body view here, and the now-dead per-tile buffer positions are
    // removed after all barriers are emitted (see cleanup below).
    struct SubtiledSlot {
      Value bufferIdx;
      Value phase;
      bool valid = false;
    };
    DenseMap<Operation *, SubtiledSlot> subtiledSlotCache;
    SmallVector<ttng::SubtiledRegionOp> subtiledRegionsTouched;
    auto getOrComputeSubtiledSlot =
        [&](ttng::SubtiledRegionOp sub) -> SubtiledSlot {
      Operation *key = sub.getOperation();
      auto cached = subtiledSlotCache.find(key);
      if (cached != subtiledSlotCache.end())
        return cached->second;
      SubtiledSlot slot;
      unsigned numBuffers = kv.second.front()->getNumBuffers();
      Value repAlloc = bufferMap.lookup(masterChannel);
      // Subtiled reuse members take the in-body path regardless of buffer.copy:
      // a collapsed both-endpoints-subtiled channel at numBuffers == 1 still
      // rotates the shared single slot by tile (bufferIdx == 0, phase
      // alternates) -- the OOM-fixing collapse to one physical staging buffer.
      // Non-subtiled single-copy / non-reuse cases fall back to a shared
      // bufferIdx/phase (slot.valid == false).
      if (reuseGrp >= 0 &&
          (numBuffers > 1 || channelIsCollapsedBothSubtiled(masterChannel)) &&
          repAlloc) {
        // accumCnt is created OUTSIDE the region so it dominates `sub`.
        OpBuilderWithAsyncTaskIds idxB(sub.getOperation());
        Value accumCnt = getAccumCount(idxB, sub.getOperation(),
                                       regionsWithChannels, config, reuseGrp);
        BlockArgument accumArg = sub.addSharedArg(accumCnt);
        BlockArgument baseArg = sub.addSharedArg(repAlloc);
        BlockArgument tileIdx = sub.getTileIndexArg();
        assert(tileIdx && "subtiled region missing builtin tile index");
        Block &tileBlock = sub.getTileRegion().front();
        OpBuilderWithAsyncTaskIds b(sub.getOperation());
        b.setInsertionPointToStart(&tileBlock);
        b.setAsyncTaskIdsFromOp(sub.getOperation());
        // In-body ops must NOT carry loop.stage/loop.cluster: the region is
        // inlined before scheduleLoops.
        b.clearLoopScheduleInfo();
        Location loc = sub.getLoc();
        Type cntTy = accumArg.getType();
        // Extend the i32 builtin tileIdx to accumCnt's type before flattening.
        Value tileIdxExt;
        if (cntTy.isIndex())
          tileIdxExt =
              b.createWithAsyncTaskIds<arith::IndexCastOp>(loc, cntTy, tileIdx);
        else
          tileIdxExt =
              b.createWithAsyncTaskIds<arith::ExtUIOp>(loc, cntTy, tileIdx);
        // flattened = accumCnt + tileIdx. `accumCnt` already advances by the
        // per-iteration consumption stride (numTiles, applied on the
        // loop-carried reuse-group counter in
        // WSBuffer.cpp::getAccumForReuseGroup), so the flattened stream is
        // `iter*numTiles + tileIdx` -- the same ordering the data slot and the
        // shared barrier must share. The `* numTiles` factor used to live here;
        // moving it onto the counter keeps a single per-channel stride rule and
        // stops it from leaking onto non-subtile counters.
        Value flattened =
            b.createWithAsyncTaskIds<arith::AddIOp>(loc, accumArg, tileIdxExt);
        std::tie(slot.bufferIdx, slot.phase) =
            getBufferIdxAndPhase(b, loc, flattened, numBuffers);
        // Build the staging view from the in-body base (IsolatedFromAbove: must
        // use the block-arg base, never the outer alloc value).
        Value view = createBufferView(b, baseArg, slot.bufferIdx);
        // Rewire the body's SMEM-store dest / TMA-copy source (a per-tile block
        // arg) to the in-body view, leaving its per-tile position dead.
        auto rewireBufferArg = [&](Value bufOperand) {
          auto bArg = dyn_cast<BlockArgument>(bufOperand);
          if (bArg && bArg.getOwner() == &tileBlock &&
              bArg.getArgNumber() < sub.getNumPerTilePositions())
            bArg.replaceAllUsesWith(view);
        };
        for (Operation &op : tileBlock.without_terminator()) {
          if (auto st = dyn_cast<ttg::LocalStoreOp>(&op))
            rewireBufferArg(st.getDst());
          else if (auto cp = dyn_cast<ttng::AsyncTMACopyLocalToGlobalOp>(&op))
            rewireBufferArg(cp.getSrc());
        }
        slot.valid = true;
        subtiledRegionsTouched.push_back(sub);
      }
      subtiledSlotCache[key] = slot;
      return slot;
    };

    // Inside->outside subtiled producer with DISTINCT per-tile buffers
    // (slot.valid == false -- single-copy siblings, NOT a reuse group): the
    // numTiles siblings share ONE template store that writes a per-tile buffer
    // position, but each tile's write must handshake ONLY its own sibling's
    // barrier. Thread the numTiles sibling tokens as ONE per-tile arg (ordered
    // by the store's per-tile buffer position, so token[t] matches the buffer
    // tile t writes) and emit a single acquire/commit referencing it, so
    // replication maps tile t -> sibling t's barrier. Using addSharedArg here
    // instead makes every replicated tile arrive on every sibling's barrier
    // (over-commit -> deadlock). Returns null (caller falls back to the shared
    // path) when the topology doesn't match. Cached per region (see
    // perTileProducerTokenCache declared above the loop, so it persists across
    // sibling iterations) so the acquire and commit reuse the one position.
    auto getOrComputePerTileProducerToken =
        [&](ttng::SubtiledRegionOp sub) -> BlockArgument {
      Operation *key = sub.getOperation();
      auto cached = perTileProducerTokenCache.find(key);
      if (cached != perTileProducerTokenCache.end())
        return cached->second;
      BlockArgument nullArg;
      unsigned nTiles = sub.getNumTiles();
      // The shared template store's dest is a per-tile buffer block arg; its
      // operands give the sibling buffer for each tile, in tile order.
      auto storeOp = dyn_cast<ttg::LocalStoreOp>(masterChannel->getSrcOp());
      if (!storeOp)
        return nullArg;
      auto storeDst = dyn_cast<BlockArgument>(storeOp.getDst());
      if (!storeDst || storeDst.getOwner() != &sub.getTileRegion().front() ||
          storeDst.getArgNumber() >= sub.getNumPerTilePositions())
        return nullArg;
      unsigned pos = storeDst.getArgNumber();
      auto allocOf = [](Value v) -> Operation * {
        Operation *d = v.getDefiningOp();
        while (auto idx = dyn_cast_or_null<ttg::MemDescIndexOp>(d))
          d = idx.getSrc().getDefiningOp();
        return d;
      };
      // For each sibling (channel sharing this template store), match its
      // buffer alloc to the store's per-tile buffer operand to find its tile
      // index, then place its token at that tile slot.
      SmallVector<Value> perTileTokens(nTiles, Value());
      for (auto &kv2 : orderedChannelsGroupedByConsumers) {
        Channel *sib = kv2.first;
        if (sib->getSrcOp() != masterChannel->getSrcOp())
          continue;
        auto tokIt = tokenMap.find(kv2.second.front());
        if (tokIt == tokenMap.end() || sib->relation.second.empty())
          continue;
        // tokens is keyed by consumer task id; take this sibling's own token.
        Value sibToken =
            tokIt->second.tokens.lookup(sib->relation.second.front());
        if (!sibToken)
          continue;
        Value sibAllocVal = bufferMap.lookup(sib);
        if (!sibAllocVal)
          continue;
        Operation *sibAlloc = sibAllocVal.getDefiningOp();
        for (unsigned t = 0; t < nTiles; ++t) {
          Value opnd = sub.getPerTileArgs()[pos * nTiles + t];
          if (allocOf(opnd) == sibAlloc) {
            perTileTokens[t] = sibToken;
            break;
          }
        }
      }
      for (Value v : perTileTokens)
        if (!v)
          return nullArg;
      BlockArgument arg = sub.addPerTilePosition(perTileTokens);
      perTileProducerTokenCache[key] = arg;
      return arg;
    };

    // Lower TMA loads and MMAv5 ops first before inserting synchronization
    // primitives to avoid displacement.

    LLVM_DEBUG({
      LDBG("SrcOp of master Channel " << masterChannel->uniqID << " ");
      masterChannel->getSrcOp()->dump();
      LDBG("DstOp of master Channel ");
      masterChannel->getDstOp()->dump();
      LDBG("headProducer ");
      headProducer->dump();
      LDBG("tailProducer ");
      tailProducer->dump();
      LDBG("headConsumer ");
      headConsumer->dump();
      LDBG("tailConsumer ");
      tailConsumer->dump();
    });

    builder.setAsynTaskIdsFromArray(masterChannel->relation.first);

    if (commChannel.producerBarrier) {
      // If we are using producer barrier, it is either TMA or MMAv5. Handle
      // MMAv5 here; TMA will be handled later.
      auto mmaOp = dyn_cast<ttng::MMAv5OpInterface>(headProducer);
      if (mmaOp) {
        // Add one barrier to the MMA for producer_commit, also insert
        // WaitBarrier (consumer_wait) at headConsumer to wait till the MMA is
        // done so we can start using the output (D operand).
        LLVM_DEBUG({
          LDBG("channel has MMAv5 op as producer " << masterChannel->uniqID
                                                   << " ");
        });
        // If we have a nested target we cannot use the barrier in the
        // MMAv5 op directly and instead need a tcgen05.commit.
        bool addCompletionBarrier = nestedInsertionTarget == nullptr;
        if (!addCompletionBarrier) {
          builder.setInsertionPointAfter(nestedInsertionTarget);
          builder.setLoopScheduleInfoFromOp(nestedInsertionTarget);
          builder.setAsyncTaskIdsFromOp(mmaOp.getOperation());
          // Only attempt the barrier-sync replacement when there are
          // multiple MMAs in the loop (data-partitioned case). With a
          // single MMA the global tcgen05_commit is equivalent and simpler.
          auto parentLoop =
              nestedInsertionTarget->getParentOfType<scf::ForOp>();
          unsigned mmaCount = 0;
          if (parentLoop) {
            parentLoop->walk([&](Operation *op) {
              if (isa<ttng::MMAv5OpInterface>(op))
                ++mmaCount;
            });
          }
          auto abIt = mmaAbChannelMap.find(mmaOp.getOperation());
          bool replaced = false;
          bool safeCondition = mmaCount > 1 && abIt != mmaAbChannelMap.end();
          // Disable due to a hang.
          if (false && safeCondition) {
            Channel *abChannel = abIt->second;
            auto tokenIt = tokenMap.find(abChannel);
            assert(tokenIt != tokenMap.end());
            auto &abCommChannel = tokenIt->second;
            // Get the consumer barrier allocation for this MMA's task.
            SmallVector<AsyncTaskId> mmaTaskIds =
                getAsyncTaskIds(mmaOp.getOperation());
            assert(mmaTaskIds.size() == 1);
            auto barrierIt = abCommChannel.consumerBarriers.find(mmaTaskIds[0]);
            if (barrierIt != abCommChannel.consumerBarriers.end()) {
              int abReuseGrp = channelInReuseGroup(abChannel, config);
              replaced = replaceCommitWithBarrierSync(
                  builder, mmaOp, *commChannel.producerBarrier, reuseGrp,
                  barrierIt->second, abChannel->getNumBuffers(), abReuseGrp,
                  regionsWithChannels, config);
            }
          }
          if (!replaced) {
            auto indexedBarrier = getBarrierForPipelineStage(
                builder, *commChannel.producerBarrier, bufferIdx);
            builder.createWithAsyncTaskIds<ttng::TCGen5CommitOp>(
                mmaOp->getLoc(), indexedBarrier, /*pred=*/Value(),
                /*descs=*/ValueRange{});
            // Clear loop schedule info after commit creation so subsequent
            // ops don't inherit stale scheduling metadata from the commit.
            // Note: intentionally inside if(!replaced) — when replaced=true,
            // the commit was handled by the reuse-group path which manages
            // its own schedule info. (From D97387127.)
            builder.clearLoopScheduleInfo();
          }
        }
        // Still call desyncMMAv5Op to handle the consumer.
        auto waitConstraints =
            WSBarrierAttr::forDstTaskAndDirection(
                funcOp.getContext(), masterChannel->relation.first,
                WSBarrierAttr::kDirectionForward)
                .withGuardedBufferIds(
                    funcOp.getContext(),
                    getGuardedBufferIds(masterChannel, tokenMap, bufferMap))
                .build(funcOp.getContext());
        // Move the completion barrier to the last MMA of a fused producer
        // range. Only the fused-MMA shape this was designed for qualifies:
        // both endpoints must be MMAv5 ops of this master channel, so they
        // commit on the same *commChannel.producerBarrier, and they must sit
        // in one block so "last in the range" is a well-defined position.
        Operation *completionMmaOverride = nullptr;
        if (addCompletionBarrier && tailProducer != headProducer &&
            isa<ttng::MMAv5OpInterface>(headProducer) &&
            isa<ttng::MMAv5OpInterface>(tailProducer)) {
          assert(tailProducer->getBlock() == headProducer->getBlock() &&
                 "fused MMA completion override expects both producers in one "
                 "block");
          completionMmaOverride = tailProducer;
        }
        desyncMMAv5Op(builder, mmaOp, *commChannel.producerBarrier, bufferIdx,
                      phase, headConsumer, false, addCompletionBarrier,
                      waitConstraints, /*releaseOnLastIterOnly=*/false,
                      completionMmaOverride);
      }
    }
    // Channel can have multiple consumers.
    for (auto &consumerTaskId : masterChannel->relation.second) {
      // Set up consumer release and producer acquire for channel where consumer
      // is MMAv5.
      if (commChannel.consumerBarriers.contains(consumerTaskId)) {
        // filter with consumerTaskId
        DenseSet<Operation *> filteredOps;
        for (auto *tCon : actualConsumerOps) {
          SmallVector<AsyncTaskId> asyncTasks = getAsyncTaskIds(tCon);

          // Handle operations that belong to multiple tasks (e.g., boundary
          // ops) Only include if this consumer belongs to the task we're
          // processing
          if (asyncTasks.empty()) {
            LLVM_DEBUG({
              LDBG("Skipping operation with no async tasks");
              tCon->dump();
            });
            continue;
          }

          if (std::find(asyncTasks.begin(), asyncTasks.end(), consumerTaskId) !=
              asyncTasks.end()) {
            filteredOps.insert(tCon);
            // XXX: Op can have multiple async tasks
          }
        }
        // Get the last MMAv5 op.
        auto *lastConsumer = getLastOpInBlock(filteredOps);
        auto mmaOp = dyn_cast<ttng::MMAv5OpInterface>(lastConsumer);
        if (!mmaOp)
          continue;
        // Assume a single task for mmaOp.
        SmallVector<AsyncTaskId> asyncTasksMma =
            getAsyncTaskIds(mmaOp.getOperation());
        assert(asyncTasksMma.size() == 1 && asyncTasksMma[0] == consumerTaskId);
        LLVM_DEBUG({
          LDBG("unique actual consumer is MMAv5 op " << masterChannel->uniqID
                                                     << " ");
          mmaOp->dump();
        });
        auto iter = commChannel.consumerBarriers.find(consumerTaskId);
        Value consumerBarrier = iter->second;
        // Record the A/B channel for this MMA so that D-channel processing
        // can look up the correct barrier and reuse group index.
        if (!mmaAbChannelMap.count(mmaOp.getOperation())) {
          mmaAbChannelMap[mmaOp.getOperation()] = masterChannel;
        }
        // Use consumerBarrier as the MMAv5 inline barrier.
        // Correctly set the insertion point for producerAcquire when there is a
        // TMA/MMAv5 channel.
        Operation *producerAcquirePoint = headProducer;
        if (findTMAProducer(masterChannel))
          producerAcquirePoint = tmaHeadProducer;
        if (producerAcquireForChannelLoop) {
          LLVM_DEBUG({
            LDBG("move producer acquire for inline barrier "
                 << masterChannel->uniqID << " ");
            producerAcquireForChannelLoop->dump();
          });
          producerAcquirePoint = producerAcquireForChannelLoop;
        }
        bool addCompletionBarrier = nestedInsertionTarget == nullptr;
        // An outer-produced operand can be consumed by multiple sequential
        // inner loops (for example HSTU's masked loop followed by an optional
        // unmasked loop). An inline EMPTY completion on the last loop's MMA is
        // insufficient: when that loop has zero iterations, no completion is
        // emitted and the next persistent tile deadlocks acquiring the input.
        // Commit once after the last sibling loop instead. The commit follows
        // all MMAs from every nonempty sibling and still arrives when all of
        // them are empty, matching the one-load/one-release outer cadence.
        SmallVector<scf::ForOp> siblingConsumerLoops;
        if (addCompletionBarrier) {
          Operation *siblingParent = nullptr;
          bool areSiblings = true;
          for (Operation *consumer : filteredOps) {
            auto loop = consumer->getParentOfType<scf::ForOp>();
            if (!loop) {
              areSiblings = false;
              break;
            }
            if (!siblingParent)
              siblingParent = loop->getParentOp();
            else if (loop->getParentOp() != siblingParent) {
              areSiblings = false;
              break;
            }
            if (!llvm::is_contained(siblingConsumerLoops, loop))
              siblingConsumerLoops.push_back(loop);
          }
          if (!areSiblings)
            siblingConsumerLoops.clear();
        }
        if (siblingConsumerLoops.size() > 1) {
          llvm::sort(siblingConsumerLoops, [](scf::ForOp lhs, scf::ForOp rhs) {
            return lhs->isBeforeInBlock(rhs);
          });
          Operation *prodLoop = headProducer->getParentOp();
          while (prodLoop && !isa<scf::ForOp, scf::WhileOp>(prodLoop))
            prodLoop = prodLoop->getParentOp();
          bool producerLoopEnclosesConsumers = false;
          for (Operation *anc = siblingConsumerLoops.front()->getParentOp();
               anc && !isa<triton::FuncOp>(anc); anc = anc->getParentOp()) {
            if (anc == prodLoop) {
              producerLoopEnclosesConsumers = true;
              break;
            }
          }
          if (producerLoopEnclosesConsumers) {
            nestedInsertionTarget = siblingConsumerLoops.back();
            addCompletionBarrier = false;
            LDBG("outer-produced channel "
                 << masterChannel->uniqID << " spans "
                 << siblingConsumerLoops.size()
                 << " sibling MMA loops; commit after the final loop");
          }
        }
        if (!addCompletionBarrier) {
          // We need to place the commit after the for loop.
          builder.setInsertionPointAfter(nestedInsertionTarget);
          builder.setLoopScheduleInfoFromOp(nestedInsertionTarget);
          builder.setAsyncTaskIdsFromOp(mmaOp.getOperation());
          auto indexedConsumerBarrier =
              getBarrierForPipelineStage(builder, consumerBarrier, bufferIdx);
          builder.createWithAsyncTaskIds<ttng::TCGen5CommitOp>(
              mmaOp->getLoc(), indexedConsumerBarrier, /*pred=*/Value(),
              /*descs=*/ValueRange{});
          builder.clearLoopScheduleInfo();
        }

        // For operand D TMEM channels where the producer is a TMEMStoreOp
        // (e.g., reduction partition zeroing dk/dv), we must not use the
        // MMAv5 inline barrier (consumerBarrier) as the producer_acquire
        // for the TMEMStoreOp. That barrier fires when the MMA commits
        // (tc_gen5_commit), but the TMEMStoreOp must wait until the
        // sibling channel's consumer (tmem_load in the computation
        // partition) finishes reading the TMEM. Otherwise, the
        // TMEMStoreOp races with the tmem_load, corrupting the result.
        //
        // When a guard channel (isSameIterGuard) exists for this TMEM
        // alloc, the tmem_load → tmem_store dependency is handled by
        // the guard channel's token through the normal insertAsyncComm
        // flow. Skip desyncMMAv5Op (which would insert a wrong
        // WaitBarrierOp before the tmem_store) and only add the MMA's
        // completion barrier.
        bool hasGuardChannel = false;
        ttng::TmemAllocChannel *foundGuardCh = nullptr;
        if (masterChannel->channelKind == DataChannelKind::TMEMAlloc &&
            isa<ttng::TMEMStoreOp>(headProducer)) {
          auto *tmemAllocCh =
              static_cast<ttng::TmemAllocChannel *>(masterChannel);
          if (tmemAllocCh->isOperandD) {
            for (auto *sibCh : orderedChannels) {
              if (sibCh == masterChannel ||
                  sibCh->channelKind != DataChannelKind::TMEMAlloc)
                continue;
              auto *guardCh = static_cast<ttng::TmemAllocChannel *>(sibCh);
              if (guardCh->isSameIterGuard &&
                  guardCh->getAllocOp() == masterChannel->getAllocOp()) {
                hasGuardChannel = true;
                foundGuardCh = guardCh;
                LLVM_DEBUG({
                  LDBG("operand D: guard channel "
                       << guardCh->uniqID << " protects tmem_store channel "
                       << masterChannel->uniqID << ", skipping desyncMMAv5Op");
                });
                break;
              }
            }
          }
        }

        // A TMEM store that publishes an MMA operand does not need its own
        // loop-carried empty wait when an overlapping, whole-allocation MMA
        // overwrite already orders the reuse cycle.  FA fwd's QK/P alias is
        // the canonical shape:
        //
        //   gemm task:    QK MMA(i) ... PV MMA(i)
        //   softmax task: QK load(i) ... P store(i)
        //
        // The two operations in each row are in one task, and the QK-full
        // channel orders the rows.  Consequently PV MMA(i) -> QK MMA(i+1) ->
        // QK load(i+1) -> P store(i+1) already protects P from overwrite.
        // Adding another producer-acquire before P store is redundant and can
        // wait on a stale phase when the logical QK and P channels have been
        // folded onto the same physical TMEM allocation.
        //
        // Keep this narrowly structural: require an overlapping reuse-group
        // owner that freshly overwrites the whole slot, both same-task program
        // order edges, all four endpoints in the same loop, and schedule
        // positions that preserve QK-load -> P-store within an iteration and
        // PV-MMA -> next-iteration-QK-MMA after software-pipeline expansion.
        // Accumulator read-modify-write cycles do not satisfy these conditions
        // and retain their producer-acquire.
        //
        // Cross-pass dependency worth stating, because nothing here enforces
        // it: the QK-load -> P-store order proved below must still hold at
        // codegen, and InterleaveTMem sinks every tmem_load greedily toward
        // its consumer. What stops it sinking the QK load past the P store is
        // that `replaceBufferReuse` rewrites the packed channel's uses into a
        // slice/reinterpret of the representative's allocation, so both reach
        // one root and `tmemMayAlias` reports may-alias. If reuse were ever
        // realized as two independent allocations carrying only
        // `buffer.offset` metadata, that alias query would return false, the
        // load could sink past the store, and this proof would be invalid at
        // the point it matters. `reuse_group_2buffer_fwd.mlir` pins the
        // surviving order after InterleaveTMem for exactly this reason.
        // `!hasGuardChannel` is part of the predicate, not just of the use
        // below: a guard channel supplies the tmem_load -> tmem_store
        // dependency through its own token, takes a different emission path
        // entirely, and never consults this result. Folding it in keeps the
        // two mechanisms explicitly exclusive and skips the sibling scan when
        // it could not matter.
        bool orderedByWholeTmemOverwrite = false;
        if (!hasGuardChannel && addCompletionBarrier &&
            !producerAcquireForChannelLoop && !backwardChannelForLoop &&
            reuseGrp2 >= 0 && isa<ttng::TMEMStoreOp>(headProducer)) {
          auto *group = config->getGroup(reuseGrp2);
          auto masterRange = getTmemColumnRange(masterChannel);
          auto producerLoop = headProducer->getParentOfType<scf::ForOp>();
          for (Channel *sibling : group->channels) {
            if (sibling == masterChannel || sibling->defunct ||
                !isWholeAllocationOverwriteReuseOwner(sibling))
              continue;
            if (!tmemColumnRangesOverlap(masterRange,
                                         getTmemColumnRange(sibling)))
              continue;
            auto ownerMma =
                dyn_cast<ttng::MMAv5OpInterface>(sibling->getSrcOp());
            Operation *ownerLoad = sibling->getDstOp();
            if (!ownerMma || !isa<ttng::TMEMLoadOp>(ownerLoad) ||
                ownerMma.getOperation() == mmaOp.getOperation())
              continue;
            if (!producerLoop ||
                ownerLoad->getParentOfType<scf::ForOp>() != producerLoop ||
                ownerMma->getParentOfType<scf::ForOp>() != producerLoop ||
                mmaOp->getParentOfType<scf::ForOp>() != producerLoop)
              continue;
            if (ownerMma->getBlock() != mmaOp->getBlock() ||
                ownerLoad->getBlock() != headProducer->getBlock() ||
                !withSameTask(ownerMma.getOperation(), mmaOp.getOperation()) ||
                !withSameTask(ownerLoad, headProducer) ||
                !appearsBefore(ownerMma.getOperation(), mmaOp.getOperation()) ||
                !appearsBefore(ownerLoad, headProducer))
              continue;
            if (!orderedByPipelineSchedule(ownerLoad, headProducer,
                                           /*logicalIterDistance=*/0) ||
                !orderedByPipelineSchedule(mmaOp.getOperation(),
                                           ownerMma.getOperation(),
                                           /*logicalIterDistance=*/1))
              continue;
            // The cycle's middle edge, ownerMma(i) -> ownerLoad(i), is the
            // sibling's own forward channel rather than anything proved here.
            // Two things make it safe to lean on, and both are checked rather
            // than assumed.
            //
            // It cannot be elided by this transform: the gate above requires a
            // TMEMStoreOp producer and the sibling's producer is an MMA, so a
            // sibling can never reach this code as a master. Assert it so a
            // future widening of the gate cannot silently delete the edge this
            // proof stands on.
            assert(!isa<ttng::TMEMStoreOp>(sibling->getSrcOp()) &&
                   "sibling forward edge must not be elidable by this "
                   "transform");
            // And when producer and consumer share a task there is no channel
            // barrier, only program order -- which orders them just as well,
            // but only in that direction. A same-task pair in the reverse
            // source order proves nothing, so reject it. Cross-task siblings
            // (the FA shape: QK MMA in the gemm task, QK load in softmax) are
            // ordered by the channel's own full barrier.
            if (withSameTask(ownerMma.getOperation(), ownerLoad) &&
                !appearsBefore(ownerMma.getOperation(), ownerLoad))
              continue;
            orderedByWholeTmemOverwrite = true;
            LLVM_DEBUG({
              LDBG("operand publication channel " << masterChannel->uniqID
                                                  << " is ordered by whole "
                                                     "TMEM overwrite channel "
                                                  << sibling->uniqID
                                                  << "; skip redundant "
                                                     "producer-acquire");
            });
            break;
          }
        }

        if (hasGuardChannel) {
          // The guard channel provides the tmem_load → tmem_store
          // dependency. Create a token-based synchronization:
          //   ProducerAcquire (before tmem_store) waits for
          //   ConsumerRelease (after tmem_load) to ensure the
          //   tmem_load finishes reading before the next iteration's
          //   tmem_store overwrites the buffer.
          OpBuilder tokenBuilder(funcOp);
          tokenBuilder.setInsertionPointToStart(&(funcOp.getBody().front()));
          Value guardToken = ttnvws::CreateTokenOp::create(
              tokenBuilder, funcOp.getLoc(), masterChannel->getNumBuffers(),
              ttnvws::TokenLoadType::TmemLoadOp);

          // Insert ProducerAcquireOp before the tmem_store.
          builder.setAsynTaskIdsFromArray(masterChannel->relation.first);
          builder.setInsertionPoint(producerAcquirePoint);
          builder.setLoopScheduleInfoFromOp(producerAcquirePoint);
          builder.createWithAsyncTaskIds<ttnvws::ProducerAcquireOp>(
              headProducer->getLoc(), guardToken, bufferIdx, phase,
              WSBarrierAttr::forDstTask(funcOp.getContext(),
                                        foundGuardCh->relation.first)
                  .withGuardedBufferIds(
                      funcOp.getContext(),
                      getGuardedBufferIds(masterChannel, foundGuardCh, tokenMap,
                                          bufferMap))
                  .build(funcOp.getContext()));

          // Insert ConsumerReleaseOp after the guard channel's
          // tmem_load (srcOp).
          auto *guardTmemLoad = foundGuardCh->getSrcOp();
          auto guardConsumerTaskId = foundGuardCh->relation.first;
          auto guardConsumerReleasePoint = consumerReleaseHeuristic(
              foundGuardCh->getDstOp(), guardTmemLoad, guardConsumerTaskId);
          builder.setAsynTaskIdsFromArray(foundGuardCh->relation.first);
          builder.setInsertionPointAfter(guardConsumerReleasePoint);
          builder.setLoopScheduleInfoFromOp(guardConsumerReleasePoint);
          // Compute bufferIdx in the consumer's async-task context so that
          // the defining ops carry the consumer's task IDs and survive
          // partitioning (the producer's bufferIdx carries producer task IDs
          // and would be destroyed in the consumer partition).
          Value guardBufIdx, guardPhase;
          getBufferIdxAndPhase(builder, guardConsumerReleasePoint,
                               masterChannel->getNumBuffers(),
                               regionsWithChannels, guardBufIdx, guardPhase,
                               config, reuseGrp, masterChannel);
          builder.createWithAsyncTaskIds<ttnvws::ConsumerReleaseOp>(
              guardConsumerReleasePoint->getLoc(), guardToken, guardBufIdx,
              WSBarrierAttr::forDstTask(funcOp.getContext(),
                                        masterChannel->relation.first)
                  .withGuardedBufferIds(
                      funcOp.getContext(),
                      getGuardedBufferIds(masterChannel, foundGuardCh, tokenMap,
                                          bufferMap))
                  .build(funcOp.getContext()));

          LLVM_DEBUG({
            LDBG("operand D race fix: guard channel "
                 << foundGuardCh->uniqID
                 << " token-based sync for tmem_store channel "
                 << masterChannel->uniqID);
          });

          // Add completion barrier to MMA.
          builder.setInsertionPoint(mmaOp.getOperation());
          builder.setAsyncTaskIdsFromOp(mmaOp.getOperation());
          builder.setLoopScheduleInfoFromOp(mmaOp.getOperation());
          if (addCompletionBarrier) {
            auto barrierForStage =
                getBarrierForPipelineStage(builder, consumerBarrier, bufferIdx);
            auto pred = builder.createWithAsyncTaskIds<arith::ConstantIntOp>(
                mmaOp->getLoc(), true, 1);
            mmaOp.addCompletionBarrier(barrierForStage, pred);
          }
          mmaOp.setIsAsync(true);
        } else {
          auto waitConstraints =
              WSBarrierAttr::forDstTaskAndDirection(
                  funcOp.getContext(), consumerTaskId,
                  WSBarrierAttr::kDirectionBackward)
                  .withGuardedBufferIds(
                      funcOp.getContext(),
                      getGuardedBufferIds(masterChannel, tokenMap, bufferMap))
                  .build(funcOp.getContext());
          // If the channel's producer lives in a loop that strictly encloses
          // the consumer MMA's loop, the buffer is loop-invariant across the
          // inner loop (e.g. HSTU reduce_dq: k/v are TMA-loaded per KV block in
          // the outer loop and read by every inner Q-block MMA on a single
          // copy=1 buffer). Releasing it as a per-iteration MMA completion
          // barrier lets the load overwrite the buffer before the last inner
          // read -> wrong result on the trailing Q-blocks. Predicate the
          // release to the last inner iteration only. FA-style single-loop
          // kernels (producer and consumer share the loop) are unaffected.
          bool releaseOnLastIterOnly = false;
          if (addCompletionBarrier) {
            if (auto mmaLoop = mmaOp->getParentOfType<scf::ForOp>()) {
              Operation *prodLoop = headProducer->getParentOp();
              while (prodLoop && !isa<scf::ForOp, scf::WhileOp>(prodLoop))
                prodLoop = prodLoop->getParentOp();
              if (prodLoop) {
                for (Operation *anc = mmaLoop->getParentOp();
                     anc && !isa<triton::FuncOp>(anc);
                     anc = anc->getParentOp()) {
                  if (anc == prodLoop) {
                    releaseOnLastIterOnly = true;
                    break;
                  }
                }
              }
            }
          }
          Operation *completionMmaOverride = nullptr;
          if (backwardChannelForLoop &&
              backwardChannelForLoop->getSrcOp() != mmaOp.getOperation()) {
            // A forward operand-D channel can end at the first MMA in a
            // same-task serial writer chain while its paired back edge starts
            // at the last MMA.  The shared full/empty barrier must be released
            // only after the last writer commits; attaching it to the first
            // writer lets a correction task race the remaining MMAs.
            completionMmaOverride = backwardChannelForLoop->getSrcOp();
          }
          if (orderedByWholeTmemOverwrite) {
            // Record that this channel's consuming MMA no longer arrives on
            // the group's shared consumerBarrier, so a later reuse-sync
            // pairing that would wait on it is caught instead of hanging.
            elidedCompletionArrival.insert(masterChannel);
            // The whole-overwrite chain already closes the reuse cycle, so
            // this channel needs neither an empty wait before publication nor
            // a matching completion arrival on the consuming MMA. Keep the
            // MMA asynchronous for its remaining channels.
            mmaOp.setIsAsync(true);
          } else {
            desyncMMAv5Op(builder, mmaOp, consumerBarrier, bufferIdx, phase,
                          producerAcquirePoint, true, addCompletionBarrier,
                          waitConstraints, releaseOnLastIterOnly,
                          completionMmaOverride);
          }
        }
      }
    }

    for (const auto &token : commChannel.tokens) {
      // If the producer lives inside a tile body, only the first sibling that
      // shares this (tile region, token) emits the producer-side ops; later
      // siblings skip them (see emittedSubtiledProducerTokens above).
      bool skipSubtiledProducerEmit = false;
      if (auto prodRegion = getEnclosingSubtiledRegionTile(tmaHeadProducer)) {
        skipSubtiledProducerEmit =
            !emittedSubtiledProducerTokens
                 .insert({prodRegion.getOperation(),
                          token.second.getAsOpaquePointer()})
                 .second;
      }
      // Use token for producer acquire and consumer release.
      if (!commChannel.consumerBarriers.count(token.first)) {
        // Insert ProducerAcquireOp before the producer.
        auto producerAcquirePoint =
            getSameLevelOp(headConsumer, tmaHeadProducer);
        auto producerSubtiled =
            getEnclosingSubtiledRegionTile(producerAcquirePoint);
        if (!producerSubtiled)
          producerSubtiled = getEnclosingSubtiledRegionTile(tmaHeadProducer);
        if (producerSubtiled && skipSubtiledProducerEmit) {
          // Producer acquire already emitted by an earlier sibling.
        } else if (producerSubtiled) {
          SubtiledSlot slot = getOrComputeSubtiledSlot(producerSubtiled);
          // Distinct-buffer inside->outside siblings (slot.valid == false) get
          // a PER-TILE token so each replicated tile acquires only its own
          // buffer's barrier; emitted once per region.
          BlockArgument perTileTok;
          if (!slot.valid)
            perTileTok = getOrComputePerTileProducerToken(producerSubtiled);
          auto annotTarget = getEnclosingSubtiledRegionTile(tmaHeadProducer)
                                 ? tmaHeadProducer
                                 : producerAcquirePoint;
          if (perTileTok) {
            if (!emittedSubtiledPerTileProducer.count(
                    producerSubtiled.getOperation())) {
              OpBuilderWithAsyncTaskIds tileBuilder(annotTarget);
              tileBuilder.setInsertionPoint(annotTarget);
              Value tileBufIdx = producerSubtiled.addSharedArg(bufferIdx);
              Value tilePhase = producerSubtiled.addSharedArg(phase);
              tileBuilder.createWithAsyncTaskIds<ttnvws::ProducerAcquireOp>(
                  annotTarget->getLoc(), perTileTok, tileBufIdx, tilePhase,
                  WSBarrierAttr::forDstTask(funcOp.getContext(), token.first)
                      .withGuardedBufferIds(funcOp.getContext(),
                                            getGuardedBufferIds(masterChannel,
                                                                tokenMap,
                                                                bufferMap))
                      .build(funcOp.getContext()));
              LDBG("create inline per-tile ProducerAcquire in SubtiledRegionOp "
                   << masterChannel->uniqID << " ");
            }
          } else {
            auto tileToken = producerSubtiled.addSharedArg(token.second);
            OpBuilderWithAsyncTaskIds tileBuilder(annotTarget);
            tileBuilder.setInsertionPoint(annotTarget);
            Value tileBufIdx, tilePhase;
            if (slot.valid) {
              tileBufIdx = slot.bufferIdx;
              tilePhase = slot.phase;
            } else {
              tileBufIdx = producerSubtiled.addSharedArg(bufferIdx);
              tilePhase = producerSubtiled.addSharedArg(phase);
            }
            tileBuilder.createWithAsyncTaskIds<ttnvws::ProducerAcquireOp>(
                annotTarget->getLoc(), tileToken, tileBufIdx, tilePhase,
                WSBarrierAttr::forDstTask(funcOp.getContext(), token.first)
                    .withGuardedBufferIds(
                        funcOp.getContext(),
                        getGuardedBufferIds(masterChannel, tokenMap, bufferMap))
                    .build(funcOp.getContext()));
            LDBG("create inline ProducerAcquire in SubtiledRegionOp "
                 << masterChannel->uniqID << " ");
          }
        } else {
          builder.setAsynTaskIdsFromArray(masterChannel->relation.first);
          if (producerAcquireForChannelLoop) {
            builder.setInsertionPoint(producerAcquireForChannelLoop);
            builder.setLoopScheduleInfoFromOp(producerAcquireForChannelLoop);
          } else {
            builder.setInsertionPoint(producerAcquirePoint);
            builder.setLoopScheduleInfoFromOp(producerAcquirePoint);
          }
          auto acquireOp =
              builder.createWithAsyncTaskIds<ttnvws::ProducerAcquireOp>(
                  headProducer->getLoc(), token.second, bufferIdx, phase,
                  WSBarrierAttr::forDstTask(funcOp.getContext(), token.first)
                      .withGuardedBufferIds(funcOp.getContext(),
                                            getGuardedBufferIds(masterChannel,
                                                                tokenMap,
                                                                bufferMap))
                      .build(funcOp.getContext()));
          LLVM_DEBUG({
            LDBG("Insert ProducerAcquireOp " << masterChannel->uniqID << " ");
            producerAcquirePoint->dump();
          });
        }
      }

      // Intra-iteration reuse sync: when two channels share a single-buffered
      // SMEM slot (reuse group with copy=1), the late channel's producer must
      // wait for the early channel's consumer to finish reading from the buffer
      // before overwriting it. Without this, the late store races with the
      // early channel's async TMA read.
      //
      // ProducerAcquireOp lowering XORs the phase before waiting on
      // bufferEmpty. We want WaitBarrier(bufferEmpty, phase) (block while
      // bufferEmpty.phase == phase, unblock when CR flips it to phase^1).
      // Since lowering does phase^1, we pass phase^1 here so the double-XOR
      // yields the correct wait phase.
      if (earlyChannelForReuseSync) {
        auto earlyTokenIt = tokenMap.find(earlyChannelForReuseSync);
        if (earlyTokenIt != tokenMap.end()) {
          for (const auto &earlyToken : earlyTokenIt->second.tokens) {
            builder.setAsynTaskIdsFromArray(masterChannel->relation.first);
            builder.setInsertionPoint(headProducer);
            builder.setLoopScheduleInfoFromOp(headProducer);
            Value one = builder.createWithAsyncTaskIds<arith::ConstantIntOp>(
                headProducer->getLoc(), 1, 1);
            Value phaseFlipped = builder.createWithAsyncTaskIds<arith::XOrIOp>(
                headProducer->getLoc(), phase, one);
            // If the early channel's consumer is a gen5 MMA, it releases the
            // reused buffer on its inline consumerBarrier, not on this token.
            // A token-based producer_acquire would wait on a never-arrived
            // token (deadlock: the dsT_0/buffer-5 {dpT,dq,dsT} FA-bwd reuse
            // group). Emit the write-after-read as a WaitBarrier on that
            // consumerBarrier instead (mirrors desyncTCGen5MMAOp
            // asProducerAcquire): the late writer waits for the gen5 consumer's
            // release of the shared buffer before overwriting it.
            auto cbIt =
                earlyTokenIt->second.consumerBarriers.find(earlyToken.first);
            if (cbIt != earlyTokenIt->second.consumerBarriers.end()) {
              if (elidedCompletionArrival.contains(earlyChannelForReuseSync)) {
                funcOp.emitError(
                    llvm::Twine(
                        "intra-iteration reuse sync would wait on channel ") +
                    llvm::Twine(earlyChannelForReuseSync->uniqID) +
                    "'s consumer barrier, but its completion arrival was "
                    "elided by the whole-TMEM-overwrite proof");
                return failure();
              }
              Value cbar =
                  getBarrierForPipelineStage(builder, cbIt->second, bufferIdx);
              Value phI32 = builder.createWithAsyncTaskIds<arith::ExtUIOp>(
                  headProducer->getLoc(), builder.getI32Type(), phaseFlipped);
              builder.createWithAsyncTaskIds<ttng::WaitBarrierOp>(
                  headProducer->getLoc(), cbar, phI32);
              LLVM_DEBUG({
                LDBG("Insert intra-iteration reuse WaitBarrier (gen5 consumer) "
                     "for late channel "
                     << masterChannel->uniqID << " on early channel "
                     << earlyChannelForReuseSync->uniqID);
              });
              continue;
            }
            auto acquireOp =
                builder.createWithAsyncTaskIds<ttnvws::ProducerAcquireOp>(
                    headProducer->getLoc(), earlyToken.second, bufferIdx,
                    phaseFlipped,
                    WSBarrierAttr::forDstTask(funcOp.getContext(),
                                              earlyToken.first)
                        .withGuardedBufferIds(
                            funcOp.getContext(),
                            getGuardedBufferIds(masterChannel,
                                                earlyChannelForReuseSync,
                                                tokenMap, bufferMap))
                        .build(funcOp.getContext()));
            acquireOp->emitRemark()
                << "reuse barrier: channel " << masterChannel->uniqID
                << " waits on channel " << earlyChannelForReuseSync->uniqID
                << " (intra-iteration)";
            LLVM_DEBUG({
              LDBG("Insert intra-iteration reuse ProducerAcquireOp for late "
                   "channel "
                   << masterChannel->uniqID << " waiting on early channel "
                   << earlyChannelForReuseSync->uniqID);
            });
          }
        }
      }

      // Wrap-around reuse sync for the N>2 same-block chain (epilogue
      // subtiling): the first channel in program order must wait on the last
      // channel's consumer_release from the PREVIOUS iteration before
      // overwriting the shared buffer. Emitted at headProducer with the
      // master's `phase` (not phaseFlipped) so that after lowering's XOR the
      // actual wait is on phase^1 — passes on the first iteration and blocks on
      // subsequent iterations until the previous consumer_release completes.
      if (!wrapAroundChannelsForReuseSync.empty()) {
        // Distinct sibling channels can map to the same physical token. Emit at
        // most one acquire per token.
        DenseSet<Value> emittedReuseTokens;
        for (Channel *wrapCh : wrapAroundChannelsForReuseSync) {
          auto wrapTokenIt = tokenMap.find(wrapCh);
          if (wrapTokenIt == tokenMap.end())
            continue;
          for (const auto &wrapToken : wrapTokenIt->second.tokens) {
            if (!emittedReuseTokens.insert(wrapToken.second).second)
              continue;
            builder.setAsynTaskIdsFromArray(masterChannel->relation.first);
            builder.setInsertionPoint(headProducer);
            builder.setLoopScheduleInfoFromOp(headProducer);
            // gen5 consumer: release is on the consumerBarrier, not the token
            // (see intra-iteration block). Emit the wrap-around WAR as a
            // WaitBarrier on that barrier. Uses `phase` (not phase^1) to match
            // the wrap-around semantics (passes on the first iteration).
            auto wcbIt =
                wrapTokenIt->second.consumerBarriers.find(wrapToken.first);
            if (wcbIt != wrapTokenIt->second.consumerBarriers.end()) {
              if (elidedCompletionArrival.contains(wrapCh)) {
                funcOp.emitError(
                    llvm::Twine(
                        "wrap-around reuse sync would wait on channel ") +
                    llvm::Twine(wrapCh->uniqID) +
                    "'s consumer barrier, but its completion arrival was "
                    "elided by the whole-TMEM-overwrite proof");
                return failure();
              }
              Value cbar =
                  getBarrierForPipelineStage(builder, wcbIt->second, bufferIdx);
              Value phI32 = builder.createWithAsyncTaskIds<arith::ExtUIOp>(
                  headProducer->getLoc(), builder.getI32Type(), phase);
              builder.createWithAsyncTaskIds<ttng::WaitBarrierOp>(
                  headProducer->getLoc(), cbar, phI32);
              continue;
            }
            auto acquireOp =
                builder.createWithAsyncTaskIds<ttnvws::ProducerAcquireOp>(
                    headProducer->getLoc(), wrapToken.second, bufferIdx, phase,
                    WSBarrierAttr::forDstTask(funcOp.getContext(),
                                              wrapToken.first)
                        .withGuardedBufferIds(
                            funcOp.getContext(),
                            getGuardedBufferIds(masterChannel, wrapCh, tokenMap,
                                                bufferMap))
                        .build(funcOp.getContext()));
          }
        }
      }

      if (!commChannel.producerBarrier) {
        // When there is no producer barrier, we will emit both ProducerCommit
        // and ConsumerWait. Otherwise, there is no explicit ProducerCommit,
        // and ConsumerWait will be on the producerBarrier via WaitBarrierOp
        // which is handled else where.
        Operation *producerCommitPoint =
            getSameLevelOp(headConsumer, tailProducer);
        auto commitSubtiled =
            getEnclosingSubtiledRegionTile(producerCommitPoint);
        if (!commitSubtiled)
          commitSubtiled = getEnclosingSubtiledRegionTile(tailProducer);
        if (commitSubtiled && skipSubtiledProducerEmit) {
          // Producer commit already emitted by an earlier sibling.
        } else if (commitSubtiled) {
          SubtiledSlot slot = getOrComputeSubtiledSlot(commitSubtiled);
          // Distinct-buffer inside->outside siblings (slot.valid == false) get
          // a PER-TILE token so each replicated tile commits only its own
          // buffer's barrier; emitted once per region (marks the region done so
          // later siblings skip producer emission).
          BlockArgument perTileTok;
          if (!slot.valid)
            perTileTok = getOrComputePerTileProducerToken(commitSubtiled);
          auto annotTarget = getEnclosingSubtiledRegionTile(tailProducer)
                                 ? tailProducer
                                 : producerCommitPoint;
          if (perTileTok) {
            if (!emittedSubtiledPerTileProducer.count(
                    commitSubtiled.getOperation())) {
              OpBuilderWithAsyncTaskIds tileBuilder(annotTarget);
              tileBuilder.setInsertionPointAfter(annotTarget);
              Value tileBufIdx = commitSubtiled.addSharedArg(bufferIdx);
              tileBuilder.createWithAsyncTaskIds<ttnvws::ProducerCommitOp>(
                  annotTarget->getLoc(), perTileTok, tileBufIdx,
                  WSBarrierAttr::forDstTask(funcOp.getContext(), token.first)
                      .withGuardedBufferIds(funcOp.getContext(),
                                            getGuardedBufferIds(masterChannel,
                                                                tokenMap,
                                                                bufferMap))
                      .build(funcOp.getContext()));
              emittedSubtiledPerTileProducer.insert(
                  commitSubtiled.getOperation());
              LDBG("create inline per-tile ProducerCommit in SubtiledRegionOp "
                   << masterChannel->uniqID << " ");
            }
          } else {
            auto tileToken = commitSubtiled.addSharedArg(token.second);
            OpBuilderWithAsyncTaskIds tileBuilder(annotTarget);
            tileBuilder.setInsertionPointAfter(annotTarget);
            Value tileBufIdx;
            if (slot.valid) {
              // ProducerCommit only needs the buffer index (it is an arrive).
              tileBufIdx = slot.bufferIdx;
            } else {
              tileBufIdx = commitSubtiled.addSharedArg(bufferIdx);
            }
            tileBuilder.createWithAsyncTaskIds<ttnvws::ProducerCommitOp>(
                annotTarget->getLoc(), tileToken, tileBufIdx,
                WSBarrierAttr::forDstTask(funcOp.getContext(), token.first)
                    .withGuardedBufferIds(
                        funcOp.getContext(),
                        getGuardedBufferIds(masterChannel, tokenMap, bufferMap))
                    .build(funcOp.getContext()));
            LDBG("create inline ProducerCommit in SubtiledRegionOp "
                 << masterChannel->uniqID << " ");
          }
        } else {
          LLVM_DEBUG({
            LDBG("Insert ProducerCommitOp " << masterChannel->uniqID << " ");
            producerCommitPoint->dump();
          });
          // Tag the commit with the producer task, not the consuming MMA's
          // (see partition-scheduler-bugs.md #43).
          builder.setAsynTaskIdsFromArray(masterChannel->relation.first);
          builder.setInsertionPointAfter(producerCommitPoint);
          builder.setLoopScheduleInfoFromOp(producerCommitPoint);
          auto commitOp =
              builder.createWithAsyncTaskIds<ttnvws::ProducerCommitOp>(
                  tailProducer->getLoc(), token.second, bufferIdx,
                  WSBarrierAttr::forDstTask(funcOp.getContext(), token.first)
                      .withGuardedBufferIds(funcOp.getContext(),
                                            getGuardedBufferIds(masterChannel,
                                                                tokenMap,
                                                                bufferMap))
                      .build(funcOp.getContext()));
        }
      }
    }

    // Same-cadence whole-allocation overwrite dependencies. Emit the missing
    // sibling EMPTY acquire at the owner's physical schedule position. For
    // FA-bwd this is dQ(i) EMPTY -> qK(i+1).
    //
    // The owner and sibling occupy adjacent pipeline stages. At the owner's
    // stage, accumCnt is C_t for the first logical iteration and C_t + j in
    // later iterations. The loop-carried MMA useAccumulator flag is false for
    // the first iteration and true thereafter. Select the current count on the
    // first iteration and the preceding count afterwards:
    //
    //   phaseCount = useAccumulator ? accumCnt - 1 : accumCnt
    //
    // Thus ordinary SWP expansion produces C_t in the prologue and
    // C_t + j - 1 in steady state, exactly the sibling phase needed by a wait
    // physically attached to the owner. All generated operations stay at the
    // owner's stage; no mixed placement/operand-stage support is required.
    if (!wholeOverwriteInnerSiblings.empty()) {
      scf::ForOp ownerLoop = headProducer->getParentOfType<scf::ForOp>();
      assert(ownerLoop &&
             "inner whole-overwrite reuse requires an enclosing loop");

      Value useAccumulatorFlag;
      ownerLoop.getBody()->walk([&](ttng::MMAv5OpInterface mma) {
        if (useAccumulatorFlag ||
            mma->getParentOfType<scf::ForOp>() != ownerLoop)
          return;
        Value candidate = mma.useAccumulator();
        auto blockArg = dyn_cast<BlockArgument>(candidate);
        if (!blockArg || blockArg.getOwner() != ownerLoop.getBody() ||
            blockArg.getArgNumber() == 0)
          return;
        unsigned iterArgIdx = blockArg.getArgNumber() - 1;
        auto yield = cast<scf::YieldOp>(ownerLoop.getBody()->getTerminator());
        if (matchPattern(ownerLoop.getInitArgs()[iterArgIdx], m_Zero()) &&
            matchPattern(yield.getOperand(iterArgIdx), m_One()))
          useAccumulatorFlag = candidate;
      });
      assert(useAccumulatorFlag &&
             "expected a loop-carried MMA useAccumulator flag");

      DenseSet<Value> emittedInnerBarriers;
      DenseSet<Value> emittedInnerTokens;
      for (Channel *sib : wholeOverwriteInnerSiblings) {
        auto sibTokenIt = tokenMap.find(sib);
        assert(sibTokenIt != tokenMap.end() &&
               "whole-overwrite sibling must have communication state");
        auto &sibComm = sibTokenIt->second;
        Operation *sibProducer = sib->getSrcOp();
        auto siblingStage =
            sibProducer->getAttrOfType<IntegerAttr>(tt::kLoopStageAttrName);
        auto ownerStage =
            headProducer->getAttrOfType<IntegerAttr>(tt::kLoopStageAttrName);
        assert(siblingStage && ownerStage &&
               "inner whole-overwrite reuse requires a scheduled loop");
        int64_t stageOffset = siblingStage.getInt() - ownerStage.getInt();
        assert(stageOffset == 1 &&
               "stage-local phase reconstruction requires the sibling one "
               "stage after its owner");

        builder.setAsynTaskIdsFromArray(masterChannel->relation.first);
        builder.setInsertionPoint(headProducer);
        builder.setLoopScheduleInfoFromOp(headProducer);
        Value accumCnt =
            getAccumCount(builder, sibProducer, regionsWithChannels, config,
                          /*reuseGroupIdx=*/-1);
        Value one;
        if (accumCnt.getType().isIndex()) {
          one = builder.createWithAsyncTaskIds<arith::ConstantIndexOp>(
              sibProducer->getLoc(), 1);
        } else {
          auto intType = cast<IntegerType>(accumCnt.getType());
          one = builder.createWithAsyncTaskIds<arith::ConstantIntOp>(
              sibProducer->getLoc(), 1, intType.getWidth());
        }
        Value previousAccumCnt = builder.createWithAsyncTaskIds<arith::SubIOp>(
            sibProducer->getLoc(), accumCnt, one);
        Value phaseCount = builder.createWithAsyncTaskIds<arith::SelectOp>(
            sibProducer->getLoc(), useAccumulatorFlag, previousAccumCnt,
            accumCnt);
        auto [sibBufferIdx, ownerPhase] = getBufferIdxAndPhase(
            builder, sibProducer->getLoc(), phaseCount, sib->getNumBuffers());

        for (int consumerTask : sib->relation.second) {
          // A gen5 consumer releases the channel on its consumerBarrier. The
          // producerBarrier is its FULL completion endpoint and does not
          // protect the overwrite.
          auto consumerBarrierIt = sibComm.consumerBarriers.find(consumerTask);
          if (consumerBarrierIt != sibComm.consumerBarriers.end()) {
            Value consumerBarrier = consumerBarrierIt->second;
            if (!emittedInnerBarriers.insert(consumerBarrier).second)
              continue;
            Value barrier = getBarrierForPipelineStage(builder, consumerBarrier,
                                                       sibBufferIdx);
            Value one = builder.createWithAsyncTaskIds<arith::ConstantIntOp>(
                sibProducer->getLoc(), 1, 1);
            Value emptyPhase = builder.createWithAsyncTaskIds<arith::XOrIOp>(
                sibProducer->getLoc(), ownerPhase, one);
            Value phaseI32 = builder.createWithAsyncTaskIds<arith::ExtUIOp>(
                sibProducer->getLoc(), builder.getI32Type(), emptyPhase);
            builder.createWithAsyncTaskIds<ttng::WaitBarrierOp>(
                sibProducer->getLoc(), barrier, phaseI32);
            continue;
          }
          auto tokenIt = sibComm.tokens.find(consumerTask);
          assert(tokenIt != sibComm.tokens.end() &&
                 "whole-overwrite sibling is missing its EMPTY endpoint");
          Value token = tokenIt->second;
          if (!emittedInnerTokens.insert(token).second)
            continue;
          builder.createWithAsyncTaskIds<ttnvws::ProducerAcquireOp>(
              sibProducer->getLoc(), token, sibBufferIdx, ownerPhase,
              WSBarrierAttr::forDstTask(funcOp.getContext(), consumerTask)
                  .withGuardedBufferIds(
                      funcOp.getContext(),
                      getGuardedBufferIds(sib, tokenMap, bufferMap))
                  .build(funcOp.getContext()));
        }
      }
      builder.clearLoopScheduleInfo();
    }

    // Whole-allocation overwrite back-edges. The owner producer repeats in an
    // inner loop, while these packed siblings are read after that loop. We must
    // not wait at the owner with the owner's inner phase; that can deadlock for
    // siblings whose empty barrier flips at the surrounding-loop cadence.
    // Instead, insert the producer_acquire before the repeated overwrite loop
    // using the sibling's own phase. In FA persistent this makes the next
    // tile's first QK MMA wait for the previous tile's epilogue read of
    // m_ij/l_i0.
    if (!wholeOverwriteBackedgeSiblings.empty()) {
      scf::ForOp ownerOverwriteLoop =
          headProducer->getParentOfType<scf::ForOp>();
      if (ownerOverwriteLoop) {
        DenseSet<Value> emittedBackedgeTokens;
        for (Channel *sib : wholeOverwriteBackedgeSiblings) {
          auto sibTokenIt = tokenMap.find(sib);
          if (sibTokenIt == tokenMap.end()) {
            // Defense-in-depth: dropping a required sibling back-edge
            // reintroduces the TMEM aliasing race.
            assert(!masterIsWholeAllocationOverwriteOwner &&
                   "whole-allocation overwrite reuse owner missing backward "
                   "barrier to a packed sibling channel (TMEM aliasing race)");
            continue;
          }
          for (const auto &sibTok : sibTokenIt->second.tokens) {
            if (!emittedBackedgeTokens.insert(sibTok.second).second)
              continue;
            builder.setAsynTaskIdsFromArray(masterChannel->relation.first);
            builder.setInsertionPoint(ownerOverwriteLoop);
            builder.clearLoopScheduleInfo();
            // Compute the sibling's own phase at the loop containing the
            // repeated overwrite. The sibling is single-buffered, so it syncs
            // via the per-channel path (reuseGroupIdx = -1), not the
            // multi-buffer reuse-group accumCnt path.
            Value sibBufferIdx, sibPhase;
            getBufferIdxAndPhase(builder, ownerOverwriteLoop.getOperation(),
                                 sib->getNumBuffers(), regionsWithChannels,
                                 sibBufferIdx, sibPhase, config,
                                 /*reuseGroupIdx=*/-1, sib);
            builder.createWithAsyncTaskIds<ttnvws::ProducerAcquireOp>(
                ownerOverwriteLoop.getLoc(), sibTok.second, sibBufferIdx,
                sibPhase,
                WSBarrierAttr::forDstTask(funcOp.getContext(), sibTok.first)
                    .withGuardedBufferIds(
                        funcOp.getContext(),
                        getGuardedBufferIds(sib, tokenMap, bufferMap))
                    .build(funcOp.getContext()));
          }
        }
      }
    }

    for (const auto &token : commChannel.tokens) {
      builder.setAsynTaskIdsFromArray(token.first);
      // Insert ConsumerWaitOp
      if (!commChannel.producerBarrier) {
        // For channels with multiple consumer task IDs, find the correct
        // headConsumer for this token's task ID. Each consumer partition
        // needs its own wait point.
        int tokenTaskId = token.first;
        auto headConsumerTaskIds = getAsyncTaskIds(headConsumer);
        LDBG("ConsumerWaitOp: tokenTaskId="
             << tokenTaskId << " headConsumer task="
             << (headConsumerTaskIds.empty() ? -1 : headConsumerTaskIds[0]));
        Operation *tokenHeadConsumer = headConsumer;
        for (auto &op : headConsumer->getBlock()->getOperations()) {
          if (consumerOps.count(&op)) {
            auto taskIds = getAsyncTaskIds(&op);
            if (std::find(taskIds.begin(), taskIds.end(), tokenTaskId) !=
                taskIds.end()) {
              tokenHeadConsumer = &op;
              LDBG("  found tokenHeadConsumer for task " << tokenTaskId);
              break;
            }
          }
        }
        auto consumerWaitPoint =
            getSameLevelOp(headProducer, tokenHeadConsumer);
        // If the consumer IS a SubtiledRegionOp, use it directly
        // for annotation with the first tile body op as target.
        auto subtiled = getEnclosingSubtiledRegionTile(consumerWaitPoint);
        if (!subtiled)
          subtiled = getEnclosingSubtiledRegionTile(tokenHeadConsumer);
        if (!subtiled) {
          if (auto sr = dyn_cast<ttng::SubtiledRegionOp>(tokenHeadConsumer))
            subtiled = sr;
        }
        if (subtiled) {
          Operation *insertTarget = tokenHeadConsumer;
          if (isa<ttng::SubtiledRegionOp>(tokenHeadConsumer)) {
            auto &tileBlock = subtiled.getTileRegion().front();
            insertTarget = &tileBlock.front();
          } else if (getEnclosingSubtiledRegionTile(tokenHeadConsumer)) {
            insertTarget = tokenHeadConsumer;
          } else {
            insertTarget = consumerWaitPoint;
          }
          auto tileToken = subtiled.addSharedArg(token.second);
          OpBuilderWithAsyncTaskIds tileBuilder(insertTarget);
          tileBuilder.setInsertionPoint(insertTarget);
          Value tileBufIdx, tilePhase;
          SubtiledSlot slot = getOrComputeSubtiledSlot(subtiled);
          if (slot.valid) {
            tileBufIdx = slot.bufferIdx;
            tilePhase = slot.phase;
          } else {
            tileBufIdx = subtiled.addSharedArg(bufferIdx);
            tilePhase = subtiled.addSharedArg(phase);
          }
          tileBuilder.createWithAsyncTaskIds<ttnvws::ConsumerWaitOp>(
              insertTarget->getLoc(), tileToken, tileBufIdx, tilePhase,
              WSBarrierAttr::forDstTask(funcOp.getContext(),
                                        masterChannel->relation.first)
                  .withGuardedBufferIds(
                      funcOp.getContext(),
                      getGuardedBufferIds(masterChannel, tokenMap, bufferMap))
                  .build(funcOp.getContext()));
          LDBG("create inline ConsumerWait in SubtiledRegionOp "
               << masterChannel->uniqID << " ");
        } else {
          builder.setInsertionPoint(consumerWaitPoint);
          // Use the actual consumer's stage/cluster instead of the prep op's.
          // consumerWaitPoint may be a memdesc_trans at stage 0, but the real
          // consumer (e.g. dQ/dK MMA) may be at stage 1.
          auto *actualCons = getUniqueActualConsumer(consumerWaitPoint);
          builder.setLoopScheduleInfoFromOp(actualCons);
          LDBG("  inserting ConsumerWaitOp for task " << tokenTaskId);
          auto waitOp = builder.createWithAsyncTaskIds<ttnvws::ConsumerWaitOp>(
              tokenHeadConsumer->getLoc(), token.second, bufferIdx, phase,
              WSBarrierAttr::forDstTask(funcOp.getContext(),
                                        masterChannel->relation.first)
                  .withGuardedBufferIds(
                      funcOp.getContext(),
                      getGuardedBufferIds(masterChannel, tokenMap, bufferMap))
                  .build(funcOp.getContext()));
          // Propagate the actual consumer's loop schedule to the
          // phase/bufferIdx value ops. These were computed earlier (by
          // getBufferIdxAndPhase) with no loop.stage/loop.cluster, but they
          // must match the consumer_wait's stage so SWP pipelines them
          // together.
          auto schedInfo = builder.getLoopScheduleInfo();
          for (Value v : {bufferIdx, phase}) {
            SmallVector<Value> worklist = {v};
            DenseSet<Value> visited;
            while (!worklist.empty()) {
              Value cur = worklist.pop_back_val();
              if (!visited.insert(cur).second)
                continue;
              auto *defOp = cur.getDefiningOp();
              if (!defOp || defOp->getBlock() != waitOp->getBlock())
                continue;
              if (!defOp->hasAttr(triton::kLoopStageAttrName)) {
                if (schedInfo.stage)
                  defOp->setAttr(triton::kLoopStageAttrName, schedInfo.stage);
                if (schedInfo.cluster)
                  defOp->setAttr(triton::kLoopClusterAttrName,
                                 schedInfo.cluster);
                for (Value operand : defOp->getOperands())
                  worklist.push_back(operand);
              }
            }
          }
          LDBG("create ConsumerWait " << masterChannel->uniqID << " ");
        }
      }

      // Insert ConsumerReleaseOp, if consumer is not an MMAv5 op. For MMAv5,
      // MMA lowering will handle the ConsumerReleaseOp. A channel can mix MMAv5
      // and non-MMAv5 consumers, so check the barrier per consumer task rather
      // than treating the whole channel as all-MMAv5 or all-token-based.
      if (!commChannel.consumerBarriers.count(token.first)) {
        // Route the release off this token's OWN tail consumer, mirroring the
        // per-token tokenHeadConsumer the ConsumerWait uses. The group-wide
        // `tailConsumer` is the last consumer op regardless of task, which for
        // an inside->outside subtiled channel whose producer region is
        // scheduled AFTER this token's flat consumer (the addmm epilogue
        // "straddle") resolves to the region itself -> the release would be
        // emitted inline in the producer's region (wrong partition) while the
        // wait stays flat, so the flat consumer's barrier is never released and
        // the producer's next-iteration acquire deadlocks. Task-id filtering
        // skips the task-0 region and lands on the flat task-2 consumer.
        Operation *tokenTailConsumer = tailConsumer;
        for (auto &op :
             llvm::reverse(tailConsumer->getBlock()->getOperations())) {
          if (consumerOps.count(&op)) {
            auto taskIds = getAsyncTaskIds(&op);
            if (std::find(taskIds.begin(), taskIds.end(), token.first) !=
                taskIds.end()) {
              tokenTailConsumer = &op;
              break;
            }
          }
        }
        auto consumerReleasePoint = consumerReleaseHeuristic(
            tailProducer, tokenTailConsumer, token.first);
        // Consumers in this task that read the buffer through the generic
        // proxy (e.g. a local_load, reached through any memdesc views, or
        // inside a subtiled region). If the producer refills it with TMA, the
        // release needs a proxy fence.
        auto readsSmemGenerically = [](Operation *op) {
          return op
              ->walk([](Operation *nested) {
                // No tt::hasSharedAccess on 3.8: main's generic-proxy readers.
                return nested->hasTrait<OpTrait::LocalLoadTrait>() ||
                               isa<ttg::AsyncRemoteShmemCopyOp,
                                   ttg::LocalAtomicScatterRMWOp,
                                   ttng::CLCLoadResultOp,
                                   ttng::CLCQueryCancelOp,
                                   tti::ExperimentalLocalGatherOp>(nested)
                           ? WalkResult::interrupt()
                           : WalkResult::advance();
              })
              .wasInterrupted();
        };
        bool readsGenerically = llvm::any_of(consumerOps, [&](Operation *op) {
          return llvm::is_contained(getAsyncTaskIds(op), token.first) &&
                 readsSmemGenerically(op);
        });
        auto subtiled = getEnclosingSubtiledRegionTile(consumerReleasePoint);
        if (!subtiled)
          subtiled = getEnclosingSubtiledRegionTile(tokenTailConsumer);
        if (!subtiled) {
          if (auto sr = dyn_cast<ttng::SubtiledRegionOp>(tokenTailConsumer))
            subtiled = sr;
        }
        if (subtiled) {
          Operation *insertTarget = tokenTailConsumer;
          if (isa<ttng::SubtiledRegionOp>(tokenTailConsumer)) {
            auto &tileBlock = subtiled.getTileRegion().front();
            insertTarget = &*std::prev(tileBlock.without_terminator().end());
          } else if (getEnclosingSubtiledRegionTile(tokenTailConsumer)) {
            insertTarget = tokenTailConsumer;
          } else {
            insertTarget = consumerReleasePoint;
          }
          auto tileToken = subtiled.addSharedArg(token.second);
          OpBuilderWithAsyncTaskIds tileBuilder(insertTarget);
          tileBuilder.setInsertionPointAfter(insertTarget);
          Value tileBufIdx;
          SubtiledSlot slot = getOrComputeSubtiledSlot(subtiled);
          if (slot.valid) {
            // ConsumerRelease only needs the buffer index (it is an arrive).
            tileBufIdx = slot.bufferIdx;
          } else {
            tileBufIdx = subtiled.addSharedArg(bufferIdx);
          }
          auto tileReleaseOp =
              tileBuilder.createWithAsyncTaskIds<ttnvws::ConsumerReleaseOp>(
                  insertTarget->getLoc(), tileToken, tileBufIdx,
                  WSBarrierAttr::forDstTask(funcOp.getContext(),
                                            masterChannel->relation.first)
                      .withGuardedBufferIds(funcOp.getContext(),
                                            getGuardedBufferIds(masterChannel,
                                                                tokenMap,
                                                                bufferMap))
                      .build(funcOp.getContext()));
          if (readsGenerically)
            tileReleaseOp->setAttr(ttng::kFenceGenericReadsAttrName,
                                   builder.getUnitAttr());
          LDBG("create inline ConsumerRelease in SubtiledRegionOp "
               << masterChannel->uniqID << " ");
        } else {
          builder.setLoopScheduleInfoFromOp(consumerReleasePoint);
          if (auto tokenWaitOp =
                  dyn_cast<ttng::TMAStoreTokenWaitOp>(consumerReleasePoint)) {
            tokenWaitOp.addToken(token.second, bufferIdx);
            LLVM_DEBUG({
              LDBG("attached ConsumerRelease token to TMAStoreTokenWaitOp "
                   << masterChannel->uniqID << " ");
              token.second.dump();
            });
          } else {
            builder.setInsertionPointAfter(consumerReleasePoint);
            auto releaseOp =
                builder.createWithAsyncTaskIds<ttnvws::ConsumerReleaseOp>(
                    consumerReleasePoint->getLoc(), token.second, bufferIdx,
                    WSBarrierAttr::forDstTask(funcOp.getContext(),
                                              masterChannel->relation.first)
                        .withGuardedBufferIds(funcOp.getContext(),
                                              getGuardedBufferIds(masterChannel,
                                                                  tokenMap,
                                                                  bufferMap))
                        .build(funcOp.getContext()));
            if (readsGenerically)
              releaseOp->setAttr(ttng::kFenceGenericReadsAttrName,
                                 builder.getUnitAttr());
            LLVM_DEBUG({
              LDBG("create ConsumerRelease " << masterChannel->uniqID << " ");
              token.second.dump();
            });
          }
        }
      }
    }

    // Remove per-tile buffer positions left dead by the in-body view rewire:
    // the producer SMEM-store dest, and (in the consumer) both the dead leaf
    // duplicate and the rewired TMA-copy source. columnOffset / data-leaf
    // positions stay (still used). Remove descending so earlier indices stay
    // valid. R1 guard: a missed dead position would keep a reverted
    // (collapsed-index) staging view live and re-introduce the race.
    for (ttng::SubtiledRegionOp sub : subtiledRegionsTouched) {
      Block &tileBlock = sub.getTileRegion().front();
      SmallVector<unsigned> deadPositions;
      for (unsigned p = 0, e = sub.getNumPerTilePositions(); p < e; ++p)
        if (tileBlock.getArgument(p).use_empty())
          deadPositions.push_back(p);
      assert(
          !deadPositions.empty() &&
          "subtiled reuse region: expected >=1 dead per-tile buffer position "
          "after in-body view rewire");
      for (unsigned p : llvm::reverse(deadPositions))
        sub.removePerTilePosition(p);
    }

    // Erase the collapsed both-endpoints-subtiled sibling allocs: the in-body
    // view rewire above redirected every per-tile use of the sibling staging
    // buffers to the representative's single physical buffer, so they are now
    // dead. Erasing them here (rather than leaning on a later DCE) is what
    // reclaims the duplicate staging SMEM that otherwise OOMs at
    // buffer.copy==1, and the assert catches a future collapse that misses a
    // use. No-op for every non-collapsed channel (empty list).
    if (masterChannel->channelKind == DataChannelKind::SMEMAlloc) {
      auto *cp = static_cast<AllocChannel *>(masterChannel);
      for (Operation *sib : cp->collapsedSiblingAllocs) {
        assert(sib->use_empty() &&
               "collapsed both-subtiled sibling alloc still has users after "
               "in-body view rewire");
        if (sib->use_empty())
          sib->erase();
      }
      cp->collapsedSiblingAllocs.clear();
    }

    // Optimize TMA loads.
    if (tmaLoads.size() > 0) {
      // Instead of headConsumer, need to lift out to the same scope.
      auto consumerWaitPoint = getSameLevelOp(tmaHeadProducer, headConsumer);
      // Collect additional consumer task IDs beyond the primary headConsumer.
      SmallVector<int> additionalConsumerTaskIds;
      auto primaryTaskIds = getAsyncTaskIds(headConsumer);
      for (const auto &token : commChannel.tokens) {
        int taskId = token.first;
        if (std::find(primaryTaskIds.begin(), primaryTaskIds.end(), taskId) ==
            primaryTaskIds.end())
          additionalConsumerTaskIds.push_back(taskId);
      }
      auto waitConstraints =
          WSBarrierAttr::forDstTaskAndDirection(
              funcOp.getContext(), masterChannel->relation.first,
              WSBarrierAttr::kDirectionForward)
              .withGuardedBufferIds(
                  funcOp.getContext(),
                  getGuardedBufferIds(masterChannel, tokenMap, bufferMap))
              .build(funcOp.getContext());
      optimizeTMALoads(builder, tmaLoads, *commChannel.producerBarrier,
                       bufferIdx, bufferIdx, phase, tmaHeadProducer,
                       headConsumer, consumerWaitPoint,
                       additionalConsumerTaskIds, waitConstraints);
    }
  }

  // Clean up tokens that are not used anymore.
  // Remove an LocalAllocOp op if it is only used by
  // MemDescIndexOp/InitBarrierOp
  DenseSet<Value> removedBarriers;
  auto removeTokenfNotUsed = [&](Value barrier) {
    if (removedBarriers.count(barrier))
      return;
    if (barrier.use_empty()) {
      barrier.getDefiningOp()->erase();
      removedBarriers.insert(barrier);
      return;
    }

    if (auto alloc = dyn_cast<ttg::LocalAllocOp>(barrier.getDefiningOp())) {
      // Check: alloc result is only used once
      if (!alloc->hasOneUse())
        return;

      Operation *memDescUser = *alloc->user_begin();
      auto memDesc = dyn_cast<ttg::MemDescIndexOp>(memDescUser);
      if (!memDesc || !memDesc->hasOneUse())
        return;

      Operation *idxUser = *memDesc->user_begin();
      if (isa<ttng::InitBarrierOp>(idxUser)) {
        // Safe to erase: drop uses first then erase ops
        idxUser->erase();
        memDesc->dropAllUses();
        memDesc->erase();
        alloc->erase();
        removedBarriers.insert(barrier);
      }
    }
  };

  for (auto commChannel : tokenMap) {
    if (commChannel.second.producerBarrier)
      removeTokenfNotUsed(*commChannel.second.producerBarrier);

    for (auto &barrier : commChannel.second.consumerBarriers)
      removeTokenfNotUsed(barrier.second);

    for (auto &token : commChannel.second.tokens)
      removeTokenfNotUsed(token.second);
  }
  return success();
}

void foldLocalLoads(triton::FuncOp funcOp) {
  // If loadResult has a single use which is LocalAlloc, we can get rid of
  // sharedLoad and replace all uses of LocalAlloc with viewLoad.
  DenseMap<Operation *, Value> opsToReplace;
  funcOp.walk([&](ttg::LocalAllocOp localAlloc) {
    if (auto src = localAlloc.getSrc()) {
      if (auto localLoad = dyn_cast<ttg::LocalLoadOp>(src.getDefiningOp())) {
        // Only fold within the same tasks
        if (getAsyncTaskIds(localLoad) == getAsyncTaskIds(localAlloc)) {
          opsToReplace[localAlloc] = localLoad.getSrc();
        }
      }
    }
  });
  OpBuilderWithAsyncTaskIds builder(funcOp.getContext());
  for (auto kv : opsToReplace)
    mlir::triton::replaceUsesAndPropagateType(builder, kv.getFirst(),
                                              kv.getSecond());
}

// Compare against TritonNvidiaGPURemoveTMEMTokensPass.
// AutoWS has inserted explicit synchronization, so TMEM op tokens and MMAv5
// accumulator dependency tokens can be replaced with poison.
static void cleanupTmemTokens(triton::FuncOp funcOp) {
  auto b = OpBuilder::atBlockBegin(&funcOp.getBody().front());
  Value replTok = ub::PoisonOp::create(b, funcOp.getLoc(),
                                       b.getType<ttg::AsyncTokenType>());
  funcOp.walk([&](Operation *op) {
    if (auto storeOp = dyn_cast<ttng::TMEMStoreOp>(op)) {
      storeOp.getDepMutable().clear();
      if (storeOp.getToken())
        storeOp.getToken().replaceAllUsesWith(replTok);
    } else if (auto loadOp = dyn_cast<ttng::TMEMLoadOp>(op)) {
      loadOp.getDepMutable().clear();
      if (loadOp.getToken())
        loadOp.getToken().replaceAllUsesWith(replTok);
    } else if (auto mmaOp = dyn_cast<ttng::MMAv5OpInterface>(op)) {
      mmaOp.getAccDepMutable().clear();
      if (mmaOp.getToken())
        mmaOp.getToken().replaceAllUsesWith(replTok);
    } else if (auto alloc = dyn_cast<ttng::TMEMAllocOp>(op)) {
      if (alloc.getToken())
        alloc.getToken().replaceAllUsesWith(replTok);
    }
  });
}

// Split local_alloc ops that have a tensor source into a separate
// empty local_alloc + local_store. This ensures doCodePartition
// can detect cross-task SMEM channels via the LocalStoreOp producer.
// The local_store's task ID (assigned below) determines the producer
// partition for that channel.
static void separateLocalAllocWithSrc(triton::FuncOp &funcOp) {
  SmallVector<ttg::LocalAllocOp> toSplit;
  funcOp.walk([&](ttg::LocalAllocOp allocOp) {
    if (allocOp.getSrc())
      toSplit.push_back(allocOp);
  });

  OpBuilderWithAsyncTaskIds builder(funcOp->getContext());
  for (auto allocOp : toSplit) {
    auto allocDescType = cast<ttg::MemDescType>(allocOp.getType());
    SmallVector<int64_t> shape(allocDescType.getShape());
    Type memdescType = ttg::MemDescType::get(
        shape, allocDescType.getElementType(), allocDescType.getEncoding(),
        allocDescType.getMemorySpace(), /*mutableMemory*/ true);

    builder.setInsertionPoint(allocOp);
    ttg::LocalAllocOp newAlloc;
    if (auto alignment = allocOp.getAlignment())
      newAlloc = ttg::LocalAllocOp::create(builder, allocOp.getLoc(),
                                           memdescType, Value(), *alignment);
    else
      newAlloc =
          ttg::LocalAllocOp::create(builder, allocOp.getLoc(), memdescType);

    auto originTaskIds = builder.getAsyncTaskIds();
    auto originLoopScheduleInfo = builder.getLoopScheduleInfo();

    // Determine the producer task IDs for the local_store. Prefer the
    // source value's defining op's task IDs (the actual data producer)
    // over the alloc's task IDs (which include all consumers from
    // backward propagation). This enables 1->N channels where a single
    // TMA load produces data consumed by multiple warp groups.
    Value src = allocOp.getSrc();
    Operation *srcOp = src.getDefiningOp();
    SmallVector<AsyncTaskId> srcTaskIds;
    if (srcOp)
      srcTaskIds = getAsyncTaskIds(srcOp);

    if (srcOp && srcTaskIds.size() == 1) {
      // Source has a single task ID -- use it as the producer.
      builder.setAsynTaskIdsFromArray(srcTaskIds);
    } else {
      // Fallback: source has no defining op, no task IDs, or multiple
      // task IDs. Use the alloc's task IDs (original behavior).
      builder.setAsyncTaskIdsFromOp(allocOp);
    }
    builder.setLoopScheduleInfoFromOp(allocOp);
    auto storeOp = builder.createWithAsyncTaskIds<ttg::LocalStoreOp>(
        allocOp.getLoc(), allocOp.getSrc(), newAlloc);

    mlir::triton::replaceUsesAndPropagateType(builder, allocOp,
                                              newAlloc.getResult());
    builder.setAsynTaskIdsFromArray(originTaskIds);
    builder.setLoopScheduleInfoFromInfo(originLoopScheduleInfo);
    allocOp.erase();
  }
}

// When a local_alloc stores into a transposed nvmma_shared layout (#shared2)
// and its sole use is a memdesc_trans back to non-transposed (#shared) that
// feeds into operand A of an MMAv5 op, swap the layouts so the alloc uses
// #shared directly. This enables the alloc to share a buffer with other allocs
// of the same source that already use #shared layout.
//
// Before:
//   %a = local_alloc %val -> memdesc<#shared_transposed>
//   %b = memdesc_trans %a  -> memdesc<#shared_nontransposed>
//   mmav5 %b, ...          (operand A)
//
// After:
//   %a = local_alloc %val -> memdesc<#shared_nontransposed>
//   %b = memdesc_trans %a  -> memdesc<#shared_transposed>
//   mmav5 %b, ...          (operand A)
//
// FP32 operands are left alone: a transposed TF32 operand would need 128B
// swizzle with 32B atomicity, which is not supported (see
// AccelerateMatmul.cpp), so AccelerateMatmul picks the transposed alloc
// precisely so that the MMA reads a non-transposed operand.
static void swapTransposedLocalAllocs(triton::FuncOp &funcOp) {
  SmallVector<ttg::LocalAllocOp> toSwap;
  funcOp.walk([&](ttg::LocalAllocOp allocOp) {
    if (!allocOp.getSrc())
      return;
    auto memDescType = cast<ttg::MemDescType>(allocOp.getType());
    if (memDescType.getElementType().isF32())
      return;
    auto encoding =
        dyn_cast<ttg::NVMMASharedEncodingAttr>(memDescType.getEncoding());
    if (!encoding || !encoding.getTransposed())
      return;
    if (!allocOp->hasOneUse())
      return;
    auto transOp = dyn_cast<ttg::MemDescTransOp>(*allocOp->user_begin());
    if (!transOp)
      return;
    // Verify the memdesc_trans result feeds into operand A of an MMAv5 op.
    bool feedsIntoMmaOperandA = false;
    for (auto *user : transOp->getUsers()) {
      if (auto mmaOp = dyn_cast<ttng::MMAv5OpInterface>(user)) {
        if (mmaOp.getA() == transOp.getResult()) {
          feedsIntoMmaOperandA = true;
          break;
        }
      }
    }
    if (!feedsIntoMmaOperandA)
      return;
    toSwap.push_back(allocOp);
  });

  for (auto allocOp : toSwap) {
    auto memDescType = cast<ttg::MemDescType>(allocOp.getType());
    auto encoding =
        cast<ttg::NVMMASharedEncodingAttr>(memDescType.getEncoding());
    auto transOp = cast<ttg::MemDescTransOp>(*allocOp->user_begin());
    auto transDescType = cast<ttg::MemDescType>(transOp.getType());

    // Create non-transposed encoding for the alloc.
    auto nonTransposedEncoding = ttg::NVMMASharedEncodingAttr::get(
        encoding.getContext(), encoding.getSwizzlingByteWidth(),
        /*transposed=*/false, encoding.getElementBitWidth(),
        encoding.getFp4Padded(), encoding.getCGALayout());

    // New alloc type: non-transposed encoding.
    auto newAllocType = ttg::MemDescType::get(
        memDescType.getShape(), memDescType.getElementType(),
        nonTransposedEncoding, memDescType.getMemorySpace(),
        memDescType.getMutableMemory());

    // New memdesc_trans output type: transposed encoding (the original).
    auto newTransType = ttg::MemDescType::get(
        transDescType.getShape(), transDescType.getElementType(), encoding,
        transDescType.getMemorySpace(), transDescType.getMutableMemory());

    LLVM_DEBUG({
      LDBG("swapTransposedLocalAllocs: swapping layouts for alloc at "
           << allocOp.getLoc());
      LDBG("  alloc: " << memDescType << " -> " << newAllocType);
      LDBG("  trans: " << transDescType << " -> " << newTransType);
    });

    allocOp.getResult().setType(newAllocType);
    transOp.getResult().setType(newTransType);
  }
}

static bool hasTransitiveInvalidatingEffect(Value root) {
  SmallVector<Value> worklist = {root};
  DenseSet<Value> visited;
  while (!worklist.empty()) {
    Value value = worklist.pop_back_val();
    if (!visited.insert(value).second)
      continue;
    for (Operation *user : value.getUsers()) {
      if (user->getNumRegions() != 0 ||
          isa<scf::YieldOp, scf::ConditionOp>(user))
        return true;
      if (auto effects = dyn_cast<MemoryEffectOpInterface>(user)) {
        SmallVector<MemoryEffects::EffectInstance> instances;
        effects.getEffects(instances);
        for (const auto &instance : instances) {
          if (!isa<MemoryEffects::Write, MemoryEffects::Free>(
                  instance.getEffect()))
            continue;
          if (!instance.getValue() || instance.getValue() == value)
            return true;
        }
      } else if (!isMemoryEffectFree(user)) {
        return true;
      }
      for (Value result : user->getResults()) {
        if (isa<ttg::MemDescType>(result.getType()))
          worklist.push_back(result);
      }
    }
  }
  return false;
}

/// Return whether two allocations differ only in task ownership. Other
/// attributes may encode allocation requirements, so they must match before
/// one allocation can replace the other. Task IDs are merged separately.
static bool haveCompatibleAllocAttrs(ttg::LocalAllocOp lhs,
                                     ttg::LocalAllocOp rhs) {
  auto attrsMatch = [](Operation *a, Operation *b) {
    for (NamedAttribute attr : a->getAttrs()) {
      if (attr.getName() == kAsyncTaskIdAttrName)
        continue;
      if (b->getAttr(attr.getName()) != attr.getValue())
        return false;
    }
    return true;
  };
  return attrsMatch(lhs, rhs) && attrsMatch(rhs, lhs);
}

/// Coalesce redundant read-only allocations of one descriptor result. The
/// canonical allocation must dominate the replacement and have the same
/// MemDescType and allocation attributes. Its task IDs are extended to retain
/// the ownership recorded on every replaced allocation.
static void mergeDuplicateLocalAllocs(triton::FuncOp &funcOp) {
  SmallVector<ttg::LocalAllocOp> allocs;
  funcOp.walk([&](ttg::LocalAllocOp allocOp) {
    if (!allocOp.getSrc())
      return;
    Operation *srcOp = allocOp.getSrc().getDefiningOp();
    if (srcOp &&
        (isa<tt::DescriptorLoadOp>(srcOp) || getConvertedDescriptorLoad(srcOp)))
      allocs.push_back(allocOp);
  });

  DenseMap<Value, SmallVector<ttg::LocalAllocOp>> allocsBySrc;
  for (auto allocOp : allocs) {
    allocsBySrc[allocOp.getSrc()].push_back(allocOp);
  }

  SmallVector<ttg::LocalAllocOp> toErase;
  DominanceInfo dom(funcOp);

  for (auto &[src, allocGroup] : allocsBySrc) {
    if (allocGroup.size() < 2)
      continue;

    // Further group by MemDescType (layout).
    DenseMap<Type, SmallVector<ttg::LocalAllocOp>> allocsByType;
    for (auto allocOp : allocGroup) {
      allocsByType[allocOp.getType()].push_back(allocOp);
    }

    for (auto &[type, typeGroup] : allocsByType) {
      if (typeGroup.size() < 2)
        continue;

      ttg::LocalAllocOp firstAlloc = typeGroup[0];
      if (hasTransitiveInvalidatingEffect(firstAlloc.getResult()))
        continue;
      for (size_t i = 1; i < typeGroup.size(); ++i) {
        ttg::LocalAllocOp laterAlloc = typeGroup[i];
        if (!dom.properlyDominates(firstAlloc.getOperation(),
                                   laterAlloc.getOperation()) ||
            !haveCompatibleAllocAttrs(firstAlloc, laterAlloc) ||
            hasTransitiveInvalidatingEffect(laterAlloc.getResult()))
          continue;

        LLVM_DEBUG({
          LDBG("mergeDuplicateLocalAllocs: merging alloc at "
               << laterAlloc.getLoc() << " into alloc at "
               << firstAlloc.getLoc());
          LDBG("  src: " << src);
          LDBG("  type: " << type);
        });

        SmallVector<AsyncTaskId> taskIds = getAsyncTaskIds(firstAlloc);
        for (AsyncTaskId taskId : getAsyncTaskIds(laterAlloc)) {
          if (!llvm::is_contained(taskIds, taskId))
            taskIds.push_back(taskId);
        }
        setAsyncTaskIds(firstAlloc, taskIds);
        laterAlloc.getResult().replaceAllUsesWith(firstAlloc.getResult());
        toErase.push_back(laterAlloc);
      }
    }
  }

  for (auto allocOp : toErase) {
    allocOp.erase();
  }
}

} // namespace

// Remove redundant TMEM zeroing stores.
// When a TMEMAllocOp is used as operand D of an MMAv5 op with
// useAccumulator=false (on the first iteration), any preceding
// tmem_store of zeros is redundant — the MMA's useAccumulator=false already
// zeros the accumulator. Removing the store early (before buffer
// allocation) prevents the autoWS compiler from creating a
// cross-partition channel for it.
void removeRedundantTmemZeroStores(triton::FuncOp funcOp) {
  DominanceInfo dominance(funcOp);
  auto isConstZeroTensor = [](Value v) -> bool {
    // Hoisting can materialize an accumulator initializer in the default
    // partition by converting the zero splat to the TMEM store's register
    // layout.  Later cleanup can leave a chain of such conversions.  Every
    // one of them preserves zero and must not hide it from this redundancy
    // check, so walk the whole chain.
    while (auto convert = v.getDefiningOp<ttg::ConvertLayoutOp>())
      v = convert.getSrc();
    auto constOp = v.getDefiningOp<arith::ConstantOp>();
    if (!constOp)
      return false;
    auto denseAttr = dyn_cast<DenseFPElementsAttr>(constOp.getValue());
    if (!denseAttr)
      return false;
    return denseAttr.isSplat() && denseAttr.getSplatValue<APFloat>().isZero();
  };

  auto mmaUsesAccFalseOnFirstIter = [](ttng::MMAv5OpInterface mmaOp) -> bool {
    Value useAccFlag = mmaOp.useAccumulator();
    if (!useAccFlag)
      return false;
    // If useAccFlag is a block argument of a ForOp, trace it to the
    // init value to check the first iteration.
    if (auto blockArg = dyn_cast<BlockArgument>(useAccFlag)) {
      if (auto forOp =
              dyn_cast<scf::ForOp>(blockArg.getOwner()->getParentOp())) {
        if (blockArg.getOwner() == forOp.getBody()) {
          unsigned argNum = blockArg.getArgNumber();
          if (argNum > 0)
            useAccFlag = forOp.getInitArgs()[argNum - 1];
        }
      }
    }
    if (auto constOp = useAccFlag.getDefiningOp<arith::ConstantOp>()) {
      if (auto boolAttr = dyn_cast<BoolAttr>(constOp.getValue()))
        return !boolAttr.getValue();
      if (auto intAttr = dyn_cast<IntegerAttr>(constOp.getValue()))
        return intAttr.getInt() == 0;
    }
    return false;
  };

  SmallVector<ttng::TMEMStoreOp> toErase;
  funcOp.walk([&](ttng::TMEMAllocOp tmemAllocOp) {
    bool hasZeroStore = false;
    ttng::TMEMStoreOp zeroStoreOp;
    bool hasMmaWithUseDFalse = false;
    scf::ForOp mmaParentLoop = nullptr;
    // Collect all transitive users of the alloc result, following through
    // MemDescIndexOp and other view ops to find the actual TMEMStoreOp
    // and MMAv5 users.
    SmallVector<Value> worklist = {tmemAllocOp.getResult()};
    DenseSet<Value> visited;
    while (!worklist.empty()) {
      Value v = worklist.pop_back_val();
      if (!visited.insert(v).second)
        continue;
      for (auto *user : v.getUsers()) {
        // Need to check store happens before other producers and it doesn't
        // reach other users directly.
        if (auto storeOp = dyn_cast<ttng::TMEMStoreOp>(user)) {
          if (isConstZeroTensor(storeOp.getSrc())) {
            hasZeroStore = true;
            zeroStoreOp = storeOp;
          }
        } else if (auto mmaOp = dyn_cast<ttng::MMAv5OpInterface>(user)) {
          if (mmaOp.getAccumulator() == v &&
              mmaUsesAccFalseOnFirstIter(mmaOp)) {
            hasMmaWithUseDFalse = true;
            mmaParentLoop = mmaOp->getParentOfType<scf::ForOp>();
          }
        }
        // Follow through view ops (MemDescIndexOp, etc.) to find
        // indirect users of the TMEM alloc.
        for (auto result : user->getResults()) {
          if (isa<triton::gpu::MemDescType>(result.getType()))
            worklist.push_back(result);
        }
      }
    }
    if (hasZeroStore && hasMmaWithUseDFalse && zeroStoreOp && mmaParentLoop) {
      // Only remove the zero-store if both it and the MMA are inside a
      // common persistent outer loop. If the zero-store is outside all
      // loops (e.g., matmul initialization before the loop), it's
      // legitimate and must be kept.
      // In persistent BWD FA, the outer persistent loop contains both
      // the zero-store and the inner loop (which contains the MMA).
      // The persistent outer loop may be an scf.for or, for a static
      // persistent while-loop kernel, an scf.while (the zero-store lives
      // directly in the while's after region). Without recognizing the
      // while case, the redundant zero-store survives and becomes a
      // cross-partition channel that races the gemm partition across
      // persistent iterations (a hang).
      Operation *zeroStoreParentLoop =
          zeroStoreOp->getParentOfType<scf::ForOp>();
      if (!zeroStoreParentLoop)
        zeroStoreParentLoop = zeroStoreOp->getParentOfType<scf::WhileOp>();
      bool commonOuterLoop =
          zeroStoreParentLoop &&
          (zeroStoreParentLoop == mmaParentLoop.getOperation() ||
           zeroStoreParentLoop->isProperAncestor(mmaParentLoop));
      // The loop is known to run at least once from a tl.assume(hi > lo) on its
      // bounds. Unlike a loop annotation, that binds to the loop's own bound
      // SSA values, so it cannot be forwarded onto an inner loop nobody
      // asserted.
      bool knownNonEmpty =
          triton::isLoopTripCountKnownPositive(mmaParentLoop, dominance);
      bool dominatesKnownNonEmptyLoop =
          knownNonEmpty &&
          dominance.properlyDominates(zeroStoreOp, mmaParentLoop);
      if (commonOuterLoop || dominatesKnownNonEmptyLoop) {
        LLVM_DEBUG({
          LDBG("Removing redundant TMEM zero-store for operand D: "
               << "MMA useAccumulator=false already handles zeroing");
        });
        toErase.push_back(zeroStoreOp);
      }
    }
  });
  for (auto op : toErase) {
    // The store may produce a token result that downstream ops depend on
    // (e.g. the inner loop's accumulator iter_arg init is the store's token).
    // Forward the store's *input* dep token (getDep()) to its result token
    // (getToken()) so the dependency chain skips the removed store. Using the
    // dst memdesc operand here instead of the dep token would type-mismatch and
    // leave the store un-erased (the static-persistent-while hang).
    Value resultTok = op.getToken();
    if (resultTok && !resultTok.use_empty()) {
      Value inputTok = op.getDep();
      if (!inputTok)
        continue; // no input token to forward; keep the store
      resultTok.replaceAllUsesWith(inputTok);
    }
    op.erase();
  }
}

static LogicalResult hoistDescriptorLoadBuffers(triton::FuncOp funcOp) {
  SmallVector<ttg::LocalAllocOp> buffers;
  DenseSet<Operation *> seen;
  WalkResult result = funcOp.walk([&](ttnvws::DescriptorLoadOp load) {
    Value buffer = mlir::getMemDescRoot(load.getResult());
    auto alloc = buffer.getDefiningOp<ttg::LocalAllocOp>();
    if (!alloc) {
      load.emitError("expected descriptor load destination to be backed by "
                     "ttg.local_alloc before buffer hoisting");
      return WalkResult::interrupt();
    }
    if (!isa<triton::FuncOp>(alloc->getParentOp()) && seen.insert(alloc).second)
      buffers.push_back(alloc);
    return WalkResult::advance();
  });
  if (result.wasInterrupted())
    return failure();

  OpBuilderWithAsyncTaskIds builder(funcOp.getContext());
  Operation *lastHoistedAlloc = nullptr;
  for (ttg::LocalAllocOp alloc : buffers) {
    if (lastHoistedAlloc)
      builder.setInsertionPointAfter(lastHoistedAlloc);
    else
      builder.setInsertionPointToStart(&funcOp.getBody().front());
    Value buffer = hoistLocalAlloc(builder, alloc);
    lastHoistedAlloc = buffer.getDefiningOp();
  }
  return success();
}

/// Forward an MMA-only allocation to the descriptor buffer that supplied its
/// source tensor. This removes an otherwise redundant SMEM-to-register-to-SMEM
/// copy while leaving the register consumer on the original local_load.
static void foldDescriptorLoadMmaBridge(triton::FuncOp funcOp) {
  auto module = funcOp->getParentOfType<ModuleOp>();
  if (!module || ttg::lookupPhysicalNumCTAs(module) != 1 ||
      triton::tools::getBoolEnv("TRITON_WS_DISABLE_BRIDGE_FOLD"))
    return;

  struct BridgeFold {
    ttg::LocalAllocOp bridge;
    ttg::LocalLoadOp localLoad;
    Value descriptorBuffer;
    SmallVector<AsyncTaskId> registerConsumerTasks;
  };
  SmallVector<BridgeFold> bridges;
  funcOp.walk([&](ttg::LocalAllocOp bridge) {
    if (!bridge.getSrc() || !bridge->hasOneUse())
      return;

    auto localLoad = bridge.getSrc().getDefiningOp<ttg::LocalLoadOp>();
    auto sourceAlloc =
        localLoad ? localLoad.getSrc().getDefiningOp<ttg::LocalAllocOp>()
                  : nullptr;
    if (!localLoad || !sourceAlloc || sourceAlloc.getSrc())
      return;
    for (NamedAttribute attr : bridge->getAttrs()) {
      if (attr.getName() != kAsyncTaskIdAttrName &&
          attr.getName() != "alignment" && attr.getName() != "loop.cluster" &&
          attr.getName() != "loop.stage")
        return;
    }
    Operation *registerConsumer = nullptr;
    for (Operation *user : localLoad.getResult().getUsers()) {
      if (user == bridge || user == registerConsumer)
        continue;
      if (registerConsumer)
        return;
      registerConsumer = user;
    }
    if (!registerConsumer)
      return;

    ttnvws::DescriptorLoadOp descriptorLoad;
    unsigned localLoadUsers = 0;
    for (Operation *user : sourceAlloc->getUsers()) {
      if (auto load = dyn_cast<ttnvws::DescriptorLoadOp>(user)) {
        if (descriptorLoad)
          return;
        descriptorLoad = load;
      } else if (user == localLoad) {
        ++localLoadUsers;
      } else {
        return;
      }
    }
    if (!descriptorLoad || localLoadUsers != 1 ||
        descriptorLoad.getResult() != sourceAlloc.getResult())
      return;

    auto srcType = cast<ttg::MemDescType>(sourceAlloc.getType());
    auto dstType = cast<ttg::MemDescType>(bridge.getType());
    if (srcType.getShape() != dstType.getShape() ||
        srcType.getAllocShape() != dstType.getAllocShape() ||
        srcType.getElementType() != dstType.getElementType() ||
        srcType.getEncoding() != dstType.getEncoding() ||
        srcType.getMemorySpace() != dstType.getMemorySpace() ||
        sourceAlloc.getAlignment() != bridge.getAlignment())
      return;

    auto mma = dyn_cast<ttng::MMAv5OpInterface>(*bridge->user_begin());
    if (!mma ||
        (mma.getA() != bridge.getResult() && mma.getB() != bridge.getResult()))
      return;
    if (descriptorLoad->getBlock() != localLoad->getBlock() ||
        localLoad->getBlock() != bridge->getBlock() ||
        bridge->getBlock() != mma->getBlock() ||
        !descriptorLoad->isBeforeInBlock(localLoad) ||
        !localLoad->isBeforeInBlock(bridge) || !bridge->isBeforeInBlock(mma))
      return;
    // The descriptor producer may be scheduled earlier. The register snapshot,
    // bridge, and MMA must still consume the same pipelined iteration.
    for (StringRef attrName : {"loop.cluster", "loop.stage"}) {
      Attribute cadence = bridge->getAttr(attrName);
      if (localLoad->getAttr(attrName) != cadence ||
          mma->getAttr(attrName) != cadence)
        return;
    }

    auto producerTasks = getAsyncTaskIds(descriptorLoad.getOperation());
    auto registerConsumerTasks = getAsyncTaskIds(registerConsumer);
    auto mmaTasks = getAsyncTaskIds(mma.getOperation());
    if (producerTasks.size() != 1 || registerConsumerTasks.size() != 1 ||
        mmaTasks.size() != 1 || getAsyncTaskIds(bridge) != producerTasks ||
        producerTasks == registerConsumerTasks || producerTasks == mmaTasks ||
        registerConsumerTasks == mmaTasks)
      return;
    // Data-partitioned slices need no extra guard: each slice has its own
    // ring with exactly these two readers, and tcgen05.commit covers every
    // earlier MMA of the issuing thread, so a shared MMA partition can only
    // delay a slice's release.

    bridges.push_back({bridge, localLoad, sourceAlloc.getResult(),
                       std::move(registerConsumerTasks)});
  });

  for (auto &fold : bridges) {
    fold.bridge.getResult().replaceAllUsesWith(fold.descriptorBuffer);
    // The producer task read the local_load only to feed the bridge.
    setAsyncTaskIds(fold.localLoad, fold.registerConsumerTasks);
    fold.bridge.erase();
  }
}

// Returns a register value feeding consumers in different partitions through
// separate channels in one block; createBuffer cannot reload it in each
// partition. createBuffer groups channels by source value and consumer block,
// so channels in different blocks get separate buffers and are fine. Channel
// topology does not depend on numBuffers (it only sets the buffer depth), so
// collecting with 1 finds the same channels as doBufferAllocation.
Value findTensorChannelWithMixedConsumerTasks(triton::FuncOp funcOp) {
  SmallVector<std::unique_ptr<Channel>> channelsOrigin;
  collectAsyncChannels(channelsOrigin, funcOp, 1 /*numBuffers*/);
  DenseMap<std::pair<Value, Block *>, Channel *> firstChannel;
  for (const auto &channel : channelsOrigin) {
    Value src = channel->getSrcOperand();
    if (!isa<RankedTensorType>(src.getType()))
      continue;
    // doConvertDescriptorLoadsToNVWS turns a register-consumed descriptor load
    // into a local_load tagged with every consumer partition, which forms no
    // register channel, so createBuffer never sees it.
    if (src.getDefiningOp<tt::DescriptorLoadOp>())
      continue;
    auto [it, inserted] = firstChannel.try_emplace(
        {src, channel->getDstOp()->getBlock()}, channel.get());
    if (!inserted && it->second->relation.second != channel->relation.second)
      return src;
  }
  return Value();
}

bool hasMultipleCrossPartitionProducers(triton::FuncOp funcOp) {
  // Predict the stores doBufferAllocation will create for register channels.
  // createLocalAlloc gives that store the task ids of the defining op of the
  // channel's source value. When the value is the result of a control-flow op
  // (e.g. an inner K loop whose accumulator is consumed by an epilogue in
  // another partition), that op carries every task id of its body, so the
  // store does too, and createAllocChannel later finds several producer tasks
  // that are not consumers. Group channels the way createBuffer does (by
  // source value and consumer block); each group shares one buffer.
  SmallVector<std::unique_ptr<Channel>> channels;
  collectAsyncChannels(channels, funcOp, 1 /*numBuffers*/);
  int cc = getNVIDIAComputeCapability(funcOp->getParentOfType<ModuleOp>());
  llvm::MapVector<std::pair<Value, Block *>, SmallVector<AsyncTaskId>>
      consumersOfBuffer;
  for (const auto &channel : channels) {
    if (channel->channelKind != DataChannelKind::REG)
      continue;
    Value srcValue = channel->getSrcOperand();
    auto tensorType = dyn_cast<RankedTensorType>(srcValue.getType());
    if (!tensorType)
      continue;
    // createBuffer routes 1-D values on Blackwell to TMEM, whose producer is
    // the channel's single producer task rather than a store. Keep this in
    // sync with createBuffer's `useTMEM` condition. (Its converted
    // descriptor-load exception cannot apply yet: no nvws.descriptor_load
    // exists before doConvertDescriptorLoadsToNVWS.)
    if (cc >= 100 && tensorType.getShape().size() == 1 &&
        tensorType.getElementType().isIntOrFloat())
      continue;
    auto &consumers =
        consumersOfBuffer[{srcValue, channel->getDstOp()->getBlock()}];
    for (AsyncTaskId id : getAsyncTaskIds(channel->getDstOp()))
      if (!llvm::is_contained(consumers, id))
        consumers.push_back(id);
  }
  for (auto &[key, consumers] : consumersOfBuffer) {
    Operation *srcOp = key.first.getDefiningOp();
    if (!srcOp)
      continue;
    SmallVector<AsyncTaskId> producerTaskIds = getAsyncTaskIds(srcOp);
    if (producerTaskIds.size() > 1 &&
        failed(selectCrossPartitionProducerTask(producerTaskIds, consumers))) {
      srcOp->emitWarning()
          << "warp specialization disabled: this value would be written to "
             "shared memory by more than one partition, which the "
             "producer/consumer channels cannot express";
      return true;
    }
  }
  return false;
}

LogicalResult doBufferAllocation(triton::FuncOp funcOp) {
  // Step 0: Swap transposed local_alloc + memdesc_trans patterns so that
  // allocs that share the same source value can also share a buffer.
  swapTransposedLocalAllocs(funcOp);

  // Step 0.5: Merge duplicate local_allocs with same src and layout.
  // This must be done after swapTransposedLocalAllocs which normalizes layouts.
  mergeDuplicateLocalAllocs(funcOp);

  // Step 0.75: Descriptor loads already write explicit SMEM buffers. Hoist
  // those destinations before discovering the remaining tensor channels so
  // memory planning sees the canonical allocation from the outset.
  if (failed(hoistDescriptorLoadBuffers(funcOp)))
    return failure();

  // Step 0.9: Share an exact-layout descriptor destination between its
  // register consumer and a single MMAv5 consumer.
  foldDescriptorLoadMmaBridge(funcOp);

  // Step 1: collect all communications between producers and consumers.
  SmallVector<std::unique_ptr<Channel>> channelsOrigin;
  collectAsyncChannels(channelsOrigin, funcOp, 1 /*numBuffers*/);
  SmallVector<Channel *> channels;
  for (const auto &c : channelsOrigin) {
    channels.push_back(c.get());
  }
  if (!channels.empty()) {
    if (Value src = findTensorChannelWithMixedConsumerTasks(funcOp)) {
      return emitError(
          src.getLoc(),
          "meta autoWS does not support a register value used by consumers "
          "in different partitions");
    }
    // Step 2: Reorder ops based on channel information.
    reorderEpilogOps(channels, funcOp);

    // Step 3: Create buffers. A buffer for each channel.
    createBuffer(channels, funcOp);
  }

  // Step 4: Split remaining local_alloc with tensor source into
  // local_alloc + local_store for downstream channel detection.
  separateLocalAllocWithSrc(funcOp);
  return success();
}

namespace {

// ── mergeStagingReuseIntoHost ───────────────────────────────────────────
// Realize the planner's `allocation.reuseTarget` annotation by replacing
// each TMA staging local_alloc with a `ttg.memdesc_reinterpret` view of
// the host alloc whose `buffer.id` matches the reuseTarget value.
//
// Background: the memory planner (Phase 3.6 in WSMemoryPlanner.cpp) sets
//   allocation.reuseTarget = <host bufferId>
// on a staging alloc and accounts for the staging as 0 extra bytes in
// computeTotalSmem (it expects the staging to share the host's physical
// region). However, AllocateSharedMemoryNv ignores this annotation and
// gives the staging its own offset, so the layout silently overshoots
// the planner's budget by the staging's footprint.
//
// This function closes the gap by rewriting all uses of the staging
// alloc to view the host alloc directly via memdesc_reinterpret. The
// staging alloc is then erased. Downstream layout (AllocateSharedMemoryNv)
// sees only the host alloc + the view (which is a Pure op with no SMEM
// impact), and reuse is realized.
//
// Cross-tile ordering is enforced by the Step 7.5 barrier inserted earlier in
// doCodePartition (bug #9 / D109859261). Because the staging aliases the host
// operand SMEM, on the persistent (outer-tile) path the next tile's operand
// load must not overwrite that SMEM until the previous tile's staging TMA store
// has drained. That write-after-read edge uses a dedicated single-buffered
// cross-partition reuse token — the load task producer_acquires it at the
// outer-loop top (loop-carried phase) and the task draining the staging buffer
// consumer_releases it at the bottom — NOT the host operand's own barrier. (An
// earlier degenerate version emitted a constant bufferIdx=0/phase=0 acquire on
// the host token that WSLowerToken elided to a no-op.) Intra-partition ordering
// was already
// validated by the planner's findReuseCandidate. This is the cross-buffer
// `allocation.reuseTarget` path, distinct from the A1-A6 same-buffer.id
// ReuseGroup categories (see docs/ReuseGroups.md "Buffer Replacement").
static unsigned computeMemDescBytes(ttg::MemDescType ty) {
  int64_t numElems = 0;
  if (auto paddedEnc =
          dyn_cast<ttg::PaddedSharedEncodingAttr>(ty.getEncoding())) {
    SmallVector<int64_t> unpaddedShape = ttg::getShapePerCTA(ty);
    numElems = paddedEnc.getPaddedSize(unpaddedShape);
  } else {
    auto shapePerCTA = ttg::getAllocationShapePerCTA(ty);
    numElems = product<int64_t>(shapePerCTA);
  }
  return static_cast<unsigned>(numElems * ty.getElementTypeBitWidth() / 8);
}

// Conservative check: only allow reuse when both the staging and host
// memdescs share the exact same encoding Attribute. Different swizzle
// patterns would make memdesc_reinterpret unsound because TMA reads
// would interpret bytes differently.
static bool areEncodingsCompatibleForReuse(ttg::MemDescType host,
                                           ttg::MemDescType staging) {
  return host.getEncoding() == staging.getEncoding() &&
         host.getMemorySpace() == staging.getMemorySpace() &&
         host.getElementType() == staging.getElementType();
}

void mergeStagingReuseIntoHost(triton::FuncOp funcOp,
                               const SmallVector<Channel *> &orderedChannels) {
  // (a) Build {bufferId -> host LocalAllocOp} by walking funcOp directly.
  // Note: we cannot iterate orderedChannels here — earlier passes
  // (replaceBufferReuse, foldLocalLoads) may have erased some allocs,
  // leaving Channel::getAllocOp() returning dangling pointers.
  DenseMap<unsigned, ttg::LocalAllocOp> hostAllocById;
  funcOp.walk([&](ttg::LocalAllocOp alloc) {
    if (!alloc.isSharedMemoryAlloc())
      return;
    if (alloc->getAttr("buffer.tmaStaging"))
      return; // host cannot itself be staging
    if (alloc->getAttr("allocation.reuseTarget"))
      return; // and cannot itself be a reuser
    if (auto attr = alloc->getAttrOfType<IntegerAttr>("buffer.id"))
      hostAllocById[attr.getInt()] = alloc;
  });

  // (b) Collect every staging alloc carrying allocation.reuseTarget,
  // grouped by host buffer.id. We do this in a separate pass so that the
  // rewrite phase can determine maxStorageType across the entire alias
  // class (host + all stagings targeting the same host) before mutating
  // IR, mirroring the bookkeeping in
  // third_party/tlx/dialect/lib/Transforms/RewriteLocalAlias.cpp:90-109.
  DenseMap<unsigned, SmallVector<ttg::LocalAllocOp>> stagingsByHostId;
  funcOp.walk([&](ttg::LocalAllocOp stagingAlloc) {
    auto reuseAttr =
        stagingAlloc->getAttrOfType<IntegerAttr>("allocation.reuseTarget");
    if (!reuseAttr)
      return;
    auto stagingAttr =
        stagingAlloc->getAttrOfType<IntegerAttr>("buffer.tmaStaging");
    if (!stagingAttr)
      return; // only TMA stagings carry reuseTarget in practice
    stagingsByHostId[reuseAttr.getInt()].push_back(stagingAlloc);
  });

  // (c) For each host with at least one reuser, emit the TLX-shape IR:
  //
  //   %backing = ttg.local_alloc          : !memdesc<maxStorageType, ...>
  //   %host    = ttg.memdesc_reinterpret %backing : ... -> hostType
  //   %stagingK = ttg.memdesc_reinterpret %backing : ... -> stagingType_K
  //
  // This matches the post-`TLXRewriteLocalAlias` shape from
  // third_party/tlx/dialect/lib/Transforms/RewriteLocalAlias.cpp:135-196:
  // a single fresh ttg.local_alloc of the max storage type, with one
  // ttg.memdesc_reinterpret per logical alias including the host. The
  // hypothesis (validated empirically against the FA-bwd idx=2 hang) is
  // that downstream LLVM lowering handles this uniform "all reads through
  // reinterpret of a generic backing" shape correctly, whereas a typed
  // host alloc whose region is shared via a sibling reinterpret triggers
  // a pathological loop in an LLVM-NVPTX optimization pass.
  for (auto &[hostId, allStagings] : stagingsByHostId) {
    auto hostIt = hostAllocById.find(hostId);
    if (hostIt == hostAllocById.end()) {
      for (auto stagingAlloc : allStagings) {
        stagingAlloc->emitWarning("[staging-reuse] host buffer.id=")
            << hostId << " not found; staging keeps its own region";
        stagingAlloc->removeAttr("allocation.reuseTarget");
      }
      continue;
    }
    ttg::LocalAllocOp hostAlloc = hostIt->second;
    auto hostTy = cast<ttg::MemDescType>(hostAlloc.getResult().getType());
    unsigned hostBytes = computeMemDescBytes(hostTy);

    // (c.1) Filter to viable stagings (byte-fit + encoding compatibility
    // against the host). Drop reuseTarget on each rejected staging so
    // later walks don't reprocess it.
    SmallVector<ttg::LocalAllocOp> viable;
    for (ttg::LocalAllocOp stagingAlloc : allStagings) {
      auto stagingTy =
          cast<ttg::MemDescType>(stagingAlloc.getResult().getType());
      unsigned stagingBytes = computeMemDescBytes(stagingTy);
      if (stagingBytes > hostBytes) {
        stagingAlloc->emitWarning("[staging-reuse] staging needs ")
            << stagingBytes << "B but host (buffer.id=" << hostId << ") has "
            << hostBytes << "B; cannot reuse";
        stagingAlloc->removeAttr("allocation.reuseTarget");
        continue;
      }
      if (!areEncodingsCompatibleForReuse(hostTy, stagingTy)) {
        stagingAlloc->emitWarning(
            "[staging-reuse] incompatible SMEM encodings between staging "
            "and host (buffer.id=")
            << hostId << "); cannot reuse";
        stagingAlloc->removeAttr("allocation.reuseTarget");
        continue;
      }
      viable.push_back(stagingAlloc);
    }
    if (viable.empty())
      continue;

    // (c.2) maxStorageType across host + all viable stagings. For
    // dk/dv_staging both sides have equal byte size so maxType == hostTy;
    // for strictly-smaller stagings, hostTy still wins. We keep the lookup
    // explicit so the analog with TLX's allocToMaxStorageType
    // (RewriteLocalAlias.cpp:90-109) is obvious.
    ttg::MemDescType maxType = hostTy;
    unsigned maxBytes = hostBytes;
    for (ttg::LocalAllocOp stagingAlloc : viable) {
      auto stagingTy =
          cast<ttg::MemDescType>(stagingAlloc.getResult().getType());
      unsigned stagingBytes = computeMemDescBytes(stagingTy);
      if (stagingBytes > maxBytes) {
        maxType = stagingTy;
        maxBytes = stagingBytes;
      }
    }

    // (d) Create the fresh backing alloc at the host's insertion point.
    // When maxType == hostType (the common case — dk/dv_staging both have
    // equal byte size to dk/dv), the host's planner attributes (buffer.id,
    // buffer.copy, etc.) are stamped DIRECTLY onto the backing alloc and
    // we skip emitting an identity host view. This is required because
    // an identity ttg.memdesc_reinterpret (same source and destination
    // MemDescType) is canonicalized away by later TTGIR passes, which
    // would strip the planner attributes if they only lived on the view.
    // When maxType != hostType (staging larger than host — currently
    // impossible given the byte-fit check above, but kept correct for
    // forward compatibility), we create a separate host view so the
    // reinterpret is non-identity and survives canonicalization.
    OpBuilder builder(hostAlloc);
    builder.setInsertionPoint(hostAlloc);
    auto backingAlloc =
        ttg::LocalAllocOp::create(builder, hostAlloc.getLoc(), maxType);
    bool maxEqualsHost = (maxType == hostTy);
    if (maxEqualsHost) {
      // Stamp every host attribute (alignment, buffer.id, buffer.copy,
      // async_task_id, allocation.shareGroup, ...) onto the backing alloc.
      for (NamedAttribute attr : hostAlloc->getAttrs())
        backingAlloc->setAttr(attr.getName(), attr.getValue());
    } else {
      // Backing carries only alignment + async_task_id; planner attrs
      // move onto the host view below.
      if (auto alignAttr = hostAlloc->getAttr("alignment"))
        backingAlloc->setAttr("alignment", alignAttr);
      if (auto taskIds = hostAlloc->getAttr("async_task_id"))
        backingAlloc->setAttr("async_task_id", taskIds);
    }

    // (e) Replace host uses. If maxType == hostType we wire host consumers
    // directly to the backing alloc (no view). Otherwise we build a
    // non-identity host view that carries the planner attributes (this
    // path mirrors RewriteLocalAlias.cpp:173-178).
    Value hostReplacement;
    Operation *insertAnchor = backingAlloc;
    if (maxEqualsHost) {
      hostReplacement = backingAlloc.getResult();
    } else {
      builder.setInsertionPointAfter(backingAlloc);
      auto hostView = ttg::MemDescReinterpretOp::create(
          builder, hostAlloc.getLoc(), hostTy, backingAlloc.getResult());
      for (NamedAttribute attr : hostAlloc->getAttrs()) {
        if (attr.getName() == "alignment")
          continue;
        hostView->setAttr(attr.getName(), attr.getValue());
      }
      hostReplacement = hostView.getResult();
      insertAnchor = hostView;
    }
    hostAlloc.getResult().replaceAllUsesWith(hostReplacement);
    hostAlloc.erase();
    // Invalidate the map entry — hostAlloc has been erased.
    hostAllocById.erase(hostIt);

    // (f) Build one stagingView per viable staging. Propagate planner
    // attributes (including async_task_id) but explicitly OMIT
    // buffer.tmaStaging — the passes that consume it walk ttg.local_alloc ops
    // and assume the defining op is castable to LocalAllocOp; a
    // MemDescReinterpretOp carrying it would be misclassified.
    // Dropping it here loses nothing: every consumer of that attribute (Step
    // 4.5's staging-reuse collection above, getStaggeredAccumCnt via
    // Channel::getAllocOp) runs earlier in doCodePartition, and step (g)
    // erases the staging LocalAllocOp outright, so after this loop no
    // buffer.tmaStaging-tagged local_alloc exists for these buffers at all.
    for (ttg::LocalAllocOp stagingAlloc : viable) {
      auto stagingTy =
          cast<ttg::MemDescType>(stagingAlloc.getResult().getType());
      builder.setInsertionPointAfter(insertAnchor);
      auto stagingView = ttg::MemDescReinterpretOp::create(
          builder, stagingAlloc.getLoc(), stagingTy, backingAlloc.getResult());
      for (StringRef name : {"buffer.id", "buffer.copy", "buffer.idx_in_group",
                             "allocation.shareGroup", "async_task_id"}) {
        if (auto a = stagingAlloc->getAttr(name))
          stagingView->setAttr(name, a);
      }

      LDBG("[staging-reuse] merged staging (buffer.id="
           << stagingAlloc->getAttrOfType<IntegerAttr>("buffer.id").getInt()
           << ", " << computeMemDescBytes(stagingTy)
           << "B) onto shared backing alloc for host (buffer.id=" << hostId
           << ", " << hostBytes << "B)");

      // (g) Rewire staging uses and erase the old allocation.  This rewrite
      // runs after the last channel-consuming transformation in
      // doCodePartition, so retained Channel::allocOp pointers are no longer
      // observed.  Relying on later DCE is insufficient for subtiled
      // epilogues: lowerMultiTaskSubtiledRegions can preserve the zero-use
      // explicit alloc, causing AllocateSharedMemoryNv to charge both the
      // shared backing and the supposedly-reused staging allocation.
      stagingAlloc.getResult().replaceAllUsesWith(stagingView.getResult());
      stagingAlloc.erase();
    }
  }
}

// Lower SubtiledRegionOps whose tile body spans multiple async tasks.
// Single-task SubtiledRegionOps are preserved and handled by SpecializeOp.
static void lowerMultiTaskSubtiledRegions(triton::FuncOp funcOp) {
  SmallVector<ttng::SubtiledRegionOp> multiTaskOps;
  funcOp.walk([&](ttng::SubtiledRegionOp op) {
    llvm::DenseSet<AsyncTaskId> taskIds;
    op.getTileRegion().walk([&](Operation *childOp) {
      for (auto tid : getAsyncTaskIds(childOp))
        taskIds.insert(tid);
    });
    if (taskIds.size() > 1)
      multiTaskOps.push_back(op);
  });
  for (auto op : multiTaskOps)
    ttng::lowerSubtiledRegion(op);
}

} // namespace

static bool hasInnerLoop(LoopLikeOpInterface loop) {
  bool found = false;
  loop->walk([&](LoopLikeOpInterface inner) {
    found |= inner.getOperation() != loop.getOperation();
  });
  return found;
}

LogicalResult doCodePartition(triton::FuncOp funcOp, unsigned numBuffers) {
  // Step 1: collect all communications between producers and consumers.
  SmallVector<std::unique_ptr<Channel>> channelsOrigin;
  collectAllocChannels(channelsOrigin, funcOp);
  SmallVector<Channel *> channels;
  for (const auto &c : channelsOrigin) {
    channels.push_back(c.get());
  }
  if (channels.empty()) {
    return success();
  }
  SmallVector<Channel *> orderedChannels;
  orderedChannels = channels;
  std::sort(orderedChannels.begin(), orderedChannels.end(),
            [&](Channel *a, Channel *b) { return a->uniqID < b->uniqID; });
  DenseMap<Channel *, SmallVector<Channel *>> channelsGroupedByProducers;
  DenseMap<Channel *, SmallVector<Channel *>> channelsGroupedByConsumers;
  for (auto *ch : orderedChannels) {
    channelsGroupedByProducers[ch].push_back(ch);
  }
  for (auto *ch : orderedChannels) {
    channelsGroupedByConsumers[ch].push_back(ch);
  }
  // Step 2: find top-level ops that contain a channel, also create new ForOps
  // by adding phase and bufferIdx to the original ForOps, erase the original
  // ForOps.
  SmallVector<Operation *> asyncTaskTopOps = getTaskTopRegion(funcOp, channels);
  SmallVector<Operation *> opList;
  for (auto &op : asyncTaskTopOps) {
    if (auto origIfOp = dyn_cast<scf::IfOp>(op)) {
      opList.push_back(op);
    }
    if (auto origForOp = dyn_cast<scf::ForOp>(op))
      opList.push_back(op);
  }
  DenseSet<Operation *> regionsWithChannels;
  collectRegionsWithChannels(channels, regionsWithChannels);
  ReuseConfig config;
  DenseMap<unsigned, std::vector<Channel *>> bufferIdToChannels;
  for (auto *ch : orderedChannels) {
    Operation *allocOp;
    if (ch->channelKind == DataChannelKind::TMEMAlloc) {
      ttng::TmemAllocChannel *tmemChannel =
          static_cast<ttng::TmemAllocChannel *>(ch);
      allocOp = tmemChannel->allocOp;
    } else {
      AllocChannel *smemChannel = static_cast<AllocChannel *>(ch);
      allocOp = smemChannel->allocOp;
    }
    if (auto bufferId = allocOp->getAttrOfType<IntegerAttr>("buffer.id")) {
      bufferIdToChannels[bufferId.getInt()].push_back(ch);
      LLVM_DEBUG({
        LDBG("\nchannel with allocOp: " << static_cast<int>(ch->channelKind)
                                        << " " << ch->uniqID << " ");
        allocOp->dump();
      });
    } else
      assert(false);
  }
  for (auto kv : bufferIdToChannels) {
    // A collapsed both-endpoints-subtiled channel is the sole channel under its
    // buffer.id (its numTiles per-tile allocs were folded into one AllocChannel
    // in collectAllocChannels), but it still needs the reuse-group machinery:
    // the in-body per-tile slot rotation (getOrComputeSubtiledSlot fires only
    // for reuseGrp >= 0) and the numTiles loop-counter stride
    // (getReuseGroupStride). Form a degenerate size-1 group for it -- including
    // at buffer.copy == 1 (the DP=1 both-subtiled epilogue), where the collapse
    // to a single physical staging slot is what avoids the SMEM OOM.
    bool size1Subtiled =
        kv.second.size() == 1 && channelIsCollapsedBothSubtiled(kv.second[0]);
    if (kv.second.size() > 1) {
      // If all channels reference the same alloc op, they are lifecycle
      // phases of one buffer, not distinct buffers reusing memory.
      Operation *firstAlloc;
      if (kv.second[0]->channelKind == DataChannelKind::TMEMAlloc)
        firstAlloc =
            static_cast<ttng::TmemAllocChannel *>(kv.second[0])->allocOp;
      else
        firstAlloc = static_cast<AllocChannel *>(kv.second[0])->allocOp;
      bool allSameAlloc = llvm::all_of(kv.second, [&](Channel *ch) {
        Operation *alloc =
            (ch->channelKind == DataChannelKind::TMEMAlloc)
                ? static_cast<ttng::TmemAllocChannel *>(ch)->allocOp
                : static_cast<AllocChannel *>(ch)->allocOp;
        return alloc == firstAlloc;
      });
      if (allSameAlloc)
        continue;
    } else if (!size1Subtiled) {
      continue;
    }

    ReuseGroup group;
    // make sure the channel without buffer.offset is the first one (i.e the
    // representative channel)
    std::vector<Channel *> ordered(kv.second);
    std::stable_partition(ordered.begin(), ordered.end(), [](Channel *ch) {
      auto bufferOffset =
          ch->getAllocOp()->getAttrOfType<IntegerAttr>("buffer.offset");
      if (bufferOffset)
        return false;
      return true;
    });
    group.channels = ordered;
    LDBG("ReuseGroup with size "
         << kv.second.size() << " buffer.id " << kv.first
         << (size1Subtiled ? " (subtiled)" : "") << "\n");
    config.groups.push_back(group);
  }
  // Merge consumer groups for channels in the same reuse group.
  // All channels in a reuse group share a barrier, so they must be processed
  // together in insertAsyncComm to produce a single barrier_expect + wait.
  // Check whether two channels have the same full set of consumers.
  // TMEMAlloc channels are skipped because getDstOps() is not safe to call on
  // isOperandD channels, and TMEMAlloc always has a single consumer so the
  // getDstOp() equality check alone is sufficient.
  auto haveMatchingConsumers = [](Channel *a, Channel *b) -> bool {
    if (a->channelKind == DataChannelKind::TMEMAlloc)
      return true;
    SmallVector<Operation *> aDsts, bDsts;
    a->getDstOps(aDsts);
    b->getDstOps(bDsts);
    // getDstOps returns empty for base Channel (single consumer) —
    // in that case the caller's getDstOp() check is sufficient.
    if (aDsts.empty() && bDsts.empty())
      return true;
    if (aDsts.size() != bDsts.size())
      return false;
    llvm::sort(aDsts, [](Operation *x, Operation *y) { return x < y; });
    llvm::sort(bDsts, [](Operation *x, Operation *y) { return x < y; });
    return aDsts == bDsts;
  };

  DenseSet<Channel *> mergedChannels;
  for (auto &group : config.groups) {
    if (group.channels.size() <= 1)
      continue;
    Channel *rep = group.channels[0];
    for (size_t i = 1; i < group.channels.size(); i++) {
      Channel *ch = group.channels[i];
      if (ch->relation.second != rep->relation.second)
        continue;
      if (ch->getDstOp() != rep->getDstOp())
        continue;
      // Also check that the full consumer sets match.
      // getDstOp() only returns the first consumer, but channels can have
      // multiple consumers (e.g., B feeds both MMA_0 and MMA_1).
      // Only merge when ALL consumers are the same.
      if (!haveMatchingConsumers(ch, rep))
        continue;
      // Skip if either producer is an MMAv5 op: commit handling for
      // MMA-produced TMEM channels doesn't work when fused into one group.
      //
      // Even once supported we will need to prove that the MMA op dominates
      // the other op in program order.
      if (isa<ttng::MMAv5OpInterface>(ch->getSrcOp()) ||
          isa<ttng::MMAv5OpInterface>(rep->getSrcOp()))
        continue;
      // Only merge TMA-produced channels with other TMA-produced channels.
      // This is because otherwise the barriers cannot be "fused" properly
      // as one step is async.
      //
      // To support this we need to prove the TMA op dominates the non-TMA op
      // in program order.
      bool chIsTMA = findTMAProducer(ch);
      bool repIsTMA = findTMAProducer(rep);
      if (chIsTMA != repIsTMA)
        continue;
      channelsGroupedByConsumers[rep].push_back(ch);
      channelsGroupedByConsumers.erase(ch);
      mergedChannels.insert(ch);
    }
  }

  orderedChannels.erase(
      llvm::remove_if(orderedChannels,
                      [&](Channel *ch) { return mergedChannels.count(ch); }),
      orderedChannels.end());

  // Condition checking for reuse groups (see ReuseGroups.md):
  //  - A1 (SMEM circular reuse): a multi-buffered group must have numCopies > 1
  //    and all producers/consumers of its logical buffers in one basic block,
  //    otherwise the shared accumCnt staggering is ill-defined. The memory
  //    planner has already committed to aliasing these buffers, so a violation
  //    is a hard error rather than a silent fallback.
  //  - A2 (2-buffer) / A3 (N-buffer) single-copy sync are verified at use in
  //    insertAsyncComm (verifyReuseGroup2 / the inline N-buffer path).
  for (unsigned i = 0; i < config.getGroupSize(); ++i) {
    auto *group = config.getGroup(i);
    if (group->channels.empty())
      continue;
    if (group->channels[0]->getNumBuffers() > 1 && !verifyReuseGroup1(group))
      return funcOp.emitError(
          "SMEM circular reuse group is ill-formed: a multi-buffered reuse "
          "group requires all producers/consumers of its logical buffers to be "
          "in the same basic block");
  }

  appendAccumCntsForOps(asyncTaskTopOps, channels, regionsWithChannels,
                        &config);
  LLVM_DEBUG({
    LDBG("\n\nafter appendAccumCntsForOps");
    funcOp.dump();
  });
  // Step 4.5: Collect TMA staging reuse info before createBufferForAllocs
  // rewrites the alloc ops (which would lose the local_store users).
  struct StagingReuseInfo {
    unsigned targetBufferId;
    unsigned stagingBufferId;
    AsyncTaskId drainedStoreTask;
    Operation *firstStore;
  };
  SmallVector<StagingReuseInfo> stagingReuseInfos;
  funcOp.walk([&](ttg::LocalAllocOp allocOp) {
    auto reuseAttr =
        allocOp->getAttrOfType<IntegerAttr>("allocation.reuseTarget");
    auto stagingAttr = allocOp->getAttrOfType<IntegerAttr>("buffer.tmaStaging");
    auto bufferIdAttr = allocOp->getAttrOfType<IntegerAttr>("buffer.id");
    if (!reuseAttr || !stagingAttr || !bufferIdAttr)
      return;
    // Find the first local_store user and the task that launches the TMA store.
    Operation *firstStore = nullptr;
    SmallVector<AsyncTaskId> drainedStoreTasks;
    for (auto *user : allocOp->getUsers()) {
      if (isa<ttg::LocalStoreOp>(user)) {
        if (!firstStore || user->isBeforeInBlock(firstStore))
          firstStore = user;
      }
      if (isa<ttng::AsyncTMACopyLocalToGlobalOp, ttng::AsyncTMAReduceOp>(
              user)) {
        auto taskIds = getAsyncTaskIds(user);
        drainedStoreTasks.append(taskIds.begin(), taskIds.end());
      }
    }
    if (!firstStore || drainedStoreTasks.empty() ||
        !llvm::all_of(drainedStoreTasks, [&](AsyncTaskId task) {
          return task == drainedStoreTasks.front();
        })) {
      LDBG("Step 4.5: staging alloc has reuseTarget="
           << reuseAttr.getInt()
           << " but does not have one local_store/drained-store task");
      return;
    }
    stagingReuseInfos.push_back({(unsigned)reuseAttr.getInt(),
                                 (unsigned)bufferIdAttr.getInt(),
                                 drainedStoreTasks.front(), firstStore});
    LDBG("Step 4.5: collected staging reuse: target buffer.id="
         << reuseAttr.getInt() << " firstStore found");
  });
  LDBG("Step 4.5: collected " << stagingReuseInfos.size()
                              << " staging reuse entries");

  // Step 5: Create buffers. An array of buffers for each channel.
  DenseMap<Channel *, Value> bufferMap =
      createBufferForAllocs(channelsGroupedByProducers, channels, funcOp,
                            &config, regionsWithChannels);
  LLVM_DEBUG({
    LDBG("\n\nafter createBuffer");
    funcOp.dump();
  });

  // Step 6: Lower the loads. Local copy ops for non-load
  // producers should have been handled prior.
  DenseMap<Channel *, std::pair<Operation *, Operation *>> copyOpMap;

  // Step 7: Create tokens. A set of tokens for each group of channels for
  // each channel.
  DenseMap<Channel *, DenseMap<int, Value>> barrierAllocMap;
  DenseMap<Channel *, CommChannel> tokenMap;
  createToken(channelsGroupedByConsumers, orderedChannels, funcOp, copyOpMap,
              tokenMap, &config);
  LLVM_DEBUG({
    LDBG("\n\nafter createToken");
    funcOp.dump();
  });

  // Step 7.5: Insert a cross-tile WAR barrier for TMA staging SMEM reuse.
  //
  // TMA-staging buffers alias operand SMEM
  // (allocation.reuseTarget, realized later by mergeStagingReuseIntoHost). In a
  // persistent (outer-tile) loop the *next* tile's operand load must not
  // overwrite that SMEM until the *previous* tile's staging TMA store has
  // finished reading it. The host operand buffer's own empty barrier is
  // released by its MMA consumer (which finishes before the staging store), and
  // it cannot carry an extra release from the task draining the staging buffer
  // — that task can have a different warp count than the MMA task, which trips
  // the `consumerWarps == nWarps` assert in WSLowerToken. So emit a dedicated,
  // single-buffered cross-partition token (mirroring the TLX `k_empties`
  // pattern): the load task acquires it at the top of the persistent outer loop
  // (before the operand loads); the drained-store task releases it at the
  // bottom (after the staging stores, which have already drained). The
  // acquire/release are loop-carried (phase derived from the outer induction
  // variable), so the edge serializes load(tile N+1) after staging-store(tile
  // N). The load and staging genuinely alias the same SMEM, so this
  // serialization removes no legitimate overlap.
  //
  // MUST run BEFORE Step 8 (insertAsyncComm), whose removeTokenfNotUsed cleanup
  // sweep would otherwise free the freshly-created token (it only has uses once
  // the acquire/release below are inserted).
  DenseSet<int> tokenGuardedIds;
  if (!stagingReuseInfos.empty()) {
    DenseMap<unsigned, Channel *> bufferIdToChannel;
    for (auto *ch : orderedChannels) {
      auto *allocOp = ch->getAllocOp();
      if (!allocOp)
        continue;
      if (auto attr = allocOp->getAttrOfType<IntegerAttr>("buffer.id"))
        bufferIdToChannel[attr.getInt()] = ch;
    }

    // Resolve every staging pair to its (outer loop, drained-store task, load
    // task). The task filling the staging allocation is not necessarily the
    // task draining it: FA forward has two computation tasks filling two output
    // stagings, while one epilogue-store task launches and waits for both TMA
    // stores. Releasing from the fill task would either reject the pair as
    // inconsistent or let the next tile overwrite SMEM while the store reads
    // it.
    // The cross-tile WAR token is intentionally coarse: a single
    // producer_acquire at the top of the outer-loop body (before *all* operand
    // loads) and a single consumer_release at the bottom (after *all* staging
    // stores) serialize tile N+1's loads behind tile N's staging stores. That
    // covers every aliasing pair *provided* they share one outer loop, one
    // drained-store task, and one load task. If a future kernel spreads staging
    // pairs across different tasks or loops, a single token cannot cover them
    // all, so detect that and skip rather than emit a barrier that silently
    // guards only one pair.
    //
    // Derive staging/load tasks from the *matched* entry (not from
    // stagingReuseInfos.front(), which may have been skipped above) so the
    // barrier's task IDs always agree with the selected outer loop.
    LoopLikeOpInterface outerLoop;
    AsyncTaskId drainedStoreTask = -1;
    AsyncTaskId loadTask = -1;
    unsigned matched = 0;
    bool consistent = true;
    SmallVector<int> guardedStagingIds;
    for (auto &info : stagingReuseInfos) {
      auto it = bufferIdToChannel.find(info.targetBufferId);
      if (it == bufferIdToChannel.end() || !it->second->getSrcOp())
        continue;
      LoopLikeOpInterface loop = getParentPersistentLoop(info.firstStore);
      if (!loop)
        continue;
      auto lTaskIds = getAsyncTaskIds(it->second->getSrcOp());
      if (lTaskIds.empty())
        continue;
      AsyncTaskId storeTask = info.drainedStoreTask;
      AsyncTaskId lTask = lTaskIds.front();
      if (matched == 0) {
        outerLoop = loop;
        drainedStoreTask = storeTask;
        loadTask = lTask;
      } else if (loop != outerLoop || storeTask != drainedStoreTask ||
                 lTask != loadTask) {
        consistent = false;
      }
      // The single cross-tile token guards every matched pair: both the
      // target operand buffer the next tile's loads overwrite and the staging
      // allocation the drained store reads.
      guardedStagingIds.push_back((int)info.targetBufferId);
      guardedStagingIds.push_back((int)info.stagingBufferId);
      ++matched;
    }

    if (matched && !consistent) {
      LDBG("Step 7.5: staging-reuse pairs span multiple outer loops / load / "
           "drained-store tasks; cross-tile WAR barrier not inserted "
           "(unhandled)");
    } else if (matched && outerLoop && loadTask == drainedStoreTask) {
      LDBG("Step 7.5: load and drained store share task "
           << loadTask << "; cross-tile WAR barrier not needed "
           << "(same-partition staging)");
    } else if (matched && outerLoop && loadTask != drainedStoreTask) {
      MLIRContext *ctx = funcOp.getContext();

      Block *outerBody = getPersistentLoopBody(outerLoop);
      // A `for` exposes its iteration count as the induction variable; a
      // `while` has none, so fall back to the AutoWS iteration counter carried
      // through its after region.
      Value iterIdx = outerLoop.getSingleInductionVar().value_or(Value());
      if (auto whileOp = dyn_cast<scf::WhileOp>(outerLoop.getOperation()))
        iterIdx = getWhileIterationCounter(whileOp);
      // A persistent tile loop whose K loop folded away has no inner loop and
      // is software-pipelined, so the token ops take the schedule of the ops
      // they bracket in their own task: the acquire the earliest (stage,
      // cluster) of the load task, the release the latest of the drained-store
      // task. Inserted first and last in the body, they precede and follow
      // every op of that task.
      bool noInnerLoop = !hasInnerLoop(outerLoop);
      Operation *acquireStageOp = nullptr, *releaseStageOp = nullptr;
      bool scheduledLoop = outerBody && noInnerLoop &&
                           outerLoop->hasAttr(tt::kScheduledMaxStageAttrName);
      auto schedOf = [](Operation *op) {
        auto stage = op->getAttrOfType<IntegerAttr>(tt::kLoopStageAttrName);
        auto cluster = op->getAttrOfType<IntegerAttr>(tt::kLoopClusterAttrName);
        return std::make_pair(stage.getInt(), cluster ? cluster.getInt() : 0);
      };
      if (scheduledLoop) {
        for (Operation &op : *outerBody) {
          if (!op.hasAttr(tt::kLoopStageAttrName))
            continue;
          auto tasks = getAsyncTaskIds(&op);
          if (llvm::is_contained(tasks, loadTask) &&
              (!acquireStageOp || schedOf(&op) < schedOf(acquireStageOp)))
            acquireStageOp = &op;
          if (llvm::is_contained(tasks, drainedStoreTask) &&
              (!releaseStageOp || !(schedOf(&op) < schedOf(releaseStageOp))))
            releaseStageOp = &op;
        }
      }
      if (!outerBody || !iterIdx ||
          (scheduledLoop && (!acquireStageOp || !releaseStageOp))) {
        LDBG("Step 7.5: could not derive persistent-loop iteration or stage; "
             "cross-tile WAR barrier not inserted (unhandled)");
      } else {
        // Create the synthetic reuse token at function entry.
        OpBuilder entryB(funcOp);
        entryB.setInsertionPointToStart(&funcOp.getBody().front());
        Value reuseToken = ttnvws::CreateTokenOp::create(
            entryB, funcOp.getLoc(), /*numBuffers=*/1,
            ttnvws::TokenLoadType::LocalStoreOp);

        // producer_acquire (load task) at the top of the outer loop body. The
        // phase must flip once per outer iteration, so feed
        // getBufferIdxAndPhase a 0-based iteration counter. Normalize as (iv -
        // lb) / step rather than the raw induction variable so the parity is
        // correct for any lower bound / step; when the loop is already
        // normalized (lb=0, step=1 -- the AutoWS persistent case, whose body
        // carries the real tile id separately) this is just the induction
        // variable and the extra arith is folded away.
        Operation *firstBodyOp = &outerBody->front();
        OpBuilderWithAsyncTaskIds acqBuilder(firstBodyOp);
        acqBuilder.setInsertionPoint(firstBodyOp);
        acqBuilder.setAsynTaskIdsFromArray({loadTask});
        if (acquireStageOp)
          acqBuilder.setLoopScheduleInfoFromOp(acquireStageOp);
        Location acqLoc = firstBodyOp->getLoc();
        if (auto forOp = dyn_cast<scf::ForOp>(outerLoop.getOperation())) {
          APInt lbVal, stepVal;
          bool lbIsZero =
              matchPattern(forOp.getLowerBound(), m_ConstantInt(&lbVal)) &&
              lbVal.isZero();
          bool stepIsOne =
              matchPattern(forOp.getStep(), m_ConstantInt(&stepVal)) &&
              stepVal.isOne();
          if (!lbIsZero || !stepIsOne) {
            Value rel = acqBuilder.createWithAsyncTaskIds<arith::SubIOp>(
                acqLoc, iterIdx, forOp.getLowerBound());
            iterIdx = acqBuilder.createWithAsyncTaskIds<arith::DivUIOp>(
                acqLoc, rel, forOp.getStep());
          }
        } else if (auto whileOp =
                       dyn_cast<scf::WhileOp>(outerLoop.getOperation())) {
          // The counter steps by one but may start anywhere.
          auto beforeArg = cast<BlockArgument>(
              whileOp.getConditionOp()
                  .getArgs()[cast<BlockArgument>(iterIdx).getArgNumber()]);
          Value init = whileOp.getInits()[beforeArg.getArgNumber()];
          if (!matchPattern(init, m_Zero()))
            iterIdx = acqBuilder.createWithAsyncTaskIds<arith::SubIOp>(
                acqLoc, iterIdx, init);
        }
        Value ivExt = iterIdx;
        if (!iterIdx.getType().isInteger(64))
          ivExt = acqBuilder.createWithAsyncTaskIds<arith::ExtUIOp>(
              acqLoc, acqBuilder.getIntegerType(64), iterIdx);
        auto idxPhase =
            getBufferIdxAndPhase(acqBuilder, acqLoc, ivExt, /*numBuffers=*/1);
        acqBuilder.createWithAsyncTaskIds<ttnvws::ProducerAcquireOp>(
            acqLoc, reuseToken, idxPhase.first, idxPhase.second,
            WSBarrierAttr::forDstTask(ctx, drainedStoreTask)
                .withGuardedBufferIds(ctx, guardedStagingIds)
                .build(ctx));

        // consumer_release at the bottom of the drained-store task, after its
        // TMA store waits have completed.
        Operation *term = outerBody->getTerminator();
        OpBuilderWithAsyncTaskIds relBuilder(term);
        relBuilder.setInsertionPoint(term);
        relBuilder.setAsynTaskIdsFromArray({drainedStoreTask});
        if (releaseStageOp)
          relBuilder.setLoopScheduleInfoFromOp(releaseStageOp);
        Value bufIdx = relBuilder.createWithAsyncTaskIds<arith::ConstantIntOp>(
            term->getLoc(), 0, 32);
        // With no inner loop, the store-wait reorder can move the last
        // stores' waits into the next iteration, past this release, so drain
        // the stores' reads here.
        if (noInnerLoop)
          relBuilder.createWithAsyncTaskIds<ttng::TMAStoreWaitOp>(
              term->getLoc(), /*pendings=*/0, /*read_only=*/true);
        relBuilder.createWithAsyncTaskIds<ttnvws::ConsumerReleaseOp>(
            term->getLoc(), reuseToken, bufIdx,
            WSBarrierAttr::forDstTask(ctx, loadTask)
                .withGuardedBufferIds(ctx, guardedStagingIds)
                .build(ctx));
        tokenGuardedIds.insert(guardedStagingIds.begin(),
                               guardedStagingIds.end());
        LDBG("Step 7.5: inserted cross-tile staging-reuse WAR barrier (load "
             << loadTask << " -> drained store " << drainedStoreTask << ")");
      }
    }
  }
  // Staging reuse in a loop without an inner loop that no token guards keeps
  // its own SMEM: mergeStagingReuseIntoHost skips staging without
  // allocation.reuseTarget. (Loops with an inner loop keep their behavior.)
  funcOp.walk([&](ttg::LocalAllocOp allocOp) {
    auto idAttr = allocOp->getAttrOfType<IntegerAttr>("buffer.id");
    if (!idAttr || !allocOp->hasAttr("allocation.reuseTarget") ||
        !allocOp->hasAttr("buffer.tmaStaging") ||
        tokenGuardedIds.contains(idAttr.getInt()))
      return;
    for (Operation *user : allocOp.getResult().getUsers()) {
      if (LoopLikeOpInterface loop = getParentPersistentLoop(user)) {
        if (!hasInnerLoop(loop)) {
          LDBG("Step 7.5: dropping unguarded staging reuse of buffer.id="
               << idAttr.getInt());
          allocOp->removeAttr("allocation.reuseTarget");
        }
        return;
      }
    }
  });

  // Step 8: add async communication ops (ProducerAcquire etc). Also lower
  // TMA loads.
  if (failed(insertAsyncComm(
          funcOp, channelsGroupedByConsumers, orderedChannels, tokenMap,
          barrierAllocMap, bufferMap, copyOpMap, regionsWithChannels, &config)))
    return failure();
  LLVM_DEBUG({
    LDBG("\n\nwith SyncOps");
    funcOp.dump();
  });

  injectChannelGraphOnWSBarrierEndpoints(funcOp, orderedChannels);

  // Prune any unnecessary barriers related to tgen05.commit
  fuseTcgen05CommitBarriers(funcOp);
  LLVM_DEBUG({
    LDBG("\n\nPruned tcgen05 commit barriers");
    funcOp.dump();
  });

  foldLocalLoads(funcOp);
  cleanupTmemTokens(funcOp);
  if (failed(replaceBufferReuse(funcOp, &config)))
    return failure();

  // Realize allocation.reuseTarget annotations from the memory planner:
  // rewrite TMA staging allocs into memdesc_reinterpret views of their
  // host allocs so AllocateSharedMemoryNv only sees the host (and the
  // planner's reuse accounting matches actual codegen footprint).
  mergeStagingReuseIntoHost(funcOp, orderedChannels);
  LLVM_DEBUG({
    LDBG("\n\nAfter mergeStagingReuseIntoHost");
    funcOp.dump();
  });

  lowerMultiTaskSubtiledRegions(funcOp);

  specializeRegion(funcOp, 0 /*requestedRegisters*/);
  LLVM_DEBUG({
    LDBG("\n\nwith specializeRegion");
    funcOp.dump();
  });
  return success();
}

#define GEN_PASS_DEF_NVGPUTESTWSCODEPARTITION
#include "nvidia/hopper/include/Transforms/Passes.h.inc"

class NVGPUTestWSCodePartitionPass
    : public impl::NVGPUTestWSCodePartitionBase<NVGPUTestWSCodePartitionPass> {
public:
  using impl::NVGPUTestWSCodePartitionBase<
      NVGPUTestWSCodePartitionPass>::NVGPUTestWSCodePartitionBase;

  void runOnFuncOp(triton::FuncOp funcOp) {
    // Disable code partitioning when numBuffers is 0.
    if (numBuffers > 0) {
      bool descriptorBuffersArePlanned = true;
      funcOp.walk([&](tt::DescriptorLoadOp load) {
        if (!load->hasOneUse()) {
          descriptorBuffersArePlanned = false;
          return;
        }
        Operation *user = *load->getUsers().begin();
        Operation *alloc = nullptr;
        if (auto store = dyn_cast<ttg::LocalStoreOp>(user))
          alloc = store.getDst().getDefiningOp();
        else if (auto localAlloc = dyn_cast<ttg::LocalAllocOp>(user))
          alloc = localAlloc;
        if (!alloc || !alloc->hasAttr("buffer.id"))
          descriptorBuffersArePlanned = false;
      });
      if (descriptorBuffersArePlanned &&
          failed(doConvertDescriptorLoadsToNVWS(funcOp))) {
        signalPassFailure();
        return;
      }
      if (failed(doCodePartition(funcOp, numBuffers))) {
        signalPassFailure();
        return;
      }
    }
    // Set NameLoc("accum_cnt") on ForOp block arguments whose corresponding
    // yield operand already has an "accum_cnt" NameLoc. This must be done at
    // the end because earlier steps may replace ForOps and lose block arg locs.
    funcOp.walk([&](LoopLikeOpInterface loop) {
      // The back-edge terminator is the last region's terminator: the body
      // scf.yield for scf.for, the "after" scf.yield for scf.while. Skip any
      // other loop-like op whose terminator is not an scf.yield.
      auto yieldOp = llvm::dyn_cast<scf::YieldOp>(
          loop.getOperation()
              ->getRegion(loop.getOperation()->getNumRegions() - 1)
              .front()
              .getTerminator());
      if (!yieldOp)
        return;
      unsigned numIterArgs = loop.getRegionIterArgs().size();
      for (unsigned i = 0; i < numIterArgs; ++i) {
        Value yieldVal = yieldOp.getOperand(i);
        if (auto nameLoc = llvm::dyn_cast<NameLoc>(yieldVal.getLoc())) {
          if (nameLoc.getName().getValue() == "accum_cnt") {
            auto arg = loop.getRegionIterArgs()[i];
            arg.setLoc(NameLoc::get(
                StringAttr::get(funcOp.getContext(), "accum_cnt")));
          }
        }
      }
    });
  }
  void runOnOperation() override {
    getOperation()->walk([&](triton::FuncOp funcOp) { runOnFuncOp(funcOp); });
    LLVM_DEBUG({
      LDBG("post pass");
      getOperation()->dump();
    });
    return;
  }
};

#define GEN_PASS_DEF_NVGPUTESTWSBUFFERALLOCATION
#include "nvidia/hopper/include/Transforms/Passes.h.inc"

class NVGPUTestWSBufferAllocationPass
    : public impl::NVGPUTestWSBufferAllocationBase<
          NVGPUTestWSBufferAllocationPass> {
public:
  using impl::NVGPUTestWSBufferAllocationBase<
      NVGPUTestWSBufferAllocationPass>::NVGPUTestWSBufferAllocationBase;

  void runOnFuncOp(triton::FuncOp funcOp) {
    if (failed(doConvertDescriptorLoadsToNVWS(funcOp))) {
      signalPassFailure();
      return;
    }
    if (failed(doBufferAllocation(funcOp))) {
      signalPassFailure();
      return;
    }
  }

  void runOnOperation() override {
    getOperation()->walk([&](triton::FuncOp funcOp) { runOnFuncOp(funcOp); });
  }
};

} // namespace mlir
