#include "mlir/IR/Dominance.h"
#include "mlir/IR/Matchers.h"
#include "triton/Analysis/Utility.h"
#include "triton/Dialect/Triton/IR/DiscardableAttributes.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/Transforms/MMAv5PipelineUtility.h"
#include "triton/Dialect/TritonGPU/Transforms/Passes.h"
#include "triton/Dialect/TritonGPU/Transforms/PipeliningUtility.h"
#include "triton/Dialect/TritonGPU/Transforms/Schedule.h"
#include "triton/Dialect/TritonGPU/Transforms/Utility.h"
#include "triton/Dialect/TritonNvidiaGPU/IR/Dialect.h"
#include "triton/Tools/Sys/GetEnv.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/JSON.h"
#include <set>

#define DEBUG_TYPE "triton-loop-pipeline"
#define DBGS() (llvm::dbgs() << "[" DEBUG_TYPE "]: ")
#define LDBG(X) LLVM_DEBUG(DBGS() << X << "\n")

using namespace mlir;
namespace tt = mlir::triton;
namespace ttg = mlir::triton::gpu;
namespace ttng = mlir::triton::nvidia_gpu;
namespace mlir::triton::gpu {

//===----------------------------------------------------------------------===//
// scheduleLoops
//===----------------------------------------------------------------------===//

template <typename... OpTypes> static bool containsAny(scf::ForOp forOp) {
  WalkResult result = forOp.walk([&](Operation *op) {
    if (isa<OpTypes...>(op))
      return WalkResult::interrupt();
    return WalkResult::advance();
  });
  return result.wasInterrupted();
}

// Return true if the preconditions for pipelining the loop are met.
bool isSafeToPipeline(scf::ForOp forOp) {
  // Skip loop with distance > 1.
  if (loopHasDistGreaterThanOne(forOp))
    return false;
  // Don't pipeline outer loops.
  if (isOuterLoop(forOp))
    return false;
  // Skip loops with barriers, asserts or prints
  if (containsAny<ttg::BarrierOp, tt::GridDependencyWaitOp, tt::AssertOp,
                  tt::PrintOp>(forOp))
    return false;

  return true;
}

// Process an inner loop inside a warp-specialized loop. This validates
// the preconditions for finding the inner most loop.
void preprocesssWarpSpecializedInnerLoop(scf::ForOp &forOp, Builder &builder) {
  // Only update the innermost loop.
  if (!isOuterLoop(forOp)) {
    // Check that this is a loop that already ran loop scheduling once.
    // If so apply the same attribute to the inner loop.
    if (forOp->hasAttr(kScheduledMaxStageAttrName)) {
      forOp->setAttr(kWarpSpecializeAttrName, builder.getUnitAttr());
    }
  }
}

// Process the given function to propagate the warp-specialize attribute
// from the outer loop to the inner loops. This is done to enable the loop
// scheduler to run on the inner loops after we have finished warp
// specialization.
void preprocesssWarpSpecializedOuterLoop(scf::ForOp &forOp, Builder &builder) {
  if (!isOuterLoop(forOp))
    return;
  // We reuse the same attribute because nothing in the compiler depends on
  // it after loop scheduling as warp specialization is already done. In the
  // future we should make this more robust by using a separate attribute
  // to verify that the loop is already warp-specialized.
  bool hasWarpSpecializeAttr = forOp->hasAttr(kWarpSpecializeAttrName);
  if (hasWarpSpecializeAttr) {
    forOp.walk([&](scf::ForOp innerLoop) {
      preprocesssWarpSpecializedInnerLoop(innerLoop, builder);
    });
  }
}

// A dynamic-persistent warp-specialized loop remains an scf.while after code
// partitioning. Its nested scf.for loops still need to be rescheduled before
// software pipelining, just like the nested loops of an outer scf.for.
void preprocesssWarpSpecializedOuterLoop(scf::WhileOp whileOp,
                                         Builder &builder) {
  if (!whileOp->hasAttr(kWarpSpecializeAttrName))
    return;
  whileOp.walk([&](scf::ForOp innerLoop) {
    preprocesssWarpSpecializedInnerLoop(innerLoop, builder);
  });
}

void doLoopSchedulePreprocessing(ModuleOp moduleOp, Builder &builder) {
  // Process the given function to propagate the warp-specialize attribute
  // from the outer loop to the inner loops. This is done to enable the loop
  // scheduler to run on the inner loops after we have finished warp
  // specialization.
  //
  // To avoid issues with the first invocation, we only propagate the
  // attribute when the inner loop already has the max stage count.
  moduleOp.walk([&](scf::ForOp forOp) {
    preprocesssWarpSpecializedOuterLoop(forOp, builder);
  });
  moduleOp.walk([&](scf::WhileOp whileOp) {
    preprocesssWarpSpecializedOuterLoop(whileOp, builder);
  });
}

// Find dependencies with distance of 1. They will go to the next stage,
// but in the cluster before the current op.
void scheduleDistanceOneDependencies(scf::ForOp forOp,
                                     CoarseSchedule &schedule) {
  int numStages = schedule.getNumStages();

  // Mapping from the cluster to the cluster before it.
  DenseMap<CoarseSchedule::ClusterHash, CoarseSchedule::Cluster> dist1Cluster;
  for (auto &op : forOp.getBody()->without_terminator()) {
    if (!schedule.contains(&op))
      continue;
    auto [stage, cluster] = schedule[&op];
    // Can't schedule past the last stage.
    if (stage == numStages - 1)
      continue;
    for (Value operand : getNestedOperands(&op)) {
      if (auto arg = dyn_cast<BlockArgument>(operand)) {
        if (arg.getArgNumber() > 0 && arg.getOwner() == op.getBlock()) {
          auto yieldOp = op.getBlock()->getTerminator();
          Value v = yieldOp->getOperand(arg.getArgNumber() - 1);
          Operation *defOp = v.getDefiningOp();
          if (defOp && !schedule.contains(defOp)) {
            if (isa<tt::LoadOp>(defOp)) {
              // Exception: Schedule loads with a distance of 1 together
              // with the current op.
              schedule.insertIfAbsent(defOp, stage, cluster);
              schedule.insertDepsOfOp(defOp, stage, cluster,
                                      /*includeArg=*/true,
                                      /*insertIfEarlier=*/true);
            } else {
              CoarseSchedule::ClusterHash clusterHash =
                  CoarseSchedule::hashCluster(cluster);
              if (!dist1Cluster.contains(clusterHash)) {
                dist1Cluster[clusterHash] =
                    schedule.clusters.newBefore(cluster);
              }
              schedule.insertIfAbsent(defOp, stage + 1,
                                      dist1Cluster[clusterHash]);
              schedule.insertDepsOfOp(defOp, stage + 1,
                                      dist1Cluster[clusterHash],
                                      /*includeArg=*/true,
                                      /*includeIfEarlier=*/true);
            }
          }
        }
      }
    }
  }
}

void scheduleRemainingToLastStage(scf::ForOp forOp, CoarseSchedule &schedule,
                                  CoarseSchedule::Cluster afterPrologue) {
  int numStages = schedule.getNumStages();
  // Assign the rest of the ops to the last stage.
  // Take care of the ordering of the ops - uses cannot be scheduled to the
  // cluster before the definition.
  DenseMap<Operation *, CoarseSchedule::Cluster> opToCluster;
  for (auto &op : forOp.getBody()->without_terminator()) {
    if (!schedule.contains(&op)) {
      opToCluster[&op] = afterPrologue;
    }
  }
  SmallVector<Operation *> queue;
  for (auto [op, stage, cluster] : schedule.getOpsInOrder(forOp)) {
    // We really only care about the producers from the last stage.
    // Others will be scheduled before these ops anyway.
    if (stage == numStages - 1) {
      queue.push_back(op);
    }
  }
  while (!queue.empty()) {
    Operation *op = queue.pop_back_val();
    for (auto user : op->getUsers()) {
      if (opToCluster.contains(user)) {
        CoarseSchedule::Cluster userCluster = opToCluster[user];
        CoarseSchedule::Cluster opCluster;
        if (schedule.contains(op))
          opCluster = schedule[op].second;
        else
          opCluster = opToCluster[op];
        if (*userCluster < *opCluster) {
          opToCluster[user] = opCluster;
          queue.push_back(user);
        }
      }
    }
  }
  for (auto [op, cluster] : opToCluster) {
    schedule.insert(op, numStages - 1, cluster);
  }
}

namespace {
bool hasLatenciesAssigned(scf::ForOp forOp,
                          const DenseMap<Operation *, int> &opLatency) {
  for (auto &op : forOp.getBody()->without_terminator()) {
    if (opLatency.contains(&op))
      return true;
  }
  return false;
}

// Determine the chain of dots in the given set of users for a dot.
std::tuple<SmallVector<ttng::MMAv5OpInterface>, bool>
computeDotChain(ttng::MMAv5OpInterface dotOp,
                DenseSet<ttng::MMAv5OpInterface> &seenDots) {
  SmallVector<ttng::MMAv5OpInterface> chain;
  std::optional<ttng::MMAv5OpInterface> nextDotOp = dotOp;
  while (nextDotOp.has_value()) {
    ttng::MMAv5OpInterface activeDotOp = nextDotOp.value();
    chain.push_back(activeDotOp);
    seenDots.insert(activeDotOp);
    nextDotOp = std::nullopt;
    DenseSet<Operation *> seenOps;
    SmallVector<Operation *> users;
    auto addUsers = [&](Operation *op) {
      for (mlir::Value result : op->getResults()) {
        for (auto user : result.getUsers()) {
          if (!user || seenOps.count(user))
            continue;
          // When a value flows into an scf.if via scf.yield, follow the
          // data flow back to the parent scf.if's results so the BFS can
          // continue to downstream users (e.g. the next MMA op).
          if (auto yieldOp = dyn_cast<scf::YieldOp>(user)) {
            if (auto ifOp = dyn_cast<scf::IfOp>(yieldOp->getParentOp())) {
              if (!seenOps.count(ifOp))
                users.push_back(ifOp);
            }
            continue;
          }
          users.push_back(user);
        }
      }
    };
    addUsers(activeDotOp);
    while (!users.empty()) {
      auto nextOp = users.pop_back_val();
      if (auto newDotOp = dyn_cast<ttng::MMAv5OpInterface>(nextOp)) {
        if (seenDots.count(newDotOp)) {
          // Already seen dot, not support
          return {chain, false};
        }
        if (nextDotOp.has_value() && nextDotOp != newDotOp) {
          // Not a linear chain
          return {chain, false};
        }
        nextDotOp = newDotOp;
      } else {
        seenOps.insert(nextOp);
        addUsers(nextOp);
      }
    }
  }
  return {chain, true};
}

// Determine the chain of independent dot ops that are present in the body
// of the loop. This will be used to influence the cluster decisions for placing
// the dot ops at a maximum distance from each other. This returns a "success"
// value with the following possible reasons for failure:
// 1. The loop has <= 1 chain of dot ops. This is not helpful for scheduling
// decisions.
// 2. All dots are independent (longest chain is length 1). This is not helpful
// for scheduling decisions.
// 3. The chain of dots is not a line (e.g. A->B and A->C or A->C and B->C).
// This case is too complicated
//    to currently suppport.
// 4. A dot is gated under additional control flow. This is not currently
// supported.
// 5. Any type of dot is present that is not a MMAv5OpInterface.
std::tuple<SmallVector<SmallVector<ttng::MMAv5OpInterface>>, bool>
determineIndependentDotChains(scf::ForOp forOp, int maxStages) {
  DenseSet<ttng::MMAv5OpInterface> seenDots;
  SmallVector<SmallVector<ttng::MMAv5OpInterface>> dotChains;
  for (auto &op : forOp.getBody()->without_terminator()) {
    if (auto mmaOp = dyn_cast<ttng::MMAv5OpInterface>(op)) {
      if (seenDots.count(mmaOp)) {
        // If we have already seen this Dot then we can just skip
        // forward in program order. computeDotChain will detect
        // any non-chain patterns.
        continue;
      }
      auto [dotChain, success] = computeDotChain(mmaOp, seenDots);
      if (!success) {
        return {dotChains, false};
      }
      dotChains.push_back(dotChain);
    } else if (isa<tt::DotOpInterface>(op)) {
      // Cluster decisions require MMAv5OpInterface
      return {dotChains, false};
    } else if (isa<scf::IfOp, scf::ForOp>(op)) {
      // Exit with unsupported control flow.
      bool found = false;
      op.walk([&](tt::DotOpInterface op) {
        found = true;
        // Interrupt the walk early if found
        return mlir::WalkResult::interrupt();
      });
      if (found) {
        return {dotChains, false};
      }
    }
  }
  if (dotChains.size() < 2) {
    // Only 1 chain, ignore.
    return {dotChains, false};
  }
  size_t maxChainLength = 0;
  for (auto &chain : dotChains) {
    maxChainLength = std::max(maxChainLength, chain.size());
  }
  // Require all chains to be length 2 for now so the math
  // will always work. In general the allocation strategy
  // that we have chosen will always work so long as
  // num_dots - (maxChainLength - 1)) and num_dots are
  // coprime. However, finding the starting points is complicated
  // unless maxChainLength = 2.
  if (maxChainLength != 2) {
    return {dotChains, false};
  }
  if (maxChainLength > maxStages) {
    // Not enough stages to schedule the dots.
    return {dotChains, false};
  }
  return {dotChains, true};
}

CoarseSchedule scheduleKeyOpsMetaWS(scf::ForOp forOp,
                                    const DenseMap<Operation *, int> &opLatency,
                                    int defaultNumStages) {
  // TODO(njriasan): Refactor this so we can more easily share code with
  // upstream. This is currently a complete split to enable proper debugging.
  llvm::MapVector<Operation *, int> opToStage;
  // Find terminator for later reference
  auto terminator = cast<scf::YieldOp>(forOp.getBody()->getTerminator());
  // Determine all operations that have a non-zero latency
  SmallVector<Operation *> latOps;
  for (auto &op : forOp.getBody()->without_terminator()) {
    if (opLatency.count(&op))
      latOps.push_back(&op);
  }
  // If no latency ops, nothing to schedule
  if (latOps.empty())
    return CoarseSchedule(0);

  // Determine the minimum distance value that will exist for normalizing
  // the result. This is based on the lowest latency value that is present
  // in opLatency and used in this kernel.
  //
  // Note: opLatency may be shared across multiple functions, at least in
  // the lit tests, so we are conservative and actually traverse the graph
  // instead.
  DenseMap<Operation *, int> minDistanceMap;
  std::function<int(Operation *)> computeMinimumDistance =
      [&](Operation *op) -> int {
    auto it = minDistanceMap.find(op);
    if (it != minDistanceMap.end())
      return it->second;
    // Compute min distance among all users that are inside the loop body
    int minDist = INT_MAX;
    for (Operation *user : op->getUsers()) {
      // Only consider users inside the same block and not the terminator
      Operation *inBlockUser = forOp.getBody()->findAncestorOpInBlock(*user);
      if (!inBlockUser || inBlockUser == terminator)
        continue;
      int distUser = computeMinimumDistance(inBlockUser);
      minDist = std::min(minDist, distUser);
    }
    int lat = 0;
    if (opLatency.count(op))
      lat = opLatency.lookup(op);
    // Only return the latency for the current op if minDist is INT_MAX
    int d = (minDist == INT_MAX) ? lat : minDist;
    minDistanceMap[op] = d;
    return d;
  };
  int minDistance = INT_MAX;
  for (Operation *latOp : latOps) {
    minDistance = std::min(minDistance, computeMinimumDistance(latOp));
  }
  // Default to already normalized if we didn't find a distance.
  if (minDistance == INT_MAX)
    minDistance = 0;

  // Schedule parallel dot pattern.
  int maxStages = getNumStagesOrDefault(forOp, defaultNumStages);
  int maxPossibleDistance = maxStages - 1 + minDistance;
  // Compute the longest path to the yield for each operation reachable
  // from any latency operation. We also use this to embed stage information
  // for mmas.
  DenseMap<Operation *, int> distance;
  // Track the MMA cluster information for the independent dot chain path.
  // If success=True every dot will be assigned to a chain (and therefore
  // every dot will populate the clusterMap).
  DenseMap<Operation *, int> clusterMap;
  auto [chains, success] = determineIndependentDotChains(forOp, maxStages);
  size_t numDots = 0;
  SmallVector<int> maxClusterPerDistance(maxPossibleDistance + 1, -1);
  if (success) {
    size_t maxChainLength = 0;
    for (auto &chain : chains) {
      maxChainLength = std::max(maxChainLength, chain.size());
      numDots += chain.size();
    }
    // Assign each chain in order. Any time we wrap around to the
    // next stage we assign that op to a later stage. When we can
    // get the same dot distance with a later stage (but an earlier cluster),
    // then we will.
    int startingOffset = 0;
    int incrementValue = (numDots - (maxChainLength - 1));
    for (auto &chain : chains) {
      int lastOffset = startingOffset - incrementValue;
      // Distance is maxStage - stage.
      // We initialize the distance to (chain_length - 1)
      // and decrement to 0.
      // Note the max stage is numStages - 1.
      int currDistance = (chain.size() - 1) + minDistance;
      for (auto &op : chain) {
        int nextOffset = (lastOffset + incrementValue) % numDots;
        if (nextOffset < lastOffset) {
          currDistance--;
        }
        // Update the distance to impact the stage of the MMA
        // and its dependent operations.
        distance[op] = currDistance;
        // Use mmaClusters to encode the ordering of the underlying clusters.
        // This alters the simple heuristic later that cluster = max_stages -
        // stage. To address this we leverage the follow details:
        //
        // 1. Every MMA operand will be at a distance >= MMA distance.
        //    This is because the calculation for distance is distance + .
        // 2. Every user will be at a distance <= MMA distance. This is because
        //    the only ops that have defined distance are MMAs and loads. Since
        //    MMAs are ordered (and guarenteed to be at a smaller distance), the
        //    only way the distance could increase is if the MMA is an input to
        //    to the load, requiring it to be either address, offset, or mask,
        //    all of which are non-sense.
        //
        // As a result, when analyzing distance. We can safely assign each op to
        // a cluster based on its distance as well as already assigned clusters.
        // Anything that comes after an MMA (e.g. no known cluster) but has a
        // computed distance placed in the last cluster for a given stage.
        clusterMap[op] = nextOffset;
        maxClusterPerDistance[currDistance] =
            std::max(maxClusterPerDistance[currDistance], nextOffset);
        lastOffset = nextOffset;
      }
      startingOffset += maxChainLength;
    }
  }
  // Initialize the cluster information for anything
  // not covered by the dots.
  int offset = 0;
  // Assign ops to the clusters in reverse-stage order;
  // ops with higher stage numbers are assigned first. This way we will
  // end up with roughly reverse program order in the clusters.
  for (int i = 0; i <= maxPossibleDistance; i++) {
    if (maxClusterPerDistance[i] == -1) {
      maxClusterPerDistance[i] = numDots + offset++;
    }
  }

  DominanceInfo domInfo(forOp);
  // The return value is a tuple of <distance, cluster number>.
  // If the cluster number is -1, then the op will eventually be
  // assigned to the last cluster of its decided stage.
  std::function<std::tuple<int, int>(Operation *)> computeDistance =
      [&](Operation *op) -> std::tuple<int, int> {
    auto it = distance.find(op);
    if (it != distance.end()) {
      int cluster = -1;
      auto clusterInfo = clusterMap.find(op);
      if (clusterInfo != clusterMap.end()) {
        cluster = clusterInfo->second;
      }
      return {it->second, cluster};
    }
    // Compute max distance among all users that are inside the loop body
    int maxDist = -1;
    int currCluster = -1;
    for (Operation *user : op->getUsers()) {
      // Only consider users inside the same block and not the terminator
      Operation *inBlockUser = forOp.getBody()->findAncestorOpInBlock(*user);
      if (!inBlockUser || inBlockUser == terminator)
        continue;
      auto [distUser, clusterUser] = computeDistance(inBlockUser);
      if (distUser > maxDist)
        maxDist = distUser;
    }
    int lat = 0;
    if (opLatency.count(op))
      lat = opLatency.lookup(op);
    // If an op has no users (maxDist == -1) but has latency, we include its
    // latency otherwise it contributes 0 to the distance.
    //
    // The maximum distance allowed is the maxmium number of stages.
    int d = std::min(lat + (maxDist < 0 ? 0 : maxDist), maxPossibleDistance);
    distance[op] = d;
    int c = -1;
    // We must always be scheduled as early as our earliest user for the same
    // distance. If we are at a larger distance (e.g. earlier stage), then we
    // can/should be scheduled to a later cluster. Default to -1 here.
    if (d == maxDist) {
      if (currCluster == -1) {
        c = currCluster;
      } else {
        currCluster = std::min(c, currCluster);
      }
    }
    if (c != -1) {
      clusterMap[op] = c;
    }
    return {d, c};
  };

  // Compute distances for all latency-starting ops
  int maxDistance = 0;
  for (Operation *latOp : latOps) {
    auto [d, _] = computeDistance(latOp);
    if (d > maxDistance)
      maxDistance = d;
  }

  // Assign stage to each op reachable from a latency op
  for (auto [op, dist] : distance) {
    // We only schedule ops that are downstream of a latency op
    // (had a non-negative distance due to a latency op).
    if (dist >= 0)
      opToStage[op] = maxDistance - dist;
  }
  auto stages = llvm::make_second_range(opToStage);
  int maxStage = *llvm::max_element(stages);
  int droppedStages = maxPossibleDistance - maxDistance;
  int maxIndex = 0;
  int minIndex =
      maxClusterPerDistance[(maxClusterPerDistance.size() - 1) - droppedStages];
  // Calculate the min/max cluster index to avoid wasted empty clusters.
  // This is mostly to avoid divergence with upstream.
  for (auto [op, stage] : opToStage) {
    auto mappedClusterIdx = clusterMap.find(op);
    int clusterIdx;
    if (mappedClusterIdx != clusterMap.end()) {
      clusterIdx = mappedClusterIdx->second;
    } else {
      auto dist = maxDistance - stage;
      clusterIdx = maxClusterPerDistance[dist];
    }
    minIndex = std::min(minIndex, clusterIdx);
    maxIndex = std::max(maxIndex, clusterIdx);
  }
  int numClusters = maxIndex - minIndex + 1;
  CoarseSchedule schedule(maxStage + 1);
  SmallVector<CoarseSchedule::Cluster> clusters(numClusters);
  for (int i = 0; i < numClusters; i++) {
    clusters[i] = schedule.clusters.newAtBack();
  }

  for (auto [op, stage] : opToStage) {
    auto mappedClusterIdx = clusterMap.find(op);
    int clusterIdx;
    if (mappedClusterIdx != clusterMap.end()) {
      clusterIdx = mappedClusterIdx->second;
    } else {
      auto dist = maxDistance - stage;
      clusterIdx = maxClusterPerDistance[dist];
    }
    schedule.insert(op, stage, clusters[clusterIdx - minIndex]);
  }

  // Move `scf.if` ops in the current schedule (forward slice of the latency
  // ops) into a new epilogue cluster at the end of the schedule, pushing them
  // as close to the end of the loop body as possible.
  CoarseSchedule::Cluster epilogue = schedule.clusters.newAtBack();
  for (auto [op, stage] : opToStage) {
    auto ifOp = dyn_cast<scf::IfOp>(op);
    if (!ifOp)
      continue;
    // If the `scf.if` op itself is a latency op, skip it.
    if (opLatency.contains(ifOp))
      continue;
    // Ensure this does not create scheduling conflicts by ensuring the forward
    // slice of the `scf.if` does not contain ops that are already scheduled, as
    // this will cause the `scf.if` to be scheduled after its dependents.
    SetVector<Operation *> slice;
    getForwardSlice(ifOp, &slice);
    if (llvm::any_of(slice, [&](Operation *op) { return opToStage.count(op); }))
      continue;
    schedule.insert(ifOp, stage, epilogue);
  }
  return schedule;
}

CoarseSchedule
scheduleKeyOpsUpstream(scf::ForOp forOp,
                       const DenseMap<Operation *, int> &opLatency) {
  llvm::MapVector<Operation *, int> opToStage;
  // Find terminator for later reference
  auto terminator = cast<scf::YieldOp>(forOp.getBody()->getTerminator());
  // Determine all operations that have a non-zero latency
  SmallVector<Operation *> latOps;
  for (auto &op : forOp.getBody()->without_terminator()) {
    if (opLatency.contains(&op))
      latOps.push_back(&op);
  }
  // If no latency ops, nothing to schedule
  if (latOps.empty())
    return CoarseSchedule(0);

  DominanceInfo domInfo(forOp);
  // Compute the longest path to the yield for each operation reachable
  // from any latency operation.
  DenseMap<Operation *, int> distance;
  std::function<int(Operation *)> computeDistance = [&](Operation *op) -> int {
    auto it = distance.find(op);
    if (it != distance.end())
      return it->second;
    // Compute max distance among all users that are inside the loop body
    int maxDist = -1;
    for (Operation *user : op->getUsers()) {
      // Only consider users inside the same block and not the terminator
      Operation *inBlockUser = forOp.getBody()->findAncestorOpInBlock(*user);
      if (!inBlockUser || inBlockUser == terminator)
        continue;
      int distUser = computeDistance(inBlockUser);
      if (distUser > maxDist)
        maxDist = distUser;
    }
    int lat = 0;
    if (opLatency.contains(op))
      lat = opLatency.lookup(op);
    // If an op has no users (maxDist == -1) but has latency, we include its
    // latency otherwise it contributes 0 to the distance.
    int d = lat + (maxDist < 0 ? 0 : maxDist);
    distance[op] = d;
    return d;
  };

  // Compute distances for all latency-starting ops
  int maxDistance = 0;
  for (Operation *latOp : latOps) {
    int d = computeDistance(latOp);
    if (d > maxDistance)
      maxDistance = d;
  }

  // Assign stage to each op reachable from a latency op
  for (auto [op, dist] : distance) {
    // We only schedule ops that are downstream of a latency op
    // (had a non-negative distance due to a latency op).
    if (dist >= 0)
      opToStage[op] = maxDistance - dist;
  }

  auto stages = llvm::make_second_range(opToStage);
  int maxStage = *llvm::max_element(stages);
  CoarseSchedule schedule(maxStage + 1);
  SmallVector<CoarseSchedule::Cluster> clusters(maxStage + 1);
  for (int i = 0; i <= maxStage; i++) {
    clusters[i] = schedule.clusters.newAtBack();
  }
  // Assign ops to the clusters in reverse-stage order;
  // ops with higher stage numbers are assigned first. This way we will
  // end up with roughly reverse program order in the clusters.
  for (auto [op, stage] : opToStage)
    schedule.insert(op, stage, clusters[maxStage - stage]);

  // Move `scf.if` ops in the current schedule (forward slice of the latency
  // ops) into a new epilogue cluster at the end of the schedule, pushing them
  // as close to the end of the loop body as possible.
  CoarseSchedule::Cluster epilogue = schedule.clusters.newAtBack();
  for (auto [op, stage] : opToStage) {
    auto ifOp = dyn_cast<scf::IfOp>(op);
    if (!ifOp)
      continue;
    // If the `scf.if` op itself is a latency op, skip it.
    if (opLatency.contains(ifOp))
      continue;
    // Ensure this does not create scheduling conflicts by ensuring the forward
    // slice of the `scf.if` does not contain ops that are already scheduled, as
    // this will cause the `scf.if` to be scheduled after its dependents.
    SetVector<Operation *> slice;
    getForwardSlice(ifOp, &slice);
    if (llvm::any_of(slice,
                     [&](Operation *op) { return opToStage.contains(op); }))
      continue;
    schedule.insert(ifOp, stage, epilogue);
  }

  return schedule;
}

// Parse a tt.autows JSON annotation of the form {"stage": "0", "order": "2"}.
// Both fields must be present as decimal integer *strings*. Any deviation is
// reported through LDBG and returns nullopt so the caller falls back to
// inferred scheduling; the annotation is user input and must never abort the
// compiler.
static std::optional<std::pair<int, int>>
parseAutoWSStageOrder(Operation *op, StringRef context) {
  auto attr = op->getAttrOfType<StringAttr>(tt::kAutoWSAnnotationAttrName);
  if (!attr)
    return std::nullopt;
  auto parsed = llvm::json::parse(attr.getValue());
  if (!parsed) {
    llvm::consumeError(parsed.takeError());
    LDBG(context << ": ignoring " << tt::kAutoWSAnnotationAttrName
                 << " annotation that is not valid JSON: " << attr.getValue());
    return std::nullopt;
  }
  auto *obj = parsed->getAsObject();
  if (!obj) {
    LDBG(context << ": ignoring " << tt::kAutoWSAnnotationAttrName
                 << " annotation that is not a JSON object: "
                 << attr.getValue());
    return std::nullopt;
  }
  auto stageStr = obj->getString(tt::kAutoWSStageKey);
  auto orderStr = obj->getString(tt::kAutoWSOrderKey);
  if (!stageStr || !orderStr) {
    LDBG(context << ": ignoring " << tt::kAutoWSAnnotationAttrName
                 << " annotation missing string \"" << tt::kAutoWSStageKey
                 << "\"/\"" << tt::kAutoWSOrderKey
                 << "\" fields: " << attr.getValue());
    return std::nullopt;
  }
  int stage, order;
  if (stageStr->getAsInteger(10, stage) || orderStr->getAsInteger(10, order)) {
    LDBG(context << ": ignoring " << tt::kAutoWSAnnotationAttrName
                 << " annotation with non-integer stage/order: "
                 << attr.getValue());
    return std::nullopt;
  }
  return std::make_pair(stage, order);
}

// Schedule key ops based on user-provided tt.autows annotations on MMA ops.
// The tt.autows attribute is a JSON string like {"stage": "0", "order": "2"}
// that specifies the desired stage and cluster for each MMA.
// Returns an empty schedule if no MMA has tt.autows annotations.
CoarseSchedule
scheduleKeyOpsAnnotation(scf::ForOp forOp,
                         const DenseMap<Operation *, int> &opLatency,
                         int defaultNumStages) {
  // Collect MMA ops with annotations.
  SmallVector<std::tuple<ttng::MMAv5OpInterface, int, int>> annotatedMMAs;

  for (auto &op : forOp.getBody()->without_terminator()) {
    if (auto mmaOp = dyn_cast<ttng::MMAv5OpInterface>(&op)) {
      if (auto stageOrder = parseAutoWSStageOrder(&op, "annotated MMA"))
        annotatedMMAs.push_back({mmaOp, stageOrder->first, stageOrder->second});
    }
  }

  if (annotatedMMAs.empty())
    return CoarseSchedule(0);

  // Determine the number of stages and clusters from annotations.
  int numStages = 0;
  int numClusters = 0;
  for (auto &[mma, stage, cluster] : annotatedMMAs) {
    numStages = std::max(numStages, stage + 1);
    numClusters = std::max(numClusters, cluster + 1);
  }

  CoarseSchedule schedule(numStages);

  // Schedule latency operations in dedicated prefetch clusters ahead of the
  // annotated MMA clusters. Rank a load by the wavefront of its earliest
  // annotated consumer: stage + order, then stage. This keeps stage-0 inputs
  // for the next contraction ahead of stage-1 inputs for the current
  // contraction when they share a compute-order cluster (FA backward's dOt
  // before delayed q), without changing the annotated MMA execution order.
  DenseMap<Operation *, std::tuple<int, int, int>> latencySchedule;
  DenseSet<Operation *> explicitlyScheduledLatency;
  SmallVector<std::tuple<int, int, int>> prefetchKeys;
  for (auto &[mma, stage, order] : annotatedMMAs) {
    SetVector<Operation *> backwardSlice;
    BackwardSliceOptions options;
    options.omitBlockArguments = true;
    options.omitUsesFromAbove = false;
    (void)getBackwardSlice(mma, &backwardSlice, options);
    std::tuple<int, int, int> key = {stage + order, stage, order};
    for (Operation *dependency : backwardSlice) {
      if (!opLatency.count(dependency))
        continue;
      if (auto stageOrder =
              parseAutoWSStageOrder(dependency, "annotated load")) {
        auto [loadStage, loadOrder] = *stageOrder;
        latencySchedule[dependency] = {loadStage + loadOrder, loadStage,
                                       loadOrder};
        explicitlyScheduledLatency.insert(dependency);
        continue;
      }
      if (explicitlyScheduledLatency.contains(dependency))
        continue;
      auto it = latencySchedule.find(dependency);
      if (it == latencySchedule.end() || key < it->second)
        latencySchedule[dependency] = key;
    }
  }
  for (auto &[op, key] : latencySchedule)
    prefetchKeys.push_back(key);
  llvm::sort(prefetchKeys);
  prefetchKeys.erase(std::unique(prefetchKeys.begin(), prefetchKeys.end()),
                     prefetchKeys.end());

  SmallVector<std::pair<std::tuple<int, int, int>, CoarseSchedule::Cluster>>
      prefetchClusters;
  for (auto key : prefetchKeys)
    prefetchClusters.push_back({key, schedule.clusters.newAtBack()});

  SmallVector<CoarseSchedule::Cluster> clusters;
  for (int i = 0; i < numClusters; ++i)
    clusters.push_back(schedule.clusters.newAtBack());

  for (auto &entry : latencySchedule) {
    Operation *op = entry.first;
    auto key = entry.second;
    auto cluster = llvm::find_if(prefetchClusters, [&](const auto &entry) {
      return entry.first == key;
    });
    assert(cluster != prefetchClusters.end());
    schedule.insert(op, std::get<1>(key), cluster->second);
  }

  // Assign annotated MMAs to their specified stage/cluster.
  for (auto &[mma, stage, cluster] : annotatedMMAs) {
    schedule.insert(mma, stage, clusters[cluster]);
  }

  // Latency ops outside annotated MMA backward slices remain unscheduled;
  // scheduleDependencies() places them with their first scheduled consumer.

  LDBG("scheduleKeyOpsAnnotation: scheduled "
       << annotatedMMAs.size() << " annotated MMAs with " << numStages
       << " stages and " << numClusters << " clusters");

  return schedule;
}

CoarseSchedule scheduleKeyOps(scf::ForOp forOp,
                              const DenseMap<Operation *, int> &opLatency,
                              int defaultNumStages, bool useMetaWS,
                              bool useAnnotation) {
  // Try annotation-based scheduling first (user-provided tt.autows attrs).
  // This takes priority over all other scheduling strategies.
  if (useAnnotation) {
    auto annotatedSchedule =
        scheduleKeyOpsAnnotation(forOp, opLatency, defaultNumStages);
    if (!annotatedSchedule.empty())
      return annotatedSchedule;
  }
  if (useMetaWS) {
    return scheduleKeyOpsMetaWS(forOp, opLatency, defaultNumStages);
  } else {
    return scheduleKeyOpsUpstream(forOp, opLatency);
  }
}

// The barrier array a wait_barrier in `forOp` cycles through, and the number
// of slots in it: the array the loop indexes with a loop-varying slot. A
// barrier the loop does not index with a loop-varying value (a single
// barrier, or a constant index into an array of per-partition barriers) is a
// ring of one slot. Only memdesc_index chains are followed: a barrier reached
// through any other view is also treated as a ring of one slot, which makes
// the check below fire more often, never less.
static std::pair<Value, int64_t> getWaitedRing(ttng::WaitBarrierOp wait,
                                               scf::ForOp forOp) {
  Value alloc = wait.getAlloc();
  while (auto index = alloc.getDefiningOp<ttg::MemDescIndexOp>()) {
    Value slot = index.getIndex();
    if (!matchPattern(slot, m_Constant()) &&
        forOp.getRegion().isAncestor(slot.getParentRegion()))
      return {
          index.getSrc(),
          cast<ttg::MemDescType>(index.getSrc().getType()).getShape().front()};
    alloc = index.getSrc();
  }
  return {wait.getAlloc(), 1};
}

// The ops whose stage decides whether a partition loop can be pipelined.
static bool isPartitionLatencyOp(Operation &op,
                                 const DenseMap<Operation *, int> &opLatency) {
  return opLatency.contains(&op) ||
         isa<LoadOp, DescriptorLoadLikeOpInterface, LocalStoreOp, LocalLoadOp,
             ttng::TMEMLoadOp, ttng::TMEMStoreOp, AsyncCopyGlobalToLocalOp,
             ttng::TMAOpInterface, ttng::MMAv5OpInterface, ttng::WaitBarrierOp,
             ttng::ArriveBarrierOp>(op);
}

static bool isPartitionLoad(Operation *op) {
  return isa<LoadOp, DescriptorLoadLikeOpInterface, AsyncCopyGlobalToLocalOp,
             ttng::TMALoadLikeOpInterface>(op);
}

// An arrive that hands data this partition wrote to another partition: a
// generic write into shared or tensor memory sits between it and the previous
// wait in the loop body (e.g. a partition that loads a bias and forwards it
// converted, local_load -> local_store -> arrive). Its consumer can be on the
// release chain of a ring this partition waits on, like a late load's.
static bool forwardsWrittenData(ttng::ArriveBarrierOp arrive) {
  for (Operation *op = arrive->getPrevNode(); op; op = op->getPrevNode()) {
    if (isa<ttng::WaitBarrierOp>(op))
      return false;
    if (isa<LocalStoreOp, ttng::TMEMStoreOp>(op))
      return true;
    if (auto alloc = dyn_cast<LocalAllocOp>(op))
      if (alloc.getSrc())
        return true;
  }
  return false;
}

struct PartitionSkewViolation {
  ttng::WaitBarrierOp wait;
  Operation *producer;
  int skew;
  int64_t reuse;
};

// A loop partitioned out of a warp-specialized loop keeps the stages its ops
// had in the original loop, and pipelining it skews them: in one iteration of
// the pipelined loop, a load at stage `sL` fetches data for the tile `sL - sW`
// iterations older than the one a wait at stage `sW` is for. The wait for
// tile t needs a slot last used R iterations earlier, where R is the reuse
// distance of its ring: the number of slots divided (rounding down) by the
// number of slots the loop takes from that ring per iteration. R is 0 when the
// loop takes more slots per iteration than the ring has (e.g. eight epilogue
// subtiles on a two-slot ring): the slot is reused within the iteration.
// Another partition releases the slot, and in the worst case that release
// needs the data of tile `t - R` from the late load (a chain through more
// buffers, e.g. two accumulators, needs an older tile, so this is
// conservative). If `sL - sW > R`, the load has not been issued when the wait
// blocks, wherever it sits in the loop body, and the partitions can deadlock.
// `sL - sW == R` can only deadlock if the load also comes after the wait in
// the body (cluster order, then block order). Without `strict` that case is
// accepted: FA backward (2-CTA) and the subtiled bias addmm pipeline exactly
// that shape (a load one stage after a wait on a single-slot ring, placed
// after it), and they do not deadlock because the release of that slot does
// not depend on the late load.
//
// `strict` is used on a schedule whose stages were renumbered
// (removeUnusedStages), a shape the scheduler never produced. It accepts
// `sL - sW == R` only when the load comes first, and it checks every op that
// can signal another partition (loads, arrives, barrier expects, commits),
// including ops nested in regions, against every wait, so that the renumbered
// loop is never less constrained than the unpipelined loop it replaces.
//
// Limitations (non-strict): only late loads, and late arrives that forward
// data this partition wrote, directly in the loop body are checked, not other
// late arrives, MMAs or stores. Slots are told apart by the
// barrier Value waited on: one slot reached through two memdesc_index ops
// counts twice (the check fires more often), while a slot counter that advances
// several slots through one Value per iteration counts once (the check can miss
// a hang). The check is local to one partition: it does not see skews that are
// each within bounds in several partitions but add up along a release chain
// between them.
//
// TODO(T301349838): replace this with a dependency-aware check that follows
// each slot's release through the other partitions.
static std::optional<PartitionSkewViolation>
findPartitionLoadSkewViolation(scf::ForOp forOp, const CoarseSchedule &schedule,
                               ArrayRef<Operation *> latencyOps, bool strict) {
  // (op, the top-level op of the loop body that carries its stage)
  SmallVector<std::pair<Operation *, Operation *>> producers;
  SmallVector<
      std::tuple<ttng::WaitBarrierOp, Operation *, std::pair<Value, int64_t>>>
      waits;
  if (!strict) {
    for (Operation *op : latencyOps) {
      if (!schedule.contains(op))
        continue;
      auto arrive = dyn_cast<ttng::ArriveBarrierOp>(op);
      if (isPartitionLoad(op) || (arrive && forwardsWrittenData(arrive)))
        producers.push_back({op, op});
      else if (auto wait = dyn_cast<ttng::WaitBarrierOp>(op))
        waits.push_back({wait, op, getWaitedRing(wait, forOp)});
    }
  } else {
    forOp.getBody()->walk([&](Operation *op) {
      Operation *top = forOp.getBody()->findAncestorOpInBlock(*op);
      if (!top || !schedule.contains(top))
        return;
      if (auto wait = dyn_cast<ttng::WaitBarrierOp>(op))
        waits.push_back({wait, top, getWaitedRing(wait, forOp)});
      else if (isPartitionLoad(op) ||
               isa<ttng::ArriveBarrierOp, ttng::BarrierExpectOp,
                   ttng::TCGen5CommitOp, ttng::AsyncCopyMbarrierArriveOp>(op))
        producers.push_back({op, top});
    });
  }
  if (producers.empty())
    return std::nullopt;

  // Slots taken from each ring per iteration: the distinct slots waited on.
  DenseMap<Value, DenseSet<Value>> slotsPerRing;
  for (auto &[wait, top, ring] : waits)
    slotsPerRing[ring.first].insert(wait.getAlloc());

  for (auto &[wait, waitTop, ring] : waits) {
    int64_t reuse =
        ring.second / static_cast<int64_t>(slotsPerRing[ring.first].size());
    int waitStage = schedule.find(waitTop)->second.first;
    for (auto &[producer, top] : producers) {
      int skew = schedule.find(top)->second.first - waitStage;
      bool producerFirst =
          top != waitTop && (schedule.isOpInEarlierCluster(top, waitTop) ||
                             (schedule.isOpInSameCluster(top, waitTop) &&
                              top->isBeforeInBlock(waitTop)));
      if (skew > reuse || (strict && skew == reuse && !producerFirst))
        return PartitionSkewViolation{wait, producer, skew, reuse};
    }
  }
  return std::nullopt;
}

// A buffer whose producer and consumer are both in this partition loop is
// ordered by program order only: no barrier separates a read of iteration i
// from the write of iteration i + R that refills its slot, where R is the reuse
// distance of the buffer's ring. Pipelining moves the write of iteration i + d
// into the same loop iteration as the read of iteration i, where d is the stage
// skew `sR - sW`. With `d > R` the refill runs before the read of the data it
// overwrites; with `d == R` it does unless the read comes first in the loop
// body (cluster order, then block order).
//
// This is a targeted guard, not a general buffer-skew proof. It covers the
// buffers the memory planner keeps at fewer copies than the schedule assumes:
// a folded-K accumulator that fills tensor memory (the next tile's init,
// `tmem_store`, would overwrite this tile before its `tmem_load`), and a TMA
// landing buffer under 128 bytes kept at one copy (refilled before this
// partition reads it). Writers are tmem_store, local_store, local_alloc with a
// source, and async copies into shared memory; readers are tmem_load and
// local_load, which complete in program order, so issue order is enough for
// the `d == R` case. A loop whose writer or reader of such a buffer has no
// stage is not pipelined.
//
// TODO(T301349838): the memory planner and the scheduler should agree on copy
// counts; this falls back to an unpipelined loop when they do not.
struct BufferSkewViolation {
  Operation *writer;
  Operation *reader;
  int skew;
  int64_t reuse;
};

// The ring a buffer access cycles through and its number of slots, as in
// getWaitedRing: the source of the first memdesc_index, walking from the
// access, whose slot is loop-varying. An access reached through constant or
// loop-invariant indices only (or no index) is a ring of one slot.
static std::pair<Value, int64_t> getBufferRing(Value buffer, scf::ForOp forOp) {
  Value value = buffer;
  while (Operation *def = value.getDefiningOp()) {
    if (auto index = dyn_cast<ttg::MemDescIndexOp>(def)) {
      Value slot = index.getIndex();
      if (!matchPattern(slot, m_Constant()) &&
          forOp.getRegion().isAncestor(slot.getParentRegion()))
        return {index.getSrc(), cast<ttg::MemDescType>(index.getSrc().getType())
                                    .getShape()
                                    .front()};
      value = index.getSrc();
    } else if (isa<ttg::MemDescSubsliceOp, ttg::MemDescReinterpretOp,
                   ttg::MemDescTransOp, ttg::MemDescReshapeOp>(def)) {
      value = def->getOperand(0);
    } else {
      break;
    }
  }
  return {value, 1};
}

// The buffer an op of this guard writes or reads, or null.
static Value getWrittenBuffer(Operation *op) {
  if (auto store = dyn_cast<ttng::TMEMStoreOp>(op))
    return store.getDst();
  if (auto store = dyn_cast<LocalStoreOp>(op))
    return store.getDst();
  if (auto copy = dyn_cast<ttng::AsyncTMACopyGlobalToLocalOp>(op))
    return copy.getResult();
  if (auto copy = dyn_cast<AsyncCopyGlobalToLocalOp>(op))
    return copy.getResult();
  return {};
}
static Value getReadBuffer(Operation *op) {
  if (auto load = dyn_cast<ttng::TMEMLoadOp>(op))
    return load.getSrc();
  if (auto load = dyn_cast<LocalLoadOp>(op))
    return load.getSrc();
  return {};
}

static std::optional<BufferSkewViolation> findSameTaskBufferSkewViolation(
    scf::ForOp forOp, const CoarseSchedule &schedule, bool &unscheduled) {
  struct Access {
    Operation *op;
    Operation *top;
    Value slot;
  };
  struct Ring {
    int64_t slots = 1;
    SmallVector<Access> writers, readers;
  };
  llvm::MapVector<Value, Ring> rings;
  unscheduled = false;
  forOp.getBody()->walk([&](Operation *op) {
    Value written = getWrittenBuffer(op), read = getReadBuffer(op);
    if (!written && !read)
      return;
    Operation *top = forOp.getBody()->findAncestorOpInBlock(*op);
    if (!top || !schedule.contains(top)) {
      unscheduled = true;
      return;
    }
    for (auto [buffer, isWrite] :
         {std::pair(written, true), std::pair(read, false)}) {
      if (!buffer)
        continue;
      auto [root, slots] = getBufferRing(buffer, forOp);
      Ring &ring = rings[root];
      ring.slots = slots;
      (isWrite ? ring.writers : ring.readers).push_back({op, top, buffer});
    }
  });
  if (unscheduled)
    return std::nullopt;
  for (auto &[root, ring] : rings) {
    // Slots taken from the ring per iteration: the distinct slots written.
    DenseSet<Value> slotsPerIteration;
    for (const Access &w : ring.writers)
      slotsPerIteration.insert(w.slot);
    int64_t reuse = ring.slots / std::max<int64_t>(1, slotsPerIteration.size());
    for (const Access &w : ring.writers) {
      for (const Access &r : ring.readers) {
        int skew = schedule.find(r.top)->second.first -
                   schedule.find(w.top)->second.first;
        if (skew <= 0)
          continue;
        bool readerFirst =
            r.top != w.top && (schedule.isOpInEarlierCluster(r.top, w.top) ||
                               (schedule.isOpInSameCluster(r.top, w.top) &&
                                r.top->isBeforeInBlock(w.top)));
        if (skew > reuse || (skew == reuse && !readerFirst))
          return BufferSkewViolation{w.op, r.op, skew, reuse};
      }
    }
  }
  return std::nullopt;
}

// Whether any loop of another partition of the same warp_specialize op has
// latency ops in more than one stage, i.e. will be pipelined itself.
// Renumbering stages runs this loop's late ops sooner relative to its early
// ones; that is only safe to assume against partitions that handle each tile
// within one iteration, so that every release they issue depends on data of
// older tiles only.
static bool
hasPipelinedSiblingLoop(scf::ForOp forOp,
                        const DenseMap<Operation *, int> &opLatency) {
  auto ws = forOp->getParentOfType<WarpSpecializeOp>();
  if (!ws)
    return false;
  WalkResult result = ws->walk([&](scf::ForOp loop) {
    if (loop == forOp)
      return WalkResult::advance();
    DenseSet<int> stages;
    for (Operation &op : loop.getBody()->without_terminator())
      if (auto stage = op.getAttrOfType<IntegerAttr>(kLoopStageAttrName))
        if (isPartitionLatencyOp(op, opLatency))
          stages.insert(stage.getInt());
    return stages.size() > 1 ? WalkResult::interrupt() : WalkResult::advance();
  });
  return result.wasInterrupted();
}

// Whether the stages of this partition loop may be renumbered. Not when the
// loop has an op whose correctness depends on how many async operations it has
// issued rather than on a barrier: waits that drain all but N outstanding
// groups (`async_wait`, TMA store waits, wgmma waits) and the ops they count
// (cp.async groups, TMA and bulk stores); moving those between stages changes
// what the wait covers. Not when it has an MMAv5, whose waits the pipeliner
// moves to the MMA's stage after this check. Not when a sibling partition loop
// is pipelined itself (see hasPipelinedSiblingLoop).
static bool canRemoveUnusedStages(scf::ForOp forOp,
                                  const DenseMap<Operation *, int> &opLatency) {
  WalkResult result = forOp.getBody()->walk([](Operation *op) {
    if (op->hasTrait<OpTrait::MemWaitOpTrait>() ||
        isa<AsyncCommitGroupOp, ttng::TMAStoreLikeOpInterface,
            ttng::AsyncStoreOp, ttng::TMAStoreTokenWaitOp,
            ttng::WarpGroupDotWaitOp, DescriptorStoreLikeOpInterface,
            ttng::MMAv5OpInterface>(op))
      return WalkResult::interrupt();
    return WalkResult::advance();
  });
  return !result.wasInterrupted() && !hasPipelinedSiblingLoop(forOp, opLatency);
}

// A partition loop can have empty stages between the ones its ops use: when
// the K loop of a persistent GEMM folds away (K <= BLOCK_K), the producer holds
// the operand loads at stage 0 and the epilogue (bias) loads at the last stage,
// while the MMA and epilogue stages between them went to other partitions. The
// empty stages do no work here; they only make the late loads lag the early
// ones by that many tiles, past the operand rings. Renumber the used stages
// 0, 1, ...: every pair of ops keeps its order (same stage stays same stage,
// earlier stays earlier) and no distance between two stages grows, so every
// SSA and loop-carried dependence the schedule met is still met. Ordering
// against other partitions is re-checked by the caller. Return whether a stage
// was removed.
static bool removeUnusedStages(CoarseSchedule &schedule) {
  std::set<int> used;
  for (auto &[op, stageAndCluster] : schedule.opToStageAndCluster)
    used.insert(stageAndCluster.first);
  if (used.empty() || static_cast<int>(used.size()) == schedule.getNumStages())
    return false;
  DenseMap<int, int> newStage;
  int next = 0;
  for (int stage : used)
    newStage[stage] = next++;
  for (auto &[op, stageAndCluster] : schedule.opToStageAndCluster)
    stageAndCluster.first = newStage[stageAndCluster.first];
  schedule.setNumStages(used.size());
  return true;
}

// Get an initial schedule for the loop. This is the base schedule from which
// the rest of the pass will backward propagate dependencies.
CoarseSchedule getInitialSchedule(scf::ForOp forOp,
                                  const DenseMap<Operation *, int> &opLatency,
                                  int defaultNumStages, bool useMetaWS,
                                  bool useAnnotation) {
  if (!isSafeToPipeline(forOp))
    return CoarseSchedule(0);

  // If the loop has assigned latencies, use them to determine the initial
  // schedule.
  if (hasLatenciesAssigned(forOp, opLatency))
    return scheduleKeyOps(forOp, opLatency, defaultNumStages, useMetaWS,
                          useAnnotation);

  // If the loop has an existing schedule, use it as the base schedule.
  CoarseSchedule schedule;
  if (forOp->hasAttr(kWarpSpecializeAttrName) &&
      succeeded(schedule.deSerialize(forOp))) {
    // The loop was partitioned from a warp-specialized loop, meaning it can
    // have a partial view of the original loop stages. Re-schedule the loop
    // root at the stages of the latency ops to prune unnecessary stages.
    auto isLatencyOp = [&](Operation &op) {
      return isPartitionLatencyOp(op, opLatency);
    };

    // If there are no latency ops or all latency ops are in the same stage, we
    // don't need to pipeline the loop. Return a new schedule with everything
    // assigned to the same stage.
    DenseSet<int> latencyStages;
    SmallVector<Operation *> latencyOps;
    auto ops = forOp.getBody()->without_terminator();
    for (Operation &op : llvm::make_filter_range(ops, isLatencyOp)) {
      latencyOps.push_back(&op);
      // FIXME: This should assert all latency ops have an assigned stage.
      if (schedule.contains(&op))
        latencyStages.insert(schedule[&op].first);
      else if (useMetaWS)
        assert(false);
    }
    bool pipeline = latencyStages.size() > 1;
    if (pipeline && useMetaWS) {
      // A buffer written and read in this partition, refilled before it is
      // read, is not pipelined. Dropping stages is not tried: it only helps
      // where the partition has no pipelined sibling, which the motivating
      // kernels do not satisfy.
      bool unscheduled = false;
      if (auto violation =
              findSameTaskBufferSkewViolation(forOp, schedule, unscheduled)) {
        LDBG("partition buffer stage skew "
             << violation->skew << " of " << *violation->writer << " over "
             << *violation->reader << " vs reuse distance " << violation->reuse
             << "; not pipelining partition");
        InFlightDiagnostic remark = forOp.emitRemark();
        remark << "not pipelining warp-specialized partition loop: stage skew "
               << violation->skew << " of " << violation->writer->getName()
               << " over " << violation->reader->getName()
               << " in this partition";
        if (violation->skew > violation->reuse)
          remark << " exceeds buffer reuse distance " << violation->reuse;
        else
          remark << " equals buffer reuse distance " << violation->reuse
                 << " and precedes the read";
        pipeline = false;
      } else if (unscheduled) {
        LDBG("partition buffer access without a stage; not pipelining "
             "partition");
        forOp.emitRemark() << "not pipelining warp-specialized partition "
                              "loop: a buffer access has no stage";
        pipeline = false;
      }
    }
    if (pipeline && useMetaWS) {
      if (auto violation = findPartitionLoadSkewViolation(
              forOp, schedule, latencyOps, /*strict=*/false)) {
        // Drop the stages the loop does not use and keep it pipelined if it
        // then passes the strict check; otherwise leave it unpipelined.
        int oldNumStages = schedule.getNumStages();
        int oldSkew = violation->skew;
        Operation *oldProducer = violation->producer;
        bool removed = canRemoveUnusedStages(forOp, opLatency) &&
                       removeUnusedStages(schedule);
        if (removed)
          violation =
              findPartitionLoadSkewViolation(forOp, schedule, latencyOps,
                                             /*strict=*/true);
        if (violation) {
          LDBG("partition load stage skew "
               << violation->skew << " vs ring reuse distance "
               << violation->reuse << " at " << *violation->wait
               << "; not pipelining partition");
          InFlightDiagnostic remark = forOp.emitRemark();
          remark << "not pipelining warp-specialized partition loop: ";
          if (isPartitionLoad(violation->producer))
            remark << "load stage skew " << violation->skew;
          else
            remark << "stage skew " << violation->skew << " of "
                   << violation->producer->getName();
          if (violation->skew > violation->reuse)
            remark << " exceeds ring reuse distance " << violation->reuse;
          else
            remark << " equals ring reuse distance " << violation->reuse
                   << " and follows the wait";
          if (removed)
            remark << " (after removing unused stages, " << oldNumStages
                   << " -> " << schedule.getNumStages() << ")";
          pipeline = false;
        } else {
          LDBG("partition load stage skew " << oldSkew
                                            << " exceeded its ring; removed "
                                               "unused stages "
                                            << oldNumStages << " -> "
                                            << schedule.getNumStages());
          InFlightDiagnostic remark = forOp.emitRemark();
          remark << "removed unused stages of warp-specialized partition loop ("
                 << oldNumStages << " -> " << schedule.getNumStages()
                 << " stages): ";
          if (isPartitionLoad(oldProducer))
            remark << "load stage skew " << oldSkew;
          else
            remark << "stage skew " << oldSkew << " of "
                   << oldProducer->getName();
          remark << " exceeded its ring reuse distance";
        }
      }
    }
    if (!pipeline) {
      CoarseSchedule normalized(/*numStages=*/1);
      auto cluster = normalized.clusters.newAtFront();
      for (Operation &op : ops)
        normalized.insert(&op, 0, cluster);
      return normalized;
    }

    schedule.shrinkToFit();
    return schedule;
  }

  return CoarseSchedule(0);
}

// Schedule the prologue and epilogue `if` ops in the loop, pushing them as
// close to the loop boundaries as possible. Return the cluster after the
// prologue (or the beginning of the loop if there is no prologue).
CoarseSchedule::Cluster schedulePrologueAndEpilogue(scf::ForOp forOp,
                                                    CoarseSchedule &schedule) {
  int numStages = schedule.getNumStages();
  CoarseSchedule::Cluster afterPrologue = schedule.clusters.begin();

  // Look for the IfOp that is in the backward slice any of the currently
  // scheduled ops and put it at the beginning of the loop.
  DenseMap<scf::IfOp, int> ifsToStage;
  // Go stage by stage.
  for (int stage = 0; stage < numStages; stage++) {
    for (auto [op, stage_, cluster] : schedule.getOpsInOrder(forOp)) {
      if (stage_ != stage)
        continue;
      SetVector<Operation *> backwardSlice;
      BackwardSliceOptions opt;
      opt.omitBlockArguments = true;
      opt.omitUsesFromAbove = false;
      (void)getBackwardSlice((Operation *)op, &backwardSlice, opt);

      for (auto op : backwardSlice) {
        if (auto ifOp = dyn_cast<scf::IfOp>(op)) {
          ifsToStage.insert({ifOp, stage});
        }
      }
    }
  }
  if (!ifsToStage.empty()) {
    CoarseSchedule::Cluster prologueCluster = schedule.clusters.newAtFront();
    for (auto [ifOp, stage] : ifsToStage) {
      schedule.insertIfAbsent(ifOp, stage, prologueCluster);
    }
  }

  // Other IfOps should be pushed to the end.
  CoarseSchedule::Cluster epilogueCluster = schedule.clusters.newAtBack();
  for (auto &op : forOp.getBody()->without_terminator()) {
    if (auto ifOp = dyn_cast<scf::IfOp>(op)) {
      if (!ifsToStage.contains(ifOp)) {
        schedule.insertIfAbsent(ifOp, numStages - 1,
                                epilogueCluster); // after prefetch extracts
      }
    }
  }
  return afterPrologue;
}

void scheduleLoop(scf::ForOp forOp, const DenseMap<Operation *, int> &opLatency,
                  int defaultNumStages, bool useMetaWS) {
  // If the loop already has loop.stage assignments (from a prior pass such as
  // partition scheduling), disable annotation-based scheduling so that the
  // existing schedule is deserialized and respected rather than rebuilt from
  // scratch.
  bool stageAssigned = false;
  for (auto &op : forOp.getBody()->without_terminator()) {
    if (op.hasAttr(kLoopStageAttrName)) {
      stageAssigned = true;
      break;
    }
  }

  // Check if any MMA op has tt.autows annotations.
  bool hasAnnotations = false;
  for (auto &op : forOp.getBody()->without_terminator()) {
    if (isa<ttng::MMAv5OpInterface>(&op) &&
        op.hasAttr(tt::kAutoWSAnnotationAttrName)) {
      hasAnnotations = true;
      break;
    }
  }
  if (stageAssigned) {
    hasAnnotations = false;
  }

  // Based on the latencies, schedule the key ops to the stages.
  CoarseSchedule schedule = getInitialSchedule(
      forOp, opLatency, defaultNumStages, useMetaWS, hasAnnotations);
  if (schedule.empty())
    return;

  // For annotation-based scheduling, save the MMA anchor
  // assignments before dependency phases can modify them.
  SmallVector<std::tuple<Operation *, int, CoarseSchedule::Cluster>>
      savedMMASchedule;
  if (hasAnnotations) {
    for (auto &op : forOp.getBody()->without_terminator()) {
      if (isa<ttng::MMAv5OpInterface>(&op) && schedule.contains(&op)) {
        auto [stage, cluster] = schedule[&op];
        savedMMASchedule.push_back({&op, stage, cluster});
      }
    }
  }

  LLVM_DEBUG({
    schedule.serialize(forOp);
    DBGS() << "Initial coarse schedule:\n" << forOp << "\n";
  });
  // Schedule the dependencies
  CoarseSchedule::Cluster afterPrologue =
      schedulePrologueAndEpilogue(forOp, schedule);
  LLVM_DEBUG({
    schedule.serialize(forOp);
    DBGS() << "Coarse schedule with prologue and epilogue:\n" << forOp << "\n";
  });
  scheduleDependencies(forOp, schedule);
  LLVM_DEBUG({
    schedule.serialize(forOp);
    DBGS() << "Coarse schedule with dependencies:\n" << forOp << "\n";
  });
  scheduleDistanceOneDependencies(forOp, schedule);
  LLVM_DEBUG({
    schedule.serialize(forOp);
    DBGS() << "Coarse schedule with dist 1:\n" << forOp << "\n";
  });
  scheduleRemainingToLastStage(forOp, schedule, afterPrologue);
  LLVM_DEBUG({
    schedule.serialize(forOp);
    DBGS() << "Final coarse schedule:\n" << forOp << "\n";
  });

  // Write the schedule to the IR
  schedule.serialize(forOp, !useMetaWS);
}
} // namespace

/// Schedule the loops based on the latencies assigned to the operations.
void scheduleLoops(ModuleOp moduleOp, int defaultNumStages, bool useMetaWS) {
  DenseMap<Operation *, int> opLatency = deserializeLatencies(moduleOp);
  SmallVector<scf::ForOp> loops;
  moduleOp->walk([&](scf::ForOp forOp) { loops.push_back(forOp); });
  if (loops.empty())
    return;
  for (auto forOp : loops) {
    scheduleLoop(forOp, opLatency, defaultNumStages, useMetaWS);
  }
}
//===----------------------------------------------------------------------===//
// Pass Definition
//===----------------------------------------------------------------------===//

#define GEN_PASS_DEF_TRITONGPUSCHEDULELOOPS
#include "triton/Dialect/TritonGPU/Transforms/Passes.h.inc"

struct ScheduleLoops : public impl::TritonGPUScheduleLoopsBase<ScheduleLoops> {
  using TritonGPUScheduleLoopsBase::TritonGPUScheduleLoopsBase;

  void runOnOperation() override {
    scheduleLoops(getOperation(), numStages, useMetaWS);
  }
};

} // namespace mlir::triton::gpu
