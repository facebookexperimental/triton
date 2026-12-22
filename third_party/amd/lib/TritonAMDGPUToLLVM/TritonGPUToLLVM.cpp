#include "TritonAMDGPUToLLVM/Passes.h"

#include "PatternTritonGPUOpToLLVM.h"
#include "TargetInfo.h"
#include "TritonAMDGPUToLLVM/TypeConverter.h"
#include "TritonAMDGPUTransforms/SchedulingAttributes.h"
#include "mlir/Conversion/ArithToLLVM/ArithToLLVM.h"
#include "mlir/Conversion/ControlFlowToLLVM/ControlFlowToLLVM.h"
#include "mlir/Conversion/GPUToNVVM/GPUToNVVMPass.h"
#include "mlir/Conversion/GPUToROCDL/GPUToROCDLPass.h"
#include "mlir/Conversion/MathToLLVM/MathToLLVM.h"
#include "mlir/Conversion/SCFToControlFlow/SCFToControlFlow.h"
#include "mlir/Conversion/UBToLLVM/UBToLLVM.h"
#include "mlir/Dialect/AMDGPU/Utils/Chipset.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/LLVMIR/NVVMDialect.h"
#include "mlir/Dialect/LLVMIR/ROCDLDialect.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Interfaces/CallInterfaces.h"
#include "mlir/Interfaces/ControlFlowInterfaces.h"
#include "mlir/Pass/Pass.h"
#include "third_party/amd/include/Analysis/AxisInfoExt.h"
#include "third_party/amd/include/Dialect/TritonAMDGPU/IR/Dialect.h"
#include "triton/Analysis/Allocation.h"
#include "triton/Analysis/Utility.h"
#include "triton/Conversion/TritonGPUToLLVM/PatternTritonGPUOpToLLVM.h"
#include "triton/Conversion/TritonGPUToLLVM/TypeConverter.h"
#include "triton/Conversion/TritonGPUToLLVM/Utility.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/LinearLayoutConversions.h"
#include "triton/Dialect/TritonInstrument/IR/Dialect.h"
#include "triton/Dialect/TritonNvidiaGPU/IR/Dialect.h"

#include <numeric>

namespace mlir::triton {
#define GEN_PASS_DEF_CONVERTTRITONAMDGPUTOLLVM
#define GEN_PASS_DEF_FINALIZESCHEDULEDMFMAOPERANDS
#include "TritonAMDGPUToLLVM/Passes.h.inc"
} // namespace mlir::triton

using namespace mlir;

namespace {

// Materialize the schedule-group program at real LDS hazard boundaries. The
// TTGIR pass provides the scheduling decision and exact machine counts; this
// stage only gains the boundaries after ModuleMembarAnalysis.
static void materializeDeferredSchedGroupBarriers(ModuleOp mod) {
  if (!mod->hasAttr("ttg.amd.sched_group_barrier.enabled"))
    return;

  unsigned requiredRegionCount = 0;
  if (auto attr = mod->getAttrOfType<IntegerAttr>(
          "ttg.amd.sched_group_barrier.required_region_count"))
    requiredRegionCount = static_cast<unsigned>(attr.getInt());

  unsigned nextSyncId = 1;
  mod.walk([&](triton::FuncOp func) {
    for (Block &block : func.getBody()) {
      // Explicit intra-wave regions already carry their complete user-chosen
      // scheduling-group program. Do not overlay the automatic whole-block
      // planner when both features are enabled for the same kernel.
      if (llvm::any_of(block.without_terminator(), [](Operation &op) {
            return isa<ROCDL::SchedGroupBarrier>(op) &&
                   op.hasAttr(triton::AMD::kIntraWavePipelineWindowAttr);
          }))
        continue;

      SmallVector<Operation *> boundaries;
      for (Operation &op : block.without_terminator())
        if (isa<triton::gpu::BarrierOp>(op))
          boundaries.push_back(&op);

      SmallVector<SmallVector<Operation *>, 4> regions(1);
      unsigned totalMFMA = 0;
      unsigned totalAnchors = 0;
      for (Operation &op : block.without_terminator()) {
        if (isa<triton::gpu::BarrierOp>(op)) {
          regions.emplace_back();
          continue;
        }
        auto mask = op.getAttrOfType<IntegerAttr>(
            "ttg.amd.sched_group_barrier.machine_mask");
        auto count = op.getAttrOfType<IntegerAttr>(
            "ttg.amd.sched_group_barrier.machine_count");
        if (!mask || !count)
          continue;
        regions.back().push_back(&op);
        if (mask.getInt() == (1 << 3))
          totalMFMA += static_cast<unsigned>(count.getInt());
        else
          totalAnchors += static_cast<unsigned>(count.getInt());
      }
      if (totalMFMA == 0 || totalAnchors == 0 ||
          (requiredRegionCount && regions.size() != requiredRegionCount))
        continue;
      boundaries.push_back(block.getTerminator());

      Location loc = block.front().getLoc();
      OpBuilder startBuilder(&block.front());
      ROCDL::SchedBarrier::create(startBuilder, loc,
                                  ROCDL::SchedGroupMask::none);

      for (auto [regionIndex, pair] :
           llvm::enumerate(llvm::zip(regions, boundaries))) {
        auto &[ops, boundary] = pair;
        struct Anchor {
          int32_t mask;
          unsigned count;
          unsigned mfmaCover;
        };
        SmallVector<Anchor> anchors;
        unsigned mfmas = 0;
        unsigned numWrites = 0;
        for (Operation *op : ops) {
          auto mask = op->getAttrOfType<IntegerAttr>(
              "ttg.amd.sched_group_barrier.machine_mask");
          auto count = op->getAttrOfType<IntegerAttr>(
              "ttg.amd.sched_group_barrier.machine_count");
          unsigned n = static_cast<unsigned>(count.getInt());
          if (mask.getInt() == (1 << 3)) {
            mfmas += n;
            continue;
          }
          unsigned mfmaCover = 0;
          if (auto attr = op->getAttrOfType<IntegerAttr>(
                  "ttg.amd.sched_group_barrier.mfma_cover"))
            mfmaCover = static_cast<unsigned>(attr.getInt());
          anchors.push_back(
              {static_cast<int32_t>(mask.getInt()), n, mfmaCover});
          if (mask.getInt() == (1 << 9))
            numWrites += n;
        }

        // In a memory-only prologue, issue the first global load after the
        // first local-load operation instead of after every LDS read.
        if (mfmas == 0 && anchors.size() > 2) {
          auto firstGlobal = llvm::find_if(
              anchors, [](const Anchor &a) { return a.mask == (1 << 5); });
          if (firstGlobal != anchors.end() &&
              firstGlobal != anchors.begin() + 1) {
            Anchor global = *firstGlobal;
            anchors.erase(firstGlobal);
            anchors.insert(anchors.begin() + 1, global);
          }
        }

        unsigned fixedCover = 0;
        for (const Anchor &anchor : anchors) {
          if (anchor.mask == (1 << 5))
            fixedCover += anchor.mfmaCover * anchor.count;
          else if (anchor.mask == (1 << 8))
            fixedCover += anchor.count;
        }
        unsigned writeCover = 1;
        if (numWrites && mfmas > fixedCover)
          writeCover = std::max(1u, (mfmas - fixedCover) / numWrites);

        struct Group {
          int32_t mask;
          unsigned cover;
        };
        SmallVector<Group> groups;
        for (const Anchor &anchor : anchors) {
          unsigned cover = anchor.mask == (1 << 5)   ? anchor.mfmaCover
                           : anchor.mask == (1 << 8) ? 1
                           : anchor.mask == (1 << 9) ? writeCover
                                                     : 0;
          for (unsigned i = 0; i < anchor.count; ++i)
            groups.push_back({anchor.mask, mfmas ? cover : 0});
        }

        OpBuilder builder(boundary);
        unsigned syncId = nextSyncId++;
        for (const Group &group : groups) {
          ROCDL::SchedGroupBarrier::create(
              builder, loc, static_cast<ROCDL::SchedGroupMask>(group.mask), 1,
              syncId);
          if (group.cover)
            ROCDL::SchedGroupBarrier::create(builder, loc,
                                             ROCDL::SchedGroupMask::mfma_wmma,
                                             group.cover, syncId);
        }
        if (regionIndex + 1 < regions.size())
          ROCDL::SchedBarrier::create(builder, loc,
                                      ROCDL::SchedGroupMask::none);
      }

      OpBuilder endBuilder(block.getTerminator());
      ROCDL::SchedBarrier::create(endBuilder, loc, ROCDL::SchedGroupMask::none);
    }
  });
}

class TritonLLVMFunctionConversionTarget : public ConversionTarget {
public:
  explicit TritonLLVMFunctionConversionTarget(MLIRContext &ctx)
      : ConversionTarget(ctx) {
    addLegalDialect<LLVM::LLVMDialect>();
    addLegalDialect<ROCDL::ROCDLDialect>();
    addLegalDialect<mlir::scf::SCFDialect>();
    addLegalOp<mlir::UnrealizedConversionCastOp>();
  }
};

class TritonLLVMConversionTarget : public ConversionTarget {
public:
  explicit TritonLLVMConversionTarget(MLIRContext &ctx)
      : ConversionTarget(ctx) {
    addLegalDialect<LLVM::LLVMDialect>();
    addLegalDialect<ROCDL::ROCDLDialect>();
    addLegalDialect<mlir::scf::SCFDialect>();
    addIllegalDialect<triton::TritonDialect>();
    addIllegalDialect<triton::gpu::TritonGPUDialect>();
    addIllegalDialect<triton::nvidia_gpu::TritonNvidiaGPUDialect>();
    addIllegalDialect<triton::instrument::TritonInstrumentDialect>();
    addIllegalDialect<mlir::gpu::GPUDialect>();
    addLegalOp<mlir::UnrealizedConversionCastOp>();
    addIllegalOp<triton::amdgpu::BufferLoadToLocalOp>();
    // Warp specialization is lowered later.
    addLegalOp<triton::gpu::WarpSpecializeOp>();
    addLegalOp<triton::gpu::WarpYieldOp>();
    addLegalOp<triton::gpu::WarpSpecializePartitionsOp>();
    addLegalOp<triton::gpu::WarpReturnOp>();
    // Predicated regions are lowered after their bodies have been converted
    // to LLVM by TritonAMDGPUConvertWarpSpecializeToLLVM.
    addLegalOp<triton::gpu::WarpPredicateOp>();
    addLegalOp<triton::gpu::PredicateYieldOp>();
    // These have no lowering after this pass, so a pattern that bails out
    // must fail the conversion instead of leaving the op behind. The rest of
    // the dialect stays unmarked: some of it is lowered later.
    addIllegalOp<triton::amdgpu::ScheduledMfmaOp>();
    addIllegalOp<triton::amdgpu::ScheduledMfmaScaledOp>();
    addIllegalOp<triton::amdgpu::MfmaCommitOp>();
    addIllegalOp<triton::amdgpu::LocalLoadPackedTransposedOp>();
  }
};

// TLX layout propagation is allowed to create captured or yielded
// convert_layout operations temporarily while it reconciles a predicate
// body's native layout with its carried values. By LLVM lowering, every such
// unsafe conversion must have moved outside the region. Non-wave-uniform EXEC
// forbids any cross-lane transfer; wave-uniform EXEC permits warp shuffles but
// not conversions that lower through CTA shared memory and a barrier.
static LogicalResult validateFinalWarpPredicateLayouts(ModuleOp mod) {
  WalkResult result = mod.walk([&](triton::gpu::WarpPredicateOp predicateOp) {
    bool waveUniform = predicateOp.getWaveUniform().value_or(false);
    triton::gpu::ConvertLayoutOp unsafeConvert;
    predicateOp.getRegion().walk([&](Operation *nested) {
      if (nested != predicateOp.getOperation() &&
          isa<triton::gpu::WarpPredicateOp>(nested))
        return WalkResult::skip();
      auto convert = dyn_cast<triton::gpu::ConvertLayoutOp>(nested);
      if (!convert)
        return WalkResult::advance();
      auto srcType = cast<RankedTensorType>(convert.getSrc().getType());
      auto dstType = cast<RankedTensorType>(convert.getType());
      if (triton::gpu::toLinearLayout(srcType) ==
          triton::gpu::toLinearLayout(dstType))
        return WalkResult::advance();
      if (waveUniform && (triton::gpu::lookupNumWarps(predicateOp) == 1 ||
                          !cvtNeedsSharedMemory(srcType, dstType)))
        return WalkResult::advance();
      unsafeConvert = convert;
      return WalkResult::interrupt();
    });

    if (!unsafeConvert)
      return WalkResult::advance();
    if (waveUniform)
      predicateOp.emitError(
          "wave-uniform body still contains a shared-memory layout conversion");
    else
      predicateOp.emitError(
          "non-wave-uniform body still contains cross-lane layout conversion");
    return WalkResult::interrupt();
  });
  return failure(result.wasInterrupted());
}

// Only order operands forwarded entirely from LDS reads. In particular, a
// computed or register-resident operand must not acquire this ordering merely
// because part of its backward slice contains a load.
static bool isLocalLoadDerived(Value operand) {
  DenseSet<Value> visited;
  DenseMap<Value, SmallVector<Value>> dependents;
  SmallVector<Value> worklist{operand};
  SmallVector<Value> loadRoots;
  while (!worklist.empty()) {
    Value value = worklist.pop_back_val();
    if (!visited.insert(value).second)
      continue;
    if (!isa<RankedTensorType>(value.getType()))
      return false;
    if (value.getDefiningOp<triton::gpu::LocalLoadOp>()) {
      // The descriptor, indices, and synchronization token do not contribute
      // tensor elements, so the local load itself is the terminal root.
      loadRoots.push_back(value);
      continue;
    }

    SmallVector<Value> sources;
    if (auto arg = dyn_cast<BlockArgument>(value)) {
      Block *block = arg.getOwner();
      // Region entry arguments need their own forwarding semantics. The AMD
      // pipeline lowers SCF to CFG before this pass; unsupported regions and
      // function arguments conservatively retain pure operand pins.
      if (block->isEntryBlock() || block->hasNoPredecessors())
        return false;
      for (auto pred = block->pred_begin(), end = block->pred_end();
           pred != end; ++pred) {
        auto branch = dyn_cast<BranchOpInterface>((*pred)->getTerminator());
        if (!branch)
          return false;
        // Inspect every edge, including distinct edges from the same block.
        SuccessorOperands incoming =
            branch.getSuccessorOperands(pred.getSuccessorIndex());
        unsigned index = arg.getArgNumber();
        if (index >= incoming.size() || incoming.isOperandProduced(index))
          return false;
        sources.push_back(incoming[index]);
      }
    } else {
      Operation *def = value.getDefiningOp();
      if (!def ||
          !isa<triton::gpu::ConvertLayoutOp, triton::ReshapeOp, triton::TransOp,
               triton::ExpandDimsOp, triton::BroadcastOp, triton::SplitOp,
               triton::amdgpu::ExtractSliceOp>(def))
        return false;
      // These operations only rearrange, duplicate, or select source elements.
      sources.push_back(def->getOperand(0));
    }
    for (Value source : sources) {
      dependents[source].push_back(value);
      worklist.push_back(source);
    }
  }

  // A visited cycle alone is not proof of a load origin. Remove every value
  // reachable forward from a load; any remaining forwarding cycle is rootless.
  // This accepts loop-carried values only when all their sources are supported
  // and each value reaches a load through an initialization or backedge.
  worklist = std::move(loadRoots);
  while (!worklist.empty()) {
    Value value = worklist.pop_back_val();
    if (!visited.erase(value))
      continue;
    auto it = dependents.find(value);
    if (it != dependents.end())
      llvm::append_range(worklist, it->second);
  }
  return visited.empty();
}

// Proven alignment, in bytes, of the base pointer or pointers behind a
// shared-memory descriptor. A pad past the end of a view adds nothing to the
// offsets a load forms, but a view that produced the descriptor may already
// have folded that pad into its base, so the descriptor type alone cannot
// say whether ignoring the pad is safe.
//
// The analysis mirrors how ViewOpToLLVM advances bases, padding included,
// and gives up (alignment 1) on anything it does not model, such as external
// callees and unrecognized producers. It iterates to a fixpoint because a
// descriptor can travel around a loop: starting every value at the shared
// memory alignment and only ever lowering it through joins and displacements
// keeps two aligned descriptors swapped in a loop aligned, while one
// misaligned initial value or backedge still poisons the cycle. Logical
// subslice offsets stay out of the base, except where reinterpret folds one
// in, and are checked through the backing allocation's span by the load.
class MemDescBaseAlignmentAnalysis {
public:
  explicit MemDescBaseAlignmentAnalysis(ModuleOp mod) {
    mod.walk([&](CallOpInterface call) {
      if (Operation *callee = call.resolveCallable())
        calls[callee].push_back(call);
      else
        hasIndirectCall = true;
    });
  }

  int64_t getAlignment(Value value) {
    if (auto cached = cache.find(value); cached != cache.end())
      return cached->second;
    (void)alignmentOf(value);
    bool changed = true;
    while (changed) {
      changed = false;
      SmallVector<Value> values =
          llvm::to_vector(llvm::make_first_range(cache));
      for (Value current : values) {
        int64_t alignment = computeAlignment(current);
        if (alignment != cache[current]) {
          cache[current] = alignment;
          changed = true;
        }
      }
      // Computing a value can discover descriptors behind it.
      changed |= cache.size() != values.size();
    }
    return cache[value];
  }

private:
  // `global_smem` gets 16-byte alignment in initSharedMemory.
  static constexpr int64_t kSharedMemoryAlignment = 16;

  int64_t alignmentOf(Value value) {
    return cache.try_emplace(value, kSharedMemoryAlignment).first->second;
  }

  static std::optional<int64_t> getConstant(Value value) {
    APInt constant;
    if (matchPattern(value, m_ConstantInt(&constant)))
      return constant.getSExtValue();
    return std::nullopt;
  }

  // Every index a runtime value can take in [0, count), or the one constant
  // value. Empty means the range is not worth proving.
  static SmallVector<int64_t> getIndices(Value index, int64_t count) {
    if (auto constant = getConstant(index))
      return *constant >= 0 && *constant < count
                 ? SmallVector<int64_t>{*constant}
                 : SmallVector<int64_t>{};
    if (count <= 0 || count > 4096)
      return {};
    return llvm::to_vector(llvm::seq<int64_t>(0, count));
  }

  int64_t joinAlignments(ArrayRef<Value> sources) {
    if (sources.empty())
      return 1;
    int64_t alignment = alignmentOf(sources.front());
    for (Value source : sources.drop_front())
      alignment = std::gcd(alignment, alignmentOf(source));
    return alignment;
  }

  // Advancing a base by any of `indices` stages, as the view lowering does.
  static int64_t advanceAlignment(int64_t alignment, int64_t strideElems,
                                  Attribute encoding,
                                  triton::gpu::MemDescType type,
                                  bool withPadding, ArrayRef<int64_t> indices) {
    unsigned bitWidth = type.getElementTypeBitWidth();
    if (indices.empty() || strideElems <= 0 || bitWidth % 8 != 0)
      return 1;
    auto shifts = withPadding ? getPaddedSharedShifts(encoding, bitWidth,
                                                      /*offsetInBytes=*/false)
                              : SmallVector<std::pair<unsigned, unsigned>>{};
    for (int64_t index : indices) {
      if (index < 0 ||
          index > std::numeric_limits<uint32_t>::max() / strideElems)
        return 1;
      int64_t elems =
          applyPadding(static_cast<uint32_t>(index * strideElems), shifts);
      alignment = std::gcd(alignment, elems * (bitWidth / 8));
    }
    return alignment;
  }

  static int64_t getStageStride(Attribute encoding, ArrayRef<int64_t> shape) {
    int64_t stride = triton::gpu::getAllocationElems(encoding, shape);
    if (auto partitioned =
            dyn_cast<triton::gpu::PartitionedSharedEncodingAttr>(encoding))
      stride /= partitioned.getNumPartitions();
    return stride;
  }

  SmallVector<Value> getRegionBranchSources(Operation *op, Value value) {
    auto branch = dyn_cast_or_null<RegionBranchOpInterface>(op);
    if (!branch)
      return {};
    RegionBranchSuccessorMapping mapping;
    branch.getSuccessorOperandInputMapping(mapping);
    SmallVector<Value> sources;
    for (auto &[operand, inputs] : mapping)
      if (llvm::is_contained(inputs, value))
        sources.push_back(operand->get());
    return sources;
  }

  int64_t computeBlockArgumentAlignment(BlockArgument argument,
                                        triton::gpu::MemDescType type) {
    Block *block = argument.getOwner();
    if (block->isEntryBlock() &&
        isa_and_nonnull<FunctionOpInterface>(block->getParentOp())) {
      // A caller can pass an indexed buffer, so a called function's
      // argument is only as aligned as every operand that reaches it. An
      // uncalled function is an entry point, whose descriptor bases the
      // encoding's alignment describes, but an indirect call anywhere in
      // the module could still reach it with an operand we can't see.
      if (hasIndirectCall)
        return 1;
      auto found = calls.find(block->getParentOp());
      if (found != calls.end()) {
        SmallVector<Value> sources;
        for (CallOpInterface call : found->second) {
          OperandRange operands = call.getArgOperands();
          if (argument.getArgNumber() >= operands.size())
            return 1;
          sources.push_back(operands[argument.getArgNumber()]);
        }
        return joinAlignments(sources);
      }
      auto encoding =
          dyn_cast<triton::gpu::SharedEncodingTrait>(type.getEncoding());
      if (!encoding || encoding.getAlignment() <= 0)
        return 1;
      return std::gcd(kSharedMemoryAlignment, int64_t{encoding.getAlignment()});
    }
    if (!block->hasNoPredecessors()) {
      SmallVector<Value> sources;
      for (auto pred = block->pred_begin(), end = block->pred_end();
           pred != end; ++pred) {
        auto branch = dyn_cast<BranchOpInterface>((*pred)->getTerminator());
        if (!branch)
          return 1;
        SuccessorOperands incoming =
            branch.getSuccessorOperands(pred.getSuccessorIndex());
        unsigned index = argument.getArgNumber();
        if (index >= incoming.size() || incoming.isOperandProduced(index))
          return 1;
        sources.push_back(incoming[index]);
      }
      return joinAlignments(sources);
    }
    // Region entries cover loop and conditional arguments as well as
    // warp-specialize captures. The fixpoint joins initial values with
    // backedges, so a cycle keeps exactly the alignment its sources prove.
    return joinAlignments(
        getRegionBranchSources(block->getParentOp(), argument));
  }

  int64_t computeAlignment(Value value) {
    auto type = dyn_cast<triton::gpu::MemDescType>(value.getType());
    if (!type || !isa<triton::gpu::SharedEncodingTrait>(type.getEncoding()))
      return 1;
    if (auto argument = dyn_cast<BlockArgument>(value))
      return computeBlockArgumentAlignment(argument, type);

    Operation *def = value.getDefiningOp();
    if (auto alloc = dyn_cast<triton::gpu::LocalAllocOp>(def)) {
      SmallVector<int64_t> offsets = LLVM::getPartitionOffsets(alloc);
      if (!offsets.empty()) {
        int64_t alignment = kSharedMemoryAlignment;
        for (int64_t offset : offsets)
          alignment = std::gcd(alignment, offset);
        if (auto stride = alloc->getAttrOfType<IntegerAttr>(
                triton::gpu::AttrReplicaStrideName))
          alignment = std::gcd(alignment, stride.getInt());
        return alignment;
      }
      int32_t alignment = alloc.getAlignmentOrDefault();
      return alignment > 0
                 ? std::gcd(kSharedMemoryAlignment, int64_t{alignment})
                 : 1;
    }
    if (auto index = dyn_cast<triton::gpu::MemDescIndexOp>(def)) {
      auto srcType = index.getSrc().getType();
      SmallVector<int64_t> buffers =
          getIndices(index.getIndex(), srcType.getShape().front());
      return advanceAlignment(
          alignmentOf(index.getSrc()),
          getStageStride(type.getEncoding(), type.getAllocShape()),
          type.getEncoding(), type, /*withPadding=*/true, buffers);
    }
    if (auto subslice = dyn_cast<triton::gpu::MemDescSubsliceOp>(def)) {
      auto srcType = subslice.getSrc().getType();
      Attribute encoding = srcType.getEncoding();
      if (!isa<triton::gpu::SharedEncodingTrait>(encoding))
        return 1;
      ArrayRef<int32_t> offsets = subslice.getOffsets();
      // Only a pipelining offset advances the bases, and that lowering does
      // not apply padding to it.
      if (triton::gpu::dropPipeliningDim(offsets, encoding).size() ==
              offsets.size() ||
          offsets.empty() || offsets.front() == 0)
        return alignmentOf(subslice.getSrc());
      return advanceAlignment(
          alignmentOf(subslice.getSrc()),
          getStageStride(encoding, triton::gpu::dropPipeliningDim(
                                       srcType.getAllocShape(), encoding)),
          encoding, srcType, /*withPadding=*/false, {offsets.front()});
    }
    if (auto subslice = dyn_cast<triton::gpu::MemDescDynamicSubsliceOp>(def)) {
      auto srcType = subslice.getSrc().getType();
      Attribute encoding = srcType.getEncoding();
      if (!isa<triton::gpu::SharedEncodingTrait>(encoding))
        return 1;
      auto partitioned =
          dyn_cast<triton::gpu::PartitionedSharedEncodingAttr>(encoding);
      SmallVector<Value> offsets = llvm::to_vector(subslice.getOffsets());
      // The lowering advances bases only for a partitioned pipelining
      // offset; every other runtime offset stays in the affine offset.
      if (!partitioned || partitioned.getNumPartitions() <= 1 ||
          triton::gpu::dropPipeliningDim<Value>(offsets, encoding).size() ==
              offsets.size() ||
          offsets.empty())
        return alignmentOf(subslice.getSrc());
      SmallVector<int64_t> stages =
          getIndices(offsets.front(),
                     srcType.getShape().front() - type.getShape().front() + 1);
      return advanceAlignment(
          alignmentOf(subslice.getSrc()),
          getStageStride(encoding, triton::gpu::dropPipeliningDim(
                                       srcType.getAllocShape(), encoding)),
          encoding, srcType, /*withPadding=*/true, stages);
    }
    if (isa<triton::gpu::MemDescTransOp, triton::gpu::MemDescReshapeOp>(def))
      return alignmentOf(def->getOperand(0));
    if (auto reinterpret = dyn_cast<triton::gpu::MemDescReinterpretOp>(def)) {
      // Reinterpret folds the source's affine offset, unpadded, into the
      // base. That offset only carries bits from the subview mask, so its
      // lowest set bit bounds how far it can move an aligned base; a full
      // tile has an empty mask and moves nothing.
      auto srcType = reinterpret.getSrc().getType();
      if (!isa<triton::gpu::SharedEncodingTrait>(srcType.getEncoding()))
        return 1;
      int64_t alignment = alignmentOf(reinterpret.getSrc());
      uint64_t offsetMask =
          LLVM::SharedMemoryObject::getMaskSpanOffsetsAndBlocks(srcType).first;
      if (!offsetMask)
        return alignment;
      unsigned bitWidth = srcType.getElementTypeBitWidth();
      if (bitWidth % 8 != 0)
        return 1;
      int64_t offsetAlignment =
          (int64_t{1} << llvm::countr_zero(offsetMask)) * (bitWidth / 8);
      return std::gcd(alignment, offsetAlignment);
    }
    if (auto select = dyn_cast<arith::SelectOp>(def))
      return joinAlignments({select.getTrueValue(), select.getFalseValue()});
    if (auto call = dyn_cast<CallOpInterface>(def)) {
      // A defined callee's returns say where its descriptor result came
      // from. Its arguments already join every caller, so an identity
      // function stays conservative across call sites.
      auto callee =
          dyn_cast_or_null<FunctionOpInterface>(call.resolveCallable());
      if (!callee || callee.getFunctionBody().empty())
        return 1;
      unsigned index = cast<OpResult>(value).getResultNumber();
      SmallVector<Value> sources;
      for (Block &block : callee.getFunctionBody()) {
        Operation *terminator = block.getTerminator();
        if (!terminator->hasTrait<OpTrait::ReturnLike>())
          continue;
        if (index >= terminator->getNumOperands())
          return 1;
        sources.push_back(terminator->getOperand(index));
      }
      return joinAlignments(sources);
    }
    if (auto predicate = dyn_cast<triton::gpu::WarpPredicateOp>(def)) {
      unsigned index = cast<OpResult>(value).getResultNumber();
      auto yield = dyn_cast<triton::gpu::PredicateYieldOp>(
          predicate.getRegion().front().getTerminator());
      if (!yield || index >= predicate.getInits().size() ||
          index >= yield.getValues().size())
        return 1;
      return joinAlignments(
          {predicate.getInits()[index], yield.getValues()[index]});
    }
    if (isa<RegionBranchOpInterface>(def))
      return joinAlignments(getRegionBranchSources(def, value));
    // The rest either hides the origin or is not a descriptor view this
    // analysis models.
    return 1;
  }

  DenseMap<Operation *, SmallVector<CallOpInterface>> calls;
  bool hasIndirectCall = false;
  DenseMap<Value, int64_t> cache;
};

struct ConvertTritonAMDGPUToLLVM
    : public triton::impl::ConvertTritonAMDGPUToLLVMBase<
          ConvertTritonAMDGPUToLLVM> {
  ConvertTritonAMDGPUToLLVM(StringRef gfxArch, bool ftz,
                            bool enableTreeReduction) {
    this->gfxArch = gfxArch.str();
    this->ftz = ftz;
    this->enableTreeReduction = enableTreeReduction;
  }

  ConvertTritonAMDGPUToLLVM(StringRef gfxArch, bool ftz,
                            bool enableTreeReduction, bool cuMode,
                            bool counterPadding) {
    this->gfxArch = gfxArch.str();
    this->ftz = ftz;
    this->enableTreeReduction = enableTreeReduction;
    this->cuMode = cuMode;
    this->counterPadding = counterPadding;
  }

  void getDependentDialects(DialectRegistry &registry) const override {
    registry
        .insert<LLVM::LLVMDialect, NVVM::NVVMDialect, mlir::ROCDL::ROCDLDialect,
                mlir::triton::amdgpu::TritonAMDGPUDialect>();
  }

  void runOnOperation() override {
    MLIRContext *context = &getContext();
    ModuleOp mod = getOperation();
    triton::encodeSharedMemoryBreakdown(mod);

    if (failed(validateFinalWarpPredicateLayouts(mod)))
      return signalPassFailure();
    if (failed(AMD::validateContiguityRequirements(mod)))
      return signalPassFailure();

    AMD::TargetInfo targetInfo(this->gfxArch.getValue(),
                               this->cuMode.getValue(),
                               this->counterPadding.getValue());
    if (targetInfo.getISAFamily() == triton::amdgpu::ISAFamily::Unknown) {
      mod.emitError("unsupported target: '") << this->gfxArch.getValue() << "'";
      return signalPassFailure();
    }

    // A failed conversion pattern alone does not fail partial conversion for
    // AMD ops with unknown legality. Reject unsupported cluster scope before
    // conversion so no buffer atomic can silently remain unlowered.
    if (targetInfo.getISAFamily() != triton::amdgpu::ISAFamily::CDNA5) {
      WalkResult result = mod.walk([](triton::amdgpu::BufferAtomicRMWOp op) {
        if (!op.getClusterScope())
          return WalkResult::advance();
        op.emitOpError("cluster_scope requires CDNA5");
        return WalkResult::interrupt();
      });
      if (result.wasInterrupted())
        return signalPassFailure();
    }

    // Function/CFG conversion can replace block arguments with materialization
    // casts, so classify the original tensor graph before the first conversion.
    AMD::ScheduledMfmaLoweringState scheduledMfmaState;
    mod.walk([&](triton::amdgpu::ScheduledMfmaOp op) {
      if (op.getAccumulatorRole() == "persistent" &&
          op.getResidentOperand() == "none" && isLocalLoadDerived(op.getA()) &&
          isLocalLoadDerived(op.getB()))
        scheduledMfmaState.operandOrderEligibleOps.insert(op.getOperation());
    });
    MemDescBaseAlignmentAnalysis baseAlignmentAnalysis(mod);
    AMD::MemDescBaseAlignments memDescBaseAlignments;
    auto recordBaseAlignment = [&](Operation *op, Value src) {
      if (triton::gpu::getPaddedEncoding(
              cast<triton::gpu::MemDescType>(src.getType()).getEncoding()))
        memDescBaseAlignments[op] = baseAlignmentAnalysis.getAlignment(src);
    };
    mod.walk([&](Operation *op) {
      if (auto load = dyn_cast<triton::gpu::LocalLoadOp>(op))
        recordBaseAlignment(op, load.getSrc());
      else if (auto load =
                   dyn_cast<triton::amdgpu::LocalLoadPackedTransposedOp>(op))
        recordBaseAlignment(op, load.getSrc());
    });

    mlir::LowerToLLVMOptions option(context);
    option.overrideIndexBitwidth(32);

    TritonAMDGPUToLLVMTypeConverter typeConverter(context, option, targetInfo);
    TritonLLVMConversionTarget convTarget(*context);

    materializeDeferredSchedGroupBarriers(mod);
    // Lower functions
    {
      TritonLLVMFunctionConversionTarget funcTarget(*context);
      RewritePatternSet funcPatterns(context);
      mlir::triton::AMD::populateFuncOpConversionPattern(
          typeConverter, funcPatterns, targetInfo, patternBenefitDefault);
      mlir::cf::populateControlFlowToLLVMConversionPatterns(typeConverter,
                                                            funcPatterns);
      if (failed(
              applyPartialConversion(mod, funcTarget, std::move(funcPatterns))))
        return signalPassFailure();
    }

    // initSharedMemory is run before the conversion of call and ret ops,
    // because the call op has to know the shared memory base address of each
    // function
    initSharedMemory(typeConverter);

    // Convert call and ret ops
    {
      TritonLLVMFunctionConversionTarget funcTarget(*context);
      RewritePatternSet funcPatterns(context);
      if (failed(
              applyPartialConversion(mod, funcTarget, std::move(funcPatterns))))
        return signalPassFailure();
    }

    AMD::ModuleAxisInfoAnalysis axisInfoAnalysis(mod);

    // Emit logics to get threadId/blockIds/linearized clusterCTAId etc. and
    // cache the values. The reason to do it here is that cluster_ctaid is
    // currently implemented via inline asm, and thus cannot be CSEed.
    // clusterCTAId will be emitted only when numCTAs is larger than 1, and
    // other values will be DCEed if not used hereafter.

    RewritePatternSet patterns(context);
    int commonBenefit = patternBenefitPrioritizeOverLLVMConversions;
    // Make benefit for AMD specific patterns higher so they apply before common
    // patterns
    int AMDBenefit = commonBenefit + 1;
    auto populatePatterns5 = [&](auto populateFunc, int benefit) {
      populateFunc(typeConverter, patterns, benefit);
    };

    auto populatePatterns7 = [&](auto populateFunc, int benefit) {
      populateFunc(typeConverter, patterns, targetInfo, benefit);
    };

    AMD::populateConvertLayoutOpToLLVMPatterns(typeConverter, targetInfo,
                                               patterns, AMDBenefit);
    mlir::triton::populateConvertLayoutOpToLLVMPatterns(
        typeConverter, targetInfo, patterns, commonBenefit);
    AMD::populateDotOpToLLVMPatterns(typeConverter, patterns, targetInfo,
                                     AMDBenefit);
    AMD::populateElementwiseOpToLLVMPatterns(
        typeConverter, patterns, ftz, axisInfoAnalysis, targetInfo, AMDBenefit);
    AMD::populateBarrierOpToLLVMPatterns(typeConverter, targetInfo, patterns,
                                         axisInfoAnalysis, AMDBenefit);
    AMD::populateFpCastOpToLLVMPatterns(
        typeConverter, patterns, axisInfoAnalysis, targetInfo, AMDBenefit);
    AMD::populateLoadStoreOpToLLVMPatterns(typeConverter, targetInfo, patterns,
                                           axisInfoAnalysis, AMDBenefit);
    AMD::populateMaskedOpsToLLVMPatterns(patterns, targetInfo);
    AMD::populateBarrierOpToLLVMPatterns(typeConverter, patterns, AMDBenefit);
    AMD::populateTensorPtrOpsToLLVMPatterns(typeConverter, patterns,
                                            AMDBenefit);

    mlir::triton::populateReduceOpToLLVMPatternsWithOptions(
        typeConverter, patterns, targetInfo, commonBenefit,
        enableTreeReduction);
    populatePatterns7(mlir::triton::populateScanOpToLLVMPatterns,
                      commonBenefit);
    populatePatterns7(mlir::triton::populateViewOpToLLVMPatterns,
                      commonBenefit);
    AMD::populateHistogramOpToLLVMPatterns(typeConverter, patterns, targetInfo,
                                           AMDBenefit);
    populatePatterns7(mlir::triton::populateHistogramOpToLLVMPatterns,
                      commonBenefit);
    populatePatterns7(mlir::triton::populateGatherOpToLLVMPatterns,
                      commonBenefit);

    auto coordinateGroups = std::make_shared<DistributedCoordinateGroups>();
    AMD::populateMemoryOpToLLVMPatterns(
        typeConverter, patterns, targetInfo, AMDBenefit, coordinateGroups,
        scheduledMfmaState, memDescBaseAlignments);
    mlir::triton::populateMemoryOpToLLVMPatterns(
        typeConverter, targetInfo, patterns, axisInfoAnalysis, commonBenefit,
        std::move(coordinateGroups));
    mlir::triton::populateMakeRangeOpToLLVMPattern(typeConverter, targetInfo,
                                                   patterns, commonBenefit);
    mlir::triton::populateAssertOpToLLVMPattern(typeConverter, patterns,
                                                targetInfo, commonBenefit);
    mlir::triton::populateControlFlowOpToLLVMPattern(typeConverter, patterns,
                                                     targetInfo, commonBenefit);
    mlir::triton::populateSPMDOpToLLVMPattern(typeConverter, patterns,
                                              targetInfo, commonBenefit);
    AMD::populateSPMDOpToLLVMPattern(typeConverter, patterns, AMDBenefit);

    mlir::triton::AMD::populateTritonAMDGPUToLLVMPatterns(
        typeConverter, patterns, targetInfo, AMDBenefit);
    mlir::triton::AMD::populateFp4ToFpToLLVMPatterns(typeConverter, patterns,
                                                     targetInfo, AMDBenefit);
    // TODO(thomas): this should probably be done in a separate step to not
    // interfere with our own lowering of arith ops. Add arith/math's patterns
    // to help convert scalar expression to LLVM.
    mlir::arith::populateArithToLLVMConversionPatterns(typeConverter, patterns);
    mlir::populateMathToLLVMConversionPatterns(typeConverter, patterns);

    mlir::triton::AMD::populateWarpIdOpToLLVMPattern(typeConverter, targetInfo,
                                                     patterns, commonBenefit);

    FailureOr<mlir::amdgpu::Chipset> maybeChipset =
        mlir::amdgpu::Chipset::parse(targetInfo.getBaseArch());
    if (failed(maybeChipset)) {
      emitError(UnknownLoc::get(&getContext()),
                "Invalid AMDGPU chipset name: " + this->gfxArch);
      return signalPassFailure();
    }
    // Native lowering patterns
    mlir::populateGpuToROCDLConversionPatterns(
        typeConverter, patterns, mlir::gpu::amd::HIP, *maybeChipset);

    mlir::cf::populateControlFlowToLLVMConversionPatterns(typeConverter,
                                                          patterns);
    mlir::triton::populatePrintOpToLLVMPattern(typeConverter, patterns,
                                               targetInfo, commonBenefit);
    mlir::ub::populateUBToLLVMConversionPatterns(typeConverter, patterns);

    mlir::triton::populateInstrumentationToLLVMPatterns(typeConverter, patterns,
                                                        targetInfo);
    mlir::triton::populateFpSanToLLVMPatterns(typeConverter, patterns);

    if (failed(applyPartialConversion(mod, convTarget, std::move(patterns)))) {
      return signalPassFailure();
    }

    AMD::finalizeScheduledMfmaLowering(scheduledMfmaState);
    AMD::adjustModeRegister(mod, targetInfo);
    fixUpLoopAnnotation(mod);

    // Ensure warp group code is isolated from above.
    makeAllWarpGroupsIsolatedFromAbove(mod);
  }

private:
  void initSharedMemory(LLVMTypeConverter &typeConverter) {
    ModuleOp mod = getOperation();
    OpBuilder b(mod.getBodyRegion());
    auto loc = mod.getLoc();
    auto elemTy = typeConverter.convertType(b.getIntegerType(8));
    // Ask for 16B alignment on global_smem because that's the largest we should
    // ever need (4xi32).
    auto sharedSize = mod->getAttrOfType<IntegerAttr>("ttg.shared");
    auto arrayTy =
        LLVM::LLVMArrayType::get(elemTy, sharedSize ? sharedSize.getInt() : 0);
    auto global = LLVM::GlobalOp::create(
        b, loc, arrayTy, /*isConstant=*/false, LLVM::Linkage::Internal,
        "global_smem",
        /*value=*/Attribute(), /*alignment=*/16,
        // Add ROCm support.
        static_cast<unsigned>(NVVM::NVVMMemorySpace::Shared));
    Block *initBlock = b.createBlock(&global.getInitializerRegion());
    b.setInsertionPointToStart(initBlock);
    Value undef = LLVM::UndefOp::create(b, loc, arrayTy);
    LLVM::ReturnOp::create(b, loc, undef);
  }
};

struct FinalizeScheduledMfmaOperands
    : public triton::impl::FinalizeScheduledMfmaOperandsBase<
          FinalizeScheduledMfmaOperands> {
  void runOnOperation() override {
    SmallVector<LLVM::InlineAsmOp> operandPins;
    WalkResult result = getOperation().walk([&](Operation *op) {
      Attribute marker =
          op->getAttr(triton::AMD::kScheduledMfmaOperandPinAttrName);
      if (!marker)
        return WalkResult::advance();

      auto pin = dyn_cast<LLVM::InlineAsmOp>(op);
      if (!isa<UnitAttr>(marker) || !pin || pin.getHasSideEffects() ||
          !pin.getAsmString().empty() || pin->getNumOperands() != 1 ||
          pin->getNumResults() != 1 ||
          (pin.getConstraints() != "=v,0" && pin.getConstraints() != "=a,0")) {
        op->emitError("expected a pure empty tied register-class pin marked "
                      "with a unit attribute");
        return WalkResult::interrupt();
      }
      auto type = dyn_cast<VectorType>(pin->getResult(0).getType());
      if (!type || type.getRank() != 1 || type.isScalable() ||
          !type.getElementType().isInteger(32) ||
          pin->getOperand(0).getType() != type) {
        op->emitError("expected matching fixed vector<i32> operand and result "
                      "types for a scheduled MFMA operand pin");
        return WalkResult::interrupt();
      }
      operandPins.push_back(pin);
      return WalkResult::advance();
    });
    if (result.wasInterrupted())
      return signalPassFailure();

    // Validate every marker before mutation. Removing it also makes this pass
    // idempotent without treating unrelated side-effecting asm as operand pins.
    for (LLVM::InlineAsmOp pin : operandPins) {
      pin.setHasSideEffects(true);
      pin->removeAttr(triton::AMD::kScheduledMfmaOperandPinAttrName);
    }
  }
};

} // namespace

namespace mlir::triton {

std::unique_ptr<OperationPass<ModuleOp>>
createConvertTritonAMDGPUToLLVMPass(StringRef gfxArch, bool ftz,
                                    bool enableTreeReduction) {
  return std::make_unique<ConvertTritonAMDGPUToLLVM>(gfxArch, ftz,
                                                     enableTreeReduction);
}

std::unique_ptr<OperationPass<ModuleOp>>
createConvertTritonAMDGPUToLLVMPass(StringRef gfxArch, bool ftz,
                                    bool enableTreeReduction, bool cuMode,
                                    bool counterPadding) {
  return std::make_unique<ConvertTritonAMDGPUToLLVM>(
      gfxArch, ftz, enableTreeReduction, cuMode, counterPadding);
}

std::unique_ptr<OperationPass<ModuleOp>>
createFinalizeScheduledMfmaOperandsPass() {
  return std::make_unique<FinalizeScheduledMfmaOperands>();
}

} // namespace mlir::triton
