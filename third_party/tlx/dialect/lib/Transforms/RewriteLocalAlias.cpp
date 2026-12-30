#include "IR/Dialect.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/LinearLayoutConversions.h"
#include "triton/Dialect/TritonGPU/IR/Types.h"
#include "triton/Dialect/TritonGPU/Transforms/Passes.h"
#include "triton/Dialect/TritonGPU/Transforms/Utility.h"
#include "llvm/Support/Debug.h"

#define DEBUG_TYPE "tlx-rewrite-local-alias"
#define DBGS() (llvm::dbgs() << "[" DEBUG_TYPE "]: ")
#define LDBG(X) LLVM_DEBUG(DBGS() << X << "\n")

using namespace mlir;
namespace ttg = ::mlir::triton::gpu;
namespace ttng = ::mlir::triton::nvidia_gpu;

namespace mlir {
namespace triton {
namespace tlx {

#define GEN_PASS_DEF_TLXREWRITELOCALALIAS

#include "tlx/dialect/include/Transforms/Passes.h.inc"

namespace {

// Number of shared-memory partitions that back a memdesc; 1 unless its
// encoding is partitioned.
unsigned getNumPartitions(ttg::MemDescType ty) {
  auto partitioned =
      dyn_cast<ttg::PartitionedSharedEncodingAttr>(ty.getEncoding());
  return partitioned ? partitioned.getNumPartitions() : 1;
}

// Keep this calculation in sync with MemDescReinterpretOp::verify. Shared
// memory includes the padding of a padded layout. For a partitioned encoding
// the result is the storage of one partition.
int64_t getMemDescStorageBits(ttg::MemDescType ty) {
  if (isa<ttg::SharedMemorySpaceAttr>(ty.getMemorySpace())) {
    int64_t numElems =
        ttg::getAllocationElems(ty.getEncoding(), ty.getAllocShape());
    return 8 * ttg::getAllocationBytes(ty.getEncoding(), numElems,
                                       ty.getElementTypeBitWidth());
  }
  // The layout-ranked suffix describes the tensor-memory allocation; leading
  // dimensions represent repeated pipeline copies of that layout.
  auto rank = cast<ttg::LayoutEncodingTrait>(ty.getEncoding()).getRank();
  auto shape = ty.getAllocShape().take_back(rank);
  LinearLayout layout = ttg::toLinearLayout(shape, ty.getEncoding());
  int64_t numLayoutCopies = 1;
  for (int64_t dim : ty.getAllocShape().drop_back(rank))
    numLayoutCopies *= dim;
  auto col = StringAttr::get(ty.getContext(), "col");
  return numLayoutCopies * layout.getInDimSize(col) *
         ty.getElementTypeBitWidth();
}

// Materialize a zero-copy alias view while satisfying the tightened
// MemDescReinterpret verifier. A destination view may be smaller than the
// backing allocation; the verifier rejects only views that expose bytes past
// that allocation. This preserves the existing shared- and tensor-memory
// aliasing semantics, including non-integral logical element-size ratios.
FailureOr<Value> emitAliasView(OpBuilder &builder, Operation *errorOp,
                               Location loc, Value base,
                               ttg::MemDescType dstTy) {
  auto srcTy = cast<ttg::MemDescType>(base.getType());
  if (getNumPartitions(srcTy) != getNumPartitions(dstTy))
    return errorOp->emitError()
           << "TLXRewriteLocalAlias cannot alias buffers with different "
              "partition counts ("
           << getNumPartitions(srcTy) << " and " << getNumPartitions(dstTy)
           << ")";
  if (isa<ttg::PartitionedSharedEncodingAttr>(srcTy.getEncoding()) &&
      (!ttg::isPaddedEncoding(srcTy.getEncoding()) ||
       !ttg::isPaddedEncoding(dstTy.getEncoding())))
    return errorOp->emitError() << "TLXRewriteLocalAlias can only alias a "
                                   "partitioned layout whose pieces are padded";
  int64_t srcBits = getMemDescStorageBits(srcTy);
  int64_t dstBits = getMemDescStorageBits(dstTy);

  if (dstBits <= srcBits) {
    auto view = ttg::MemDescReinterpretOp::create(builder, loc, dstTy, base);
    // Explicit storage aliases may intentionally expose the same allocation
    // through a different padded address mapping.
    if (ttg::isPaddedEncoding(srcTy.getEncoding()) ||
        ttg::isPaddedEncoding(dstTy.getEncoding()))
      view->setAttr("tlx.storage_alias_view", builder.getUnitAttr());
    return view.getResult();
  }

  return errorOp->emitError()
         << "TLXRewriteLocalAlias cannot view a " << srcBits
         << "-bit allocation as a " << dstBits << "-bit alias";
}

} // namespace

LogicalResult rewriteLocalAlias(ModuleOp m) {
  // Build a closure of all local_alloc and local_alias ops that share the same
  // physical memory
  LDBG("rewriteLocalAlias\n");

  // Forward map: alloc op -> alias ops
  DenseMap<Operation *, SmallVector<tlx::LocalAliasOp, 4>> aliasClasses;
  // Reverse map: alias op -> base alloc op
  DenseMap<tlx::LocalAliasOp, Operation *> aliasToAlloc;

  // Collect alias ops and bucket them by their base local alloc.
  WalkResult result = m.walk([&](Operation *op) -> WalkResult {
    if (isa<ttg::LocalAllocOp, ttng::TMEMAllocOp>(op)) {
      assert(aliasClasses.count(op) == 0 && "Duplicate alloc op");
      aliasClasses[op] = {};
    } else if (auto aliasOp = dyn_cast<tlx::LocalAliasOp>(op)) {
      auto aliasType = cast<ttg::MemDescType>(aliasOp.getResult().getType());
      if (!isa<ttg::LayoutEncodingTrait>(aliasType.getEncoding())) {
        // An unused TMEM view may still have its placeholder encoding.
        if (aliasOp.getResult().use_empty()) {
          aliasOp.erase();
          return WalkResult::advance();
        }
        aliasOp.emitError(
            "cannot rewrite a live local alias with an unresolved "
            "layout");
        return WalkResult::interrupt();
      }
      auto alias = aliasOp.getSrc();
      auto srcOp = alias.getDefiningOp();
      if (isa<ttg::LocalAllocOp, ttng::TMEMAllocOp>(srcOp)) {
        assert(aliasClasses.count(srcOp) && "Base alloc op not in map");
        aliasClasses[srcOp].push_back(aliasOp);
        aliasToAlloc[aliasOp] = srcOp;
      } else if (auto srcAliasOp = dyn_cast<tlx::LocalAliasOp>(srcOp)) {
        srcOp = aliasToAlloc[srcAliasOp];
        assert(srcOp && "Alias op must refer to a local alloc");
        assert(aliasClasses.count(srcOp) && "Base alloc not in map");
        aliasClasses[srcOp].push_back(aliasOp);
        aliasToAlloc[aliasOp] = srcOp;
      } else {
        op->emitError(
            "LocalAliasOp must refer to a local_alloc or local_alias op");
        return WalkResult::interrupt();
      }
    }
    return WalkResult::advance();
  });

  if (result.wasInterrupted()) {
    return failure();
  }

  LLVM_DEBUG({
    LDBG("Alias classes");
    for (auto &kv : aliasClasses) {
      Operation *allocOp = kv.first;
      auto &aliases = kv.second;
      DBGS() << "  Base alloc: ";
      allocOp->dump();
      for (auto alias : aliases) {
        DBGS() << "     aliases: ";
        alias->dump();
      }
      llvm::dbgs() << "\n";
    }
  });

  if (aliasToAlloc.empty()) {
    LDBG("No LocalAliasOp");
    return success();
  }

  // Select the type with the largest physical storage span in each alias
  // class. Logical element count is insufficient for padded layouts: a view
  // with the same or fewer logical elements may still require more storage.
  DenseMap<Operation *, ttg::MemDescType> allocToMaxStorageType;
  for (auto &kv : aliasClasses) {
    auto allocOp = kv.first;
    auto &aliases = kv.second;
    // Allocations without aliases do not participate in storage reuse. In
    // particular, barrier arrays may have an NPOT extent that is legal for a
    // memdesc but cannot be converted to a LinearLayout.
    if (aliases.empty())
      continue;
    auto allocType =
        dyn_cast<ttg::MemDescType>(allocOp->getResult(0).getType());
    if (!isa<ttg::LayoutEncodingTrait>(allocType.getEncoding()))
      return allocOp->emitError("cannot rewrite a local allocation with an "
                                "unresolved layout");
    auto maxStorageType = allocType;
    auto maxStorageSize = getMemDescStorageBits(allocType);
    for (tlx::LocalAliasOp alias : aliases) {
      auto aliasType = dyn_cast<ttg::MemDescType>(alias.getResult().getType());
      auto aliasStorageSize = getMemDescStorageBits(aliasType);
      if (aliasStorageSize > maxStorageSize) {
        maxStorageType = aliasType;
        maxStorageSize = aliasStorageSize;
      }
    }
    allocToMaxStorageType[allocOp] = maxStorageType;
  }

  LLVM_DEBUG({
    llvm::dbgs() << "\n\n";
    LDBG("Max storage type for each alloc op");
    for (auto &kv : allocToMaxStorageType) {
      auto allocOp = kv.first;
      auto maxStorageType = kv.second;
      DBGS() << "  alloc: ";
      allocOp->dump();
      DBGS() << "     max storage type: ";
      maxStorageType.dump();
      llvm::dbgs() << "\n";
    }
  });

  // Create a new local_alloc op for each alias class if the max storage type
  // isn't the same as the base alloc type
  DenseMap<Operation *, Operation *> allocToNewAlloc;
  OpBuilder builder(m.getContext());
  for (auto &kv : aliasClasses) {
    Operation *baseAllocOp = kv.first;
    if (kv.second.empty())
      continue;
    auto baseAllocType =
        dyn_cast<ttg::MemDescType>(baseAllocOp->getResult(0).getType());

    ttg::MemDescType maxType = allocToMaxStorageType[baseAllocOp];
    if (maxType != baseAllocType) {
      // Need a new alloc with the larger type.
      builder.setInsertionPoint(baseAllocOp);
      Operation *newAllocOp = nullptr;
      if (isa<ttg::LocalAllocOp>(baseAllocOp)) {
        newAllocOp =
            ttg::LocalAllocOp::create(builder, baseAllocOp->getLoc(), maxType);
      } else {
        assert(isa<ttng::TMEMAllocOp>(baseAllocOp) && "Unexpected alloc op");
        newAllocOp = ttng::TMEMAllocOp::create(builder, baseAllocOp->getLoc(),
                                               maxType, nullptr);
      }
      // Save mapping so we can rewrite uses later.
      allocToNewAlloc[baseAllocOp] = newAllocOp;
    }
  }

  // Rewrite uses of local_alias ops to use the new local_alloc op.
  for (auto &kv : aliasClasses) {
    if (kv.second.empty())
      continue;
    // Replace the base alloc op with the new one if it exists.
    Operation *baseAllocOp = kv.first;
    if (Operation *newAllocOp = allocToNewAlloc.lookup(baseAllocOp)) {
      // Create a memdesc reinterpret op to convert the new alloc to the base
      // alloc
      LLVM_DEBUG({
        llvm::dbgs() << "\n";
        DBGS() << "Rewrite base alloc: ";
        baseAllocOp->dump();
        DBGS() << "  to: ";
        newAllocOp->dump();
      });

      builder.setInsertionPoint(baseAllocOp);
      auto baseAllocType =
          dyn_cast<ttg::MemDescType>(baseAllocOp->getResult(0).getType());
      FailureOr<Value> newAllocToBaseAlloc =
          emitAliasView(builder, baseAllocOp, baseAllocOp->getLoc(),
                        newAllocOp->getResult(0), baseAllocType);
      if (failed(newAllocToBaseAlloc))
        return failure();
      baseAllocOp->getResult(0).replaceAllUsesWith(*newAllocToBaseAlloc);
      baseAllocOp->erase();
      baseAllocOp = newAllocOp;
    }

    // Rewrite all alias ops in the class to use the new/base alloc op.
    auto &aliases = kv.second;
    for (tlx::LocalAliasOp aliasOp : aliases) {
      LLVM_DEBUG({
        llvm::dbgs() << "\n";
        DBGS() << "Rewrite alias: ";
        aliasOp->dump();
      });
      builder.setInsertionPoint(aliasOp);
      auto aliasType = cast<ttg::MemDescType>(aliasOp.getResult().getType());
      FailureOr<Value> baseAllocToAlias =
          emitAliasView(builder, aliasOp, baseAllocOp->getLoc(),
                        baseAllocOp->getResult(0), aliasType);
      if (failed(baseAllocToAlias))
        return failure();
      aliasOp.getResult().replaceAllUsesWith(*baseAllocToAlias);
      aliasOp->erase();
    }
  }

  return success();
}

struct TLXRewriteLocalAliasPass
    : public impl::TLXRewriteLocalAliasBase<TLXRewriteLocalAliasPass> {
public:
  using impl::TLXRewriteLocalAliasBase<
      TLXRewriteLocalAliasPass>::TLXRewriteLocalAliasBase;

  void runOnOperation() override {
    ModuleOp m = getOperation();
    if (failed(tlx::rewriteLocalAlias(m))) {
      signalPassFailure();
    }
  }
};
} // namespace tlx
} // namespace triton
} // namespace mlir
