#include "Dialect/TritonAMDGPU/IR/Dialect.h"
#include "Dialect/TritonAMDGPU/IR/TargetFeatures.h"
#include "TritonAMDGPUTransforms/Passes.h"
#include "amd/lib/TritonAMDGPUTransforms/Utility.h"
#include "mlir/Pass/PassManager.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/Triton/IR/Utility.h"
#include "triton/Dialect/TritonGPU/IR/Attributes.h"
#include "triton/Dialect/TritonGPU/Transforms/DescriptorMemoryLayouts.h"
#include "triton/Dialect/TritonGPU/Transforms/Utility.h"
#include "llvm/ADT/STLExtras.h"

namespace tt = mlir::triton;
namespace ttg = mlir::triton::gpu;
using mlir::triton::amdgpu::TargetFeatures;

#define DEBUG_TYPE "tritonamdgpu-optimize-descriptor-encoding"
#define DBGS() (llvm::dbgs() << "[" DEBUG_TYPE "]: ")
#define LDBG(X) LLVM_DEBUG(DBGS() << X << "\n")

namespace {

static Attribute unwrapPinnedSharedLayout(Attribute encoding) {
  while (auto pinned = dyn_cast<ttg::PinnedEncodingTrait>(encoding))
    encoding = pinned.getPinnedLayout();
  if (auto partitioned = dyn_cast<ttg::PartitionedSharedEncodingAttr>(encoding))
    return ttg::PartitionedSharedEncodingAttr::get(
        encoding.getContext(), partitioned.getNumPartitions(),
        partitioned.getNumGroups(), partitioned.getPartitionDim(),
        cast<ttg::SharedEncodingTrait>(
            unwrapPinnedSharedLayout(partitioned.getPartitionLayout())));
  return encoding;
}

// If all the transitive uses of the given value have are used by a convert to
// the same dot operand encoding, return true and get the shared encoding that
// needs to be used to be compatible with users' layouts.
static std::optional<ttg::PaddedSharedEncodingAttr>
getSharedEncIfAllUsersAreDotEncPadded(Value loadedValue,
                                      const TargetFeatures &targetFeatures) {
  ttg::PaddedSharedEncodingAttr attr;
  for (Operation *user : loadedValue.getUsers()) {
    LDBG(" getSharedEncIfAllUsersAreDotEnc current user: " << *user);
    if (user->getNumResults() != 1)
      return std::nullopt;

    ttg::PaddedSharedEncodingAttr tempAttr;
    Value userResult = user->getResult(0);
    Type userResType = userResult.getType();
    if (auto memDesc = dyn_cast<ttg::MemDescType>(userResType)) {
      // First time we find a shared encoding in the chain, save it and try to
      // use it if it is compatible with the other users.
      tempAttr = cast<ttg::PaddedSharedEncodingAttr>(memDesc.getEncoding());
      auto newAttr = getSharedEncIfAllUsersAreDotEncPadded(user->getResult(0),
                                                           targetFeatures);

      if (!newAttr.has_value())
        return std::nullopt;

      auto interval = tempAttr.getIntervals()[0];
      auto padding = tempAttr.getPaddings()[0];
      // Update interval and padding if we find a compatible shared encoding
      // down the chain
      if (newAttr.has_value() && *newAttr) {
        interval = newAttr->getIntervals()[0];
        padding = newAttr->getPaddings()[0];
      }

      tempAttr = ttg::PaddedSharedEncodingAttr::get(
          tempAttr.getContext(), interval, padding,
          tempAttr.getLinearComponent());
    } else {
      if (!(isa<ttg::ConvertLayoutOp>(user) ||
            user->hasTrait<OpTrait::LocalLoadTrait>()))
        return std::nullopt;

      auto srcTy = cast<ttg::TensorOrMemDesc>(loadedValue.getType());
      auto order = getOrderForMemory(srcTy);
      SmallVector<unsigned> sharedOrder;
      int rank = order.size();
      // TODO rework this when shared -> dotOperand conversions support
      // arbitrary shared memory ordering
      if (rank == 3) {
        // Move the batch dimension (dim #0) to be the last so that it will be
        // the slowest varying dimension.
        for (unsigned i = 0; i < rank; ++i)
          if (order[i] != 0)
            sharedOrder.emplace_back(order[i]);
        sharedOrder.emplace_back(0);
      } else {
        sharedOrder = order;
      }

      auto userResEnc = cast<ttg::TensorOrMemDesc>(userResType).getEncoding();
      if (auto dotOpEnc = dyn_cast<ttg::DotOperandEncodingAttr>(userResEnc)) {
        // For async descriptor loads, enable padding.
        tempAttr = composePaddedLayout(targetFeatures, dotOpEnc.getOpIdx(),
                                       srcTy, sharedOrder);
      } else if (auto llEnc = dyn_cast<ttg::LinearEncodingAttr>(userResEnc)) {
        // We use linear layout directly for scaled dot fp8 operands. For such
        // cases, we need to look further down the def-use chain to find the dot
        // op for the wmma layout to deduce operand index and other information.
        // Scales stay excluded here, unlike in the pipeliner: a descriptor
        // load goes through LDS whatever this returns, composePaddedLayout
        // only knows operands 0 and 1, and a scale without a desired
        // encoding takes the padded fallback.
        unsigned opIdx;
        unsigned vecSize;
        bool transposed = false;
        if (auto dotEnc = getDotEncoding<ttg::AMDWmmaEncodingAttr>(
                userResult, &opIdx, &vecSize, &transposed)) {
          // A tt.trans between the load and the dot swaps which dimension of
          // srcTy is K, so the operand is laid out like the other one.
          tempAttr = composePaddedLayout(targetFeatures,
                                         transposed ? 1 - opIdx : opIdx, srcTy,
                                         sharedOrder);
        }
      }
    }
    // Check that the shared encodings needed by the users are compatible.
    if (!tempAttr || (attr != nullptr && attr != tempAttr))
      return std::nullopt;
    attr = tempAttr;
  }
  return attr;
}
} // anonymous namespace

namespace mlir {

// Walk the uses of descriptor loads and find a favorable encoding to use.
// Attach the desired encoding as a discardable attribute to descriptor loads.
// assignMemoryLayouts will propagate this attribute to rest of the descriptors
static void computeDesiredEncodingAttr(mlir::ModuleOp &m) {
  auto targetFeatures = TargetFeatures::fromModuleOp(m);
  for (auto f : m.getOps<tt::FuncOp>()) {
    f.walk([&](tt::DescriptorLoadOp load) {
      auto paddedEncoding =
          getSharedEncIfAllUsersAreDotEncPadded(load, targetFeatures);
      if (paddedEncoding) {
        load->setDiscardableAttr("tt.desired_encoding", *paddedEncoding);
        LDBG("Desired encoding: " << *paddedEncoding);
      }
    });
  }
}

class AMDGPUAssignDescriptorMemoryLayouts
    : public ttg::AssignDescriptorMemoryLayouts {
public:
  AMDGPUAssignDescriptorMemoryLayouts() = default;

private:
  Attribute getDesiredDescriptorEncoding(
      TypedValue<tt::TensorDescType> descriptor) override;
  Attribute buildFallbackSharedEncoding(mlir::MLIRContext *ctx,
                                        ArrayRef<int64_t> shape,
                                        ArrayRef<unsigned> order,
                                        ttg::CGAEncodingAttr cgaLayout,
                                        Type elementType) override;
  bool isCompatibleSharedEncoding(Attribute enc) override;
};

Attribute AMDGPUAssignDescriptorMemoryLayouts::getDesiredDescriptorEncoding(
    TypedValue<tt::TensorDescType> descriptor) {
  SmallVector<Value> worklist{descriptor};
  SmallVector<Value> visited;
  Attribute desiredEncoding;

  auto mergeEncoding = [&](ttg::MemDescType memoryType) {
    Attribute encoding = unwrapPinnedSharedLayout(memoryType.getEncoding());
    // TDM lowering uses the descriptor's partition mapping to select the LDS
    // base and distribute work across waves. Keeping only its padded child
    // would make the descriptor and the destination disagree physically.
    encoding = getCompatibleSharedEncoding(encoding, memoryType.getShape(),
                                           memoryType.getElementType());
    if (!encoding)
      return true;
    // Compare descriptor encodings, not allocation types. A full tile and a
    // slice of a larger allocation may require exactly the same descriptor.
    // The TDM verifier separately checks that the tile's physical strides
    // agree with the preserved allocation layout.
    auto descTy = descriptor.getType();
    // A descriptor whose tile does not split into the allocation's partition
    // pieces (e.g. a rank-reducing one) cannot use its layout. Leave it to the
    // fallback encoding; the TDM verifier then reports the mismatch.
    if (auto partitioned =
            dyn_cast<ttg::PartitionedSharedEncodingAttr>(encoding);
        partitioned && !ttg::isPartitionedEncodingCompatibleWithShape(
                           partitioned, descTy.getShape()))
      return false;
    auto tensorTy = RankedTensorType::get(descTy.getShape(),
                                          descTy.getElementType(), encoding);
    encoding = ttg::updateEncodingForShape(
        nullptr, cast<ttg::SharedEncodingTrait>(encoding), tensorTy);
    if (desiredEncoding && desiredEncoding != encoding)
      return false;
    desiredEncoding = encoding;
    return true;
  };

  while (!worklist.empty()) {
    Value value = worklist.pop_back_val();
    if (llvm::is_contained(visited, value))
      continue;
    visited.push_back(value);

    for (Operation *user : value.getUsers()) {
      if (auto update =
              dyn_cast<triton::amdgpu::UpdateTensorDescriptorOp>(user)) {
        if (update.getDesc() == value)
          worklist.push_back(update.getResult());
        continue;
      }

      ttg::MemDescType memoryType;
      if (auto load =
              dyn_cast<triton::amdgpu::AsyncTDMCopyGlobalToLocalOp>(user)) {
        if (load.getDesc() == value)
          memoryType = load.getResult().getType();
      } else if (auto fused =
                     dyn_cast<triton::amdgpu::AsyncTDMFusedCopyGlobalToLocalOp>(
                         user)) {
        for (auto [desc, dest] :
             llvm::zip_equal(fused.getDescs(), fused.getDests())) {
          if (desc != value)
            continue;
          if (!mergeEncoding(cast<ttg::MemDescType>(dest.getType())))
            return {};
        }
        continue;
      } else if (auto store =
                     dyn_cast<triton::amdgpu::AsyncTDMCopyLocalToGlobalOp>(
                         user)) {
        if (store.getDesc() == value)
          memoryType = store.getSrc().getType();
      } else if (auto gather =
                     dyn_cast<triton::amdgpu::AsyncTDMGatherOp>(user)) {
        if (gather.getDesc() == value)
          memoryType = gather.getDst().getType();
      } else if (auto scatter =
                     dyn_cast<triton::amdgpu::AsyncTDMScatterOp>(user)) {
        if (scatter.getDesc() == value)
          memoryType = scatter.getSrc().getType();
      }

      if (!memoryType)
        continue;

      if (!mergeEncoding(memoryType))
        return {};
    }
  }

  return desiredEncoding;
}

Attribute AMDGPUAssignDescriptorMemoryLayouts::buildFallbackSharedEncoding(
    mlir::MLIRContext *ctx, ArrayRef<int64_t> shape, ArrayRef<unsigned> order,
    ttg::CGAEncodingAttr cgaLayout, Type elementType) {
  auto blockShapePerCTA =
      triton::gpu::getShapePerCTA(cgaLayout.getCTASplitNum(), shape);
  auto elemWidth = getIntOrFloatOrPtrBitWidth(elementType);
  unsigned padAmount = 128 / elemWidth;
  // Restrict pad interval (calculated from TDM descriptor's pad
  // interval field) Fallback to swizzled encoding if the interval
  // exceeds this limit.
  // TODO: Query pad interval limit from target info
  unsigned maxPadIntervalElements = 256u * 32 / elemWidth;
  unsigned padInterval = static_cast<unsigned>(blockShapePerCTA[order[0]]);
  if (padInterval > maxPadIntervalElements) {
    return ttg::SwizzledSharedEncodingAttr::get(ctx, 1, 1, 1, order, cgaLayout);
  }

  return ttg::PaddedSharedEncodingAttr::get(ctx, {{padInterval, padAmount}},
                                            order, shape, cgaLayout);
}

bool AMDGPUAssignDescriptorMemoryLayouts::isCompatibleSharedEncoding(
    Attribute enc) {
  if (auto partitioned = dyn_cast<ttg::PartitionedSharedEncodingAttr>(enc))
    return isCompatibleSharedEncoding(partitioned.getPartitionLayout());
  return isa<ttg::PaddedSharedEncodingAttr, ttg::SwizzledSharedEncodingAttr>(
      enc);
}

#define GEN_PASS_DEF_TRITONAMDGPUOPTIMIZEDESCRIPTORENCODING
#include "TritonAMDGPUTransforms/Passes.h.inc"

// This pass assigns encoding to each descriptor in the function. Descriptors
// are created using `tl.make_tensor_descriptor` or passed in as arguments to
// the kernel. They are used by TDM load/store/gather/scatter. We assign
// shared memory encoding (e.g., padded) to the descriptors and use it for
// deriving encodings on descriptor ops including load/store/gather/scatter.
// The pass works in two phases: First, we derive a favorable encoding for
// each descriptor based on its uses (e.g., load -> tt.dot) and store it as
// EncodingInfo for each descriptor. The EncodingInfo is propagated to other
// desc descriptors through fixed point iteration. Finally, the computed
// EncodingInfo is fully materialized and assigned to the descriptors.
// Example:
//   %d = tt.make_tensor_descriptor ...   ; no encoding yet
//   %r = scf.for ... iter_args(%di = %d) -> ... {
//     %x = tt.descriptor_load %di ... ; use gives desired encoding for %di
//     %y = tt.dot %x, %b, %c           ; encoding from dot
//     scf.yield %di                    ; same encoding is propagated
//   }
//
struct TritonAMDGPUOptimizeDescriptorEncodingPass
    : impl::TritonAMDGPUOptimizeDescriptorEncodingBase<
          TritonAMDGPUOptimizeDescriptorEncodingPass> {
  void runOnOperation() override {
    mlir::ModuleOp m = getOperation();

    computeDesiredEncodingAttr(m);

    AMDGPUAssignDescriptorMemoryLayouts assignMemoryLayouts;
    assignMemoryLayouts.assignMemoryLayouts(m);

    // Remove temporary discardable attributes used during encoding assignment
    for (auto f : m.getOps<tt::FuncOp>()) {
      f.walk([](tt::DescriptorLoadOp load) {
        load->removeDiscardableAttr("tt.desired_encoding");
      });
    }
  }
};

} // namespace mlir
