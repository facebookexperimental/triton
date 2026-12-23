#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Interfaces/ControlFlowInterfaces.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/Pass.h"
#include "triton/Analysis/AxisInfo.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/Triton/IR/Utility.h"
#include "triton/Dialect/Triton/Transforms/Passes.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonNvidiaGPU/IR/Dialect.h"
#include "triton/Tools/Sys/GetEnv.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/EquivalenceClasses.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/MathExtras.h"

namespace mlir::triton {

#define GEN_PASS_DEF_TRITONNPOTPAD
#include "triton/Dialect/Triton/Transforms/Passes.h.inc"

namespace {

bool isNpot(ArrayRef<int64_t> shape) {
  return llvm::any_of(shape, [](int64_t d) { return !llvm::isPowerOf2_64(d); });
}

// A memdesc's tile rank for tensor memory, by MemDescType::verify's
// rule: 2. Shared memory takes the encoding's rank in tileDims.
// 0 if neither applies.
static unsigned tileRank(gpu::MemDescType type) {
  if (isa_and_present<nvidia_gpu::TensorMemorySpaceAttr>(
          type.getMemorySpace()) ||
      isa<nvidia_gpu::TensorMemoryEncodingAttr,
          nvidia_gpu::TensorMemoryScalesEncodingAttr>(type.getEncoding()))
    return 2;
  return 0;
}

// The tile dims of a memdesc shape: the suffix past the leading
// buffer-count dims. A rank-equal memdesc has none, so a leading
// stage count there is a tile extent (MemDescType::verify's rule).
static ArrayRef<int64_t> tileDims(gpu::MemDescType type,
                                  ArrayRef<int64_t> shape) {
  if (auto enc = dyn_cast<gpu::LayoutEncodingTrait>(type.getEncoding());
      enc && shape.size() > static_cast<size_t>(enc.getRank()))
    return gpu::dropPipeliningDim(shape, type.getEncoding());
  unsigned rank = tileRank(type);
  return shape.drop_front(rank && shape.size() > rank ? shape.size() - rank
                                                      : 0);
}

// Rank-1 buffers are exact when the cover's leading offsets hold them or
// they are allocated at the cover. Padded tiles never are: allocation pads
// them, while toLinearLayout reads only the dense component.
static bool tileIsExact(Attribute encoding, ArrayRef<int64_t> tile,
                        ArrayRef<int64_t> allocShape) {
  if (isa<gpu::PaddedSharedEncodingAttr>(encoding))
    return false;
  if (tile.size() == 2)
    return succeeded(gpu::getNpotDenseSharedLayout(encoding, tile));
  return gpu::holdsNpotPow2AllocShape(encoding, allocShape);
}

bool touchesNpot(Type type) {
  if (auto ptr = dyn_cast<PointerType>(type))
    return touchesNpot(ptr.getPointeeType());
  if (auto desc = dyn_cast<TensorDescInterface>(type))
    return isNpot(desc.getShape());
  if (auto memDesc = dyn_cast<gpu::MemDescType>(type))
    return isNpot(tileDims(memDesc, memDesc.getShape()));
  auto shaped = dyn_cast<ShapedType>(type);
  return shaped && shaped.hasRank() && isNpot(shaped.getShape());
}

RankedTensorType padded(RankedTensorType type) {
  return type.clone(llvm::map_to_vector(type.getShape(), [](int64_t d) {
    return static_cast<int64_t>(llvm::PowerOf2Ceil(d));
  }));
}

// Pads each extent to its pow2 cover, except a leading buffer-count
// dim, which is a count, not an extent.
SmallVector<int64_t> paddedMemDescShape(ArrayRef<int64_t> shape,
                                        gpu::MemDescType type) {
  size_t skip = shape.size() - tileDims(type, shape).size();
  SmallVector<int64_t> out;
  for (auto [i, d] : llvm::enumerate(shape))
    out.push_back(i < skip ? d : static_cast<int64_t>(llvm::PowerOf2Ceil(d)));
  return out;
}

// Split src and dst into groups of dims with equal element counts. Only a
// group's leading non-unit dim may pad, so its live elements stay a row-major
// prefix on both sides.
bool padsOnlyGroupLeads(ArrayRef<int64_t> src, ArrayRef<int64_t> dst) {
  auto leadOnly = [](ArrayRef<int64_t> group) {
    auto rest = group.drop_while([](int64_t d) { return d == 1; });
    return rest.empty() || !isNpot(rest.drop_front());
  };
  size_t i = 0, j = 0;
  while (i < src.size() || j < dst.size()) {
    size_t i0 = i, j0 = j;
    int64_t srcElems = 1, dstElems = 1;
    do {
      if (srcElems <= dstElems && i < src.size())
        srcElems *= src[i++];
      else if (j < dst.size())
        dstElems *= dst[j++];
      else
        return false;
    } while (srcElems != dstElems);
    if (!leadOnly(src.slice(i0, i - i0)) || !leadOnly(dst.slice(j0, j - j0)))
      return false;
  }
  return true;
}

bool combines(ValueRange operands, Value lhs, Value rhs) {
  return operands.size() == 2 && ((operands[0] == lhs && operands[1] == rhs) ||
                                  (operands[0] == rhs && operands[1] == lhs));
}

// The exact identity of a single-op combiner, else null. getNeutralElement
// gives +0.0 for addf, and for float max/min an inf or NaN that some types
// lack; for those the largest finite value is exact.
TypedAttr identityOf(Operation *combiner) {
  Type type = combiner->getResult(0).getType();
  Builder b(type.getContext());
  if (isa<arith::AddFOp>(combiner))
    return b.getFloatAttr(type, -0.0);
  bool isNum = isa<arith::MaxNumFOp, arith::MinNumFOp>(combiner);
  if (isNum || isa<arith::MaximumFOp, arith::MinimumFOp>(combiner)) {
    const llvm::fltSemantics &sem = cast<FloatType>(type).getFloatSemantics();
    bool isMax = isa<arith::MaximumFOp, arith::MaxNumFOp>(combiner);
    if (isNum ? !APFloat::semanticsHasNaN(sem) : !APFloat::semanticsHasInf(sem))
      return b.getFloatAttr(type, APFloat::getLargest(sem, /*Negative=*/isMax));
  }
  return arith::getNeutralElement(combiner).value_or(TypedAttr());
}

// True if each result is a select, max, min, and or or of its two inputs, so
// combine(x, x) == x and the last live lane can stand in for the pad lanes.
bool isIdempotent(Region &combine) {
  Block &block = combine.front();
  unsigned n = block.getNumArguments() / 2;
  for (auto [k, result] :
       llvm::enumerate(block.getTerminator()->getOperands())) {
    Operation *def = result.getDefiningOp();
    if (!def)
      return false;
    std::optional<ValueRange> inputs =
        llvm::TypeSwitch<Operation *, std::optional<ValueRange>>(def)
            .Case([](arith::SelectOp op) {
              return std::optional<ValueRange>(op->getOperands().drop_front());
            })
            .Case<arith::MaxNumFOp, arith::MinNumFOp, arith::MaximumFOp,
                  arith::MinimumFOp, arith::MaxSIOp, arith::MinSIOp,
                  arith::MaxUIOp, arith::MinUIOp, arith::AndIOp, arith::OrIOp>(
                [](Operation *op) {
                  return std::optional<ValueRange>(op->getOperands());
                })
            .Default(std::optional<ValueRange>());
    if (!inputs ||
        !combines(*inputs, block.getArgument(k), block.getArgument(n + k)))
      return false;
  }
  return true;
}

// Whether a memdesc's tile dims are NPOT, judged on the
// allocation it names with buffer dims skipped, so a stage
// count alone never makes a memdesc an NPOT member.
static bool allocTileIsNpot(gpu::MemDescType mem) {
  return isNpot(tileDims(mem, mem.getAllocShape()));
}

// Whether a type joins a padded component: it touches NPOT, or
// it is a memdesc whose tile dims are NPOT (retype's rule).
static bool joinsPadded(Type type) {
  if (touchesNpot(type))
    return true;
  auto mem = dyn_cast<gpu::MemDescType>(type);
  return mem && allocTileIsNpot(mem);
}

static bool joinsPadded(Value v) { return joinsPadded(v.getType()); }

static gpu::WarpSpecializePartitionsOp getNpotPartitions(Operation *op) {
  auto partitions = dyn_cast<gpu::WarpSpecializePartitionsOp>(op);
  if (!partitions || !tools::isNpotAllowed())
    return {};
  return partitions;
}

SmallVector<Value> npotValues(Operation *op) {
  // Captures forward independently; they do not share an op-wide layout.
  if (getNpotPartitions(op))
    return {};
  SmallVector<Value> values(op->getOperands());
  llvm::append_range(values, op->getResults());
  for (Region &region : op->getRegions())
    for (Block &block : region)
      llvm::append_range(values, block.getArguments());
  llvm::erase_if(values, [](Value v) { return !joinsPadded(v); });
  return values;
}

// Whether a function's signature joins a padded component, by
// the same rule the retype uses (a memdesc by its alloc tile).
static bool signatureJoinsPadded(Operation *op) {
  auto func = dyn_cast<FunctionOpInterface>(op);
  if (!func)
    return false;
  return llvm::any_of(func.getArgumentTypes(),
                      [](Type type) { return joinsPadded(type); }) ||
         llvm::any_of(func.getResultTypes(),
                      [](Type type) { return joinsPadded(type); });
}

// Padding needs a mask to keep a pad lane's side effect from landing. An atomic
// without a predicate can't be masked, nor can a TMA op's box or a function
// signature, so selection keeps its component exact where it can.
static bool hasPaddedLowering(Operation *op) {
  if (signatureJoinsPadded(op))
    return false;
  return !(isa<AtomicOpInterface>(op) && !isa<PredicatedOpInterface>(op)) &&
         !isa<DescriptorStoreLikeOpInterface>(op) &&
         !isa<nvidia_gpu::TMAOpInterface>(op);
}

// An exact shared shape is legal iff the encoding's own
// dense-layout rule holds it: the same judgment allocation and
// MemDescType::verify make for the tile.
static bool hasExactSharedShape(gpu::MemDescType type) {
  if (!isa<gpu::SharedEncodingTrait>(type.getEncoding()))
    return false;
  return tileIsExact(type.getEncoding(), tileDims(type, type.getShape()),
                     type.getAllocShape());
}

static bool hasFileLoc(Operation *op) {
  return bool(op->getLoc()->findInstanceOf<FileLineColLoc>());
}

// Whether an encoded tensor's encoding is legal at its NPOT shape,
// judged by the encoding's own rules: exactness, for MMA encodings
// and every other encoding alike.
static bool isLegalEncodedNpotTensor(RankedTensorType type) {
  if (!touchesNpot(type) || !type.getEncoding())
    return true;
  return gpu::hasExactNpotLayout(type);
}

// Whether a tensor's layout is fixed by a legal non-linear
// encoding: the pass does not choose a layout for such a tensor.
static bool hasFixedLegalEncoding(RankedTensorType type) {
  return type.getEncoding() &&
         !isa<gpu::LinearEncodingAttr>(type.getEncoding()) &&
         isLegalEncodedNpotTensor(type);
}

// Whether an NPOT type's shape is decided by an encoding rather
// than chosen by this pass; unencoded tensors are never gated.
static bool hasGatedEncoding(Type type) {
  if (!touchesNpot(type))
    return false;
  if (auto tensor = dyn_cast<RankedTensorType>(type))
    return tensor.getEncoding() != nullptr;
  if (auto desc = dyn_cast<TensorDescType>(type))
    return desc.getSharedLayout() != nullptr;
  return true;
}

// Whether a memdesc is a legal view of its allocation: judge
// the allocation's tile in the encoding (a pow2 tile is its own
// cover). A type that is its own allocation is judged by
// hasExactSharedShape.
static bool isLegalMemdescView(gpu::MemDescType type) {
  auto shape = tileDims(type, type.getShape());
  auto alloc = tileDims(type, type.getAllocShape());
  if (shape == alloc)
    return false;
  if (llvm::all_of(alloc, llvm::isPowerOf2_64))
    return true;
  return tileIsExact(type.getEncoding(), alloc, type.getAllocShape());
}

// A padded writer covers each tile dim's pow2 cover. Where a dim
// grows, the view must span its allocation there, so the growth lands
// in the allocation's own pad and never in a neighbouring view.
static bool paddedExtentStaysWithinView(Value dstVal) {
  auto dst = cast<gpu::MemDescType>(dstVal.getType());
  auto tile = tileDims(dst, dst.getShape());
  auto alloc = tileDims(dst, dst.getAllocShape()).take_back(tile.size());
  return llvm::all_of(llvm::zip_equal(tile, alloc), [](auto dims) {
    auto [extent, allocExtent] = dims;
    return llvm::isPowerOf2_64(extent) || extent == allocExtent;
  });
}

// memdesc_index takes only whole buffers of an allocation (its
// multibuffer-prefix rule), so its source must still span the
// allocation in every tile dim once both are padded.
static bool padsToWholeBuffers(gpu::MemDescType src) {
  SmallVector<int64_t> shape = paddedMemDescShape(src.getShape(), src);
  SmallVector<int64_t> alloc = paddedMemDescShape(src.getAllocShape(), src);
  return tileDims(src, shape) == tileDims(src, alloc);
}

// A shared tile is legal at its shape when it is exact in its
// encoding, or a view whose allocation's tile is.
static bool isLegalSharedTile(gpu::MemDescType type) {
  return hasExactSharedShape(type) || isLegalMemdescView(type);
}

// Whether a gated NPOT type is legal at its shape, judged by its
// encoding's own rules; a linear encoding is never admitted.
static bool isLegalGatedNpotType(Type type) {
  if (auto tensor = dyn_cast<RankedTensorType>(type))
    return hasFixedLegalEncoding(tensor);
  if (auto memdesc = dyn_cast<gpu::MemDescType>(type))
    return isLegalSharedTile(memdesc);
  return false;
}

// Whether `op` is a TMA op whose NPOT values are all legal
// memdescs or descriptors: it takes no part in the pad choice.
static bool isLegalTmaOp(Operation *op) {
  if (!isa<nvidia_gpu::TMAOpInterface>(op))
    return false;
  auto legal = [&](Type type) {
    if (auto tensor = dyn_cast<RankedTensorType>(type);
        tensor && touchesNpot(tensor))
      return false;
    return !hasGatedEncoding(type) || isLegalGatedNpotType(type);
  };
  return llvm::all_of(op->getOperandTypes(), legal) &&
         llvm::all_of(op->getResultTypes(), legal);
}

// Whether `op` is a metadata-only memdesc view whose result is
// a legal shared tile or a legal view of its allocation.
static bool isLegalMemdescViewOp(Operation *op) {
  if (!op->hasTrait<OpTrait::MemDescViewTrait>() || op->getNumResults() != 1)
    return false;
  auto type = dyn_cast<gpu::MemDescType>(op->getResult(0).getType());
  if (!type)
    return false;
  return isLegalSharedTile(type);
}

// Whether `op` is layout-fixed for its component: it chooses no
// layout, so it does not pad the component on its account.
static bool isLayoutFixed(Operation *op, ArrayRef<Value> values) {
  // A function whose NPOT values are all legal descriptors or
  // shared tiles chooses no layout; its tensor values pad below.
  if (isa<FunctionOpInterface>(op) && llvm::all_of(values, [&](Value v) {
        Type type = v.getType();
        return !isa<RankedTensorType>(type) &&
               (!hasGatedEncoding(type) || isLegalGatedNpotType(type));
      }))
    return true;
  // A metadata-only memdesc view whose result is a legal shared
  // tile or a legal view of its allocation is layout-fixed.
  if (isLegalMemdescViewOp(op))
    return true;
  // A buffer allocation in a legal shared layout is layout-fixed
  // like an anchor: it does not pad its component on its account.
  if (auto alloc = dyn_cast<gpu::LocalAllocOp>(op);
      alloc && isLegalSharedTile(alloc.getType()))
    return true;
  // A memdesc-only layout anchor is judged by its result's
  // shared-tile legality, like an allocation.
  bool memdescOnly = llvm::all_of(
      values, [](Value v) { return isa<gpu::MemDescType>(v.getType()); });
  if (memdescOnly && op->hasTrait<OpTrait::MixedRadixLayoutTrait>() &&
      op->getNumResults() == 1 &&
      isa<gpu::MemDescType>(op->getResult(0).getType()) &&
      isLegalSharedTile(cast<gpu::MemDescType>(op->getResult(0).getType())))
    return true;
  // A TMA op whose NPOT values are all legal is data movement
  // into a layout-fixed destination, like the views above.
  return isLegalTmaOp(op);
}

// Groups the NPOT tensors connected through their ops. A component
// keeps its shape iff its ops lower a mixed-radix layout without an
// unsupported reason and padding would not pay for itself.
class ExactComponents {
public:
  ExactComponents(ModuleOp mod, int numWarps, int threadsPerWarp, int numCTAs,
                  StringRef target, int nonKDim, int numStages,
                  bool useAsyncCopy);
  bool contains(Value v) const {
    return !paddedComponents.contains(components.getLeaderValue(v));
  }
  bool contains(Operation *op) const {
    SmallVector<Value> values = npotValues(op);
    return !values.empty() && contains(values.front());
  }

  const AxisInfo *getAxisInfo(Value value) {
    if (!axisInfo)
      axisInfo.emplace(mod);
    return axisInfo->getAxisInfo(value);
  }

private:
  ModuleOp mod;
  std::optional<ModuleAxisInfoAnalysis> axisInfo;
  llvm::EquivalenceClasses<Value> components;
  DenseSet<Value> paddedComponents;
};

ExactComponents::ExactComponents(ModuleOp mod, int numWarps, int threadsPerWarp,
                                 int numCTAs, StringRef target, int nonKDim,
                                 int numStages, bool useAsyncCopy)
    : mod(mod) {
  mod.walk([&](Operation *op) {
    SmallVector<Value> values = npotValues(op);
    for (Value v : values)
      components.unionSets(values.front(), v);
    if (auto partitions = getNpotPartitions(op))
      for (Region &region : partitions.getPartitionRegions())
        for (auto [capture, arg] : llvm::zip_equal(
                 partitions.getExplicitCaptures(), region.getArguments()))
          if (joinsPadded(capture))
            components.unionSets(capture, arg);
    // A memdesc view and its source take one layout: the view's
    // padding pads the source alike, so they must not split
    // across components, whether either side touches NPOT or not.
    if (op->hasTrait<OpTrait::MemDescViewTrait>() &&
        op->getNumOperands() != 0 && op->getNumResults() != 0 &&
        isa<gpu::MemDescType>(op->getResult(0).getType()) &&
        isa<gpu::MemDescType>(op->getOperand(0).getType()))
      components.unionSets(op->getResult(0), op->getOperand(0));
    // A value forwarded along control flow and the region argument, parent
    // result or block argument it becomes take one layout.
    auto terminator = dyn_cast<RegionBranchTerminatorOpInterface>(op);
    if (auto parent = terminator
                          ? dyn_cast<RegionBranchOpInterface>(op->getParentOp())
                          : nullptr) {
      RegionBranchSuccessorMapping mapping;
      parent.getSuccessorOperandInputMapping(mapping,
                                             RegionBranchPoint(terminator));
      for (auto &[operand, inputs] : mapping)
        for (Value input : inputs)
          if (joinsPadded(input))
            components.unionSets(operand->get(), input);
    }
    if (auto branch = dyn_cast<BranchOpInterface>(op))
      for (OpOperand &operand : op->getOpOperands())
        if (std::optional<BlockArgument> arg =
                branch.getSuccessorBlockArgument(operand.getOperandNumber());
            arg && joinsPadded(*arg))
          components.unionSets(operand.get(), *arg);
    // Every tensor-like value is a member, so contains() can be
    // asked about values that touch no NPOT dim.
    auto insert = [&](Value v) {
      if (isa<gpu::MemDescType, RankedTensorType, TensorDescType>(v.getType()))
        components.unionSets(v, v);
    };
    llvm::for_each(op->getResults(), insert);
    for (Region &region : op->getRegions())
      for (Block &block : region)
        llvm::for_each(block.getArguments(), insert);
  });
  MLIRContext *ctx = mod.getContext();
  // A value reaching expand_dims or a growing broadcast takes its
  // consumer's layout, so tiles alone decide the connected component:
  // consumer-determined values are excluded from both total in-dim size sums.
  auto isConsumerDetermined = [&](Value v) {
    SmallVector<Value> worklist{v};
    DenseSet<Value> seen{v};
    while (!worklist.empty()) {
      Value cur = worklist.pop_back_val();
      auto curShaped = cast<RankedTensorType>(cur.getType());
      for (Operation *user : cur.getUsers()) {
        if (isa<ExpandDimsOp>(user))
          return true;
        if (auto bcast = dyn_cast<BroadcastOp>(user)) {
          if (auto resTy = dyn_cast<RankedTensorType>(bcast.getType());
              resTy && resTy.getNumElements() > curShaped.getNumElements())
            return true;
        }
        if (user->getNumResults() != 1)
          continue;
        Value res = user->getResult(0);
        auto resTy = dyn_cast<RankedTensorType>(res.getType());
        if (resTy && resTy.getShape() == curShaped.getShape() &&
            seen.insert(res).second)
          worklist.push_back(res);
      }
    }
    return false;
  };
  DenseSet<Value> consumerDetermined;
  mod.walk([&](Operation *op) {
    for (Value v : npotValues(op))
      if (isa<RankedTensorType>(v.getType()) && isConsumerDetermined(v))
        consumerDetermined.insert(v);
  });
  auto warpsFor = [&](Block *block) {
    // The pass option still controls the default region and non-specialized
    // code; only explicit worker partitions override it.
    for (; block; block = block->getParentOp()->getBlock())
      if (isa<gpu::WarpSpecializePartitionsOp>(block->getParentOp()))
        return *gpu::maybeLookupNumWarps(block);
    return numWarps;
  };
  // Adds v's total in-dim size (registers x lanes x warps) under its
  // mixed-radix and Blocked layouts to sum; false if v cannot take a
  // mixed-radix layout.
  auto addTotalInDimSizes = [&](Value v, std::pair<int64_t, int64_t> &sum) {
    // A sourced alloc's cost is its source tensor's, counted
    // there, so it adds nothing and does not veto.
    if (auto alloc = v.getDefiningOp<gpu::LocalAllocOp>();
        alloc && alloc.getSrc())
      return true;
    if (auto desc = dyn_cast<TensorDescType>(v.getType()))
      return !desc.getSharedLayout();
    // A memdesc value that is exact in its encoding, or a view
    // whose allocation's tile is, is legal; it takes no part in
    // the register-cost comparison.
    if (auto memdesc = dyn_cast<gpu::MemDescType>(v.getType()))
      return isLegalSharedTile(memdesc);
    auto type = dyn_cast<RankedTensorType>(v.getType());
    if (!type)
      return false;
    // A value in a non-linear encoding has its layout fixed by
    // the encoding: it takes no part in the cost comparison.
    if (type.getEncoding())
      return hasFixedLegalEncoding(type);
    int warps = warpsFor(v.getParentBlock());
    FailureOr<gpu::LinearEncodingAttr> exact = gpu::getMixedRadixEncoding(
        ctx, type.getShape(), warps, threadsPerWarp, numCTAs);
    if (failed(exact))
      return false;
    if (consumerDetermined.contains(v))
      return true;
    ArrayRef<int64_t> pow2 = padded(type).getShape();
    auto pad = gpu::getDefaultBlockedEncoding(ctx, pow2, warps, threadsPerWarp,
                                              numCTAs);
    sum.first += exact->getLinearLayout().getTotalInDimSize();
    sum.second += pad.toLinearLayout(pow2).getTotalInDimSize();
    return true;
  };
  // A load or store takes numel / vector accesses: exact at its
  // NPOT numel and vector, padded at the pow2 numel and the vector
  // AxisInfo proves for its padded pointer.
  auto vectorAccesses =
      [&](Operation *op) -> std::optional<std::pair<int64_t, int64_t>> {
    Value ptr =
        llvm::TypeSwitch<Operation *, Value>(op)
            .Case<LoadOp, StoreOp>([](auto access) { return access.getPtr(); })
            .Default(Value());
    auto type = ptr ? dyn_cast<RankedTensorType>(ptr.getType()) : nullptr;
    if (!type || !isNpot(type.getShape()))
      return std::nullopt;
    const AxisInfo &info = *getAxisInfo(ptr);
    auto order = getOrderFromContiguity(info.getContiguity());
    int warps = warpsFor(op->getBlock());
    int64_t threads = int64_t(warps) * threadsPerWarp;
    unsigned pow2Vector = getAxisInfoVector(info, type, padded(type).getShape(),
                                            order[0], threads);
    unsigned vector =
        getAxisInfoVector(info, type, type.getShape(), order[0], threads);
    unsigned exactVector = gpu::getMixedRadixVector(
        ctx, type.getShape(), vector, order, warps, threadsPerWarp,
        npotStoreTakesPredicatedVector(op));
    return std::make_pair(
        llvm::divideCeil(type.getNumElements(), exactVector),
        llvm::divideCeil(padded(type).getNumElements(), pow2Vector));
  };
  // The pipeliner copies a dot's operands to LDS in the order and vector
  // Coalesce gives their loads: the last dim fastest and 128 bits unless
  // AxisInfo proves otherwise. Only loads in a multi-stage loop are copied.
  auto slowDot = [&](Operation *op) -> std::optional<std::string> {
    auto dot = dyn_cast<DotOpInterface>(op);
    if (!dot)
      return std::nullopt;
    int warps = warpsFor(op->getBlock());
    SmallVector<NpotDotOperandAccess, 2> operands;
    for (Value operand : {dot.getA(), dot.getB()}) {
      // A dot on shared-memory operands has no tensor cost model
      // here, so it takes no part in the slow-dot comparison.
      auto type = dyn_cast<RankedTensorType>(operand.getType());
      if (!type)
        return std::nullopt;
      NpotDotOperandAccess &access = operands.emplace_back();
      access.order =
          llvm::to_vector(llvm::reverse(llvm::seq<unsigned>(type.getRank())));
      access.vector = std::max(128u / type.getElementTypeBitWidth(), 1u);
      access.asyncStages = 0;
      Value src = operand;
      auto trans = operand.getDefiningOp<TransOp>();
      if (trans)
        src = trans.getSrc();
      auto load = src.getDefiningOp<LoadOp>();
      if (!load)
        continue;
      if (auto forOp = load->getParentOfType<scf::ForOp>()) {
        IntegerAttr stages =
            TritonDialect::getLoaded(forOp)->getNumStagesAttrHelper().getAttr(
                forOp);
        int64_t loopStages = stages ? stages.getInt() : numStages;
        if (useAsyncCopy && loopStages > 1)
          access.asyncStages = loopStages;
      }
      const AxisInfo &info = *getAxisInfo(load.getPtr());
      SmallVector<unsigned> order =
          getOrderFromContiguity(info.getContiguity());
      access.order = order;
      if (trans) {
        auto perm = trans.getOrder();
        for (unsigned &dim : access.order)
          dim = llvm::find(perm, dim) - perm.begin();
      }
      access.vector =
          getAxisInfoVector(info, load.getPtr().getType(),
                            cast<RankedTensorType>(load.getType()).getShape(),
                            order[0], int64_t(warps) * threadsPerWarp);
    }
    return getNpotDotSlowReason(op, operands, warps, threadsPerWarp, nonKDim,
                                target);
  };
  // A mixed-radix op's NPOT dim may be on any operand, e.g. a dot's B.
  auto rejects = [&](Operation *op) -> std::optional<std::string> {
    auto mixedRadix = dyn_cast<MixedRadixLayoutOpInterface>(op);
    RankedTensorType type;
    for (Type t : op->getOperandTypes()) {
      if (auto desc = dyn_cast<TensorDescType>(t))
        t = desc.getBlockType();
      type = mixedRadix || isa<DotOpInterface>(op)
                 ? dyn_cast<RankedTensorType>(t)
                 : nullptr;
      if (type && isNpot(type.getShape()))
        break;
      type = nullptr;
    }
    if (!type || type.getEncoding())
      return std::nullopt;
    int warps = warpsFor(op->getBlock());
    FailureOr<gpu::LinearEncodingAttr> exact = gpu::getMixedRadixEncoding(
        ctx, type.getShape(), warps, threadsPerWarp, numCTAs);
    if (failed(exact))
      return std::nullopt;
    if (isa<DescriptorOpInterface>(op))
      return getNpotDescriptorUnsupportedReason(op, exact->getLinearLayout(),
                                                target);
    if (!isa<DotOpInterface>(op))
      return mixedRadix.getMixedRadixUnsupportedReason(
          exact->getLinearLayout());
    return getNpotDotUnsupportedReason(op, exact->getLinearLayout(), target,
                                       warps, nonKDim);
  };
  // A dot or a descriptor remarks its target reason; else a padded connected
  // component remarks the first reason it pads, once.
  using Reasons = llvm::MapVector<Value, std::pair<Operation *, std::string>>;
  Reasons padReasons, slowReasons;
  SmallVector<std::tuple<Value, Operation *, std::string>> deferredRemarks;
  // Leaders whose pad is a legality judgment rather than the
  // generic missing-trait one, so a tensorless component
  // holding one still fails closed.
  DenseSet<Value> hardPadLeaders;
  auto pad = [&](Value leader, Operation *op, std::string reason,
                 bool hard = true) {
    paddedComponents.insert(leader);
    if (hard)
      hardPadLeaders.insert(leader);
    padReasons.try_emplace(leader, op, std::move(reason));
  };
  DenseMap<Value, std::pair<int64_t, int64_t>> totalInDimSizes;
  struct Accesses {
    Operation *first;
    int64_t exact = 0, pow2 = 0;
  };
  llvm::MapVector<Value, Accesses> accesses;
  DenseMap<Value, Operation *> firstOps;
  DenseSet<Value> seen, remarked, unpaddable;
  // A tensor in a non-linear encoding legal at its shape has its
  // layout fixed by its producer, so its component takes no chosen
  // pad; a producer-rejected shape still pads through rejects().
  auto hasFixedLayout = [&](Value v) {
    auto type = dyn_cast<RankedTensorType>(v.getType());
    return type && hasFixedLegalEncoding(type);
  };
  DenseSet<Value> fixedLeaders;
  mod.walk([&](Operation *op) {
    SmallVector<Value> values = npotValues(op);
    if (!values.empty() && llvm::any_of(values, hasFixedLayout))
      fixedLeaders.insert(components.getLeaderValue(values.front()));
  });
  DenseSet<Value> allocPrefixLeaders;
  mod.walk([&](gpu::MemDescSubsliceOp slice) {
    if (llvm::any_of(llvm::seq<unsigned>(slice.getType().getRank()),
                     [&](unsigned dim) {
                       return gpu::isNpotAllocPrefixDim(slice, dim);
                     }))
      allocPrefixLeaders.insert(components.getLeaderValue(slice.getResult()));
  });
  mod.walk([&](Operation *op) {
    if (auto partitions = getNpotPartitions(op)) {
      // Tensor captures still lack a mixed-radix lowering; the other
      // captures take their layout from their producers and users.
      for (Value capture : partitions.getExplicitCaptures())
        if (isa<RankedTensorType>(capture.getType()) && joinsPadded(capture))
          pad(components.getLeaderValue(capture), op,
              "NPOT mixed-radix layout is not yet supported on "
              "ttg.warp_specialize.partitions");
      return;
    }
    SmallVector<Value> values = npotValues(op);
    if (values.empty())
      return;
    Value leader = components.getLeaderValue(values.front());
    // Hoisted constants have no source line, so the first op with one anchors
    // the total-size remark.
    auto [first, inserted] = firstOps.try_emplace(leader, op);
    if (!inserted && !hasFileLoc(first->second) && hasFileLoc(op))
      first->second = op;
    // The accept-every-layout trait covers tensor anchors only; a
    // memdesc-only anchor goes through the shared-shape rule instead.
    bool memdescOnly = llvm::all_of(
        values, [](Value v) { return isa<gpu::MemDescType>(v.getType()); });
    auto alloc = dyn_cast<gpu::LocalAllocOp>(op);
    if (alloc && alloc.getSrc() && !hasExactSharedShape(alloc.getType()) &&
        !fixedLeaders.contains(leader)) {
      pad(leader, op,
          isa<gpu::SharedLinearEncodingAttr>(alloc.getType().getEncoding())
              ? "NPOT shared allocation does not match its exact layout"
              : "NPOT shared allocation is not exact in its shared layout");
    } else if (alloc && alloc.getSrc()) {
      // Exact shared shape is legal: the alloc keeps its dense shape.
    } else if ( // Mixed-radix dots skip the generic pad: judged by
                // rejects() (tensor dots) and the memory-effect check (TTNG
                // dots); other dots take the generic pad below.
        (!gpu::isMixedRadixLayoutOp(op->getName()) ||
         (op->hasTrait<OpTrait::MixedRadixLayoutTrait>() && memdescOnly)) &&
        !isLayoutFixed(op, values)) {
      // A descriptor op's pad stays hard, so a tensorless
      // component holding one fails closed instead of pruning.
      pad(leader, op,
          llvm::formatv("NPOT mixed-radix layout is not yet supported on {0}",
                        op->getName()),
          /*hard=*/
          llvm::any_of(op->getOperandTypes(),
                       [](Type t) { return isa<TensorDescType>(t); }) ||
              llvm::any_of(op->getResultTypes(),
                           [](Type t) { return isa<TensorDescType>(t); }));
    } else if (isa<gpu::LocalLoadOp>(op) &&
               allocPrefixLeaders.contains(leader)) {
      pad(leader, op,
          "NPOT mixed-radix local_load of an allocation prefix is not yet "
          "supported");
    } else if (std::optional<std::string> reason = rejects(op)) {
      if (isa<DotOpInterface, DescriptorOpInterface>(op)) {
        deferredRemarks.emplace_back(leader, op, *reason);
        remarked.insert(leader);
      }
      pad(leader, op, *reason);
    } else if (std::optional<std::string> reason = slowDot(op)) {
      slowReasons.try_emplace(leader, op, *reason);
    }
    if (std::optional<std::pair<int64_t, int64_t>> n = vectorAccesses(op)) {
      Accesses &sum = accesses.try_emplace(leader, Accesses{op}).first->second;
      sum.exact += n->first;
      sum.pow2 += n->second;
    }
    if (!hasPaddedLowering(op))
      unpaddable.insert(leader);
    for (Value v : values)
      if (seen.insert(v).second &&
          !addTotalInDimSizes(v, totalInDimSizes[leader]))
        pad(leader, op,
            llvm::formatv(
                "NPOT mixed-radix layout is not yet supported for {0}",
                v.getType()));
  });
  for (auto &[leader, sum] : accesses)
    if (sum.exact > sum.pow2)
      slowReasons.try_emplace(
          leader, sum.first,
          llvm::formatv("NPOT loads and stores pad: exact takes {0} vector "
                        "accesses, padded {1}",
                        sum.exact, sum.pow2));
  // Summed over the connected component: a thin index value may take a larger
  // total in-dim size than its padded layout while the tile it addresses takes
  // less.
  for (auto &[leader, sum] : totalInDimSizes)
    if (sum.first >= sum.second && sum.second > 0)
      slowReasons.try_emplace(
          leader, firstOps.lookup(leader),
          llvm::formatv("NPOT tensors pad: their mixed-radix layouts take {0} "
                        "registers x lanes x warps, their pow2 layouts {1}",
                        sum.first, sum.second));
  for (auto &[leader, reason] : slowReasons)
    if (!unpaddable.contains(leader) && !fixedLeaders.contains(leader))
      pad(leader, reason.first, reason.second);
  // A component with no tensor value and only legal memdescs
  // has no layout to choose: it stays exact, whatever its
  // memdescs' dims look like.
  DenseSet<Value> tensorLeaders;
  mod.walk([&](Operation *op) {
    auto collect = [&](Value v) {
      auto leader = components.findLeader(v);
      if (leader == components.member_end())
        return;
      if (isa<RankedTensorType>(v.getType()))
        tensorLeaders.insert(*leader);
    };
    llvm::for_each(op->getOperands(), collect);
    llvm::for_each(op->getResults(), collect);
    for (Region &region : op->getRegions())
      for (Block &block : region)
        llvm::for_each(block.getArguments(), collect);
  });
  for (auto it = paddedComponents.begin(); it != paddedComponents.end();)
    if (!tensorLeaders.contains(*it) && !hardPadLeaders.contains(*it))
      paddedComponents.erase(it++);
    else
      ++it;
  SmallVector<Value> tensorless;
  for (auto &[leader, reason] : padReasons)
    if (!tensorLeaders.contains(leader) && !hardPadLeaders.contains(leader))
      tensorless.push_back(leader);
  for (Value leader : tensorless)
    padReasons.erase(leader);
  for (auto &[leader, op, reason] : deferredRemarks)
    if (paddedComponents.contains(leader))
      op->emitRemark(reason);
  for (auto &[leader, reason] : padReasons)
    if (!remarked.contains(leader) && paddedComponents.contains(leader))
      reason.first->emitRemark(reason.second);
}

bool matchIntegerSplat(Value v, APInt &value) {
  if (auto splat = v.getDefiningOp<SplatOp>())
    v = splat.getSrc();
  return matchPattern(v, m_ConstantInt(&value));
}

struct AffineIndex {
  int64_t origin;
  SmallVector<int64_t> strides;
};

class AffineIndexer {
public:
  std::optional<AffineIndex> get(Value v) {
    if (auto it = memo.find(v); it != memo.end())
      return it->second;
    auto index = compute(v);
    memo.try_emplace(v, index);
    return index;
  }

private:
  std::optional<AffineIndex> compute(Value v) {
    auto type = dyn_cast<RankedTensorType>(v.getType());
    if (!type || !type.getElementType().isInteger())
      return std::nullopt;
    if (auto range = v.getDefiningOp<MakeRangeOp>())
      return AffineIndex{range.getStartAttr().getInt(), {1}};
    if (auto expand = v.getDefiningOp<ExpandDimsOp>()) {
      auto src = get(expand.getSrc());
      if (src)
        src->strides.insert(src->strides.begin() + expand.getAxis(), 0);
      return src;
    }
    if (auto broadcast = v.getDefiningOp<BroadcastOp>()) {
      auto src = get(broadcast.getSrc());
      if (src)
        for (auto [d, n] :
             llvm::enumerate(broadcast.getSrc().getType().getShape()))
          if (n == 1)
            src->strides[d] = 0;
      return src;
    }
    Operation *op = v.getDefiningOp();
    if (isa_and_nonnull<arith::AddIOp, arith::MulIOp>(op)) {
      auto lhs = get(op->getOperand(0));
      auto rhs = get(op->getOperand(1));
      if (!lhs || !rhs)
        return std::nullopt;
      bool mul = isa<arith::MulIOp>(op);
      if (mul) {
        auto uniform = [](const AffineIndex &idx) {
          return llvm::all_of(idx.strides, [](int64_t s) { return s == 0; });
        };
        if (!uniform(*lhs))
          std::swap(lhs, rhs);
        if (!uniform(*lhs))
          return std::nullopt;
      }
      auto combine = [&](int64_t a, int64_t b, int64_t &out) {
        return mul ? llvm::MulOverflow(lhs->origin, b, out)
                   : llvm::AddOverflow(a, b, out);
      };
      AffineIndex result{0, SmallVector<int64_t>(type.getRank(), 0)};
      if (combine(lhs->origin, rhs->origin, result.origin))
        return std::nullopt;
      for (auto [a, b, out] :
           llvm::zip(lhs->strides, rhs->strides, result.strides))
        if (combine(a, b, out))
          return std::nullopt;
      return result;
    }
    APInt value;
    if (!matchIntegerSplat(v, value) || !value.isSignedIntN(64))
      return std::nullopt;
    return AffineIndex{value.getSExtValue(),
                       SmallVector<int64_t>(type.getRank(), 0)};
  }

  DenseMap<Value, std::optional<AffineIndex>> memo;
};

class Padder {
public:
  explicit Padder(ExactComponents &exact) : exact(exact) {}
  LogicalResult accept(Operation *op);
  std::optional<LogicalResult> acceptSharedMemoryOp(Operation *op);
  void apply(ModuleOp mod);

private:
  LogicalResult checkPaddedDynamicSubslice(gpu::MemDescDynamicSubsliceOp op,
                                           ArrayRef<int64_t> paddedDst);
  ExactComponents &exact;
  Value live(Operation *user, RankedTensorType orig);
  template <typename OpT> void andLive(OpT op, RankedTensorType orig);
  void fill(OpOperand &operand, RankedTensorType orig, TypedAttr value);
  void padLanes(Operation *op, RankedTensorType orig, unsigned axis,
                ArrayRef<TypedAttr> identities);
  void storeThroughPointers(DescriptorStoreOp store, RankedTensorType orig);

  SmallVector<std::function<void()>> fixups;
  SmallVector<LoadOp> paddedLoads;
  DenseMap<std::pair<Region *, Type>, Value> liveCache;
  AffineIndexer indexer;
};

// One i1 mask per (function, original shape): make_range(0, P) < N along
// each padded dim, broadcast to the padded shape and and-ed.
Value Padder::live(Operation *user, RankedTensorType orig) {
  Region *region = user->getParentRegion();
  while (!region->getParentOp()->hasTrait<OpTrait::IsIsolatedFromAbove>())
    region = region->getParentOp()->getParentRegion();
  auto b = OpBuilder::atBlockBegin(&region->front());
  Value &mask = liveCache[{region, orig.clone(b.getI1Type())}];
  if (mask)
    return mask;
  Location loc = region->getParentOp()->getLoc();
  auto maskTy = padded(orig).clone(b.getI1Type());
  for (int d = 0, rank = orig.getRank(); d < rank; ++d) {
    int64_t n = orig.getDimSize(d), p = maskTy.getDimSize(d);
    if (n == p)
      continue;
    auto rangeTy = RankedTensorType::get({p}, b.getI32Type());
    Value range = MakeRangeOp::create(b, loc, rangeTy, 0, p);
    Value bound = arith::ConstantOp::create(
        b, loc, DenseElementsAttr::get(rangeTy, b.getI32IntegerAttr(n)));
    Value m =
        arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, range, bound);
    for (int k = 0; k < rank; ++k)
      if (k != d)
        m = ExpandDimsOp::create(b, loc, m, k);
    if (m.getType() != maskTy)
      m = BroadcastOp::create(b, loc, maskTy, m);
    mask = mask ? arith::AndIOp::create(b, loc, mask, m).getResult() : m;
  }
  return mask;
}

// Whether this comparison is false on every pad lane: a constant bound on a
// non-negative, non-wrapping index.
bool excludesPadLanes(arith::CmpIOp cmp, RankedTensorType orig,
                      AffineIndexer &indexer) {
  using P = arith::CmpIPredicate;
  Value index = cmp.getLhs(), bound = cmp.getRhs();
  P pred = cmp.getPredicate();
  if (pred == P::sgt || pred == P::sge || pred == P::ugt || pred == P::uge) {
    std::swap(index, bound);
    pred = pred == P::sgt   ? P::slt
           : pred == P::sge ? P::sle
           : pred == P::ugt ? P::ult
                            : P::ule;
  }
  if (pred != P::slt && pred != P::sle && pred != P::ult && pred != P::ule)
    return false;

  APInt limit;
  // A sign-bit-set unsigned bound is above any nonnegative signed index.
  if (!matchIntegerSplat(bound, limit) || !limit.isSignedIntN(64) ||
      ((pred == P::ult || pred == P::ule) && limit.isNegative()))
    return false;
  const auto &idx = indexer.get(index);
  if (!idx || idx->origin < 0 || idx->strides.size() != orig.getShape().size())
    return false;

  ArrayRef<int64_t> shape = padded(orig).getShape();
  // The largest padded index must fit without wrapping.
  int64_t largest = idx->origin;
  for (auto [stride, extent] : llvm::zip(idx->strides, shape)) {
    int64_t term;
    if (stride < 0 || llvm::MulOverflow(stride, extent - 1, term) ||
        llvm::AddOverflow(largest, term, largest))
      return false;
  }
  unsigned width = limit.getBitWidth();
  if (width < 64 && !llvm::isIntN(width, largest))
    return false;

  int64_t boundValue = limit.getSExtValue();
  bool inclusive = pred == P::sle || pred == P::ule;
  for (auto [d, n] : llvm::enumerate(orig.getShape())) {
    if (n == shape[d])
      continue;
    int64_t first;
    if (idx->strides[d] == 0 || llvm::MulOverflow(idx->strides[d], n, first) ||
        llvm::AddOverflow(idx->origin, first, first) ||
        (inclusive ? first <= boundValue : first < boundValue))
      return false;
  }
  return true;
}

bool excludesPadLanes(Value mask, RankedTensorType orig,
                      AffineIndexer &indexer) {
  if (!isNpot(orig.getShape()))
    return false;
  if (auto cmp = mask.getDefiningOp<arith::CmpIOp>())
    return excludesPadLanes(cmp, orig, indexer);
  if (!mask.getDefiningOp<arith::AndIOp>())
    return false;

  SmallVector<Value> pending{mask};
  llvm::SmallDenseSet<Value, 8> seen;
  while (!pending.empty()) {
    Value v = pending.pop_back_val();
    if (!seen.insert(v).second)
      continue;
    if (auto both = v.getDefiningOp<arith::AndIOp>()) {
      pending.push_back(both.getRhs());
      pending.push_back(both.getLhs());
    } else if (auto cmp = v.getDefiningOp<arith::CmpIOp>()) {
      if (excludesPadLanes(cmp, orig, indexer))
        return true;
    }
  }
  return false;
}

// Pad lanes never touch memory.
// A mask that already excludes pad lanes keeps its own alignment.
template <typename OpT> void Padder::andLive(OpT op, RankedTensorType orig) {
  if (Value old = op.getMask(); old && excludesPadLanes(old, orig, indexer))
    return;
  Value mask = live(op, orig);
  if (Value old = op.getMask()) {
    OpBuilder b(op);
    mask = arith::AndIOp::create(b, op.getLoc(), old, mask);
  }
  op.getMaskMutable().assign(mask);
}

// andLive sends a load's pad lanes (also seen through a transpose) to `other`,
// so the fill folds into the load when `other` is absent or already the fill,
// as in a hand-padded load, and the load keeps feeding the dot directly.
bool foldFill(Value v, TypedAttr value) {
  while (auto trans = v.getDefiningOp<TransOp>())
    v = trans.getSrc();
  auto load = v.getDefiningOp<LoadOp>();
  if (!load)
    return false;
  if (!load.getOther()) {
    OpBuilder b(load);
    load.getOtherMutable().assign(arith::ConstantOp::create(
        b, load.getLoc(),
        DenseElementsAttr::get(cast<RankedTensorType>(load.getType()), value)));
    return true;
  }
  DenseElementsAttr other;
  return matchPattern(load.getOther(), m_Constant(&other)) && other.isSplat() &&
         other.getSplatValue<Attribute>() == value;
}

// Pad lanes of `operand` take `value`. A transpose's source is filled where it
// is defined, so the dot's shared-memory copy of it can be made there rather
// than keep the source live in registers until the dot.
void Padder::fill(OpOperand &operand, RankedTensorType orig, TypedAttr value) {
  Operation *op = operand.getOwner();
  OpBuilder b(op);
  if (isa<TransOp>(op))
    b.setInsertionPointAfterValue(operand.get());
  auto type = cast<RankedTensorType>(operand.get().getType());
  Value pad = arith::ConstantOp::create(b, op->getLoc(),
                                        DenseElementsAttr::get(type, value));
  operand.set(arith::SelectOp::create(b, op->getLoc(), live(op, orig),
                                      operand.get(), pad));
}

// Pad lanes of each source take its identity, or else (no identities) a copy
// of the last live lane along `axis`.
void Padder::padLanes(Operation *op, RankedTensorType orig, unsigned axis,
                      ArrayRef<TypedAttr> identities) {
  for (OpOperand &src : op->getOpOperands()) {
    if (!identities.empty()) {
      fill(src, orig, identities[src.getOperandNumber()]);
      continue;
    }
    OpBuilder b(op);
    auto type = cast<RankedTensorType>(src.get().getType());
    Value last = arith::ConstantOp::create(
        b, op->getLoc(),
        DenseElementsAttr::get(type.clone(b.getI32Type()),
                               b.getI32IntegerAttr(orig.getDimSize(axis) - 1)));
    Value copy = GatherOp::create(b, op->getLoc(), src.get(), last, axis);
    src.set(arith::SelectOp::create(b, op->getLoc(), live(op, orig), src.get(),
                                    copy));
  }
}

// A pad lane, or a coordinate outside the descriptor's shape (which TMA would
// clip), stores nothing.
void Padder::storeThroughPointers(DescriptorStoreOp store,
                                  RankedTensorType orig) {
  auto desc = store.getDesc().getDefiningOp<MakeTensorDescOp>();
  OpBuilder b(store);
  Location loc = store.getLoc();
  RankedTensorType type = store.getSrc().getType();
  int rank = type.getRank();
  auto grow = [&](Value row, int d) -> Value {
    for (int k = 0; k < rank; ++k)
      if (k != d)
        row = ExpandDimsOp::create(b, loc, row, k);
    auto to = cast<RankedTensorType>(row.getType()).clone(type.getShape());
    return row.getType() == to ? row : BroadcastOp::create(b, loc, to, row);
  };
  Value ptr = SplatOp::create(b, loc, type.clone(desc.getBase().getType()),
                              desc.getBase());
  Value mask = live(store, orig);
  for (auto [d, index] : llvm::enumerate(store.getIndices())) {
    auto rowTy = RankedTensorType::get({type.getDimSize(d)}, b.getI32Type());
    auto row64Ty = rowTy.clone(b.getI64Type());
    Value c = arith::AddIOp::create(
        b, loc, MakeRangeOp::create(b, loc, rowTy, 0, type.getDimSize(d)),
        SplatOp::create(b, loc, rowTy, index));
    Value zero = arith::ConstantOp::create(
        b, loc, DenseElementsAttr::get(rowTy, b.getI32IntegerAttr(0)));
    Value in = arith::AndIOp::create(
        b, loc,
        arith::CmpIOp::create(b, loc, arith::CmpIPredicate::sge, c, zero),
        arith::CmpIOp::create(
            b, loc, arith::CmpIPredicate::slt, c,
            SplatOp::create(b, loc, rowTy, desc.getShape()[d])));
    in = grow(in, d);
    mask = mask ? arith::AndIOp::create(b, loc, mask, in).getResult() : in;
    Value offset = arith::MulIOp::create(
        b, loc, arith::ExtSIOp::create(b, loc, row64Ty, c),
        SplatOp::create(b, loc, row64Ty, desc.getStrides()[d]));
    ptr = AddPtrOp::create(b, loc, ptr.getType(), ptr, grow(offset, d));
  }
  StoreOp::create(b, loc, ptr, store.getSrc(), mask);
  store.erase();
  if (desc->use_empty())
    desc.erase();
}

// A result that combines only its own pair of block args (k and n+k) is
// independent of the others, so each source pads with its own identity. Empty
// unless every result has one.
SmallVector<TypedAttr> identitiesOf(Region &combine) {
  Block &block = combine.front();
  unsigned n = block.getNumArguments() / 2;
  SmallVector<TypedAttr> identities;
  for (auto [k, result] :
       llvm::enumerate(block.getTerminator()->getOperands())) {
    Operation *def = result.getDefiningOp();
    if (!def || !combines(def->getOperands(), block.getArgument(k),
                          block.getArgument(n + k)))
      return {};
    identities.push_back(identityOf(def));
    if (!identities.back())
      return {};
  }
  return identities;
}

// Padding moves an element unless each NPOT dim leads its group, so each live
// lane of the padded result gathers the source lane holding its row-major
// element of the original shapes. Pad lanes gather lane 0.
void relayout(ReshapeOp reshape, RankedTensorType origSrc,
              RankedTensorType origDst) {
  OpBuilder b(reshape);
  Location loc = reshape.getLoc();
  RankedTensorType src = reshape.getSrc().getType(), dst = reshape.getType();
  int64_t srcElems = src.getNumElements();
  auto indexTy = RankedTensorType::get({dst.getNumElements()}, b.getI32Type());
  auto splat = [&](int64_t v) -> Value {
    return arith::ConstantOp::create(
        b, loc, DenseElementsAttr::get(indexTy, b.getI32IntegerAttr(v)));
  };
  // Digit d of a row-major index whose dims after d hold `stride` elements.
  auto digit = [&](Value x, int64_t d, int64_t stride, int64_t size) -> Value {
    if (stride != 1)
      x = arith::DivUIOp::create(b, loc, x, splat(stride));
    return d == 0 ? x
                  : arith::RemUIOp::create(b, loc, x, splat(size)).getResult();
  };
  auto addScaled = [&](Value sum, Value x, int64_t stride) -> Value {
    if (stride != 1)
      x = arith::MulIOp::create(b, loc, x, splat(stride));
    return sum ? arith::AddIOp::create(b, loc, sum, x).getResult() : x;
  };
  Value lane = MakeRangeOp::create(b, loc, indexTy, 0, indexTy.getDimSize(0));
  Value elem, live;
  for (int64_t d = dst.getRank() - 1, laneStride = 1, stride = 1; d >= 0; --d) {
    Value c = digit(lane, d, laneStride, dst.getDimSize(d));
    if (origDst.getDimSize(d) != dst.getDimSize(d)) {
      Value in = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::ult, c,
                                       splat(origDst.getDimSize(d)));
      live = live ? arith::AndIOp::create(b, loc, live, in).getResult() : in;
    }
    elem = addScaled(elem, c, stride);
    laneStride *= dst.getDimSize(d);
    stride *= origDst.getDimSize(d);
  }
  Value index;
  for (int64_t d = src.getRank() - 1, laneStride = 1, stride = 1; d >= 0; --d) {
    index = addScaled(index, digit(elem, d, stride, origSrc.getDimSize(d)),
                      laneStride);
    laneStride *= src.getDimSize(d);
    stride *= origSrc.getDimSize(d);
  }
  index = arith::SelectOp::create(b, loc, live, index, splat(0));
  Value flat = reshape.getSrc();
  if (src.getRank() != 1)
    flat = ReshapeOp::create(b, loc, ArrayRef(srcElems), flat);
  Value result = GatherOp::create(b, loc, flat, index, 0u);
  if (dst.getRank() != 1)
    result = ReshapeOp::create(b, loc, dst.getShape(), result);
  reshape.replaceAllUsesWith(result);
  reshape.erase();
}

// Radix-2 lowering XORs the logical origin into the tile offsets. Only a
// narrowed dimension whose extent grows needs a stronger alignment proof.
LogicalResult
Padder::checkPaddedDynamicSubslice(gpu::MemDescDynamicSubsliceOp op,
                                   ArrayRef<int64_t> paddedDst) {
  auto src = op.getSrc().getType();
  auto dst = op.getType();
  for (auto [dim, sizes] : llvm::enumerate(llvm::zip_equal(
           src.getShape(), dst.getShape(), paddedDst, op.getOffsets()))) {
    auto [srcSize, dstSize, paddedSize, offset] = sizes;
    if (srcSize == dstSize || paddedSize == dstSize)
      continue;
    const AxisInfo *info = exact.getAxisInfo(offset);
    if (!info || info->getDivisibility(0) % paddedSize != 0)
      return op.emitOpError()
             << "offset on axis " << dim << " is not aligned to the padded "
             << "subslice extent " << paddedSize
             << "; use a tile-aligned static offset or a slice with an "
                "unchanged alignment";
  }
  return success();
}

// The shared-memory ops: memdesc views, alloc, load, store,
// cp.async, the source-less alloc and pure ops that keep a memdesc's
// shape. Returns a verdict for those and nullopt for any other op.
std::optional<LogicalResult> Padder::acceptSharedMemoryOp(Operation *op) {
  // A pure op that keeps its memdesc's shape (tlx.require_layout) pads
  // alike, legal at its exact shape or not; a reshape (tlx.local_alias)
  // has no padded form.
  if (op->hasTrait<OpTrait::SameOperandsAndResultShape>() &&
      isMemoryEffectFree(op) &&
      llvm::any_of(op->getOperandTypes(),
                   [](Type type) { return isa<gpu::MemDescType>(type); }))
    return success();
  if (!isa<gpu::LocalAllocOp, gpu::LocalLoadOp, gpu::LocalStoreOp,
           gpu::AsyncCopyGlobalToLocalOp>(op) &&
      !op->hasTrait<OpTrait::MemDescViewTrait>())
    return std::nullopt;
  if (auto slice = dyn_cast<gpu::MemDescDynamicSubsliceOp>(op)) {
    auto src = slice.getSrc().getType();
    auto dst = slice.getType();
    auto paddedDst = paddedMemDescShape(dst.getShape(), dst);
    if (failed(checkPaddedDynamicSubslice(slice, paddedDst)))
      return failure();
    if (paddedMemDescShape(src.getShape(), src) == paddedDst)
      fixups.push_back([slice]() mutable {
        slice.getResult().replaceAllUsesWith(slice.getSrc());
        slice.erase();
      });
    return success();
  }
  // Index, subslice and trans views keep their meaning when every dim
  // pads; other views reject.
  if (op->hasTrait<OpTrait::MemDescViewTrait>()) {
    if (!isa<gpu::MemDescIndexOp, gpu::MemDescSubsliceOp, gpu::MemDescTransOp>(
            op))
      return op->emitOpError(
          "on an NPOT view of a padded source is unsupported");
    if (auto index = dyn_cast<gpu::MemDescIndexOp>(op);
        index && !padsToWholeBuffers(index.getSrc().getType()))
      return op->emitOpError("on an NPOT tensor is unsupported");
    return success();
  }
  // A sourced alloc and a load pad with their component; a store
  // is admitted under the check below.
  if (auto alloc = dyn_cast<gpu::LocalAllocOp>(op); alloc && alloc.getSrc())
    return success();
  if (isa<gpu::LocalLoadOp>(op))
    return success();
  if (auto store = dyn_cast<gpu::LocalStoreOp>(op)) {
    // A store has no mask to keep it off the neighbour.
    if (paddedExtentStaysWithinView(store.getDst()))
      return success();
    return op->emitOpError("on an NPOT tensor is unsupported");
  }
  // cp.async takes the live mask like a masked load: its pad lanes
  // never read global memory. Its destination retypes above.
  if (auto cp = dyn_cast<gpu::AsyncCopyGlobalToLocalOp>(op)) {
    auto type = dyn_cast<RankedTensorType>(cp.getSrc().getType());
    // On NVIDIA, masked lanes zero-fill shared memory, so the
    // destination takes the same checks as a store: its tile
    // must match the source's and stay within its own extent.
    if (!type ||
        tileDims(cp.getResult().getType(),
                 cp.getResult().getType().getShape()) != type.getShape() ||
        !paddedExtentStaysWithinView(cp.getResult()))
      return op->emitOpError("on an NPOT tensor is unsupported");
    fixups.push_back([this, cp, type] { andLive(cp, type); });
    return success();
  }
  // A source-less allocation only names a buffer this pass
  // owns, so it pads with its component like a sourced one.
  if (auto alloc = dyn_cast<gpu::LocalAllocOp>(op); alloc && !alloc.getSrc())
    return success();
  return std::nullopt;
}

LogicalResult Padder::accept(Operation *op) {
  if (isa<FunctionOpInterface>(op)) {
    if (signatureJoinsPadded(op))
      return op->emitOpError(
          "with an NPOT tensor or memdesc in its signature is unsupported");
    return success();
  }
  SmallVector<Type> types;
  if (auto partitions = getNpotPartitions(op)) {
    for (Value capture : partitions.getExplicitCaptures())
      if (joinsPadded(capture) && !exact.contains(capture))
        types.push_back(capture.getType());
  } else {
    llvm::append_range(types, op->getOperandTypes());
    llvm::append_range(types, op->getResultTypes());
    for (Region &region : op->getRegions())
      llvm::append_range(types, region.getArgumentTypes());
  }
  if (!llvm::any_of(types, [](Type type) { return joinsPadded(type); }))
    return success();
  // An encoded NPOT tensor cannot pad: apply() would keep the encoding
  // its NPOT shape chose. Judge it before the shared-memory ops, whose
  // admission looks only at their memdescs.
  if (llvm::any_of(types, [&](Type type) {
        auto tensor = dyn_cast<RankedTensorType>(type);
        return tensor && touchesNpot(tensor) && hasFixedLegalEncoding(tensor);
      }))
    return op->emitOpError(
        "with a legal encoded NPOT tensor in a padded component is "
        "unsupported");
  // A gated NPOT type that is illegal at its shape admits no op on it.
  // A memdesc pads through the shared-memory ops below; region branch
  // ops and terminators only forward one, whose producer was judged.
  auto illegal = [](Type type) {
    return hasGatedEncoding(type) && !isLegalGatedNpotType(type);
  };
  auto rejectIllegal = [&] {
    return op->emitOpError("on an NPOT pointer-to-tensor, descriptor, memory "
                           "descriptor or encoded tensor is unsupported");
  };
  if (llvm::any_of(types, [&](Type type) {
        return illegal(type) && !isa<gpu::MemDescType>(type);
      }))
    return rejectIllegal();
  if (auto verdict = acceptSharedMemoryOp(op))
    return *verdict;
  bool forwards =
      isa<RegionBranchOpInterface, RegionBranchTerminatorOpInterface>(op);
  if (!forwards && llvm::any_of(types, illegal))
    return rejectIllegal();

  // A padded TMA box would write its pad lanes in bounds, so the store moves to
  // pointers.
  if (auto store = dyn_cast<DescriptorStoreOp>(op);
      store && store.getReduceKind() == DescriptorReduceKind::NONE &&
      store.getDesc().getDefiningOp<MakeTensorDescOp>()) {
    RankedTensorType orig = store.getSrc().getType();
    fixups.push_back(
        [this, store, orig] { storeThroughPointers(store, orig); });
    return success();
  }
  if (!hasPaddedLowering(op))
    return op->emitOpError("on an NPOT tensor is unsupported");

  // Lanewise ops and control flow are only retyped.
  if (op->hasTrait<OpTrait::Elementwise>()) {
    if (!isMemoryEffectFree(op))
      return op->emitOpError(
          "with side effects on an NPOT tensor is unsupported");
    return success();
  }
  if (isa<SplatOp, BroadcastOp, ExpandDimsOp, TransOp, JoinOp, SplitOp,
          RegionBranchOpInterface, RegionBranchTerminatorOpInterface>(op))
    return success();
  // A padded box reads past the tile only into pad lanes, and TMA fills the
  // part out of bounds.
  if (isa<MakeTensorDescOp, DescriptorLoadOp, DescriptorGatherOp>(op))
    return success();
  if (auto range = dyn_cast<MakeRangeOp>(op)) {
    int64_t end =
        range.getStartAttr().getInt() + padded(range.getType()).getDimSize(0);
    if (end > std::numeric_limits<int32_t>::max())
      return op->emitOpError(
          "with an NPOT extent whose padded end overflows i32 is unsupported");
    fixups.push_back([range, end = static_cast<uint32_t>(end)]() mutable {
      range.setEnd(end);
    });
    return success();
  }
  if (auto cst = dyn_cast<arith::ConstantOp>(op)) {
    auto splat = dyn_cast<SplatElementsAttr>(cst.getValue());
    if (!splat)
      return op->emitOpError("with a non-splat NPOT value is unsupported");
    auto type = padded(cast<RankedTensorType>(cst.getType()));
    fixups.push_back([cst, splat, type]() mutable {
      cst.setValueAttr(splat.resizeSplat(type));
    });
    return success();
  }
  if (auto load = dyn_cast<LoadOp>(op)) {
    auto type = cast<RankedTensorType>(load.getPtr().getType());
    fixups.push_back([this, load, type] { andLive(load, type); });
    paddedLoads.push_back(load);
    return success();
  }
  if (auto store = dyn_cast<StoreOp>(op)) {
    auto type = cast<RankedTensorType>(store.getPtr().getType());
    fixups.push_back([this, store, type] { andLive(store, type); });
    return success();
  }
  if (auto reshape = dyn_cast<ReshapeOp>(op)) {
    RankedTensorType src = reshape.getSrc().getType(), dst = reshape.getType();
    if (!padsOnlyGroupLeads(src.getShape(), dst.getShape()))
      fixups.push_back([reshape, src, dst] { relayout(reshape, src, dst); });
    return success();
  }
  // A forward scan needs no pad value, since pad lanes come last.
  auto reduce = dyn_cast<ReduceOp>(op);
  auto scan = dyn_cast<ScanOp>(op);
  if (reduce || scan) {
    auto orig = cast<RankedTensorType>(op->getOperand(0).getType());
    unsigned axis = reduce ? reduce.getAxis() : scan.getAxis();
    if (llvm::isPowerOf2_64(orig.getDimSize(axis)) ||
        (scan && !scan.getReverse()))
      return success();
    SmallVector<TypedAttr> identities = identitiesOf(op->getRegion(0));
    if (identities.empty() && !isIdempotent(op->getRegion(0)))
      return op->emitOpError(
          "over an NPOT axis with a combiner that has no pad value is "
          "unsupported");
    fixups.push_back([this, op, orig, axis, identities] {
      padLanes(op, orig, axis, identities);
    });
    return success();
  }
  if (auto hist = dyn_cast<HistogramOp>(op)) {
    auto type = cast<RankedTensorType>(hist.getSrc().getType());
    if (isNpot(type.getShape()))
      fixups.push_back([this, hist, type] { andLive(hist, type); });
    return success();
  }
  // Pad lanes gather index 0, never past the source.
  if (auto gather = dyn_cast<GatherOp>(op)) {
    RankedTensorType type = gather.getIndices().getType();
    if (isNpot(type.getShape()))
      fixups.push_back([this, gather, type]() mutable {
        fill(gather.getIndicesMutable(), type,
             Builder(gather.getContext()).getZeroAttr(type.getElementType()));
      });
    return success();
  }
  if (auto rmw = dyn_cast<AtomicRMWOp>(op)) {
    auto type = cast<RankedTensorType>(rmw.getPtr().getType());
    fixups.push_back([this, rmw, type] { andLive(rmw, type); });
    return success();
  }
  // A padded K is zero-filled on both operands and a scale pad is 1. A padded
  // M or N only adds rows and columns that the store masks.
  if (isa<DotOp, DotScaledOp>(op)) {
    auto a = cast<RankedTensorType>(op->getOperand(0).getType());
    if (!isNpot(a.getShape().take_back()))
      return success();
    SmallVector<std::pair<OpOperand *, bool>> operands = {
        {&op->getOpOperand(0), false}, {&op->getOpOperand(1), false}};
    if (auto scaled = dyn_cast<DotScaledOp>(op))
      for (MutableOperandRange scale :
           {scaled.getAScaleMutable(), scaled.getBScaleMutable()})
        if (!scale.empty())
          operands.push_back({&scale[0], true});
    Builder b(op->getContext());
    for (auto [operand, isScale] : operands) {
      // Through a transpose the fill goes on its source, so the transpose
      // still feeds the dot and folds into the dot's shared-memory copy.
      while (auto trans = operand->get().getDefiningOp<TransOp>())
        operand = &trans.getSrcMutable();
      auto orig = cast<RankedTensorType>(operand->get().getType());
      Type elem = orig.getElementType();
      TypedAttr value = b.getZeroAttr(elem);
      // Integer scale 127 is 1.0 as E8M0 (bias 127), a finite 1.875 as UE5M3.
      if (isScale && isa<FloatType>(elem))
        value = b.getFloatAttr(elem, 1.0);
      else if (isScale)
        value = b.getIntegerAttr(elem, 127);
      fixups.push_back([this, use = operand, orig, value] {
        if (!foldFill(use->get(), value))
          fill(*use, orig, value);
      });
    }
    return success();
  }
  // Fail-closed: an op with memory effects is admitted only
  // through a proven padded lowering above (a masked load or
  // store, the DescriptorStore rewrite, cp.async).
  if (!isMemoryEffectFree(op))
    return op->emitOpError("on an NPOT tensor is unsupported");
  // An op with no padded form above is admitted when its gated NPOT
  // tensors are all legal at their shapes; a memdesc op rejects here.
  if (llvm::none_of(types,
                    [](Type type) { return isa<gpu::MemDescType>(type); }) &&
      llvm::any_of(types, hasGatedEncoding) &&
      llvm::all_of(types, [&](Type type) {
        return !hasGatedEncoding(type) || isLegalGatedNpotType(type);
      }))
    return success();
  return op->emitOpError("on an NPOT tensor is unsupported");
}

void Padder::apply(ModuleOp mod) {
  auto retype = [&](Value value) {
    if (!isa<gpu::MemDescType, RankedTensorType, TensorDescType>(
            value.getType()))
      return;
    if (exact.contains(value))
      return;
    if (auto type = dyn_cast<RankedTensorType>(value.getType())) {
      if (!touchesNpot(type))
        return;
      value.setType(padded(type));
    } else if (auto mem = dyn_cast<gpu::MemDescType>(value.getType())) {
      // A pow2-shape memdesc whose allocation is NPOT still pads
      // its allocShape with its component.
      if (!joinsPadded(value.getType()))
        return;
      auto shape = paddedMemDescShape(mem.getShape(), mem);
      // A view's allocShape pads as its parent buffer does, except that a
      // lower-rank index slot keeps only its own dims: memdesc_index's
      // verifier requires that once the parent is pow2.
      auto allocShape = paddedMemDescShape(mem.getAllocShape(), mem);
      if (allocShape.size() > shape.size())
        allocShape = SmallVector<int64_t>(allocShape.end() - shape.size(),
                                          allocShape.end());
      value.setType(gpu::MemDescType::get(
          shape, mem.getElementType(), mem.getEncoding(), mem.getMemorySpace(),
          mem.getMutableMemory(), allocShape));
    } else if (auto desc = dyn_cast<TensorDescType>(value.getType())) {
      if (!touchesNpot(value.getType()))
        return;
      value.setType(TensorDescType::get(padded(desc.getBlockType()).getShape(),
                                        desc.getElementType(),
                                        desc.getSharedLayout()));
    }
  };
  mod.walk([&](Operation *op) {
    llvm::for_each(op->getResults(), retype);
    for (Region &region : op->getRegions())
      for (Block &block : region)
        llvm::for_each(block.getArguments(), retype);
  });
  for (auto &fixup : fixups)
    fixup();
  // Dot operands take their required fill first. A zero default lets direct
  // LDS loads use hardware out-of-bounds zero-fill instead of a branch.
  for (LoadOp load : paddedLoads) {
    Type elem = cast<RankedTensorType>(load.getType()).getElementType();
    if (!load.getOther() && elem.isIntOrFloat())
      foldFill(load.getResult(), Builder(mod.getContext()).getZeroAttr(elem));
  }
}

} // namespace

struct NpotPadPass : impl::TritonNpotPadBase<NpotPadPass> {
  using impl::TritonNpotPadBase<NpotPadPass>::TritonNpotPadBase;

  // Checks every op before changing any, so an error leaves the IR unchanged.
  void runOnOperation() override {
    ModuleOp mod = getOperation();
    ExactComponents exact(mod, numWarps, threadsPerWarp, numCTAs, target,
                          matrixInstructionSize, numStages, useAsyncCopy);
    Padder padder(exact);
    if (mod.walk([&](Operation *op) {
             // A component whose layout the pass does not choose keeps
             // its alloc's shape, so an alloc that is not exact in its
             // shared layout can neither pad nor stay: reject it here,
             // where exact ops skip accept.
             if (auto alloc = dyn_cast<gpu::LocalAllocOp>(op);
                 alloc && alloc.getSrc() && exact.contains(op) &&
                 isa<gpu::SharedEncodingTrait>(alloc.getType().getEncoding()) &&
                 !hasExactSharedShape(alloc.getType()))
               return WalkResult(alloc->emitOpError(
                   "with a source that is not exact in its shared layout "
                   "is unsupported"));
             return WalkResult(exact.contains(op) ? success()
                                                  : padder.accept(op));
           })
            .wasInterrupted())
      return signalPassFailure();
    padder.apply(mod);
  }
};

} // namespace mlir::triton
