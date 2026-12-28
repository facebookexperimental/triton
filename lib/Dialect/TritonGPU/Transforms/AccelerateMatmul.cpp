#include "mlir/Analysis/SliceAnalysis.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/IR/Types.h"
#include "mlir/IR/Value.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "triton/Analysis/AxisInfo.h"
#include "triton/Analysis/Utility.h"
#include "triton/Conversion/MLIRTypes.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/Triton/IR/OpInterfaces.h"
#include "triton/Dialect/Triton/IR/Utility.h"
#include "triton/Dialect/TritonGPU/IR/Attributes.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/LinearLayoutConversions.h"
#include "triton/Dialect/TritonGPU/Transforms/CoalesceUtils.h"
#include "triton/Dialect/TritonGPU/Transforms/DecomposeScaledBlocked.h"
#include "triton/Dialect/TritonGPU/Transforms/DescriptorMemoryLayouts.h"
#include "triton/Dialect/TritonGPU/Transforms/Passes.h"
#include "triton/Dialect/TritonGPU/Transforms/PipeliningUtility.h"
#include "triton/Dialect/TritonGPU/Transforms/Utility.h"
#include "triton/Dialect/TritonNvidiaGPU/IR/Dialect.h"
#include "triton/Dialect/TritonNvidiaGPU/IR/NvmmaSmemAttrs.h"
#include "triton/Dialect/TritonNvidiaGPU/IR/TensorMemoryUtils.h"
#include "triton/Tools/LayoutUtils.h"
#include "triton/Tools/StrUtil.h"
#include "triton/Tools/Sys/GetEnv.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/Casting.h"
#include "llvm/Support/FormatVariadic.h"

#include <type_traits>

namespace mlir {
namespace triton {
namespace gpu {

namespace {

static bool isUnsupportedMMAv5Int8Dot(int computeCapability, DotOp op) {
  if (nvidia_gpu::TargetFeatures(computeCapability).supportsI8Tcgen05MMA())
    return false;
  auto aElemTy = op.getA().getType().getElementType();
  auto bElemTy = op.getB().getType().getElementType();
  return aElemTy.isInteger(8) && bElemTy.isInteger(8);
}

// List supported mma version in order of preference.
static SmallVector<int> getMMAVersionsSupported(int computeCapability,
                                                DotOp op) {
  SmallVector<int> versionsSupported;
  if (computeCapability < 75) {
    versionsSupported = {1};
  } else if (computeCapability < 90) {
    versionsSupported = {2};
  } else if (computeCapability < 100) {
    versionsSupported = {3, 2};
  } else if (computeCapability < 120) {
    // Exclude consumer Blackwell (sm120)
    if (isUnsupportedMMAv5Int8Dot(computeCapability, op)) {
      versionsSupported = {2};
    } else {
      versionsSupported = {5, 2};
    }
  } else if (computeCapability < 130) {
    versionsSupported = {2};
  } else {
    assert(false && "computeCapability not supported");
  }
  return versionsSupported;
}

// Get the highest version supported for the hardware and the dot.
static int getMMAVersionSafe(int computeCapability, DotOp op) {
  for (int baseVersion : getMMAVersionsSupported(computeCapability, op)) {
    if (supportMMA(op, baseVersion))
      return baseVersion;
    if (baseVersion == 3) {
      auto remark = op.emitRemark()
                    << "MMA version 3 acceleration not applied due to "
                       "unsupported shapes or data types.";
      remark.attachNote() << "Target compute capability (" << computeCapability
                          << ") supports MMA v3.";
    }

    if (baseVersion == 5) {
      auto remark = op.emitRemark()
                    << "MMA version 5 acceleration not applied due to "
                       "unsupported shapes or data types.";
      remark.attachNote() << "Target compute capability (" << computeCapability
                          << ") supports MMA v5.";
    }
  }
  return 0;
}

static bool hasOnlyBScale(DotScaledOp dot) {
  return !dot.getAScale() && dot.getBScale();
}

// Same-rank peers in this region. A B-only dot joins through its scale
// without opening a path through the transposed data or result.
static SmallVector<Operation *> getChainedDots(DotOpInterface dotOp) {
  auto rank = cast<RankedTensorType>(dotOp.getD().getType()).getRank();
  auto filter = [&dotOp](Operation *op) {
    auto scaled = dyn_cast<DotScaledOp>(op);
    return op->getParentRegion() == dotOp->getParentRegion() &&
           !isa<TransOp>(op) && !(scaled && hasOnlyBScale(scaled));
  };
  SetVector<Operation *> dots;
  auto addPeer = [&](Operation *op) {
    if (isa<DotOp, DotScaledOp>(op) && op != dotOp &&
        cast<RankedTensorType>(op->getResult(0).getType()).getRank() == rank)
      dots.insert(op);
  };
  for (Operation *op : mlir::getSlice(dotOp, {filter}, {filter})) {
    addPeer(op);
    // Only the B scale stays connected across the inserted transposes.
    for (Value value : op->getResults())
      for (Operation *user : value.getUsers())
        if (auto scaled = dyn_cast<DotScaledOp>(user);
            scaled && scaled->getBlock() == dotOp->getBlock() &&
            hasOnlyBScale(scaled) && scaled.getBScale() == value)
          addPeer(user);
  }
  return to_vector(dots);
}

static std::optional<SmallVector<unsigned>>
pickMmaV2Warps(SmallVector<unsigned> preferred, int numWarps,
               function_ref<bool(ArrayRef<unsigned>)> legal) {
  if (legal(preferred))
    return preferred;
  if (preferred.size() != 2)
    return std::nullopt;
  // Preserve the preferred split, then visit equal-distance M splits first.
  int logWarps = llvm::Log2_32(numWarps);
  int logM = llvm::Log2_32(preferred[0]);
  for (int distance = 1; distance <= logWarps; ++distance)
    for (int m : {logM + distance, logM - distance})
      if (m >= 0 && m <= logWarps && legal({1u << m, unsigned(numWarps) >> m}))
        return SmallVector<unsigned>{1u << m, unsigned(numWarps) >> m};
  return std::nullopt;
}

SmallVector<unsigned> warpsPerTileV2(DotOpInterface dotOp,
                                     const ArrayRef<int64_t> shape,
                                     int numWarps) {
  auto rank = shape.size();
  // Early exit for batched matmul
  if (rank == 3)
    return getMmaV2WarpsPerCTA(shape, numWarps);

  bool hasChainedDot = false;
  for (Operation *op : getChainedDots(dotOp)) {
    auto resTy = cast<RankedTensorType>(op->getResult(0).getType());
    if (auto mmaEncoding =
            dyn_cast_or_null<NvidiaMmaEncodingAttr>(resTy.getEncoding())) {
      return to_vector(mmaEncoding.getWarpsPerCTA());
    }
    hasChainedDot = true;
  }
  if (hasChainedDot) {
    if (shape[0] >= shape[1]) {
      return {(unsigned)numWarps, 1};
    } else {
      return {1, (unsigned)numWarps};
    }
  }

  return getMmaV2WarpsPerCTA(shape, numWarps);
}
SmallVector<unsigned, 2>
warpsPerTileV3(DotOpInterface dotOp, const ArrayRef<int64_t> shape,
               int numWarps, const SmallVector<unsigned, 3> &instrShape) {
  SetVector<Operation *> slices;
  mlir::getForwardSlice(dotOp.getD(), &slices);
  // Contains a chained dot. We prefer to assign warps to one axis
  // to facilitate use cases like flash attention, allowing reductions within
  // the same warp.
  if (llvm::find_if(slices, [](Operation *op) {
        return isa<mlir::triton::DotOpInterface>(op);
      }) != slices.end())
    return {(unsigned)numWarps, 1};
  if (hasMmaV3WarpgroupsOnN(shape, numWarps))
    return {4, (unsigned)numWarps / 4};

  // For MMAv3, the smallest indivisible unit of warp shape is (4, 1).
  SmallVector<unsigned, 2> ret = {4, 1};
  SmallVector<int64_t, 2> shapePerWarp = {16, instrShape[1]};
  do {
    if (ret[0] * ret[1] >= numWarps)
      break;
    if (shape[0] > shapePerWarp[0] * ret[0]) {
      ret[0] *= 2;
    } else {
      ret[1] *= 2;
    }
  } while (true);
  return ret;
}

// Returns a shared memory allocation that can be used by a dotMMA op for the
// given value.
static Value
getSharedMemoryMMAOperand(Value v, mlir::PatternRewriter &rewriter, int opIdx,
                          bool allowTranspose, bool isMMAv5Fp4Padded = false,
                          bool forceTranspose = false,
                          Operation *op = nullptr /*only for diagnostic*/,
                          bool pow2AllocSwizzle = false) {
  OpBuilder::InsertionGuard g(rewriter);
  auto vType = cast<RankedTensorType>(v.getType());
  Value arg = v;
  while (auto cvtOp = arg.getDefiningOp<ConvertLayoutOp>())
    arg = cvtOp.getSrc();
  // Preserve the source memory order, but use the MMA operand's CTA layout.
  auto order = getOrderForMemory(cast<RankedTensorType>(arg.getType()));

  // If the MMA op doesn't support transpose pick the layout expected by the MMA
  // op.
  llvm::SmallVector<unsigned> newOrder = order;
  if (!allowTranspose) {
    if (opIdx == 1) {
      newOrder = {0, 1};
    } else {
      newOrder = {1, 0};
    }
    if (forceTranspose)
      std::swap(newOrder[0], newOrder[1]);
  }

  if (newOrder != order && op) {
    op->emitWarning("Warning: Forcing a different order [")
        << newOrder[0] << ", " << newOrder[1]
        << "] on SMEM than the register order for the operand " << opIdx
        << ". Registers will be transposed before SMEM store and the pipelined "
           "load for this operand will be disabled, so poor performance is "
           "expected. Recommendation: consider transposing the operand in "
           "global "
           "memory to remove the need to transpose the tensor in registers.";
  }

  Attribute SharedMemorySpace = SharedMemorySpaceAttr::get(vType.getContext());
  auto cgaLayout = getCGALayout(vType.getEncoding());
  // An NPOT allocation is laid out as its pow2 alloc shape, whose rows can hold
  // a K=96 step that the NPOT rows would split.
  SmallVector<int64_t> swizzleShape(vType.getShape());
  if (pow2AllocSwizzle)
    swizzleShape = getNpotPow2AllocShape(swizzleShape);
  auto newLayout = NVMMASharedEncodingAttr::get(
      vType.getContext(), swizzleShape, newOrder, cgaLayout,
      vType.getElementType(), isMMAv5Fp4Padded);
  auto newType = MemDescType::get(vType.getShape(), vType.getElementType(),
                                  newLayout, SharedMemorySpace);
  rewriter.setInsertionPointAfterValue(arg);
  return LocalAllocOp::create(rewriter, arg.getLoc(), newType, arg);
}

static MemDescType getMmaV3BMemType(RankedTensorType bTy,
                                    ArrayRef<unsigned> order,
                                    CGAEncodingAttr cga) {
  MLIRContext *ctx = bTy.getContext();
  auto enc = NVMMASharedEncodingAttr::get(ctx, bTy.getShape(), order, cga,
                                          bTy.getElementType(),
                                          /*fp4Padded=*/false);
  return MemDescType::get(bTy.getShape(), bTy.getElementType(), enc,
                          SharedMemorySpaceAttr::get(ctx));
}

static std::optional<nvidia_gpu::NvmmaSmemAttrs>
getMmaV3BSmemAttrs(RankedTensorType bTy, ArrayRef<unsigned> order,
                   CGAEncodingAttr cga) {
  return nvidia_gpu::getMmaOperandSmemAttrs(getMmaV3BMemType(bTy, order, cga));
}

// An NPOT N takes the largest n whose tiles of B the descriptor can address.
static SmallVector<unsigned, 3>
getMmaV3InstrShape(ArrayRef<int64_t> shape, Type elemTy, RankedTensorType bTy,
                   std::optional<nvidia_gpu::NvmmaSmemAttrs> attrs,
                   int numWarps) {
  auto isLegalN = [&](unsigned n) {
    return nvidia_gpu::isMmaBTilingLegal(*attrs, bTy.getElementTypeBitWidth(),
                                         n, shape[1]);
  };
  function_ref<bool(unsigned)> filter;
  if (attrs && !llvm::isPowerOf2_64(shape[1]))
    filter = isLegalN;
  return mmaVersionToInstrShape(3, shape, elemTy, numWarps, filter);
}

static bool isTmemCopyCompatibleScale(RankedTensorType argType,
                                      bool usesTMAload) {
  assert(argType.getEncoding() && "unexpected tensor type");
  {
    auto shmemLayout = NVMMASharedEncodingAttr::get(
        argType.getContext(), /*swizzlingByteWidth=*/0,
        /*transposed=*/false,
        /*elementBitWidth=*/8,
        /*fp4Padded=*/false, getCGALayout(argType.getEncoding()));
    auto type = MemDescType::get(
        argType.getShape(), argType.getElementType(), shmemLayout,
        SharedMemorySpaceAttr::get(argType.getContext()));
    if (!isInnermostContiguous(type, 512)) {
      // TMEM copy expects metadata "chunks" in SMEM to be stored contiguously
      // in the innermost axes.
      return false;
    }
  }

  if (usesTMAload)
    return true;

  if (argType.getRank() != 2) {
    // TODO: Add support for higher rank when 5D coalesced load is fixed.
    return false;
  }

  auto innermostBits = argType.getDimSize(argType.getRank() - 1) * 8;
  return innermostBits % (32 * 128) == 0;
}

template <typename OpTy = void>
static auto getDefiningOpSkippingConvertLayout(Value value) {
  while (auto cvtOp = value.getDefiningOp<ConvertLayoutOp>())
    value = cvtOp.getSrc();
  if constexpr (std::is_void_v<OpTy>)
    return value;
  else
    return value.getDefiningOp<OpTy>();
}

static Value
tryCreateTmemCopyCompatibleScaleOperand(Value scale,
                                        mlir::PatternRewriter &rewriter) {
  OpBuilder::InsertionGuard g(rewriter);
  // The final reshape to conform to the logical shape requirement of
  // dot_scaled.
  auto reshape2D = getDefiningOpSkippingConvertLayout<ReshapeOp>(scale);
  if (!reshape2D)
    return Value();

  auto scaleType = dyn_cast<RankedTensorType>(reshape2D.getResult().getType());
  if (!scaleType || scaleType.getShape().size() != 2)
    return Value();

  auto scale2DShape = scaleType.getShape();
  auto blockMN = scale2DShape[0];
  auto numScales = scale2DShape[1];
  if (blockMN % 128 != 0 || numScales % 4 != 0)
    return Value();
  // The sink is a shared-linear layout, which needs power-of-two dimensions;
  // an NPOT scale tile is stored to tensor memory from registers.
  if (triton::tools::isNpotAllowed() &&
      !llvm::all_of(scale2DShape, llvm::isPowerOf2_64))
    return Value();

  // Permute to expose the 32x4x4 interleaving used by scale blocks in TMEM.
  auto transOp =
      getDefiningOpSkippingConvertLayout<TransOp>(reshape2D.getSrc());
  if (!transOp || transOp.getOrder() != ArrayRef<int32_t>({0, 3, 2, 1, 4}))
    return Value();

  // A logical scale tensor has shape [block_mn, num_scales]. The tensor view
  // chain in a user kernel signals TMEMCopy compatibility by exposing the
  // underlying 128x4 scale block as
  //     --reshape
  //   [mn_copy_tiles, k_copy_tiles, 32, 4, 4]
  //     --trans {0, 3, 2, 1, 4}-->
  //   [mn_copy_tiles, 4, 32, k_copy_tiles, 4]
  //     --flatten-->
  //   [block_mn, num_scales]
  //
  // The block shape with which the scale tensor is loaded is flexible:
  // For example, [.., 2, 256], [.., 512], and [.., 32, 4, 4] are all acceptable
  // as long as a reshape exposes the same 32x4x4 blocks before the transpose.
  auto mnCopyTiles = blockMN / 128;
  auto kCopyTiles = numScales / 4;
  SmallVector<int64_t> tiledScaleShape = {mnCopyTiles, kCopyTiles, 32, 4, 4};

  auto reshapeTiled =
      getDefiningOpSkippingConvertLayout<ReshapeOp>(transOp.getSrc());
  if (!reshapeTiled ||
      reshapeTiled.getType().getShape() != ArrayRef<int64_t>(tiledScaleShape))
    return Value();

  Value packedScale = getDefiningOpSkippingConvertLayout(reshapeTiled.getSrc());
  auto packedScaleType = dyn_cast<RankedTensorType>(packedScale.getType());
  if (!packedScaleType)
    return Value();

  auto *loadOp = packedScale.getDefiningOp();
  if (!isa_and_nonnull<LoadOp, DescriptorLoadLikeOpInterface>(loadOp))
    return Value();

  bool usesTMAload = isa<DescriptorLoadLikeOpInterface>(loadOp);
  if (!isTmemCopyCompatibleScale(packedScaleType, usesTMAload))
    return Value();

  auto sharedMemory = SharedMemorySpaceAttr::get(scaleType.getContext());
  auto sinkLayout = getScaleSmemLayoutForTMEMCopy(
      scaleType.getContext(), scaleType.getShape(),
      getCGALayout(scaleType.getEncoding()));
  auto layout = SharedLinearEncodingAttr::get(scaleType.getContext(),
                                              std::move(sinkLayout),
                                              /*alignment=*/128);
  auto sinkType =
      MemDescType::get(scaleType.getShape(), scaleType.getElementType(), layout,
                       sharedMemory, /*mutableMemory=*/false);
  rewriter.setInsertionPointAfterValue(reshape2D.getResult());
  return LocalAllocOp::create(rewriter, reshape2D.getLoc(), sinkType,
                              reshape2D.getResult());
}

static Value createTmemScaleOperand(Value tensor, Attribute tmemEncoding,
                                    Attribute tensorMemorySpace, int numWarps,
                                    Location loc, PatternRewriter &rewriter) {
  auto tensorType = cast<RankedTensorType>(tensor.getType());
  // An NPOT K's 3 or 6 scale columns sit in the pow2 alloc shape's allocation.
  auto tmemType =
      MemDescType::get(tensorType.getShape(), tensorType.getElementType(),
                       tmemEncoding, tensorMemorySpace, /*mutableMemory=*/false,
                       getNpotPow2AllocShape(tensorType.getShape()));
  auto tmemLayout = nvidia_gpu::getDefaultLayoutForTmemLdSt(tmemType, numWarps);
  auto stagedType = tensorType.cloneWithEncoding(tmemLayout);
  // An NPOT MN load can't take a 4-scale vector without extra registers, so
  // it loads 1 byte and misses cp.async; load it in the TMEM row word layout.
  Value converted, src = tensor;
  if (auto cvt = tensor.getDefiningOp<ConvertLayoutOp>();
      cvt && cvt->hasOneUse())
    src = cvt.getSrc();
  auto load = src.getDefiningOp<LoadOp>();
  if (load && load->hasOneUse() &&
      !llvm::isPowerOf2_64(tensorType.getShape()[0])) {
    OpBuilder::InsertionGuard g(rewriter);
    rewriter.setInsertionPoint(load);
    IRMapping map;
    for (Value v : load->getOperands())
      if (auto ty = dyn_cast<RankedTensorType>(v.getType()))
        map.map(v,
                ConvertLayoutOp::create(rewriter, load.getLoc(),
                                        ty.cloneWithEncoding(tmemLayout), v));
    converted = rewriter.clone(*load, map)->getResult(0);
    converted.setType(stagedType);
  } else {
    converted = ConvertLayoutOp::create(rewriter, loc, stagedType, tensor);
  }
  return triton::nvidia_gpu::TMEMAllocOp::create(rewriter, loc, tmemType,
                                                 /*token=*/Type(), converted);
}

SmallVector<unsigned, 3>
getWarpsPerTile(DotOpInterface dotOp, const ArrayRef<int64_t> shape,
                int version, int numWarps,
                const SmallVector<unsigned, 3> &instrShape) {
  switch (version) {
  case 2:
    return warpsPerTileV2(dotOp, shape, numWarps);
  case 3:
    return warpsPerTileV3(dotOp, shape, numWarps, instrShape);
  default:
    assert(false && "not supported version");
    return {0, 0};
  }
}

static bool bwdFilter(Operation *op) {
  return (op->hasTrait<OpTrait::Elementwise>() && isMemoryEffectFree(op)) ||
         isView(op) ||
         isa<Fp4ToFpOp, LoadOp, DescriptorLoadLikeOpInterface, BroadcastOp,
             ConvertLayoutOp>(op);
}

static bool joinPacksLastDim(JoinOp join) {
  auto type = cast<RankedTensorType>(join.getResult().getType());
  unsigned rank = type.getRank();
  if (rank < 2)
    return false;

  auto order = getOrder(type);
  // Check that the appended join axis and the previous last axis are the two
  // fastest-changing axes, so the join packs the last dimension contiguously.
  return order[0] == rank - 1 && order[1] == rank - 2;
}

static bool canWidenKWidthForJoin(int loadBitWidth,
                                  const SetVector<Operation *> &slice) {
  return llvm::any_of(slice, [loadBitWidth](Operation *op) {
    auto join = dyn_cast<JoinOp>(op);
    if (!join)
      return false;
    auto type = cast<RankedTensorType>(join.getResult().getType());
    return type.getElementTypeBitWidth() == loadBitWidth * 2 &&
           joinPacksLastDim(join);
  });
}

// Finds the bitwidth with which the value x is loaded
static int computeOrigBitWidth(Value x) {
  SetVector<Operation *> slice;
  mlir::BackwardSliceOptions opt;
  opt.omitBlockArguments = true;
  opt.filter = bwdFilter;
  (void)getBackwardSlice(x, &slice, opt);

  // TODO: This heuristic may be a bit too coarse and may need improving
  // If the chain contains a fp4 to fp16/bf16 conversion, then the original
  // bitwidth is 4.
  if (llvm::any_of(slice, [](Operation *op) { return isa<Fp4ToFpOp>(op); }))
    return 4;

  int origBitWidth = getIntOrFloatOrPtrBitWidth(getElementTypeOrSelf(x));
  for (auto op : slice) {
    if (isa<LoadOp, DescriptorLoadLikeOpInterface>(op)) {
      if (auto tensorTy =
              dyn_cast<RankedTensorType>(op->getResultTypes().front())) {
        origBitWidth = std::min<int>(
            origBitWidth,
            getIntOrFloatOrPtrBitWidth(tensorTy.getElementType()));
      }
    }
  }

  // If JoinOp occurred at least once, in backward layout propagation,
  // the kWidth will be split in half as we pass through the JoinOp.
  // Hence we divide origBitWidth by 2 here to compensate for that and
  // improve our load width.
  // This won't be optimal if there is a tree of multiple JoinOps, which
  // would require counting the max number of JoinOp's along any path.
  //
  // In the future we might want to do something like trying a large kWidth,
  // run layout backpropagation and see what's the contiguity that you
  // get at the loads that feed into it.
  //
  // This heuristic is intended for packed-K values of shape [..., K / 2]
  // joined into [..., K / 2, 2]. We also check that the bitwidth of the joined
  // value is twice the original bitwidth, meaning "one loaded storage element
  // contributes two logical K values after unpack/join".
  if (canWidenKWidthForJoin(origBitWidth, slice))
    origBitWidth /= 2;

  return origBitWidth;
}

static LogicalResult checkMMAv5InputPrecision(DotOp dotOp) {
  Value a = dotOp.getA();
  Value b = dotOp.getB();
  // For 32-bit-or-wider inputs, this pass only lowers the direct TF32 MMAv5
  // path. Other input-precision modes, such as TF32x3/BF16xN/IEEE, are handled
  // by decomposition or fallback paths outside BlockedToMMAv5.
  if (std::min(computeOrigBitWidth(a), computeOrigBitWidth(b)) >= 32 &&
      dotOp.getInputPrecision() != InputPrecision::TF32)
    return failure();
  return success();
}

namespace {

Type getMmaV2MixedOperandType(DotOp dot) {
  auto aTy = dot.getA().getType();
  if (!hasNpotShape(aTy) && !hasNpotShape(dot.getB().getType()))
    return {};
  int64_t k =
      aTy.getEncoding() ? getShapePerCTA(aTy).back() : aTy.getShape().back();
  int bits = std::max<int64_t>(std::min(computeOrigBitWidth(dot.getA()),
                                        computeOrigBitWidth(dot.getB())),
                               128 / k);
  return IntegerType::get(dot.getContext(), bits);
}

std::optional<std::string>
getMmaV2PlacementReason(DotOpInterface dot, ArrayRef<int64_t> shape,
                        ArrayRef<unsigned> warps, ArrayRef<unsigned> instrShape,
                        CGAEncodingAttr cga, int versionMinor, Type minType) {
  if (auto reason = getWarpPlacementUnsupportedReason(shape, warps, instrShape))
    return reason;
  auto *ctx = dot.getContext();
  auto mma =
      NvidiaMmaEncodingAttr::get(ctx, 2, versionMinor, warps, cga, instrShape);
  for (auto [opIdx, operand] :
       llvm::enumerate(SmallVector<Value, 2>{dot.getA(), dot.getB()})) {
    if (!hasNpotShape(cast<RankedTensorType>(operand.getType())))
      continue;
    auto enc = DotOperandEncodingAttr::get(ctx, opIdx, mma, minType);
    LinearLayout layout =
        toLinearLayout(
            cast<RankedTensorType>(operand.getType()).cloneWithEncoding(enc))
            .removeZeroBasesAlongDim(StringAttr::get(ctx, "register"));
    if (!layout.isRadix2() && !nvidia_gpu::getPow2Chunks(layout))
      return llvm::formatv("NPOT mma.sync operand {0} is not yet supported: "
                           "its layout has no power-of-two chunks",
                           opIdx)
          .str();
  }
  return std::nullopt;
}

static DotOpInterface getMmaV2Producer(DotOp dot, ArrayRef<Operation *> peers) {
  DotOpInterface producer = dot;
  for (Operation *peer : peers)
    if (peer->getBlock() == producer->getBlock() &&
        producer->isBeforeInBlock(peer))
      producer = cast<DotOpInterface>(peer);
  return producer;
}

static SmallVector<int64_t> getDotShapePerCTA(RankedTensorType type) {
  return type.getEncoding() ? getShapePerCTA(type) : to_vector(type.getShape());
}

// wgmma reads A and B from shared memory, so a thread holds the accumulator,
// one 64-bit address per global access of A and B, and the loaded elements of
// an operand whose load is not an async copy, in the layout Coalesce gives it.
static bool fitsMmaV3Registers(DotOp dot, bool padded, int numWarps,
                               int computeCapability, int numStages,
                               bool useAsyncCopy,
                               ModuleAxisInfoAnalysis &axisInfo) {
  int threadsPerWarp =
      TritonGPUDialect::getThreadsPerWarp(dot->getParentOfType<ModuleOp>());
  int threads = numWarps * threadsPerWarp;
  auto tile = [&](ArrayRef<int64_t> shape) {
    return padded ? getNpotPow2AllocShape(shape) : to_vector(shape);
  };
  SmallVector<int64_t> shape = tile(dot.getType().getShape());
  int64_t bits = product(shape) * dot.getType().getElementTypeBitWidth();
  for (Value operand : {dot.getA(), dot.getB()}) {
    if (auto trans = operand.getDefiningOp<TransOp>())
      operand = trans.getSrc();
    auto load = operand.getDefiningOp<LoadOp>();
    auto type =
        load ? dyn_cast<RankedTensorType>(load.getPtr().getType()) : nullptr;
    AxisInfo *info = type ? axisInfo.getAxisInfo(load.getPtr()) : nullptr;
    if (!info)
      continue;
    SmallVector<unsigned> order = getOrderFromContiguity(info->getContiguity());
    SmallVector<int64_t> loadShape = tile(type.getShape());
    int64_t elements = llvm::divideCeil(product(loadShape), threads);
    unsigned vector =
        getAxisInfoVector(*info, type, loadShape, order[0], threads);
    FailureOr<LinearEncodingAttr> mixedRadix = failure();
    if (!padded)
      mixedRadix = buildCoalescedMixedRadixEncoding(axisInfo, load, numWarps,
                                                    threadsPerWarp);
    if (succeeded(mixedRadix)) {
      elements = mixedRadix->getLinearLayout().getInDimSize(
          StringAttr::get(dot.getContext(), "register"));
      vector = std::min(vector, mixedRadix->getContigPerThread()[order[0]]);
    }
    if (Value mask = load.getMask())
      vector = std::min(vector, axisInfo.getMaskAlignment(mask, order[0]));
    bool async = getNpotAsyncCopyStages(load, numStages, useAsyncCopy) &&
                 canBeConvertedToAsyncLoad(type, vector);
    bits += int64_t(threads) * 64 * llvm::divideCeil(elements, vector);
    if (!async)
      bits += int64_t(threads) * elements * getPointeeBitWidth(type);
  }
  // Use the hardware limit: a lower contextual cap would admit tiles
  // outside the measured padded-spill set.
  int hardwareBudget = nvidia_gpu::TargetFeatures(computeCapability)
                           .getMaxRegistersPerThread(threads);
  return bits <= int64_t(hardwareBudget) * 32 * threads;
}

static bool fitsMmaV2Registers(DotOp dot, ArrayRef<unsigned> warps,
                               ArrayRef<unsigned> baseline,
                               int computeCapability, int numWarps) {
  auto a = dot.getA().getType();
  auto b = dot.getB().getType();
  int64_t k = getDotShapePerCTA(a).back();
  auto shape = getDotShapePerCTA(dot.getType());
  auto instr = mmaVersionToInstrShape(2, shape, a.getElementType(), numWarps);
  auto cover = [&](unsigned dim, unsigned count) {
    return std::max(shape[dim], int64_t(instr[dim]) * count);
  };
  int64_t m = cover(0, warps[0]), n = cover(1, warps[1]);
  // Extra warps on a short axis duplicate whole instruction tiles, adding
  // work even when their registers fit.
  if (m * n > cover(0, baseline[0]) * cover(1, baseline[1]))
    return false;
  unsigned aBits = a.getElementTypeBitWidth(),
           bBits = b.getElementTypeBitWidth();
  int64_t bits = m * n * dot.getType().getElementTypeBitWidth() +
                 k * n * bBits * warps[0] + m * k * aBits * warps[1];
  int threads = numWarps * TritonGPUDialect::getThreadsPerWarp(
                               dot->getParentOfType<ModuleOp>());
  int regs = std::min(nvidia_gpu::getContextualMaxNReg(dot),
                      nvidia_gpu::TargetFeatures(computeCapability)
                          .getMaxRegistersPerThread(threads));
  return bits <= int64_t(regs) * 32 * threads;
}

static std::optional<SmallVector<unsigned>>
getMmaV2ChainWarps(DotOp dot, int computeCapability, int numWarps,
                   ArrayRef<unsigned> rewritePreference = {}) {
  if (!triton::tools::isNpotAllowed() || dot.getType().getRank() != 2)
    return std::nullopt;
  auto peers = getChainedDots(dot);
  // Only the first rewrite chooses for the chain. Once a peer has issued,
  // keep the existing picker's inheritance and per-dot legality checks.
  if (peers.empty() || llvm::any_of(peers, [](Operation *peer) {
        auto type = cast<RankedTensorType>(peer->getResult(0).getType());
        return isa_and_nonnull<NvidiaMmaEncodingAttr>(type.getEncoding());
      }))
    return std::nullopt;
  SmallVector<DotOp> chain{dot};
  for (Operation *peer : peers) {
    auto plain = dyn_cast<DotOp>(peer);
    if (!plain || plain->getBlock() != dot->getBlock())
      continue;
    auto versions = getMMAVersionsSupported(computeCapability, plain);
    auto version = llvm::find_if(
        versions, [&](int v) { return supportMMA(plain, v, numWarps); });
    if (version != versions.end() && *version == 2)
      chain.push_back(plain);
  }
  if (!llvm::any_of(chain,
                    [](DotOp d) { return bool(getMmaV2MixedOperandType(d)); }))
    return std::nullopt;

  DotOp last = dot;
  for (DotOp member : chain)
    if (last->isBeforeInBlock(member))
      last = member;
  auto shape = getDotShapePerCTA(last.getType());
  auto preferred = warpsPerTileV2(last, shape, numWarps);
  auto producer = getMmaV2Producer(dot, peers);
  auto producerShape =
      getDotShapePerCTA(cast<RankedTensorType>(producer.getD().getType()));
  SmallVector<int64_t> paddedShape;
  for (int64_t extent : producerShape)
    paddedShape.push_back(llvm::PowerOf2Ceil(extent));
  bool needsCommon = warpsPerTileV2(producer, producerShape, numWarps) !=
                     warpsPerTileV2(producer, paddedShape, numWarps);

  auto legal = [&](DotOp member, ArrayRef<unsigned> candidate) {
    Type minType = getMmaV2MixedOperandType(member);
    if (!minType)
      return true;
    auto type = member.getType();
    auto cga = type.getEncoding()
                   ? getCGALayout(type.getEncoding())
                   : CGAEncodingAttr::get1CTALayout(dot.getContext(), 2);
    auto memberShape = getDotShapePerCTA(type);
    auto instrShape = mmaVersionToInstrShape(
        2, memberShape, member.getA().getType().getElementType(), numWarps);
    return !getMmaV2PlacementReason(member, memberShape, candidate, instrShape,
                                    cga, /*versionMinor=*/0, minType);
  };
  auto commonLegal = [&](ArrayRef<unsigned> candidate) {
    return llvm::all_of(chain,
                        [&](DotOp member) { return legal(member, candidate); });
  };
  auto required = needsCommon ? pickMmaV2Warps(preferred, numWarps, commonLegal)
                              : std::nullopt;
  // Admission decides legality, not register fit. A lone MMA has no peer to
  // share the placement with, even if the slice contains an FMA dot.
  if (rewritePreference.empty() || chain.size() < 2)
    return required;
  // Narrow operands can require scalar shared loads and repacking when
  // transposed matrix loads are unavailable. Keep their existing split.
  if (!nvidia_gpu::TargetFeatures(computeCapability).supportLdStMatrixB8() &&
      llvm::any_of(chain, [](DotOp member) {
        return std::min(computeOrigBitWidth(member.getA()),
                        computeOrigBitWidth(member.getB())) < 16;
      }))
    return required;
  SmallVector<unsigned> baseline =
      required ? *required
               : pickMmaV2Warps(to_vector(rewritePreference), numWarps,
                                [&](ArrayRef<unsigned> candidate) {
                                  return legal(dot, candidate);
                                })
                     .value_or(to_vector(rewritePreference));
  // If the inherited split would need per-dot legalization, keep it instead
  // of introducing a common layout just for the register heuristic.
  if (!commonLegal(baseline))
    return required;
  auto fitting = pickMmaV2Warps(
      {unsigned(numWarps), 1}, numWarps, [&](ArrayRef<unsigned> candidate) {
        return commonLegal(candidate) && llvm::all_of(chain, [&](DotOp member) {
                 return fitsMmaV2Registers(member, candidate, baseline,
                                           computeCapability, numWarps);
               });
      });
  return fitting ? fitting : required;
}

// Common MMA encoding creation
struct MMAEncodingResult {
  NvidiaMmaEncodingAttr mmaEnc;
  RankedTensorType newRetType;
  Value newAcc;
  int versionMajor;
  int versionMinor;
};

// Unified implementation for DotOpInterface
static MMAEncodingResult createMMAEncodingForDot(DotOpInterface dotOp,
                                                 PatternRewriter &rewriter,
                                                 int computeCapability,
                                                 int versionMajor) {
  auto oldRetType = cast<RankedTensorType>(dotOp.getD().getType());
  auto oldAType = cast<RankedTensorType>(dotOp.getA().getType());

  int numWarps = lookupNumWarps(dotOp);

  int versionMinor = computeCapability == 75 ? 1 : 0;
  // Only MMAv2 and MMAv3 rely on computing instrShape/warpsPerTile here.
  if (!(versionMajor == 2 || versionMajor == 3)) {
    return {nullptr, RankedTensorType(), Value(), versionMajor, versionMinor};
  }

  auto cgaLayout = getCGALayout(oldRetType.getEncoding());
  auto retShapePerCTA = getShapePerCTA(oldRetType);
  SmallVector<unsigned, 3> instrShape;
  if (versionMajor == 3 && !llvm::isPowerOf2_64(retShapePerCTA[1])) {
    // B's alloc, as getSharedMemoryMMAOperand will make it.
    Value b = dotOp.getB();
    while (auto cvtOp = b.getDefiningOp<ConvertLayoutOp>())
      b = cvtOp.getSrc();
    auto bTy = cast<RankedTensorType>(b.getType());
    Type elemTy = oldAType.getElementType();
    SmallVector<unsigned> order = getOrderForMemory(bTy);
    if (!elemTy.isF16() && !elemTy.isBF16())
      order = {0, 1};
    instrShape = getMmaV3InstrShape(
        retShapePerCTA, elemTy, bTy,
        getMmaV3BSmemAttrs(bTy, order, getCGALayout(bTy.getEncoding())),
        numWarps);
  } else {
    instrShape = mmaVersionToInstrShape(versionMajor, retShapePerCTA,
                                        oldAType.getElementType(), numWarps);
  }
  auto warpsPerTile = getWarpsPerTile(dotOp, retShapePerCTA, versionMajor,
                                      numWarps, instrShape);
  if (auto dot = dyn_cast<DotOp>(dotOp.getOperation());
      versionMajor == 2 && dot) {
    auto chainWarps =
        getMmaV2ChainWarps(dot, computeCapability, numWarps, warpsPerTile);
    if (chainWarps) {
      warpsPerTile = std::move(*chainWarps);
    } else if (Type minType = getMmaV2MixedOperandType(dot)) {
      auto preferred = to_vector(warpsPerTile);
      warpsPerTile =
          pickMmaV2Warps(preferred, numWarps, [&](ArrayRef<unsigned> warps) {
            return !getMmaV2PlacementReason(dot, retShapePerCTA, warps,
                                            instrShape, cgaLayout, versionMinor,
                                            minType);
          }).value_or(std::move(preferred));
    }
  }

  auto mmaEnc = NvidiaMmaEncodingAttr::get(oldRetType.getContext(),
                                           versionMajor, versionMinor,
                                           warpsPerTile, cgaLayout, instrShape);
  auto newRetType = oldRetType.cloneWithEncoding(mmaEnc);

  auto oldAcc = dotOp->getOperand(2);
  auto newAcc =
      ConvertLayoutOp::create(rewriter, oldAcc.getLoc(), newRetType, oldAcc);

  return {mmaEnc, newRetType, newAcc, versionMajor, versionMinor};
}

// Common operand conversion
static Value convertDotOperandForMMA(Value v, int opIdx, int bitwidth,
                                     RankedTensorType newRetType,
                                     PatternRewriter &rewriter) {
  auto minType = bitwidth > 0 ? rewriter.getIntegerType(bitwidth) : v.getType();
  auto vType = cast<RankedTensorType>(v.getType());
  auto newVEncoding = DotOperandEncodingAttr::get(
      v.getContext(), opIdx, newRetType.getEncoding(), minType);
  auto newVType = vType.cloneWithEncoding(newVEncoding);
  return ConvertLayoutOp::create(rewriter, v.getLoc(), newVType, v);
}

} // namespace

class BlockedToMMA : public mlir::OpRewritePattern<DotOp> {
  int computeCapability;
  mutable llvm::DenseMap<Operation *, unsigned> dotOpInstNs;

public:
  BlockedToMMA(mlir::MLIRContext *context, int computeCapability, int benefit)
      : OpRewritePattern<DotOp>(context, benefit),
        computeCapability(computeCapability) {}

  mlir::LogicalResult
  matchAndRewrite(triton::DotOp dotOp,
                  mlir::PatternRewriter &rewriter) const override {
    if (computeCapability < 70)
      return failure();
    if (computeCapability < 80) {
      dotOp.emitRemark()
          << "Dot op using MMA for compute capability " << computeCapability
          << " has been deprecated. It falls back to the FMA path.";
      return failure();
    }
    // TODO: Check data-types and SM compatibility
    auto retType = dotOp.getType();
    if (!retType.getEncoding() ||
        mlir::isa<NvidiaMmaEncodingAttr>(retType.getEncoding()))
      return failure();

    Value a = dotOp.getA();
    Value b = dotOp.getB();
    auto oldAType = cast<RankedTensorType>(a.getType());
    auto oldBType = cast<RankedTensorType>(b.getType());
    auto oldRetType = cast<RankedTensorType>(dotOp.getType());

    // Enable F64 MMA only on targets with high performance F64 tensor cores.
    // Otherwise, fallback to F64 FMA for better performance.
    if ((oldAType.getElementType().isF64() ||
         oldBType.getElementType().isF64() ||
         oldRetType.getElementType().isF64()) &&
        !(computeCapability == 80 || computeCapability == 90 ||
          (computeCapability >= 100 && computeCapability < 120))) {
      return failure();
    }

    auto mmaVersion = getMMAVersionSafe(computeCapability, dotOp);
    auto mmaResult =
        createMMAEncodingForDot(dotOp, rewriter, computeCapability, mmaVersion);
    if (!(mmaResult.versionMajor >= 1 && mmaResult.versionMajor <= 3))
      return failure();

    Operation *newDot = nullptr;
    bool aFromLoad = comesFromLoadOrBlockArg(a);
    bool bFromLoad = comesFromLoadOrBlockArg(b);

    if (mmaResult.versionMajor == 3) {
      auto eltType = cast<RankedTensorType>(a.getType()).getElementType();
      bool allowTranspose = eltType.isF16() || eltType.isBF16();
      if (!aFromLoad) {
        int bitwidth = getElementTypeOrSelf(a).getIntOrFloatBitWidth();
        a = convertDotOperandForMMA(a, 0, bitwidth, mmaResult.newRetType,
                                    rewriter);
      } else {
        a = getSharedMemoryMMAOperand(a, rewriter, 0, allowTranspose,
                                      /*isMMAv5Fp4Padded=*/false,
                                      /*forceTranspose=*/false, dotOp);
      }
      b = getSharedMemoryMMAOperand(b, rewriter, 1, allowTranspose,
                                    /*isMMAv5Fp4Padded=*/false,
                                    /*forceTranspose=*/false, dotOp);

      newDot = triton::nvidia_gpu::WarpGroupDotOp::create(
          rewriter, dotOp.getLoc(), mmaResult.newRetType, a, b,
          mmaResult.newAcc, nullptr, dotOp.getInputPrecision(),
          dotOp.getMaxNumImpreciseAcc(), false);
      // Propagate discardable attributes (e.g. tt.autows) from the original
      // dot.
      for (auto attr : dotOp->getDiscardableAttrs())
        newDot->setDiscardableAttr(attr.getName(), attr.getValue());
    } else {
      int minBitwidth =
          std::min(computeOrigBitWidth(a), computeOrigBitWidth(b));
      // Let K = getShapePerCTA(oldAType).back() and computeBitwidth be the
      // dot operand bitwidth. Since kWidth = max(32 / minBitwidth, 1),
      // MMAv2's four K lanes require 4 * max(32 / minBitwidth, 1) <= K.
      // We have:
      //   (a) K >= 4;
      //   (b) minBitwidth >= 128 / K.
      //
      // Native operand packing is preserved by the invariant:
      //   (c) minBitwidth <= computeBitwidth.
      // Raising it for (b) could violate (c) only if 128 / K > computeBitwidth,
      // hence K < 128 / computeBitwidth. This contradicts the CUDA frontend's
      // requirement K >= 256 / computeBitwidth, which also implies (a).
      minBitwidth = std::max<int64_t>(minBitwidth,
                                      4 * 32 / getShapePerCTA(oldAType).back());
      assert(minBitwidth <= oldAType.getElementTypeBitWidth() &&
             "minBitwidth must not exceed the dot operand bitwidth");
      a = convertDotOperandForMMA(a, 0, minBitwidth, mmaResult.newRetType,
                                  rewriter);
      b = convertDotOperandForMMA(b, 1, minBitwidth, mmaResult.newRetType,
                                  rewriter);
      newDot = DotOp::create(rewriter, dotOp.getLoc(), mmaResult.newRetType, a,
                             b, mmaResult.newAcc, dotOp.getInputPrecision(),
                             dotOp.getMaxNumImpreciseAcc());
    }

    rewriter.replaceOpWithNewOp<ConvertLayoutOp>(dotOp, dotOp.getType(),
                                                 newDot->getResult(0));
    return success();
  }
};

static bool supportsTwoCTACGALayout(RankedTensorType retType) {
  if (retType.getRank() != 2)
    return false;
  MLIRContext *ctx = retType.getContext();
  auto layout = getCGALayout(retType.getEncoding()).getLinearLayout();
  auto kBlock = StringAttr::get(ctx, "block");
  return layout.getInDimSize(kBlock) >= 2 &&
         layout.getBasis(kBlock, 0) == ArrayRef{1, 0};
}

static CGAEncodingAttr getTwoCTARHSCGALayout(RankedTensorType retType) {
  assert(supportsTwoCTACGALayout(retType) && "expected a two-CTA CGA layout");
  MLIRContext *ctx = retType.getContext();
  auto layout = getCGALayout(retType.getEncoding()).getLinearLayout();
  auto kBlock = StringAttr::get(ctx, "block");
  // Split B along N within each pair. Pairs computing different M tiles load
  // the same B tile; pairs computing different N tiles retain their offsets.
  // For example, C: [[1, 0], [2, 0], [0, 1]] -> B: [[0, 1], [0, 0], [0, 2]].
  auto bases = layout.getBases();
  for (auto &basis : bases[kBlock])
    basis = {0, 2 * basis[1]};
  bases[kBlock][0] = {0, 1};
  return CGAEncodingAttr::get(
      ctx, LinearLayout(std::move(bases), standardOutDimNames(ctx, 2)));
}

static DescriptorLoadOp
getTwoCTADescriptorLoad(Value value, SmallVectorImpl<Value> *views = nullptr) {
  while (Operation *op = value.getDefiningOp()) {
    if (auto cvt = dyn_cast<ConvertLayoutOp>(op)) {
      value = cvt.getSrc();
    } else if (isView(op) && op->getNumOperands() == 1) {
      if (views)
        views->push_back(value);
      value = op->getOperand(0);
    } else {
      return dyn_cast<DescriptorLoadOp>(op);
    }
  }
  return {};
}

// Propagate the RHS split through the views, from the dot back to the load.
static LogicalResult inferTwoCTAOperandLayouts(
    Value b, CGAEncodingAttr cgaLayout,
    SmallVectorImpl<std::pair<Value, Attribute>> &layouts) {
  SmallVector<Value> views;
  auto load = getTwoCTADescriptorLoad(b, &views);
  if (!load)
    return failure();
  auto type = cast<RankedTensorType>(views.empty() ? load.getType()
                                                   : views.front().getType());
  auto layout = cloneWithCGALayout(type, cgaLayout);
  if (failed(layout))
    return failure();
  Attribute encoding = *layout;
  for (Value view : views) {
    layouts.emplace_back(view, encoding);
    encoding = inferSrcEncoding(view.getDefiningOp(), encoding);
    if (!encoding)
      return failure();
  }
  layouts.emplace_back(load.getResult(), encoding);
  return success();
}

static bool canUseTwoCTAs(DotOp dotOp) {
  if (lookupNumCTAs(dotOp) < 2)
    return false;

  RankedTensorType retType = dotOp.getType();
  // The TMA pipeline synchronizes both CTAs. Ordinary loads only provide
  // CTA-local async waits and fences, so neither operand may use that path.
  if (!getTwoCTADescriptorLoad(dotOp.getA()))
    return false;

  if (!supportsTwoCTACGALayout(retType))
    return false;

  // One cooperating pair covers at most 128 rows per CTA and 256 columns.
  auto shapePerCTA = getShapePerCTA(retType);
  if (shapePerCTA[0] > 128 || shapePerCTA[1] > 256)
    return false;

  // Require enough columns after splitting B across the two CTAs.
  if (shapePerCTA[1] < 16)
    return false;
  if (dotOp.getB().getType().getElementTypeBitWidth() == 8 &&
      shapePerCTA[1] < 32)
    return false;
  SmallVector<std::pair<Value, Attribute>> layouts;
  return succeeded(inferTwoCTAOperandLayouts(
      dotOp.getB(), getTwoCTARHSCGALayout(retType), layouts));
}

static bool canUseTwoCTAsInModule(ModuleOp module, int computeCapability) {
  bool sawMMAv5Dot = false;
  WalkResult result = module.walk([&](Operation *op) -> WalkResult {
    if (auto dotOp = dyn_cast<DotOp>(op)) {
      RankedTensorType retType = dotOp.getType();
      if (!retType.getEncoding() ||
          mlir::isa<NvidiaMmaEncodingAttr>(retType.getEncoding()))
        return WalkResult::advance();
      if (getMMAVersionSafe(computeCapability, dotOp) != 5)
        return WalkResult::advance();

      if (failed(checkMMAv5InputPrecision(dotOp)))
        return WalkResult::advance();

      sawMMAv5Dot = true;
      return canUseTwoCTAs(dotOp) ? WalkResult::advance()
                                  : WalkResult::interrupt();
    }

    // Scaled MMAv5 does not set two_ctas in this pass yet. Keep the whole
    // module in 1CTA mode if such an op may form a tcgen05 instruction.
    if (isa<DotScaledOp>(op))
      return WalkResult::interrupt();
    return WalkResult::advance();
  });
  return sawMMAv5Dot && !result.wasInterrupted();
}

static Value splitBOperand(Value b, mlir::PatternRewriter &rewriter,
                           const CGAEncodingAttr &newCGALayout) {
  OpBuilder::InsertionGuard g(rewriter);
  SmallVector<std::pair<Value, Attribute>> layouts;
  LogicalResult inferred = inferTwoCTAOperandLayouts(b, newCGALayout, layouts);
  assert(succeeded(inferred) && "expected a supported descriptor view chain");
  auto [load, encoding] = layouts.pop_back_val();
  auto loadType = cast<RankedTensorType>(load.getType());
  load.setType(loadType.cloneWithEncoding(encoding));
  rewriter.setInsertionPointAfterValue(load);
  auto cvt = ConvertLayoutOp::create(rewriter, load.getLoc(), loadType, load);
  rewriter.replaceAllUsesExcept(load, cvt.getResult(), cvt);

  Value newB = load;
  for (auto [value, encoding] : llvm::reverse(layouts)) {
    Operation *view = value.getDefiningOp();
    IRMapping mapping;
    mapping.map(view->getOperand(0), newB);
    Operation *clone = rewriter.clone(*view, mapping);
    for (Value result : clone->getResults())
      result.setType(
          cast<RankedTensorType>(result.getType()).cloneWithEncoding(encoding));
    newB = mapping.lookup(value);
  }
  return newB;
}

class BlockedToMMAv5 : public mlir::OpRewritePattern<DotOp> {
  int computeCapability;
  bool enableTwoCTAs;

public:
  BlockedToMMAv5(mlir::MLIRContext *context, int computeCapability,
                 bool enableTwoCTAs, int benefit)
      : OpRewritePattern<DotOp>(context, benefit),
        computeCapability(computeCapability), enableTwoCTAs(enableTwoCTAs) {}

  mlir::LogicalResult
  matchAndRewrite(triton::DotOp dotOp,
                  mlir::PatternRewriter &rewriter) const override {
    RankedTensorType oldRetType = dotOp.getType();
    if (!oldRetType.getEncoding() ||
        mlir::isa<NvidiaMmaEncodingAttr>(oldRetType.getEncoding()))
      return failure();

    // get MMA encoding for the given number of warps
    auto retShapePerCTA = getShapePerCTA(oldRetType);
    int numWarps = lookupNumWarps(dotOp);
    auto cgaLayout = getCGALayout(oldRetType.getEncoding());

    int versionMajor = getMMAVersionSafe(computeCapability, dotOp);
    if (versionMajor != 5)
      return failure();
    Location loc = dotOp.getLoc();
    if (failed(checkMMAv5InputPrecision(dotOp)))
      return failure();
    // operands
    Value a = dotOp.getA();
    Value b = dotOp.getB();
    auto oldAType = dotOp.getA().getType();
    auto oldBType = dotOp.getB().getType();
    bool useTwoCTAs;
    auto tmemCTAMode = triton::nvidia_gpu::TensorMemoryCTAMode::DEFAULT;
    if (dotOp.getTwoCtas()) {
      auto mod = dotOp->getParentOfType<ModuleOp>();
      auto clusterDims = triton::gpu::TritonGPUDialect::getClusterDims(mod);
      if (clusterDims[0] < 2) {
        dotOp.emitWarning()
            << "two_ctas=True requires ctas_per_cga=(2,1,1) or larger; "
               "cluster-dim-x is "
            << clusterDims[0] << ". Falling back to 1-CTA MMA.";
        useTwoCTAs = false;
      } else if (oldRetType.getShape()[0] < 64) {
        dotOp.emitWarning()
            << "two_ctas=True with BLOCK_M < 64 is not supported. "
               "Falling back to 1-CTA MMA.";
        useTwoCTAs = false;
      } else if (!getTwoCTADescriptorLoad(b)) {
        // Transform2CTALoads gives each CTA its half of B only when B
        // traces to a descriptor load; with any other B both CTAs would
        // supply the first half of N.
        dotOp.emitWarning() << "two_ctas=True requires B to be loaded "
                               "through a tensor descriptor. Falling back "
                               "to 1-CTA MMA.";
        useTwoCTAs = false;
      } else {
        useTwoCTAs = true;
        if (oldRetType.getShape()[0] == 64)
          tmemCTAMode = triton::nvidia_gpu::TensorMemoryCTAMode::TwoCTA_RHS;
      }
    } else {
      // Compiler-driven 2CTA (upstream): module-wide decision; B is split
      // here. Flag-driven dots must NOT split here: the num_ctas=1 /
      // ctas_per_cga flow has no 2CTA CGA layout (assert in
      // getTwoCTARHSCGALayout) and Transform2CTALoads splits B downstream.
      useTwoCTAs = enableTwoCTAs;
      if (useTwoCTAs) {
        b = splitBOperand(b, rewriter, getTwoCTARHSCGALayout(oldRetType));
        if (oldRetType.getShape()[0] == 64)
          tmemCTAMode = triton::nvidia_gpu::TensorMemoryCTAMode::TwoCTA_RHS;
      }
    }
    // TF32 transpose is only supported with 128 swizzle mode with 32B
    // atomicity. As we currently don't support this layout we disallow
    // transpose for TF32 inputs.
    bool allowTranspose = !dotOp.getA().getType().getElementType().isF32();
    a = getSharedMemoryMMAOperand(a, rewriter, 0, allowTranspose);
    b = getSharedMemoryMMAOperand(b, rewriter, 1, allowTranspose);
    MLIRContext *context = dotOp->getContext();
    auto instrShape = mmaVersionToInstrShape(
        versionMajor, retShapePerCTA, oldAType.getElementType(), numWarps);
    auto bitwidth = oldRetType.getElementType().getIntOrFloatBitWidth();
    unsigned colStride = 32 / bitwidth;
    // An NPOT N is issued in tiles the descriptor can read B in, each
    // accumulating in a TMEM block of its pow2 alloc shape.
    int64_t instrN = instrShape[1];
    auto kind = nvidia_gpu::getTcgen05Kind(oldAType.getElementType());
    if (!llvm::isPowerOf2_64(retShapePerCTA[1]) && kind)
      instrN = nvidia_gpu::getTcgen05InstrN(
          *kind, /*aInTmem=*/false,
          nvidia_gpu::getMmaOperandSmemAttrs(cast<MemDescType>(b.getType())),
          useTwoCTAs, instrShape[0], instrShape[1], retShapePerCTA[1],
          oldBType.getElementTypeBitWidth());
    Attribute accEncoding = triton::nvidia_gpu::TensorMemoryEncodingAttr::get(
        context, instrShape[0], getNpotPow2AllocShape(instrN)[0], colStride,
        cgaLayout, useTwoCTAs, tmemCTAMode);
    Attribute tensorMemorySpace =
        triton::nvidia_gpu::TensorMemorySpaceAttr::get(context);
    MemDescType accMemDescType =
        MemDescType::get(oldRetType.getShape(), oldRetType.getElementType(),
                         accEncoding, tensorMemorySpace, /*mutableMemory=*/true,
                         getNpotPow2AllocShape(oldRetType.getShape()));
    auto newDistributedEncoding =
        nvidia_gpu::getDefaultLayoutForTmemLdSt(accMemDescType, numWarps);
    auto newAccType = oldRetType.cloneWithEncoding(newDistributedEncoding);
    Value cvtAcc =
        ConvertLayoutOp::create(rewriter, loc, newAccType, dotOp.getOperand(2));
    auto tokType = rewriter.getType<AsyncTokenType>();
    auto acc = triton::nvidia_gpu::TMEMAllocOp::create(
        rewriter, loc, accMemDescType, tokType, cvtAcc);
    auto vTrue = arith::ConstantIntOp::create(rewriter, dotOp.getLoc(), 1, 1);
    auto mma = triton::nvidia_gpu::TCGen5MMAOp::create(
        rewriter, loc, tokType, a, b, acc, acc.getToken(), /*useD=*/vTrue,
        /*pred=*/vTrue);
    mma.setTwoCtas(useTwoCTAs);
    // Propagate discardable attributes (e.g. tt.autows) from the original dot.
    for (auto attr : dotOp->getDiscardableAttrs())
      mma->setDiscardableAttr(attr.getName(), attr.getValue());

    auto ld = triton::nvidia_gpu::TMEMLoadOp::create(
        rewriter, loc, newAccType, tokType, acc, /*dep=*/mma.getToken());
    rewriter.replaceOpWithNewOp<ConvertLayoutOp>(dotOp, oldRetType, ld);
    return success();
  }
};

class ScaledBlockedToMMA : public mlir::OpRewritePattern<triton::DotScaledOp> {
  int computeCapability;

public:
  ScaledBlockedToMMA(mlir::MLIRContext *context, int computeCapability,
                     int benefit)
      : mlir::OpRewritePattern<triton::DotScaledOp>(context, benefit),
        computeCapability(computeCapability) {}

  mlir::LogicalResult
  matchAndRewrite(triton::DotScaledOp dotOp,
                  mlir::PatternRewriter &rewriter) const override {
    if (computeCapability / 10 != 12)
      return failure();

    auto numCTAs = lookupNumCTAs(rewriter);
    if (numCTAs != 1) {
      return failure();
    }
    // Skip if any scale is missing. This pattern requires both scales.
    if (!dotOp.getAScale() || !dotOp.getBScale())
      return failure();

    auto aScaleType = dotOp.getAScale().getType();
    auto bScaleType = dotOp.getBScale().getType();

    if (mlir::isa<LinearEncodingAttr>(aScaleType.getEncoding()) ||
        mlir::isa<LinearEncodingAttr>(bScaleType.getEncoding())) {
      return failure();
    }
    auto aElemType = dotOp.getAElemType();
    auto bElemType = dotOp.getBElemType();
    auto isFP8 = [&](ScaleDotElemType elemType) -> bool {
      return elemType == ScaleDotElemType::E4M3 ||
             elemType == ScaleDotElemType::E5M2;
    };
    auto isFP4 = [&](ScaleDotElemType elemType) -> bool {
      return elemType == ScaleDotElemType::E2M1;
    };

    bool isFP4xFP4 = isFP4(aElemType) && isFP4(bElemType);
    // TODO: Enable mixed-precision mxfp for sm120
    if (!((isFP8(aElemType) && isFP8(bElemType)) || isFP4xFP4)) {
      return rewriter.notifyMatchFailure(
          dotOp, "only FP8xFP8 and FP4xFP4 are supported on sm120");
    }
    if (isFP4xFP4 && (!dotOp.getLhsKPack() || !dotOp.getRhsKPack())) {
      return rewriter.notifyMatchFailure(
          dotOp, "SM120 native FP4xFP4 requires K-packed operands");
    }

    auto scaleElemType = dotOp.getAScale().getType().getElementType();
    if (scaleElemType != dotOp.getBScale().getType().getElementType()) {
      return failure();
    }

    // UE5M3 (int8 block-16) scales have no native sm120 lowering: the MMAv2
    // backend keys the scale kind off the element type alone and would
    // encode them as UE8M0/2X, reading the bytes wrong. Fail so the op falls
    // back to the UE5M3-aware decompose path.
    if (scaleElemType.isInteger(8) && dotOp.deduceScaleFactor() == 16) {
      return rewriter.notifyMatchFailure(
          dotOp, "sm120 native scaled dot does not support UE5M3 (int8 "
                 "block-16) scales");
    }

    // Common MMA encoding creation
    auto mmaResult =
        createMMAEncodingForDot(dotOp, rewriter, computeCapability, 2);

    // Operand processing
    Value a = dotOp.getA();
    Value b = dotOp.getB();
    auto oldAType = cast<RankedTensorType>(a.getType());
    auto oldBType = cast<RankedTensorType>(b.getType());

    Operation *newDot = nullptr;

    // ScaledBlockedToMMA logic
    int bitwidthA = getIntOrFloatOrPtrBitWidth(oldAType.getElementType());
    int bitwidthB = getIntOrFloatOrPtrBitWidth(oldBType.getElementType());
    int minBitwidth = std::min(bitwidthA, bitwidthB);

    Value newA = convertDotOperandForMMA(a, 0, minBitwidth,
                                         mmaResult.newRetType, rewriter);
    Value newB = convertDotOperandForMMA(b, 1, minBitwidth,
                                         mmaResult.newRetType, rewriter);
    const auto mmaWarps = mmaResult.mmaEnc.getWarpsPerCTA(); // [wM, wN]
    // Convert scales to Linear layout
    auto convertScale = [&](Value scale, int opIdx) -> Value {
      auto ty = cast<RankedTensorType>(scale.getType());
      SmallVector<int64_t> shape = llvm::to_vector(ty.getShape());
      MLIRContext *ctx = ty.getContext();
      auto blocked = cast<triton::gpu::BlockedEncodingAttr>(ty.getEncoding());

      auto ll = triton::gpu::getSM120DotScaledScaleLayout(
          ctx, shape, opIdx, mmaWarps, blocked.getCGALayout());
      auto newEnc = triton::gpu::LinearEncodingAttr::get(ctx, std::move(ll));
      auto newTy = RankedTensorType::get(shape, ty.getElementType(), newEnc);
      return ConvertLayoutOp::create(rewriter, scale.getLoc(), newTy, scale);
    };
    Value aScale = convertScale(dotOp.getAScale(), /*opIdx=*/0);
    Value bScale = convertScale(dotOp.getBScale(), /*opIdx=*/1);

    newDot = triton::DotScaledOp::create(
        rewriter, dotOp.getLoc(), mmaResult.newRetType, newA, newB,
        mmaResult.newAcc, aScale, bScale, dotOp.getAElemType(),
        dotOp.getBElemType(), dotOp.getFastMath(), dotOp.getLhsKPack(),
        dotOp.getRhsKPack());
    rewriter.replaceOpWithNewOp<ConvertLayoutOp>(dotOp, dotOp.getType(),
                                                 newDot->getResult(0));
    return success();
  }
};

// Whether ScaledBlockedToMMAv5 lowers `dotOp` to tcgen05 rather than leaving
// it to the decompose pattern.
static bool isTcgen05ScaledDot(DotScaledOp dotOp, int computeCapability,
                               int numWarps) {
  if (dotOp.getAScale() == nullptr || dotOp.getBScale() == nullptr)
    return false;
  // The pad pass asks before layouts are assigned.
  RankedTensorType retType = dotOp.getType();
  auto retShapePerCTA = retType.getEncoding() ? getShapePerCTA(retType)
                                              : to_vector(retType.getShape());
  if (computeCapability < 100 || computeCapability >= 120)
    return false;
  if (numWarps != 4 && numWarps != 8)
    return false;
  if (retShapePerCTA[0] < 128 || retShapePerCTA[1] < 16)
    return false;
  // fp6 (groups of 16 values per 12 bytes) cannot tile the tcgen05 K
  // dimension today; route it to the decompose (upcast) path instead
  // of native MMAv5.
  if (isMXFP6ScaleType(dotOp.getAElemType()) ||
      isMXFP6ScaleType(dotOp.getBElemType()))
    return false;
  bool isAFP4 = dotOp.getAElemType() == ScaleDotElemType::E2M1;
  bool isFp4MMA = isAFP4 && dotOp.getBElemType() == ScaleDotElemType::E2M1;
  // An MN-packed fp4 A is packed along M, so its last dim is already K.
  auto blockK = dotOp.getA().getType().getShape().back() *
                (isAFP4 && dotOp.getLhsKPack() ? 2 : 1);
  bool hasMNMajorFp4Operand =
      isFp4MMA && (!dotOp.getLhsKPack() || !dotOp.getRhsKPack());
  auto aScaleType = dotOp.getAScale().getType();
  auto bScaleType = dotOp.getBScale().getType();
  auto aScaleElemType = aScaleType.getElementType();
  auto bScaleElemType = bScaleType.getElementType();
  auto isBlock16Scale = [blockK](RankedTensorType scaleType) {
    return scaleType.getShape().back() * 16 == blockK;
  };
  bool hasUE4M3Scale = isa<Float8E4M3FNType>(aScaleElemType) ||
                       isa<Float8E4M3FNType>(bScaleElemType);
  bool hasUE5M3Scale =
      (aScaleElemType.isInteger(8) && isBlock16Scale(aScaleType)) ||
      (bScaleElemType.isInteger(8) && isBlock16Scale(bScaleType));
  // UE5M3 scales are native only on sm107; sm100/sm103 trap, so decompose.
  if (hasUE5M3Scale &&
      !nvidia_gpu::TargetFeatures(computeCapability).supportsUE5M3Tcgen05MMA())
    return false;
  // mxf4nvf4 supports UE4M3/UE5M3 scales but not MN-major operands, while
  // the mxf8f6f4 fallback for MN-major FP4 only supports E8M0 scales.
  if (hasMNMajorFp4Operand && (hasUE4M3Scale || hasUE5M3Scale))
    return false;
  return true;
}

class ScaledBlockedToMMAv5
    : public mlir::OpRewritePattern<triton::DotScaledOp> {
  int computeCapability;

public:
  ScaledBlockedToMMAv5(mlir::MLIRContext *context, int computeCapability,
                       int benefit)
      : mlir::OpRewritePattern<triton::DotScaledOp>(context, benefit),
        computeCapability(computeCapability) {}

  mlir::LogicalResult
  matchAndRewrite(triton::DotScaledOp dotOp,
                  mlir::PatternRewriter &rewriter) const override {
    RankedTensorType oldRetType = dotOp.getType();
    if (!oldRetType.getEncoding() ||
        mlir::isa<NvidiaMmaEncodingAttr>(oldRetType.getEncoding()))
      return failure();

    int numWarps = lookupNumWarps(dotOp);
    if (!isTcgen05ScaledDot(dotOp, computeCapability, numWarps))
      return failure();

    // get MMA encoding for the given number of warps
    auto retShapePerCTA = getShapePerCTA(oldRetType);
    auto cgaLayout = getCGALayout(oldRetType.getEncoding());
    Location loc = dotOp.getLoc();
    // operands
    Value a = dotOp.getA();
    Value b = dotOp.getB();

    bool IsAMixedPrecFp4 = false;
    bool IsBMixedPrecFp4 = false;
    bool isAFP4 = dotOp.getAElemType() == ScaleDotElemType::E2M1;
    bool isBFP4 = dotOp.getBElemType() == ScaleDotElemType::E2M1;

    if (dotOp.getAElemType() != dotOp.getBElemType()) {
      if (isAFP4)
        IsAMixedPrecFp4 = true;
      else if (isBFP4)
        IsBMixedPrecFp4 = true;
    }

    bool isFp4MMA = isAFP4 && isBFP4;
    bool requiresFp4Padding =
        nvidia_gpu::TargetFeatures(computeCapability).requiresFp4Padding();

    // On Blackwell, if we use mixed-precision MMA we need to pad the fp4
    // operand
    // https://docs.nvidia.com/cuda/parallel-thread-execution/#tcgen05-packing-formats-mxf8f6f4-smem
    // On Rubin, the fp4 operand must be packed in SMEM if MMA_K = 64 is used.
    // However, MMA_K = 64 with MN-major fp4 is not supported. In this case,
    // the fp4 operand must be padded and MMA_K = 32 must be used.
    // MMA_K = 64 is also not supported when BLOCK_M = 64.
    // An MN-packed fp4 A is packed along M, so its last dim is already K.
    auto blockK = dotOp.getA().getType().getShape().back() *
                  (isAFP4 && dotOp.getLhsKPack() ? 2 : 1);
    auto blockM = dotOp.getA().getType().getShape()[0];
    bool hasMNMajorFp4Operand =
        isFp4MMA && (!dotOp.getLhsKPack() || !dotOp.getRhsKPack());
    // mxf4 does not support MN-major operands, so mxfp4 x mxfp4 falls back to
    // mxf8f6f4 if either operand is not K-packed. The mxf8f6f4 shared-memory
    // packing format requires padding for every fp4 operand, even if the
    // operand is K packed.
    bool isMMAv5Fp4PaddedLhs =
        hasMNMajorFp4Operand ||
        (IsAMixedPrecFp4 && (requiresFp4Padding || blockM == 64 ||
                             blockK == 32 || !dotOp.getLhsKPack()));
    bool isMMAv5Fp4PaddedRhs =
        hasMNMajorFp4Operand ||
        (IsBMixedPrecFp4 &&
         (requiresFp4Padding || blockK == 32 || !dotOp.getRhsKPack()));

    bool k96 = isFp4MMA && !hasMNMajorFp4Operand &&
               nvidia_gpu::getTcgen05InstrK(
                   4, 128, blockK, false,
                   nvidia_gpu::TargetFeatures(computeCapability)
                       .supportsK96Tcgen05MMA()) == 96;
    // For mixed-precision fp4 operands, set allowTranspose = false, to force
    // the packed axis, K, to be contiguous in SMEM
    a = getSharedMemoryMMAOperand(a, rewriter, 0,
                                  /*allowTranspose=*/!isAFP4,
                                  /*isMMAv5Fp4Padded=*/isMMAv5Fp4PaddedLhs,
                                  /*forceTranspose=*/!dotOp.getLhsKPack(),
                                  dotOp, /*pow2AllocSwizzle=*/k96);
    b = getSharedMemoryMMAOperand(b, rewriter, 1,
                                  /*allowTranspose=*/!isBFP4,
                                  /*isMMAv5Fp4Padded=*/isMMAv5Fp4PaddedRhs,
                                  /*forceTranspose=*/!dotOp.getRhsKPack(),
                                  dotOp, /*pow2AllocSwizzle=*/k96);

    MLIRContext *context = dotOp->getContext();
    unsigned m = 128;
    unsigned n = retShapePerCTA[1] >= 256 ? 256 : retShapePerCTA[1];

    // Honor tt.dot_scaled's two_ctas flag. Needs a cluster of at least 2 CTAs;
    // otherwise warn and fall back to 1-CTA so the kernel still compiles.
    // BLOCK_M >= 128 is already guaranteed by the retShapePerCTA bail above.
    bool useTwoCTAs = false;
    if (dotOp.getTwoCtas()) {
      auto mod = dotOp->getParentOfType<ModuleOp>();
      auto clusterDims = triton::gpu::TritonGPUDialect::getClusterDims(mod);
      if (clusterDims[0] < 2) {
        dotOp.emitWarning()
            << "two_ctas=True requires ctas_per_cga=(2,1,1) or larger; "
               "cluster-dim-x is "
            << clusterDims[0] << ". Falling back to 1-CTA scaled MMA.";
      } else if (!getTwoCTADescriptorLoad(dotOp.getB())) {
        dotOp.emitWarning() << "two_ctas=True requires B to be loaded "
                               "through a tensor descriptor. Falling back "
                               "to 1-CTA scaled MMA.";
      } else {
        useTwoCTAs = true;
      }
    }

    auto bitwidth = oldRetType.getElementType().getIntOrFloatBitWidth();
    unsigned colStride = 32 / bitwidth;
    // An NPOT N accumulates in a TMEM block of its pow2 alloc shape.
    Attribute accEncoding = triton::nvidia_gpu::TensorMemoryEncodingAttr::get(
        context, m, getNpotPow2AllocShape(int64_t(n))[0], colStride, cgaLayout,
        useTwoCTAs, triton::nvidia_gpu::TensorMemoryCTAMode::DEFAULT,
        /*fp4Padded=*/false);
    Attribute tensorMemorySpace =
        triton::nvidia_gpu::TensorMemorySpaceAttr::get(context);
    MemDescType accMemDescType =
        MemDescType::get(oldRetType.getShape(), oldRetType.getElementType(),
                         accEncoding, tensorMemorySpace, /*mutableMemory=*/true,
                         getNpotPow2AllocShape(oldRetType.getShape()));
    auto newDistributedEncoding =
        nvidia_gpu::getDefaultLayoutForTmemLdSt(accMemDescType, numWarps);
    auto newAccType = oldRetType.cloneWithEncoding(newDistributedEncoding);
    Value cvtAcc =
        ConvertLayoutOp::create(rewriter, loc, newAccType, dotOp.getOperand(2));
    auto tokType = rewriter.getType<AsyncTokenType>();
    auto acc = triton::nvidia_gpu::TMEMAllocOp::create(
        rewriter, loc, accMemDescType, tokType, cvtAcc);

    RankedTensorType oldScaleAType = dotOp.getAScale().getType();
    RankedTensorType oldScaleBType = dotOp.getBScale().getType();

    auto aScaleBlockRepOrder =
        triton::nvidia_gpu::getTensorMemoryScalesBlockRepOrder(
            dotOp, /*isA=*/true, dotOp.getAElemType(), dotOp.getBElemType(),
            oldScaleAType.getElementType(), oldScaleBType.getElementType());
    auto bScaleBlockRepOrder =
        triton::nvidia_gpu::getTensorMemoryScalesBlockRepOrder(
            dotOp, /*isA=*/false, dotOp.getAElemType(), dotOp.getBElemType(),
            oldScaleAType.getElementType(), oldScaleBType.getElementType());
    Attribute scaleAEncoding =
        triton::nvidia_gpu::TensorMemoryScalesEncodingAttr::get(
            context, cgaLayout, aScaleBlockRepOrder,
            triton::nvidia_gpu::TensorMemoryCTAMode::DEFAULT);
    Attribute scaleBEncoding =
        triton::nvidia_gpu::TensorMemoryScalesEncodingAttr::get(
            context, cgaLayout, bScaleBlockRepOrder,
            triton::nvidia_gpu::TensorMemoryCTAMode::DEFAULT);
    Value scaleA =
        tryCreateTmemCopyCompatibleScaleOperand(dotOp.getAScale(), rewriter);
    if (!scaleA) {
      scaleA =
          createTmemScaleOperand(dotOp.getAScale(), scaleAEncoding,
                                 tensorMemorySpace, numWarps, loc, rewriter);
    }
    Value scaleB =
        tryCreateTmemCopyCompatibleScaleOperand(dotOp.getBScale(), rewriter);
    if (!scaleB) {
      scaleB =
          createTmemScaleOperand(dotOp.getBScale(), scaleBEncoding,
                                 tensorMemorySpace, numWarps, loc, rewriter);
    }

    auto vTrue = arith::ConstantIntOp::create(rewriter, dotOp.getLoc(), 1, 1);
    auto mmaOp = triton::nvidia_gpu::TCGen5MMAScaledOp::create(
        rewriter, loc, tokType, a, b, acc.getResult(), acc.getToken(), scaleA,
        scaleB, dotOp.getAElemType(), dotOp.getBElemType(),
        /*useD=*/vTrue, /*pred=*/vTrue, /*two_ctas=*/useTwoCTAs);
    // Propagate discardable attributes (e.g. tt.autows) from the original dot.
    for (auto attr : dotOp->getDiscardableAttrs())
      mmaOp->setDiscardableAttr(attr.getName(), attr.getValue());

    auto ld = triton::nvidia_gpu::TMEMLoadOp::create(
        rewriter, loc, newAccType, tokType, acc, mmaOp.getToken());
    rewriter.replaceOpWithNewOp<ConvertLayoutOp>(dotOp, oldRetType, ld);
    return success();
  }
};
} // namespace

static Value promoteOperand(OpBuilder &builder, Location loc, Value operand,
                            Type promotedType) {
  Type tensorPromotedType = cast<RankedTensorType>(operand.getType())
                                .cloneWith(std::nullopt, promotedType);
  Type operandElType =
      cast<RankedTensorType>(operand.getType()).getElementType();
  if (type::isFloat8(operandElType)) {
    return FpToFpOp::create(builder, loc, tensorPromotedType, operand,
                            RoundingModeAttr{});
  }
  return arith::ExtFOp::create(builder, loc, tensorPromotedType, operand,
                               arith::FastMathFlagsAttr{});
}

static bool mmav2SupportsFp8Operands(int computeCapability) {
  // promote operands for sm < 89 since fp8 mma is not natively supported
  // although PTX instructions for mma v2 w/ fp8 operands exist for sm90 and
  // sm100, they are emulated as fp16 upcasts + fp16 HMMA in SASS. sm120 has
  // hardware support for fp8 operands w/ mmav2.
  return computeCapability == 89 || computeCapability / 10 == 12;
}

// promote operands of dot op if the existing combination is not natively
// supported.
static void decomposeMixedModeDotOp(ModuleOp mod, int computeCapability) {
  mod.walk([=](DotOp dotOp) -> void {
    auto D = dotOp.getD();
    OpBuilder builder(dotOp);
    Type AElType = dotOp.getA().getType().getElementType();
    Type promoteType;
    NvidiaMmaEncodingAttr mmaLayout =
        dyn_cast<NvidiaMmaEncodingAttr>(D.getType().getEncoding());
    if (mmaLayout) {
      bool isNativeFP8 = llvm::isa<Float8E5M2Type, Float8E4M3FNType>(AElType);
      // promote to f16 unless there's hardware support for fp8 operands
      if (!isNativeFP8 ||
          (isNativeFP8 && (mmav2SupportsFp8Operands(computeCapability) ||
                           mmaLayout.isHopper())))
        return;
      promoteType = builder.getF16Type();
    } else {
      // FMA case.
      Type AElType = dotOp.getA().getType().getElementType();
      Type DElType = D.getType().getElementType();
      if (AElType == DElType)
        return;
      promoteType = DElType;
    }
    Location loc = dotOp.getLoc();
    Value promotedA = promoteOperand(builder, loc, dotOp.getA(), promoteType);
    Value promotedB = promoteOperand(builder, loc, dotOp.getB(), promoteType);
    dotOp.setOperand(0, promotedA);
    dotOp.setOperand(1, promotedB);
  });
}

// Transpose scaled_dot ops that have a scale on lhs.
static void transposeDotOp(DotScaledOp dotOp) {
  // two_ctas means the CTA pair splits M, so it cannot be carried across a
  // transpose that swaps M and N. Drop it, but say so: every other unsupported
  // 2-CTA config warns before falling back, and silently ignoring the flag
  // would leave the user wondering why no cta_group::2 was emitted.
  if (dotOp.getTwoCtas())
    dotOp.emitWarning() << "two_ctas=True is not supported when only the rhs "
                           "is scaled, because the dot is transposed here. "
                           "Falling back to 1-CTA scaled MMA.";
  OpBuilder builder(dotOp);
  Value lhs = dotOp.getA();
  std::array<int, 2> transOrder = {1, 0};
  Value lhsTransposed = TransOp::create(builder, lhs.getLoc(), lhs, transOrder);
  Value rhs = dotOp.getB();
  Value rhsTransposed = TransOp::create(builder, rhs.getLoc(), rhs, transOrder);
  Value c = dotOp.getC();
  Value cTransposed = TransOp::create(builder, c.getLoc(), c, transOrder);
  Value result = DotScaledOp::create(
      builder, dotOp.getLoc(), cTransposed.getType(), rhsTransposed,
      lhsTransposed, cTransposed, dotOp.getBScale(), dotOp.getAScale(),
      dotOp.getBElemType(), dotOp.getAElemType(), dotOp.getFastMath(),
      /*lhs_k_pack=*/dotOp.getRhsKPack(),
      /*rhs_k_pack=*/dotOp.getLhsKPack());
  Operation *transposedResult =
      TransOp::create(builder, result.getLoc(), result, transOrder);
  dotOp.replaceAllUsesWith(transposedResult);
  dotOp.erase();
}

static void transposeDots(ModuleOp m) {
  // TODO: extend to regular dot when it is profitable. For instance when we may
  // want to use rhs from register for mmav3.
  SmallVector<DotScaledOp> toTranspose;
  m.walk([&](DotScaledOp dotOp) -> void {
    if (dotOp.getAScale() == nullptr && dotOp.getBScale() != nullptr)
      toTranspose.push_back(dotOp);
  });
  for (DotScaledOp dotOp : toTranspose) {
    transposeDotOp(dotOp);
  }
}

#define GEN_PASS_DEF_TRITONGPUACCELERATEMATMUL
#include "triton/Dialect/TritonGPU/Transforms/Passes.h.inc"

class TritonGPUAccelerateMatmulPass
    : public impl::TritonGPUAccelerateMatmulBase<
          TritonGPUAccelerateMatmulPass> {
public:
  using impl::TritonGPUAccelerateMatmulBase<
      TritonGPUAccelerateMatmulPass>::TritonGPUAccelerateMatmulBase;

  void runOnOperation() override {
    MLIRContext *context = &getContext();
    ModuleOp m = getOperation();

    auto computeCapability = getNVIDIAComputeCapability(m);
    // We could do this generically if we manage to improve the heuristics
    // reverted in these two PRs https://github.com/triton-lang/triton/pull/5834
    // https://github.com/triton-lang/triton/pull/5837
    transposeDots(m);

    mlir::RewritePatternSet patterns(context);
    constexpr int benefitDefault = 1;
    constexpr int benefitMMAv5 = 10;
    constexpr int benefitSM120 = 10;

    patterns.add<BlockedToMMA>(context, computeCapability, benefitDefault);
    patterns.add<ScaledBlockedToMMA>(context, computeCapability, benefitSM120);
    populateDecomposeScaledBlockedPatterns(patterns, benefitDefault,
                                           /*allowUE5M3Scales=*/true);
    // PTX 13+ requires all tcgen instructions in a kernel to have a consistent
    // CTA mode. TritonGPU modules map to one kernel here, so decide two_ctas
    // once before rewriting any dot.
    bool enableTwoCTAs = canUseTwoCTAsInModule(m, computeCapability);
    patterns.add<BlockedToMMAv5>(context, computeCapability, enableTwoCTAs,
                                 benefitMMAv5);
    patterns.add<ScaledBlockedToMMAv5>(context, computeCapability,
                                       benefitMMAv5);

    // A pattern that rejects an op emits a named error and fails to match,
    // which still lets the greedy driver converge. Fail the pass on any
    // error so the rejected op never reaches downstream passes.
    bool emittedError = false;
    ScopedDiagnosticHandler errorHandler(context, [&](Diagnostic &diag) {
      if (diag.getSeverity() == DiagnosticSeverity::Error)
        emittedError = true;
      return failure();
    });
    if (applyPatternsGreedily(m, std::move(patterns)).failed() || emittedError)
      return signalPassFailure();
    // Now that we have picked the mma type, decompose dot that are not natively
    // supported.
    decomposeMixedModeDotOp(m, computeCapability);
  }
};

namespace {
// B's fast dim before layouts exist: that of the tile B is loaded as (a
// tt.load's AxisInfo order, as Coalesce picks it; row-major otherwise, as a
// descriptor load is), through a tt.trans, unless the dtype forces K-major.
unsigned getNpotDotBFastDim(DotOp dot) {
  Type elemTy = dot.getA().getType().getElementType();
  if (!elemTy.isF16() && !elemTy.isBF16())
    return 0;
  Value src = dot.getB();
  auto trans = src.getDefiningOp<TransOp>();
  if (trans)
    src = trans.getSrc();
  unsigned srcFast = 1;
  if (auto load = src.getDefiningOp<LoadOp>()) {
    ModuleAxisInfoAnalysis axisInfo(dot->getParentOfType<ModuleOp>());
    if (AxisInfo *info = axisInfo.getAxisInfo(load.getPtr()))
      srcFast = getOrderFromContiguity(info->getContiguity())[0];
  }
  if (!trans)
    return srcFast;
  return llvm::find(trans.getOrder(), srcFast) - trans.getOrder().begin();
}

// Why BlockedToMMA can't issue `dot` exactly on wgmma, or std::nullopt. Its
// warps must sit on each dim's power-of-two part, as the mixed-radix layout
// puts them; then exact issues no more atoms per warp than padded.
std::optional<std::string> getMmaUnsupportedReason(DotOp dot, int numWarps,
                                                   int computeCapability,
                                                   int numStages,
                                                   bool useAsyncCopy) {
  ArrayRef<int64_t> shape = dot.getType().getShape();
  RankedTensorType bTy = dot.getB().getType();
  Type elemTy = dot.getA().getType().getElementType();
  unsigned fast = getNpotDotBFastDim(dot);
  auto bMem = getMmaV3BMemType(
      bTy, {fast, 1 - fast},
      CGAEncodingAttr::get1CTALayout(dot.getContext(), bTy.getRank()));
  auto attrs = nvidia_gpu::getMmaOperandSmemAttrs(bMem);
  auto instrShape = getMmaV3InstrShape(shape, elemTy, bTy, attrs, numWarps);
  int64_t k = dot.getA().getType().getShape().back();
  if (!isMmaV3NpotKLegal(k, instrShape[2]))
    return llvm::formatv("NPOT dot is not yet supported on wgmma with K {0}, "
                         "whose power-of-two part {1} is less than k{2}",
                         k, LinearLayout::twoPartOf(static_cast<int32_t>(k)),
                         instrShape[2])
        .str();
  SmallVector<unsigned> warps =
      to_vector(warpsPerTileV3(dot, shape, numWarps, instrShape));
  if (!llvm::isPowerOf2_32(instrShape[1]) &&
      !isMmaV3NpotNLegal(warps, instrShape))
    return llvm::formatv(
               "NPOT wgmma N {0} is not yet supported with {1} warpgroups on N",
               instrShape[1], warps[1])
        .str();
  if (auto reason = getWarpPlacementUnsupportedReason(shape, warps, instrShape))
    return reason;
  // Ask the lowering's descriptor match about the B memdesc BlockedToMMA
  // allocs.
  if (!attrs)
    return llvm::formatv("NPOT wgmma N {0} is not yet supported: B's shared "
                         "layout has no core-matrix form",
                         shape[1])
        .str();
  if (!nvidia_gpu::isMmaBTilingLegal(*attrs, bTy.getElementTypeBitWidth(),
                                     instrShape[1], shape[1]))
    return llvm::formatv("NPOT wgmma N {0} is not yet supported: an n{1} tile "
                         "of B starts inside a swizzle pattern",
                         shape[1], instrShape[1])
        .str();
  // Descriptor loads are checked against the TMA box layout separately.
  if (shape.size() == 2 && fast == 1 &&
      getNvmmaInterleavePanelWidth(
          cast<NVMMASharedEncodingAttr>(bMem.getEncoding()), shape[1]) &&
      !isa_and_nonnull<DescriptorLoadLikeOpInterface>(
          dot.getB().getDefiningOp())) {
    ModuleAxisInfoAnalysis axisInfo(dot->getParentOfType<ModuleOp>());
    if (fitsMmaV3Registers(dot, /*padded=*/true, numWarps, computeCapability,
                           numStages, useAsyncCopy, axisInfo))
      return "NPOT WGMMA INTERLEAVE B pads because the padded tile fits the "
             "register budget";
  }
  return std::nullopt;
}

// Why BlockedToMMA can't issue `dot` exactly on mma.sync, or std::nullopt. Its
// warps must sit on each dim's power-of-two part, and the ldmatrix lowering
// must cut each NPOT operand into pow2 chunks.
std::optional<std::string> getMmaV2UnsupportedReason(DotOp dot, int numWarps,
                                                     int computeCapability) {
  // An operand tile is 8 kWidths of K, with BlockedToMMA's kWidth.
  int64_t k = dot.getA().getType().getShape().back();
  int64_t atomK = 8 * std::max(32 / std::min(computeOrigBitWidth(dot.getA()),
                                             computeOrigBitWidth(dot.getB())),
                               1);
  int64_t kTwoPart = LinearLayout::twoPartOf(static_cast<int32_t>(k));
  if (kTwoPart % atomK != 0)
    return llvm::formatv("NPOT dot is not yet supported on mma.sync with K "
                         "{0}, whose power-of-two part {1} is less than k{2}",
                         k, kTwoPart, atomK)
        .str();
  if (getMmaV2ChainWarps(dot, computeCapability, numWarps))
    return std::nullopt;
  ArrayRef<int64_t> shape = dot.getType().getShape();
  auto instrShape = mmaVersionToInstrShape(
      2, shape, dot.getA().getType().getElementType(), numWarps);
  // The batched picker ignores peers; the rank-two picker can inherit a split.
  DotOpInterface producer = shape.size() == 2
                                ? getMmaV2Producer(dot, getChainedDots(dot))
                                : DotOpInterface(dot);
  auto producerShape =
      to_vector(cast<RankedTensorType>(producer.getD().getType()).getShape());
  if (auto scaled = dyn_cast<DotScaledOp>(producer.getOperation());
      scaled && hasOnlyBScale(scaled))
    std::swap(producerShape[0], producerShape[1]);
  // The slice filter stops at a B-only producer, so use its own preferences
  // for padding. The encoded split can differ: legalization tries all splits.
  auto preferred = warpsPerTileV2(producer, producerShape, numWarps);
  SmallVector<int64_t> padShape;
  for (int64_t s : producerShape)
    padShape.push_back(llvm::PowerOf2Ceil(s));
  SmallVector<unsigned> padWarps = warpsPerTileV2(producer, padShape, numWarps);
  if (preferred != padWarps)
    return llvm::formatv("NPOT dot is not yet supported on mma.sync with warps "
                         "{0}x{1}, where padded places them {2}x{3}",
                         preferred[0], preferred.back(), padWarps[0],
                         padWarps.back())
        .str();
  auto cga = CGAEncodingAttr::get1CTALayout(dot.getContext(), shape.size());
  Type minType = getMmaV2MixedOperandType(dot);
  std::optional<std::string> firstFailure;
  auto legalWarps = pickMmaV2Warps(
      std::move(preferred), numWarps, [&](ArrayRef<unsigned> candidate) {
        auto reason = getMmaV2PlacementReason(dot, shape, candidate, instrShape,
                                              cga, 0, minType);
        if (!firstFailure)
          firstFailure = reason;
        return !reason;
      });
  return legalWarps ? std::nullopt : firstFailure;
}

// Asks the TCGen5MMAOp verifier's rule about the tiles BlockedToMMAv5 issues,
// then the lowering's descriptor match about the B memdesc it allocs. B's order
// isn't known yet: take the stricter MN-major form, which f32 can't take.
std::optional<std::string>
getTcgen05UnsupportedReason(DotOp dot, nvidia_gpu::Tcgen05Kind kind,
                            int numWarps) {
  Type elemTy = dot.getA().getType().getElementType();
  ArrayRef<int64_t> shape = dot.getType().getShape();
  RankedTensorType bTy = dot.getB().getType();
  unsigned fast = elemTy.isF32() ? 0 : 1;
  std::optional<nvidia_gpu::NvmmaSmemAttrs> bAttrs = getMmaV3BSmemAttrs(
      bTy, {fast, 1 - fast},
      CGAEncodingAttr::get1CTALayout(dot.getContext(), bTy.getRank()));
  auto instrShape = mmaVersionToInstrShape(5, shape, elemTy, numWarps);
  unsigned instrN = nvidia_gpu::getTcgen05InstrN(
      kind, /*aInTmem=*/false, bAttrs, dot.getTwoCtas(), instrShape[0],
      instrShape[1], shape[1], bTy.getElementTypeBitWidth());
  if (auto reason = nvidia_gpu::getNpotMMAv5TileUnsupportedReason(
          kind, /*aInTmem=*/false, /*bMNMajor=*/true, dot.getTwoCtas(),
          instrShape[0], instrN, shape, dot.getA().getType().getShape().back(),
          elemTy.getIntOrFloatBitWidth()))
    return reason;
  if (!bAttrs)
    return llvm::formatv("NPOT MMAv5 N {0} is not yet supported: B's shared "
                         "layout has no core-matrix form",
                         shape[1])
        .str();
  return std::nullopt;
}

// The same rule for the tile ScaledBlockedToMMAv5 issues at blockM=128: an FP4
// kind for E2M1 x E2M1, else mxf8f6f4 with B's order not yet known.
std::optional<std::string>
getTcgen05ScaledUnsupportedReason(DotScaledOp dot, int computeCapability,
                                  int numWarps) {
  ArrayRef<int64_t> shape = dot.getType().getShape();
  TypedValue<RankedTensorType> aScale = dot.getAScale();
  bool isAFP4 = dot.getAElemType() == ScaleDotElemType::E2M1;
  bool fp4 = isAFP4 && dot.getBElemType() == ScaleDotElemType::E2M1;
  int64_t k = dot.getA().getType().getShape().back() * (isAFP4 ? 2 : 1);
  // The pattern pads an MN-packed FP4 operand, and UE5M3 (block16 i8) A
  // scales aren't issued exact yet.
  if (!isTcgen05ScaledDot(dot, computeCapability, numWarps) ||
      !dot.getLhsKPack() || !dot.getRhsKPack() ||
      (aScale.getType().getElementType().isInteger(8) &&
       aScale.getType().getShape().back() * 16 == k))
    return std::string("NPOT dot_scaled is not yet supported off tcgen05");
  return nvidia_gpu::getNpotMMAv5TileUnsupportedReason(
      nvidia_gpu::Tcgen05Kind::BlockScaled, /*aInTmem=*/false,
      /*bMNMajor=*/!fp4, dot.getTwoCtas(), 128,
      std::min<int64_t>(shape[1], 256), shape, k, fp4 ? 4 : 8,
      nvidia_gpu::TargetFeatures(computeCapability).supportsK96Tcgen05MMA());
}

NVMMASharedEncodingAttr getDefaultTMALayout(RankedTensorType tile) {
  MLIRContext *ctx = tile.getContext();
  unsigned rank = tile.getRank();
  return NVMMASharedEncodingAttr::get(
      ctx, tile.getShape(), getMatrixOrder(rank, /*rowMajor=*/true),
      CGAEncodingAttr::get1CTALayout(ctx, rank), tile.getElementType(),
      /*fp4Padded=*/false);
}

struct NvidiaNpotTargetLegality : public NpotTargetLegality {
  using NpotTargetLegality::NpotTargetLegality;
  StringRef getTargetPrefix() const override { return "cuda"; }
  std::optional<std::string>
  getDotUnsupportedReason(Operation *op, const LinearLayout &, StringRef target,
                          int numWarps, int, int numStages,
                          bool useAsyncCopy) const override {
    // Exact only where BlockedToMMA picks wgmma or mma.sync alone; f64 takes
    // FMA on some targets.
    auto dot = dyn_cast<DotOp>(op);
    int computeCapability = 0;
    target.split(':').second.getAsInteger(10, computeCapability);
    if (dot && computeCapability >= 80 &&
        !dot.getA().getType().getElementType().isF64()) {
      SmallVector<int> versions =
          getMMAVersionsSupported(computeCapability, dot);
      if (versions == SmallVector<int>{3, 2} && supportMMA(dot, 3, numWarps))
        return getMmaUnsupportedReason(dot, numWarps, computeCapability,
                                       numStages, useAsyncCopy);
      if (versions == SmallVector<int>{3, 2} && !supportMMA(dot, 3, numWarps)) {
        ArrayRef<int64_t> shape = dot.getType().getShape();
        if (shape.size() == 2 && (numWarps % 4 != 0 || shape[0] % 64 != 0))
          return ("NPOT dot is not yet supported on " + target +
                  ": wgmma needs M a multiple of 64 and a multiple of 4 "
                  "warps, got M " +
                  Twine(shape[0]) + " with " + Twine(numWarps) +
                  " warps; exact mma.sync is not admitted on sm90")
              .str();
      }
      if (versions == SmallVector<int>{5, 2})
        if (auto kind = nvidia_gpu::getTcgen05Kind(
                dot.getA().getType().getElementType())) {
          if (supportMMA(dot, 5, numWarps))
            return getTcgen05UnsupportedReason(dot, *kind, numWarps);
          // The tcgen05 shape rule names why the dot cannot take tcgen05.
          ArrayRef<int64_t> shape = dot.getType().getShape();
          if (auto reason = nvidia_gpu::getTcgen05IllegalShapeReason(
                  *kind, /*aInTmem=*/false, /*bMNMajor=*/true, dot.getTwoCtas(),
                  shape[0], std::min<int64_t>(shape[1], 256)))
            return ("NPOT MMAv5 shape " + Twine(shape[0]) + "x" +
                    Twine(shape[1]) + " is unsupported: " + *reason)
                .str();
        }
      if (versions == SmallVector<int>{2} && supportMMA(dot, 2))
        return getMmaV2UnsupportedReason(dot, numWarps, computeCapability);
    }
    auto scaled = dyn_cast<DotScaledOp>(op);
    if (scaled && computeCapability >= 100 && computeCapability < 120)
      return getTcgen05ScaledUnsupportedReason(scaled, computeCapability,
                                               numWarps);
    return ("NPOT dot is not yet supported on " + target).str();
  }
  // Only wgmma has a register model here.
  bool dotExceedsRegisterBudget(Operation *op, bool padded, int numWarps,
                                int numStages, bool useAsyncCopy,
                                ModuleAxisInfoAnalysis &axisInfo,
                                StringRef target) const override {
    auto dot = dyn_cast<DotOp>(op);
    int computeCapability = 0;
    target.split(':').second.getAsInteger(10, computeCapability);
    return dot &&
           getMMAVersionsSupported(computeCapability, dot) ==
               SmallVector<int>{3, 2} &&
           supportMMA(dot, 3, numWarps) &&
           !fitsMmaV3Registers(dot, padded, numWarps, computeCapability,
                               numStages, useAsyncCopy, axisInfo);
  }
  std::optional<std::string>
  getAsyncCopyUnsupportedReason(Operation *, const LinearLayout &,
                                StringRef) const override {
    return std::nullopt;
  }
  // TMA moves the tile through shared memory on the descriptor's layout, the
  // default NVMMA one until OptimizeDescriptorEncoding sets it.
  std::optional<std::string>
  getDescriptorUnsupportedReason(Operation *op, const LinearLayout &,
                                 StringRef) const override {
    auto store = dyn_cast<DescriptorStoreLikeOpInterface>(op);
    auto tile = cast<RankedTensorType>(store ? store.getSrc().getType()
                                             : op->getResult(0).getType());
    // async_tma_gather/scatter take pow2 x offsets.
    if (isa<DescriptorGatherOp, DescriptorScatterOp>(op) &&
        !llvm::isPowerOf2_64(tile.getDimSize(0)))
      return std::string("NPOT TMA gather/scatter rows are not yet supported");
    MLIRContext *ctx = op->getContext();
    Attribute layout =
        cast<DescriptorOpInterface>(op).getDesc().getType().getSharedLayout();
    if (layout)
      layout =
          updateEncodingForShape(op, cast<SharedEncodingTrait>(layout), tile);
    else
      layout = getDefaultTMALayout(tile);
    auto memDesc = MemDescType::get(tile.getShape(), tile.getElementType(),
                                    layout, SharedMemorySpaceAttr::get(ctx),
                                    /*mutableMemory=*/true);
    return nvidia_gpu::getNpotTMAUnsupportedReason(memDesc, TMAMode::Tiled);
  }
};
} // namespace

void registerNpotTargetLegality(DialectRegistry &registry) {
  registry.addExtension(
      +[](MLIRContext *, nvidia_gpu::TritonNvidiaGPUDialect *dialect) {
        dialect->addInterfaces<NvidiaNpotTargetLegality>();
      });
}

} // namespace gpu
} // namespace triton
} // namespace mlir
