#include "Dialect/NVGPU/IR/Dialect.h"
#include "TargetInfo.h"
#include "mlir/Conversion/LLVMCommon/TypeConverter.h"
#include "mlir/Dialect/LLVMIR/NVVMDialect.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/TypeUtilities.h"

#include "TritonNVIDIAGPUToLLVM/AtomicPTXBuilder.h"
#include "TritonNVIDIAGPUToLLVM/PTXAsmFormat.h"

#include "PatternTritonGPUOpToLLVM.h"
#include "Utility.h"
#include "tlx/dialect/include/IR/Dialect.h"
#include "triton/Analysis/AxisInfo.h"
#include "triton/Conversion/TritonGPUToLLVM/Utility.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/Triton/IR/Utility.h"
#include "triton/Dialect/TritonGPU/IR/Attributes.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/LinearLayoutConversions.h"
#include "triton/Dialect/TritonGPU/Transforms/Utility.h"
#include "triton/Dialect/TritonNvidiaGPU/IR/Dialect.h"
#include "triton/Dialect/TritonNvidiaGPU/IR/TMAUtils.h"
#include "triton/Tools/LayoutUtils.h"
#include "llvm/ADT/APInt.h"
#include "llvm/ADT/SmallString.h"

#include <cassert>

using namespace mlir;
using namespace mlir::triton;
namespace tt = mlir::triton;
namespace ttg = mlir::triton::gpu;
namespace ttng = mlir::triton::nvidia_gpu;

using ::mlir::LLVM::delinearize;
using ::mlir::LLVM::getSharedMemoryObjectFromStruct;
using ::mlir::LLVM::linearize;
using ::mlir::triton::gpu::getCGALayout;
using ::mlir::triton::gpu::getUniqueElemsPerThread;
using ::mlir::triton::gpu::NVMMASharedEncodingAttr;

// Toggle this to work around Cooperative Grid Launch ld.acquire optimized path
static constexpr bool disableLDAcquireLowering = false;

namespace {

Value maybeAnd(RewriterBase &rewriter, Location loc, Value a, Value b) {
  auto tb = TritonLLVMOpBuilder(loc, rewriter);
  if (a && b) {
    return tb.and_(a, b);
  }
  return a ? a : b;
}

// Return a predicate that is true only if the current thread holds unique data,
// according to freeVarsMask. The predicate may be null to indicate no
// predication is required.
Value emitRedundantThreadPredicate(
    const llvm::MapVector<StringAttr, int32_t> &freeVarMasks,
    ConversionPatternRewriter &rewriter, Location loc,
    const NVIDIA::TargetInfo &targetInfo, Operation *op) {
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  auto ctx = rewriter.getContext();
  auto kLane = str_attr("lane");
  auto kWarp = str_attr("warp");
  auto kBlock = str_attr("block");

  // Ops inside a single-thread scope execute on the scope's canonical thread:
  // drop lane/warp predication and keep only CTA participation (mirrors
  // ttg::emitMemoryThreadPredicate). Falls through to the cluster-aware body
  // below so physical clusters still predicate CTA-locally.
  llvm::MapVector<StringAttr, int32_t> masks = freeVarMasks;
  if (op && op->getParentOfType<ttg::ThreadScopeOp>()) {
    masks[kLane] = 0;
    masks[kWarp] = 0;
    masks[kBlock] = freeVarMasks.lookup(kBlock) & (ttg::lookupNumCTAs(op) - 1);
    loc = op->getLoc();
  }

  Value zero = b.i32_val(0);
  auto [laneId, warpId] = getLaneAndWarpId(rewriter, loc);

  // On a physical `ctas_per_cga` cluster each CTA is its own program, so the
  // layout's block dimension must index CTA-locally rather than by cluster
  // rank.
  bool isClusteredKernel = op && triton::gpu::isPhysicalCluster(op);

  Value blockId = (masks.lookup(kBlock) == 0 || isClusteredKernel)
                      ? zero
                      : targetInfo.getClusterCTAId(rewriter, loc);

  Value pred;
  auto dimNames = {kLane, kWarp, kBlock};
  auto dimIds = {laneId, warpId, blockId};
  for (auto [dimName, dimId] : llvm::zip(dimNames, dimIds)) {
    int32_t mask = masks.lookup(dimName);
    if (mask != 0) {
      auto dimPred = b.icmp_eq(b.and_(dimId, b.i32_val(mask)), zero);
      pred = maybeAnd(rewriter, loc, pred, dimPred);
    }
  }
  return pred;
}

struct CachePolicy {
  triton::CacheModifier modifier = triton::CacheModifier::NONE;
  triton::EvictionPolicy legacy = triton::EvictionPolicy::NORMAL;
  ttng::CachePolicyAttr detailed;
};

FailureOr<Value> createCachePolicy(CachePolicy cachePolicy,
                                   ConversionPatternRewriter &rewriter,
                                   Location loc, int computeCapability,
                                   Operation *op) {
  // Emit createpolicy.fractional.L2::policy.b64 xx 1.0
  PTXBuilder ptxBuilder;
  const bool hasLegacyL2EvictPolicy =
      cachePolicy.legacy == triton::EvictionPolicy::EVICT_FIRST ||
      cachePolicy.legacy == triton::EvictionPolicy::EVICT_LAST;
  StringRef primary;
  StringRef secondary;
  FloatAttr fraction;
  if (cachePolicy.detailed) {
    auto primaryPriority = cachePolicy.detailed.getL2Primary();
    if (primaryPriority != ttng::CacheEvictionPriority::NONE)
      primary = ttng::stringifyCacheEvictionPriority(primaryPriority);
    auto secondaryPriority = cachePolicy.detailed.getL2Secondary();
    if (secondaryPriority != ttng::CacheEvictionPriority::NONE)
      secondary = ttng::stringifyCacheEvictionPriority(secondaryPriority);
    fraction = cachePolicy.detailed.getL2Fraction();
  }
  const bool hasDetailedL2Policy = !primary.empty();
  Value policyRet;

  const bool hardwareSupport = computeCapability >= 80;
  if (hasDetailedL2Policy && !hardwareSupport) {
    op->emitOpError("fractional L2 cache policy requires compute capability "
                    "80 or newer");
    return failure();
  }

  if ((hasLegacyL2EvictPolicy || hasDetailedL2Policy) && hardwareSupport) {
    if (!hasDetailedL2Policy) {
      primary = cachePolicy.legacy == triton::EvictionPolicy::EVICT_FIRST
                    ? "evict_first"
                    : "evict_last";
    }
    auto &policy = ptxBuilder.create("createpolicy.fractional")
                       ->o("L2::evict_normal", primary == "evict_normal")
                       .o("L2::evict_unchanged", primary == "evict_unchanged")
                       .o("L2::evict_first", primary == "evict_first")
                       .o("L2::evict_last", primary == "evict_last")
                       .o("L2::evict_first", secondary == "evict_first")
                       .b(64);

    const std::string writeConstraint = "=l";
    // prepare asm operands
    auto *dstOpr = ptxBuilder.newOperand(writeConstraint, /*init=*/true);
    SmallString<16> fractionBuffer;
    if (fraction)
      fraction.getValue().toString(fractionBuffer);
    else
      fractionBuffer = "1.0";
    std::string fractionStr = fractionBuffer.str().str();
    // PTX requires a floating-point literal, even for integral fractions.
    if (fractionStr.find_first_of(".eE") == std::string::npos)
      fractionStr += ".0";
    auto *fractionOpr = ptxBuilder.newConstantOperand(fractionStr);
    policy(dstOpr, fractionOpr);

    Type policyRetTy = rewriter.getI64Type();
    policyRet = ptxBuilder.launch(rewriter, loc, policyRetTy,
                                  /*hasSideEffect=*/false);
  }

  return policyRet;
}

StringRef getL1EvictionPriority(CachePolicy cachePolicy) {
  if (cachePolicy.detailed) {
    auto l1 = cachePolicy.detailed.getL1();
    if (l1 != ttng::CacheEvictionPriority::NONE)
      return ttng::stringifyCacheEvictionPriority(l1);
    return {};
  }
  if (cachePolicy.modifier != triton::CacheModifier::NONE)
    return {};
  if (cachePolicy.legacy == triton::EvictionPolicy::EVICT_FIRST)
    return "evict_first";
  if (cachePolicy.legacy == triton::EvictionPolicy::EVICT_LAST)
    return "evict_last";
  return {};
}

FailureOr<CachePolicy> getCachePolicy(Operation *op, Attribute attr) {
  CachePolicy cachePolicy;
  if (!attr)
    return cachePolicy;
  if (auto policy = dyn_cast<ttng::CachePolicyAttr>(attr)) {
    cachePolicy.detailed = policy;
    cachePolicy.modifier = policy.getCacheModifier();
    return cachePolicy;
  }
  if (auto policy = dyn_cast<triton::CachePolicyAttr>(attr)) {
    cachePolicy.modifier = policy.getCacheModifier();
    cachePolicy.legacy = policy.getEvictionPolicy();
    return cachePolicy;
  }
  op->emitOpError("unsupported NVIDIA cache policy attribute ") << attr;
  return failure();
}

LogicalResult verifyDetailedCachePolicySupport(Operation *op,
                                               CachePolicy policy,
                                               int computeCapability,
                                               bool supportsPrefetch = true) {
  const bool hasDetailedL1 =
      policy.detailed &&
      policy.detailed.getL1() != ttng::CacheEvictionPriority::NONE;
  if (hasDetailedL1 && computeCapability < 70)
    return op->emitOpError(
        "L1 eviction priority requires compute capability 70 or newer");
  IntegerAttr l2PrefetchSize =
      policy.detailed ? policy.detailed.getL2PrefetchSize() : IntegerAttr();
  if (!supportsPrefetch && l2PrefetchSize)
    return op->emitOpError("L2 prefetch size is only supported on loads");
  if (l2PrefetchSize && computeCapability < 75)
    return op->emitOpError(
        "L2 prefetch size requires compute capability 75 or newer");
  return success();
}

// Contains some helper functions for both Load and Store conversions.
struct LoadStoreConversionBase {
  explicit LoadStoreConversionBase(const NVIDIA::TargetInfo &targetInfo,
                                   ModuleAxisInfoAnalysis &axisAnalysisPass)
      : targetInfo(targetInfo), axisAnalysisPass(axisAnalysisPass) {}

  unsigned getContiguity(Value ptr) const {
    return axisAnalysisPass.getContiguity(ptr);
  }

  unsigned getVectorSize(Value ptr) const {
    auto tensorTy = dyn_cast<RankedTensorType>(ptr.getType());
    if (!tensorTy)
      return 1;
    auto contiguity = getContiguity(ptr);
    auto pointeeBitWidth = triton::getPointeeBitWidth(tensorTy);
    LDBG("getVectorSize contiguity = " << contiguity << " pointeeBitWidth = "
                                       << pointeeBitWidth);
    // Blackwell (sm_100+) with PTX 8.8+ supports 256-bit global load/store.
    unsigned maxVecBits = 128;
    if (targetInfo.getComputeCapability() >= 100 &&
        targetInfo.getPtxVersion() >= 88) {
      maxVecBits = 256;
    }
    return std::min<unsigned>(maxVecBits / pointeeBitWidth, contiguity);
  }

  unsigned getMaskAlignment(Value mask) const {
    return axisAnalysisPass.getMaskAlignment(mask);
  }

  unsigned getScalarizedContiguousRun(Value ptr) const {
    auto type = dyn_cast<RankedTensorType>(ptr.getType());
    if (!type)
      return 1;

    AxisInfo *ptrInfo = axisAnalysisPass.getAxisInfo(ptr);
    if (!ptrInfo)
      return 1;

    unsigned dim = ttg::getOrder(type)[0];
    // Scalar accesses need a consecutive element stride, not vector alignment.
    return std::min<int64_t>(ptrInfo->getContiguity(dim),
                             ttg::getContigPerThread(type)[dim]);
  }

protected:
  const NVIDIA::TargetInfo &targetInfo;
  ModuleAxisInfoAnalysis &axisAnalysisPass;
};

struct LoadOpConversion : public ConvertOpToLLVMPattern<triton::LoadOp>,
                          public LoadStoreConversionBase {
  LoadOpConversion(LLVMTypeConverter &converter,
                   const NVIDIA::TargetInfo &targetInfo, int computeCapability,
                   ModuleAxisInfoAnalysis &axisAnalysisPass,
                   PatternBenefit benefit)
      : ConvertOpToLLVMPattern<triton::LoadOp>(converter, benefit),
        computeCapability(computeCapability),
        LoadStoreConversionBase(targetInfo, axisAnalysisPass) {}

  LogicalResult lowerWithLLVM(triton::LoadOp op, ArrayRef<Value> ptrElems,
                              Type valueElemTy, unsigned vec,
                              ConversionPatternRewriter &rewriter) const {
    auto loc = op.getLoc();
    auto ctx = getContext();
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    unsigned valueElemNBits = valueElemTy.getIntOrFloatBitWidth();
    unsigned alignment = valueElemNBits * vec / 8;
    // Unpack two-byte loads with shifts to avoid redundant byte permutes.
    bool packedBytes = valueElemNBits == 8 && vec == 2;
    Type loadTy = vec == 1 ? valueElemTy : vec_ty(valueElemTy, vec);
    if (packedBytes)
      loadTy = i16_ty;
    SmallVector<Value> loadedVals;
    for (size_t vecStart = 0; vecStart < ptrElems.size(); vecStart += vec) {
      Value globalPtr = ptrElems[vecStart];
      if (cast<LLVM::LLVMPointerType>(globalPtr.getType()).getAddressSpace() !=
          1)
        globalPtr = b.addrspacecast(ptr_ty(ctx, 1), globalPtr);
      Value loaded = b.load(loadTy, globalPtr, alignment, op.getIsVolatile());
      if (packedBytes) {
        loadedVals.push_back(b.trunc(i8_ty, loaded));
        loadedVals.push_back(b.trunc(i8_ty, b.lshr(loaded, b.i16_val(8))));
      } else {
        auto values = unpackLLVector(loc, loaded, rewriter);
        loadedVals.append(values.begin(), values.end());
      }
    }
    Value resultStruct = packUniqueTensorElements(
        loc, getTypeConverter(), loadedVals, rewriter, op.getType());
    rewriter.replaceOp(op, {resultStruct});
    return success();
  }

  LogicalResult
  matchAndRewrite(triton::LoadOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto cachePolicy = getCachePolicy(op, op.getCachePolicyAttr());
    if (failed(cachePolicy))
      return failure();
    if (failed(verifyDetailedCachePolicySupport(op, *cachePolicy,
                                                computeCapability)))
      return failure();
    auto loc = op->getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    auto typeConverter = getTypeConverter();

    // original values
    Value ptr = op.getPtr();
    Value mask = op.getMask();
    Value other = op.getOther();
    LDBG("Lower LoadOp for " << ptr);

    // adaptor values
    Value llPtr = adaptor.getPtr();
    Value llMask = adaptor.getMask();
    Value llOther = adaptor.getOther();

    // Determine the vectorization size
    Type elemTy = getElementTypeOrSelf(op.getType());
    Type valueElemTy = typeConverter->convertType(elemTy);
    unsigned vec = getVectorSize(ptr);
    unsigned numElems = getUniqueElemsPerThread(ptr.getType());
    unsigned vecOrig = vec;
    if (llMask) {
      LLVM_DEBUG(DBGS() << "vec = " << vec
                        << " mask_alignment = " << getMaskAlignment(mask));
      vec = std::min<size_t>(vec, getMaskAlignment(mask));
      LLVM_DEBUG(llvm::dbgs() << " vec = " << vec << '\n');
    }
    assert(vec <= numElems);

    if (vec == 1 && numElems > 1) {
      int maskValue = !llMask ? -1 : getMaskAlignment(mask);
      op->emitRemark() << "Warning: vectorization fails vec = " << vec
                       << " origin vec = " << vecOrig
                       << " numElems = " << numElems << " mask is " << maskValue
                       << "\n";
    }
    // Get the LLVM values for pointers
    auto ptrElems = unpackUniqueTensorElements(loc, llPtr, rewriter);
    assert(ptrElems.size() == numElems);

    // Get the LLVM values for mask
    SmallVector<Value> maskElems;
    if (llMask) {
      maskElems = unpackUniqueTensorElements(loc, llMask, rewriter);
      assert(maskElems.size() == numElems);
    }

    // Get the LLVM values for `other`
    std::optional<APInt> otherConstInt;
    SmallVector<Value> otherElems;
    if (other) {
      // Use immediates for proven integer constants.
      // Tying them can add a dependency on a materialized constant register.
      // Check the original type because FP8 can lower to i8.
      if (isa<IntegerType>(elemTy))
        if (auto *otherInfo = axisAnalysisPass.getAxisInfo(other))
          otherConstInt = otherInfo->getConstantValue();
      otherElems = unpackUniqueTensorElements(loc, llOther, rewriter);
    }

    // vectorized iteration through all the pointer/mask/other elements
    const int valueElemNBits =
        std::max(8u, valueElemTy.getIntOrFloatBitWidth());
    const int numVecs = numElems / vec;

    const size_t scalarizedContiguousRun =
        llMask && vec == 1 ? getScalarizedContiguousRun(ptr) : 1;

    LDBG("LoadOp numElems = " << numElems << " vec = " << vec
                              << " valueElemNBits = " << valueElemNBits << " "
                              << op.getType());
    SmallVector<Value> loadedVals;
    // The L2 cache policy register is loop-invariant; create it once instead of
    // re-emitting an identical createpolicy per vectorized load.
    FailureOr<Value> l2Policy =
        createCachePolicy(*cachePolicy, rewriter, loc, computeCapability, op);
    if (failed(l2Policy))
      return failure();
    Value l2PolicyReg = *l2Policy;
    StringRef l1Policy = getL1EvictionPriority(*cachePolicy);
    auto l2PrefetchSizeAttr = cachePolicy->detailed
                                  ? cachePolicy->detailed.getL2PrefetchSize()
                                  : IntegerAttr();
    int64_t l2PrefetchSize =
        l2PrefetchSizeAttr ? l2PrefetchSizeAttr.getInt() : 0;
    // Keep legacy scalar loads to avoid a ptxas 13.4.59 constant-propagation
    // miscompile in FP8 reductions.
    if (isa<RankedTensorType>(op.getType()) &&
        (cachePolicy->modifier == CacheModifier::NONE ||
         cachePolicy->modifier == CacheModifier::CA) &&
        !llMask && l1Policy.empty() && !l2PolicyReg && !l2PrefetchSize &&
        valueElemTy.getIntOrFloatBitWidth() >= 8)
      return lowerWithLLVM(op, ptrElems, valueElemTy, vec, rewriter);

    for (size_t vecStart = 0; vecStart < numElems; vecStart += vec) {
      // TODO: optimization when ptr is GEP with constant offset
      const size_t runStart = vecStart - vecStart % scalarizedContiguousRun;
      const size_t in_off = (vecStart - runStart) * valueElemNBits / 8;

      const size_t maxWordWidth = std::max<size_t>(32, valueElemNBits);
      const size_t totalWidth = valueElemNBits * vec;
      const size_t width = std::min(totalWidth, maxWordWidth);
      const size_t nWords = std::max<size_t>(1, totalWidth / width);
      const size_t wordNElems = width / valueElemNBits;
      const size_t movWidth = width < 16 ? 16 : width;
      assert(movWidth <= 64 && "load words must be at most 64 bits");
      assert(wordNElems * nWords * numVecs == numElems);

      Type unpackedTy = wordNElems == 1
                            ? valueElemTy
                            : LLVM::getVectorType(valueElemTy, wordNElems);
      // Preserve floating-point types across the inline assembly boundary,
      // including packed FP16/BF16 pairs. Returning integer bits introduces
      // bitcasts that can turn floating-point zero comparisons into integer
      // masks and comparisons in InstCombine.
      // B32 also supports v2i16 and v4i8 (including lowered FP8). B16 does not
      // support v2i8, so keep using a scalar i16 for two-byte words.
      bool nativePackedInteger = width == 32 && (valueElemTy.isInteger(16) ||
                                                 valueElemTy.isInteger(8));
      Type wordTy = isa<FloatType>(valueElemTy) || nativePackedInteger
                        ? unpackedTy
                        : IntegerType::get(getContext(), width);

      Value pred = mask ? maskElems[vecStart] : Value{};

      PTXBuilder ptxBuilder;

      const std::string readConstraint =
          (width == 64) ? "l" : ((width == 32) ? "r" : "c");
      const std::string writeConstraint =
          (width == 64) ? "=l" : ((width == 32) ? "=r" : "=c");

      // prepare asm operands
      auto *dstsOpr = ptxBuilder.newListOperand();
      // If there is a `other` value, use it to init.
      bool init = other == nullptr;
      for (size_t wordIdx = 0; wordIdx < nWords; ++wordIdx) {
        auto *opr = ptxBuilder.newOperand(writeConstraint,
                                          init); // =r operations
        dstsOpr->listAppend(opr);
      }

      if (other) {
        for (size_t ii = 0; ii < nWords; ++ii) {
          PTXInstr::Operand *opr{};
          if (otherConstInt) {
            // Pack the declared element bits into their physical slots.
            APInt bits = otherConstInt->zextOrTrunc(valueElemNBits);
            APInt packed = APInt::getSplat(movWidth, bits);
            opr = ptxBuilder.newConstantOperand(
                packed.zextOrTrunc(64).getSExtValue());
          } else {
            auto elems = ArrayRef<Value>(otherElems)
                             .slice(vecStart + ii * wordNElems, wordNElems);
            Value v = wordNElems == 1 ? elems.front()
                                      : packLLVector(loc, elems, rewriter);
            if (v.getType() != wordTy)
              v = b.bitcast(v, wordTy);
            auto tensorType = dyn_cast<RankedTensorType>(op.getType());
            if (tensorType &&
                ((valueElemNBits == 16 && nWords > 1) ||
                 (valueElemNBits == 8 && width == 32 && nWords == 1 &&
                  vec == 4 && tensorType.getRank() == 1 &&
                  isa<FloatType>(tensorType.getElementType())))) {
              // Match each fallback to its destination instead of moving it.
              // Match the packed FP8 fallback to its 32-bit destination.
              ptxBuilder.newOperand(v,
                                    std::to_string(dstsOpr->listGet(ii)->idx));
              continue;
            }
            opr = ptxBuilder.newOperand(v, readConstraint);
          }

          // PTX doesn't support mov.u8, so we need to use mov.u16
          PTXInstr &mov =
              ptxBuilder.create("mov")->o("u" + std::to_string(movWidth));
          mov(dstsOpr->listGet(ii), opr);
        }
      }

      auto *addrOpr =
          ptxBuilder.newAddrOperand(ptrElems[runStart], "l", in_off);

      // Define the instruction opcode
      auto &ld =
          ptxBuilder.create("ld")
              ->o("volatile", op.getIsVolatile())
              .global()
              .o("ca", cachePolicy->modifier == triton::CacheModifier::CA)
              .o("cg", cachePolicy->modifier == triton::CacheModifier::CG)
              .o("cs", cachePolicy->modifier == triton::CacheModifier::CS)
              .o("cv", cachePolicy->modifier == triton::CacheModifier::CV)
              .o("L1::evict_normal", l1Policy == "evict_normal")
              .o("L1::evict_unchanged", l1Policy == "evict_unchanged")
              .o("L1::evict_first", l1Policy == "evict_first")
              .o("L1::evict_last", l1Policy == "evict_last")
              .o("L1::no_allocate", l1Policy == "no_allocate")
              .o("L2::64B", l2PrefetchSize == 64)
              .o("L2::128B", l2PrefetchSize == 128)
              .o("L2::256B", l2PrefetchSize == 256)
              .o("L2::cache_hint", l2PolicyReg != Value())
              .v(nWords)
              .b(width);

      PTXBuilder::Operand *evictOpr = nullptr;
      if (l2PolicyReg)
        evictOpr = ptxBuilder.newOperand(l2PolicyReg, "l");

      if (!evictOpr)
        ld(dstsOpr, addrOpr).maybePredicate(pred, "b");
      else
        ld(dstsOpr, addrOpr, evictOpr).maybePredicate(pred, "b");

      // Create inline ASM signature
      SmallVector<Type> retTys(nWords, wordTy);
      Type retTy = retTys.size() > 1
                       ? LLVM::LLVMStructType::getLiteral(getContext(), retTys)
                       : retTys[0];

      Value ret = ptxBuilder.launch(rewriter, loc, retTy);

      // Extract and store return values
      for (unsigned int ii = 0; ii < nWords; ++ii) {
        Value curr;
        if (isa<LLVM::LLVMStructType>(retTy)) {
          curr = b.extract_val(wordTy, ret, ii);
        } else {
          curr = ret;
        }
        if (curr.getType() != unpackedTy)
          curr = b.bitcast(curr, unpackedTy);
        llvm::append_range(loadedVals, unpackLLVector(loc, curr, rewriter));
      }
    } // end vec

    Value resultStruct = packUniqueTensorElements(
        loc, typeConverter, loadedVals, rewriter, op.getType());
    rewriter.replaceOp(op, {resultStruct});
    return success();
  }

  int computeCapability;
};

struct StoreOpConversion : public ConvertOpToLLVMPattern<triton::StoreOp>,
                           public LoadStoreConversionBase {
  StoreOpConversion(LLVMTypeConverter &converter,
                    const NVIDIA::TargetInfo &targetInfo, int computeCapability,
                    ModuleAxisInfoAnalysis &axisAnalysisPass,
                    PatternBenefit benefit)
      : ConvertOpToLLVMPattern<triton::StoreOp>(converter, benefit),
        computeCapability(computeCapability),
        LoadStoreConversionBase(targetInfo, axisAnalysisPass) {}

  LogicalResult lowerWithLLVM(triton::StoreOp op, ArrayRef<Value> ptrElems,
                              ArrayRef<Value> valueElems, Type valueElemTy,
                              unsigned vec,
                              ConversionPatternRewriter &rewriter) const {
    auto loc = op.getLoc();
    auto ctx = getContext();
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    unsigned valueElemNBits =
        std::max(1u, valueElemTy.getIntOrFloatBitWidth() / 8) * 8;
    unsigned alignment = valueElemNBits * vec / 8;
    for (size_t vecStart = 0; vecStart < ptrElems.size(); vecStart += vec) {
      Value globalPtr = ptrElems[vecStart];
      if (cast<LLVM::LLVMPointerType>(globalPtr.getType()).getAddressSpace() !=
          1)
        globalPtr = b.addrspacecast(ptr_ty(ctx, 1), globalPtr);
      Value stored =
          vec == 1
              ? valueElems[vecStart]
              : packLLVector(loc, valueElems.slice(vecStart, vec), rewriter);
      if (valueElemNBits == 8 && vec == 2)
        stored = b.bitcast(stored, i16_ty);
      b.store(stored, globalPtr, alignment);
    }
    rewriter.eraseOp(op);
    return success();
  }

  LogicalResult
  matchAndRewrite(triton::StoreOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto cachePolicy = getCachePolicy(op, op.getCachePolicyAttr());
    if (failed(cachePolicy))
      return failure();
    if (failed(verifyDetailedCachePolicySupport(op, *cachePolicy,
                                                computeCapability,
                                                /*supportsPrefetch=*/false)))
      return failure();
    Value ptr = op.getPtr();
    Value value = op.getValue();

    Value llPtr = adaptor.getPtr();
    Value llMask = adaptor.getMask();
    Value llValue = adaptor.getValue();

    auto loc = op->getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    MLIRContext *ctx = rewriter.getContext();

    auto valueTy = value.getType();
    Type valueElemTy =
        typeConverter->convertType(getElementTypeOrSelf(valueTy));

    unsigned vec = getVectorSize(ptr);
    unsigned elemsPerThread = getUniqueElemsPerThread(ptr.getType());

    auto ptrElems = unpackUniqueTensorElements(loc, llPtr, rewriter);
    auto valueElems = unpackUniqueTensorElements(loc, llValue, rewriter);
    assert(ptrElems.size() == valueElems.size());

    // Determine the vectorization size
    unsigned vecOrig = vec;
    SmallVector<Value> maskElems;
    if (llMask) {
      Value mask = op.getMask();
      maskElems = unpackUniqueTensorElements(loc, llMask, rewriter);
      assert(valueElems.size() == maskElems.size());

      unsigned maskAlign = getMaskAlignment(mask);
      vec = std::min(vec, maskAlign);
    }
    assert(vec <= elemsPerThread);

    if (vec == 1 && elemsPerThread > 1) {
      int mask = !llMask ? -1 : getMaskAlignment(op.getMask());
      op->emitRemark() << "Warning: vectorization fails vec = " << vec
                       << " origin vec = " << vecOrig
                       << " elemsPerThread = " << elemsPerThread << " mask is "
                       << mask << "\n";
    }

    const size_t dtsize =
        std::max<int>(1, valueElemTy.getIntOrFloatBitWidth() / 8);
    const size_t valueElemNBits = dtsize * 8;

    const size_t scalarizedContiguousRun =
        llMask && vec == 1 ? getScalarizedContiguousRun(ptr) : 1;

    auto freeVarMasks = getFreeVariableMasks(ptr.getType());
    if (op.getIgnoreCta())
      freeVarMasks[str_attr("block")] = 0;
    Value threadPred = emitRedundantThreadPredicate(freeVarMasks, rewriter, loc,
                                                    targetInfo, op);
    const int numVecs = elemsPerThread / vec;
    // The L2 cache policy register is loop-invariant; create it once instead of
    // re-emitting an identical createpolicy per vectorized store.
    FailureOr<Value> l2Policy =
        createCachePolicy(*cachePolicy, rewriter, loc, computeCapability, op);
    if (failed(l2Policy))
      return failure();
    Value l2PolicyReg = *l2Policy;
    StringRef l1Policy = getL1EvictionPriority(*cachePolicy);
    if ((cachePolicy->modifier == CacheModifier::NONE ||
         cachePolicy->modifier == CacheModifier::WB) &&
        !llMask && !threadPred && l1Policy.empty() && !l2PolicyReg &&
        valueElemTy.getIntOrFloatBitWidth() >= 8)
      return lowerWithLLVM(op, ptrElems, valueElems, valueElemTy, vec,
                           rewriter);

    for (size_t vecStart = 0; vecStart < elemsPerThread; vecStart += vec) {
      // TODO: optimization when ptr is AddPtr with constant offset
      const size_t runStart = vecStart - vecStart % scalarizedContiguousRun;
      const size_t in_off = (vecStart - runStart) * valueElemNBits / 8;

      const size_t maxWordWidth = std::max<size_t>(32, valueElemNBits);
      const size_t totalWidth = valueElemNBits * vec;
      const size_t width = std::min(totalWidth, maxWordWidth);
      const size_t nWords = std::max<size_t>(1, totalWidth / width);
      const size_t wordNElems = width / valueElemNBits;
      assert(wordNElems * nWords * numVecs == elemsPerThread);

      Value pred = threadPred;
      if (llMask)
        pred = ttg::maybeAnd(rewriter, loc, pred, maskElems[vecStart]);

      Type valArgTy = IntegerType::get(ctx, width);
      auto wordTy = vec_ty(valueElemTy, wordNElems);

      SmallVector<std::pair<Value, std::string>> asmArgs;
      for (size_t wordIdx = 0; wordIdx < nWords; ++wordIdx) {
        // llWord is a width-len composition
        Value llWord = b.undef(wordTy);
        // Insert each value element to the composition
        for (size_t elemIdx = 0; elemIdx < wordNElems; ++elemIdx) {
          const size_t elemOffset = vecStart + wordIdx * wordNElems + elemIdx;
          assert(elemOffset < valueElems.size());
          Value elem = valueElems[elemOffset];
          if (elem.getType().isInteger(1))
            elem = b.sext(i8_ty, elem);
          elem = b.bitcast(elem, valueElemTy);

          llWord = b.insert_element(wordTy, llWord, elem, b.i32_val(elemIdx));
        }
        llWord = b.bitcast(llWord, valArgTy);
        std::string constraint =
            (width == 64) ? "l" : ((width == 32) ? "r" : "c");
        asmArgs.emplace_back(llWord, constraint);
      }

      // Prepare the PTX inline asm.
      PTXBuilder ptxBuilder;
      auto *asmArgList = ptxBuilder.newListOperand(asmArgs);

      auto *asmAddr =
          ptxBuilder.newAddrOperand(ptrElems[runStart], "l", in_off);

      auto &ptxStoreInstr =
          ptxBuilder.create("st")
              ->global()
              .o("wb", cachePolicy->modifier == triton::CacheModifier::WB)
              .o("cg", cachePolicy->modifier == triton::CacheModifier::CG)
              .o("cs", cachePolicy->modifier == triton::CacheModifier::CS)
              .o("wt", cachePolicy->modifier == triton::CacheModifier::WT)
              .o("L1::evict_normal", l1Policy == "evict_normal")
              .o("L1::evict_unchanged", l1Policy == "evict_unchanged")
              .o("L1::evict_first", l1Policy == "evict_first")
              .o("L1::evict_last", l1Policy == "evict_last")
              .o("L1::no_allocate", l1Policy == "no_allocate")
              .o("L2::cache_hint", l2PolicyReg != Value())
              .v(nWords)
              .b(width);

      PTXBuilder::Operand *evictOpr = nullptr;
      if (l2PolicyReg)
        evictOpr = ptxBuilder.newOperand(l2PolicyReg, "l");

      if (!evictOpr)
        ptxStoreInstr(asmAddr, asmArgList).maybePredicate(pred, "b");
      else
        ptxStoreInstr(asmAddr, asmArgList, evictOpr).maybePredicate(pred, "b");

      auto asmReturnTy = void_ty(ctx);
      ptxBuilder.launch(rewriter, loc, asmReturnTy);
    }
    rewriter.eraseOp(op);
    return success();
  }

  int computeCapability;
};

struct AtomicCASOpConversion
    : public ConvertOpToLLVMPattern<triton::AtomicCASOp>,
      public LoadStoreConversionBase {
  AtomicCASOpConversion(LLVMTypeConverter &converter,
                        const NVIDIA::TargetInfo &targetInfo,
                        ModuleAxisInfoAnalysis &axisAnalysisPass,
                        PatternBenefit benefit)
      : ConvertOpToLLVMPattern<triton::AtomicCASOp>(converter, benefit),
        LoadStoreConversionBase(targetInfo, axisAnalysisPass) {}

  LogicalResult
  matchAndRewrite(triton::AtomicCASOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = op.getLoc();
    insertAtomicOrderingBarriers(op, op.getSem(), op.getScope(), rewriter,
                                 targetInfo);
    Value llPtr = adaptor.getPtr();
    Value llCmp = adaptor.getCmp();
    Value llVal = adaptor.getVal();

    auto ptrElements = unpackUniqueTensorElements(loc, llPtr, rewriter);
    auto cmpElements = unpackUniqueTensorElements(loc, llCmp, rewriter);
    auto valElements = unpackUniqueTensorElements(loc, llVal, rewriter);

    Type valueElemTy = valElements.front().getType();
    auto elemsPerThread = getUniqueElemsPerThread(op.getVal().getType());
    auto freeVarMasks = getFreeVariableMasks(op.getPtr().getType());
    Value threadPred = emitRedundantThreadPredicate(freeVarMasks, rewriter, loc,
                                                    targetInfo, op);

    SmallVector<Value> resultVals(elemsPerThread);

    for (size_t i = 0; i < elemsPerThread; i += 1) {
      Value casVal = valElements[i];
      Value casCmp = cmpElements[i];
      Value casPtr = ptrElements[i];
      Value old = NVIDIA::emitAtomicCAS(rewriter, loc, valueElemTy, casPtr,
                                        casCmp, casVal, op.getSem(),
                                        op.getScope(), threadPred, targetInfo);

      resultVals[i] = old;
    }

    finalizeAtomicResults(op, rewriter, resultVals, threadPred, targetInfo,
                          getTypeConverter());
    return success();
  }
};

struct AtomicRMWOpConversion
    : public ConvertOpToLLVMPattern<triton::AtomicRMWOp>,
      public LoadStoreConversionBase {
  AtomicRMWOpConversion(LLVMTypeConverter &converter,
                        const NVIDIA::TargetInfo &targetInfo,
                        ModuleAxisInfoAnalysis &axisAnalysisPass,
                        PatternBenefit benefit)
      : ConvertOpToLLVMPattern<triton::AtomicRMWOp>(converter, benefit),
        LoadStoreConversionBase(targetInfo, axisAnalysisPass) {}

  bool supportsVectorized(RMWOp opType, Type elementType) const {
    // vectorized atomics are only supported on hopper,
    // and only for specific atomic ops (add, min, max).
    // Note that "packed types" like f16x2 are supported sm60+.
    if (!targetInfo.supportVectorizedAtomics()) {
      return false;
    }

    return opType == RMWOp::FADD &&
           (elementType.isF16() || elementType.isBF16() || elementType.isF32());
  }

  bool isPromotableToNVPTXLD(triton::AtomicRMWOp op) const {
    if (disableLDAcquireLowering)
      return false;

    Type valueTy =
        getTypeConverter()->convertType(getElementTypeOrSelf(op.getType()));

    if (!valueTy.isIntOrFloat())
      return false;
    if (op.getSem() != triton::MemSemantic::ACQUIRE &&
        op.getSem() != triton::MemSemantic::RELAXED)
      return false;
    if (op.getScope() != triton::MemSyncScope::CTA &&
        op.getScope() != triton::MemSyncScope::GPU &&
        op.getScope() != triton::MemSyncScope::SYSTEM)
      return false;

    if (op.getAtomicRmwOp() != RMWOp::ADD && op.getAtomicRmwOp() != RMWOp::FADD)
      return false;
    if (isa<RankedTensorType>(op.getType()))
      return false;
    if (!op.getVal().getDefiningOp())
      return false;
    if (!isa<arith::ConstantOp>(op.getVal().getDefiningOp()))
      return false;

    auto constOp = cast<arith::ConstantOp>(op.getVal().getDefiningOp());
    if (!isa<FloatAttr>(constOp.getValueAttr()) &&
        !isa<IntegerAttr>(constOp.getValueAttr()))
      return false;

    if (auto attr = dyn_cast_or_null<FloatAttr>(constOp.getValueAttr()))
      if (!attr.getValue().isZero())
        return false;

    if (auto attr = dyn_cast_or_null<IntegerAttr>(constOp.getValueAttr()))
      if (!attr.getValue().isZero())
        return false;

    return true;
  }

public:
  LogicalResult
  matchAndRewrite(triton::AtomicRMWOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = op.getLoc();
    insertAtomicOrderingBarriers(op, op.getSem(), op.getScope(), rewriter,
                                 targetInfo);
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    MLIRContext *ctx = rewriter.getContext();

    auto atomicRmwAttr = op.getAtomicRmwOp();
    const bool useRed = op.getResult().use_empty() &&
                        atomicRmwAttr != RMWOp::XCHG &&
                        (op.getSem() == MemSemantic::RELAXED ||
                         op.getSem() == MemSemantic::RELEASE);

    Value val = op.getVal();
    Value ptr = op.getPtr();

    Value llPtr = adaptor.getPtr();
    Value llVal = adaptor.getVal();
    Value llMask = adaptor.getMask();

    auto valElements = unpackUniqueTensorElements(loc, llVal, rewriter);
    auto ptrElements = unpackUniqueTensorElements(loc, llPtr, rewriter);
    SmallVector<Value> maskElements;
    if (llMask)
      maskElements = unpackUniqueTensorElements(loc, llMask, rewriter);

    auto valueTy = op.getType();
    auto tensorTy = dyn_cast<RankedTensorType>(valueTy);
    Type valueElemTy =
        tensorTy ? getTypeConverter()->convertType(tensorTy.getElementType())
                 : valueTy;
    const size_t valueElemNBits = valueElemTy.getIntOrFloatBitWidth();
    auto elemsPerThread = getUniqueElemsPerThread(val.getType());
    // packed: e.g. packed=2 for f16x2
    // vec: e.g. .v2, .v4, .v8 version of atom instruction.
    unsigned vec, vecOrig;
    int numElems, packed;
    if (tensorTy) {
      // Atomics support at most 128 bits, including on Blackwell.
      vec = std::min<unsigned>(getVectorSize(ptr), 128 / valueElemNBits);
      if (llMask) {
        vec = std::min<unsigned>(vec, getMaskAlignment(op.getMask()));
      }
      assert(vec <= elemsPerThread);
      vecOrig = vec;
      packed = 1;
      auto valTy = cast<RankedTensorType>(val.getType());
      if (!supportsVectorized(atomicRmwAttr, valTy.getElementType())) {
        packed =
            std::min<unsigned>(vecOrig, valTy.getElementType().isF16() ? 2 : 1);
        vec = 1;
      }
      numElems = tensorTy.getNumElements();
    } else {
      // scalar
      vec = 1;
      vecOrig = 1;
      numElems = 1;
      packed = 1;
    }
    assert((packed == 1 || vec == 1) && "packed or vec must be 1");

    if (vec * packed == 1 && numElems > 1)
      op->emitRemark() << "Warning: vectorization fails vec = " << vec
                       << " packed = " << packed << " origin vec = " << vecOrig
                       << " numElems = " << numElems;

    auto freeVarMasks = getFreeVariableMasks(ptr.getType());
    Value threadPred = emitRedundantThreadPredicate(freeVarMasks, rewriter, loc,
                                                    targetInfo, op);
    Value resultPred = threadPred;

    auto packedTy = vec_ty(valueElemTy, packed);
    SmallVector<Value> resultVals(elemsPerThread);

    // Lower AtomicRMWOp to a ld.acquire if possible
    std::unordered_map<triton::MemSyncScope, triton::nvgpu::MemSyncScope>
        ScopeMap = {
            {triton::MemSyncScope::CTA, triton::nvgpu::MemSyncScope::CTA},
            {triton::MemSyncScope::GPU, triton::nvgpu::MemSyncScope::GPU},
            {triton::MemSyncScope::SYSTEM,
             triton::nvgpu::MemSyncScope::SYSTEM}};
    const bool doPTXLDPromotion = !useRed && isPromotableToNVPTXLD(op) &&
                                  vec == 1 && packed == 1 &&
                                  ScopeMap.contains(op.getScope());

    for (size_t i = 0; i < elemsPerThread; i += vec * packed) {
      Value rmwPtr = ptrElements[i];
      Value pred =
          llMask ? ttg::maybeAnd(rewriter, loc, threadPred, maskElements[i])
                 : threadPred;

      if (doPTXLDPromotion) {
        Type convertedValueTy =
            getTypeConverter()->convertType(getElementTypeOrSelf(op.getType()));
        auto loadAcquireOp = triton::nvgpu::LoadAcquireOp::create(
            rewriter, op.getLoc(), convertedValueTy, rmwPtr, pred,
            op.getSem() == triton::MemSemantic::ACQUIRE
                ? triton::nvgpu::MemSemantic::ACQUIRE
                : triton::nvgpu::MemSemantic::RELAXED,
            ScopeMap[op.getScope()]);

        resultVals[i] = loadAcquireOp;
        finalizeAtomicResults(op, rewriter, resultVals, pred, targetInfo,
                              getTypeConverter());
        return success();
      }

      // LLVM's atomicrmw is unconditional. Branch so only active lanes enter
      // the CAS loop for BF16 add.
      if (pred && valueElemTy.isBF16() &&
          !targetInfo.supportNativeBF16AtomicAdd()) {
        assert(vec == 1 && packed == 1);
        // Lower atomic bin-op and sem to LLVM
        auto llvmAtomicBinOp = matchAtomicOp(atomicRmwAttr);
        auto llvmAtomicMemOrdering = getMemoryOrdering(op.getSem());

        // Generate dominating undef
        Value undefVal = b.undef(valueElemTy);

        // Create basic block and branch to handle mask
        auto *curBlock = rewriter.getInsertionBlock();
        auto *endBlock = curBlock->splitBlock(rewriter.getInsertionPoint());
        auto *atomicBlock = rewriter.createBlock(
            curBlock->getParent(), std::next(Region::iterator(curBlock)));

        // Setup the BlockArgument to return the result
        endBlock->addArgument({valueElemTy}, {loc});

        // Enter into predicate block
        rewriter.setInsertionPointToEnd(curBlock);
        LLVM::CondBrOp::create(rewriter, loc, pred, atomicBlock, endBlock,
                               undefVal);

        // Codegen the atomic-rmw instruction(s)
        rewriter.setInsertionPointToEnd(atomicBlock);
        Value atom = LLVM::AtomicRMWOp::create(
                         rewriter, loc, *llvmAtomicBinOp, rmwPtr,
                         valElements[i], *llvmAtomicMemOrdering,
                         targetInfo.getAtomicSyncScope(op.getScope()))
                         .getResult();
        LLVM::BrOp::create(rewriter, loc, atom, endBlock);
        rewriter.setInsertionPointToStart(endBlock);
        resultVals[i] = endBlock->getArgument(0);
        continue;
      }

      SmallVector<Value> rmwVals;
      rmwVals.reserve(vec > 1 ? vec : packed);
      for (unsigned ii = 0; ii < (vec > 1 ? vec : packed); ++ii)
        rmwVals.push_back(valElements[i + ii]);
      auto old = NVIDIA::emitAtomicRMW(
          rewriter, loc, valueElemTy, rmwPtr, rmwVals, atomicRmwAttr,
          op.getSem(), op.getScope(), pred, targetInfo, vec, packed, !useRed);
      if (failed(old))
        return failure();
      if (useRed)
        continue;
      if (tensorTy) {
        Value ret = *old;
        if (vec > 1) {
          for (unsigned ii = 0; ii < vec; ++ii) {
            resultVals[i + ii] = b.extract_val(valueElemTy, ret, ii);
          }
        } else if (packed > 1) {
          for (unsigned ii = 0; ii < packed; ++ii) {
            resultVals[i + ii] =
                b.extract_element(valueElemTy, ret, b.i32_val(ii));
          }
        } else {
          resultVals[i] = ret;
        }
      } else {
        resultVals[i] = *old;
        resultPred = pred;
      }
    }
    if (useRed) {
      rewriter.eraseOp(op);
      return success();
    }
    finalizeAtomicResults(op, rewriter, resultVals, resultPred, targetInfo,
                          getTypeConverter());
    return success();
  }
};

// The vector width a non-bulk async copy asks its shared-memory lowering
// for, before that lowering splits runs for the shared layout.
struct AsyncCopyVectorization {
  LinearLayout srcLayout;
  unsigned maxVec;
  // Set for a mixed-radix source, whose runs are exactly maxVec long.
  std::optional<LinearLayout> mixedRadixToOffset;
};

std::optional<AsyncCopyVectorization>
getAsyncCopyVectorization(ttg::AsyncCopyGlobalToLocalOp op,
                          ModuleAxisInfoAnalysis &axisInfo,
                          unsigned elemBitWidth) {
  if (op.getUseBulk())
    return std::nullopt;
  auto srcTy = dyn_cast<RankedTensorType>(op.getSrc().getType());
  if (!srcTy)
    return std::nullopt;
  auto dstTy = op.getResult().getType();
  MLIRContext *ctx = op.getContext();
  auto srcLayout = ttg::toLinearLayout(srcTy);
  srcLayout = srcLayout.removeZeroBasesAlongDim(str_attr("register"));

  // We can load N elements at a time if:
  //  1. Every group of N source pointers are contiguous.  For example, if
  //     N=2, then the pointers should be [x, x+1, y, y+1, ...].
  //  2. The mask (if present) has "alignment" N, meaning that each group of N
  //     mask bits are the same.  For example if N=2, the mask must be
  //     [x, x, y, y, ...].
  unsigned maxVec = axisInfo.getContiguity(op.getSrc());
  if (op.getMask())
    maxVec = std::min(maxVec, axisInfo.getMaskAlignment(op.getMask()));
  // If the op has a contiguity hint use it to increase the vector size.
  maxVec = std::max(maxVec, op.getContiguity());
  // The maximum vector size is 128 bits on NVIDIA GPUs.
  maxVec = std::min(maxVec, 128 / elemBitWidth);
  // A mixed-radix layout's odd digits add rather than XOR, so it doesn't
  // compose with the shared layout: copy each run that is contiguous there.
  std::optional<LinearLayout> toOffset;
  if (!srcLayout.isRadix2()) {
    toOffset = ttg::toLinearLayout(dstTy).pseudoinvert();
    maxVec = std::min<unsigned>(
        maxVec,
        ttg::getMixedRadixSharedRun(srcLayout, *toOffset, elemBitWidth));
  }
  // A runtime view origin can split a vector and leave fewer contiguous
  // elements than the source alone allows.
  uint64_t span = SharedMemoryObject::getMaskSpanOffsets(dstTy);
  if (span & (llvm::PowerOf2Ceil(maxVec) - 1))
    maxVec = 1u << llvm::countr_zero(span);
  return AsyncCopyVectorization{std::move(srcLayout), maxVec,
                                std::move(toOffset)};
}

} // namespace

namespace mlir::triton::NVIDIA {

bool asyncCopyLowersSynchronously(Operation *operation,
                                  ModuleAxisInfoAnalysis &axisInfo) {
  auto op = dyn_cast<ttg::AsyncCopyGlobalToLocalOp>(operation);
  if (!op)
    return false;
  unsigned elemBitWidth =
      getIntOrFloatOrPtrBitWidth(op.getResult().getType().getElementType());
  if (elemBitWidth >= 32)
    return false;
  // Leave an unsupported mixed-radix copy to the lowering's diagnostic.
  if (FailureOr<LinearLayout> ll = ttg::getExactNpotOperandLayout(op);
      succeeded(ll) && triton::getNpotAsyncCopyUnsupportedReason(op, *ll))
    return false;
  std::optional<AsyncCopyVectorization> vec =
      getAsyncCopyVectorization(op, axisInfo, elemBitWidth);
  if (!vec)
    return false;
  unsigned runElems = vec->maxVec;
  MLIRContext *ctx = op.getContext();
  if (!vec->mixedRadixToOffset) {
    // lowerLdSt strips the partition dimension before it chooses the
    // vectorisation the shared layout actually allows.
    LinearLayout cvt = vec->srcLayout.invertAndCompose(
        ttg::toLinearLayout(op.getResult().getType()));
    SmallVector<StringAttr> outDims = to_vector(cvt.getOutDimNames());
    llvm::erase(outDims, str_attr("partition"));
    cvt = cvt.sublayout(to_vector(cvt.getInDimNames()), outDims);
    runElems = largestVectorisation(ctx, cvt, elemBitWidth, vec->maxVec).first;
  }
  return runElems * elemBitWidth < 32;
}

} // namespace mlir::triton::NVIDIA

namespace {

struct AsyncCopyGlobalToLocalOpConversion
    : public ConvertOpToLLVMPattern<triton::gpu::AsyncCopyGlobalToLocalOp>,
      public LoadStoreConversionBase {
  AsyncCopyGlobalToLocalOpConversion(LLVMTypeConverter &converter,
                                     const NVIDIA::TargetInfo &targetInfo,
                                     ModuleAxisInfoAnalysis &axisAnalysisPass,
                                     PatternBenefit benefit)
      : ConvertOpToLLVMPattern(converter, benefit),
        LoadStoreConversionBase(targetInfo, axisAnalysisPass) {}

  LogicalResult
  matchAndRewrite(triton::gpu::AsyncCopyGlobalToLocalOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    int computeCapability = targetInfo.getComputeCapability();
    auto cachePolicy = getCachePolicy(op, op.getCachePolicyAttr());
    if (failed(cachePolicy))
      return failure();
    if (failed(verifyDetailedCachePolicySupport(op, *cachePolicy,
                                                computeCapability)))
      return failure();
    // The target's NpotTargetLegality rejects mixed-radix copies it can't
    // lower.
    if (FailureOr<LinearLayout> ll = triton::gpu::getExactNpotOperandLayout(op);
        succeeded(ll))
      if (std::optional<std::string> reason =
              triton::getNpotAsyncCopyUnsupportedReason(op, *ll))
        return op.emitError(*reason);
    auto ctx = getContext();
    auto loc = op.getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);

    // === Bulk copy path ===
    if (op.getUseBulk()) {
      auto voidTy = void_ty(ctx);
      auto dstTy = op.getResult().getType();
      Type llvmElemTy = getTypeConverter()->convertType(dstTy.getElementType());

      // Extract base pointer from src (scalar ptr or first element of ptr
      // tensor)
      Value basePtr;
      if (isa<RankedTensorType>(op.getSrc().getType())) {
        auto srcElems = unpackLLElements(loc, adaptor.getSrc(), rewriter);
        basePtr = srcElems[0];
      } else {
        basePtr = adaptor.getSrc();
      }

      // Get shared memory destination base address
      auto dstMemObj = LLVM::getSharedMemoryObjectFromStruct(
          loc, adaptor.getResult(), llvmElemTy, rewriter);
      Value dstBase = dstMemObj.getBase();

      // Get barrier shared memory address
      auto barrierMemObj = LLVM::getSharedMemoryObjectFromStruct(
          loc, adaptor.getBarrier(),
          getTypeConverter()->convertType(
              op.getBarrier().getType().getElementType()),
          rewriter);
      Value barrierPtr = barrierMemObj.getBase();

      // Get bulk_size
      Value size = adaptor.getBulkSize();

      // Compute predicate: threadIdx.x == 0
      Value tid = getThreadId(rewriter, loc);
      Value pred = b.icmp_eq(tid, b.i32_val(0));

      // The `.shared::cluster` destination (PTX 8.0) rather than `.shared::cta`
      // (PTX 8.6), so ptxas 12.4 accepts it; a CTA's own shared address is a
      // valid shared::cluster address.
      ::mlir::triton::PTXBuilder ptxBuilder;
      auto &bulkCopy = *ptxBuilder.create<>(
          "@$0 "
          "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes "
          "[$1], [$2], $3, [$4];");
      bulkCopy({ptxBuilder.newOperand(pred, "b"),
                ptxBuilder.newOperand(dstBase, "r"),
                ptxBuilder.newOperand(basePtr, "l"),
                ptxBuilder.newOperand(size, "r"),
                ptxBuilder.newOperand(barrierPtr, "r")},
               /*onlyAttachMLIRArgs=*/true);
      ptxBuilder.launch(rewriter, loc, voidTy);

      // Replace op with dummy token (same as non-bulk path)
      Value zero =
          LLVM::ConstantOp::create(rewriter, loc, IntegerType::get(ctx, 32),
                                   rewriter.getI32IntegerAttr(0));
      rewriter.replaceOp(op, zero);
      return success();
    }

    // === Existing per-thread cp.async path ===
    auto srcTy = cast<RankedTensorType>(op.getSrc().getType());
    auto dstTy = op.getResult().getType();
    auto resElemTy = getTypeConverter()->convertType(dstTy.getElementType());

    Value llDst = adaptor.getResult();
    Value llSrc = adaptor.getSrc();
    Value llMask = adaptor.getMask();
    Value llOther = adaptor.getOther();

    // %src
    auto srcElems = unpackUniqueTensorElements(loc, llSrc, rewriter);

    // %mask
    SmallVector<Value> maskElems;
    if (llMask) {
      maskElems = unpackUniqueTensorElements(loc, llMask, rewriter);
      assert(srcElems.size() == maskElems.size());
    }

    // The hardware copy assumes other = 0, see XXX(Keren) below. A
    // synchronous run starts from the register value, so it keeps any other.
    SmallVector<Value> otherElems;
    if (llOther) {
      otherElems = unpackUniqueTensorElements(loc, llOther, rewriter);
      assert(srcElems.size() == otherElems.size());
    }

    // Zip each element so layout permutations move its operands together.
    SmallVector<Value> vals;
    auto ptrTy = srcElems[0].getType();
    SmallVector<Type> structFields{ptrTy, i1_ty};
    if (llOther)
      structFields.push_back(resElemTy);
    auto structTy = LLVM::LLVMStructType::getLiteral(ctx, structFields);
    for (int i = 0; i < srcElems.size(); i++) {
      Value packedArr = LLVM::UndefOp::create(rewriter, loc, structTy);
      packedArr = b.insert_val(packedArr, srcElems[i], 0);
      auto maskElem = llMask ? maskElems[i] : b.false_val();
      packedArr = b.insert_val(packedArr, maskElem, 1);
      if (llOther)
        packedArr = b.insert_val(packedArr, otherElems[i], 2);
      vals.push_back(packedArr);
    }

    std::optional<AsyncCopyVectorization> vectorization =
        getAsyncCopyVectorization(op, axisAnalysisPass,
                                  resElemTy.getIntOrFloatBitWidth());
    assert(vectorization && "non-bulk async copy has a tensor source");
    LinearLayout srcLayout = std::move(vectorization->srcLayout);
    unsigned maxVec = vectorization->maxVec;
    std::optional<LinearLayout> toOffset =
        std::move(vectorization->mixedRadixToOffset);

    auto freeVarMasks = getFreeVariableMasks(srcTy);
    // NOTE(@peterbell10): We load redundant data on different CTAs, so the data
    // is available in each CTAs respective shared memory. Otherwise, we would
    // need an additional broadcast step to copy the data between CTAs.
    freeVarMasks[str_attr("block")] = 0;
    Value threadPred = emitRedundantThreadPredicate(freeVarMasks, rewriter, loc,
                                                    targetInfo, op);

    Value l2PolicyReg;
    // Older ptxas versions miscompile cp.async with a fractional L2 policy.
    // PTX 9.4 is a proxy for the fixed CUDA 13.4 toolchain.
    if (targetInfo.getPtxVersion() >= 94) {
      FailureOr<Value> l2Policy =
          createCachePolicy(*cachePolicy, rewriter, loc, computeCapability, op);
      if (failed(l2Policy))
        return failure();
      l2PolicyReg = *l2Policy;
    }
    auto l2PrefetchSizeAttr = cachePolicy->detailed
                                  ? cachePolicy->detailed.getL2PrefetchSize()
                                  : IntegerAttr();
    int64_t l2PrefetchSize =
        l2PrefetchSizeAttr ? l2PrefetchSizeAttr.getInt() : 0;
    // Keep the mask as PTX's ignore-source predicate. NVVM only accepts an
    // integer source byte count.
    bool useIntrinsic =
        !llMask && !l2PolicyReg && !l2PrefetchSize && !threadPred;
    ConversionPatternRewriter &conversionRewriter = rewriter;

    auto emitCpAsync = [&b, threadPred, ptrTy, l2PolicyReg, l2PrefetchSize,
                        useIntrinsic, cacheModifier = cachePolicy->modifier,
                        hasMask =
                            bool(llMask)](RewriterBase &rewriter, Location loc,
                                          ArrayRef<Value> vals, Value shmemAddr,
                                          int startIdx, VectorType vecTy,
                                          Value ctaId) -> SmallVector<Value> {
      assert(!ctaId && "cp.async does not support cross-cta loads");
      assert(isa<VectorType>(vecTy));
      auto *ctx = rewriter.getContext();
      auto elemTy = vecTy.getElementType();
      auto nBytes = vecTy.getNumElements() * elemTy.getIntOrFloatBitWidth() / 8;
      assert(nBytes == 16 || nBytes == 8 || nBytes == 4);
      // Prefer CG for 16-byte copies unless CA was explicitly requested.
      // Smaller copies must use CA because CG only supports 16-byte transfers.
      CacheModifier srcCacheModifier =
          nBytes == 16 && cacheModifier != CacheModifier::CA
              ? CacheModifier::CG
              : CacheModifier::CA;

      auto structElem = vals[startIdx];
      auto srcElem = b.extract_val(ptrTy, structElem, 0);
      auto maskElem = b.extract_val(i1_ty, structElem, 1);

      // NVVM supports copies without instruction predicates or cache hints.
      if (useIntrinsic) {
        Value globalPtr = srcElem;
        if (cast<LLVM::LLVMPointerType>(srcElem.getType()).getAddressSpace() !=
            1)
          globalPtr = b.addrspacecast(ptr_ty(ctx, 1), srcElem);
        auto modifier = srcCacheModifier == CacheModifier::CG
                            ? NVVM::LoadCacheModifierKind::CG
                            : NVVM::LoadCacheModifierKind::CA;
        NVVM::CpAsyncOp::create(rewriter, loc, shmemAddr, globalPtr, nBytes,
                                modifier, Value());
        return {};
      }

      PTXBuilder ptxBuilder;
      auto &copyAsyncOp =
          *ptxBuilder.create<PTXCpAsyncLoadInstr>(srcCacheModifier);
      copyAsyncOp.o("L2::64B", l2PrefetchSize == 64)
          .o("L2::128B", l2PrefetchSize == 128)
          .o("L2::256B", l2PrefetchSize == 256)
          .o("L2::cache_hint", l2PolicyReg != Value());
      auto *dstOperand = ptxBuilder.newAddrOperand(shmemAddr, "r");
      auto *srcOperand = ptxBuilder.newAddrOperand(srcElem, "l");
      auto *copySize = ptxBuilder.newConstantOperand(nBytes);
      auto *srcSize = copySize;
      if (hasMask) {
        // We avoid predicating on the copy mask because it pessimizes ptxas.
        // A masked copy still writes zeros to its shared-memory destination.
        // XXX(Keren): Always assume other = 0 for now.
        // When 'other != 0' is supported, we will need to fold the
        // op.getMask() and redundantDataMask() into the same predicate, the
        // way it is done for LoadOp.
        auto ignoreSrc = b.xor_(maskElem, b.true_val());
        srcSize = ptxBuilder.newOperand(ignoreSrc, "b");
      }
      if (l2PolicyReg) {
        auto *policyOperand = ptxBuilder.newOperand(l2PolicyReg, "l");
        copyAsyncOp(dstOperand, srcOperand, copySize, srcSize, policyOperand)
            .maybePredicate(threadPred);
      } else {
        copyAsyncOp(dstOperand, srcOperand, copySize, srcSize)
            .maybePredicate(threadPred);
      }
      ptxBuilder.launch(rewriter, loc, void_ty(ctx));
      return {};
    };

    // cp.async copies 4, 8 or 16 bytes. The shared layout can split the
    // width above further, so decide from each run the lowering hands us.
    // A narrower run is copied with a synchronous load and a plain
    // shared-memory store; Membar rendezvouses the region before an
    // async-copy mbarrier arrival, which doesn't order plain stores.
    std::optional<Value> syncL2PolicyReg;
    std::optional<unsigned> remarkedSyncBytes;
    bool copyFailed = false;
    auto emitSyncCopy = [&](RewriterBase &rewriter, Location loc,
                            ArrayRef<Value> vals, Value shmemAddr, int startIdx,
                            VectorType vecTy,
                            Value ctaId) -> SmallVector<Value> {
      assert(!ctaId && "cp.async does not support cross-cta loads");
      unsigned nBits = vecTy.getNumElements() *
                       vecTy.getElementType().getIntOrFloatBitWidth();
      assert(nBits == 8 || nBits == 16);
      if (remarkedSyncBytes != nBits / 8) {
        remarkedSyncBytes = nBits / 8;
        op->emitRemark() << "cp.async needs 4-byte transfers; copying "
                         << nBits / 8 << "-byte runs synchronously";
      }
      auto structElem = vals[startIdx];
      auto srcElem = b.extract_val(ptrTy, structElem, 0);
      auto maskElem = b.extract_val(i1_ty, structElem, 1);

      PTXBuilder ptxBuilder;
      auto *dstOperand = ptxBuilder.newOperand("=c", /*init=*/!llOther);
      if (llOther) {
        SmallVector<Value> runOther;
        for (int i = 0; i < vecTy.getNumElements(); ++i)
          runOther.push_back(b.extract_val(resElemTy, vals[startIdx + i], 2));
        Value otherBits =
            b.bitcast(packLLVector(loc, runOther, rewriter), int_ty(nBits));
        // PTX doesn't support mov.u8, so both widths move as u16.
        auto &mov = ptxBuilder.create("mov")->o("u16");
        mov(dstOperand, ptxBuilder.newOperand(otherBits, "c"));
      }
      auto *srcOperand = ptxBuilder.newAddrOperand(srcElem, "l");
      bool isVolatile = op.getIsVolatile();
      // The cp.async fractional-policy gate doesn't apply to ld.global,
      // which LoadOpConversion already emits with a cache hint. Create the
      // register on the first synchronous run so wide copies don't gain it.
      // PTX forbids cache operations and hints on a volatile load.
      if (!isVolatile && !syncL2PolicyReg) {
        FailureOr<Value> l2Policy = createCachePolicy(
            *cachePolicy, conversionRewriter, loc, computeCapability, op);
        if (failed(l2Policy)) {
          copyFailed = true;
          syncL2PolicyReg = Value();
        } else {
          syncL2PolicyReg = *l2Policy;
        }
      }
      Value policyReg = syncL2PolicyReg.value_or(Value());
      StringRef l1Policy = getL1EvictionPriority(*cachePolicy);
      auto &ld =
          ptxBuilder.create("ld")
              ->o("volatile", isVolatile)
              .global()
              .o("ca",
                 !isVolatile && cachePolicy->modifier == CacheModifier::CA)
              .o("cg",
                 !isVolatile && cachePolicy->modifier == CacheModifier::CG)
              .o("cs",
                 !isVolatile && cachePolicy->modifier == CacheModifier::CS)
              .o("cv",
                 !isVolatile && cachePolicy->modifier == CacheModifier::CV)
              .o("L1::evict_normal", !isVolatile && l1Policy == "evict_normal")
              .o("L1::evict_unchanged",
                 !isVolatile && l1Policy == "evict_unchanged")
              .o("L1::evict_first", !isVolatile && l1Policy == "evict_first")
              .o("L1::evict_last", !isVolatile && l1Policy == "evict_last")
              .o("L1::no_allocate", !isVolatile && l1Policy == "no_allocate")
              .o("L2::64B", l2PrefetchSize == 64)
              .o("L2::128B", l2PrefetchSize == 128)
              .o("L2::256B", l2PrefetchSize == 256)
              .o("L2::cache_hint", policyReg != Value())
              .b(nBits);
      Value loadPred =
          maybeAnd(rewriter, loc, llMask ? maskElem : Value(), threadPred);
      if (policyReg)
        ld(dstOperand, srcOperand, ptxBuilder.newOperand(policyReg, "l"))
            .maybePredicate(loadPred, "b");
      else
        ld(dstOperand, srcOperand).maybePredicate(loadPred, "b");
      Value loaded = ptxBuilder.launch(rewriter, loc, int_ty(nBits));
      // Only redundant threads skip the store: a masked-off element still
      // receives other, or zero when the copy has no other.
      targetInfo.storeDShared(rewriter, loc, shmemAddr, /*ctaId=*/Value(),
                              b.bitcast(loaded, vecTy),
                              threadPred ? threadPred : b.true_val());
      return {};
    };
    auto emitCopy = [&](RewriterBase &rewriter, Location loc,
                        ArrayRef<Value> vals, Value shmemAddr, int startIdx,
                        VectorType vecTy, Value ctaId) -> SmallVector<Value> {
      unsigned nBits = vecTy.getNumElements() *
                       vecTy.getElementType().getIntOrFloatBitWidth();
      if (nBits == 8 || nBits == 16)
        return emitSyncCopy(rewriter, loc, vals, shmemAddr, startIdx, vecTy,
                            ctaId);
      if (nBits == 32 || nBits == 64 || nBits == 128)
        return emitCpAsync(rewriter, loc, vals, shmemAddr, startIdx, vecTy,
                           ctaId);
      op.emitError("async copy run of ")
          << nBits << " bits has no synchronous or cp.async form";
      copyFailed = true;
      return {};
    };

    // %dst
    auto smemObj =
        getSharedMemoryObjectFromStruct(loc, llDst, resElemTy, rewriter);
    if (toOffset) {
      auto smemPtrTy = ptr_ty(ctx, targetInfo.getSharedAddressSpace());
      ttg::forEachMixedRadixSharedRun(
          loc, rewriter, srcLayout, *toOffset, maxVec, /*origin=*/{},
          [&](int32_t reg, Value offset, auto) {
            emitCopy(rewriter, loc, vals,
                     b.gep(smemPtrTy, resElemTy, smemObj.getBase(), offset),
                     reg, vec_ty(resElemTy, maxVec), Value());
          });
      if (copyFailed)
        return failure();
      rewriter.replaceOp(op, b.i32_val(0));
      return success();
    }
    auto smemLayout = ttg::toLinearLayout(dstTy);
    auto cvt = srcLayout.invertAndCompose(smemLayout);
    if (!cvt.isTrivialOver({str_attr("block")})) {
      return emitError(loc,
                       "cp.async does not support non-trivial block dimension");
    }
    auto affineOffset = smemObj.getShmemOffset(loc, rewriter, dstTy);
    auto maskSpanAffineOffset = SharedMemoryObject::getMaskSpanOffsets(dstTy);
    auto [laneId, warpId] = getLaneAndWarpId(rewriter, loc);
    SmallVector<Value> smemBases = {smemObj.getBase()};
    lowerLdSt(loc, ctx, cvt, vals, resElemTy, smemBases,
              /*paddingShifts=*/{}, affineOffset, maskSpanAffineOffset,
              /*affineBlockOffset=*/Value(), /*maskSpanAffineBlock=*/0, laneId,
              warpId, rewriter, targetInfo, maxVec, emitCopy);
    if (copyFailed)
      return failure();

    // Drop the result token.
    Value zero = LLVM::ConstantOp::create(rewriter, op.getLoc(),
                                          IntegerType::get(op.getContext(), 32),
                                          rewriter.getI32IntegerAttr(0));
    rewriter.replaceOp(op, zero);
    return success();
  }
};

static LinearLayout getMsgToPackedOffsetLayout(ttg::MemDescType ty,
                                               ttg::TMAMode mode) {
  auto ctx = ty.getContext();
  auto kMsg = str_attr("msg");
  auto kBlock = str_attr("block");
  auto shapePerCTA = ttg::getShapePerCTA(ty);
  int rank = shapePerCTA.size();
  auto blockShape = ttng::getTMABlockShape(ty, /*packedSize=*/true, mode);
  auto outDimNames = standardOutDimNames(ctx, rank);
  LinearLayout msgToOffset;
  for (int dim = 0; dim < rank; ++dim) {
    int64_t box = blockShape[dim];
    int32_t numMsgs = shapePerCTA[dim] / box;
    int32_t twoPart = LinearLayout::twoPartOf(numMsgs);
    // getNpotTMAUnsupportedReason allows an NPOT box only as the whole extent,
    // and an odd message count as one more mixed-radix digit of stride
    // twoPart * box.
    if (llvm::isPowerOf2_64(box)) {
      msgToOffset *=
          LinearLayout::strided1D(twoPart, box, kMsg, outDimNames[dim]);
    } else {
      LinearLayout::BasesT oneMsg;
      oneMsg[kMsg] = {};
      msgToOffset *= LinearLayout(std::move(oneMsg), LinearLayout::RadicesT(),
                                  {{outDimNames[dim], box}},
                                  /*requireSurjective=*/false);
    }
    if (numMsgs != twoPart) {
      LinearLayout::BasesT bases;
      bases[kMsg] = {{1}};
      LinearLayout::RadicesT radices;
      radices[kMsg] = {numMsgs / twoPart};
      msgToOffset *= LinearLayout(std::move(bases), std::move(radices),
                                  {{outDimNames[dim], numMsgs / twoPart}},
                                  /*requireSurjective=*/true);
    }
  }
  auto cgaLayout = getCGALayout(ty.getEncoding());
  // The memdesc shape rank may exceed the encoding's CGALayout rank (the
  // verifier allows encoding_rank == shape_rank - 1 for the leading buffer
  // dimension). Extend the CGALayout by prepending trivial output dimensions.
  if (cgaLayout.getRank() < (unsigned)rank) {
    int extraDims = rank - cgaLayout.getRank();
    auto bases = cgaLayout.getLinearLayout().getBases();
    for (auto &[name, bvs] : bases)
      for (auto &bv : bvs)
        bv.insert(bv.begin(), extraDims, 0);
    cgaLayout =
        ttg::CGAEncodingAttr::get(ctx, LinearLayout(bases, outDimNames));
  }
  msgToOffset *= cgaLayout.getLinearLayout();
  return msgToOffset;
}

static LinearLayout
getMsgToUnpackedOffsetLayout(const LinearLayout &packedLayout,
                             ttg::MemDescType ty) {
  auto isFp4Padded =
      cast<NVMMASharedEncodingAttr>(ty.getEncoding()).getFp4Padded();
  if (!isFp4Padded) {
    return packedLayout;
  }
  auto ctx = ty.getContext();
  auto rank = ty.getRank();
  auto kMsg = str_attr("msg");
  auto kLastDim = str_attr("dim" + Twine(rank - 1));
  // Multiply to offset by 2 in the last dimension
  auto unpackLayout = LinearLayout::zeros1D(1, kMsg, kLastDim, 2);
  return unpackLayout * packedLayout;
}

// A mixed-radix plan's odd message-index digit adds rather than XORs, so it
// doesn't compose with the shared layout: `msgToShared` is then the layout's
// inverse, applied to the message's coordinates.
static SmallVector<std::pair<StringAttr, Value>>
applyMsgToShared(Location loc, RewriterBase &rewriter,
                 const LinearLayout &msgToShared,
                 const LinearLayout *mixedRadixPlan, Value msg, Value ctaId) {
  auto ctx = rewriter.getContext();
  SmallVector<std::pair<StringAttr, Value>> ins = {{str_attr("msg"), msg},
                                                   {str_attr("block"), ctaId}};
  if (mixedRadixPlan)
    ins = applyLinearLayout(loc, rewriter, *mixedRadixPlan, ins);
  return applyLinearLayout(loc, rewriter, msgToShared, ins);
}

FailureOr<Value> createTMACachePolicy(Operation *op, Attribute attr,
                                      ConversionPatternRewriter &rewriter,
                                      int computeCapability,
                                      int minimumCapability) {
  auto cachePolicy = getCachePolicy(op, attr);
  if (failed(cachePolicy))
    return failure();
  bool hasL2Policy =
      cachePolicy->legacy != triton::EvictionPolicy::NORMAL ||
      (cachePolicy->detailed && cachePolicy->detailed.getL2Primary() !=
                                    ttng::CacheEvictionPriority::NONE);
  if (hasL2Policy && computeCapability < minimumCapability) {
    op->emitOpError("TMA L2 cache policies require compute capability ")
        << minimumCapability << " or newer";
    return failure();
  }
  return createCachePolicy(*cachePolicy, rewriter, op->getLoc(),
                           computeCapability, op);
}

struct AsyncBulkCopyGlobalToLocalOpConversion
    : public ConvertOpToLLVMPattern<ttng::AsyncBulkCopyGlobalToLocalOp> {
  const NVIDIA::TargetInfo &targetInfo;

  AsyncBulkCopyGlobalToLocalOpConversion(LLVMTypeConverter &converter,
                                         const NVIDIA::TargetInfo &targetInfo,
                                         PatternBenefit benefit)
      : ConvertOpToLLVMPattern(converter, benefit), targetInfo(targetInfo) {}

  LogicalResult
  matchAndRewrite(ttng::AsyncBulkCopyGlobalToLocalOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (!op.isSupported(targetInfo.getComputeCapability()))
      return op.emitError(
          "linear bulk copy requires compute capability 9.0 or newer");
    if (targetInfo.getPtxVersion() < 86)
      return op.emitError("linear bulk copy requires PTX 8.6 or newer");
    auto loc = op.getLoc();
    TritonLLVMOpBuilder b(loc, rewriter);
    auto dst = LLVM::getSharedMemoryObjectFromStruct(
        loc, adaptor.getDst(),
        getTypeConverter()->convertType(op.getDst().getType().getElementType()),
        rewriter);
    auto barrier = LLVM::getSharedMemoryObjectFromStruct(
        loc, adaptor.getBarrier(),
        getTypeConverter()->convertType(
            op.getBarrier().getType().getElementType()),
        rewriter);
    // Issue once per warp-specialized partition, matching barrier_expect.
    Value issuer = b.icmp_eq(getThreadId(rewriter, loc), b.i32_val(0));
    Value pred = b.and_(adaptor.getPred(), issuer);
    auto layout = ttng::getBulkCopyLayout(op.getDst().getType());
    Value ctaId = targetInfo.getClusterCTAId(rewriter, loc);
    Value sourceOffset = b.i32_val(0);
    unsigned tileBytes = op.getNumBytesPerCTA();
    for (unsigned bit = 1; bit <= layout.splitMask; bit <<= 1) {
      if (!(layout.splitMask & bit))
        continue;
      Value set = b.icmp_ne(b.and_(ctaId, b.i32_val(bit)), b.i32_val(0));
      sourceOffset = b.add(sourceOffset,
                           b.select(set, b.i32_val(tileBytes), b.i32_val(0)));
      tileBytes *= 2;
    }
    Value src = b.gep(adaptor.getSrc().getType(), i8_ty, adaptor.getSrc(),
                      sourceOffset);
    if (op.getMulticast()) {
      Value leader = b.icmp_eq(b.and_(ctaId, b.i32_val(layout.broadcastMask)),
                               b.i32_val(0));
      pred = b.and_(pred, leader);
    }
    Value barrierPtr = barrier.getBase();
    bool cluster = op.getMulticast();
    PTXBuilder ptx;
    auto &copy = *ptx.create(std::string("cp.async.bulk.shared::") +
                             (cluster ? "cluster" : "cta") +
                             ".global.mbarrier::complete_tx::bytes" +
                             (op.getMulticast() ? ".multicast::cluster" : ""));
    SmallVector<PTXBuilder::Operand *> args = {
        ptx.newAddrOperand(
            dst.getShmemAffineBase(loc, rewriter, op.getDst().getType()), "r"),
        ptx.newAddrOperand(src, "l"),
        ptx.newConstantOperand(op.getNumBytesPerCTA()),
        ptx.newAddrOperand(barrierPtr, "r")};
    if (op.getMulticast())
      args.push_back(
          ptx.newOperand(LLVM::NVIDIA::createMulticastMask(
                             loc, rewriter, layout.broadcastMask, ctaId),
                         "h"));
    copy(args).predicate(pred);
    ptx.launch(rewriter, loc, void_ty(op.getContext()));
    rewriter.eraseOp(op);
    return success();
  }
};

struct AsyncBulkCopyLocalToGlobalOpConversion
    : public ConvertOpToLLVMPattern<ttng::AsyncBulkCopyLocalToGlobalOp> {
  const NVIDIA::TargetInfo &targetInfo;

  AsyncBulkCopyLocalToGlobalOpConversion(LLVMTypeConverter &converter,
                                         const NVIDIA::TargetInfo &targetInfo,
                                         PatternBenefit benefit)
      : ConvertOpToLLVMPattern(converter, benefit), targetInfo(targetInfo) {}

  LogicalResult
  matchAndRewrite(ttng::AsyncBulkCopyLocalToGlobalOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (!op.isSupported(targetInfo.getComputeCapability()))
      return op.emitError(
          "linear bulk copy requires compute capability 9.0 or newer");
    if (targetInfo.getPtxVersion() < 80)
      return op.emitError("linear bulk copy requires PTX 8.0 or newer");
    auto loc = op.getLoc();
    TritonLLVMOpBuilder b(loc, rewriter);
    auto src = LLVM::getSharedMemoryObjectFromStruct(
        loc, adaptor.getSrc(),
        getTypeConverter()->convertType(op.getSrc().getType().getElementType()),
        rewriter);
    // Issue from thread zero of the current warp-specialized partition.
    Value issuer = b.icmp_eq(getThreadId(rewriter, loc), b.i32_val(0));
    Value pred = b.and_(adaptor.getPred(), issuer);
    auto layout = ttng::getBulkCopyLayout(op.getSrc().getType());
    Value ctaId = targetInfo.getClusterCTAId(rewriter, loc);
    Value destinationOffset = b.i32_val(0);
    unsigned tileBytes = op.getNumBytesPerCTA();
    for (unsigned bit = 1; bit <= layout.splitMask; bit <<= 1) {
      if (!(layout.splitMask & bit))
        continue;
      Value set = b.icmp_ne(b.and_(ctaId, b.i32_val(bit)), b.i32_val(0));
      destinationOffset = b.add(
          destinationOffset, b.select(set, b.i32_val(tileBytes), b.i32_val(0)));
      tileBytes *= 2;
    }
    Value dst = b.gep(adaptor.getDst().getType(), i8_ty, adaptor.getDst(),
                      destinationOffset);
    Value leader =
        b.icmp_eq(b.and_(ctaId, b.i32_val(layout.broadcastMask)), b.i32_val(0));
    pred = b.and_(pred, leader);
    PTXBuilder ptx;
    auto &copy = *ptx.create("cp.async.bulk.global.shared::cta.bulk_group");
    copy(ptx.newAddrOperand(dst, "l"),
         ptx.newAddrOperand(
             src.getShmemAffineBase(loc, rewriter, op.getSrc().getType()), "r"),
         ptx.newConstantOperand(op.getNumBytesPerCTA()))
        .predicate(pred);
    // Match TMA's per-thread group numbering, including threads that did not
    // issue this copy. A disabled store must not advance any thread's queue.
    auto &commit = *ptx.create("cp.async.bulk.commit_group");
    commit().predicate(adaptor.getPred());
    ptx.launch(rewriter, loc, void_ty(op.getContext()));
    rewriter.eraseOp(op);
    return success();
  }
};

struct AsyncTMACopyGlobalToLocalOpConversion
    : public ConvertOpToLLVMPattern<
          triton::nvidia_gpu::AsyncTMACopyGlobalToLocalOp> {
  AsyncTMACopyGlobalToLocalOpConversion(LLVMTypeConverter &converter,
                                        int computeCapability,
                                        PatternBenefit benefit)
      : ConvertOpToLLVMPattern(converter, benefit),
        computeCapability(computeCapability) {}

  int computeCapability;

  LogicalResult
  matchAndRewrite(triton::nvidia_gpu::AsyncTMACopyGlobalToLocalOp op,
                  OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto l2Policy = createTMACachePolicy(op, op.getCachePolicyAttr(), rewriter,
                                         computeCapability, 90);
    if (failed(l2Policy))
      return failure();
    Value l2PolicyReg = *l2Policy;

    // Determine the TMA mode based on the descriptor type
    auto descType = op.getDesc().getType();
    bool isIm2Col = isa<ttng::TensorDescIm2ColType>(descType);
    ttg::TMAMode tmaMode =
        isIm2Col ? ttg::TMAMode::Im2Col : ttg::TMAMode::Tiled;

    auto loc = op.getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);

    ttg::MemDescType dstTy = op.getResult().getType();
    Type llvmElemTy = typeConverter->convertType(dstTy.getElementType());
    auto barrierTy = op.getBarrier().getType();
    auto barrierMemObj = LLVM::getSharedMemoryObjectFromStruct(
        loc, adaptor.getBarrier(),
        typeConverter->convertType(barrierTy.getElementType()), rewriter);
    auto dstMemObj = LLVM::getSharedMemoryObjectFromStruct(
        loc, adaptor.getResult(), llvmElemTy, rewriter);
    uint64_t affineBlockMask =
        LLVM::SharedMemoryObject::getMaskSpanOffsetsAndBlocks(dstTy).second;

    auto voidTy = void_ty(op->getContext());
    auto id = getThreadId(rewriter, loc);

    auto mod = op->getParentOfType<ModuleOp>();
    int numWarps = ttg::lookupNumWarps(op);
    int warpSize = ttg::TritonGPUDialect::getThreadsPerWarp(mod);
    Value warpID = mlir::triton::gpu::WarpIdOp::create(rewriter, loc);
    Value pred = adaptor.getPred();
    // Select just one thread for the TMA copy. This also helps the compiler to
    // figure out that the op is uniform.
    pred = b.and_(pred, LLVM::NVIDIA::createElectPredicate(loc, rewriter));

    auto smemTy = op.getResult().getType();

    int rank = op.getCoord().size();

    auto ctx = op.getContext();
    auto kBlock = str_attr("block");
    auto msgToPackedOffset = getMsgToPackedOffsetLayout(smemTy, tmaMode);
    auto smemLayout = ttg::toLinearLayoutIgnoringPadding(smemTy);
    bool mixedRadixPlan = !msgToPackedOffset.isRadix2();
    auto msgToShared =
        mixedRadixPlan
            ? smemLayout.pseudoinvert()
            : invertAndComposeLocal(smemLayout, msgToPackedOffset, {kBlock});
    auto msgToOffset = getMsgToUnpackedOffsetLayout(msgToPackedOffset, smemTy);

    auto kMsg = str_attr("msg");
    auto kOffset = str_attr("offset");
    const auto numCopies = msgToOffset.getInDimSize(kMsg);
    auto ctaId = nvgpu::ClusterCTAIdOp::create(rewriter, loc);
    // We multicast if the flag is on and the block layout has broadcasting
    bool multicast = op.getMulticast();
    uint32_t maskCGABroadcast =
        smemLayout.getFreeVariableMasks().lookup(kBlock);
    Value barrierPtr = barrierMemObj.getBase();
    if (multicast) {
      // If we multicast, we emit the full message from the representative CTA
      // meaning the CTA with the lowest CTA id in a multicast group.
      auto ctaIdInGroup = b.and_(ctaId, b.i32_val(maskCGABroadcast));
      pred = b.and_(pred, b.icmp_eq(ctaIdInGroup, b.i32_val(0)));
    }

    uint32_t barrierMask =
        toLinearLayout(barrierTy).getFreeVariableMasks().lookup(kBlock);
    // Use a cross-CTA mbarrier pointer when the barrier mask is set.
    bool crossCTABarrier = barrierMask != 0;
    if (crossCTABarrier) {
      barrierPtr =
          LLVM::NVIDIA::getLeaderAddress(loc, rewriter, barrierPtr, barrierTy);
    }

    std::string ctaGroup;
    if (getModuleTwoCTAs(op)) {
      auto oneCTACGALayout = ttg::CGAEncodingAttr::get1DLayout(
          op->getContext(), ttg::lookupNumCTAs(op));
      bool oneCTABarrier =
          getCGALayout(barrierTy.getEncoding()) == oneCTACGALayout;
      ctaGroup = oneCTABarrier ? "cta_group::1." : "cta_group::2.";
    }
    if (affineBlockMask)
      ctaGroup = "cta_group::2.";

    // The bounding box inner dimension must be less than or equal to the
    // swizzle size.
    // https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TENSOR__MEMORY.html#group__CUDA__TENSOR__MEMORY_1ga7c7d2aaac9e49294304e755e6f341d7
    // We clamp the block size and the codegen will emit multiple copy
    // operations.

    for (int copyIdx = 0; copyIdx < numCopies; copyIdx += numWarps) {
      int numWarpsToCopy = std::min(numCopies - copyIdx, numWarps);
      if (numWarpsToCopy == 1)
        warpID = b.i32_val(0);
      Value boxPred =
          b.and_(pred, b.icmp_ult(id, b.i32_val(numWarpsToCopy * warpSize)));
      ::mlir::triton::PTXBuilder ptxBuilderTMA;
      Value copyIdxVal = b.add(warpID, b.i32_val(copyIdx));
      auto sharedAddress = applyMsgToShared(
          loc, rewriter, msgToShared,
          mixedRadixPlan ? &msgToPackedOffset : nullptr, copyIdxVal, ctaId);
      Value shMemOffset;
      Value layoutBlock;
      for (auto [name, value] : sharedAddress) {
        if (name == kOffset)
          shMemOffset = value;
        else if (name == kBlock)
          layoutBlock = value;
      }
      if (!shMemOffset || !layoutBlock)
        return op.emitError(
            "expected TMA shared layout to produce offset and block");
      auto [shMemPtr, targetCTA] =
          materializeLocalAddrs(loc, dstTy, dstMemObj, llvmElemTy,
                                {{shMemOffset, layoutBlock}}, rewriter)[0];
      if (affineBlockMask) {
        shMemPtr = NVVM::MapaOp::create(rewriter, loc,
                                        ptr_ty(rewriter.getContext(), 7),
                                        shMemPtr, targetCTA);
      }
      SmallVector<PTXBuilder::Operand *> operands = {
          ptxBuilderTMA.newOperand(boxPred, "b"),
          ptxBuilderTMA.newOperand(shMemPtr, "r"),
          ptxBuilderTMA.newOperand(adaptor.getDesc(), "l")};
      // The destination SMEM scope is cluster-level whenever the copy involves
      // the cluster -- a cluster barrier (#9510), multicast, a 2-CTA group, or
      // a subview whose affine block component targets another CTA. Otherwise
      // it is CTA-local. The barrier component keys on the barrier layout (not
      // the SMEM layout), matching #9510.
      auto multicastMask = op.getMulticastTargets();
      // The current Hopper toolchain emits PTX < 8.6, where shared::cta TMA
      // loads are not accepted. Conservatively use cluster scope on Hopper;
      // keep CTA scope on Blackwell.
      bool clusterScope = computeCapability < 100 || crossCTABarrier ||
                          multicast || multicastMask != nullptr ||
                          op.getTwoCta() || affineBlockMask;
      std::string tmaInst =
          "@$0 cp.async.bulk.tensor." + std::to_string(rank) + "d.";
      if (affineBlockMask)
        tmaInst += ctaGroup;
      tmaInst += "shared::" + std::string(clusterScope ? "cluster" : "cta") +
                 ".global" + (isIm2Col ? ".im2col" : "") +
                 ".mbarrier::complete_tx::bytes";
      if (op.getTwoCta() && !affineBlockMask)
        tmaInst += ".cta_group::2";
      if (multicast || multicastMask != nullptr)
        tmaInst += ".multicast::cluster";
      if (l2PolicyReg)
        tmaInst += ".L2::cache_hint";
      tmaInst += " [$1], [$2, {";

      auto offsets = applyLinearLayout(loc, rewriter, msgToOffset,
                                       {{kMsg, copyIdxVal}, {kBlock, ctaId}});
      int operandIdx = 3;
      auto encoding = op.getDesc().getType().getSharedLayout();
      bool fp4Padded = nvidia_gpu::isFp4Padded(encoding);
      for (int i = 0; i < rank; i++) {
        Value coord = adaptor.getCoord()[rank - i - 1];
        if (fp4Padded && i == 0) {
          coord = b.mul(coord, b.i32_val(2));
        }
        if (i < offsets.size())
          coord = b.add(coord, offsets[offsets.size() - i - 1].second);

        operands.push_back(ptxBuilderTMA.newOperand(coord, "r"));
        tmaInst += "$" + std::to_string(operandIdx++);
        if (i != rank - 1)
          tmaInst += ", ";
      }
      operands.push_back(
          ptxBuilderTMA.newOperand(barrierMemObj.getBase(), "r"));
      tmaInst += "}], [$" + std::to_string(operandIdx++) + "]";
      if (multicastMask != nullptr) {
        operands.push_back(ptxBuilderTMA.newOperand(multicastMask, "h"));
        tmaInst += ", $" + std::to_string(operandIdx++);
      }
      if (isIm2Col) {
        auto im2colOffsets = adaptor.getOffsets();
        if (!im2colOffsets.empty()) {
          tmaInst += ", {";
          for (size_t i = 0; i < im2colOffsets.size(); i++) {
            // Reverse the order: im2colOffsets[size - 1 - i]
            operands.push_back(ptxBuilderTMA.newOperand(
                im2colOffsets[im2colOffsets.size() - 1 - i], "h"));
            tmaInst += "$" + std::to_string(operandIdx++);
            if (i != im2colOffsets.size() - 1)
              tmaInst += ", ";
          }
          tmaInst += "}";
        }
      }
      if (multicast && multicastMask == nullptr) {
        auto derivedMulticastMask = LLVM::NVIDIA::createMulticastMask(
            loc, rewriter, maskCGABroadcast, targetCTA);
        operands.push_back(ptxBuilderTMA.newOperand(derivedMulticastMask, "h"));
        tmaInst += ", $" + std::to_string(operandIdx++);
      }
      if (l2PolicyReg) {
        operands.push_back(ptxBuilderTMA.newOperand(l2PolicyReg, "l"));
        tmaInst += ", $" + std::to_string(operandIdx++);
      }
      tmaInst += ";";

      auto &tma = *ptxBuilderTMA.create(tmaInst);
      tma(operands, /*onlyAttachMLIRArgs=*/true);
      ptxBuilderTMA.launch(rewriter, loc, voidTy);
    }
    rewriter.eraseOp(op);
    return success();
  }
};

struct AsyncTMAPrefetchOpConversion
    : public ConvertOpToLLVMPattern<triton::nvidia_gpu::AsyncTMAPrefetchOp> {
  AsyncTMAPrefetchOpConversion(LLVMTypeConverter &converter,
                               int computeCapability, PatternBenefit benefit)
      : ConvertOpToLLVMPattern(converter, benefit),
        computeCapability(computeCapability) {}

  LogicalResult
  matchAndRewrite(triton::nvidia_gpu::AsyncTMAPrefetchOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = op.getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);

    CachePolicy policy;
    policy.legacy = op.getEvict();
    FailureOr<Value> l2Policy =
        createCachePolicy(policy, rewriter, loc, computeCapability, op);
    if (failed(l2Policy))
      return failure();
    Value l2PolicyReg = *l2Policy;

    int rank = op.getCoord().size();
    Value pred = adaptor.getPred();
    // One elected thread of warp 0 of the CTA, or of the warp-specialized
    // partition, issues the prefetch.
    int warpSize = ttg::TritonGPUDialect::getThreadsPerWarp(
        op->getParentOfType<ModuleOp>());
    Value id = getThreadId(rewriter, loc);
    pred = b.and_(pred, b.icmp_ult(id, b.i32_val(warpSize)));
    pred = b.and_(pred, LLVM::NVIDIA::createElectPredicate(loc, rewriter));

    SmallVector<Value> coords(llvm::reverse(adaptor.getCoord()));
    emitPredicated(rewriter, loc, pred, {}, [&] {
      NVVM::CpAsyncBulkTensorPrefetchOp::create(
          rewriter, loc, adaptor.getDesc(), coords, /*im2colOffsets=*/{},
          NVVM::TMALoadModeAttr::get(rewriter.getContext(),
                                     NVVM::TMALoadMode::TILE),
          l2PolicyReg);
      return SmallVector<Value>{};
    });

    rewriter.eraseOp(op);
    return success();
  }

private:
  int computeCapability;
};

struct PrefetchOpConversion
    : public ConvertOpToLLVMPattern<triton::nvidia_gpu::PrefetchOp> {
  PrefetchOpConversion(LLVMTypeConverter &converter, int computeCapability,
                       PatternBenefit benefit)
      : ConvertOpToLLVMPattern(converter, benefit),
        computeCapability(computeCapability) {}

  LogicalResult
  matchAndRewrite(triton::nvidia_gpu::PrefetchOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = op.getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    auto voidTy = void_ty(op->getContext());

    Value llPtr = adaptor.getPtr();
    Value llMask = adaptor.getMask();

    auto ptrElems = unpackLLElements(loc, llPtr, rewriter);
    SmallVector<Value> maskElems;
    if (llMask)
      maskElems = unpackLLElements(loc, llMask, rewriter);

    auto cacheLevel = NVVM::PrefetchCacheLevelAttr::get(
        rewriter.getContext(), op.getCache() == triton::CacheModifier::CA
                                   ? NVVM::PrefetchCacheLevel::L1
                                   : NVVM::PrefetchCacheLevel::L2);

    for (size_t i = 0; i < ptrElems.size(); ++i) {
      Value mask = maskElems.empty() ? Value() : maskElems[i];
      emitPredicated(rewriter, loc, mask, {}, [&] {
        NVVM::PrefetchOp::create(rewriter, loc, cacheLevel,
                                 /*evictPriority=*/nullptr, ptrElems[i],
                                 /*predicate=*/Value(), /*tensormap=*/nullptr);
        return SmallVector<Value>{};
      });
    }

    rewriter.eraseOp(op);
    return success();
  }

private:
  int computeCapability;
};

LogicalResult
convertTMAStoreLikeOp(Operation *op, const TypeConverter *typeConverter,
                      ConversionPatternRewriter &rewriter, Value tmaPtr,
                      ttg::MemDescType srcTy, Value src, ValueRange coords,
                      const std::string &tmaInst, Value l2Policy = {}) {
  auto loc = op->getLoc();
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  Type llvmElemTy = typeConverter->convertType(srcTy.getElementType());
  auto dstMemObj =
      LLVM::getSharedMemoryObjectFromStruct(loc, src, llvmElemTy, rewriter);
  Value dstBase = dstMemObj.getShmemAffineBase(loc, rewriter, srcTy);
  auto voidTy = void_ty(op->getContext());
  auto id = getThreadId(rewriter, loc);
  // Select just one thread for the TMA copy. This also helps the compiler to
  // figure out that the op is uniform.
  Value pred = LLVM::NVIDIA::createElectPredicate(loc, rewriter);

  auto mod = op->getParentOfType<ModuleOp>();
  int numWarps = ttg::lookupNumWarps(op);
  int warpSize = ttg::TritonGPUDialect::getThreadsPerWarp(mod);
  Value warpID = mlir::triton::gpu::WarpIdOp::create(rewriter, loc);

  auto rank = coords.size();

  auto msgToPackedOffset =
      getMsgToPackedOffsetLayout(srcTy, ttg::TMAMode::Tiled);
  auto smemLayout = ttg::toLinearLayout(srcTy);
  bool mixedRadixPlan = !msgToPackedOffset.isRadix2();
  auto msgToShared = mixedRadixPlan
                         ? smemLayout.pseudoinvert()
                         : msgToPackedOffset.invertAndCompose(smemLayout);
  auto msgToOffset = getMsgToUnpackedOffsetLayout(msgToPackedOffset, srcTy);

  auto ctx = op->getContext();
  auto kMsg = str_attr("msg");
  auto kBlock = str_attr("block");
  auto numCopies = msgToOffset.getInDimSize(kMsg);
  auto zero = b.i32_val(0);
  auto ctaId = nvgpu::ClusterCTAIdOp::create(rewriter, loc);
  uint32_t maskCGABroadcast = smemLayout.getFreeVariableMasks().lookup(kBlock);
  if (maskCGABroadcast != 0) {
    // Stores and reductions operate from CTA-local shared memory, so if the
    // source tile is broadcast across CTAs only the lead CTA should issue the
    // TMA message.
    Value ctaIdInGroup = b.and_(ctaId, b.i32_val(maskCGABroadcast));
    pred = b.and_(pred, b.icmp_eq(ctaIdInGroup, zero));
  }

  for (int copyIdx = 0; copyIdx < numCopies; copyIdx += numWarps) {
    int numWarpsToCopy = std::min(numCopies - copyIdx, numWarps);
    if (numWarpsToCopy == 1)
      warpID = b.i32_val(0);
    Value boxPred =
        b.and_(pred, b.icmp_ult(id, b.i32_val(numWarpsToCopy * warpSize)));
    ::mlir::triton::PTXBuilder ptxBuilderTMA;
    Type elemPtrTy = ptr_ty(rewriter.getContext(), 3);
    Value copyIdxVal = b.add(warpID, b.i32_val(copyIdx));
    Value shMemOffset =
        applyMsgToShared(loc, rewriter, msgToShared,
                         mixedRadixPlan ? &msgToPackedOffset : nullptr,
                         copyIdxVal, ctaId)[0]
            .second;
    Value shMemPtr = b.gep(elemPtrTy, llvmElemTy, dstBase, shMemOffset);
    SmallVector<PTXBuilder::Operand *> operands = {
        ptxBuilderTMA.newOperand(boxPred, "b"),
        ptxBuilderTMA.newOperand(tmaPtr, "l")};

    auto offsets = applyLinearLayout(loc, rewriter, msgToOffset,
                                     {{kMsg, copyIdxVal}, {kBlock, ctaId}});
    for (int i = 0; i < rank; i++) {
      Value coord = coords[rank - i - 1];
      if (i < offsets.size())
        coord = b.add(coord, offsets[offsets.size() - i - 1].second);
      operands.push_back(ptxBuilderTMA.newOperand(coord, "r"));
    }
    operands.push_back(ptxBuilderTMA.newOperand(shMemPtr, "r"));
    if (l2Policy)
      operands.push_back(ptxBuilderTMA.newOperand(l2Policy, "l"));
    auto &tma = *ptxBuilderTMA.create(tmaInst);
    tma(operands, /*onlyAttachMLIRArgs=*/true);
    ptxBuilderTMA.launch(rewriter, loc, voidTy);
  }

  // TODO: Separate the syncronizations operations into separate TTGIR ops to
  // be able to schedule them at the high level.
  NVVM::CpAsyncBulkCommitGroupOp::create(rewriter, loc);

  if (op->getNumResults() > 0) {
    // The token is a dummy i32 value; it only exists for SSA linkage at the
    // TTGIR level and is consumed by TMAStoreTokenWaitOp.
    Value dummy = LLVM::ConstantOp::create(rewriter, loc, rewriter.getI32Type(),
                                           rewriter.getI32IntegerAttr(0));
    rewriter.replaceOp(op, dummy);
  } else {
    rewriter.eraseOp(op);
  }
  return success();
};

struct AsyncTMACopyLocalToGlobalOpConversion
    : public ConvertOpToLLVMPattern<
          triton::nvidia_gpu::AsyncTMACopyLocalToGlobalOp> {
  AsyncTMACopyLocalToGlobalOpConversion(LLVMTypeConverter &converter,
                                        int computeCapability,
                                        PatternBenefit benefit)
      : ConvertOpToLLVMPattern(converter, benefit),
        computeCapability(computeCapability) {}

  int computeCapability;

  LogicalResult
  matchAndRewrite(triton::nvidia_gpu::AsyncTMACopyLocalToGlobalOp op,
                  OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto descTy = op.getDesc().getType();
    auto layout = cast<ttg::NVMMASharedEncodingAttr>(descTy.getSharedLayout());
    if (computeCapability != 103 && layout.isPaddedFp6() &&
        ttng::getTMABlockShape(descTy, /*packedSize=*/false,
                               ttg::TMAMode::Tiled)
                .back() == 64)
      return op.emitOpError("64-value FP6 TMA stores require SM103");
    auto l2Policy = createTMACachePolicy(op, op.getCachePolicyAttr(), rewriter,
                                         computeCapability, 90);
    if (failed(l2Policy))
      return failure();
    std::ostringstream tmaInst;
    auto rank = op.getCoord().size();
    tmaInst << "@$0 cp.async.bulk.tensor." << rank;
    tmaInst << "d.global.shared::cta.bulk_group";
    if (*l2Policy)
      tmaInst << ".L2::cache_hint";
    tmaInst << " [$1, {";
    int operandIdx = 2;
    for (int i = 0; i < rank; i++) {
      tmaInst << "$" << operandIdx++;
      if (i != rank - 1)
        tmaInst << ", ";
    }
    tmaInst << "}], [$" << (operandIdx++) << "]";
    if (*l2Policy)
      tmaInst << ", $" << operandIdx++;
    tmaInst << ";";
    return convertTMAStoreLikeOp(op, typeConverter, rewriter, adaptor.getDesc(),
                                 op.getSrc().getType(), adaptor.getSrc(),
                                 adaptor.getCoord(), tmaInst.str(), *l2Policy);
  }
};

struct AsyncTMAReduceOpConversion
    : public ConvertOpToLLVMPattern<triton::nvidia_gpu::AsyncTMAReduceOp> {
  AsyncTMAReduceOpConversion(LLVMTypeConverter &converter,
                             int computeCapability, PatternBenefit benefit)
      : ConvertOpToLLVMPattern(converter, benefit),
        computeCapability(computeCapability) {}

  LogicalResult
  matchAndRewrite(triton::nvidia_gpu::AsyncTMAReduceOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = op->getLoc();

    // Create L2 cache policy register if eviction policy is specified
    CachePolicy policy;
    policy.legacy = op.getEvict();
    FailureOr<Value> l2Policy =
        createCachePolicy(policy, rewriter, loc, computeCapability, op);
    if (failed(l2Policy))
      return failure();
    Value l2PolicyReg = *l2Policy;

    std::ostringstream tmaInst;
    auto rank = op.getCoord().size();
    auto kind = stringifyDescriptorReduceKind(op.getKind());
    tmaInst << "@$0 cp.reduce.async.bulk.tensor." << rank;
    tmaInst << "d.global.shared::cta." << kind.str() << ".bulk_group";
    // Add L2 cache hint modifier if eviction policy is specified
    if (l2PolicyReg)
      tmaInst << ".L2::cache_hint";
    tmaInst << " [$1, {";
    int operandIdx = 2;
    for (int i = 0; i < rank; i++) {
      tmaInst << "$" << operandIdx++;
      if (i != rank - 1)
        tmaInst << ", ";
    }
    tmaInst << "}], [$" << (operandIdx++) << "]";
    // Add L2 cache policy operand placeholder if specified
    if (l2PolicyReg)
      tmaInst << ", $" << (operandIdx++);
    tmaInst << ";";
    return convertTMAStoreLikeOp(
        op, typeConverter, rewriter, adaptor.getDesc(), op.getSrc().getType(),
        adaptor.getSrc(), adaptor.getCoord(), tmaInst.str(), l2PolicyReg);
  }

private:
  int computeCapability;
};

// Iterates groups of four consecutive x-offset entries and their column
// messages. Calls callback(pred, shMemPtr, targetCTA, yOffset, xOffsets) for
// each message.
static void iterateGatherScatterIndices(
    Operation *op, ConversionPatternRewriter &rewriter,
    const TypeConverter &typeConverter,
    mlir::TypedValue<RankedTensorType> xCoords,
    mlir::TypedValue<ttg::MemDescType> smem, Value smemObjValue,
    Value xOffsetsValue, Value yOffsetValue, Value pred,
    function_ref<void(Value, Value, Value, Value, ArrayRef<Value>)> callback) {
  MLIRContext *ctx = op->getContext();
  Location loc = op->getLoc();
  auto b = TritonLLVMOpBuilder(loc, rewriter);

  StringAttr kDim1 = str_attr("dim1");
  StringAttr kMsg = str_attr("msg");
  StringAttr kRegister = str_attr("register");
  StringAttr kLane = str_attr("lane");
  StringAttr kWarp = str_attr("warp");
  StringAttr kBlock = str_attr("block");

  auto layouts =
      ttng::getTMAGatherScatterLayouts(xCoords.getType(), smem.getType());
  auto &msgToOffset = layouts.messageToPackedOffset;
  auto &msgToShared = layouts.messageToShared;
  unsigned numMessagesPerRow = layouts.numMessagesPerRow;
  unsigned msgSize = layouts.messageSize;
  unsigned warpMask = layouts.warpBroadcastMask;

  auto smemType = smem.getType();
  Type llvmElemTy = typeConverter.convertType(smemType.getElementType());
  auto smemObj = LLVM::getSharedMemoryObjectFromStruct(loc, smemObjValue,
                                                       llvmElemTy, rewriter);
  bool crossCTA =
      LLVM::SharedMemoryObject::getMaskSpanOffsetsAndBlocks(smemType).second;

  Value warpId = mlir::triton::gpu::WarpIdOp::create(rewriter, loc);
  Value blockId = nvgpu::ClusterCTAIdOp::create(rewriter, loc);
  auto ctaOffsets = applyLinearLayout(
      loc, rewriter, msgToOffset, {{kMsg, b.i32_val(0)}, {kBlock, blockId}});
  assert(ctaOffsets.size() == 2 && ctaOffsets.back().first == kDim1);
  yOffsetValue = b.add(yOffsetValue, ctaOffsets.back().second);

  // Mask out warps with redundant x offsets.
  pred = b.and_(pred,
                b.icmp_eq(b.i32_val(0), b.and_(warpId, b.i32_val(warpMask))));
  // Select one thread in each warp to issue the gather4 messages.
  pred = b.and_(pred, LLVM::NVIDIA::createElectPredicate(loc, rewriter));

  SmallVector<Value> xOffsets =
      unpackUniqueTensorElements(loc, xOffsetsValue, rewriter);
  // Lane ID doesn't matter.
  Value laneId = b.i32_val(0);
  for (auto regId : seq<unsigned>(0, xOffsets.size(), 4)) {
    Value regIdVal = b.i32_val(regId);

    for (auto msgId : llvm::seq(numMessagesPerRow)) {
      Value msgIdVal = b.i32_val(msgId);

      auto result = applyLinearLayout(loc, rewriter, msgToShared,
                                      {{kRegister, regIdVal},
                                       {kLane, laneId},
                                       {kWarp, warpId},
                                       {kBlock, blockId},
                                       {kMsg, msgIdVal}});
      assert(result.size() == 2 && result.front().first == "offset" &&
             result.back().first == "block");
      auto [shMemPtr, targetCTA] = materializeLocalAddrs(
          loc, smemType, smemObj, llvmElemTy,
          {{result.front().second, result.back().second}}, rewriter)[0];
      if (crossCTA) {
        shMemPtr = NVVM::MapaOp::create(rewriter, loc, ptr_ty(ctx, 7), shMemPtr,
                                        targetCTA);
      }
      Value yOffset = b.add(yOffsetValue, b.i32_val(msgId * msgSize));

      callback(pred, shMemPtr, targetCTA, yOffset,
               ArrayRef(xOffsets).slice(regId, 4));
    };
  }
}

struct AsyncTMAGatherOpConversion
    : public ConvertOpToLLVMPattern<triton::nvidia_gpu::AsyncTMAGatherOp> {
  AsyncTMAGatherOpConversion(LLVMTypeConverter &converter,
                             int computeCapability, PatternBenefit benefit)
      : ConvertOpToLLVMPattern(converter, benefit),
        computeCapability(computeCapability) {}

  int computeCapability;

  LogicalResult
  matchAndRewrite(triton::nvidia_gpu::AsyncTMAGatherOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override;
};

LogicalResult AsyncTMAGatherOpConversion::matchAndRewrite(
    triton::nvidia_gpu::AsyncTMAGatherOp op, OpAdaptor adaptor,
    ConversionPatternRewriter &rewriter) const {
  auto l2Policy = createTMACachePolicy(op, op.getCachePolicyAttr(), rewriter,
                                       computeCapability, 100);
  if (failed(l2Policy))
    return failure();
  Location loc = op.getLoc();
  auto b = TritonLLVMOpBuilder(loc, rewriter);

  LLVM::LLVMVoidType voidTy = void_ty(op->getContext());
  auto barrierTy = op.getBarrier().getType();
  auto barrierMemObj = LLVM::getSharedMemoryObjectFromStruct(
      loc, adaptor.getBarrier(),
      typeConverter->convertType(barrierTy.getElementType()), rewriter);

  auto kBlock = StringAttr::get(op.getContext(), "block");
  bool multicast = op.getMulticast();
  Value pred = adaptor.getPred();
  uint32_t maskCGABroadcast = 0;
  if (multicast) {
    maskCGABroadcast = ttg::toLinearLayout(op.getResult().getType())
                           .getFreeVariableMasks()
                           .lookup(kBlock);
    Value ctaId = nvgpu::ClusterCTAIdOp::create(rewriter, loc);
    Value ctaIdInGroup = b.and_(ctaId, b.i32_val(maskCGABroadcast));
    pred = b.and_(pred, b.icmp_eq(ctaIdInGroup, b.i32_val(0)));
  }

  Value barrierPtr = barrierMemObj.getBase();
  bool crossCTABarrier =
      toLinearLayout(barrierTy).getFreeVariableMasks().lookup(kBlock) != 0;
  if (crossCTABarrier) {
    barrierPtr =
        LLVM::NVIDIA::getLeaderAddress(loc, rewriter, barrierPtr, barrierTy);
  }
  bool crossCTA = LLVM::SharedMemoryObject::getMaskSpanOffsetsAndBlocks(
                      op.getResult().getType())
                      .second;

  std::string ctaGroup;
  if (getModuleTwoCTAs(op)) {
    auto oneCTACGALayout = ttg::CGAEncodingAttr::get1DLayout(
        op->getContext(), ttg::lookupNumCTAs(op));
    bool oneCTABarrier =
        getCGALayout(barrierTy.getEncoding()) == oneCTACGALayout;
    ctaGroup = oneCTABarrier ? ".cta_group::1" : ".cta_group::2";
  }
  if (crossCTA)
    ctaGroup = ".cta_group::2";

  // Callback to generate the gather4 instruction.
  auto callback = [&](Value pred, Value shMemPtr, Value targetCTA,
                      Value yOffset, ArrayRef<Value> xOffsets) {
    bool clusterScope =
        multicast || crossCTA || (crossCTABarrier && !getModuleTwoCTAs(op));
    // NVVM's shared::cta form has no cta_group operand.
    if (!clusterScope && !ctaGroup.empty()) {
      std::string tmaInst = "@$0 cp.async.bulk.tensor.2d.tile::gather4" +
                            ctaGroup +
                            ".shared::cta.global.mbarrier::complete_tx::bytes";
      if (*l2Policy)
        tmaInst += ".L2::cache_hint";
      tmaInst += " [$1], [$2, {$3, $4, $5, $6, $7}], [$8]";
      if (*l2Policy)
        tmaInst += ", $9";
      tmaInst += ";";
      PTXBuilder ptxBuilder;
      SmallVector<PTXBuilder::Operand *, 9> operands{
          ptxBuilder.newOperand(pred, "b"),
          ptxBuilder.newOperand(shMemPtr, "r"),
          ptxBuilder.newOperand(adaptor.getDesc(), "l"),
          ptxBuilder.newOperand(yOffset, "r")};
      for (Value xOffset : xOffsets)
        operands.push_back(ptxBuilder.newOperand(xOffset, "r"));
      operands.push_back(ptxBuilder.newOperand(barrierPtr, "r"));
      if (*l2Policy)
        operands.push_back(ptxBuilder.newOperand(*l2Policy, "l"));
      auto &tma = *ptxBuilder.create(tmaInst);
      tma(operands, /*attachOnlyMLIRArgs=*/true);
      ptxBuilder.launch(rewriter, loc, voidTy);
      return;
    }
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    Value dst = shMemPtr;
    if (clusterScope &&
        cast<LLVM::LLVMPointerType>(dst.getType()).getAddressSpace() != 7)
      dst = b.inttoptr(ptr_ty(rewriter.getContext(), 7),
                       Value(b.ptrtoint(i32_ty, dst)));
    // The intrinsic takes the barrier as a shared::cta pointer; a barrier
    // mapped into the cluster window keeps the same 32-bit address.
    Value mbar = barrierPtr;
    if (cast<LLVM::LLVMPointerType>(mbar.getType()).getAddressSpace() != 3)
      mbar = b.inttoptr(ptr_ty(rewriter.getContext(), 3),
                        Value(b.ptrtoint(i32_ty, mbar)));
    SmallVector<Value> coords{yOffset};
    llvm::append_range(coords, xOffsets);
    Value mask;
    if (multicast) {
      mask = LLVM::NVIDIA::createMulticastMask(loc, rewriter, maskCGABroadcast,
                                               targetCTA);
      // The PTX operand is a 16-bit CTA mask.
      if (!mask.getType().isInteger(16))
        mask = b.trunc(i16_ty, mask);
    }
    NVVM::CTAGroupKindAttr group;
    if (!ctaGroup.empty())
      group = NVVM::CTAGroupKindAttr::get(rewriter.getContext(),
                                          ctaGroup == ".cta_group::1"
                                              ? NVVM::CTAGroupKind::CTA_1
                                              : NVVM::CTAGroupKind::CTA_2);
    Value policy = *l2Policy;
    emitPredicated(rewriter, loc, pred, {}, [&]() -> SmallVector<Value> {
      NVVM::CpAsyncBulkTensorGlobalToSharedClusterOp::create(
          rewriter, loc, dst, adaptor.getDesc(), coords, mbar,
          /*im2colOffsets=*/{}, mask, policy, NVVM::TMALoadMode::TILE_GATHER4,
          /*isCTAOnly=*/!clusterScope, group, /*predicate=*/Value());
      return {};
    });
  };

  iterateGatherScatterIndices(op, rewriter, *getTypeConverter(),
                              op.getXOffsets(), op.getResult(),
                              adaptor.getResult(), adaptor.getXOffsets(),
                              adaptor.getYOffset(), pred, callback);

  rewriter.eraseOp(op);
  return success();
}

struct AsyncTMAScatterOpConversion
    : public ConvertOpToLLVMPattern<triton::nvidia_gpu::AsyncTMAScatterOp> {
  AsyncTMAScatterOpConversion(LLVMTypeConverter &converter,
                              int computeCapability, PatternBenefit benefit)
      : ConvertOpToLLVMPattern(converter, benefit),
        computeCapability(computeCapability) {}

  int computeCapability;

  LogicalResult
  matchAndRewrite(triton::nvidia_gpu::AsyncTMAScatterOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override;
};

LogicalResult AsyncTMAScatterOpConversion::matchAndRewrite(
    triton::nvidia_gpu::AsyncTMAScatterOp op, OpAdaptor adaptor,
    ConversionPatternRewriter &rewriter) const {
  auto l2Policy = createTMACachePolicy(op, op.getCachePolicyAttr(), rewriter,
                                       computeCapability, 100);
  if (failed(l2Policy))
    return failure();
  Location loc = op.getLoc();
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  auto kBlock = StringAttr::get(op.getContext(), "block");
  Value pred = b.true_val();
  uint32_t maskCGABroadcast = ttg::toLinearLayout(op.getSrc().getType())
                                  .getFreeVariableMasks()
                                  .lookup(kBlock);
  if (maskCGABroadcast != 0) {
    // `scatter4` only reads from the current CTA's shared memory, so if the
    // source is broadcast across CTAs only the lead CTA should issue it.
    Value ctaId = nvgpu::ClusterCTAIdOp::create(rewriter, loc);
    Value ctaIdInGroup = b.and_(ctaId, b.i32_val(maskCGABroadcast));
    pred = b.icmp_eq(ctaIdInGroup, b.i32_val(0));
  }

  // Callback to generate the scatter4 instruction.
  auto callback = [&](Value pred, Value shMemPtr, Value, Value yOffset,
                      ArrayRef<Value> xOffsets) {
    SmallVector<Value> coords{yOffset};
    llvm::append_range(coords, xOffsets);
    Value policy = *l2Policy;
    emitPredicated(rewriter, loc, pred, {}, [&]() -> SmallVector<Value> {
      NVVM::CpAsyncBulkTensorSharedCTAToGlobalOp::create(
          rewriter, loc, adaptor.getDesc(), shMemPtr, coords, policy,
          NVVM::TMAStoreModeAttr::get(rewriter.getContext(),
                                      NVVM::TMAStoreMode::TILE_SCATTER4),
          /*predicate=*/Value());
      return {};
    });
  };

  iterateGatherScatterIndices(op, rewriter, *getTypeConverter(),
                              op.getXOffsets(), op.getSrc(), adaptor.getSrc(),
                              adaptor.getXOffsets(), adaptor.getYOffset(), pred,
                              callback);

  // TODO: Separate the syncronizations operations into separate TTGIR ops to
  // be able to schedule them at the high level.
  NVVM::CpAsyncBulkCommitGroupOp::create(rewriter, loc);

  rewriter.eraseOp(op);
  return success();
}

struct AsyncCopyMbarrierArriveOpConversion
    : public ConvertOpToLLVMPattern<ttng::AsyncCopyMbarrierArriveOp> {
  using ConvertOpToLLVMPattern<
      ttng::AsyncCopyMbarrierArriveOp>::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(ttng::AsyncCopyMbarrierArriveOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = op.getLoc();
    auto noinc = op.getNoIncrement();
    auto barrierMemObj = LLVM::getSharedMemoryObjectFromStruct(
        loc, adaptor.getBarrier(),
        typeConverter->convertType(op.getBarrier().getType().getElementType()),
        rewriter);
    NVVM::CpAsyncMBarrierArriveOp::create(rewriter, loc,
                                          barrierMemObj.getBase(), noinc);
    op->erase();
    return success();
  }
};

struct AsyncWaitOpConversion
    : public ConvertOpToLLVMPattern<triton::gpu::AsyncWaitOp> {
  using ConvertOpToLLVMPattern<
      triton::gpu::AsyncWaitOp>::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(triton::gpu::AsyncWaitOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = op.getLoc();
    auto num = op->getAttrOfType<IntegerAttr>("num");
    NVVM::CpAsyncWaitGroupOp::create(rewriter, loc, num);

    // Drop the result token.
    TritonLLVMOpBuilder b(loc, rewriter);
    rewriter.replaceOp(op, b.i32_val(0));
    return success();
  }
};

struct AsyncCommitGroupOpConversion
    : public ConvertOpToLLVMPattern<triton::gpu::AsyncCommitGroupOp> {
  using ConvertOpToLLVMPattern<
      triton::gpu::AsyncCommitGroupOp>::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(triton::gpu::AsyncCommitGroupOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = op.getLoc();
    NVVM::CpAsyncCommitGroupOp::create(rewriter, loc);

    // Drop the result token.
    TritonLLVMOpBuilder b(loc, rewriter);
    rewriter.replaceOp(op, b.i32_val(0));
    return success();
  }
};

struct AsyncStoreOpConversion
    : public ConvertOpToLLVMPattern<triton::nvidia_gpu::AsyncStoreOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(triton::nvidia_gpu::AsyncStoreOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = op.getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    auto voidTy = void_ty(op->getContext());

    // Get shared memory pointer for src
    auto srcTy = op.getSrc().getType();
    Type llvmElemTy = typeConverter->convertType(srcTy.getElementType());
    auto srcMemObj = LLVM::getSharedMemoryObjectFromStruct(
        loc, adaptor.getSrc(), llvmElemTy, rewriter);
    Value srcBase = srcMemObj.getBase();

    Value dstPtr = adaptor.getDst();
    Value size = adaptor.getSize();

    // Auto-generate predicate: threadIdx.x == 0
    Value tid = getThreadId(rewriter, loc);
    Value pred = b.icmp_eq(tid, b.i32_val(0));

    // @pred cp.async.bulk.global.shared::cta.bulk_group [$1], [$2], $3;
    // or, for a reduction (no tensor map):
    // @pred cp.reduce.async.bulk.global.shared::cta.bulk_group.<op>.<type> ...
    std::string inst = "@$0 cp.async.bulk.global.shared::cta.bulk_group";
    auto kind = op.getStoreReduce();
    if (kind != triton::DescriptorReduceKind::NONE) {
      FailureOr<std::string> ptxType =
          triton::nvidia_gpu::AsyncStoreOp::getReducePtxType(
              kind, srcTy.getElementType(), op.getStoreReduceSigned());
      if (failed(ptxType))
        return op.emitOpError("unsupported bulk reduction");
      inst = "@$0 cp.reduce.async.bulk.global.shared::cta.bulk_group." +
             stringifyDescriptorReduceKind(kind).str() + "." + *ptxType;
    }
    inst += " [$1], [$2], $3;";
    ::mlir::triton::PTXBuilder ptxBuilder;
    auto &bulkCopy = *ptxBuilder.create<>(inst);
    bulkCopy(
        {ptxBuilder.newOperand(pred, "b"), ptxBuilder.newOperand(dstPtr, "l"),
         ptxBuilder.newOperand(srcBase, "r"), ptxBuilder.newOperand(size, "r")},
        /*onlyAttachMLIRArgs=*/true);
    ptxBuilder.launch(rewriter, loc, voidTy);

    // Emit commit group so completion can be tracked via wait_group
    NVVM::CpAsyncBulkCommitGroupOp::create(rewriter, loc);

    rewriter.eraseOp(op);
    return success();
  }
};

struct TMAStoreWaitOpConversion
    : public ConvertOpToLLVMPattern<triton::nvidia_gpu::TMAStoreWaitOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(triton::nvidia_gpu::TMAStoreWaitOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    rewriter.replaceOpWithNewOp<NVVM::CpAsyncBulkWaitGroupOp>(
        op, op.getPendingsAttr(), op.getReadOnlyAttr());
    return success();
  }
};

} // namespace

void mlir::triton::NVIDIA::populateLoadStoreOpToLLVMPatterns(
    LLVMTypeConverter &typeConverter, const TargetInfo &targetInfo,
    int computeCapability, RewritePatternSet &patterns,
    ModuleAxisInfoAnalysis &axisInfoAnalysis, PatternBenefit benefit) {
  patterns.add<AsyncCopyGlobalToLocalOpConversion, AtomicCASOpConversion,
               AtomicRMWOpConversion>(typeConverter, targetInfo,
                                      axisInfoAnalysis, benefit);
  patterns.add<AsyncBulkCopyGlobalToLocalOpConversion,
               AsyncBulkCopyLocalToGlobalOpConversion>(typeConverter,
                                                       targetInfo, benefit);
  patterns.add<LoadOpConversion, StoreOpConversion>(
      typeConverter, targetInfo, computeCapability, axisInfoAnalysis, benefit);
  patterns.add<AsyncCommitGroupOpConversion, AsyncWaitOpConversion,
               AsyncCopyMbarrierArriveOpConversion>(typeConverter, benefit);
  patterns.add<AsyncTMACopyGlobalToLocalOpConversion,
               AsyncTMACopyLocalToGlobalOpConversion,
               AsyncTMAGatherOpConversion, AsyncTMAScatterOpConversion>(
      typeConverter, computeCapability, benefit);
  patterns.add<AsyncTMAPrefetchOpConversion, PrefetchOpConversion>(
      typeConverter, computeCapability, benefit);
  patterns.add<AsyncTMAReduceOpConversion>(typeConverter, computeCapability,
                                           benefit);
  patterns.add<TMAStoreWaitOpConversion, AsyncStoreOpConversion>(typeConverter,
                                                                 benefit);
}
