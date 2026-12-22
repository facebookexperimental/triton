#include "AsyncUtility.h"
#include "AtomicRMWOpsEmitter.h"
#include "BufferOpsEmitter.h"
#include "Dialect/TritonAMDGPU/IR/Dialect.h"
#include "PatternTritonGPUOpToLLVM.h"
#include "TDMUtility.h"
#include "TargetInfo.h"
#include "Utility.h"
#include "mlir/Conversion/LLVMCommon/TypeConverter.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/Transforms/DialectConversion.h"
#include "triton/Analysis/Utility.h"
#include "triton/Conversion/TritonGPUToLLVM/Utility.h"
#include "triton/Dialect/Triton/IR/Types.h"
#include "triton/Dialect/TritonGPU/IR/Attributes.h"
#include "triton/Dialect/TritonGPU/Transforms/Utility.h"
#include "triton/Tools/LayoutUtils.h"

using namespace mlir;
using namespace mlir::triton::gpu;

using ::mlir::LLVM::AMD::getVectorSize;
using ::mlir::LLVM::AMD::llLoad;
using ::mlir::LLVM::AMD::llStore;
using ::mlir::triton::AMD::TargetInfo;
using ::mlir::triton::gpu::getTotalElemsPerThread;
using triton::amdgpu::ISAFamily;

namespace {

Value emitCtaMulticastMaskIfSupported(RewriterBase &rewriter, Location loc,
                                      const AMD::TargetInfo &targetInfo,
                                      const LinearLayout &layout,
                                      Value ctaId = Value()) {
  if (!targetInfo.supportsMulticast())
    return Value();
  if (!ctaId)
    ctaId = targetInfo.getClusterCTAId(rewriter, loc);
  return LLVM::AMD::emitCtaMulticastMask(
      rewriter, loc, ctaId, layout, targetInfo.getMaxMulticastMaskPopcount());
}

// Returns the shared memory base of a TDM access, i.e. the allocation base
// advanced by the subview's offset. TDM lowerings pad the offsets they add to
// this base, so the subview's offset is padded separately, which is exact
// because the memdesc_subslice verifier keeps it bitwise disjoint from them.
Value getTDMSharedMemoryBase(Location loc, RewriterBase &rewriter,
                             const LLVM::SharedMemoryObject &smemObj,
                             MemDescType memDescTy) {
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  Value offset = smemObj.getShmemOffset(loc, rewriter, memDescTy);
  offset =
      applyPadding(loc, rewriter, offset,
                   getPaddedSharedShifts(memDescTy.getEncoding(),
                                         memDescTy.getElementTypeBitWidth(),
                                         /*offsetInBytes=*/false));
  Value base = smemObj.getBase();
  return b.gep(base.getType(), smemObj.getBaseElemType(), base, offset);
}

// Partitioned layouts take one base per partition; the TDM verifiers reject
// subviews of them.
SmallVector<Value>
getTDMSharedMemoryBases(Location loc, RewriterBase &rewriter,
                        const LLVM::SharedMemoryObject &smemObj,
                        MemDescType memDescTy) {
  if (isa<PartitionedSharedEncodingAttr>(memDescTy.getEncoding()))
    return llvm::to_vector(smemObj.getBases());
  return {getTDMSharedMemoryBase(loc, rewriter, smemObj, memDescTy)};
}

// TDM addresses shared memory through the layout of the whole allocation, with
// one dimension per descriptor dimension. Restore leading unit dimensions for
// rank-reducing accesses. The verifiers require pipeline buffers to be selected
// before the transfer.
triton::LinearLayout getTDMSharedLayout(MemDescType memDescTy, int rank) {
  triton::LinearLayout layout = toLinearLayoutIgnoringPadding(memDescTy);
  assert(layout.getNumOutDims() <= rank &&
         "TDM verifiers reject allocations of higher rank than the descriptor");
  SmallVector<int64_t> shape(rank - layout.getNumOutDims(), 1);
  llvm::append_range(shape, layout.getOutDimSizes());
  return triton::reshapeLayout(memDescTy.getContext(), layout, shape);
}

std::optional<const char *> getAMDGPUMemScopeStr(MemSyncScope scope) {
  switch (scope) {
  case MemSyncScope::GPU:
    return "agent";
  case MemSyncScope::CTA:
    return "workgroup";
  // The default AMDHSA LLVM Sync Scope is "system", so no string is
  // provided here
  case MemSyncScope::SYSTEM:
  default:
    return "";
  }
}

std::pair<bool, bool> getOrderingFlags(MemSemantic memOrdering) {
  bool emitReleaseFence = false;
  bool emitAcquireFence = false;
  switch (memOrdering) {
  case MemSemantic::RELAXED:
    // In this case, no memory fences are needed
    break;
  case MemSemantic::RELEASE:
    emitReleaseFence = true;
    break;
  case MemSemantic::ACQUIRE:
    emitAcquireFence = true;
    break;
  case MemSemantic::ACQUIRE_RELEASE:
    emitAcquireFence = true;
    emitReleaseFence = true;
  default:
    // default == acq_rel, so we emit the same barriers
    emitAcquireFence = true;
    emitReleaseFence = true;
  }
  return {emitAcquireFence, emitReleaseFence};
}

LogicalResult emitFence(Operation *op, ConversionPatternRewriter &rewriter,
                        Location loc, MemSemantic memOrdering,
                        MemSyncScope memScope, bool preAtomic) {
  // This function emits an LLVM::FenceOp which will get lowered by the
  // LLVM backend to the right scope and ordering instructions, as
  // described in the "atomicrmw" entries for "global" address-space,
  // in the "AMDHSA Memory Model Code Sequences GFX942"
  // table in https://llvm.org/docs/AMDGPUUsage.html#memory-model-gfx942
  //
  // Triton supports three scopes for atomic access
  // 1. System
  // 2. GPU (default) ('Agent' for AMDGPU)
  // 3. CTA ('Workgroup' for AMDGPU)
  //
  // and 4 orderings
  // 1. Relaxed
  // 2. Acquire
  // 3. Release
  // 4. AcquireRelease
  //
  // The following table shows the scope and ordering instructions that
  // are emitted by this function for each combination of scope and ordering
  // for buffer-atomic instructions.
  //
  // Note: In the following comments, "[buffer-atomic_0.. buffer-atomic_n]"
  // represents a sequence of buffer-atomic instructions that are lowered from
  // a single tl.atomic_*
  //
  // Unordered(Relaxed):
  //   agent/workgroup: Instr seq: [buffer-atomic_0.. buffer-atomic_n]
  //                    No scope/ordering instrs are required.
  //   system: //TODO:
  // Acquire:
  //   workgroup: Instr seq: [buffer-atomic_0.. buffer-atomic_n]
  //              All waves in the workgroup use same L1 and L2.
  //              No scope/ordering instrs are required.
  //   agent: Instr seq: [buffer-atomic_0.. buffer-atomic_n],
  //                     s_waitcnt vmcnt(0), buffer_inv sc1=1
  //          Waves across an agent may use different L1 and L2.
  //          Atomic ops bypass L1 and operate on L2.
  //          s_waitcnt vmcnt(0) ensures that the atomicrmw has completed
  //          before invalidating the cache. buffer_inv sc1=1 will a) L1:
  //          invalidate cache b) L2: Invalidate non-coherently modified lines
  //          if multiple L2s are configured, NOP otherwise. This buffer_inv
  //          ensures that following loads do not see stale global values.
  //   system: //TODO:
  //
  // Release:
  //   workgroup: Instr seq: [buffer-atomic_0.. buffer-atomic_n]
  //              All waves in the workgroup use same L1 and L2 so all
  //              previous global writes of a waver are visible to all other
  //              waves in the workgroup. LDS operations for all waves are
  //              executed in a total global ordering and are observed by all
  //              waves in the workgroup. So LDS stores issued before the
  //              release will be visible to LDS loads after the read of the
  //              released buffer-atomic. So, swait_cnt lgkmcnt is not
  //              required.
  //   agent: Instr seq: buffer_wbl2 sc1=1, s_waitcnt vmcnt(0),
  //                     [buffer-atomic_0.. buffer-atomic_n]
  //          buffer_wbl2 sc1=1 ensures that dirtly L2 lines are visible to
  //          CUs that don't use the same L2.
  //          From SIMemoryLegalizer.cpp SIGfx940CacheControl::insertRelease:
  //            "Inserting a "S_WAITCNT vmcnt(0)" before is not required
  //             because the hardware does not reorder memory operations by
  //             the same wave with respect to a following "BUFFER_WBL2".
  //             The "BUFFER_WBL2" is guaranteed to initiate writeback of
  //             any dirty cache lines of earlier writes by the same wave.
  //             A "S_WAITCNT vmcnt(0)" is needed after to ensure the writeback
  //             has completed.""
  //   system: //TODO:
  //
  // AcquireRelease:
  //   Instr seq: Release scope/order insts,
  //              [buffer-atomic_0..buffer-atomic_n],
  //              Acquire scope/order instrs.
  //
  // LLVM::FenceOp lowering will emit the required cache ops and s_waitcnt
  // vmcnt(0) instrs

  auto [emitAcquireFence, emitReleaseFence] = getOrderingFlags(memOrdering);
  if (MemSyncScope::SYSTEM == memScope)
    return rewriter.notifyMatchFailure(
        op, "System memory scope is not supported for Buffer Atomic Ops");
  auto scopeStr = getAMDGPUMemScopeStr(memScope);
  if (!scopeStr)
    return rewriter.notifyMatchFailure(
        op, "Unsupported memory scope for Buffer Atomic Ops");

  StringAttr scope = mlir::StringAttr::get(loc.getContext(), *scopeStr);

  if (emitReleaseFence && preAtomic) {
    LLVM::FenceOp::create(rewriter, loc, TypeRange{},
                          LLVM::AtomicOrdering::release, scope);
  }

  if (emitAcquireFence && !preAtomic) {
    LLVM::FenceOp::create(rewriter, loc, TypeRange{},
                          LLVM::AtomicOrdering::acquire, scope);
  }
  return success();
}

Value emitRedundantThreadPredicateNonNull(
    const llvm::MapVector<StringAttr, int32_t> &freeVarMasks,
    ConversionPatternRewriter &rewriter, Location loc,
    const TargetInfo &targetInfo) {
  auto res =
      emitRedundantThreadPredicate(freeVarMasks, rewriter, loc, targetInfo);
  if (!res) {
    TritonLLVMOpBuilder b(loc, rewriter);
    return b.i1_val(true);
  }
  return res;
}

std::pair<Block *, Block *> emitBranch(RewriterBase &rewriter, Location loc,
                                       Value cond) {
  Block *currentBlock = rewriter.getInsertionBlock();
  Block *after = currentBlock->splitBlock(rewriter.getInsertionPoint());
  Block *body = rewriter.createBlock(after);
  rewriter.setInsertionPointToEnd(currentBlock);
  LLVM::CondBrOp::create(rewriter, loc, cond, body, after);
  rewriter.setInsertionPointToStart(body);
  LLVM::BrOp::create(rewriter, loc, after);
  rewriter.setInsertionPointToStart(body);
  return {body, after};
}

SmallVector<int32_t> getRegisterRadices(Type type) {
  if (auto tensorTy = dyn_cast<RankedTensorType>(type))
    return llvm::to_vector(toLinearLayout(tensorTy).getInputRadices(
        StringAttr::get(type.getContext(), "register")));
  return {};
}

bool isCanonicalRegisterIndex(unsigned index, unsigned freeVarMask,
                              ArrayRef<int32_t> radices) {
  for (int32_t radix : radices) {
    if ((freeVarMask & 1) && index % radix != 0)
      return false;
    index /= radix;
    freeVarMask >>= 1;
  }
  return true;
}

bool isRedundantThreadPredWarpUniform(
    const llvm::MapVector<StringAttr, int32_t> &masks, MLIRContext *ctx) {
  return masks.lookup(StringAttr::get(ctx, "lane")) == 0;
}

Value selectLdsAddressForPredicate(TritonLLVMOpBuilder &b, Value pred,
                                   Value shmemAddr) {
  Value outOfRangeAddress =
      b.inttoptr(shmemAddr.getType(), b.i32_val(0x7FFFFFFF));
  return b.select(pred, shmemAddr, outOfRangeAddress);
}

FailureOr<int32_t> getTDMCtrlBits(Operation *op, triton::CacheModifier cache,
                                  Attribute cachePolicy,
                                  std::optional<MemSyncScope> scope,
                                  bool isLoad, const TargetInfo &targetInfo) {
  // The verifier keeps cache modifier apart from the cache policy and scope.
  if (cache != triton::CacheModifier::NONE)
    return LLVM::AMD::getCtrlBitsForCacheModifierOnTarget(
        cache, triton::EvictionPolicy::NORMAL, isLoad, targetInfo);
  return LLVM::AMD::getBufferLoadStoreCtrlBits(op, cachePolicy, scope, isLoad,
                                               targetInfo);
}

// Contains some helper functions for both Load and Store conversions.
// The resource descriptor of a buffer op: the converted descriptor operand,
// or a default one built from a pointer base.
Value getResourceDescriptor(LLVM::AMD::BufferEmitter &bufferEmitter, Value base,
                            Value llBase) {
  if (isa<triton::amdgpu::BufferDescType>(base.getType()))
    return llBase;
  return bufferEmitter.createResourceDescriptor(llBase,
                                                /*numRecords=*/Value());
}

// A contiguity requirement says that each group of `contiguity` consecutive
// registers addresses contiguous elements. A kernel that chooses its register
// layout can guarantee that for registers that are not neighbours in the
// tensor (e.g. swizzled physical offsets in a linear layout); the TLX frontend
// marks that provenance, because the encoding alone does not carry it -- the
// compiler also chooses linear, slice, MFMA and dot-operand layouts. Every
// unmarked layout must itself hold that many contiguous elements per thread
// along its fastest dimension. Narrowing the requirement to the layout would
// not be a safe fallback: if the layout does not establish the promised
// register groups, a narrower group above one need not address contiguous
// elements either.
static LogicalResult checkContiguityRequirement(Operation *op,
                                                unsigned contiguity,
                                                Type tensorType) {
  auto tensorTy = cast<RankedTensorType>(tensorType);
  if (op->hasAttr("tlx.explicit_layout_contiguity") ||
      !isa_and_nonnull<triton::gpu::DistributedEncodingTrait>(
          tensorTy.getEncoding()))
    return success();
  auto order = triton::gpu::getOrder(tensorTy);
  auto contigPerThread = triton::gpu::getContigPerThread(tensorTy);
  assert(!order.empty() && order.front() < contigPerThread.size());
  unsigned layoutContiguity = contigPerThread[order.front()];
  if (contiguity <= layoutContiguity)
    return success();
  return op->emitOpError()
         << "contiguity " << contiguity << " exceeds the layout's contiguity "
         << layoutContiguity << " along its fastest dimension (layout "
         << tensorTy.getEncoding() << "); reduce contiguity to "
         << layoutContiguity
         << " or pin a compatible layout with tlx.require_layout";
}

static FailureOr<unsigned> applyContiguityRequirement(Operation *op,
                                                      unsigned vec,
                                                      unsigned contiguity,
                                                      Type tensorType) {
  if (failed(checkContiguityRequirement(op, contiguity, tensorType)))
    return failure();
  return std::max(vec, contiguity);
}

struct LoadStoreConversionBase {
  explicit LoadStoreConversionBase(const AMD::TargetInfo &targetInfo,
                                   ModuleAxisInfoAnalysis &axisAnalysisPass)
      : targetInfo(targetInfo), axisAnalysisPass(axisAnalysisPass) {}

  // Whether a tensor `soffset` has the same value in every lane of an
  // instruction: each lane basis of its layout stays within a block of equal
  // values (AxisInfo constancy), so the first lane's value is every lane's.
  bool isLaneUniform(Value soffset) const {
    auto tensorTy = cast<RankedTensorType>(soffset.getType());
    auto *axisInfo = axisAnalysisPass.getAxisInfo(soffset);
    if (!axisInfo)
      return false;
    LinearLayout layout = triton::gpu::toLinearLayout(tensorTy);
    StringAttr kLane = StringAttr::get(tensorTy.getContext(), "lane");
    for (const auto &basis : layout.getBases().lookup(kLane)) {
      for (auto [dim, coord] : llvm::enumerate(basis)) {
        uint64_t constancy =
            llvm::bit_floor(static_cast<uint64_t>(axisInfo->getConstancy(dim)));
        if (static_cast<uint64_t>(coord) >= constancy)
          return false;
      }
    }
    return true;
  }

  // Read one element of a lane-uniform tensor `soffset` from the first lane,
  // as the scalar offset in bytes.
  Value getTensorScalarOffsetBytes(RewriterBase &rewriter, Location loc,
                                   LLVM::AMD::BufferEmitter &bufferEmitter,
                                   Type elemTy, Value soffset) const {
    Value uniform =
        ROCDL::ReadfirstlaneOp::create(rewriter, loc, {i32_ty}, soffset);
    return bufferEmitter.getScalarOffsetBytes(elemTy, uniform);
  }

  // Get the scalar offset in bytes of each unique element of an atomic
  // load/store.
  FailureOr<SmallVector<Value>> getAtomicScalarOffsetBytes(
      Operation *op, RewriterBase &rewriter, Location loc,
      LLVM::AMD::BufferEmitter &bufferEmitter, Type elemTy, Value soffset,
      Value llSoffset, size_t numElems) const {
    if (!soffset || !isa<RankedTensorType>(soffset.getType()))
      return SmallVector<Value>(
          numElems, bufferEmitter.getScalarOffsetBytes(elemTy, llSoffset));
    if (!isLaneUniform(soffset))
      return op->emitOpError(
          "can't prove the soffset tensor is the same across the lanes of a "
          "wave");
    SmallVector<Value> soffsetBytes;
    for (Value elem : unpackUniqueTensorElements(loc, llSoffset, rewriter))
      soffsetBytes.push_back(getTensorScalarOffsetBytes(
          rewriter, loc, bufferEmitter, elemTy, elem));
    return soffsetBytes;
  }

  // Create a LLVM vector of type `vecTy` containing all zeros
  Value createZeroVector(OpBuilder &builder, Location loc,
                         VectorType vecTy) const {
    mlir::Attribute zeroAttr = builder.getZeroAttr(vecTy.getElementType());
    auto denseValue =
        DenseElementsAttr::get(cast<mlir::ShapedType>(vecTy), zeroAttr);
    Value zeroVal = LLVM::ConstantOp::create(builder, loc, vecTy, denseValue);
    return zeroVal;
  }

  // Given a vector of values `elems` and a starting point `start`, create a
  // LLVM vector of length `vec` whose elements are `elems[start, ...,
  // elems+vec-1]`
  Value packElementRangeIntoVector(RewriterBase &rewriter,
                                   const LLVMTypeConverter *typeConverter,
                                   Location loc, VectorType vecTy,
                                   ArrayRef<Value> elems, int64_t start) const {
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    int64_t vec = vecTy.getNumElements();
    // If we need to mask the loaded value with other elements
    Value v = b.undef(vecTy);
    for (size_t s = 0; s < vec; ++s) {
      Value otherElem = elems[start + s];
      Value indexVal =
          LLVM::createIndexConstant(rewriter, loc, typeConverter, s);
      v = b.insert_element(vecTy, v, otherElem, indexVal);
    }
    return v;
  }

  // Return a tensor of pointers with the same type of `basePtr` (or of a
  // buffer descriptor's element type) and the same shape of `offset`
  Type getPointerTypeWithShape(Value basePtr, Value offset) const {
    return LLVM::AMD::getPointerTypeWithShape(basePtr, offset);
  }

  // Unpack the elements contained in a `llvmStruct` into a `SmallVector` of
  // `Value`s. While you do that, check also the alignment of the mask and
  // update the vector length `vec` accordingly
  SmallVector<Value>
  getMaskElemsAndUpdateVeclen(ConversionPatternRewriter &rewriter, Location loc,
                              Value llMask, Value mask, unsigned &vec) const {
    SmallVector<Value> maskElems;
    if (llMask) {
      vec = std::min<size_t>(vec, getMaskAlignment(mask));
      maskElems = unpackTensorElements(loc, llMask, rewriter, mask.getType());
    }
    return maskElems;
  }

  unsigned getMaskAlignment(Value mask) const {
    return axisAnalysisPass.getMaskAlignment(mask);
  }

protected:
  const AMD::TargetInfo &targetInfo;
  ModuleAxisInfoAnalysis &axisAnalysisPass;
};

// Contains some helper functions for direct to lds loads.
struct DirectToLdsLoadConversionBase : public LoadStoreConversionBase {
  explicit DirectToLdsLoadConversionBase(
      const AMD::TargetInfo &targetInfo,
      ModuleAxisInfoAnalysis &axisAnalysisPass)
      : LoadStoreConversionBase(targetInfo, axisAnalysisPass) {}

  // The register-to-offset layout of each slab of a direct-to-LDS copy, and
  // the LDS element each slab starts at; a radix-2 copy is one slab.
  FailureOr<LinearLayout>
  getDirectToLdsCvt(Location loc, const LinearLayout &regLayout,
                    const LinearLayout &sharedLayout,
                    SmallVectorImpl<int32_t> &slabOffsets) const {
    if (regLayout.isRadix2() && sharedLayout.isRadix2()) {
      slabOffsets.assign(1, 0);
      return regLayout.invertAndCompose(sharedLayout);
    }
    std::string reason;
    FailureOr<LinearLayout> cvt = LLVM::AMD::splitDirectToLdsCopy(
        regLayout, sharedLayout, slabOffsets, reason);
    if (failed(cvt))
      emitError(loc, "NPOT async copy is not supported: " + reason);
    return cvt;
  }

  // Like `getMaskElemsAndUpdateVeclen` but also records the vector sizes the
  // pointers/offsets and the mask each allow in `vecInfo`
  SmallVector<Value> getMaskElemsAndDirectToLdsVec(
      ConversionPatternRewriter &rewriter, Location loc, Value llMask,
      Value mask, unsigned &vec, LLVM::AMD::DirectToLdsVecInfo &vecInfo) const {
    vecInfo.fromPtr = vec;
    SmallVector<Value> maskElems =
        getMaskElemsAndUpdateVeclen(rewriter, loc, llMask, mask, vec);
    vecInfo.fromMask = mask ? getMaskAlignment(mask) : vec;
    return maskElems;
  }

  LogicalResult
  checkCanLoadDirectToLDS(Operation *op, RankedTensorType srcTy,
                          Attribute dstEnc, ArrayRef<int64_t> dstAllocShape,
                          unsigned &vec,
                          LLVM::AMD::DirectToLdsVecInfo vecInfo) const {
    std::string reason;
    if (LLVM::AMD::canLoadDirectToLDS(targetInfo, srcTy, dstEnc, dstAllocShape,
                                      vec, vecInfo, &reason))
      return success();
    return op->emitError() << "cannot lower '" << op->getName()
                           << "' to a direct-to-LDS copy: " << reason;
  }

  // For each load emit the computation to get the lane id offset which holds
  // the source pointers/offsets we need to store to shared memory
  FailureOr<SmallVector<Value>>
  emitSwizzledLaneOffsets(RewriterBase &rewriter, Operation *op,
                          RankedTensorType srcTy, MemDescType swizzledTy,
                          MemDescType flatTy, Value llDst, Type resElemTy,
                          unsigned vec) const {
    auto loc = op->getLoc();
    // Flattening loses the swizzle bits that a view origin can set.
    auto originSpan = SharedMemoryObject::getMaskSpanOffsets(swizzledTy);
    if (originSpan & (llvm::PowerOf2Ceil(vec) - 1))
      return emitError(loc, "direct copy to or from LDS is not supported: the "
                            "view origin can split a vector");

    TritonLLVMOpBuilder b(loc, rewriter);

    // Create regToShared layout for the swizzled and flat encoding
    auto regLayout = triton::gpu::toLinearLayout(srcTy);

    auto sharedSwizz = triton::gpu::toLinearLayout(swizzledTy);
    auto sharedFlat = triton::gpu::toLinearLayout(flatTy);

    SmallVector<int32_t> swizzledSlabs, flatSlabs;
    FailureOr<LinearLayout> maybeSwizzled =
        getDirectToLdsCvt(loc, regLayout, sharedSwizz, swizzledSlabs);
    if (failed(maybeSwizzled))
      return failure();
    FailureOr<LinearLayout> maybeFlat =
        getDirectToLdsCvt(loc, regLayout, sharedFlat, flatSlabs);
    if (failed(maybeFlat))
      return failure();
    if (swizzledSlabs != flatSlabs)
      return emitError(loc, "NPOT async copy is not supported: a swizzled "
                            "slab starts away from its flat slab");
    const LinearLayout &regToSharedSwizzled = *maybeSwizzled;
    const LinearLayout &regToSharedFlat = *maybeFlat;

    MLIRContext *ctx = rewriter.getContext();
    StringAttr kBlock = str_attr("block");
    StringAttr kRegister = str_attr("register");
    StringAttr kLane = str_attr("lane");
    StringAttr kWarp = str_attr("warp");
    auto [laneId, warpId] = getLaneAndWarpId(rewriter, loc);
    Value blockId = b.i32_val(0);

    int numberOfLoads = regToSharedSwizzled.getInDimSize(kRegister) / vec;

    // For each load compute the difference between the flat and the swizzled
    // linear offsets into shared memory
    // TODO (alex): this is only correct as long as the lds view is a contiguous
    // block. So this can break if we slice along the 2 minor dimensions
    SmallVector<Value> swizzledOffsets;
    swizzledOffsets.reserve(numberOfLoads);
    auto vecVal = b.i32_val(vec);
    for (int i = 0; i < numberOfLoads; i++) {
      auto regId = b.i32_val(i * vec);

      std::array<std::pair<StringAttr, Value>, 4> indices{{
          {kRegister, regId},
          {kLane, laneId},
          {kWarp, warpId},
          {kBlock, blockId},
      }};

      Value swizzledOffset =
          applyLinearLayout(loc, rewriter, regToSharedSwizzled, indices)[0]
              .second;
      Value flatOffset =
          applyLinearLayout(loc, rewriter, regToSharedFlat, indices)[0].second;

      // Normalize the offset by vecTy to obtain the offset in lanes
      auto laneOffet = b.sdiv(b.sub(swizzledOffset, flatOffset), vecVal);
      swizzledOffsets.push_back(laneOffet);
    }
    return swizzledOffsets;
  }

  // Swizzle the mask (1bit) based on selectLane via ballot
  Value shuffleMask(RewriterBase &rewriter, TritonLLVMOpBuilder &b,
                    Location loc, const TargetInfoBase &targetInfo,
                    Value selectLane, Value mask) const {
    auto warpMask =
        targetInfo.ballot(rewriter, loc, rewriter.getI64Type(), mask);
    // Extract the selectLane bit
    auto bitMask = b.lshr(warpMask, b.zext(rewriter.getI64Type(), selectLane));
    return b.trunc(i1_ty, bitMask);
  }

  SmallVector<Value>
  zipAsyncCopyValues(RewriterBase &rewriter, Location loc, unsigned vec,
                     ArrayRef<Value> srcElems, Type srcTy,
                     ArrayRef<Value> maskElems, ArrayRef<Value> otherElems,
                     Type otherTy, ArrayRef<Value> swizzledLaneOffsets) const {
    TritonLLVMOpBuilder b(loc, rewriter);
    SmallVector<Value> loadVals;
    auto structTy = LLVM::LLVMStructType::getLiteral(
        rewriter.getContext(), ArrayRef<Type>{srcTy, i1_ty, otherTy, i32_ty});
    for (int i = 0; i < srcElems.size(); i++) {
      Value packedArr = LLVM::UndefOp::create(rewriter, loc, structTy);
      // src
      packedArr = b.insert_val(packedArr, srcElems[i], 0);
      // mask
      auto maskElem = maskElems.empty() ? b.true_val() : maskElems[i];
      packedArr = b.insert_val(packedArr, maskElem, 1);
      // other
      if (!otherElems.empty())
        packedArr = b.insert_val(packedArr, otherElems[i], 2);
      // swizzleOffset are per vec so we need to duplicate values vec times;
      // every odd register value repeats the same offsets.
      auto swizzleOffset =
          swizzledLaneOffsets.empty()
              ? b.i32_val(0)
              : swizzledLaneOffsets[(i / vec) % swizzledLaneOffsets.size()];
      packedArr = b.insert_val(packedArr, swizzleOffset, 3);

      loadVals.push_back(packedArr);
    }
    return loadVals;
  }

  auto unzipAsyncCopyValues(RewriterBase &rewriter, Location loc, int startIdx,
                            ArrayRef<Value> values, Type srcTy, Type otherTy,
                            bool hasOther, unsigned vec) const {
    TritonLLVMOpBuilder b(loc, rewriter);
    auto structElem = values[startIdx];
    Value offsetElem = b.extract_val(srcTy, structElem, 0);
    Value maskElem = b.extract_val(i1_ty, structElem, 1);
    // Gather other elements
    SmallVector<Value> otherElems;
    if (hasOther) {
      for (int i = 0; i < vec; i++) {
        otherElems.push_back(b.extract_val(otherTy, values[startIdx + i], 2));
      }
    }

    Value swizzleLaneOffset = b.extract_val(i32_ty, structElem, 3);

    return std::make_tuple(offsetElem, maskElem, std::move(otherElems),
                           swizzleLaneOffset);
  }

  void applySwizzling(RewriterBase &rewriter, Location loc, Value &srcOrOffset,
                      Value &mask, Value laneId,
                      Value swizzleLaneOffset) const {
    TritonLLVMOpBuilder b(loc, rewriter);
    // laneId + swizzleOffset will always stay inside the warp [0,
    // threadsPerWarp) because we only swizzle inside a warp
    Value swizzledLaneId = b.add(laneId, swizzleLaneOffset);
    // Shuffle based on swizzleLaneId to apply the swizzling
    srcOrOffset =
        targetInfo.shuffleIdx(rewriter, loc, srcOrOffset, swizzledLaneId);

    if (mask) {
      mask = shuffleMask(rewriter, b, loc, targetInfo, swizzledLaneId, mask);
    }
  }

  // Unified helper for async copy between global and shared memory.
  // Works for both load (global→shared) and store (shared→global).
  // Parameters:
  //   globalTy: The global memory tensor type (src for load, dst for store)
  //   sharedTy: The shared memory descriptor type (dst for load, src for store)
  //   vals: Values to process (packed pointers/masks)
  //   llShared: LLVM value for shared memory struct
  //   isLoad: true for global→shared, false for shared→global
  //   isaFamily: ISA family (only used for load multicast)
  //   lowerInst: Callback to emit the actual load/store instruction
  LogicalResult lowerDirectLDSAsyncCopy(
      RewriterBase &rewriter, Location loc, RankedTensorType globalTy,
      MemDescType sharedTy, SmallVector<Value> vals, Value llShared,
      Type resElemTy, unsigned vec, bool isLoad,
      std::function<SmallVector<Value>(RewriterBase &, Location,
                                       ArrayRef<Value>, Value, int, VectorType,
                                       Value)>
          lowerInst) const {
    TritonLLVMOpBuilder b(loc, rewriter);
    auto *ctx = rewriter.getContext();

    // Build global to shared layout and remove broadcasted registers
    auto globalLayout = triton::gpu::toLinearLayout(globalTy);
    LinearLayout sharedLayout =
        triton::gpu::toLinearLayoutIgnoringPadding(sharedTy);
    auto maskSpanAffineOffset =
        SharedMemoryObject::getMaskSpanOffsets(sharedTy);
    // Reject a runtime view origin that can split a vector: the caller has
    // already laid out the lanes for `vec`.
    if (maskSpanAffineOffset & (llvm::PowerOf2Ceil(vec) - 1))
      return emitError(loc, "direct copy to or from LDS is not supported: the "
                            "view origin can split a vector");

    // A mixed-radix copy is one radix-2 copy per odd register value o,
    // starting at LDS element slabOffsets[o].
    SmallVector<int32_t> slabOffsets = {0};
    if (!globalLayout.isRadix2() || !sharedLayout.isRadix2()) {
      if (!isLoad)
        return emitError(loc, "NPOT async store from LDS is not supported");
      SmallVector<SmallVector<int32_t>> globalSlabs, sharedSlabs;
      FailureOr<LinearLayout> globalBin = triton::gpu::splitOddOuterDigits(
          globalLayout, str_attr("register"), globalSlabs);
      FailureOr<LinearLayout> sharedBin = triton::gpu::splitOddOuterDigits(
          sharedLayout, str_attr("offset"), sharedSlabs);
      if (failed(getDirectToLdsCvt(loc, globalLayout, sharedLayout,
                                   slabOffsets)) ||
          failed(globalBin) || failed(sharedBin))
        return failure();
      if (llvm::any_of(slabOffsets, [&](int32_t offset) {
            return offset & maskSpanAffineOffset;
          }))
        return emitError(loc, "NPOT async copy is not supported: a slab "
                              "start overlaps the subview offset");
      globalLayout = *globalBin;
      sharedLayout = *sharedBin;
    }
    auto removeBroadcast = actionRemoveBroadcastedRegs(globalLayout);
    globalLayout = removeBroadcast.apply(globalLayout);
    auto cvt = globalLayout.invertAndCompose(sharedLayout);
    if (!cvt.isTrivialOver({str_attr("block")})) {
      return emitError(loc, isLoad ? "direct to lds loads do not support "
                                     "non-trivial block dimension"
                                   : "direct from lds stores do not support "
                                     "non-trivial block dimension");
    }

    // Multicast is only supported for loads
    Value ctaMulticastMask;
    if (isLoad) {
      ctaMulticastMask = emitCtaMulticastMaskIfSupported(
          rewriter, loc, targetInfo, globalLayout);
    }

    auto smemObj = LLVM::getSharedMemoryObjectFromStruct(loc, llShared,
                                                         resElemTy, rewriter);
    auto affineOffset = smemObj.getShmemOffset(loc, rewriter, sharedTy);

    auto [laneId, warpId] = getLaneAndWarpId(rewriter, loc);

    auto paddingShifts = getPaddedSharedShifts(
        sharedTy.getEncoding(), sharedTy.getElementTypeBitWidth(),
        /*offsetInBytes=*/true);

    auto lowerInstForwardMulticastMask =
        [&](RewriterBase &rewriter, Location loc, ArrayRef<Value> vals,
            Value shmemAddr, int idx, VectorType vecTy, Value ctaId) {
          assert(!ctaId && "NYI");
          return lowerInst(rewriter, loc, vals, shmemAddr, idx, vecTy,
                           ctaMulticastMask);
        };

    // For loads on GFX9 (no scattering support), the address should be the
    // start address (scalar) of the warp
    if (isLoad && !targetInfo.supportsDirectToLdsScatter()) {
      laneId = b.i32_val(0);
    }

    unsigned slabRegs = vals.size() / slabOffsets.size();
    unsigned elemBytes = sharedTy.getElementTypeBitWidth() / 8;
    for (auto [o, slabOffset] : llvm::enumerate(slabOffsets)) {
      SmallVector<Value> smemBases(smemObj.getBases().begin(),
                                   smemObj.getBases().end());
      if (slabOffset != 0)
        for (Value &base : smemBases)
          base = b.gep(
              base.getType(), i8_ty, base,
              b.i32_val(applyPadding(slabOffset * elemBytes, paddingShifts)));
      lowerLdSt(
          loc, ctx, cvt,
          removeBroadcast.apply(ArrayRef(vals).slice(o * slabRegs, slabRegs)),
          resElemTy, smemBases, paddingShifts, affineOffset,
          maskSpanAffineOffset, /*affineBlockOffset=*/Value(),
          /*maskSpanAffineBlock=*/0, laneId, warpId, rewriter, targetInfo, vec,
          lowerInstForwardMulticastMask);
    }
    return success();
  }

  void emitOtherStore(RewriterBase &rewriter, Location loc,
                      const LLVMTypeConverter *typeConverter, VectorType vecTy,
                      Value mask, ArrayRef<Value> otherElems, Value shmemAddr,
                      Value laneId, bool requiresSrcPtrSwizzling,
                      Value swizzleLaneOffset) const {
    TritonLLVMOpBuilder b(loc, rewriter);
    Value storeVal = packElementRangeIntoVector(rewriter, typeConverter, loc,
                                                vecTy, otherElems, 0);
    Type ptrTy = shmemAddr.getType();
    Value ldsAddr = shmemAddr;
    // When scattering is unsupported, shmemAddr is the warp base address.
    // Use shmemAddr + lane_id [+ swizzleOffset] to compute each lane's address.
    if (!targetInfo.supportsDirectToLdsScatter()) {
      ldsAddr = b.gep(ptrTy, vecTy, shmemAddr, laneId);
      if (requiresSrcPtrSwizzling)
        ldsAddr = b.gep(ptrTy, vecTy, ldsAddr, swizzleLaneOffset);
    }

    // For architectures supporting scattering to LDS we mask without a branch
    // so we also mask the local writes by selecting OOB LDS address to avoid
    // adding a branch just for other writes
    if (targetInfo.supportsDirectToLdsScatter()) {
      auto invMask = b.icmp_ne(mask, b.true_val());
      ldsAddr = selectLdsAddressForPredicate(b, invMask, shmemAddr);
      // Set the mask to false since we mask via the LDS address. False mask
      // means that others values are written to LDS, see icmp_ne below
      mask = b.false_val();
    }

    llStore(rewriter, loc, ldsAddr, storeVal, b.icmp_ne(mask, b.true_val()),
            CacheModifier::NONE, triton::EvictionPolicy::NORMAL,
            targetInfo.requiresAliasInfoForAsyncOps());
  }
};

struct LoadOpConversion : public ConvertOpToLLVMPattern<triton::LoadOp>,
                          public LoadStoreConversionBase {
  LoadOpConversion(LLVMTypeConverter &converter,
                   const AMD::TargetInfo &targetInfo,
                   ModuleAxisInfoAnalysis &axisAnalysisPass,
                   PatternBenefit benefit)
      : ConvertOpToLLVMPattern(converter, benefit),
        LoadStoreConversionBase(targetInfo, axisAnalysisPass) {}

  LogicalResult
  matchAndRewrite(triton::LoadOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto cacheModifier = LLVM::AMD::getCacheModifier(op.getCachePolicyAttr());
    if (failed(cacheModifier)) {
      op.emitOpError("target cache policy is not supported on AMD targets");
      return failure();
    }
    triton::EvictionPolicy evict = triton::EvictionPolicy::NORMAL;
    if (op.getCachePolicyAttr())
      if (auto policyAttr =
              dyn_cast<triton::CachePolicyAttr>(op.getCachePolicyAttr()))
        evict = policyAttr.getEvictionPolicy();
    auto loc = op->getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    // original values
    Value ptr = op.getPtr();
    Value mask = op.getMask();
    Value other = op.getOther();

    // adaptor values
    Value llPtr = adaptor.getPtr();
    Value llMask = adaptor.getMask();
    Value llOther = adaptor.getOther();

    // Determine the vectorization size
    Type valueTy = op.getType();
    Type valueElemTy =
        typeConverter->convertType(getElementTypeOrSelf(valueTy));
    unsigned vec = getVectorSize(ptr, axisAnalysisPass);
    unsigned numElems = getTotalElemsPerThread(ptr.getType());

    // Get the LLVM values for pointers
    auto ptrElems = unpackTensorElements(loc, llPtr, rewriter, ptr.getType());
    assert(ptrElems.size() == numElems);

    // Get the LLVM values for mask
    SmallVector<Value> maskElems =
        getMaskElemsAndUpdateVeclen(rewriter, loc, llMask, mask, vec);

    SmallVector<Value> otherElems;
    if (other)
      otherElems =
          unpackTensorElements(loc, llOther, rewriter, other.getType());

    Value multicastMask;
    if (auto tensorTy = dyn_cast<RankedTensorType>(ptr.getType())) {
      multicastMask = emitCtaMulticastMaskIfSupported(
          rewriter, loc, targetInfo, triton::gpu::toLinearLayout(tensorTy));
    }

    // vectorized iteration through all the pointer/mask/other elements
    const int valueElemNBits =
        std::max(8u, valueElemTy.getIntOrFloatBitWidth());
    const size_t valueElemNBytes = valueElemNBits / 8;
    const int numVecs = numElems / vec;

    auto cacheMod = *cacheModifier;
    SmallVector<Value> loadedVals;
    Type vecTy = LLVM::getVectorType(valueElemTy, vec);
    for (size_t vecStart = 0; vecStart < numElems; vecStart += vec) {
      const size_t maxWordWidth = std::max<size_t>(32, valueElemNBits);
      const size_t totalWidth = valueElemNBits * vec;
      const size_t width = std::min(totalWidth, maxWordWidth);
      const size_t nWords = std::max<size_t>(1, totalWidth / width);
      const size_t wordNElems = width / valueElemNBits;
      const size_t movWidth = width < 16 ? 16 : width;
      assert(wordNElems * nWords * numVecs == numElems);

      Value pred = mask ? maskElems[vecStart] : b.int_val(1, 1);
      Value ptr = ptrElems[vecStart];

      Value falseVal = createZeroVector(rewriter, loc, cast<VectorType>(vecTy));
      // If we need to mask the loaded value with other elements
      if (otherElems.size() != 0)
        falseVal = packElementRangeIntoVector(
            rewriter, this->getTypeConverter(), loc, cast<VectorType>(vecTy),
            otherElems, vecStart);

      Value loadVal =
          llLoad(rewriter, loc, ptr, vecTy, pred, falseVal, multicastMask,
                 cacheMod, evict, op.getIsVolatile());
      for (size_t ii = 0; ii < vec; ++ii) {
        Value vecIdx = createIndexAttrConstant(
            rewriter, loc, getTypeConverter()->getIndexType(), ii);
        Value loaded = b.extract_element(valueElemTy, loadVal, vecIdx);
        loadedVals.push_back(loaded);
      }
    } // end vec

    Value resultStruct = packTensorElements(loc, getTypeConverter(), loadedVals,
                                            rewriter, valueTy);

    rewriter.replaceOp(op, {resultStruct});
    return success();
  }
};

struct BufferLoadOpConversion
    : public ConvertOpToLLVMPattern<triton::amdgpu::BufferLoadOp>,
      public LoadStoreConversionBase {
  BufferLoadOpConversion(LLVMTypeConverter &converter,
                         const AMD::TargetInfo &targetInfo,
                         ModuleAxisInfoAnalysis &axisAnalysisPass,
                         PatternBenefit benefit)
      : ConvertOpToLLVMPattern(converter, benefit),
        LoadStoreConversionBase(targetInfo, axisAnalysisPass) {}

  LogicalResult
  matchAndRewrite(triton::amdgpu::BufferLoadOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto aux = LLVM::AMD::getBufferLoadStoreCtrlBits(
        op, op.getCachePolicyAttr(), op.getScope(), /*isLoad=*/true,
        targetInfo);
    if (failed(aux))
      return failure();
    auto loc = op->getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    LLVM::AMD::BufferEmitter bufferEmitter(rewriter, loc, targetInfo);

    // original values
    Value ptr = op.getPtr();
    Value offset = op.getOffsets();
    Value mask = op.getMask();

    // Converted values
    Value llPtr = adaptor.getPtr();
    Value llOffset = adaptor.getOffsets();
    Value llMask = adaptor.getMask();
    Value llOther = adaptor.getOther();

    // Determine the vectorization size
    Type valueTy = op.getType();
    Type valueElemTy =
        typeConverter->convertType(getElementTypeOrSelf(valueTy));
    Type ptrType = getPointerTypeWithShape(ptr, offset);
    unsigned numElems = getTotalElemsPerThread(ptrType);
    unsigned vec = getVectorSize(ptr, offset, axisAnalysisPass);
    FailureOr<unsigned> maybeVec =
        applyContiguityRequirement(op, vec, op.getContiguity(), ptrType);
    if (failed(maybeVec))
      return failure();
    vec = *maybeVec;

    // Get the offset
    SmallVector<Value> offsetElems =
        unpackTensorElements(loc, llOffset, rewriter, offset.getType());
    assert(offsetElems.size() == numElems);

    // Get the scalar offset. A tensor soffset needs one value per vector.
    Value soffset = op.getSoffset();
    bool tensorSoffset = soffset && isa<RankedTensorType>(soffset.getType());
    SmallVector<Value> soffsetElems;
    Value soffsetBytes;
    if (tensorSoffset) {
      // It goes in the scalar offset register, so it must be the same across
      // the lanes of an access, and across the elements of a vector.
      if (!isLaneUniform(soffset))
        return op.emitOpError(
            "can't prove the soffset tensor is the same across the lanes of "
            "a wave");
      vec = std::min<unsigned>(vec, axisAnalysisPass.getMaskAlignment(soffset));
      soffsetElems = unpackTensorElements(loc, adaptor.getSoffset(), rewriter,
                                          soffset.getType());
    } else {
      soffsetBytes =
          bufferEmitter.getScalarOffsetBytes(valueElemTy, adaptor.getSoffset());
    }

    // Get the mask
    SmallVector<Value> maskElems =
        getMaskElemsAndUpdateVeclen(rewriter, loc, llMask, mask, vec);

    // Get the `other` value (if any)
    SmallVector<Value> otherElems;
    bool isOtherAllBitsZero = llOther && isZeroFillConst(op.getOther());
    if (isOtherAllBitsZero) {
      auto constantOp = op.getOther().getDefiningOp<arith::ConstantOp>();
      if (auto denseAttr =
              dyn_cast<DenseFPElementsAttr>(constantOp.getValueAttr()))
        isOtherAllBitsZero = denseAttr.getSplatValue<APFloat>().isPosZero();
    }
    if (llOther && !isOtherAllBitsZero)
      otherElems =
          unpackTensorElements(loc, llOther, rewriter, op.getOther().getType());

    // Create the resource descriptor and then emit the buffer_load intrinsic(s)
    Value rsrcDesc = getResourceDescriptor(bufferEmitter, ptr, llPtr);
    SmallVector<Value> loadedVals;
    Type vecTy = LLVM::getVectorType(valueElemTy, vec);
    for (size_t vecStart = 0; vecStart < numElems; vecStart += vec) {
      Value pred = mask ? maskElems[vecStart] : b.int_val(1, 1);
      Value falseVal = createZeroVector(rewriter, loc, cast<VectorType>(vecTy));
      if (otherElems.size() != 0)
        falseVal = packElementRangeIntoVector(
            rewriter, this->getTypeConverter(), loc, cast<VectorType>(vecTy),
            otherElems, vecStart);
      Value vecSoffsetBytes =
          tensorSoffset
              ? getTensorScalarOffsetBytes(rewriter, loc, bufferEmitter,
                                           valueElemTy, soffsetElems[vecStart])
              : soffsetBytes;
      Value loadVal =
          bufferEmitter.emitLoad(vecTy, rsrcDesc, offsetElems[vecStart],
                                 vecSoffsetBytes, pred, falseVal, *aux);
      for (size_t ii = 0; ii < vec; ++ii) {
        Value vecIdx = createIndexAttrConstant(
            rewriter, loc, getTypeConverter()->getIndexType(), ii);
        Value loaded = b.extract_element(valueElemTy, loadVal, vecIdx);
        loadedVals.push_back(loaded);
      }
    } // end vec

    Value resultStruct = packTensorElements(loc, getTypeConverter(), loadedVals,
                                            rewriter, valueTy);

    rewriter.replaceOp(op, {resultStruct});
    return success();
  }
};

struct BufferLoadToLocalOpConversion
    : public ConvertOpToLLVMPattern<triton::amdgpu::BufferLoadToLocalOp>,
      public DirectToLdsLoadConversionBase {
  BufferLoadToLocalOpConversion(LLVMTypeConverter &converter,
                                const AMD::TargetInfo &targetInfo,
                                ModuleAxisInfoAnalysis &axisAnalysisPass,
                                PatternBenefit benefit)
      : ConvertOpToLLVMPattern(converter, benefit),
        DirectToLdsLoadConversionBase(targetInfo, axisAnalysisPass) {}

  LogicalResult
  matchAndRewrite(triton::amdgpu::BufferLoadToLocalOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (FailureOr<LinearLayout> ll = triton::gpu::getExactNpotOperandLayout(op);
        succeeded(ll))
      if (std::optional<std::string> reason =
              triton::getNpotAsyncCopyUnsupportedReason(op, *ll))
        return op.emitError(*reason);
    auto aux = LLVM::AMD::getBufferLoadStoreCtrlBits(
        op, op.getCachePolicyAttr(), op.getScope(), /*isLoad=*/true,
        targetInfo);
    if (failed(aux))
      return failure();
    auto loc = op->getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    LLVM::AMD::BufferEmitter bufferEmitter(rewriter, loc, targetInfo);

    // Original values
    Value ptr = op.getPtr();
    Value offset = op.getOffsets();
    Value mask = op.getMask();

    // Converted values
    Value llPtr = adaptor.getPtr();
    Value llOffset = adaptor.getOffsets();
    Value llDst = adaptor.getDest();
    Value llMask = adaptor.getMask();
    Value llOther = adaptor.getOther();

    RankedTensorType ptrType =
        cast<RankedTensorType>(getPointerTypeWithShape(ptr, offset));
    unsigned numElems = getTotalElemsPerThread(ptrType);

    // We can load N elements at a time if:
    //  1. Every group of N source pointers are contiguous.  For example, if
    //     N=2, then the pointers should be [x, x+1, y, y+1, ...].
    //  2. The mask (if present) has "alignment" N, meaning that each group of N
    //     mask bits are the same.  For example if N=2, the mask must be
    //     [x, x, y, y, ...].
    unsigned vec = getVectorSize(ptr, offset, axisAnalysisPass);
    LLVM::AMD::DirectToLdsVecInfo vecInfo;
    SmallVector<Value> maskElems = getMaskElemsAndDirectToLdsVec(
        rewriter, loc, llMask, mask, vec, vecInfo);

    SmallVector<Value> offsetElems =
        unpackTensorElements(loc, llOffset, rewriter, offset.getType());
    SmallVector<Value> otherElems;
    bool isOtherZeroConst = false;
    if (llOther) {
      otherElems =
          unpackTensorElements(loc, llOther, rewriter, op.getOther().getType());
      isOtherZeroConst = isZeroFillConst(op.getOther());
    }
    bool hasMask = llMask != nullptr;

    auto dstTy = op.getDest().getType();
    auto resElemTy = getTypeConverter()->convertType(dstTy.getElementType());
    auto dstEnc = dstTy.getEncoding();

    FailureOr<unsigned> maybeVec =
        applyContiguityRequirement(op, vec, op.getContiguity(), ptrType);
    if (failed(maybeVec))
      return failure();
    vec = *maybeVec;

    if (failed(checkCanLoadDirectToLDS(op, ptrType, dstEnc,
                                       dstTy.getAllocShape(), vec, vecInfo)))
      return failure();

    unsigned elemBitWidth = dstTy.getElementTypeBitWidth();
    unsigned targetMaxVec = std::max(1u, 128u / elemBitWidth);
    auto order = triton::gpu::getOrder(ptrType);
    auto contigPerThread = triton::gpu::getContigPerThread(ptrType);
    assert(!order.empty() && order.front() < contigPerThread.size());
    unsigned layoutMaxVec = contigPerThread[order.front()];
    unsigned usefulMaxVec = std::min({numElems, targetMaxVec, layoutMaxVec});
    usefulMaxVec = triton::AMD::fitToValidDirectToLdsVecSize(
        usefulMaxVec, elemBitWidth, targetInfo);
    if (usefulMaxVec > 0 && vec < usefulMaxVec) {
      StringRef limiter = "destination LDS layout";
      if (vecInfo.fromPtr < usefulMaxVec && op.getContiguity() < usefulMaxVec)
        limiter = "pointer or offset contiguity/alignment proof";
      else if (mask &&
               vecInfo.fromMask < std::min(vecInfo.fromPtr, usefulMaxVec))
        limiter = "mask uniformity";
      op.emitRemark()
          << "direct-to-LDS load selected " << vec * elemBitWidth
          << "-bit transactions; widest useful target-supported width is "
          << usefulMaxVec * elemBitWidth << " bits; likely limiter: " << limiter
          << " (pointer/offset=" << vecInfo.fromPtr
          << " element(s), mask=" << vecInfo.fromMask
          << ", explicit contiguity=" << op.getContiguity()
          << ", contiguous elements/thread=" << layoutMaxVec << ")";
    }

    // For swizzled layouts we need to use the non swizzled layout to compute
    // the LDS addresses since we gather into LDS
    auto flatDstTy = dstTy;
    SmallVector<Value> swizzledLaneOffsets;

    auto maybeSwizzledEnc = dyn_cast<SwizzledSharedEncodingAttr>(dstEnc);
    bool requiresSrcPtrSwizzling = !targetInfo.supportsDirectToLdsScatter() &&
                                   maybeSwizzledEnc &&
                                   maybeSwizzledEnc.getMaxPhase() != 1;
    if (requiresSrcPtrSwizzling) {
      // TODO (alex): this is only correct as long as the lds view is a
      // contiguous block. So this can break if we slice along the 2 minor
      // dimensions.
      auto flatSharedEnc = SwizzledSharedEncodingAttr::get(
          op->getContext(), maybeSwizzledEnc.getVec(), 1, 1,
          maybeSwizzledEnc.getOrder(), maybeSwizzledEnc.getCGALayout());
      flatDstTy = MemDescType::get(dstTy.getShape(), dstTy.getElementType(),
                                   flatSharedEnc, dstTy.getMemorySpace());
      FailureOr<SmallVector<Value>> laneOffsets = emitSwizzledLaneOffsets(
          rewriter, op, ptrType, dstTy, flatDstTy, llDst, resElemTy, vec);
      if (failed(laneOffsets))
        return failure();
      swizzledLaneOffsets = std::move(*laneOffsets);
    }

    auto offsetTy = offsetElems[0].getType();
    bool hasOther = !otherElems.empty();
    auto otherTy = hasOther ? otherElems[0].getType() : i1_ty;
    // Zip buffer_offset, mask, other, swizzleOffsets for lowerLdSt
    auto loadVals =
        zipAsyncCopyValues(rewriter, loc, vec, offsetElems, offsetTy, maskElems,
                           otherElems, otherTy, swizzledLaneOffsets);

    // Create the resource descriptor and then emit the buffer_loads to lds
    // based on the collected shared addresses and vector size
    Value soffsetBytes =
        bufferEmitter.getScalarOffsetBytes(resElemTy, adaptor.getSoffset());
    Value rsrcDesc = getResourceDescriptor(bufferEmitter, ptr, llPtr);

    auto freeVarMasks = getFreeVariableMasks(ptrType);
    Value threadPred = emitRedundantThreadPredicateNonNull(
        freeVarMasks, rewriter, loc, targetInfo);
    bool isThreadPredWarpUniform =
        isRedundantThreadPredWarpUniform(freeVarMasks, rewriter.getContext());

    auto laneId = getLaneId(rewriter, loc);
    auto emitBufferLoadLds = [&](RewriterBase &rewriter, Location loc,
                                 ArrayRef<Value> loadVals, Value shmemAddr,
                                 int startIdx, VectorType vecTy,
                                 Value multicastMask) -> SmallVector<Value> {
      auto [offsetElem, maskElem, otherElems, swizzleLaneOffset] =
          unzipAsyncCopyValues(rewriter, loc, startIdx, loadVals, offsetTy,
                               otherTy, hasOther, vecTy.getNumElements());
      int vecBits = vecTy.getNumElements() * vecTy.getElementTypeBitWidth();
      assert(targetInfo.supportsDirectToLdsLoadBitWidth(vecBits));
      Value vecBytesVal = b.i32_val(vecBits / 8);

      Value maybeSwizzledMaskElem = maskElem;
      if (requiresSrcPtrSwizzling)
        applySwizzling(rewriter, loc, offsetElem, maybeSwizzledMaskElem, laneId,
                       swizzleLaneOffset);

      // Buffer-load-to-local supports zero-fill for per-lane masks by adjusting
      // the src offset to be OOB. Redundant-thread predication still needs a
      // branch when there are other values, otherwise inactive threads
      // will lave the lds untorched.
      // Optimization: for warp-uniform thread predicates and no other values we
      // can avoid the branch by selecting an out-of-range *shared* address. The
      // HW will drop the load before fetching the data from global memory so we
      // will not overwrite values. This LDS address is scalar for the whole
      // instruction, so it can only mask threads uniformly across the warp.
      if (isThreadPredWarpUniform && ((!hasMask) || isOtherZeroConst)) {
        Value predicatedAddress =
            selectLdsAddressForPredicate(b, threadPred, shmemAddr);
        auto bufferLoadToLds = bufferEmitter.emitLoadToLds(
            vecTy, vecBytesVal, rsrcDesc, offsetElem, soffsetBytes,
            predicatedAddress, maybeSwizzledMaskElem, *aux);
        if (targetInfo.requiresAliasInfoForAsyncOps())
          AMD::addAsyncCopyAliasScope(bufferLoadToLds);
      } else {
        Value pred = b.and_(threadPred, maybeSwizzledMaskElem);
        auto [loadBlock, afterLoadBlock] = emitBranch(rewriter, loc, pred);

        auto bufferLoadToLds = bufferEmitter.emitLoadToLds(
            vecTy, vecBytesVal, rsrcDesc, offsetElem, soffsetBytes, shmemAddr,
            hasOther ? b.true_val() : maybeSwizzledMaskElem, *aux);
        if (targetInfo.requiresAliasInfoForAsyncOps())
          AMD::addAsyncCopyAliasScope(bufferLoadToLds);

        if (targetInfo.isCounterPaddingEnabled())
          LLVM::AMD::addBalanceWaitsAttr(bufferLoadToLds);
        rewriter.setInsertionPointToStart(afterLoadBlock);

        // The `other` values are written for masked-out lanes, so this store
        // must run unconditionally in the after-load block rather than inside
        // the (mask-predicated) load block.
        if (hasOther) {
          emitOtherStore(rewriter, loc, this->getTypeConverter(), vecTy,
                         maskElem, otherElems, shmemAddr, laneId,
                         requiresSrcPtrSwizzling, swizzleLaneOffset);
        }
      }

      return {};
    };

    auto res = lowerDirectLDSAsyncCopy(rewriter, loc, ptrType, flatDstTy,
                                       loadVals, llDst, resElemTy, vec,
                                       /*isLoad=*/true, emitBufferLoadLds);
    if (failed(res)) {
      return failure();
    }

    // Drop the result token.
    Value zero = LLVM::ConstantOp::create(rewriter, op.getLoc(),
                                          IntegerType::get(op.getContext(), 32),
                                          rewriter.getI32IntegerAttr(0));
    rewriter.replaceOp(op, zero);
    return success();
  }
};

struct AsyncCopyGlobalToLocalOpConversion
    : public ConvertOpToLLVMPattern<triton::gpu::AsyncCopyGlobalToLocalOp>,
      public DirectToLdsLoadConversionBase {
  AsyncCopyGlobalToLocalOpConversion(LLVMTypeConverter &converter,
                                     const AMD::TargetInfo &targetInfo,
                                     ModuleAxisInfoAnalysis &axisAnalysisPass,
                                     PatternBenefit benefit)
      : ConvertOpToLLVMPattern(converter, benefit),
        DirectToLdsLoadConversionBase(targetInfo, axisAnalysisPass) {}

  LogicalResult
  matchAndRewrite(triton::gpu::AsyncCopyGlobalToLocalOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    // The target's NpotTargetLegality rejects mixed-radix copies it can't
    // lower.
    if (FailureOr<LinearLayout> ll = triton::gpu::getExactNpotOperandLayout(op);
        succeeded(ll))
      if (std::optional<std::string> reason =
              triton::getNpotAsyncCopyUnsupportedReason(op, *ll))
        return op.emitError(*reason);
    if (op.getIsVolatile())
      return op.emitError(
          "volatile async copy to local is not supported on AMD targets");
    // Global loads to LDS encode their cache bits like buffer loads.
    auto aux = LLVM::AMD::getBufferLoadStoreCtrlBits(
        op, op.getCachePolicyAttr(), /*scope=*/std::nullopt, /*isLoad=*/true,
        targetInfo);
    if (failed(aux))
      return failure();
    auto loc = op.getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);

    auto srcTy = cast<RankedTensorType>(op.getSrc().getType());

    auto dstTy = op.getResult().getType();
    auto dstEnc = dstTy.getEncoding();
    auto resElemTy = getTypeConverter()->convertType(dstTy.getElementType());
    Value llDst = adaptor.getResult();

    // We can load N elements at a time if:
    //  1. Every group of N source pointers are contiguous.  For example, if
    //     N=2, then the pointers should be [x, x+1, y, y+1, ...].
    //  2. The mask (if present) has "alignment" N, meaning that each group of N
    //     mask bits are the same.  For example if N=2, the mask must be
    //     [x, x, y, y, ...].
    unsigned vec = getVectorSize(op.getSrc(), axisAnalysisPass);
    LLVM::AMD::DirectToLdsVecInfo vecInfo;
    auto maskElements = getMaskElemsAndDirectToLdsVec(
        rewriter, loc, adaptor.getMask(), op.getMask(), vec, vecInfo);

    auto srcElems = unpackTensorElements(loc, adaptor.getSrc(), rewriter,
                                         op.getSrc().getType());
    SmallVector<Value> otherElems;
    if (op.getOther())
      otherElems = unpackTensorElements(loc, adaptor.getOther(), rewriter,
                                        op.getOther().getType());

    FailureOr<unsigned> maybeVec =
        applyContiguityRequirement(op, vec, op.getContiguity(), srcTy);
    if (failed(maybeVec))
      return failure();
    vec = *maybeVec;

    if (failed(checkCanLoadDirectToLDS(op, srcTy, dstEnc, dstTy.getAllocShape(),
                                       vec, vecInfo)))
      return failure();

    // For swizzled layouts we need to use the non swizzled layout to compute
    // the LDS addresses since we gather into LDS
    auto flatDstTy = dstTy;
    SmallVector<Value> swizzledLaneOffsets;
    auto maybeSwizzledEnc = dyn_cast<SwizzledSharedEncodingAttr>(dstEnc);
    bool requiresSrcPtrSwizzling = !targetInfo.supportsDirectToLdsScatter() &&
                                   maybeSwizzledEnc &&
                                   maybeSwizzledEnc.getMaxPhase() != 1;
    if (requiresSrcPtrSwizzling) {
      auto flatSharedEnc = SwizzledSharedEncodingAttr::get(
          op->getContext(), maybeSwizzledEnc.getVec(), 1, 1,
          maybeSwizzledEnc.getOrder(), maybeSwizzledEnc.getCGALayout());
      flatDstTy = MemDescType::get(dstTy.getShape(), dstTy.getElementType(),
                                   flatSharedEnc, dstTy.getMemorySpace());
      FailureOr<SmallVector<Value>> laneOffsets = emitSwizzledLaneOffsets(
          rewriter, op, srcTy, dstTy, flatDstTy, llDst, resElemTy, vec);
      if (failed(laneOffsets))
        return failure();
      swizzledLaneOffsets = std::move(*laneOffsets);
    }

    Type srcPtrTy = srcElems[0].getType();
    bool hasOther = !otherElems.empty();
    Type otherTy = hasOther ? otherElems[0].getType() : i1_ty;
    // Zip buffer_offset, mask, other, swizzleOffsets for lowerLdSt
    SmallVector<Value> loadVals =
        zipAsyncCopyValues(rewriter, loc, vec, srcElems, srcPtrTy, maskElements,
                           otherElems, otherTy, swizzledLaneOffsets);

    auto freeVarMasks = getFreeVariableMasks(srcTy);
    // We load redundant data on different CTAs so each CTA has a copy in its
    // shared memory; the multicast mask will be used by the hardware to
    // efficiently broadcast to different CTAs.
    freeVarMasks[rewriter.getStringAttr("block")] = 0;
    Value threadPred = emitRedundantThreadPredicateNonNull(
        freeVarMasks, rewriter, loc, targetInfo);
    bool hasMask = static_cast<bool>(op.getMask());
    bool threadPredIsWarpUniform =
        isRedundantThreadPredWarpUniform(freeVarMasks, rewriter.getContext());

    auto laneId = getLaneId(rewriter, loc);
    auto emitGlobalLoadLds = [&](RewriterBase &rewriter, Location loc,
                                 ArrayRef<Value> loadValues, Value shmemAddr,
                                 int startIdx, VectorType vecTy,
                                 Value multicastMask) -> SmallVector<Value> {
      auto [srcElem, maskElem, otherElems, swizzleLaneOffset] =
          unzipAsyncCopyValues(rewriter, loc, startIdx, loadValues, srcPtrTy,
                               otherTy, hasOther, vecTy.getNumElements());
      int vecBits = vecTy.getNumElements() * vecTy.getElementTypeBitWidth();
      assert(targetInfo.supportsDirectToLdsLoadBitWidth(vecBits));
      Value maybeSwizzledMaskElem = maskElem;

      if (requiresSrcPtrSwizzling)
        applySwizzling(rewriter, loc, srcElem, maybeSwizzledMaskElem, laneId,
                       swizzleLaneOffset);

      // Predicate load based on threadPred && swizzledMask
      auto cond = b.and_(threadPred, maybeSwizzledMaskElem);

      if (targetInfo.supportsDirectToLdsScatter() ||
          (threadPredIsWarpUniform && !hasMask)) {
        // For architectures supporting per lane LDS addresses or if the
        // predicate is warp-uniform, mask loads by setting the *shared* address
        // to out of range, the HW will drop the load before fetching the data
        // from global memory.
        Value predicatedAddress =
            selectLdsAddressForPredicate(b, cond, shmemAddr);

        emitAsyncLoad(rewriter, loc, targetInfo, vecBits, srcElem,
                      predicatedAddress, *aux, multicastMask);
      } else {
        // For architectures not supporting per lane LDS addresses we need to
        // emit a branch.
        auto [loadBlock, afterLoadBlock] = emitBranch(rewriter, loc, cond);

        emitAsyncLoad(rewriter, loc, targetInfo, vecBits, srcElem, shmemAddr,
                      *aux, multicastMask);

        if (targetInfo.isCounterPaddingEnabled())
          for (auto asyncLoad :
               loadBlock->getOps<ROCDL::GlobalLoadAsyncLDSOp>())
            LLVM::AMD::addBalanceWaitsAttr(asyncLoad);
        rewriter.setInsertionPointToStart(afterLoadBlock);
      }

      if (hasOther) {
        emitOtherStore(rewriter, loc, this->getTypeConverter(), vecTy, maskElem,
                       otherElems, shmemAddr, laneId, requiresSrcPtrSwizzling,
                       swizzleLaneOffset);
      }

      return {};
    };

    auto res = lowerDirectLDSAsyncCopy(rewriter, loc, srcTy, flatDstTy,
                                       loadVals, llDst, resElemTy, vec,
                                       /*isLoad=*/true, emitGlobalLoadLds);
    if (failed(res)) {
      return failure();
    }

    // Drop the result token.
    Value zero = LLVM::ConstantOp::create(rewriter, op.getLoc(),
                                          IntegerType::get(op.getContext(), 32),
                                          rewriter.getI32IntegerAttr(0));
    rewriter.replaceOp(op, zero);
    return success();
  }

  void emitAsyncLoad(RewriterBase &rewriter, Location loc,
                     AMD::TargetInfo targetInfo, int vecBits, Value srcPtr,
                     Value shmemAddr, int32_t aux, Value multicastMask) const {
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    auto auxAttr = rewriter.getI32IntegerAttr(aux);

    if (targetInfo.useAsyncMarks()) {
      // Use the async intrinsic so LLVM tracks these via asyncmark
      auto asyncLoadOp = ROCDL::GlobalLoadAsyncLDSOp::create(
          rewriter, loc, srcPtr, shmemAddr, vecBits / 8, /*offset=*/0u, auxAttr,
          nullptr, nullptr, nullptr);
      if (targetInfo.requiresAliasInfoForAsyncOps())
        AMD::addAsyncCopyAliasScope(asyncLoadOp);
    } else if (targetInfo.getISAFamily() == ISAFamily::CDNA5) {
      switch (vecBits) {
      case 32:
        if (multicastMask)
          ROCDL::ClusterLoadAsyncToLDSB32Op::create(
              rewriter, loc, srcPtr, shmemAddr, 0u, auxAttr, multicastMask,
              nullptr, nullptr, nullptr);
        else
          ROCDL::GlobalLoadAsyncToLDSB32Op::create(rewriter, loc, srcPtr,
                                                   shmemAddr, 0u, auxAttr,
                                                   nullptr, nullptr, nullptr);
        break;
      case 64:
        if (multicastMask)
          ROCDL::ClusterLoadAsyncToLDSB64Op::create(
              rewriter, loc, srcPtr, shmemAddr, 0u, auxAttr, multicastMask,
              nullptr, nullptr, nullptr);
        else
          ROCDL::GlobalLoadAsyncToLDSB64Op::create(rewriter, loc, srcPtr,
                                                   shmemAddr, 0u, auxAttr,
                                                   nullptr, nullptr, nullptr);
        break;
      case 128:
        if (multicastMask)
          ROCDL::ClusterLoadAsyncToLDSB128Op::create(
              rewriter, loc, srcPtr, shmemAddr, 0u, auxAttr, multicastMask,
              nullptr, nullptr, nullptr);
        else
          ROCDL::GlobalLoadAsyncToLDSB128Op::create(rewriter, loc, srcPtr,
                                                    shmemAddr, 0u, auxAttr,
                                                    nullptr, nullptr, nullptr);
        break;
      default:
        llvm_unreachable("Unsupported vec size for async load");
      }
    }
  }
};

struct AsyncCopyLocalToGlobalOpConversion
    : public ConvertOpToLLVMPattern<triton::amdgpu::AsyncCopyLocalToGlobalOp>,
      public DirectToLdsLoadConversionBase {
  AsyncCopyLocalToGlobalOpConversion(LLVMTypeConverter &converter,
                                     const AMD::TargetInfo &targetInfo,
                                     ModuleAxisInfoAnalysis &axisAnalysisPass,
                                     PatternBenefit benefit)
      : ConvertOpToLLVMPattern(converter, benefit),
        DirectToLdsLoadConversionBase(targetInfo, axisAnalysisPass) {}

  LogicalResult
  matchAndRewrite(triton::amdgpu::AsyncCopyLocalToGlobalOp op,
                  OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    // Only supported on CDNA5
    if (targetInfo.getISAFamily() != ISAFamily::CDNA5) {
      return rewriter.notifyMatchFailure(
          op, "async_copy_local_to_global only supported on CDNA5");
    }

    auto aux = LLVM::AMD::getBufferLoadStoreCtrlBits(
        op, op.getCachePolicyAttr(), op.getScope(), /*isLoad=*/false,
        targetInfo);
    if (failed(aux))
      return failure();

    auto loc = op.getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);

    auto srcTy = op.getSrc().getType();

    auto dstTy = op.getDst().getType();
    auto resElemTy = getTypeConverter()->convertType(srcTy.getElementType());
    Value llSrc = adaptor.getSrc();

    // We can store N elements at a time if:
    //  1. Every group of N destination pointers are contiguous.
    //  2. The mask (if present) has "alignment" N.
    unsigned vec = getVectorSize(op.getDst(), axisAnalysisPass);
    auto maskElements = getMaskElemsAndUpdateVeclen(
        rewriter, loc, adaptor.getMask(), op.getMask(), vec);

    auto dstElems = unpackTensorElements(loc, adaptor.getDst(), rewriter,
                                         op.getDst().getType());

    FailureOr<unsigned> maybeVec = applyContiguityRequirement(
        op, vec, op.getContiguity(), op.getDst().getType());
    if (failed(maybeVec))
      return failure();
    vec = *maybeVec;

    // For padded encodings restrict vec by the min interval
    auto srcEnc = srcTy.getEncoding();
    if (triton::gpu::isPaddedEncoding(srcEnc)) {
      vec = std::min(vec, triton::gpu::getMinInterval(srcEnc));
    }

    Type dstPtrTy = dstElems[0].getType();
    // Zip dst_ptr, mask for lowerLdSt
    SmallVector<Value> storeVals = zipAsyncCopyValues(
        rewriter, loc, vec, dstElems, dstPtrTy, maskElements, {}, i1_ty, {});

    auto freeVarMasks = getFreeVariableMasks(dstTy);
    Value threadPred = emitRedundantThreadPredicateNonNull(
        freeVarMasks, rewriter, loc, targetInfo);

    auto [laneId, warpId] = getLaneAndWarpId(rewriter, loc);
    auto emitGlobalStoreLds =
        [this, &op, &b, threadPred, dstPtrTy, aux = *aux](
            RewriterBase &rewriter, Location loc, ArrayRef<Value> storeValues,
            Value shmemAddr, int startIdx, VectorType vecTy,
            Value /*multicastMask*/) -> SmallVector<Value> {
      auto [dstElem, maskElem, unused1, unused2] =
          unzipAsyncCopyValues(rewriter, loc, startIdx, storeValues, dstPtrTy,
                               i1_ty, false, vecTy.getNumElements());
      int vecBits = vecTy.getNumElements() * vecTy.getElementTypeBitWidth();

      // Predicate store based on threadPred && mask
      auto cond = b.and_(threadPred, maskElem);
      auto [storeBlock, afterStoreBlock] = emitBranch(rewriter, loc, cond);

      emitAsyncStore(rewriter, loc, targetInfo, vecBits, dstElem, shmemAddr,
                     aux);

      rewriter.setInsertionPointToStart(afterStoreBlock);

      return {};
    };

    auto res = lowerDirectLDSAsyncCopy(rewriter, loc, dstTy, srcTy, storeVals,
                                       llSrc, resElemTy, vec,
                                       /*isLoad=*/false, emitGlobalStoreLds);
    if (failed(res)) {
      return failure();
    }

    // Drop the result token.
    Value zero = LLVM::ConstantOp::create(rewriter, op.getLoc(),
                                          IntegerType::get(op.getContext(), 32),
                                          rewriter.getI32IntegerAttr(0));
    rewriter.replaceOp(op, zero);
    return success();
  }

  void emitAsyncStore(RewriterBase &rewriter, Location loc,
                      AMD::TargetInfo targetInfo, int vecBits, Value dstPtr,
                      Value shmemAddr, int32_t aux) const {
    auto b = TritonLLVMOpBuilder(loc, rewriter);

    auto emitStore = [&](int bits, Value dst, Value shmem) {
      std::string intrinsic =
          "llvm.amdgcn.global.store.async.from.lds.b" + std::to_string(bits);
      LLVM::createLLVMIntrinsicCallOp(
          rewriter, loc, intrinsic, {},
          {dst, shmem, b.i32_val(0), b.i32_val(aux)});
    };

    // If vecBits is not supported but vecBits/2 is, split into two
    // stores
    if (!targetInfo.supportsDirectFromLdsStoreBitWidth(vecBits) &&
        targetInfo.supportsDirectFromLdsStoreBitWidth(vecBits / 2)) {
      int halfVecBits = vecBits / 2;
      int halfVecBytes = halfVecBits / 8;
      // First half store
      emitStore(halfVecBits, dstPtr, shmemAddr);
      // Second half store (advance pointers by halfVecBytes)
      Value dstPtr2 = b.gep(ptr_ty(rewriter.getContext(), 1), i8_ty, dstPtr,
                            b.i32_val(halfVecBytes));
      Value shmemAddr2 = b.gep(ptr_ty(rewriter.getContext(), 3), i8_ty,
                               shmemAddr, b.i32_val(halfVecBytes));
      emitStore(halfVecBits, dstPtr2, shmemAddr2);
    } else {
      assert(targetInfo.supportsDirectFromLdsStoreBitWidth(vecBits));
      emitStore(vecBits, dstPtr, shmemAddr);
    }
  }
};

struct AsyncTDMCopyGlobalToLocalOpConversion
    : public ConvertOpToLLVMPattern<
          triton::amdgpu::AsyncTDMCopyGlobalToLocalOp>,
      public LoadStoreConversionBase {
  AsyncTDMCopyGlobalToLocalOpConversion(
      LLVMTypeConverter &converter, const AMD::TargetInfo &targetInfo,
      ModuleAxisInfoAnalysis &axisAnalysisPass, PatternBenefit benefit)
      : ConvertOpToLLVMPattern(converter, benefit),
        LoadStoreConversionBase(targetInfo, axisAnalysisPass) {}

  LogicalResult
  matchAndRewrite(triton::amdgpu::AsyncTDMCopyGlobalToLocalOp op,
                  OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto auxBits = getTDMCtrlBits(op, op.getCache(), op.getCachePolicyAttr(),
                                  op.getScope(), /*isLoad=*/true, targetInfo);
    if (failed(auxBits))
      return failure();
    auto loc = op.getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);

    auto tensorDescTy = op.getDesc().getType();
    auto smemTy = op.getResult().getType();
    auto encoding = tensorDescTy.getSharedLayout();
    Type elementType =
        getTypeConverter()->convertType(tensorDescTy.getElementType());
    triton::LinearLayout sharedLayout =
        getTDMSharedLayout(smemTy, tensorDescTy.getShape().size());
    // Extract padding information if present
    unsigned padInterval = 0;
    unsigned padAmount = 0;
    if (auto padEnc = getPaddedEncoding(encoding)) {
      if (padEnc.getIntervals().size() != 1 || padEnc.getPaddings().size() != 1)
        return op.emitOpError(
            "TDM load only supports a single interval-padding pair");
      padInterval = padEnc.getIntervals()[0];
      padAmount = padEnc.getPaddings()[0];
    }

    Value multicastMask = emitCtaMulticastMaskIfSupported(
        rewriter, loc, targetInfo, sharedLayout);

    SmallVector<Value> desc =
        mlir::LLVM::AMD::unpackTDMDescriptor(rewriter, loc, adaptor.getDesc());

    SmallVector<int64_t> blockShape = llvm::to_vector(tensorDescTy.getShape());

    assert((blockShape.size() <= 2 && desc.size() == 2) ||
           (blockShape.size() > 2 && desc.size() == 4));

    auto dstMemObj = LLVM::getSharedMemoryObjectFromStruct(
        loc, adaptor.getResult(), elementType, rewriter);
    // Get all base pointers (multiple for partitioned encoding)
    SmallVector<Value> dstPtrs =
        getTDMSharedMemoryBases(loc, rewriter, dstMemObj, smemTy);
    // Positioning lives in the descriptor; the copy only does per-warp
    // distribution, so the user offset is zero.
    SmallVector<Value> offset(blockShape.size(), b.i32_val(0));
    int numWarps = triton::gpu::lookupNumWarps(op);

    Value barrierPtr = nullptr;
    if (op.getBarrier()) {
      auto smemObj = LLVM::getSharedMemoryObjectFromStruct(
          loc, adaptor.getBarrier(),
          typeConverter->convertType(
              op.getBarrier().getType().getElementType()),
          rewriter);
      barrierPtr = smemObj.getBase();
    }

    auto ctaId = targetInfo.getClusterCTAId(rewriter, loc);

    auto shapePerCTA =
        triton::gpu::getShapePerCTA(encoding, tensorDescTy.getShape());
    std::optional<uint32_t> warpUsedHint;
    if (auto hintAttr = op.getWarpUsedHintAttr())
      warpUsedHint = static_cast<uint32_t>(hintAttr.getInt());

    // Placeholder: the copy inherits pred from the descriptor.
    Value pred = b.i32_val(1);
    mlir::LLVM::AMD::emitTDMLoadStore(
        rewriter, loc, getTypeConverter(), desc, shapePerCTA, numWarps,
        padInterval, padAmount, offset, dstPtrs, pred, multicastMask,
        elementType, barrierPtr, /*isLoad=*/true, sharedLayout, encoding, ctaId,
        *auxBits, warpUsedHint, /*isPureForm=*/true);

    rewriter.eraseOp(op);
    return success();
  }
};

struct AsyncTDMFusedCopyGlobalToLocalOpConversion
    : public ConvertOpToLLVMPattern<
          triton::amdgpu::AsyncTDMFusedCopyGlobalToLocalOp>,
      public LoadStoreConversionBase {
  AsyncTDMFusedCopyGlobalToLocalOpConversion(
      LLVMTypeConverter &converter, const AMD::TargetInfo &targetInfo,
      ModuleAxisInfoAnalysis &axisAnalysisPass, PatternBenefit benefit)
      : ConvertOpToLLVMPattern(converter, benefit),
        LoadStoreConversionBase(targetInfo, axisAnalysisPass) {}

  LogicalResult
  matchAndRewrite(triton::amdgpu::AsyncTDMFusedCopyGlobalToLocalOp op,
                  OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto auxBits = getTDMCtrlBits(op, op.getCache(), op.getCachePolicyAttr(),
                                  op.getScope(), /*isLoad=*/true, targetInfo);
    if (failed(auxBits))
      return failure();
    auto loc = op.getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    size_t numMembers = op.getDescs().size();
    int numWarps = triton::gpu::lookupNumWarps(op);
    Value ctaId = targetInfo.getClusterCTAId(rewriter, loc);

    SmallVector<mlir::LLVM::AMD::TDMFusedLoadMemberInfo, 4> members(numMembers);
    SmallVector<uint32_t, 4> memberHints;
    for (size_t i = 0; i < numMembers; ++i) {
      auto descTy = cast<triton::TensorDescType>(op.getDescs()[i].getType());
      auto dstTy = cast<MemDescType>(op.getDests()[i].getType());
      Attribute encoding = descTy.getSharedLayout();
      auto &member = members[i];

      member.elementType =
          getTypeConverter()->convertType(descTy.getElementType());
      member.sharedLayout = getTDMSharedLayout(dstTy, descTy.getShape().size());
      if (auto padded = getPaddedEncoding(encoding)) {
        assert(padded.getIntervals().size() == 1 &&
               padded.getPaddings().size() == 1);
        member.padInterval = padded.getIntervals()[0];
        member.padAmount = padded.getPaddings()[0];
      }
      if (!adaptor.getMulticastMasks().empty())
        member.multicastMask = adaptor.getMulticastMasks()[i];
      else
        member.multicastMask = emitCtaMulticastMaskIfSupported(
            rewriter, loc, targetInfo, member.sharedLayout, ctaId);

      member.sharedEncoding = encoding;
      member.shapePerCTA = llvm::to_vector(
          triton::gpu::getShapePerCTA(encoding, descTy.getShape()));
      Value desc = adaptor.getDescs()[i];
      // Fold an address/predicate-only update into the copy's descriptor
      // construction. Materializing the updated packed descriptor first adds
      // a second address decode/repack and disrupts scheduling of LDS operands
      // in software-pipelined kernels. Bounds-changing updates must remain
      // materialized: a copy clamps only by its own per-warp offsets.
      if (auto update =
              op.getDescs()[i]
                  .getDefiningOp<triton::amdgpu::UpdateTensorDescriptorOp>();
          update && !update.getClampBounds() && update.getSetBounds().empty()) {
        desc = rewriter.getRemappedValue(update.getDesc());
        for (Value offset : update.getAddOffsets())
          member.descriptorOffsets.push_back(rewriter.getRemappedValue(offset));
        if (Value pred = update.getPred())
          member.pred = rewriter.getRemappedValue(pred);
      }
      member.desc = mlir::LLVM::AMD::unpackTDMDescriptor(rewriter, loc, desc);
      member.copyOffsets.append(descTy.getShape().size(), b.i32_val(0));

      auto dstMemObj = LLVM::getSharedMemoryObjectFromStruct(
          loc, adaptor.getDests()[i], member.elementType, rewriter);
      member.dstPtrs = getTDMSharedMemoryBases(loc, rewriter, dstMemObj, dstTy);
      memberHints.push_back(static_cast<uint32_t>(op.getWarpUsedHints()[i]));
    }

    mlir::LLVM::AMD::emitTDMLoadFused(rewriter, loc, getTypeConverter(),
                                      members, numWarps, ctaId, *auxBits,
                                      memberHints);

    rewriter.eraseOp(op);
    return success();
  }
};

struct AsyncTDMCopyLocalToGlobalOpConversion
    : public ConvertOpToLLVMPattern<
          triton::amdgpu::AsyncTDMCopyLocalToGlobalOp>,
      public LoadStoreConversionBase {
  AsyncTDMCopyLocalToGlobalOpConversion(
      LLVMTypeConverter &converter, const AMD::TargetInfo &targetInfo,
      ModuleAxisInfoAnalysis &axisAnalysisPass, PatternBenefit benefit)
      : ConvertOpToLLVMPattern(converter, benefit),
        LoadStoreConversionBase(targetInfo, axisAnalysisPass) {}

  LogicalResult
  matchAndRewrite(triton::amdgpu::AsyncTDMCopyLocalToGlobalOp op,
                  OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto auxBits = getTDMCtrlBits(op, op.getCache(), op.getCachePolicyAttr(),
                                  op.getScope(), /*isLoad=*/false, targetInfo);
    if (failed(auxBits))
      return failure();
    auto loc = op.getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);

    auto tensorDescTy = op.getDesc().getType();
    auto smemTy = op.getSrc().getType();
    Type elementType = getTypeConverter()->convertType(smemTy.getElementType());

    SmallVector<Value> desc =
        mlir::LLVM::AMD::unpackTDMDescriptor(rewriter, loc, adaptor.getDesc());

    SmallVector<int64_t> blockShape = llvm::to_vector(tensorDescTy.getShape());

    assert((blockShape.size() <= 2 && desc.size() == 2) ||
           (blockShape.size() > 2 && desc.size() == 4));

    auto srcMemObj = LLVM::getSharedMemoryObjectFromStruct(
        loc, adaptor.getSrc(), elementType, rewriter);
    // Get all base pointers (multiple for partitioned encoding)
    SmallVector<Value> srcPtrs =
        getTDMSharedMemoryBases(loc, rewriter, srcMemObj, smemTy);
    // Positioning lives in the descriptor; the copy only does per-warp
    // distribution, so the user offset is zero.
    SmallVector<Value> offset(blockShape.size(), b.i32_val(0));
    int numWarps = triton::gpu::lookupNumWarps(op);

    Value barrierPtr = nullptr;
    if (op.getBarrier()) {
      auto smemObj = LLVM::getSharedMemoryObjectFromStruct(
          loc, adaptor.getBarrier(),
          typeConverter->convertType(
              op.getBarrier().getType().getElementType()),
          rewriter);
      barrierPtr = smemObj.getBase();
    }

    auto encoding = smemTy.getEncoding();
    auto paddedEnc = getPaddedEncoding(encoding);
    unsigned padInterval = 0;
    unsigned padAmount = 0;

    if (paddedEnc) {
      padInterval = paddedEnc.getIntervals()[0];
      padAmount = paddedEnc.getPaddings()[0];
    }

    triton::LinearLayout sharedLayout = toLinearLayoutIgnoringPadding(smemTy);

    auto ctaId = targetInfo.getClusterCTAId(rewriter, loc);

    auto shapePerCTA = triton::gpu::getShapePerCTA(smemTy);

    // Placeholder: the copy inherits pred from the descriptor.
    Value pred = arith::ConstantIntOp::create(rewriter, loc, 1, 32);
    mlir::LLVM::AMD::emitTDMLoadStore(
        rewriter, loc, getTypeConverter(), desc, shapePerCTA, numWarps,
        padInterval, padAmount, offset, srcPtrs, pred,
        /*multicastMask=*/{}, elementType, barrierPtr,
        /*isLoad=*/false, sharedLayout, encoding, ctaId, *auxBits,
        /*warpUsedHint=*/std::nullopt, /*isPureForm=*/true);

    rewriter.eraseOp(op);
    return success();
  }
};

struct AsyncTDMScatterOpConversion
    : public ConvertOpToLLVMPattern<triton::amdgpu::AsyncTDMScatterOp>,
      public LoadStoreConversionBase {
  AsyncTDMScatterOpConversion(LLVMTypeConverter &converter,
                              const AMD::TargetInfo &targetInfo,
                              ModuleAxisInfoAnalysis &axisAnalysisPass,
                              PatternBenefit benefit)
      : ConvertOpToLLVMPattern(converter, benefit),
        LoadStoreConversionBase(targetInfo, axisAnalysisPass) {}

  LogicalResult
  matchAndRewrite(triton::amdgpu::AsyncTDMScatterOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto auxBits = LLVM::AMD::getBufferLoadStoreCtrlBits(
        op, op.getCachePolicyAttr(), op.getScope(), /*isLoad=*/false,
        targetInfo);
    if (failed(auxBits))
      return failure();
    auto loc = op.getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);

    auto tensorDescTy = op.getDesc().getType();
    auto smemTy = op.getSrc().getType();
    Type elementType = getTypeConverter()->convertType(smemTy.getElementType());

    SmallVector<Value> desc =
        mlir::LLVM::AMD::unpackTDMDescriptor(rewriter, loc, adaptor.getDesc());

    SmallVector<int64_t> blockShape = llvm::to_vector(tensorDescTy.getShape());

    // Scatter only supports 2D tensors
    assert(blockShape.size() == 2 &&
           "TDM scatter mode only supports 2D tensors");

    auto srcMemObj = LLVM::getSharedMemoryObjectFromStruct(
        loc, adaptor.getSrc(), elementType, rewriter);
    SmallVector<Value> srcPtrs =
        getTDMSharedMemoryBases(loc, rewriter, srcMemObj, smemTy);
    int numWarps = triton::gpu::lookupNumWarps(op);

    Value barrierPtr = nullptr;
    if (op.getBarrier()) {
      auto smemObj = LLVM::getSharedMemoryObjectFromStruct(
          loc, adaptor.getBarrier(),
          typeConverter->convertType(
              op.getBarrier().getType().getElementType()),
          rewriter);
      barrierPtr = smemObj.getBase();
    }

    // Get the destination row indices for scatter
    SmallVector<Value> dstRowIndices =
        unpackTensorElements(loc, adaptor.getDstRowIndices(), rewriter,
                             op.getDstRowIndices().getType());

    auto shapePerCTA = triton::gpu::getShapePerCTA(smemTy);

    auto dstRowIndicesType =
        cast<RankedTensorType>(op.getDstRowIndices().getType());

    // Extract padding information if present
    auto paddedEnc = getPaddedEncoding(smemTy.getEncoding());
    unsigned padInterval = 0;
    unsigned padAmount = 0;
    if (paddedEnc) {
      assert(paddedEnc.getIntervals().size() == 1 &&
             paddedEnc.getPaddings().size() == 1);
      padInterval = paddedEnc.getIntervals()[0];
      padAmount = paddedEnc.getPaddings()[0];
    }

    // Create the CGA layout
    triton::LinearLayout sharedLayout =
        triton::gpu::toLinearLayoutIgnoringPadding(smemTy);
    auto kBlock = rewriter.getStringAttr("block");
    auto cgaLayout = sharedLayout.sublayout(
        {kBlock}, to_vector(sharedLayout.getOutDimNames()));
    auto ctaId = targetInfo.getClusterCTAId(rewriter, loc);

    if (failed(mlir::LLVM::AMD::emitTDMGatherScatter(
            rewriter, loc, getTypeConverter(), desc, shapePerCTA, padInterval,
            padAmount, srcPtrs, /*multicastMask=*/{}, elementType, barrierPtr,
            sharedLayout, cgaLayout, ctaId, dstRowIndices,
            /*isGather=*/false, numWarps, dstRowIndicesType, *auxBits)))
      return failure();

    rewriter.eraseOp(op);
    return success();
  }
};

struct AsyncTDMGatherOpConversion
    : public ConvertOpToLLVMPattern<triton::amdgpu::AsyncTDMGatherOp>,
      public LoadStoreConversionBase {
  AsyncTDMGatherOpConversion(LLVMTypeConverter &converter,
                             const AMD::TargetInfo &targetInfo,
                             ModuleAxisInfoAnalysis &axisAnalysisPass,
                             PatternBenefit benefit)
      : ConvertOpToLLVMPattern(converter, benefit),
        LoadStoreConversionBase(targetInfo, axisAnalysisPass) {}

  LogicalResult
  matchAndRewrite(triton::amdgpu::AsyncTDMGatherOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto auxBits = LLVM::AMD::getBufferLoadStoreCtrlBits(
        op, op.getCachePolicyAttr(), op.getScope(), /*isLoad=*/true,
        targetInfo);
    if (failed(auxBits))
      return failure();
    auto loc = op.getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);

    auto tensorDescTy = op.getDesc().getType();
    auto smemTy = op.getDst().getType();
    auto paddedEnc = getPaddedEncoding(smemTy.getEncoding());
    Type elementType = getTypeConverter()->convertType(smemTy.getElementType());

    SmallVector<Value> desc =
        mlir::LLVM::AMD::unpackTDMDescriptor(rewriter, loc, adaptor.getDesc());

    SmallVector<int64_t> blockShape = llvm::to_vector(tensorDescTy.getShape());

    // Gather only supports 2D tensors
    assert(blockShape.size() == 2 &&
           "TDM gather mode only supports 2D tensors");

    auto dstMemObj = LLVM::getSharedMemoryObjectFromStruct(
        loc, adaptor.getDst(), elementType, rewriter);
    SmallVector<Value> dstPtrs =
        getTDMSharedMemoryBases(loc, rewriter, dstMemObj, smemTy);
    int numWarps = triton::gpu::lookupNumWarps(op);

    Value barrierPtr = nullptr;
    if (op.getBarrier()) {
      auto smemObj = LLVM::getSharedMemoryObjectFromStruct(
          loc, adaptor.getBarrier(),
          typeConverter->convertType(
              op.getBarrier().getType().getElementType()),
          rewriter);
      barrierPtr = smemObj.getBase();
    }

    // Get the source row indices for gather
    SmallVector<Value> srcRowIndices =
        unpackTensorElements(loc, adaptor.getSrcRowIndices(), rewriter,
                             op.getSrcRowIndices().getType());

    auto shapePerCTA = triton::gpu::getShapePerCTA(smemTy);

    auto srcRowIndicesType =
        cast<RankedTensorType>(op.getSrcRowIndices().getType());

    // Create the CGA layout
    triton::LinearLayout sharedLayout =
        triton::gpu::toLinearLayoutIgnoringPadding(smemTy);
    unsigned padInterval = 0;
    unsigned padAmount = 0;
    if (paddedEnc) {
      assert(paddedEnc.getIntervals().size() == 1 &&
             paddedEnc.getPaddings().size() == 1);
      padInterval = paddedEnc.getIntervals()[0];
      padAmount = paddedEnc.getPaddings()[0];
    }

    auto kBlock = rewriter.getStringAttr("block");
    auto cgaLayout = sharedLayout.sublayout(
        {kBlock}, to_vector(sharedLayout.getOutDimNames()));
    auto ctaId = targetInfo.getClusterCTAId(rewriter, loc);

    Value multicastMask = emitCtaMulticastMaskIfSupported(
        rewriter, loc, targetInfo, sharedLayout, ctaId);

    if (failed(mlir::LLVM::AMD::emitTDMGatherScatter(
            rewriter, loc, getTypeConverter(), desc, shapePerCTA, padInterval,
            padAmount, dstPtrs, multicastMask, elementType, barrierPtr,
            sharedLayout, cgaLayout, ctaId, srcRowIndices,
            /*isGather=*/true, numWarps, srcRowIndicesType, *auxBits)))
      return failure();

    rewriter.eraseOp(op);
    return success();
  }
};

struct StoreOpConversion : public ConvertOpToLLVMPattern<triton::StoreOp>,
                           public LoadStoreConversionBase {
  StoreOpConversion(LLVMTypeConverter &converter,
                    const AMD::TargetInfo &targetInfo,
                    ModuleAxisInfoAnalysis &axisAnalysisPass,
                    PatternBenefit benefit)
      : ConvertOpToLLVMPattern(converter, benefit),
        LoadStoreConversionBase(targetInfo, axisAnalysisPass) {}

  LogicalResult
  matchAndRewrite(triton::StoreOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto cacheModifier = LLVM::AMD::getCacheModifier(op.getCachePolicyAttr());
    if (failed(cacheModifier)) {
      op.emitOpError("target cache policy is not supported on AMD targets");
      return failure();
    }
    triton::EvictionPolicy evict = triton::EvictionPolicy::NORMAL;
    if (op.getCachePolicyAttr())
      if (auto policyAttr =
              dyn_cast<triton::CachePolicyAttr>(op.getCachePolicyAttr()))
        evict = policyAttr.getEvictionPolicy();
    Value ptr = op.getPtr();
    Value value = op.getValue();
    Value mask = op.getMask();

    Value llPtr = adaptor.getPtr();
    Value llMask = adaptor.getMask();
    Value llValue = adaptor.getValue();

    auto loc = op->getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    MLIRContext *ctx = rewriter.getContext();
    auto moduleOp = op->getParentOfType<ModuleOp>();

    auto valueTy = value.getType();
    Type valueElemTy =
        typeConverter->convertType(getElementTypeOrSelf(valueTy));

    // Determine the vectorization size
    unsigned vec = getVectorSize(ptr, axisAnalysisPass);
    unsigned elemsPerThread = getTotalElemsPerThread(ptr.getType());

    auto ptrElems = unpackTensorElements(loc, llPtr, rewriter, ptr.getType());
    auto valueElems =
        unpackTensorElements(loc, llValue, rewriter, op.getValue().getType());
    assert(ptrElems.size() == valueElems.size());

    SmallVector<Value> maskElems =
        getMaskElemsAndUpdateVeclen(rewriter, loc, llMask, mask, vec);

    const size_t valueElemNBits =
        std::max<int>(8, valueElemTy.getIntOrFloatBitWidth());
    const size_t valueElemNBytes = valueElemNBits / 8;

    auto cacheMod = *cacheModifier;
    const int numVecs = elemsPerThread / vec;
    auto freeVarMasks = getFreeVariableMasks(valueTy);
    Value threadPred = emitRedundantThreadPredicateNonNull(
        freeVarMasks, rewriter, loc, targetInfo);
    uint32_t regMask = freeVarMasks[str_attr("register")];
    auto registerRadices = getRegisterRadices(valueTy);
    for (size_t vecStart = 0; vecStart < elemsPerThread; vecStart += vec) {
      if (!isCanonicalRegisterIndex(vecStart, regMask, registerRadices)) {
        // Don't emit store ops for redundant elements within a thread
        continue;
      }

      Value pred =
          llMask ? b.and_(threadPred, maskElems[vecStart]) : threadPred;

      auto vecTy = LLVM::getVectorType(valueElemTy, vec);

      const size_t maxWordWidth = std::max<size_t>(32, valueElemNBits);
      const size_t totalWidth = valueElemNBits * vec;
      const size_t width = std::min(totalWidth, maxWordWidth);
      const size_t nWords = std::max<size_t>(1, totalWidth / width);
      const size_t wordNElems = width / valueElemNBits;
      assert(wordNElems * nWords * numVecs == elemsPerThread);

      SmallVector<std::pair<Value, std::string>> asmArgs;
      Value elem = valueElems[vecStart];
      Value ptr = ptrElems[vecStart];

      // Create the store val
      Value storeVal = packElementRangeIntoVector(
          rewriter, this->getTypeConverter(), loc, cast<VectorType>(vecTy),
          valueElems, vecStart);
      llStore(rewriter, loc, ptr, storeVal, pred, cacheMod, evict);
    } // end vec
    rewriter.eraseOp(op);
    return success();
  }
};

struct BufferAtomicRMWOpConversion
    : public ConvertOpToLLVMPattern<triton::amdgpu::BufferAtomicRMWOp>,
      public LoadStoreConversionBase {
  BufferAtomicRMWOpConversion(LLVMTypeConverter &converter,
                              const AMD::TargetInfo &targetInfo,
                              ModuleAxisInfoAnalysis &axisAnalysisPass,
                              PatternBenefit benefit)
      : ConvertOpToLLVMPattern(converter, benefit),
        LoadStoreConversionBase(targetInfo, axisAnalysisPass) {}

  LogicalResult
  matchAndRewrite(triton::amdgpu::BufferAtomicRMWOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = op->getLoc();
    insertAtomicOrderingBarriers(op, op.getSem(), op.getScope(), rewriter,
                                 targetInfo);
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    LLVM::AMD::BufferEmitter bufferEmitter(rewriter, loc, targetInfo);

    // original values
    Value ptr = op.getPtr();
    Value offset = op.getOffsets();
    Value mask = op.getMask();
    Value data = op.getValue();
    auto atomicRmwAttr = op.getAtomicRmwOp();

    Value llPtr = adaptor.getPtr();
    Value llOffset = adaptor.getOffsets();
    Value llMask = adaptor.getMask();
    Value llData = adaptor.getValue();

    // Determine the vectorization size
    Type valueTy = data.getType();
    Type valueElemTy =
        typeConverter->convertType(getElementTypeOrSelf(valueTy));
    Type ptrType = getPointerTypeWithShape(ptr, offset);

    unsigned numElems = getUniqueElemsPerThread(ptrType);
    unsigned vec = getVectorSize(ptr, offset, axisAnalysisPass);
    unsigned contiguity = op.getContiguity();
    if (contiguity > numElems || numElems % contiguity != 0)
      return rewriter.notifyMatchFailure(
          op, "contiguity must divide the per-thread element count");
    // Preserve alignment proven before the buffer op reduced a tensor pointer
    // to a scalar resource descriptor plus tensor offsets.
    FailureOr<unsigned> maybeVec =
        applyContiguityRequirement(op, vec, contiguity, ptrType);
    if (failed(maybeVec))
      return failure();
    vec = *maybeVec;

    // A buffer atomic emits one instruction for every `vec` elements, so a
    // mask must be uniform across that whole group. In particular, apply the
    // mask restriction before selecting packed 16-bit atomics: scalar f16 and
    // bf16 buffer atomic instructions do not exist.
    SmallVector<Value> maskElems;
    if (llMask) {
      vec = std::min<unsigned>(vec, getMaskAlignment(mask));
      maskElems = unpackLLElements(loc, llMask, rewriter);
    }

    // v4f16 and v4bf16 variants of buffer atomics do not exist.
    // only v2f16 and v2bf16.
    if (valueElemTy.isBF16() || valueElemTy.isF16()) {
      // We clamp to the only supported vectorization width here (2).
      // In ConvertToBufferOps we check that we have a large enough vector size
      if (vec < 2)
        return op.emitOpError(
            "16-bit buffer atomics require two contiguous elements per "
            "thread after applying the mask");
      vec = 2u;
      // The max width of a buffer atomic op is 64-bits
      // Some types like F32 don't have a 2x vectorized version
    } else if (valueElemTy.isF32() || valueElemTy.isF64() ||
               valueElemTy.isInteger(32) || valueElemTy.isInteger(64)) {
      vec = 1u;
    }

    // Get the offsets and value
    SmallVector<Value> offsetElems = unpackLLElements(loc, llOffset, rewriter);
    SmallVector<Value> valueElems = unpackLLElements(loc, llData, rewriter);

    Value rsrcDesc =
        bufferEmitter.createResourceDescriptor(llPtr, /*numRecords=*/Value());
    SmallVector<Value> loadedVals;

    // We need to manually emit memory fences (LLVM doesn't do this for buffer
    // ops) see: https://llvm.org/docs/AMDGPUUsage.html#memory-model-gfx942
    auto memOrdering = op.getSem();
    auto memScope = op.getScope();
    if (failed(emitFence(op, rewriter, loc, memOrdering, memScope,
                         true /*preAtomic*/))) {
      return failure();
    }

    mlir::Operation *lastRMWOp;

    //    We set GLC=1, to return the old value. Atomics in GFX942 execute with
    //    either device (default) or system scope (controlled by the sc1 flag).
    //    This is distinct from the memory scope of the atomic (i.e, the memory
    //    fences which appear before/after the ops).

    // Check if the op has users, if it does we set GLC=1, otherwise GLC=0
    bool hasUsers = !op.getResult().use_empty();

    auto freeVarMasks = getFreeVariableMasks(valueTy);
    Value threadPred = emitRedundantThreadPredicateNonNull(
        freeVarMasks, rewriter, loc, targetInfo);
    for (size_t vecStart = 0; vecStart < numElems; vecStart += vec) {
      Value pred =
          llMask ? b.and_(threadPred, maskElems[vecStart]) : threadPred;

      Type vecTy = LLVM::getVectorType(valueElemTy, vec);
      Value falseVal = createZeroVector(rewriter, loc, cast<VectorType>(vecTy));
      // Create the store val
      Value storeVal = packElementRangeIntoVector(
          rewriter, this->getTypeConverter(), loc, cast<VectorType>(vecTy),
          valueElems, vecStart);

      Value loadVal = bufferEmitter.emitAtomicRMW(
          atomicRmwAttr, vecTy, rsrcDesc, offsetElems[vecStart], storeVal, pred,
          hasUsers, op.getClusterScope());
      // Track the last op, so we can emit a fenceop after the loop
      lastRMWOp = loadVal.getDefiningOp();

      for (size_t ii = 0; ii < vec; ++ii) {
        Value vecIdx = createIndexAttrConstant(
            rewriter, loc, getTypeConverter()->getIndexType(), ii);
        Value loaded = b.extract_element(valueElemTy, loadVal, vecIdx);
        loadedVals.push_back(loaded);
      }
    } // end vec

    // Acquire Fence post-atomic
    if (failed(emitFence(op, rewriter, lastRMWOp->getLoc(), memOrdering,
                         memScope, false /*preAtomic*/))) {
      return failure();
    }

    finalizeAtomicResults(op, rewriter, loadedVals, threadPred, targetInfo,
                          getTypeConverter());
    return success();
  }
};

struct BufferAtomicCASOpConversion
    : public ConvertOpToLLVMPattern<triton::amdgpu::BufferAtomicCASOp>,
      public LoadStoreConversionBase {
  BufferAtomicCASOpConversion(LLVMTypeConverter &converter,
                              const AMD::TargetInfo &targetInfo,
                              ModuleAxisInfoAnalysis &axisAnalysisPass,
                              PatternBenefit benefit)
      : ConvertOpToLLVMPattern(converter, benefit),
        LoadStoreConversionBase(targetInfo, axisAnalysisPass) {}

  LogicalResult
  matchAndRewrite(triton::amdgpu::BufferAtomicCASOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = op->getLoc();
    insertAtomicOrderingBarriers(op, op.getSem(), op.getScope(), rewriter,
                                 targetInfo);
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    LLVM::AMD::BufferEmitter bufferEmitter(rewriter, loc, targetInfo);

    // original values
    Value ptr = op.getPtr();
    Value offset = op.getOffsets();
    Value cmp = op.getCmp();
    Value val = op.getVal();

    Value llPtr = adaptor.getPtr();
    Value llOffset = adaptor.getOffsets();
    Value llVal = adaptor.getVal();
    Value llCmp = adaptor.getCmp();

    // Determine the vectorization size
    Type valueTy = val.getType();
    Type valueElemTy =
        typeConverter->convertType(getElementTypeOrSelf(valueTy));
    Type ptrType = getPointerTypeWithShape(ptr, offset);

    unsigned numElems = getUniqueElemsPerThread(ptrType);
    // Max supported vectorization for i32 and i64 is 1x
    // on CDNA3 and CDNA4
    // BUFFER_ATOMIC_CMPSWAP(i32) and BUFFER_ATOMIC_CMPSWAP_X2(i64)
    unsigned vec = 1u;

    // Get the offsets, val, and cmp
    SmallVector<Value> offsetElems =
        unpackUniqueTensorElements(loc, llOffset, rewriter);
    SmallVector<Value> valElems =
        unpackUniqueTensorElements(loc, llVal, rewriter);
    SmallVector<Value> cmpElems =
        unpackUniqueTensorElements(loc, llCmp, rewriter);

    Value rsrcDesc =
        bufferEmitter.createResourceDescriptor(llPtr, /*numRecords=*/Value());
    SmallVector<Value> loadedVals;

    // We need to manually emit memory fences (LLVM doesn't do this for buffer
    // ops)
    auto memOrdering = op.getSem();
    auto memScope = op.getScope();
    // Release Fence pre-atomic
    if (failed(emitFence(op, rewriter, loc, memOrdering, memScope,
                         true /*preAtomic*/))) {
      return failure();
    }

    mlir::Operation *lastCASOp;

    // Check if the op has users, if it does we set GLC=1, otherwise GLC=0
    auto opUsers = op.getResult().getUsers();
    bool hasUsers = !op.getResult().use_empty();
    auto moduleOp = op->getParentOfType<ModuleOp>();
    auto freeVarMasks = getFreeVariableMasks(valueTy);
    Value threadPred = emitRedundantThreadPredicateNonNull(
        freeVarMasks, rewriter, loc, targetInfo);

    for (size_t vecStart = 0; vecStart < numElems; vecStart += vec) {
      Type vecTy = LLVM::getVectorType(valueElemTy, vec);
      Value pred = threadPred;
      // Create the store val
      Value casStoreVal = packElementRangeIntoVector(
          rewriter, this->getTypeConverter(), loc, cast<VectorType>(vecTy),
          valElems, vecStart);
      // Create the cmp val
      Value casCmpVal = packElementRangeIntoVector(
          rewriter, this->getTypeConverter(), loc, cast<VectorType>(vecTy),
          cmpElems, vecStart);

      Value loadVal =
          bufferEmitter.emitAtomicCAS(vecTy, rsrcDesc, offsetElems[vecStart],
                                      casCmpVal, casStoreVal, pred, hasUsers);
      // Track the last op, so we can emit a fenceop after the loop
      lastCASOp = loadVal.getDefiningOp();

      for (size_t ii = 0; ii < vec; ++ii) {
        Value vecIdx = createIndexAttrConstant(
            rewriter, loc, getTypeConverter()->getIndexType(), ii);
        Value loaded = b.extract_element(valueElemTy, loadVal, vecIdx);
        loadedVals.push_back(loaded);
      }
    } // end vec

    // Emit post-atomic acquire fence
    if (failed(emitFence(op, rewriter, lastCASOp->getLoc(), memOrdering,
                         memScope, false /*preAtomic*/))) {
      return failure();
    }

    finalizeAtomicResults(op, rewriter, loadedVals, threadPred, targetInfo,
                          getTypeConverter());
    return success();
  }
};

struct BufferAtomicLoadOpConversion
    : public ConvertOpToLLVMPattern<triton::amdgpu::BufferAtomicLoadOp>,
      public LoadStoreConversionBase {
  BufferAtomicLoadOpConversion(LLVMTypeConverter &converter,
                               const AMD::TargetInfo &targetInfo,
                               ModuleAxisInfoAnalysis &axisAnalysisPass,
                               PatternBenefit benefit)
      : ConvertOpToLLVMPattern(converter, benefit),
        LoadStoreConversionBase(targetInfo, axisAnalysisPass) {}

  LogicalResult
  matchAndRewrite(triton::amdgpu::BufferAtomicLoadOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    // The access is coherent at the op's scope; ordering comes from the
    // barriers and fence below, as for tt.atomic_load.
    auto aux = LLVM::AMD::getBufferLoadStoreCtrlBits(
        op, /*cachePolicy=*/Attribute(), op.getScope(), /*isLoad=*/true,
        targetInfo);
    if (failed(aux))
      return failure();
    auto loc = op.getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    auto sem = op.getSem();
    insertAtomicOrderingBarriers(op, sem, op.getScope(), rewriter, targetInfo);
    LLVM::AMD::BufferEmitter bufferEmitter(rewriter, loc, targetInfo);

    Type resultTy = op.getType();
    Type valueElemTy =
        typeConverter->convertType(getElementTypeOrSelf(resultTy));
    SmallVector<Value> offsetElems =
        unpackUniqueTensorElements(loc, adaptor.getOffsets(), rewriter);
    SmallVector<Value> maskElems;
    if (adaptor.getMask())
      maskElems = unpackUniqueTensorElements(loc, adaptor.getMask(), rewriter);
    auto soffsetBytes = getAtomicScalarOffsetBytes(
        op, rewriter, loc, bufferEmitter, valueElemTy, op.getSoffset(),
        adaptor.getSoffset(), offsetElems.size());
    if (failed(soffsetBytes))
      return failure();
    Value rsrcDesc =
        getResourceDescriptor(bufferEmitter, op.getPtr(), adaptor.getPtr());

    // Only one thread loads each element; finalizeAtomicResults broadcasts
    // its value so that every copy of the element agrees.
    Value threadPred = emitRedundantThreadPredicateNonNull(
        getFreeVariableMasks(resultTy), rewriter, loc, targetInfo);
    Type vecTy = LLVM::getVectorType(valueElemTy, 1);
    SmallVector<Value> loadedVals;
    for (size_t i = 0; i < offsetElems.size(); ++i) {
      Value pred =
          maskElems.empty() ? threadPred : b.and_(threadPred, maskElems[i]);
      Value loaded = bufferEmitter.emitAtomicLoad(
          vecTy, rsrcDesc, offsetElems[i], (*soffsetBytes)[i], pred, *aux);
      loadedVals.push_back(
          b.extract_element(valueElemTy, loaded, b.i32_val(0)));
    }

    if (sem == triton::MemSemantic::ACQUIRE)
      LLVM::FenceOp::create(rewriter, loc, LLVM::AtomicOrdering::acquire,
                            targetInfo.getAtomicSyncScope(op.getScope()));
    finalizeAtomicResults(op, rewriter, loadedVals, threadPred, targetInfo,
                          getTypeConverter());
    return success();
  }
};

struct BufferAtomicStoreOpConversion
    : public ConvertOpToLLVMPattern<triton::amdgpu::BufferAtomicStoreOp>,
      public LoadStoreConversionBase {
  BufferAtomicStoreOpConversion(LLVMTypeConverter &converter,
                                const AMD::TargetInfo &targetInfo,
                                ModuleAxisInfoAnalysis &axisAnalysisPass,
                                PatternBenefit benefit)
      : ConvertOpToLLVMPattern(converter, benefit),
        LoadStoreConversionBase(targetInfo, axisAnalysisPass) {}

  LogicalResult
  matchAndRewrite(triton::amdgpu::BufferAtomicStoreOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    // LLVM has no atomic buffer store intrinsic; like its own lowering of
    // atomic stores through buffer pointers, emit a store coherent at the
    // op's scope, after a release fence when required.
    auto aux = LLVM::AMD::getBufferLoadStoreCtrlBits(
        op, /*cachePolicy=*/Attribute(), op.getScope(), /*isLoad=*/false,
        targetInfo);
    if (failed(aux))
      return failure();
    auto loc = op.getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    insertAtomicOrderingBarriers(op, op.getSem(), op.getScope(), rewriter,
                                 targetInfo);
    LLVM::AMD::BufferEmitter bufferEmitter(rewriter, loc, targetInfo);

    Type valueTy = op.getValue().getType();
    Type valueElemTy =
        typeConverter->convertType(getElementTypeOrSelf(valueTy));
    SmallVector<Value> offsetElems =
        unpackUniqueTensorElements(loc, adaptor.getOffsets(), rewriter);
    SmallVector<Value> valueElems =
        unpackUniqueTensorElements(loc, adaptor.getValue(), rewriter);
    SmallVector<Value> maskElems;
    if (adaptor.getMask())
      maskElems = unpackUniqueTensorElements(loc, adaptor.getMask(), rewriter);
    auto soffsetBytes = getAtomicScalarOffsetBytes(
        op, rewriter, loc, bufferEmitter, valueElemTy, op.getSoffset(),
        adaptor.getSoffset(), offsetElems.size());
    if (failed(soffsetBytes))
      return failure();
    Value rsrcDesc =
        getResourceDescriptor(bufferEmitter, op.getPtr(), adaptor.getPtr());

    if (op.getSem() == triton::MemSemantic::RELEASE)
      LLVM::FenceOp::create(rewriter, loc, LLVM::AtomicOrdering::release,
                            targetInfo.getAtomicSyncScope(op.getScope()));

    // Only one thread stores each element.
    Value threadPred = emitRedundantThreadPredicateNonNull(
        getFreeVariableMasks(valueTy), rewriter, loc, targetInfo);
    auto vecTy = cast<VectorType>(LLVM::getVectorType(valueElemTy, 1));
    for (size_t i = 0; i < offsetElems.size(); ++i) {
      Value pred =
          maskElems.empty() ? threadPred : b.and_(threadPred, maskElems[i]);
      Value value = packElementRangeIntoVector(rewriter, getTypeConverter(),
                                               loc, vecTy, valueElems, i);
      bufferEmitter.emitStore(rsrcDesc, offsetElems[i], (*soffsetBytes)[i],
                              value, pred, *aux);
    }
    rewriter.eraseOp(op);
    return success();
  }
};

struct BufferStoreOpConversion
    : public ConvertOpToLLVMPattern<triton::amdgpu::BufferStoreOp>,
      public LoadStoreConversionBase {
  BufferStoreOpConversion(LLVMTypeConverter &converter,
                          const AMD::TargetInfo &targetInfo,
                          ModuleAxisInfoAnalysis &axisAnalysisPass,
                          PatternBenefit benefit)
      : ConvertOpToLLVMPattern(converter, benefit),
        LoadStoreConversionBase(targetInfo, axisAnalysisPass) {}

  LogicalResult
  matchAndRewrite(triton::amdgpu::BufferStoreOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto aux = LLVM::AMD::getBufferLoadStoreCtrlBits(
        op, op.getCachePolicyAttr(), op.getScope(), /*isLoad=*/false,
        targetInfo);
    if (failed(aux))
      return failure();
    auto loc = op->getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    LLVM::AMD::BufferEmitter bufferEmitter(rewriter, loc, targetInfo);

    // original values
    Value ptr = op.getPtr();
    Value offset = op.getOffsets();
    Value mask = op.getMask();
    Value data = op.getValue();

    Value llPtr = adaptor.getPtr();
    Value llOffset = adaptor.getOffsets();
    Value llMask = adaptor.getMask();
    Value llData = adaptor.getValue();

    // Determine the vectorization size
    Type valueTy = data.getType();
    Type valueElemTy =
        typeConverter->convertType(getElementTypeOrSelf(valueTy));
    Type ptrType = getPointerTypeWithShape(ptr, offset);

    unsigned numElems = getTotalElemsPerThread(ptrType);
    unsigned vec = getVectorSize(ptr, offset, axisAnalysisPass);

    // Get the offsets and value
    SmallVector<Value> offsetElems = unpackTensorElements(
        loc, llOffset, rewriter, op.getOffsets().getType());
    SmallVector<Value> valueElems =
        unpackTensorElements(loc, llData, rewriter, data.getType());

    // Get the scalar offset. A tensor soffset needs one value per vector.
    Value soffset = op.getSoffset();
    bool tensorSoffset = soffset && isa<RankedTensorType>(soffset.getType());
    SmallVector<Value> soffsetElems;
    Value soffsetBytes;
    if (tensorSoffset) {
      // It goes in the scalar offset register, so it must be the same across
      // the lanes of an access, and across the elements of a vector.
      if (!isLaneUniform(soffset))
        return op.emitOpError(
            "can't prove the soffset tensor is the same across the lanes of "
            "a wave");
      vec = std::min<unsigned>(vec, axisAnalysisPass.getMaskAlignment(soffset));
      soffsetElems = unpackTensorElements(loc, adaptor.getSoffset(), rewriter,
                                          soffset.getType());
    } else {
      soffsetBytes =
          bufferEmitter.getScalarOffsetBytes(valueElemTy, adaptor.getSoffset());
    }

    // Get the mask
    SmallVector<Value> maskElems =
        getMaskElemsAndUpdateVeclen(rewriter, loc, llMask, mask, vec);

    // A trusted hint includes mask uniformity, so apply it after conservative
    // mask analysis. It still cannot exceed the physical register layout or
    // AMD's 128-bit buffer-store instruction width.
    vec = std::max(vec, op.getContiguity());
    auto valueTensorTy = cast<RankedTensorType>(valueTy);
    auto order = triton::gpu::getOrder(valueTensorTy);
    auto contigPerThread = triton::gpu::getContigPerThread(valueTensorTy);
    assert(!order.empty() && order.front() < contigPerThread.size());
    vec = std::min(vec, contigPerThread[order.front()]);
    constexpr unsigned maxStoreVectorBits = 128;
    unsigned elementBits = std::max(8u, valueElemTy.getIntOrFloatBitWidth());
    vec = std::min(vec, std::max(1u, maxStoreVectorBits / elementBits));

    Value rsrcDesc = getResourceDescriptor(bufferEmitter, ptr, llPtr);
    MLIRContext *ctx = rewriter.getContext();
    auto moduleOp = op->getParentOfType<ModuleOp>();
    auto freeVarMasks = getFreeVariableMasks(valueTy);
    Value threadPred = emitRedundantThreadPredicateNonNull(
        freeVarMasks, rewriter, loc, targetInfo);
    uint32_t regMask = freeVarMasks[str_attr("register")];
    auto registerRadices = getRegisterRadices(valueTy);
    for (size_t vecStart = 0; vecStart < numElems; vecStart += vec) {
      if (!isCanonicalRegisterIndex(vecStart, regMask, registerRadices)) {
        // Don't emit store ops for redundant elements within a thread
        continue;
      }

      Value pred =
          llMask ? b.and_(threadPred, maskElems[vecStart]) : threadPred;

      Type vecTy = LLVM::getVectorType(valueElemTy, vec);
      // Create the store val
      Value storeVal = packElementRangeIntoVector(
          rewriter, this->getTypeConverter(), loc, cast<VectorType>(vecTy),
          valueElems, vecStart);
      Value vecSoffsetBytes =
          tensorSoffset
              ? getTensorScalarOffsetBytes(rewriter, loc, bufferEmitter,
                                           valueElemTy, soffsetElems[vecStart])
              : soffsetBytes;
      bufferEmitter.emitStore(rsrcDesc, offsetElems[vecStart], vecSoffsetBytes,
                              storeVal, pred, *aux);
    } // end vec

    rewriter.eraseOp(op);
    return success();
  }
};

struct AtomicCASOpConversion
    : public ConvertOpToLLVMPattern<triton::AtomicCASOp>,
      public LoadStoreConversionBase {
  AtomicCASOpConversion(LLVMTypeConverter &converter,
                        const AMD::TargetInfo &targetInfo,
                        ModuleAxisInfoAnalysis &axisAnalysisPass,
                        PatternBenefit benefit)
      : ConvertOpToLLVMPattern(converter, benefit),
        LoadStoreConversionBase(targetInfo, axisAnalysisPass) {}

  LogicalResult
  matchAndRewrite(triton::AtomicCASOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (lookupNumCTAs(op) > 1 &&
        !isa<RankedTensorType>(op.getResult().getType()))
      return op.emitError(
          "scalar atomic CAS is not supported in multi-CTA kernels on AMD");

    // extract relevant info from Module
    auto loc = op.getLoc();
    insertAtomicOrderingBarriers(op, op.getSem(), op.getScope(), rewriter,
                                 targetInfo);
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    MLIRContext *ctx = rewriter.getContext();
    Value ptr = op.getPtr();

    Value llPtr = adaptor.getPtr();
    Value llCmp = adaptor.getCmp();
    Value llVal = adaptor.getVal();

    // prep data by unpacking to get data ready
    auto ptrElements = unpackUniqueTensorElements(loc, llPtr, rewriter);
    auto cmpElements = unpackUniqueTensorElements(loc, llCmp, rewriter);
    auto valElements = unpackUniqueTensorElements(loc, llVal, rewriter);

    auto memOrdering = op.getSem();
    auto atomicMemOrdering = getMemoryOrdering(memOrdering);
    if (!atomicMemOrdering)
      return rewriter.notifyMatchFailure(op, "Unknown AMDGPU memory ordering");
    auto scope = getAMDGPUMemScopeStr(op.getScope());
    if (!scope)
      return rewriter.notifyMatchFailure(op, "Unknown AMDGPU memory scope");

    Type valueElemTy = valElements.front().getType();
    auto valueElemNBits = valueElemTy.getIntOrFloatBitWidth();
    Type valueElemIntTy{};
    if (!valueElemTy.isSignlessInteger()) {
      valueElemIntTy = rewriter.getIntegerType(valueElemNBits);
    }
    auto elemsPerThread = getUniqueElemsPerThread(op.getVal().getType());
    SmallVector<Value> resultVals(elemsPerThread);

    auto successOrdering = *atomicMemOrdering;
    auto failureOrdering = LLVM::AtomicOrdering::monotonic;
    auto scopeStr = StringRef(scope.value());

    auto freeVarMasks = getFreeVariableMasks(op.getPtr().getType());
    Value threadPred = emitRedundantThreadPredicateNonNull(
        freeVarMasks, rewriter, loc, targetInfo);

    // atomic ops
    for (size_t i = 0; i < elemsPerThread; i += 1) {
      Value casVal = valElements[i];
      Value casCmp = cmpElements[i];
      Value casPtr = ptrElements[i];
      if (valueElemIntTy) {
        casVal = LLVM::BitcastOp::create(rewriter, loc, valueElemIntTy, casVal);
        casCmp = LLVM::BitcastOp::create(rewriter, loc, valueElemIntTy, casCmp);
      }
      auto results = emitPredicated(
          rewriter, loc, threadPred, ValueRange{b.undef(valueElemTy)}, [&] {
            auto cmpxchg = LLVM::AtomicCmpXchgOp::create(
                rewriter, loc, casPtr, casCmp, casVal, successOrdering,
                failureOrdering, scopeStr);
            Value ret = b.extract_val(
                valueElemIntTy ? valueElemIntTy : valueElemTy, cmpxchg, 0);
            if (valueElemIntTy)
              ret = LLVM::BitcastOp::create(rewriter, loc, valueElemTy, ret);
            return SmallVector<Value>{ret};
          });
      resultVals[i] = results.front();
    }

    finalizeAtomicResults(op, rewriter, resultVals, threadPred, targetInfo,
                          getTypeConverter());
    return success();
  }
};

bool supportsGlobalAtomicF16PackedAndDpp(ISAFamily isaFamily) {
  switch (isaFamily) {
  case ISAFamily::CDNA2:
  case ISAFamily::CDNA3:
  case ISAFamily::CDNA4:
    return true;
  default:
    break;
  }
  return false;
}

struct AtomicRMWOpConversion
    : public ConvertOpToLLVMPattern<triton::AtomicRMWOp>,
      public LoadStoreConversionBase {
  AtomicRMWOpConversion(LLVMTypeConverter &converter,
                        const AMD::TargetInfo &targetInfo,
                        ModuleAxisInfoAnalysis &axisAnalysisPass,
                        PatternBenefit benefit)
      : ConvertOpToLLVMPattern(converter, benefit),
        LoadStoreConversionBase(targetInfo, axisAnalysisPass) {}

  LogicalResult
  matchAndRewrite(triton::AtomicRMWOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (lookupNumCTAs(op) > 1 &&
        !isa<RankedTensorType>(op.getResult().getType()))
      return op.emitError(
          "scalar atomic RMW is not supported in multi-CTA kernels on AMD");

    auto loc = op.getLoc();
    insertAtomicOrderingBarriers(op, op.getSem(), op.getScope(), rewriter,
                                 targetInfo);
    auto b = TritonLLVMOpBuilder(loc, rewriter);

    Type atomicElementType = getElementTypeOrSelf(op.getVal().getType());
    auto binOp = matchAtomicOp(op.getAtomicRmwOp());
    // MAX/MIN normally denote signed integer atomics. Float-typed Triton IR
    // uses the same RMW enum values, so select LLVM's floating operations.
    if (isa<FloatType>(atomicElementType)) {
      if (op.getAtomicRmwOp() == RMWOp::MAX)
        binOp = LLVM::AtomicBinOp::fmax;
      else if (op.getAtomicRmwOp() == RMWOp::MIN)
        binOp = LLVM::AtomicBinOp::fmin;
    }
    if (!binOp)
      return rewriter.notifyMatchFailure(op, "Unsupported RMW operation");

    auto memOrder = getMemoryOrdering(op.getSem());
    if (!memOrder)
      return rewriter.notifyMatchFailure(op, "Unsupported RMW memory order");

    auto scopeStr = getAMDGPUMemScopeStr(op.getScope());
    if (!scopeStr)
      return rewriter.notifyMatchFailure(op, "Unsupported RMW scope");

    auto emitter =
        LLVM::AMD::AtomicRMWEmitter(targetInfo, *binOp, *memOrder, *scopeStr);

    Value val = op.getVal();
    Value ptr = op.getPtr();
    Value opResult = op.getResult();
    auto atomicRmwAttr = op.getAtomicRmwOp();

    Value llPtr = adaptor.getPtr();
    Value llVal = adaptor.getVal();
    Value llMask = adaptor.getMask();

    auto valElements = unpackUniqueTensorElements(loc, llVal, rewriter);
    auto ptrElements = unpackUniqueTensorElements(loc, llPtr, rewriter);
    SmallVector<Value> maskElements;
    if (llMask)
      maskElements = unpackUniqueTensorElements(loc, llMask, rewriter);

    auto tensorTy = dyn_cast<RankedTensorType>(opResult.getType());
    Type valueElemTy =
        tensorTy ? getTypeConverter()->convertType(tensorTy.getElementType())
                 : opResult.getType();

    int numElems = 1;
    // In the case of unpaired f16 elements utilize dpp instructions to
    // accelerate atomics. Here is an algorithm of lowering
    // tt::atomicRmwOp(%ptr, %val, %mask):
    // 0. Group thread by pairs. Master thread is (tid % 2 == 0);
    // 1. All the threads send %val to (tid - 1) thread via dppUpdateOp shl, so
    //    all the masters receive value from secondary threads;
    // 2. Take into account parity in the %mask value, build control flow
    //    structures according to it;
    // 3. Generate llvm::atomicRmwOp in the threads enabled by %mask value;
    // 4. All the threads send result of generated operation to (tid + 1) thread
    //    via dppUpdateOp shl, so all secondary thread also receive their
    //    result.
    //
    // This approach enables us to use half the active threads committing atomic
    // requests to avoid generating of code providing unified access to f16
    // element and reduce contention.
    bool applyPackingF16 = false;
    auto vec = getVectorSize(ptr, axisAnalysisPass);
    if (llMask) {
      vec = std::min<unsigned>(vec, getMaskAlignment(op.getMask()));
    }

    // CDNA3/CDNA4 arch allows to accelerate its atomics with LDS reduction
    // algorithm, which is only applicable for atomics with no return. Otherwise
    // we have to deal with an additional overhead.
    bool enableIntraWaveReduce =
        llvm::is_contained({ISAFamily::CDNA3, ISAFamily::CDNA4},
                           targetInfo.getISAFamily()) &&
        tensorTy && opResult.use_empty();

    // TODO: support data types less than 32 bits
    enableIntraWaveReduce &= valueElemTy.getIntOrFloatBitWidth() >= 32;

    if (tensorTy) {
      bool isF16Ty = valueElemTy.isF16() || valueElemTy.isBF16();
      unsigned availableVecSize = isF16Ty ? 2 : 1;
      vec = std::min<unsigned>(vec, availableVecSize);
      // Force F16 packing in the case it's not coming in as packed, but the
      // ISA can support packed atomic instructions.
      applyPackingF16 =
          supportsGlobalAtomicF16PackedAndDpp(targetInfo.getISAFamily()) &&
          vec == 1 && isF16Ty && atomicRmwAttr == RMWOp::FADD &&
          !enableIntraWaveReduce;
      numElems = tensorTy.getNumElements();

      auto threadOrder = getThreadOrder(tensorTy);
      unsigned contigWithinLanes =
          axisAnalysisPass.getAxisInfo(ptr)->getContiguity(threadOrder.front());
      enableIntraWaveReduce &= contigWithinLanes == 1;
    }

    auto vecTy = vec_ty(valueElemTy, vec);
    auto elemsPerThread = getUniqueElemsPerThread(val.getType());

    auto freeVarMasks = getFreeVariableMasks(op.getPtr().getType());
    Value threadPred = emitRedundantThreadPredicateNonNull(
        freeVarMasks, rewriter, loc, targetInfo);
    auto tid = getThreadId(rewriter, loc);

    SmallVector<Value> resultVals(elemsPerThread);
    // For multi-element release-only atomics, emit a single unconditional
    // release fence before the per-element masked branches and lower every
    // element as monotonic. Putting `release` on element 0 alone would place
    // the release sequence inside element 0's mask branch, skipping the fence
    // whenever element 0 is masked off while a later element executes.
    if (elemsPerThread > vec && op.getSem() == MemSemantic::RELEASE) {
      if (failed(emitFence(op, rewriter, loc, op.getSem(), op.getScope(),
                           /*preAtomic=*/true)))
        return failure();
      emitter.setAtomicOrdering(LLVM::AtomicOrdering::monotonic);
    }
    for (size_t i = 0; i < elemsPerThread; i += vec) {
      // TODO: in case llMask is zero we can create only one branch for all
      // elemsPerThread.
      Value rmwMask = llMask ? b.and_(threadPred, maskElements[i]) : threadPred;
      if (applyPackingF16) {
        resultVals[i] = emitter.emitPairedAtomicForEvenTID(
            rewriter, ptrElements[i], valElements[i], rmwMask);
      } else {
        Value valElement;
        if (vec == 1) {
          valElement = valElements[i];
        } else {
          Value vecVal = b.undef(vecTy);
          for (size_t ii = 0; ii < vec; ++ii)
            vecVal = b.insert_element(vecTy, vecVal, valElements[i + ii],
                                      b.i32_val(ii));
          valElement = vecVal;
        }

        // If we have a single tl.atomic_rmw that is lowered into multiple
        // llvm.atomic_rmw, and we set the ordering for each to aql_rel (the
        // default if no sem value is explicitly set in the DSL level
        // tl.atomic_add. The llvm backend will insert extra buffer invalidates
        // and L2 write backs causing a performance degradation. To avoid this
        // we set the ordering to release for the first, acquire for the last,
        // and relaxed for anything in between so that only a single set of
        // buffer_inv and buffer_wbl2 instructions are inserted by the backend
        // for any "cluster" of atomic ops.
        if ((vec > 1 || elemsPerThread > 1) &&
            op.getSem() == MemSemantic::ACQUIRE_RELEASE) {
          if (i == 0) {
            // First
            emitter.setAtomicOrdering(LLVM::AtomicOrdering::release);
          } else if (i == elemsPerThread - vec) {
            // Last
            emitter.setAtomicOrdering(LLVM::AtomicOrdering::acquire);
          } else {
            // Middle
            emitter.setAtomicOrdering(LLVM::AtomicOrdering::monotonic);
          }
        }

        Value retVal =
            emitter.emitAtomicRMW(rewriter, ptrElements[i], valElement, rmwMask,
                                  enableIntraWaveReduce);

        for (int ii = 0; ii < vec; ++ii) {
          resultVals[i + ii] =
              vec == 1 ? retVal
                       : b.extract_element(valueElemTy, retVal, b.i32_val(ii));
        }
      }
    }
    finalizeAtomicResults(op, rewriter, resultVals, threadPred, targetInfo,
                          getTypeConverter());
    return success();
  }
};

// Lower ttg.async_wait directly to wait_asyncmark for architectures that use
// asyncmark-based synchronization (CDNA3/CDNA4). The commit group count from
// ttg.async_wait is passed through without clamping since LLVM will compute
// the final waitcnt based on #instructions instead of #commitGroups.
struct TTGAsyncWaitOpConversion : public ConvertOpToLLVMPattern<AsyncWaitOp> {
  TTGAsyncWaitOpConversion(LLVMTypeConverter &converter,
                           const AMD::TargetInfo &targetInfo,
                           PatternBenefit benefit)
      : ConvertOpToLLVMPattern(converter, benefit), targetInfo(targetInfo) {}

  LogicalResult
  matchAndRewrite(AsyncWaitOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (!targetInfo.useAsyncMarks())
      return rewriter.notifyMatchFailure(
          op, "ttg.async_wait should have been lowered to amdg.async_wait by "
              "UpdateAsyncWaitCount for non-asyncmark targets");

    auto loc = op->getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);

    // Pass through the commit group count. LLVM will compute the correct
    // vmcnt based on asyncmark/wait_asyncmark markers.
    ROCDL::WaitAsyncmarkOp::create(rewriter, loc, op.getNum());

    // Drop the result AsyncToken
    rewriter.replaceOp(op, b.i32_val(0));
    return success();
  }

private:
  const AMD::TargetInfo &targetInfo;
};

struct AsyncWaitOpConversion
    : public ConvertOpToLLVMPattern<amdgpu::AsyncWaitOp> {
  AsyncWaitOpConversion(LLVMTypeConverter &converter,
                        const AMD::TargetInfo &targetInfo,
                        PatternBenefit benefit)
      : ConvertOpToLLVMPattern(converter, benefit), targetInfo(targetInfo) {}

  LogicalResult
  matchAndRewrite(amdgpu::AsyncWaitOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = op->getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);

    if (targetInfo.getISAFamily() == ISAFamily::CDNA5) {
      // Clamp asyncCnt to 6bits(hw limit); lower means conservative
      unsigned asyncCnt = std::min(63u, op.getNumInst());
      LLVM::createLLVMIntrinsicCallOp(rewriter, loc,
                                      "llvm.amdgcn.s.wait.asynccnt", {},
                                      {b.i16_val(asyncCnt)});
    } else {
      return rewriter.notifyMatchFailure(
          op, "async wait not supported on this target architecture");
    }

    // Drop the result AsyncToken
    rewriter.replaceOp(op, b.i32_val(0));
    return success();
  }

private:
  const AMD::TargetInfo &targetInfo;
};

struct AsyncTDMIntrinsicWaitConversion
    : public ConvertOpToLLVMPattern<triton::amdgpu::AsyncTDMIntrinsicWait> {
  AsyncTDMIntrinsicWaitConversion(LLVMTypeConverter &converter,
                                  PatternBenefit benefit)
      : ConvertOpToLLVMPattern(converter, benefit) {}

  LogicalResult
  matchAndRewrite(triton::amdgpu::AsyncTDMIntrinsicWait op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = op.getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    LLVM::createLLVMIntrinsicCallOp(rewriter, loc,
                                    "llvm.amdgcn.s.wait.tensorcnt", {},
                                    {b.i16_val(op.getCount())});
    rewriter.eraseOp(op);
    return success();
  }
};

struct AsyncCommitGroupOpConversion
    : public ConvertOpToLLVMPattern<AsyncCommitGroupOp> {
  AsyncCommitGroupOpConversion(LLVMTypeConverter &converter,
                               const AMD::TargetInfo &targetInfo,
                               PatternBenefit benefit)
      : ConvertOpToLLVMPattern(converter, benefit), targetInfo(targetInfo) {}

  LogicalResult
  matchAndRewrite(AsyncCommitGroupOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = op->getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);

    // Emit asyncmark for architectures that use async tracking
    if (targetInfo.useAsyncMarks())
      ROCDL::AsyncmarkOp::create(rewriter, loc);

    // Drop the result AsyncToken
    rewriter.replaceOp(op, b.i32_val(0));
    return success();
  }

private:
  const AMD::TargetInfo &targetInfo;
};

struct AsyncCopyMbarrierArriveOpConversion
    : public ConvertOpToLLVMPattern<triton::amdgpu::AsyncCopyMbarrierArriveOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(triton::amdgpu::AsyncCopyMbarrierArriveOp op,
                  OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op->getLoc();
    TritonLLVMOpBuilder b(loc, rewriter);
    auto smemObj = LLVM::getSharedMemoryObjectFromStruct(
        loc, adaptor.getBarrier(),
        typeConverter->convertType(op.getBarrier().getType().getElementType()),
        rewriter);
    LLVM::createLLVMIntrinsicCallOp(
        rewriter, loc, "llvm.amdgcn.ds.atomic.async.barrier.arrive.b64",
        void_ty(getContext()), smemObj.getBase());
    rewriter.eraseOp(op);
    return success();
  }
};

struct TDMPrefetchConversion
    : public ConvertOpToLLVMPattern<triton::amdgpu::TDMPrefetchOp> {
  TDMPrefetchConversion(LLVMTypeConverter &converter,
                        const AMD::TargetInfo &targetInfo,
                        PatternBenefit benefit)
      : ConvertOpToLLVMPattern(converter, benefit), targetInfo(targetInfo) {}
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(triton::amdgpu::TDMPrefetchOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = op.getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);

    auto tdescType = op.getDesc().getType();
    SmallVector<int64_t> blockShape = llvm::to_vector(tdescType.getShape());
    Type elementType =
        getTypeConverter()->convertType(tdescType.getElementType());
    SmallVector<Value> desc =
        mlir::LLVM::AMD::unpackTDMDescriptor(rewriter, loc, adaptor.getDesc());
    SmallVector<Value> offset = adaptor.getIndices();

    auto mod = op->getParentOfType<ModuleOp>();
    int threadsPerWarp = TritonGPUDialect::getThreadsPerWarp(mod);
    int numWarps = lookupNumWarps(op);
    int numCTAs = lookupNumCTAs(op);

    auto [laneId, warpId] = getLaneAndWarpId(rewriter, loc);
    auto ctaId = targetInfo.getClusterCTAId(rewriter, loc);

    auto offsets = mlir::LLVM::AMD::emitTDMPrefetch(
        rewriter, loc, desc, blockShape, threadsPerWarp, numWarps, numCTAs,
        offset, op.getPred(), elementType, laneId, warpId, ctaId,
        op.getSpeculative());

    // If the op has no results, just erase it
    if (op->getNumResults() == 0) {
      rewriter.eraseOp(op);
      return success();
    }

    // Return offsets
    Value resultStruct = packTensorElements(loc, getTypeConverter(), offsets,
                                            rewriter, op.getType(0));
    rewriter.replaceOp(op, {resultStruct});
    return success();
  }

private:
  const AMD::TargetInfo &targetInfo;
};
struct MakeBufferDescOpConversion
    : public ConvertOpToLLVMPattern<triton::amdgpu::MakeBufferDescOp> {
  MakeBufferDescOpConversion(LLVMTypeConverter &converter,
                             const AMD::TargetInfo &targetInfo,
                             PatternBenefit benefit)
      : ConvertOpToLLVMPattern(converter, benefit), targetInfo(targetInfo) {}

  LogicalResult
  matchAndRewrite(triton::amdgpu::MakeBufferDescOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    LLVM::AMD::BufferEmitter bufferEmitter(rewriter, op.getLoc(), targetInfo);
    rewriter.replaceOp(op, bufferEmitter.createResourceDescriptor(
                               adaptor.getBase(), adaptor.getNumRecords()));
    return success();
  }

private:
  const AMD::TargetInfo &targetInfo;
};
} // namespace

namespace mlir::triton::AMD {
LogicalResult validateContiguityRequirements(ModuleOp mod) {
  WalkResult result = mod.walk([](Operation *op) {
    unsigned contiguity = 1;
    Type tensorType;
    if (auto load = dyn_cast<triton::amdgpu::BufferLoadOp>(op)) {
      contiguity = load.getContiguity();
      tensorType = load.getOffsets().getType();
    } else if (auto load = dyn_cast<triton::amdgpu::BufferLoadToLocalOp>(op)) {
      contiguity = load.getContiguity();
      tensorType = load.getOffsets().getType();
    } else if (auto atomic = dyn_cast<triton::amdgpu::BufferAtomicRMWOp>(op)) {
      contiguity = atomic.getContiguity();
      tensorType = atomic.getOffsets().getType();
    } else if (auto copy =
                   dyn_cast<triton::gpu::AsyncCopyGlobalToLocalOp>(op)) {
      contiguity = copy.getContiguity();
      tensorType = copy.getSrc().getType();
    } else if (auto copy =
                   dyn_cast<triton::amdgpu::AsyncCopyLocalToGlobalOp>(op)) {
      contiguity = copy.getContiguity();
      tensorType = copy.getDst().getType();
    } else {
      return WalkResult::advance();
    }
    return failed(checkContiguityRequirement(op, contiguity, tensorType))
               ? WalkResult::interrupt()
               : WalkResult::advance();
  });
  return failure(result.wasInterrupted());
}

void populateLoadStoreOpToLLVMPatterns(LLVMTypeConverter &typeConverter,
                                       const TargetInfo &targetInfo,
                                       RewritePatternSet &patterns,
                                       ModuleAxisInfoAnalysis &axisInfoAnalysis,
                                       PatternBenefit benefit) {
  patterns.add<AtomicCASOpConversion, AtomicRMWOpConversion, LoadOpConversion,
               StoreOpConversion, BufferLoadOpConversion,
               BufferLoadToLocalOpConversion, BufferStoreOpConversion,
               BufferAtomicLoadOpConversion, BufferAtomicStoreOpConversion,
               BufferAtomicRMWOpConversion, AsyncCopyGlobalToLocalOpConversion,
               AsyncCopyLocalToGlobalOpConversion, BufferAtomicCASOpConversion,
               AsyncTDMCopyGlobalToLocalOpConversion,
               AsyncTDMFusedCopyGlobalToLocalOpConversion,
               AsyncTDMCopyLocalToGlobalOpConversion,
               AsyncTDMScatterOpConversion, AsyncTDMGatherOpConversion>(
      typeConverter, targetInfo, axisInfoAnalysis, benefit);
  patterns.add<TTGAsyncWaitOpConversion>(typeConverter, targetInfo, benefit);
  patterns.add<MakeBufferDescOpConversion>(typeConverter, targetInfo, benefit);
  patterns.add<AsyncWaitOpConversion>(typeConverter, targetInfo, benefit);
  patterns.add<TDMPrefetchConversion>(typeConverter, targetInfo, benefit);
  patterns.add<AsyncTDMIntrinsicWaitConversion>(typeConverter, benefit);
  patterns.add<AsyncCommitGroupOpConversion>(typeConverter, targetInfo,
                                             benefit);
  patterns.add<AsyncCopyMbarrierArriveOpConversion>(typeConverter, benefit);
}
} // namespace mlir::triton::AMD
