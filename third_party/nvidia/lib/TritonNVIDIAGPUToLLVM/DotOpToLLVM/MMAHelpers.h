#include "Utility.h"
#include "mlir/Support/LLVM.h"
#include "triton/Dialect/TritonNvidiaGPU/IR/NvmmaSmemAttrs.h"
#include "triton/Tools/LayoutUtils.h"

#include <bit>

namespace mlir {
namespace triton {
namespace NVIDIA {

// The descriptor format is described in the spec:
// https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#asynchronous-warpgroup-level-matrix-shared-memory-layout-matrix-descriptor
// Reserved fields are named so bit_cast preserves every descriptor bit.
struct SMEMDescriptor {
  uint64_t baseAddress : 14;
  uint64_t reserved0 : 2;
  uint64_t leadDimensionBaseOffset : 14;
  uint64_t reserved1 : 2;
  uint64_t strideDimensionBaseOffset : 14;
  uint64_t reserved2 : 3;
  uint64_t matrixBaseOffset : 3;
  uint64_t leadDimensionAbsoluteMode : 1;
  uint64_t reserved3 : 9;
  uint64_t swizzlingMode : 2;
};

struct MMASMEMDescriptor {
  SMEMDescriptor descriptor;
  int32_t swizzlingByteWidth;
  int32_t bitwidth;
  bool transposed;
  bool fp4Padded;
};

struct MemDescOperand {
  Value base;
  std::optional<int> offset;
};

// `tlx.less_reg_mma`, propagated to the module by the TLX Fixup pass from
// `tlx.async_tasks(less_reg_mma=True)`. See `DotOpMmaSmemLoader::smemLoad`.
inline bool hasLessRegMMA(Operation *op) {
  auto mod = op->getParentOfType<ModuleOp>();
  return mod && mod->hasAttr("tlx.less_reg_mma");
}

// `ttg.mma_desc_offset_add`, set by the NVIDIA backend for kernels compiled
// with the `mma_desc_offset_add` option. See `DotOpMmaSmemLoader::smemLoad`.
inline bool hasMMADescOffsetAdd(Operation *op) {
  auto mod = op->getParentOfType<ModuleOp>();
  return mod && mod->hasAttr("ttg.mma_desc_offset_add");
}

// Abstract class to calculate the address of a shared or tensor memory slice.
class DotOpMmaMemLoader {
public:
  virtual ~DotOpMmaMemLoader() = default;
  // Given the starting coordinates of the logical tensor (i.e. reps *
  // ctaTileSize), return the associated memory descriptor for SMEM / TMEM.
  virtual FailureOr<MemDescOperand> memLoad(int a, int b,
                                            ConversionPatternRewriter &rewriter,
                                            Location loc,
                                            int kSize = 0) const = 0;
};

class DotOpMmaSmemLoader : public DotOpMmaMemLoader {
public:
  DotOpMmaSmemLoader() = default;

  DotOpMmaSmemLoader(MMASMEMDescriptor desc, Value baseSrcb128,
                     LinearLayout llInv, bool lessRegMMA, bool isFp6 = false,
                     bool fp6Trans = false, bool descOffsetAdd = false)
      : desc(desc), baseSrcb128(baseSrcb128), ll(std::move(llInv)),
        lessRegMMA(lessRegMMA), isFp6(isFp6), fp6Trans(fp6Trans),
        descOffsetAdd(descOffsetAdd) {}

  static FailureOr<DotOpMmaSmemLoader>
  build(Location loc, RewriterBase &rewriter, gpu::MemDescType memTy,
        Value smemBase, ArrayRef<unsigned> instrShape, unsigned MNdim,
        int mmaVersion, bool lessRegMMA, bool isFp4 = false,
        std::optional<RankedTensorType> mmaTy = std::nullopt,
        bool isFp6 = false, bool descOffsetAdd = false) {
    auto ctx = memTy.getContext();
    auto kOffset = str_attr("offset");
    // Keep the allocation layout so descriptor tiling can handle subviews.
    auto ll = toLinearLayoutIgnoringPadding(memTy);
    unsigned bitwidth = memTy.getElementTypeBitWidth();
    if (isFp4 && isFp6)
      return failure();
    if (isFp4) {
      auto dims = to_vector(ll.getOutDimNames());
      auto trans = ll.getBasis(kOffset, 0, dims[0]) == 1;
      ll = (LinearLayout::identity1D(2, kOffset, dims[trans ? 0 : 1]) * ll)
               .transposeOuts(dims);
      bitwidth /= 2;
    }
    // For fp6 the layout stays in packed bytes; the K extent and coordinates
    // are converted to bytes in the overload below.
    return build(loc, rewriter, ll.pseudoinvert(), bitwidth, smemBase,
                 instrShape, MNdim, mmaVersion, lessRegMMA, mmaTy, isFp6,
                 descOffsetAdd);
  }

  static FailureOr<DotOpMmaSmemLoader>
  build(Location loc, RewriterBase &rewriter, const LinearLayout &ll,
        int bitwidth, Value smemBase, ArrayRef<unsigned> instrShape,
        unsigned MNdim, int mmaVersion, bool lessRegMMA,
        std::optional<RankedTensorType> mmaTy = std::nullopt,
        bool isFp6 = false, bool descOffsetAdd = false) {
    // ll is a map from two dimensions (dim0, dim1) or (row, col) into offsets
    // and blocks
    auto ctx = rewriter.getContext();
    auto kOffset = str_attr("offset");
    auto kBlock = str_attr("block");
    assert(ll.getNumOutDims() == 2);
    assert(ll.hasOutDim(kOffset) && ll.hasOutDim(kBlock));

    assert(mmaVersion == 3 || mmaVersion == 5);
    // Just needed for MMAv3
    assert(mmaTy.has_value() == (mmaVersion == 3));
    assert(MNdim < 2);
    assert(instrShape.size() == 2);
    // fp6 packs groups of 16 values per 12 bytes. The layout is in packed
    // bytes, so express the K extent of the instruction shape in bytes as well.
    // The K entry is at index 1 for operand A ([M, K]) and 0 for B ([K, N]).
    SmallVector<unsigned> instrShapeBytes(instrShape.begin(), instrShape.end());
    bool fp6Trans = false;
    if (isFp6) {
      unsigned kIdx = 1 - MNdim;
      if (instrShape[kIdx] % 4 != 0)
        return failure();
      instrShapeBytes[kIdx] = instrShape[kIdx] * 3 / 4;
      // Detect the packed (K) dim the same way the fp4 path does: it is the
      // contiguous dim.
      auto dims = to_vector(ll.getInDimNames());
      fp6Trans = ll.getBasis(dims[0], 0, kOffset) == 1;
    }
    auto b = TritonLLVMOpBuilder(loc, rewriter);

    // Due to having a 16B alignment, we can compute the offsets in 128b
    // elements
    // TODO We should assert in the verifier that the alignment is at least 16B
    smemBase = b.ptrtoint(i32_ty, smemBase);
    Value baseSrcb128 = b.lshr(smemBase, b.i32_val(4));

    if (mmaVersion == 3 && !ll.isRadix2()) {
      auto warpGroupOffsetb128 = getMixedRadixWarpGroupOffsetb128(
          loc, rewriter, ll, bitwidth, *mmaTy, MNdim);
      if (failed(warpGroupOffsetb128))
        return failure();
      baseSrcb128 = b.add(baseSrcb128, *warpGroupOffsetb128);
    } else if (mmaVersion == 3) {
      auto mmaLl = gpu::toLinearLayout(mmaTy.value());
      auto outDims = to_vector(mmaLl.getOutDimNames());
      auto kWarp = str_attr("warp");
      // Map from warps into the MN dimension
      auto mmaWarps = mmaLl.sublayout({kWarp}, {outDims[MNdim]});
      // A mixed-radix layout's warps sit on its binary part, inside the pow2
      // alloc shape.
      if (!mmaWarps.isRadix2())
        mmaWarps = LinearLayout(
            mmaWarps.getBases(),
            {{outDims[MNdim], ll.getInDimSize(outDims[MNdim])}}, false);
      mmaWarps *= LinearLayout::identity1D(1, kWarp, outDims[1 - MNdim]);
      // Map from warps to offsets in bitwidth elements
      auto warpToOffset = mmaWarps.compose(ll);
      // Map from warps to offsets in 128b elements
      auto maybeWarpToOffsetb128 =
          divideLeft(warpToOffset,
                     LinearLayout::zeros1D(1, kWarp, kOffset, 128 / bitwidth));
      assert(maybeWarpToOffsetb128.has_value());
      // zero out the first two warp bases to have a warpgroup to offset map
      auto bases = maybeWarpToOffsetb128->getBases();
      assert(maybeWarpToOffsetb128->getNumOutDims() == 2);
      bases[kWarp][0] = {0, 0};
      bases[kWarp][1] = {0, 0};
      auto warpGroupToOffsetb128 =
          LinearLayout(std::move(bases), warpToOffset.getOutDims(),
                       /*requireSurjective=*/false);
      Value warpId = mlir::triton::gpu::WarpIdOp::create(rewriter, loc);
      Value warpStrideb128 =
          applyLinearLayout(loc, rewriter, warpGroupToOffsetb128,
                            {{kWarp, warpId}})[0]
              .second;
      baseSrcb128 = b.add(baseSrcb128, warpStrideb128);
    }

    // Padding may supply unused result columns, but not reduction elements.
    // (instrShapeBytes matches instrShape except for fp6, where the layout's
    // K extent is in packed bytes.)
    auto dims = to_vector(ll.getInDimNames());
    if (instrShapeBytes[1 - MNdim] > ll.getInDimSize(dims[1 - MNdim]))
      return mlir::emitError(loc,
                             "MMA instruction exceeds the logical K dimension");

    auto descLL =
        nvidia_gpu::getNvmmaDescriptorLayout(ll, bitwidth, instrShapeBytes);
    if (!descLL)
      return failure();
    auto desc = getDescriptor(loc, *descLL, instrShapeBytes, bitwidth, MNdim,
                              mmaVersion);
    if (failed(desc))
      return failure();

    return DotOpMmaSmemLoader{*desc, baseSrcb128, ll,           lessRegMMA,
                              isFp6, fp6Trans,    descOffsetAdd};
  }

  FailureOr<Value> smemLoad(int a, int b, ConversionPatternRewriter &rewriter,
                            Location loc, int kSize = 0) const {
    auto *ctx = loc.getContext();
    auto tb = TritonLLVMOpBuilder(loc, rewriter);
    if (isFp6) {
      // The layout is in packed bytes (groups of 16 values per 12
      // bytes); convert the logical K coordinate. The packed dim is
      // dims[0] iff fp6Trans.
      int &kCoord = fp6Trans ? a : b;
      if (kCoord % 4 != 0)
        return mlir::emitError(loc)
               << "fp6 smem K coordinate " << kCoord
               << " is not a multiple of 4, so it cannot be converted to "
               << "packed bytes (x3/4)";
      kCoord = kCoord * 3 / 4;
    }
    auto dims = to_vector(ll.getInDimNames());
    assert(to_vector(ll.getOutDimNames()) ==
           llvm::to_vector(
               ArrayRef<StringAttr>{str_attr("offset"), str_attr("block")}));
    auto offsetBlock = ll.apply({{dims[0], a}, {dims[1], b}});
    int32_t offsetElems = offsetBlock[0].second;
    int32_t block = offsetBlock[1].second;
    assert(block == 0);
    int32_t smemByteOffsetb8 = offsetElems * desc.bitwidth / 8;
    auto currDesc = desc.descriptor;
    // Take the next 0/1/2/3 bits after the 128b tile
    uint32_t mask = (desc.swizzlingByteWidth >> 4) - 1;
    currDesc.matrixBaseOffset = (smemByteOffsetb8 / 128) & mask;
    currDesc.baseAddress = 0;
    // Packed FP4 K96 may straddle a 128-byte swizzle sector. SM103 can
    // address the second chunk through an absolute leading dimension.
    // The caller selects this only for K-major, 128-byte-swizzled operands
    // whose MN tile origins preserve a zero matrix base offset.
    int k = desc.transposed ? a : b;
    bool useAbsolute = kSize == 96 && k % 256 + kSize > 256;
    if (useAbsolute) {
      currDesc.leadDimensionAbsoluteMode = 1;
      currDesc.leadDimensionBaseOffset = 0;
    }
    int32_t smemByteOffsetb128 = smemByteOffsetb8 >> 4;
    uint64_t descBits = std::bit_cast<uint64_t>(currDesc);

    // With `descOffsetAdd`, the descriptor's low word is (LBO << 16) |
    // (address >> 4) plus static bits: one 32-bit add of the operand's base
    // address and a per-tile immediate (those bits plus the tile offset) gives
    // it. Shared::cta addresses are below 256 KB, so address >> 4 fits the
    // 14-bit start-address field and the add cannot carry into LBO (the 0x7FFF
    // mask is not needed). The base address is known only at run time; the
    // per-tile offset must fit the field on its own.
    int32_t addImm = smemByteOffsetb128;
    if (descOffsetAdd) {
      assert(smemByteOffsetb128 < (1 << 14) &&
             "MMA operand tile offset exceeds the descriptor address field");
      addImm = static_cast<int32_t>(uint32_t(descBits) +
                                    uint32_t(smemByteOffsetb128));
    }

    // Compute the base address at runtime to prevent LLVM from folding the
    // per-tile offset into a unique 64-bit constant. This produces a short
    // dependency chain (add→and→zext→add) that helps hide WGMMA latency.
    Value fullAddrb128;
    if (lessRegMMA) {
      // NOTE: intentionally use inline PTX with *side-effecting* here to
      // compute an address. This hack is to prevent LLVM CSE which could
      // cause two distant MMA sharing the same SMEM operand which would have
      // a very long live range and cause register spill when there're many mma
      // instructions. This way each MMA computes its own operand.
      // Opt-in via `tlx.async_tasks(less_reg_mma=True)`: it costs one extra
      // add per MMA operand, so it only pays off in MMA-heavy tasks that
      // actually spill.
      // TODO: do it for TMEM operand too?
      PTXBuilder ptxBuilder;
      auto &addInstr = *ptxBuilder.create("add.s32");
      auto *addOut = ptxBuilder.newOperand("=r");
      auto *addLhs = ptxBuilder.newOperand(baseSrcb128, "r");
      auto *addRhs = ptxBuilder.newOperand(tb.i32_val(addImm), "r");
      addInstr(addOut, addLhs, addRhs);
      fullAddrb128 =
          ptxBuilder.launch(rewriter, loc, i32_ty, /*hasSideEffect=*/true);
    } else {
      fullAddrb128 = tb.add(baseSrcb128, tb.i32_val(addImm));
    }
    // Split the descriptor add into independent 32-bit low/high words so
    // no 64-bit carry chain is needed (upstream #11329): the descriptor bits
    // are static, so the high word folds to a constant.
    Value low;
    if (descOffsetAdd) {
      low = fullAddrb128;
    } else {
      Value addrMasked = tb.and_(fullAddrb128, tb.i32_val(0x7FFF));
      low = tb.add(tb.i32_val(uint32_t(descBits)), addrMasked);
    }
    Value high = tb.i32_val(descBits >> 32);
    Value descWords = packLLVector(loc, {low, high}, rewriter);
    Value result = tb.bitcast(descWords, i64_ty);
    if (useAbsolute) {
      int nextK = (k / 256 + 1) * 256;
      auto next = smemLoad(desc.transposed ? nextK : a,
                           desc.transposed ? b : nextK, rewriter, loc);
      if (failed(next))
        return failure();
      Value nextAddress = tb.and_(*next, tb.i64_val(0x3fff));
      result = tb.or_(result, tb.shl(nextAddress, tb.i64_val(16)));
    }
    return result;
  }
  FailureOr<MemDescOperand> memLoad(int a, int b,
                                    ConversionPatternRewriter &rewriter,
                                    Location loc,
                                    int kSize = 0) const override {
    auto loaded = smemLoad(a, b, rewriter, loc, kSize);
    if (failed(loaded))
      return failure();
    return MemDescOperand{*loaded, std::nullopt};
  }

  MMASMEMDescriptor &getDescriptor() { return desc; }

private:
  MMASMEMDescriptor desc;
  Value baseSrcb128;
  LinearLayout ll;
  // Initialized here, unlike its neighbours, because the defaulted default
  // constructor is used (`DotOpMmaSmemLoader aLoader;` in WGMMA.cpp).
  bool lessRegMMA = false;
  bool isFp6 = false;
  bool fp6Trans = false;
  bool descOffsetAdd = false;

  // A dense NPOT layout's strides add rather than XOR, so each warpgroup's
  // offset is the sum of its warp bits' offsets. Core-matrix-aligned warpgroup
  // origins keep every tile offset within a warpgroup additive too.
  static FailureOr<Value>
  getMixedRadixWarpGroupOffsetb128(Location loc, RewriterBase &rewriter,
                                   const LinearLayout &ll, int bitwidth,
                                   RankedTensorType mmaTy, unsigned MNdim) {
    auto *ctx = rewriter.getContext();
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    auto kWarp = str_attr("warp");
    auto kOffset = str_attr("offset");
    auto descLL = nvidia_gpu::getNvmmaDescriptorLayout(ll, bitwidth);
    auto attrsAndTile = descLL
                            ? nvidia_gpu::getNvmmaSmemAttrs(*descLL, bitwidth)
                            : std::nullopt;
    if (!attrsAndTile)
      return failure();
    auto dims = to_vector(ll.getInDimNames());
    int32_t tile = attrsAndTile->second.getInDimSize(dims[MNdim]);
    auto mmaLl = gpu::toLinearLayout(mmaTy);
    SmallVector<std::pair<StringAttr, int32_t>> mmaIns;
    for (StringAttr inDim : mmaLl.getInDimNames())
      mmaIns.push_back({inDim, 0});
    auto warpIt =
        llvm::find_if(mmaIns, [&](auto in) { return in.first == kWarp; });
    auto offsetOf = [&](int32_t warp, int32_t &offset) {
      warpIt->second = warp;
      int32_t coord = mmaLl.apply(mmaIns)[MNdim].second;
      SmallVector<std::pair<StringAttr, int32_t>> ins = {{dims[0], 0},
                                                         {dims[1], 0}};
      ins[MNdim].second = coord;
      offset = ll.apply(ins)[ll.getOutDimIndex(kOffset)].second;
      return coord % tile == 0 && offset * bitwidth % 128 == 0;
    };
    int32_t numWarpGroups = mmaLl.getInDimSize(kWarp) / 4;
    SmallVector<int32_t> bitOffsets;
    for (int32_t g = 1; g < numWarpGroups; g *= 2)
      if (!offsetOf(4 * g, bitOffsets.emplace_back()))
        return failure();
    for (int32_t g = 0; g < numWarpGroups; ++g) {
      int32_t offset, sum = 0;
      for (auto [i, bitOffset] : llvm::enumerate(bitOffsets))
        if (g >> i & 1)
          sum += bitOffset;
      if (!offsetOf(4 * g, offset) || offset != sum)
        return failure();
    }
    Value warpId = mlir::triton::gpu::WarpIdOp::create(rewriter, loc);
    Value offsetb128 = b.i32_val(0);
    for (auto [i, bitOffset] : llvm::enumerate(bitOffsets)) {
      Value bit = b.and_(b.lshr(warpId, b.i32_val(2 + i)), b.i32_val(1));
      offsetb128 =
          b.add(offsetb128, b.mul(bit, b.i32_val(bitOffset * bitwidth / 128)));
    }
    return offsetb128;
  }

  static FailureOr<MMASMEMDescriptor>
  getDescriptor(Location loc, const LinearLayout &ll,
                ArrayRef<unsigned> instrShape, int bitwidth, unsigned MNdim,
                int mmaVersion) {
    // ll is a map from allocShape into offsets and blocks
    auto dims = to_vector(ll.getInDimNames());
    auto ctx = dims[0].getContext();
    auto kOffset = str_attr("offset");
    auto attrsAndCandidate = nvidia_gpu::getNvmmaSmemAttrs(ll, bitwidth);
    if (!attrsAndCandidate)
      return failure();

    auto [attrs, shmemTileInv] = std::move(*attrsAndCandidate);
    unsigned atomMN = shmemTileInv.transposeIns({dims[MNdim], dims[1 - MNdim]})
                          .getNumConsecutiveInOut();
    if (mmaVersion == 5 && instrShape[MNdim] < atomMN)
      return mlir::emitError(loc, "instruction M/N must cover at least ")
             << atomMN << " contiguous elements of the shared-memory core";
    if (instrShape[MNdim] > std::max(ll.getInDimSize(dims[MNdim]),
                                     shmemTileInv.getInDimSize(dims[MNdim])) &&
        (attrs.swizzlingByteWidth != 0 ||
         ll.getInDimSize(dims[MNdim]) >
             shmemTileInv.getInDimSize(dims[MNdim]))) {
      auto inDims = ll.getInDims();
      return mlir::emitError(loc)
             << "instruction shape [" << instrShape[0] << ", " << instrShape[1]
             << "] is too large for the layout with block size ["
             << inDims[0].second << ", " << inDims[1].second << "]";
    }
    int swizzling = attrs.swizzlingByteWidth;
    bool transposed = attrs.transposed;
    bool fp4Padded = attrs.fp4Padded;

    // The PTX docs are wrong in subtle ways:
    // 1) LBO can be specified for kContig && swizzled != 0
    //    PTX says it's assumed to be 1, but  we can in fact use it
    // 2) The Cute layouts for kContig && swizzled != 0 are wrong
    int lbo = 0, sbo = 0;
    int leadingDim = transposed ? 0 : 1;
    int stridedDim = transposed ? 1 : 0;
    // The lbo / sbo is swapped for swizzling == 0 and MNContig lol
    bool MNContig = (MNdim == 0) == transposed;
    if (swizzling == 0 && MNContig) {
      std::swap(leadingDim, stridedDim);
    }
    // Compare exact extents (not log2) so non-power-of-2 packed extents
    // (e.g. fp6 byte K) are handled. Identical for power-of-2 inputs.
    auto log2RowsTile = shmemTileInv.getInDimSizeLog2(dims[leadingDim]);
    // Ceil: an NPOT N that ends inside the second atom still needs the LBO.
    if (llvm::Log2_32_Ceil(instrShape[leadingDim]) > log2RowsTile) {
      lbo = ll.getBasis(dims[leadingDim], log2RowsTile, kOffset);
    }

    auto log2ColsTile = shmemTileInv.getInDimSizeLog2(dims[stridedDim]);
    // Keep SBO zero when the remaining M/N coordinates are all padding.
    if (llvm::Log2_32(instrShape[stridedDim]) > log2ColsTile &&
        log2ColsTile < ll.getInDimSizeLog2(dims[stridedDim])) {
      sbo = ll.getBasis(dims[stridedDim], log2ColsTile, kOffset);
    }
    if ((lbo * bitwidth) % 128 || (sbo * bitwidth) % 128)
      return mlir::emitError(loc,
                             "MMA descriptor strides must be 16-byte aligned");

    // Pad the tile up to the full instruction shape with the relevant
    // stride if the instruction shape is larger than the tile
    auto bases = shmemTileInv.getBases();
    for (int d : {0, 1}) {
      auto stride = d == leadingDim ? lbo : sbo;
      // 'tile' with the atom tile according to the lbo/sbo rules
      for (int i = 1; i < instrShape[d] / shmemTileInv.getInDimSize(dims[d]);
           i *= 2) {
        bases[dims[d]].push_back({stride * i});
      }
    }
    auto maxBasis = 0;
    for (const auto &dimBases : llvm::make_second_range(bases)) {
      for (const auto &basis : dimBases) {
        maxBasis = std::max(maxBasis, basis[0]);
      }
    }
    // Multiply by 2 or round up to the next power of 2
    shmemTileInv = LinearLayout(std::move(bases),
                                {{kOffset, llvm::NextPowerOf2(maxBasis)}},
                                /*requireSurjective=*/false);
    if (!attrs.isCompatibleWith(ll, shmemTileInv))
      return mlir::emitError(
          loc, "MMA instruction exceeds the shared-memory layout");

    auto desc =
        std::bit_cast<SMEMDescriptor>(mmaVersion == 5 ? 1ULL << 46 : 0ULL);
    // The lbo / sbo is defined wrt. the 128b elements
    desc.leadDimensionBaseOffset = (lbo * bitwidth / 8) >> 4;
    desc.strideDimensionBaseOffset = (sbo * bitwidth / 8) >> 4;
    switch (swizzling) {
    case 0:
      desc.swizzlingMode = 0;
      break;
    case 32:
      desc.swizzlingMode = 3;
      break;
    case 64:
      desc.swizzlingMode = 2;
      break;
    case 128:
      desc.swizzlingMode = 1;
      break;
    default:
      llvm_unreachable("Unsupported swizzling size.");
    }
    return MMASMEMDescriptor{/* .descriptor = */ desc,
                             /* .swizzlingByteWidth = */ swizzling,
                             /* .bitwidth = */ bitwidth,
                             /* .transposed = */ transposed,
                             /* .fp4Padded = */ fp4Padded};
  }
};

static Value getOffsetedBase(Value v, gpu::MemDescType memDescTy,
                             const TypeConverter *typeConverter,
                             ConversionPatternRewriter &rewriter,
                             Location loc) {
  TritonLLVMOpBuilder tb(loc, rewriter);
  auto llvmElemTy = typeConverter->convertType(memDescTy.getElementType());
  auto smemObj =
      LLVM::getSharedMemoryObjectFromStruct(loc, v, llvmElemTy, rewriter);
  auto offset = smemObj.getShmemOffset(loc, rewriter, memDescTy);
  auto base = smemObj.getBase();
  return tb.gep(base.getType(), llvmElemTy, base, offset);
}

} // namespace NVIDIA
} // namespace triton
} // namespace mlir
