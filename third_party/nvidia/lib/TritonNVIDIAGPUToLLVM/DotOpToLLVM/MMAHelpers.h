#ifndef TRITON_CONVERSION_TRITONNVIDIAGPU_TO_LLVM_MMA_HELPERS_H
#define TRITON_CONVERSION_TRITONNVIDIAGPU_TO_LLVM_MMA_HELPERS_H

#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Value.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"
#include "triton/Tools/LinearLayout.h"

#include <cstdint>
#include <optional>
#include <utility>

namespace mlir {
class ConversionPatternRewriter;
class Operation;
class RewriterBase;
class TypeConverter;

namespace triton {
namespace gpu {
class MemDescType;
} // namespace gpu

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
bool hasLessRegMMA(Operation *op);

// `ttg.mma_desc_offset_add`, set by the NVIDIA backend for kernels compiled
// with the `mma_desc_offset_add` option. See `DotOpMmaSmemLoader::smemLoad`.
bool hasMMADescOffsetAdd(Operation *op);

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
        bool isFp6 = false, bool descOffsetAdd = false);

  static FailureOr<DotOpMmaSmemLoader>
  build(Location loc, RewriterBase &rewriter, const LinearLayout &ll,
        int bitwidth, Value smemBase, ArrayRef<unsigned> instrShape,
        unsigned MNdim, int mmaVersion, bool lessRegMMA,
        std::optional<RankedTensorType> mmaTy = std::nullopt,
        bool isFp6 = false, bool descOffsetAdd = false);

  FailureOr<Value> smemLoad(int a, int b, ConversionPatternRewriter &rewriter,
                            Location loc, int kSize = 0) const;
  FailureOr<MemDescOperand> memLoad(int a, int b,
                                    ConversionPatternRewriter &rewriter,
                                    Location loc, int kSize = 0) const override;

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
                                   RankedTensorType mmaTy, unsigned MNdim);

  static FailureOr<MMASMEMDescriptor>
  getDescriptor(Location loc, const LinearLayout &ll,
                ArrayRef<unsigned> instrShape, int bitwidth, unsigned MNdim,
                int mmaVersion);
};

Value getOffsetedBase(Value v, gpu::MemDescType memDescTy,
                      const TypeConverter *typeConverter,
                      ConversionPatternRewriter &rewriter, Location loc);

} // namespace NVIDIA
} // namespace triton
} // namespace mlir

#endif // TRITON_CONVERSION_TRITONNVIDIAGPU_TO_LLVM_MMA_HELPERS_H
