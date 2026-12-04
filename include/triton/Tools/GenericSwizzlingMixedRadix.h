#ifndef TRITON_GENERIC_SWIZZLING_MIXED_RADIX_H
#define TRITON_GENERIC_SWIZZLING_MIXED_RADIX_H

#include "triton/Tools/GenericSwizzling.h"

namespace mlir {
class StringAttr;
} // namespace mlir

// The GenericSwizzling parts for mixed-radix odd-digit tiles, which move on
// the swizzled pow2 path one tile at a time.
namespace mlir::triton::gpu {
// GenericSwizzling.cpp helpers that the mixed-radix code also uses.
llvm::SmallVector<int32_t> flatten(const LinearLayout &ll, StringAttr dim);
llvm::SmallVector<int32_t> nullspaceBasis(llvm::ArrayRef<int32_t> vectors,
                                          int32_t dim);

// Moves one side's registers that are lanes of the other side's phase into
// `vbasis`, out of that phase, so both sides keep a vector; `tiles` gives the
// widened side's phase tile.
void widenMixedRadixVector(llvm::ArrayRef<int32_t> regSrc,
                           llvm::ArrayRef<int32_t> regDst,
                           llvm::ArrayRef<int32_t> laneSrc,
                           llvm::ArrayRef<int32_t> laneDst, int32_t bitwidth,
                           int32_t numBanks, LdStTilesFn tiles,
                           llvm::SmallVectorImpl<int32_t> &vbasis,
                           llvm::SmallVectorImpl<int32_t> &tileSrc,
                           llvm::SmallVectorImpl<int32_t> &tileDst);

// The register bases of flattened `src` and `dst`.
llvm::SmallVector<int32_t> getMixedRadixRegisterBases(const LinearLayout &src,
                                                      const LinearLayout &dst);

// If a pair (A[i], B[i]), i >= `logBankConflicts`, touches one of `regBases`,
// every such pair stays a bank conflict (`logBankConflicts` = A.size()).
void keepRegisterPairs(llvm::ArrayRef<int32_t> regBases,
                       llvm::ArrayRef<int32_t> A, llvm::ArrayRef<int32_t> B,
                       int32_t &logBankConflicts);

// The banks and phase tile of one shared access: (is a load, bits per lane).
using SharedAccessFn =
    llvm::function_ref<std::pair<int32_t, LocalMemOpTile>(bool, int32_t)>;
// One warp's LDS cycles to store `src` and load `dst` through `smem`: issued
// instructions x phases x the most distinct dwords one bank serves in a phase
// (log2 of the worse side's in `log2Ways`).
int64_t sharedTransferCycles(const LinearLayout &src, const LinearLayout &dst,
                             const LinearLayout &smem, int32_t bitwidth,
                             SharedAccessFn access,
                             int32_t *log2Ways = nullptr);
} // namespace mlir::triton::gpu

#endif // TRITON_GENERIC_SWIZZLING_MIXED_RADIX_H
