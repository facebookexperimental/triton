#pragma once

#include <optional>
#include <utility>

#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonNvidiaGPU/IR/Dialect.h"
#include "triton/Tools/LinearLayout.h"

namespace mlir::triton::nvidia_gpu {

struct NvmmaSmemAttrs {
  unsigned swizzlingByteWidth = 0;
  bool transposed = false;
  bool fp4Padded = false;

  bool isCompatibleWith(const LinearLayout &layout,
                        const LinearLayout &tile) const;
};

// Internal helper for creating SMEM descriptors for MMA instructions. The
// nvmmaSmemLL input must map two logical dims to offset/block outputs.
std::optional<std::pair<NvmmaSmemAttrs, LinearLayout>>
getNvmmaSmemAttrs(const LinearLayout &nvmmaSmemLL, unsigned bitwidth);

std::optional<NvmmaSmemAttrs> getNvmmaSmemAttrs(gpu::MemDescType memTy);

// The radix-2 layout an MMA smem descriptor reads ll through: ll itself, or
// for a mixed-radix ll (core matrices at whole-core-matrix strides) its
// offsets at unit coordinates, cut to the tiles of instrShape if given.
std::optional<LinearLayout>
getNvmmaDescriptorLayout(const LinearLayout &ll, unsigned bitwidth,
                         ArrayRef<unsigned> instrShape = {});

// The attrs an MMA smem descriptor reads memTy with, matched from its layout
// as the lowering does, even for an NVMMAShared encoding; nullopt if none.
std::optional<NvmmaSmemAttrs> getMmaOperandSmemAttrs(gpu::MemDescType memTy);

// Whether wgmma or tcgen05 can read a [K, n] B memdesc in tiles of instrN
// columns (true if no descriptor matches B). An N-major descriptor's swizzle
// pattern starts at its address: a tile may start inside one if it ends there.
bool isMmaBTilingLegal(gpu::MemDescType bTy, unsigned instrN, int64_t n);

// The same check on B's already-matched attrs and inverted layout, for
// callers that try several instrN values against one B.
bool isMmaBTilingLegal(const NvmmaSmemAttrs &attrs,
                       const LinearLayout &bLayout, unsigned bitwidth,
                       unsigned instrN, int64_t n);

// The N of each tcgen05.mma for a per-CTA N of n: min(maxN, n), or for an
// unscaled NPOT n the largest N up to maxN that tiles n, that tcgen05 can
// issue and that B can be read in. Returns 0 only when a shape-legal N
// exists but none tiles B; otherwise min(maxN, n).
unsigned getTcgen05InstrN(Tcgen05Kind kind, bool aInTmem, gpu::MemDescType bTy,
                          bool twoCTAs, unsigned blockM, unsigned maxN,
                          int64_t n);

// A mixed-radix register layout cut at its odd register digits into pow2 boxes
// at box-aligned starts. The ldmatrix lowering and the mma.sync legality both
// ask it, so an accepted dot's operands load each box as a pow2 view.
struct Pow2Chunks {
  LinearLayout layout;
  SmallVector<SmallVector<int32_t>> starts;
};
std::optional<Pow2Chunks> getPow2Chunks(const LinearLayout &regLayout);

} // namespace mlir::triton::nvidia_gpu
