#include "triton/Tools/GenericSwizzlingMixedRadix.h"

#include "triton/Tools/LinearLayout.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/MathExtras.h"

namespace mlir::triton::gpu {

void widenMixedRadixVector(ArrayRef<int32_t> regSrc, ArrayRef<int32_t> regDst,
                           ArrayRef<int32_t> laneSrc, ArrayRef<int32_t> laneDst,
                           int32_t bitwidth, int32_t numBanks,
                           LdStTilesFn tiles, SmallVectorImpl<int32_t> &vbasis,
                           SmallVectorImpl<int32_t> &tileSrc,
                           SmallVectorImpl<int32_t> &tileDst) {
  // ext[0]: dst registers in the src phase; ext[1]: src registers in the dst
  // phase. The larger set widens, capped at 128-bit accesses.
  SmallVector<int32_t> ext[2];
  for (int s = 0; s < 2; ++s)
    for (int32_t r : s ? regSrc : regDst)
      if (llvm::is_contained(s ? tileDst : tileSrc, r) &&
          vbasis.size() + ext[s].size() < llvm::Log2_32(128 / bitwidth))
        ext[s].push_back(r);
  int wide = ext[1].size() > ext[0].size();
  if (ext[wide].empty())
    return;
  vbasis.append(ext[wide].begin(), ext[wide].end());
  auto [loadTile, storeTile] = tiles(bitwidth << vbasis.size());
  llvm::erase_if(wide ? tileDst : tileSrc,
                 [&](int32_t l) { return llvm::is_contained(ext[wide], l); });
  (wide ? tileSrc : tileDst) =
      getLaneTile(wide ? storeTile : loadTile, wide ? laneSrc : laneDst,
                  1 << vbasis.size(), bitwidth, numBanks);
}

SmallVector<int32_t> getMixedRadixRegisterBases(const LinearLayout &src,
                                                const LinearLayout &dst) {
  auto kReg =
      StringAttr::get(src.getInDimNames().begin()->getContext(), "register");
  SmallVector<int32_t> regBases;
  for (const LinearLayout *ll : {&src, &dst})
    for (const auto &basis : ll->getBases().lookup(kReg))
      regBases.push_back(basis[0]);
  return regBases;
}

void keepRegisterPairs(ArrayRef<int32_t> regBases, ArrayRef<int32_t> A,
                       ArrayRef<int32_t> B, int32_t &logBankConflicts) {
  // A register bit in the XOR varies the address per register, which an
  // immediate offset can't fold, so it costs an address register; XORing no
  // pair keeps a base that other converts' accesses can share.
  for (int32_t i = logBankConflicts; i < static_cast<int32_t>(A.size()); ++i)
    if (llvm::is_contained(regBases, A[i]) ||
        llvm::is_contained(regBases, B[i])) {
      logBankConflicts = A.size();
      return;
    }
}

int64_t sharedTransferCycles(const LinearLayout &src, const LinearLayout &dst,
                             const LinearLayout &smem, int32_t bitwidth,
                             SharedAccessFn access, int32_t *log2Ways) {
  auto *ctx = smem.getOutDimNames().begin()->getContext();
  auto S = [ctx](StringRef str) { return StringAttr::get(ctx, str); };
  auto smemFlat = smem.flattenOuts();
  SmallVector<int32_t> offset;
  for (auto inDim : smemFlat.getInDimNames())
    llvm::append_range(offset, flatten(smemFlat, inDim));
  int32_t dim = smem.getTotalOutDimSizeLog2(), numOffsets = offset.size();
  auto rank = [&](ArrayRef<int32_t> b) {
    return dim - static_cast<int32_t>(nullspaceBasis(b, dim).size());
  };
  int64_t cycles = 0;
  if (log2Ways)
    *log2Ways = 0;
  for (auto [isLoad, layout] :
       {std::pair{false, &src}, std::pair{true, &dst}}) {
    auto flat = layout->flattenOuts();
    auto regs = flatten(flat, S("register"));
    auto lanes = flatten(flat, S("lane"));
    // An access moves the leading offsets held in its registers.
    int32_t log2Vec = 0;
    while (log2Vec < numOffsets && (bitwidth << (log2Vec + 1)) <= 128 &&
           llvm::is_contained(regs, offset[log2Vec]))
      ++log2Vec;
    auto [numBanks, tile] = access(isLoad, bitwidth << log2Vec);
    auto phase = getLaneTile(tile, lanes, 1 << log2Vec, bitwidth, numBanks);
    int32_t inDword = std::min<int32_t>(
        llvm::Log2_32(std::max<int32_t>(1, 32 / bitwidth)), numOffsets);
    // Model assumption: a dword is served once, however many lanes read it.
    SmallVector<int32_t> cover(offset.begin(),
                               offset.begin() + std::max(log2Vec, inDword));
    auto newDims = [&](ArrayRef<int32_t> images) {
      auto v = to_vector(cover);
      v.append(images.begin(), images.end());
      return rank(v) - rank(cover);
    };
    // Phases: the dwords all lanes add over those one phase's images add.
    int32_t log2Phases = newDims(lanes) - newDims(phase);
    SmallVector<int32_t> gens(offset.begin(), offset.begin() + log2Vec);
    llvm::append_range(gens, phase);
    // A phase's distinct dwords per bank: 2^(dim(phase & (offsets within a
    // dword or past the bank row)) - dim(phase & offsets within a dword)).
    int32_t row =
        std::min<int32_t>(llvm::Log2_32(numBanks * 32 / bitwidth), numOffsets);
    auto spanWith = [&](int32_t end, int32_t begin) {
      auto v = to_vector(gens);
      v.append(offset.begin(), offset.begin() + end);
      v.append(offset.begin() + begin, offset.end());
      return rank(v) - end - (numOffsets - begin);
    };
    int32_t ways = spanWith(inDword, numOffsets) - spanWith(inDword, row);
    if (log2Ways)
      *log2Ways = std::max(*log2Ways, ways);
    cycles += int64_t(1) << (rank(regs) - log2Vec + log2Phases + ways);
  }
  return cycles;
}

} // namespace mlir::triton::gpu
