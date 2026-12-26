/*
 * Copyright (c) 2023 NVIDIA Corporation & Affiliates. All rights reserved.
 *
 * Permission is hereby granted, free of charge, to any person obtaining
 * a copy of this software and associated documentation files
 * (the "Software"), to deal in the Software without restriction,
 * including without limitation the rights to use, copy, modify, merge,
 * publish, distribute, sublicense, and/or sell copies of the Software,
 * and to permit persons to whom the Software is furnished to do so,
 * subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be
 * included in all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
 * EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
 * MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
 * IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY
 * CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,
 * TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE
 * SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
 */

#ifndef TRITON_DIALECT_TRITONNVIDIAGPU_IR_DIALECT_H_
#define TRITON_DIALECT_TRITONNVIDIAGPU_IR_DIALECT_H_

#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Dialect.h"
#include "mlir/IR/Value.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "llvm/Support/ErrorHandling.h"

// TritonNvidiaGPU depends on Triton
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/TritonGPUInterfaces.h"
#include "triton/Dialect/TritonNvidiaGPU/IR/Dialect.h.inc"
#include "triton/Dialect/TritonNvidiaGPU/IR/TargetFeatures.h"

#define GET_TYPEDEF_CLASSES
#include "triton/Dialect/TritonNvidiaGPU/IR/Types.h.inc"

namespace mlir::triton::nvidia_gpu::impl {
LogicalResult verifyMMAv5Op(Operation *op);
} // namespace mlir::triton::nvidia_gpu::impl

#define GET_ATTRDEF_CLASSES
#include "triton/Dialect/TritonNvidiaGPU/IR/OpsEnums.h.inc"

#include "triton/Dialect/TritonNvidiaGPU/IR/TritonNvidiaGPUAttrDefs.h.inc"

#include "triton/Dialect/TritonNvidiaGPU/IR/TritonNvidiaGPUOpInterfaces.h.inc"

#define GET_OP_CLASSES
#include "triton/Dialect/TritonNvidiaGPU/IR/Ops.h.inc"

namespace mlir::triton::nvidia_gpu {

// Kernel arguments are uniform; unsupported region results may vary across
// ranks. Shared by formation and verification so convergence rules stay equal.
bool mayDependOnClusterRank(Value value, int axis);

// Physical ranges of a linear bulk copy, derived from the canonical layout.
// Source ranges are packed by increasing CTA id, omitting broadcast bits.
struct BulkCopyLayout {
  unsigned bytesPerCTA;
  unsigned splitMask;
  unsigned broadcastMask;
};
BulkCopyLayout getBulkCopyLayout(gpu::MemDescType type);

struct PackedArithTypeInfo {
  llvm::StringLiteral suffix;
  unsigned lanes, registerBits;
  char kind;

  bool isFP4() const { return suffix == "e2m1x4"; }
  unsigned storageLanes() const { return isFP4() ? lanes / 2 : lanes; }
};

struct PackedArithInstructionSpec {
  const PackedArithTypeInfo *result;
  SmallVector<const PackedArithTypeInfo *, 3> operands;
  StringRef modifiers;
  unsigned operandSuffixes;
};

PackedArithInstructionSpec getPackedArithInstructionSpec(PackedArithOp op);
unsigned getPackedArithFp4Axis(PackedArithOp op);

constexpr static char AttrTwoCTAsName[] = "ttng.two-ctas";
constexpr static char AttrTwoCTALoadName[] = "two_cta_load";
// Marks AutoWS's per-K-step leader-to-follower completion relay for a 2-CTA
// MMA-only cooperative load group; Insert2CTASync drops it when it moves the
// cross-CTA rendezvous out of the K loop.
constexpr static char AttrTwoCTARelayName[] = "ttng.two_cta_relay";
// Set by Transform2CTALoads on a 2-CTA MMA whose B it split across the CTA pair
// from a register-built tile, so each CTA writes its B half from registers.
constexpr static char AttrTwoCTARegisterBName[] = "two_cta_register_b";
constexpr static char kPlannedPendingCount[] = "planned_pending_count";
// tcgen05.mma collector usage for operand A or B ("fill" / "use" / "lastuse"),
// set by the MMA collector reuse pass on single-instruction MMAs.
constexpr static char kCollectorAAttrName[] = "ttng.collector_a";
constexpr static char kCollectorBAttrName[] = "ttng.collector_b";
constexpr static char kTMemNoSinkAttrName[] = "ttng.tmem_no_sink";
// Set by autoWS code partitioning on a nvws.consumer_release whose partition
// read the buffer through the generic proxy. Token lowering keeps it on the
// resulting arrive only when another partition refills the buffer with TMA,
// and ProxyFenceInsertion puts a proxy fence before every marked arrive
// (mbarrier or named barrier), wherever the barrier passes have moved it.
constexpr static char kFenceGenericReadsAttrName[] = "ttng.fence_generic_reads";

/// Whether the kernel issues paired-CTA (`cta_group::2`) MMA. This is not the
/// same question as whether it runs on a cluster, which is
/// `triton::gpu::isPhysicalCluster`.
inline bool getModuleTwoCTAs(ModuleOp mod) {
  auto attr = mod->getAttrOfType<BoolAttr>(AttrTwoCTAsName);
  return attr ? attr.getValue() : false;
}

inline bool getModuleTwoCTAs(Operation *op) {
  return getModuleTwoCTAs(op->getParentOfType<ModuleOp>());
}

enum class Tcgen05Kind { F16OrTF32, F8F6F4, I8, BlockScaled };

// Why a tcgen05.mma of this form cannot use per-CTA tile `m` x `n`, or nullopt
// if it can (PTX ISA 9.7.18.2.1 Table 48, intersected with CUTLASS
// mma_sm100_umma.hpp).
std::optional<std::string>
getTcgen05IllegalShapeReason(Tcgen05Kind kind, bool aInTmem, bool bMNMajor,
                             bool twoCTAs, unsigned m, unsigned n);

// The tcgen05 kind that issues an MMA on `t` operands.
std::optional<Tcgen05Kind> getTcgen05Kind(Type t);

// The K of one tcgen05.mma: 32 bytes, 64 for 8-bit operands with 2x fp8 at
// blockM=128 when 64 divides `k`, or 96 for FP4 with K=96 when 96 divides it.
unsigned getTcgen05InstrK(unsigned bitwidth, unsigned blockM, int64_t k,
                          bool supports2xFp8, bool supportsK96 = false);

// Why an NPOT per-CTA accumulator tile can't be issued as tcgen05 tiles of
// blockM x min(blockN, N) x instruction K, or nullopt if it can. NPOT M is
// unsupported; NPOT N still needs a valid TMEM plan.
std::optional<std::string> getNpotMMAv5TileUnsupportedReason(
    Tcgen05Kind kind, bool aInTmem, bool bMNMajor, bool twoCTAs,
    unsigned blockM, unsigned blockN, ArrayRef<int64_t> ctaShape, int64_t k,
    unsigned bitwidth, bool supportsK96 = false);

// Why TMA can't copy NPOT tile `ty` as whole getTMABlockShape boxes, or nullopt
// if it can. An all-pow2 tile always can.
std::optional<std::string> getNpotTMAUnsupportedReason(gpu::MemDescType ty,
                                                       gpu::TMAMode mode);

// Return the declared MMA N, restricted to a true N subview.
unsigned getMMAv5InstructionN(gpu::MemDescType type);

// Returns the required ordering of repeated TMEM scale blocks for one
// tcgen05 scaled-MMA operand.
TensorMemoryScalesBlockRepOrder getTensorMemoryScalesBlockRepOrder(
    Operation *op, bool isA, ScaleDotElemType aType, ScaleDotElemType bType,
    Type aScaleElemType, Type bScaleElemType);

struct TensorMemory : public SideEffects::Resource::Base<TensorMemory> {
  StringRef getName() const final { return "<TensorMemory>"; }
  SideEffects::Resource *getParent() const override { return nullptr; }
};

struct TMemAllocation {
  TMemAllocation(int numRows, int numCols)
      : numRows(numRows), numCols(numCols) {}
  int numRows;
  int numCols;
};

// Used to describe the layout of the TMEM load/store instructions
enum class TMemAccessAtom { I32x32b, I16x64b, I16x128b, I16x256b, I16x32bx2 };

inline int getElementsPerThread(TMemAccessAtom atom) {
  switch (atom) {
  case TMemAccessAtom::I32x32b:
  case TMemAccessAtom::I16x64b:
  case TMemAccessAtom::I16x32bx2:
    return 1;
  case TMemAccessAtom::I16x128b:
    return 2;
  case TMemAccessAtom::I16x256b:
    return 4;
  }
  llvm_unreachable("Unknown TMemAccessAtom");
}

inline const char *getOpShape(TMemAccessAtom atom) {
  switch (atom) {
  case TMemAccessAtom::I32x32b:
    return "32x32b";
  case TMemAccessAtom::I16x64b:
    return "16x64b";
  case TMemAccessAtom::I16x128b:
    return "16x128b";
  case TMemAccessAtom::I16x256b:
    return "16x256b";
  case TMemAccessAtom::I16x32bx2:
    return "16x32bx2";
  }
  llvm_unreachable("Unknown TMemAccessAtom");
}

// With `withWarp`, warp w of a warpgroup accesses lanes [32w, 32w + 32);
// `numWarpBases` is log2 of the number of those warps (2 for a full warpgroup,
// fewer for a task of 1 or 2 warps).
LinearLayout getTileLayout(MLIRContext *ctx, TMemAccessAtom atom, bool unpacked,
                           bool withWarp, int numWarpBases = 2);

TMemAllocation getTmemAllocSizes(gpu::MemDescType memDescType);

constexpr unsigned kMaxTMemBlockN = 512;

// Check the relative TMEM rows of A and D across MMA tiles.
bool areTMemRowsAligned(gpu::MemDescType lhs, gpu::MemDescType acc);

uint32_t getTMemSubSliceOffset(gpu::MemDescType memDescType, int32_t offset,
                               int32_t dim);

SmallVector<gpu::DistributedEncodingTrait>
getTmemCompatibleLayouts(gpu::MemDescType memType, unsigned numWarps,
                         ArrayRef<int64_t> ctaSplit = {1, 1});

std::optional<gpu::DistributedEncodingTrait>
getTmemLoadLayoutSplitLongM(RankedTensorType tensorType,
                            gpu::MemDescType memType, int numWarps);

SmallVector<gpu::DistributedEncodingTrait>
getTmemCompatibleLayouts(Operation *op, RankedTensorType tensorType,
                         gpu::MemDescType memType);

bool isDistributedLayoutTMemCompatible(Operation *op,
                                       RankedTensorType tensorType,
                                       gpu::MemDescType memType);

gpu::DistributedEncodingTrait
getDefaultLayoutForTmemLdSt(gpu::MemDescType memType, unsigned numWarps);

std::optional<LinearLayout>
getDistributedLayoutForTmemLdSt(gpu::MemDescType memType, TMemAccessAtom atom,
                                unsigned numWarps);

/// Lower a single SubtiledRegionOp into flat IR by replicating the tile
/// body for each tile.
void lowerSubtiledRegion(SubtiledRegionOp op);

/// Return the minimum number of warps required to execute an operation.
inline int getMinWarpsForOp(Operation *op) {
  // TMEM ops require at least 4 warps to be able to read all lanes.
  // WarpGroupDotOp requires a full warp group (4 warps).
  if (isa<TMEMLoadOp, TMEMStoreOp, TMEMAllocOp, WarpGroupDotOp>(op))
    return 4;
  // Some instructions have critical throughput if they have low register usage.
  // Make sure there are enough warps for these ops to execute quickly.
  // TODO: Should we keep a minimum of 2 warps for
  // AsyncTMACopyGlobalToLocalOp under certain conditions?
  if (isa<AsyncTMAGatherOp, AsyncTMAScatterOp>(op))
    return 2;
  return 1;
}

SmallVector<uint16_t> getCTABroadcastMasks(bool twoCTAs, ValueRange descs);

// Compact encoding of a CTA multicast group for a given broadcast mask:
// `fixedBits` selects the CTA-id bits that identify the group leader, and
// `pattern` is the recipient bitset for leader CTA 0 before shifting to the
// current group.
struct TMAMulticastMaskEncoding {
  uint32_t fixedBits;
  uint32_t pattern;
};

TMAMulticastMaskEncoding getTMAMulticastMaskEncoding(int numCTAs,
                                                     uint16_t broadcastBits);

} // namespace mlir::triton::nvidia_gpu

#endif // TRITON_DIALECT_TRITONNVIDIAGPU_IR_DIALECT_H_
