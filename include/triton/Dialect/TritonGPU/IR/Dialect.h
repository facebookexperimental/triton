#ifndef TRITON_DIALECT_TRITONGPU_IR_DIALECT_H_
#define TRITON_DIALECT_TRITONGPU_IR_DIALECT_H_

#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Dialect.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

// TritonGPU depends on Triton
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Attributes.h"
#include "triton/Dialect/TritonGPU/IR/Traits.h"
#include "triton/Dialect/TritonGPU/IR/Types.h"

#include <type_traits>
#include <unordered_map>

namespace mlir {
class AsmParser;
class AsmPrinter;
} // namespace mlir

// LinearLayoutCache Utils
using CacheKey = std::tuple<std::vector<int64_t>, mlir::Attribute>;

namespace llvm {
template <typename T> size_t hash_value(const std::vector<T> &vec) {
  return hash_combine_range(vec.begin(), vec.end());
}
} // namespace llvm

namespace std {
template <> struct hash<CacheKey> {
  size_t operator()(const CacheKey &key) const noexcept {
    using llvm::hash_value;
    size_t seed = 0;
    std::apply(
        [&seed](const auto &...elems) {
          ((seed = llvm::hash_combine(seed, hash_value(elems))), ...);
        },
        key);
    return seed;
  }
};
} // namespace std

namespace mlir::triton::gpu {

constexpr static char AttrMaxRegistersName[] = "ttg.maxnreg";
constexpr static char AttrNumWarpsName[] = "ttg.num-warps";
constexpr static char AttrWarpIdOffsetName[] = "ttg.warp-id-offset";
constexpr static char AttrNumCTAsName[] = "ttg.num-ctas";
constexpr static char AttrTargetName[] = "ttg.target";
constexpr static char AttrNumThreadsPerWarp[] = "ttg.threads-per-warp";
constexpr static char AttrMinRegAutoWSName[] = "ttg.min_reg_auto_ws";
constexpr static char AttrMaxRegAutoWSName[] = "ttg.max_reg_auto_ws";
constexpr static char AttrClusterDimX[] = "ttg.cluster-dim-x";
constexpr static char AttrClusterDimY[] = "ttg.cluster-dim-y";
constexpr static char AttrClusterDimZ[] = "ttg.cluster-dim-z";
// Set when the module contains exactly one `ttg.warp_specialize` op. Used to
// diverge behavior in the warp specialization lowering to LLVM.
constexpr static char AttrSingleWarpSpecializeName[] =
    "ttg.single-warp-specialize";

// Minimum per-thread allocation accepted by setmaxnreg.
constexpr int kMinWarpSpecializeRegisters = 24;

// Find the contextual number of warps on which this operation is executed.
int lookupNumWarps(Operation *op);
int lookupNumWarps(Region *region);
// Try to find the contextual number of warps on which this operation is
// executed. Returns nullopt if a warp size cannot be find. This is used for
// verifiers.
std::optional<int> maybeLookupNumWarps(Operation *op);

// Try to find the contextual number of warps of this block.
std::optional<int> maybeLookupNumWarps(Block *block);

// The number of replicas of the `ttg.warp_specialize` partition containing
// this operation, or 1 outside of a partition.
int lookupNumReplicas(Operation *op);

// On an op in a replicated partition whose shared memory buffer holds one copy
// per replica: the bytes between the replicas' copies.
constexpr static char AttrReplicaStrideName[] = "allocation.replica_stride";

// FIXME: Make this API and that of maybeLookupNumWarps consistent!
// Utility to find the number of threads per warp
int lookupThreadsPerWarp(OpBuilder &rewriter);
int lookupNumCTAs(OpBuilder &rewriter);
int lookupNumCTAs(Operation *op);

// A cluster is requested either logically, through `num_ctas` (tensors are
// distributed across the CTAs and one program spans them all), or physically,
// through `ctas_per_cga` (each CTA is its own program and only explicit ops
// cross between them). The two are mutually exclusive; `CUDAOptions` rejects
// setting both.

// True when the kernel runs on a physical `ctas_per_cga` cluster, i.e. the
// `ttg.cluster-dim-*` product exceeds one. Note this asks which *model* is in
// use; for the CTA count under either model, use `lookupPhysicalNumCTAs`.
bool isPhysicalCluster(ModuleOp mod);
bool isPhysicalCluster(Operation *op);

// The number of CTAs actually in a cluster, whichever model requested it.
// Equals `lookupNumCTAs` unless the kernel uses `ctas_per_cga`. `op` may be the
// module itself.
int lookupPhysicalNumCTAs(Operation *op);
int lookupPhysicalNumCTAs(OpBuilder &rewriter);

// Record/query whether the module contains exactly one `ttg.warp_specialize`
// op via the `ttg.single-warp-specialize` module attribute. `hasSingle...`
// returns false when the attribute is absent.
void setHasSingleWarpSpecialize(ModuleOp module, bool value);
bool hasSingleWarpSpecialize(ModuleOp module);

// Walk a value back through any `ttg.warp_specialize` explicit captures it
// entered a partition region through, returning the value as defined outside.
// A captured value is a block argument with no defining op, so callers that
// inspect the defining op (constant matching, uniformity analysis) see nothing
// unless they resolve through the capture first. Returns `value` unchanged when
// it is not a capture.
Value resolveWarpSpecializeCapture(Value value);

template <typename Key, typename Value> class Cache {
public:
  std::optional<Value> get(const Key &key) {
    std::shared_lock lock(mutex);
    auto it = cache.find(key);
    if (it != cache.end()) {
      return it->second;
    }
    return std::nullopt;
  }

  void set(Key key, Value result) {
    std::scoped_lock lock(mutex);
    cache.emplace(std::move(key), std::move(result));
  }

private:
  std::unordered_map<Key, Value> cache;
  llvm::sys::SmartRWMutex<true> mutex;
};

using LinearLayoutCache = Cache<CacheKey, LinearLayout>;
using LinearEncodingCache = Cache<CacheKey, LinearEncodingAttr>;
} // namespace mlir::triton::gpu

#define GET_OP_CLASSES
#include "triton/Dialect/TritonGPU/IR/Dialect.h.inc"
#include "triton/Dialect/TritonGPU/IR/Ops.h.inc"

namespace mlir::triton::gpu {
struct SharedMemory : public SideEffects::Resource::Base<SharedMemory> {
  StringRef getName() const final { return "<SharedMemory>"; }
  SideEffects::Resource *getParent() const override { return nullptr; }
};

class SharedMemoryEffect {
public:
  SharedMemoryEffect(std::nullptr_t) : effect(nullptr) {}
  explicit SharedMemoryEffect(const MemoryEffects::EffectInstance *effect)
      : effect(effect) {}

  explicit operator bool() const { return effect != nullptr; }

  static bool classof(const MemoryEffects::EffectInstance *effect) {
    return isa<SharedMemory>(effect->getResource()) &&
           isa_and_present<SharedKindAttr>(effect->getParameters());
  }

  SharedKind getKind() const {
    return cast<SharedKindAttr>(effect->getParameters()).getValue();
  }

private:
  const MemoryEffects::EffectInstance *effect;
};

template <typename Effect, typename ValueT>
MemoryEffects::EffectInstance makeShared(ValueT value, SharedKind kind) {
  Value effectValue;
  if constexpr (std::is_same_v<ValueT, OpOperand *>)
    effectValue = value->get();
  else
    effectValue = value;
  return {Effect::get(), value,
          SharedKindAttr::get(effectValue.getContext(), kind),
          SharedMemory::get()};
}

// Returns true iff every non-broadcast basis of `ll`, after flattening in and
// out dimensions, maps to a single power-of-2 in the flattened output.
bool hasPowerOfTwoBases(const LinearLayout &ll);

// Check whether after removing broadcast bases the flattened layout is a
// permutation matrix (each non-broadcast basis maps to a distinct power-of-2
// and the remaining layout is bijective).
bool isPermutationMatrixLayout(const LinearLayout &ll);

// Returns whether the attribute is a GenericLinearEncoding, a WMMA with warp
// swizzling or a slice or DotOp of one of these.
bool isGenericLinearEncoding(Attribute attr);

// Returns whether every nested Linear/GenericLinear encoding has only radix-2
// input digits. No other encoding parses other radices.
bool isRadix2Encoding(Attribute layout);

// Whether the encoding of `type`, or the parent of its slices, is exact at its
// shape: a radix-2 linear layout iff the shape is pow2, a mixed-radix layout
// iff each out size and its pow2 alloc shape divide.
bool hasExactLayoutAt(RankedTensorType type);

// Whether `type` has an NPOT shape and an exact mixed-radix layout.
bool hasExactNpotLayout(RankedTensorType type);

// Whether `op` lowers a mixed-radix layout: it is elementwise, carries
// MixedRadixLayoutTrait or MixedRadixLayoutOpInterface, or is an upstream
// constant, control-flow or cast op. The verifier allows a mixed-radix layout
// only on these ops, and the NPOT pad pass keeps a connected component's shape
// only if all its ops are.
bool isMixedRadixLayoutOp(OperationName op);

// Under TRITON_ALLOW_NPOT, whether an MMAv3 instrShape's N may be NPOT: its odd
// part repeats in registers, which is wgmma's order only while one warpgroup
// spans N.
bool isMmaV3NpotNLegal(ArrayRef<unsigned> warpsPerCTA,
                       ArrayRef<unsigned> instrShape);

// Whether wgmma's k atoms sit on K's power-of-two part, as its warps do on M
// and N; otherwise an NPOT K's last atom reads past K.
bool isMmaV3NpotKLegal(int64_t k, unsigned atomK);

// Why the verifier rejects an exact mixed-radix layout among `types` on an op
// named `name`, if it does; a pass can ask before creating the op.
std::optional<std::string> getNpotLayoutUnsupportedReason(OperationName name,
                                                          TypeRange types);

// Create a GenericLinearEncoding if the source isGenericLinearEncoding, and a
// LinearEncoding otherwise.
Attribute inferEncodingFromLinearLayout(MLIRContext *ctx, LinearLayout ll,
                                        Attribute srcEnc);

// Convert a distributed layout to a linear encoding
LinearEncodingAttr toLinearEncoding(RankedTensorType type);
LinearEncodingAttr toLinearEncoding(DistributedEncodingTrait layout,
                                    ArrayRef<int64_t> shape);

// Convert a distributed layout to a generic linear encoding
GenericLinearEncodingAttr toGenericLinearEncoding(RankedTensorType type);
GenericLinearEncodingAttr
toGenericLinearEncoding(DistributedEncodingTrait layout,
                        ArrayRef<int64_t> shape);

unsigned getTotalElemsPerThread(Type type);

unsigned getTotalElemsPerThread(Attribute layout, ArrayRef<int64_t> shape);

// Get the number of elements in each thread, ignoring register broadcasting.
unsigned getUniqueElemsPerThread(Type type);
unsigned getUniqueElemsPerThread(Attribute layout, ArrayRef<int64_t> shape);

SmallVector<unsigned> getElemsPerThread(Type type);

FailureOr<RankedTensorType> inferFp4ToFpResultType(RankedTensorType srcType,
                                                   Type elemType, int32_t axis,
                                                   std::optional<Location> loc);

FailureOr<RankedTensorType> inferFpToFp4ResultType(RankedTensorType srcType,
                                                   int32_t axis,
                                                   std::optional<Location> loc);

// Returns the number of warps per CTA that have access to non-replicated
// elements of the tensor. E.g. for a blocked layout with sizePerThread = [1,
// 1], threadsPerWarp = [2, 16], warpsPerCTA = [1, 4] and tensor shape = [2, 2],
// returns [1, 1], since the first warp has access to the full tensor, whereas
// the other warps have access to replicated elements.
SmallVector<unsigned> getWarpsPerCTA(Attribute layout,
                                     ArrayRef<int64_t> tensorShape);
inline SmallVector<unsigned> getWarpsPerCTA(RankedTensorType type) {
  return getWarpsPerCTA(type.getEncoding(), type.getShape());
}

// Returns the number of contiguous elements of the logical tensor that each
// thread has access to, on each dimension of the tensor. For a blocked layout
// with sizePerThread = [1, 4] and tensor shape = [128, 1], the elements
// for thread 0 would be [A_{0, 0}, A_{0, 0}, A_{0, 0}, A_{0, 0}], returns [1,
// 1]. Whereas for a tensor shape [128, 128], the elements for thread 0 would be
// [A_{0, 0}, A_{0, 1}, A_{0, 2}, A_{0, 3}], returns [1, 4].
SmallVector<unsigned> getContigPerThread(RankedTensorType tensorType);

// Returns the number of threads per warp that have access to non-replicated
// elements of the tensor. E.g. for a blocked layout with sizePerThread = [1,
// 1], threadsPerWarp = [2, 16] and tensor shape = [2, 2], threads 0, 1, 16, 17
// have access to the full tensor, whereas the other threads have access to
// replicated elements, so this function returns [2, 2].
SmallVector<unsigned> getThreadsPerWarp(Attribute layout,
                                        ArrayRef<int64_t> shape);
inline SmallVector<unsigned> getThreadsPerWarp(RankedTensorType type) {
  return getThreadsPerWarp(type.getEncoding(), type.getShape());
}

// Returns the dimensions of the tensor from minor (fast-varying) to
// major (slow-varying). For distributed layouts, this represents
// the order of the elements within a thread.
// For shared Layout, the order refers to which dimension of the original tensor
// is contiguous in shared memory.
SmallVector<unsigned> getOrder(DistributedEncodingTrait layout,
                               ArrayRef<int64_t> shape);
inline SmallVector<unsigned> getOrder(RankedTensorType type) {
  return getOrder(cast<DistributedEncodingTrait>(type.getEncoding()),
                  type.getShape());
}

SmallVector<unsigned> getOrder(SharedEncodingTrait layout,
                               ArrayRef<int64_t> shape);
inline SmallVector<unsigned> getOrder(MemDescType type) {
  return getOrder(cast<SharedEncodingTrait>(type.getEncoding()),
                  type.getShape());
}
inline SmallVector<unsigned> getOrder(TensorOrMemDesc type) {
  if (auto memDesc = dyn_cast<MemDescType>(type)) {
    return getOrder(memDesc);
  } else {
    auto tensorTy = cast<RankedTensorType>(type);
    return getOrder(tensorTy);
  }
}

// To be removed once we implement arbitrary swizzled layouts
// It chooses heuristically an order for the memory layout in which to save
// a distributed layout taking into account the order of the elements
// and the threads.
SmallVector<unsigned> getOrderForMemory(DistributedEncodingTrait layout,
                                        ArrayRef<int64_t> shape);
inline SmallVector<unsigned> getOrderForMemory(RankedTensorType type) {
  return getOrderForMemory(cast<DistributedEncodingTrait>(type.getEncoding()),
                           type.getShape());
}
inline SmallVector<unsigned> getOrderForMemory(TensorOrMemDesc type) {
  if (auto memDesc = dyn_cast<MemDescType>(type)) {
    return getOrder(memDesc);
  } else {
    auto tensorTy = cast<RankedTensorType>(type);
    return getOrderForMemory(tensorTy);
  }
}

// Returns the dimensions along which warpId's are distributed.
// warpsPerCTA only tells the warp layout in the CTA, e.g. warpsPerCTA = [2, 4]
// tells there are 2 warps along dim0 and 4 warps along dim1.
// warpOrder tells the specific order when distributing warp IDs.
// E.g. warpOrder = [0, 1] means the warp IDs are distributed as follows
// [warp0  warp2  warp4 warp6]
// [warp1  warp3  warp5 warp7]
SmallVector<unsigned> getWarpOrder(DistributedEncodingTrait layout,
                                   ArrayRef<int64_t> shape);
inline SmallVector<unsigned> getWarpOrder(RankedTensorType type) {
  return getWarpOrder(cast<DistributedEncodingTrait>(type.getEncoding()),
                      type.getShape());
}

// Returns the dimensions along which threadId's are distributed.
// Similar to warpOrder, threadOrder is necessary to tell the specific thread
// distribution in the warp.
SmallVector<unsigned> getThreadOrder(DistributedEncodingTrait layout,
                                     ArrayRef<int64_t> shape);
inline SmallVector<unsigned> getThreadOrder(RankedTensorType type) {
  return getThreadOrder(cast<DistributedEncodingTrait>(type.getEncoding()),
                        type.getShape());
}

std::optional<CGAEncodingAttr> parseCGAAttr(AsmParser &parser, Attribute attr,
                                            unsigned rank);

void printCGAAttr(AsmPrinter &printer, CGAEncodingAttr layout);

// Return the CGA factor if layout = CTA * CGA, preserving broadcast block bits.
// Pass a shape-instantiated layout when querying a tensor's CTA distribution.
FailureOr<CGAEncodingAttr>
maybeLinearToCGAEncodingAttr(const LinearLayout &layout);

CGAEncodingAttr getCGALayout(Attribute layout);

// Projects the CGA layout of a dot accumulator onto operand `opIdx`.
CGAEncodingAttr inferDotOperandCGALayout(CGAEncodingAttr accCGALayout,
                                         int opIdx);

// Derives the CGA layout of the scale for dot operand `opIdx`. For operand A,
// the scale shares the same CGA layout. For operand B, the last two dimensions
// are swapped.
CGAEncodingAttr
inferDotScaleCGALayoutFromOperand(CGAEncodingAttr operandCGALayout, int opIdx);

SmallVector<unsigned> getCTAsPerCGA(Attribute layout);

SmallVector<unsigned> getCTASplitNum(Attribute layout, ArrayRef<int64_t> shape);

// Returns the "logical" shape per CTA.
// When shape and CTASplitNum have different number of dimensions, we assume
// only the last N between common dimensions are split.
// Example1: shape = [2, 4, 8], CTASplitNum = [2, 2], ret = [2, 2, 4].
// It can be caused by pipelining.
// Example2: shape = [2, 4], CTASplitNum = [2, 2, 2], ret = [1, 2].
// It can be caused by memory slicing.
SmallVector<int64_t> getShapePerCTA(ArrayRef<unsigned> CTASplitNum,
                                    ArrayRef<int64_t> shape);
SmallVector<int64_t> getShapePerCTA(Attribute layout, ArrayRef<int64_t> shape);
SmallVector<int64_t> getShapePerCTA(Type type);

// Returns the physical shape per CTA for callers that need dimension sizes,
// rather than only the total allocation size.
SmallVector<int64_t> getAllocationShapePerCTA(Attribute layout,
                                              ArrayRef<int64_t> shape);
SmallVector<int64_t> getAllocationShapePerCTA(Type type);

// Returns the layout of a rank-2 NPOT tile allocated without its pow2 cover:
// the cover's layout when it maps [0, product(tile)) onto the tile, or, for
// NPOT rows across whole panels, the cover's panels at stride rows * width.
// Swizzled and rotating panels span the contiguous dim's pow2 part; a padded
// tile gives its linear component. Otherwise sets `reason` and fails, and the
// tile keeps its cover.
//
// The rank-2 path requires a single CTA. A rank-1 tile uses the cover's
// layout if its leading offsets hold the tile, or its own linear component
// for a padded layout.
FailureOr<LinearLayout> getNpotDenseSharedLayout(Attribute layout,
                                                 ArrayRef<int64_t> tile,
                                                 std::string *reason = nullptr);

// Returns the layout-ranked suffix, dropping a leading pipelining dimension.
template <typename T>
ArrayRef<T> dropPipeliningDim(ArrayRef<T> shape, Attribute layout) {
  return shape.take_back(cast<LayoutEncodingTrait>(layout).getRank());
}

// Returns the number of elements per CTA in the allocation's linear address
// space. This does not include padding introduced by padded shared layouts.
// Leading pipelining dimensions count full allocation stages, including any
// gaps between visible subslices of consecutive stages.
// If allocShape is provided, shape may describe a subslice of that allocation.
// For a pipelined slice, it computes the length of the smallest (perhaps
// non-contiguous) run from its first element to its last element.
int64_t getAllocationElems(Attribute layout, ArrayRef<int64_t> shape,
                           ArrayRef<int64_t> allocShape = {});

// Returns the bytes of shared memory per CTA that hold numElems elements, as
// counted by getAllocationElems. This includes padding introduced by padded
// shared layouts. For a partitioned layout, the result is the size of one
// partition buffer.
int64_t getAllocationBytes(Attribute layout, int64_t numElems,
                           unsigned elementBitWidth);

// Returns whether a shared allocation holds the footprint of its layout, which
// is built on allocShape rounded up to pow2. A tile that
// getNpotDenseSharedLayout accepts holds it exactly.
bool holdsNpotPow2AllocShape(Attribute layout, ArrayRef<int64_t> allocShape);

// MemDescType::verify's power-of-two test: every layout dimension but a leading
// pipeline dimension and a shared buffer's first dimension is a power of 2.
bool hasPow2MemDescLayoutShape(Attribute layout, ArrayRef<int64_t> shape);

// Returns whether the memdesc (flag on) has a shape MemDescType::verify's pow2
// test rejects, judging the view's shape only (see isPow2ViewOfNpotAlloc).
// The component overload is for MemDescType::verify, before the type exists.
bool isNpotPow2AllocView(MemDescType memDescTy);
bool isNpotPow2AllocView(Attribute layout, ArrayRef<int64_t> shape);
// Returns whether a shared memdesc passing hasPow2MemDescLayoutShape views
// an allocation that fails that test or needs mixed-radix addressing.
// The component overload judges a slice before it is created.
bool isPow2ViewOfNpotAlloc(MemDescType memDescTy);
bool isPow2ViewOfNpotAlloc(Attribute layout, ArrayRef<int64_t> shape,
                           ArrayRef<int64_t> allocShape);
// Rejects an op that reads an NPOT layout through a memdesc operand: an NPOT
// view, or a pow2 view of an NPOT allocation.
LogicalResult verifyNpotPow2AllocViewOperands(Operation *op);

// Verifies a pow2 alloc view once MemDescType::verify accepts its allocation.
LogicalResult
verifyNpotPow2AllocView(function_ref<InFlightDiagnostic()> emitError,
                        Attribute layout, ArrayRef<int64_t> shape,
                        ArrayRef<int64_t> allocShape);

// Whether size is a power of two or its pow2 cover reaches allocSize.
bool npotExtentSpansAlloc(int64_t size, int64_t allocSize);

// Whether memdesc_subslice `op` splits `dim` to an NPOT prefix of its
// allocation, which its verifier admits across the swizzle pattern.
bool isNpotAllocPrefixDim(MemDescSubsliceOp op, unsigned dim);

// Returns why a mixed-radix access can't use the buffer, or std::nullopt. The
// component overload is for Prefetch, which judges a slice before creating it.
std::optional<std::string>
getMixedRadixBufferUnsupportedReason(Attribute layout, ArrayRef<int64_t> shape,
                                     ArrayRef<int64_t> allocShape,
                                     bool allowViews);
std::optional<std::string>
getMixedRadixBufferUnsupportedReason(MemDescType type, bool allowViews);
// Returns why an XOR-origin access cannot address a pow2-shaped view.
// Local loads and stores of dense NVMMA views can add the origin instead.
std::optional<std::string>
getRadix2AccessUnsupportedReason(Attribute layout, ArrayRef<int64_t> shape,
                                 ArrayRef<int64_t> allocShape);
std::optional<std::string> getRadix2AccessUnsupportedReason(MemDescType type);

unsigned getNumCTAs(Attribute layout);

// Returns the MMAv2 warp distribution for a matrix tile. This does not apply
// dot-chain policy and may oversubscribe tiles with fewer instruction
// repetitions than warps.
SmallVector<unsigned> getMmaV2WarpsPerCTA(ArrayRef<int64_t> shape,
                                          int numWarps);

// Return the order that represents that the batch is in row-major or
// column-major order for a batch of matrices of shape [*, m, n] with
// len(shape) == rank.
SmallVector<unsigned> getMatrixOrder(unsigned rank, bool rowMajor);

// Return the order that represents that the dot operand is in kContig
// (contiguous in the inner dimension) or it's contiguous on the outer
// dimension.
SmallVector<unsigned> getOrderForDotOperand(unsigned opIdx, unsigned rank,
                                            bool kContig);

// Return true if a view between the two types cannot be implemented as a no-op.
bool isExpensiveView(ArrayRef<int64_t> srcShape, Attribute srcEncoding,
                     ArrayRef<int64_t> dstShape, Attribute dstEncoding);
inline bool isExpensiveView(Type srcType, Type dstType) {
  auto tensorSrcType = cast<RankedTensorType>(srcType);
  auto tensorDstType = cast<RankedTensorType>(dstType);
  return isExpensiveView(tensorSrcType.getShape(), tensorSrcType.getEncoding(),
                         tensorDstType.getShape(), tensorDstType.getEncoding());
}

// True iff the reshape moves elements through shared memory: an NPOT source
// whose result is not its register regroup.
bool isNpotSharedReshape(ArrayRef<int64_t> srcShape, Attribute srcEncoding,
                         ArrayRef<int64_t> dstShape, Attribute dstEncoding);
inline bool isNpotSharedReshape(RankedTensorType srcType,
                                RankedTensorType dstType) {
  return isNpotSharedReshape(srcType.getShape(), srcType.getEncoding(),
                             dstType.getShape(), dstType.getEncoding());
}

// Return a blocked encoding where the shape is distributed contiguously amongst
// the threads, warps, CTAs with 1 element per threads.
triton::gpu::BlockedEncodingAttr
getDefaultBlockedEncoding(MLIRContext *context, ArrayRef<int64_t> shape,
                          int numWarps, int threadsPerWarp, int numCTAs);

// The layout of `op`'s first operand with an exact mixed-radix layout.
FailureOr<LinearLayout> getExactNpotOperandLayout(Operation *op);

// Under TRITON_ALLOW_NPOT, an NPOT `shape`'s mixed-radix layout: a Blocked
// layout with `sizePerThread` on the pow2 parts, then each odd factor as a
// register digit slowest. Fails if pow2 or CTAs > 1.
FailureOr<LinearEncodingAttr>
getMixedRadixEncoding(MLIRContext *context, ArrayRef<int64_t> shape,
                      int numWarps, int threadsPerWarp, int numCTAs,
                      ArrayRef<unsigned> sizePerThread,
                      ArrayRef<unsigned> order = {});
// Same, with `vector` elements on order[0] (default the last dim).
FailureOr<LinearEncodingAttr>
getMixedRadixEncoding(MLIRContext *context, ArrayRef<int64_t> shape,
                      int numWarps, int threadsPerWarp, int numCTAs,
                      unsigned vector = 1, ArrayRef<unsigned> order = {});

// The widest pow2 vector up to the pow2 `vector` along order[0] whose
// mixed-radix layout of `shape` holds no more registers than the converter's
// layout (no vector); `vector` unchanged if `shape` has no mixed-radix layout.
// A global store or global-to-shared async copy predicates off duplicate
// threads, so with `predicated` it takes any vector whose layout exists.
unsigned getMixedRadixVector(MLIRContext *context, ArrayRef<int64_t> shape,
                             unsigned vector, ArrayRef<unsigned> order,
                             int numWarps, int threadsPerWarp,
                             bool predicated = false);

// Registers per shared access of a mixed-radix `regLayout`: leading register
// digits at consecutive offsets through the pow2 `toOffset`, at most 128 bits,
// cut until every run starts aligned.
int32_t getMixedRadixSharedRun(const LinearLayout &regLayout,
                               const LinearLayout &toOffset, unsigned bitwidth);

// Dump information about which threads/registers contain each of the tensor
// elements.
void dumpLayout(RankedTensorType tensorType);

// Dump the layout from HW point of view and prints what tensor element is held
// by each thread and register.
void dumpHWLayout(RankedTensorType tensorType);

// Return a string representation of the layout of the tensor.
std::string getLayoutStr(RankedTensorType tensorType, bool useHWPointOfView);

// Return a string representation of the shared layout of the tensor.
std::string getSharedLayoutStr(LinearLayout &ll, bool useHWPointOfView);

// Return a string representation of the distributed layout of the tensor.
std::string getDistributedLayoutStr(LinearLayout &ll, bool useHWPointOfView);

template <typename T>
llvm::SmallVector<T> expandMatrixShapeWithBatch(llvm::ArrayRef<T> s);

llvm::SmallVector<unsigned>
expandMatrixOrderWithBatch(llvm::ArrayRef<unsigned> o);

// Return true if the two layouts represent the exact same mapping.
bool areLayoutsEquivalent(ArrayRef<int64_t> shape, LayoutEncodingTrait lhs,
                          LayoutEncodingTrait rhs);

// A shared encoding describes the allocation rather than the logical view.
ArrayRef<int64_t> getMemDescLayoutShape(MemDescType type, Attribute encoding,
                                        unsigned rank);

// Return true if the innermost numElems are contiguous.
bool isInnermostContiguous(MemDescType type, unsigned numElems);

// Return true for a full buffer with rank-one swizzled_shared(1, 1, 1).
bool isContiguousSharedMemoryLayout(MemDescType type);

LinearLayout inferReshapeLinearLayout(TensorOrMemDesc srcTy,
                                      ArrayRef<int64_t> dstShape);

// TMA tensor access modes
enum class TMAMode {
  Tiled, // Regular tiled tensor memory access
  Im2Col // Im2col mode for convolution-friendly access patterns
};

FailureOr<SmallVector<int64_t>>
getTMABlockShape(ArrayRef<int64_t> shapePerCTA, int elementBitWidth,
                 int swizzleBytes, bool fp4Padded, bool isTransposed,
                 bool packedSize, function_ref<InFlightDiagnostic()> emitError,
                 TMAMode mode);
SmallVector<int64_t> getTMABlockShape(ArrayRef<int64_t> shapePerCTA,
                                      int elementBitWidth, int swizzleBytes,
                                      bool fp4Padded, bool isTransposed,
                                      bool packedSize, TMAMode mode);

// Verify the types of operations that operate on memory.
LogicalResult verifyMemoryOpTypes(Operation *op, ShapedType srcTy,
                                  ShapedType dstTy);
// Verify a memory allocation operation.
LogicalResult verifyAllocOp(Operation *op, Value src, MemDescType dstTy);

/// Returns the size in bytes of a scalar type when stored in shared memory.
size_t getSharedMemorySize(Type type);

// Extract the PaddedSharedEncodingAttr from an encoding, whether standalone
// or wrapped inside a PartitionedSharedEncodingAttr. Returns nullptr if the
// encoding does not involve padding.
PaddedSharedEncodingAttr getPaddedEncoding(Attribute encoding);

// Returns true if the encoding is a PaddedSharedEncodingAttr, or a
// PartitionedSharedEncodingAttr wrapping a PaddedSharedEncodingAttr.
bool isPaddedEncoding(Attribute encoding);

// Returns the minInterval for a padded encoding (standalone or
// wrapped in partitioned).
unsigned getMinInterval(Attribute encoding);

} // namespace mlir::triton::gpu

namespace llvm {
template <typename T>
struct CastInfo<
    mlir::triton::gpu::SharedMemoryEffect, T *,
    std::enable_if_t<std::is_same_v<std::remove_const_t<T>,
                                    mlir::MemoryEffects::EffectInstance>>>
    : ValueFromPointerCast<mlir::triton::gpu::SharedMemoryEffect, T> {};
} // namespace llvm

#endif // TRITON_DIALECT_TRITONGPU_IR_DIALECT_H_
