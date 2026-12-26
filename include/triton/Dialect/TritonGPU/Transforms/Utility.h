#ifndef TRITON_DIALECT_TRITONGPU_TRANSFORMS_UTILITY_H_
#define TRITON_DIALECT_TRITONGPU_TRANSFORMS_UTILITY_H_

#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/LoopLikeInterface.h"

#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/Support/MathExtras.h"
#include <algorithm>
#include <functional>
#include <numeric>
#include <optional>
#include <string>
#include <utility>

namespace mlir {
class DominanceInfo;
class PostDominanceInfo;

namespace triton {
class ModuleAxisInfoAnalysis;
class LoadOp;
class StoreOp;
class FuncOp;
namespace gpu {
class SwizzledSharedEncodingAttr;

// Prove that two partition-local loop nests execute the same iterations.
// Both arrays are ordered innermost first. Compare from the outside in so
// corresponding induction variables can stand in for one another in inner
// bounds, including triangular nests; resolve warp-specialize captures.
bool haveEquivalentWarpSpecializeLoopNests(ArrayRef<scf::ForOp> lhs,
                                           ArrayRef<scf::ForOp> rhs);

// True when `op` implements EfficientLayoutOpInterface and has pinned its
// result layout.
inline bool hasEfficientLayout(Operation *op) {
  auto iface = dyn_cast_if_present<EfficientLayoutOpInterface>(op);
  return iface && iface.getEfficientLayout();
}
} // namespace gpu
} // namespace triton

// Return a tuple of two or three entries representing the shape of the
// instruction used to perform a matrix multiplication operation.
// Version = 1: <m, n>
// Version = 2: <1, m, n>
// Version = 3: <m, n, k>
// For version 3, isLegalN (if set) picks the largest n the operands can be
// tiled by, falling back to the unfiltered pick when there is none.
SmallVector<unsigned, 3>
mmaVersionToInstrShape(int version, const ArrayRef<int64_t> &shape, Type type,
                       int numWarps,
                       function_ref<bool(unsigned)> isLegalN = nullptr);

// Under TRITON_ALLOW_NPOT, whether MMAv3's warpgroups go on N: splitting an
// NPOT M would leave a warpgroup a share that is not a multiple of 64.
bool hasMmaV3WarpgroupsOnN(ArrayRef<int64_t> shape, int numWarps);

// Why `warps` of `instrShape` can't sit on each dim's power-of-two part, as
// the mixed-radix layout puts them, or std::nullopt.
std::optional<std::string>
getWarpPlacementUnsupportedReason(ArrayRef<int64_t> shape,
                                  ArrayRef<unsigned> warps,
                                  ArrayRef<unsigned> instrShape);

// Return the operand used to access the memory in the operation
Value getMemAccessPtr(Operation *op);

// Return bitwidth of tensor element
unsigned getElementBitWidth(RankedTensorType type);

// True if `encoding` is, or nests anywhere, an encoding implementing
// ttg::PinnedEncodingTrait. Frontends may wrap a pinned encoding in another
// layout attribute (for example #tlx.no_verify_layout<#tlx.user_layout<...>>),
// so callers that enforce hard user layout anchors need to recurse through the
// attribute tree instead of checking only the top-level encoding.
bool containsPinnedEncoding(Attribute encoding);

// Calculate the optimal number of elements per thread for a given operation
// along an axis with greatest continuity. `allowUnalignedLoad = false` ignores
// the target's unaligned vector load capability.
unsigned
getNumElementsPerThread(Operation *op, SmallVector<unsigned> order,
                        triton::ModuleAxisInfoAnalysis &axisInfoAnalysis,
                        ArrayRef<int64_t> shape, unsigned maxVecBits = 128,
                        bool allowUnalignedLoad = true);

inline bool hasNpotShape(RankedTensorType ty) {
  return llvm::any_of(ty.getShape(), [](int64_t d) {
    return d > 0 && !llvm::isPowerOf2_64(d);
  });
}

// Whether this encoding supports modular LinearLayouts.
inline bool npotSafeForLinearLayout(Attribute encoding) {
  if (!encoding) {
    return false;
  }
  if (isa<triton::gpu::BlockedEncodingAttr, triton::gpu::LinearEncodingAttr>(
          encoding)) {
    return true;
  }
  if (auto mma = dyn_cast<triton::gpu::NvidiaMmaEncodingAttr>(encoding)) {
    return mma.getVersionMajor() >= 2;
  }
  if (auto dotOp = dyn_cast<triton::gpu::DotOperandEncodingAttr>(encoding)) {
    return npotSafeForLinearLayout(dotOp.getParent());
  }
  if (auto slice = dyn_cast<triton::gpu::SliceEncodingAttr>(encoding)) {
    return npotSafeForLinearLayout(slice.getParent());
  }
  if (isa<triton::gpu::SharedEncodingTrait>(encoding)) {
    return true;
  }
  return false;
}

// Returns whether the op is a "view op", i.e. doesn't move any data
bool isView(Operation *op);

// Returns whether `op` reinterprets a memdesc without changing the underlying
// allocation, i.e. carries MemDescViewTrait. Using the trait rather than an
// `isa<>` list keeps the answer from drifting as view ops are added.
// `ttng.map_to_remote_buffer` also carries the trait but names another CTA's
// copy of the buffer, so it is excluded: a walker asking "which allocation is
// this" must not cross a CTA boundary.
bool isMemDescView(Operation *op);

// Walks `v` back through memdesc view ops to the value they ultimately view.
// Different slots and views of one multi-buffered allocation share a root.
Value getMemDescRoot(Value v);

// Returns the nearest `ttg.memdesc_index` selecting `v`'s buffer, looking
// through the other view ops. Null when `v` is not a view into a buffer array.
// Unlike getMemDescRoot this stops at the index instead of crossing it, because
// callers use it to recover the buffer array itself (e.g. its depth).
triton::gpu::MemDescIndexOp getMemDescBufferIndex(Value v);

// Returns whether the op is a "noop op", i.e. has one input and one output
// and lowers to llvm as the identity function (returns the input)
bool isNoop(Operation *op);

/* Dump Triton IR in graphviz dot format.
 *
 * You can override `onValue` and `onOperation` in a subclass to mark
 * specific Values and Operations. The below subclass
 * GraphLayoutMarker is an example.
 *
 * Default NodeInfo for Value nodes:
 *   {{"shape": "box"},
 *    {"style", "filled"},
 *    {"fillcolor", "white"},
 *    {"label", shapeStr}}
 *
 * Default NodeInfo for Operation nodes:
 *   {{"shape": "ellipse"},
 *    {"style", "filled"},
 *    {"fillcolor", "white"},
 *    {"label", operationName}}
 *
 * If the key "label" is not set by `onValue` or `onOperation`, default labels
 * will be generated. For Value node, the default label is the shape string and
 * for Operation node, it is the operation name.
 *
 * Reference:
 *   https://graphviz.org/doc/info/shapes.html
 *   https://graphviz.org/doc/info/colors.html
 *
 * Usage:
 *   C++:   GraphDumper().dumpToFile(func, "func.dot");
 *   Shell: dot -Tjpg func.dot -o func.jpg
 */
class GraphDumper {
public:
  using NodeInfo = std::map<std::string, std::string>;

  // Override this function to mark specific Values
  virtual NodeInfo onValue(Value value) const;
  // Override this function to mark specific Operations
  virtual NodeInfo onOperation(Operation *op) const;

  std::string dump(triton::FuncOp func) const;
  void dumpToFile(triton::FuncOp func, const std::string &filename) const;

  virtual ~GraphDumper() = default; // Facebook

protected:
  std::string getShapeStr(const Type &type) const;

  std::string getUniqueId(Value value) const;
  std::string getUniqueId(Operation *op) const;

  std::string emitNode(const std::string &id, const NodeInfo style) const;
  std::string emitEdge(const std::string &srcId,
                       const std::string &destId) const;

  std::string emitValueNode(Value value) const;
  std::string emitOperationNode(Operation *op) const;
};

/* A subclass of GraphDumper that marks different layout kinds in different
 * colors.*/
class GraphLayoutMarker : public GraphDumper {
public:
  NodeInfo onValue(Value value) const override;

protected:
  std::string getColor(const Type &type) const;
};

// Infers the encoding of the result of op given the source encoding.
Attribute inferDstEncoding(Operation *op, Attribute encoding);

// Infers the encoding of the source of op given the result encoding.
Attribute inferSrcEncoding(Operation *op, Attribute encoding);

bool isExpensiveLoadOrStore(Operation *op);

bool isExpensiveLocalLoad(Operation *op);

// Return true if an operation may be cloned by layout rematerialization.
bool canBeRematerialized(Operation *op);

// Return the operands whose layouts must remain fixed for the op to use the
// target result encoding, or nullopt if the encoding is incompatible.
std::optional<SmallVector<OpOperand *>>
canUseResultEncoding(Operation *op, Attribute targetEncoding);

// Replace ForOp with a new ForOp with extra operands. The YieldOp is not
// updated and needs to be updated separately for the loop to be correct.
scf::ForOp replaceForOpWithNewSignature(
    OpBuilder &rewriter, scf::ForOp loop, ValueRange newIterOperands,
    SmallVectorImpl<std::tuple<Value, Value>> &replacements);
scf::ForOp replaceForOpWithNewSignature(OpBuilder &rewriter, scf::ForOp loop,
                                        ValueRange newIterOperands);
[[nodiscard]] scf::ForOp addIterArgsToLoop(OpBuilder &rewriter, scf::ForOp loop,
                                           ValueRange newIterOperands);

// Replace WhileOp with a new WhileOp with extra operands. The YieldOp is not
// updated and needs to be updated separately for the loop to be correct.
scf::WhileOp replaceWhileOpWithNewSignature(
    OpBuilder &rewriter, scf::WhileOp loop, ValueRange newIterOperands,
    TypeRange newResultTypes,
    SmallVectorImpl<std::tuple<Value, Value>> &replacements);
scf::WhileOp replaceWhileOpWithNewSignature(OpBuilder &rewriter,
                                            scf::WhileOp loop,
                                            ValueRange newIterOperands,
                                            TypeRange newResultTypes);
[[nodiscard]] scf::WhileOp addIterArgsToLoop(OpBuilder &rewriter,
                                             scf::WhileOp loop,
                                             ValueRange newIterOperands);

// Replace IfOp with a new IfOp with extra results operands. The YieldOp is not
// updated and needs to be updated separately for the bodies to be correct.
scf::IfOp replaceIfOpWithNewSignature(
    OpBuilder &rewriter, scf::IfOp loop, TypeRange newResultTypes,
    SmallVectorImpl<std::tuple<Value, Value>> &replacements);
scf::IfOp replaceIfOpWithNewSignature(OpBuilder &rewriter, scf::IfOp ifOp,
                                      TypeRange newResultTypes);

// Append the given |newOperands| to the |forOp|'s yield op.
void appendToForOpYield(scf::ForOp forOp, ArrayRef<Value> newOperands);

//===----------------------------------------------------------------------===//
// Loop-kind-agnostic helpers (scf.for / scf.while)
//
// AutoWS historically assumed every loop was an scf.for, where a loop's
// init[k], regionIterArg[k], yieldOperand[k] and result[k] are all 1:1 aligned
// and body argument 0 is the induction variable. That alignment does not hold
// for scf.while, which has two regions ("before" ending in scf.condition,
// "after" ending in scf.yield), no induction variable, and results that align
// with the scf.condition forwarded operands rather than the scf.yield. These
// helpers hide those differences so call sites can treat both uniformly.
//===----------------------------------------------------------------------===//

// One loop-carried value, identified by its iter-arg slot index `k` (0-based
// index into getRegionIterArgs(), which is 1:1 with inits and yielded values
// for both scf.for and scf.while). This hides the induction-variable offset and
// the two-region structure of scf.while.
struct LoopCarriedSlot {
  // The loop init operand for this slot (init -> iterArg on loop entry).
  OpOperand *init = nullptr;
  // The region iter arg: scf.for body arg (k+1); scf.while "before" arg k.
  BlockArgument iterArg;
  // The value yielded back for the next iteration: scf.for scf.yield operand k;
  // scf.while "after" scf.yield operand k.
  OpOperand *yielded = nullptr;
  // The loop result tied to this slot, if any. For scf.for this is result k.
  // For scf.while this is non-null only when the matching "before" arg is
  // forwarded by scf.condition (otherwise the slot has no tied result).
  OpResult result;
  // scf.while only: the "after" region argument fed from scf.condition for this
  // slot, if forwarded. Null for scf.for and for non-forwarded while slots.
  BlockArgument afterArg;
};

// Build the slot descriptor for iter-arg index `k`
// (k < loop.getRegionIterArgs().size()).
LoopCarriedSlot getLoopCarriedSlot(LoopLikeOpInterface loop, unsigned k);

// Return the single block/region that partition scheduling treats as the loop
// body. For scf.while this is the "after" region; the "before" region is loop
// control and is replicated later by task-id propagation.
Block *getLoopBodyBlock(LoopLikeOpInterface loop);
Region &getLoopBodyRegion(LoopLikeOpInterface loop);
Operation *getLoopBodyTerminator(LoopLikeOpInterface loop);
ValueRange getLoopYieldedValues(LoopLikeOpInterface loop);

// Return the induction variable for scf.for, or a null Value for scf.while.
Value getLoopInductionVar(LoopLikeOpInterface loop);

// Trace a loop-carried value to its defining result and iteration distance.
// Returns a null result and zero distance for non-carried values and cycles.
std::pair<OpResult, int64_t>
getLoopDefinitionAndDistance(LoopLikeOpInterface loop, Value value);

// Callers must verify hasSupportedLoopCarry(loop) before using either mapping
// helper below.
// Map carried-value slot `k` to its argument in the scheduled body. Returns a
// null BlockArgument for an scf.while slot that is not forwarded by
// scf.condition.
BlockArgument getLoopCarriedBodyArg(LoopLikeOpInterface loop, unsigned k);

// Map a scheduled-body argument to the value yielded into its corresponding
// carried slot on the next iteration.
Value getLoopCarriedYieldedValue(LoopLikeOpInterface loop,
                                 BlockArgument bodyArg);

// Partition scheduling supports scf.while when scf.condition forwards a
// direct, unique, non-empty, order-preserving subset of the before-region
// arguments.
// scf.for is supported by construction; other LoopLikeOpInterface
// implementations are unsupported.
bool hasSupportedLoopCarry(LoopLikeOpInterface loop);

Operation *cloneWithInferType(mlir::OpBuilder &rewriter, Operation *op,
                              IRMapping &mapping);

/// For a given \p root value with desired layout \p rootEncoding, get the
/// backward slice of values that would have to be recreated to produce the
/// value of \p root with that layout (without an intervening layout
/// conversion). The traversal stops once we reach an operand that meets one of
/// the following:
///   1. has the desired layout
///   2. \p getExistingConversion returns an existing converted value
///   3. \p stopPropagation returns true for an op.
/// The slice is returned in \p slice, and the desired layout of each value in
/// the slice is stored in \p layouts.
LogicalResult getConvertBackwardSlice(
    OpOperand &root, SetVector<Value> &slice, Attribute rootEncoding,
    DenseMap<Value, Attribute> &layout,
    std::function<bool(Operation *)> stopPropagation = nullptr,
    std::function<Value(OpOperand &, Attribute)> getExistingConversion =
        nullptr);

// Populate pattern to remove dead cycles in ForOp.
// opsCanBeTriviallyDead specifies the operations of which the side effect can
// be ignored.
// NOTE (beta): retained alongside runDeadIterArgElimination because the beta
// WSDataPartition deep-cleanup relies on the opsCanBeTriviallyDead allowlist,
// which the LivenessAnalysis-based runDeadIterArgElimination cannot express.
void populateForOpDeadArgumentElimination(
    RewritePatternSet &patterns,
    const DenseSet<Operation *> &opsCanBeTriviallyDead = {});

/// Like getConvertBackwardSlice, but requires the resulting slice to be
/// non-empty and fully rematerializable.
LogicalResult getRematerializableSlice(
    OpOperand &root, SetVector<Value> &slice, Attribute rootEncoding,
    DenseMap<Value, Attribute> &layout,
    std::function<bool(Operation *)> stopPropagation = nullptr,
    std::function<Value(OpOperand &, Attribute)> getExistingConversion =
        nullptr);

/// Run a dataflow analysis over \p top to identify block arguments to loops
/// that are dead, and replace their usage with the corresponding init value.
void runDeadIterArgElimination(Operation *top);

// Convert an \param index to a multi-dim coordinate given \param shape and
// \param order.
SmallVector<Value> delinearize(OpBuilder &b, Location loc, Value linear,
                               ArrayRef<unsigned> shape,
                               ArrayRef<unsigned> order);

SmallVector<Value> delinearize(OpBuilder &b, Location loc, unsigned linear,
                               ArrayRef<unsigned> shape);

SmallVector<Value> delinearize(OpBuilder &b, Location loc, Value linear,
                               ArrayRef<unsigned> shape);
Value linearize(OpBuilder &b, Location loc, ArrayRef<Value> multiDim,
                ArrayRef<unsigned> shape, ArrayRef<unsigned> order);

Value linearize(OpBuilder &b, Location loc, ArrayRef<Value> multiDim,
                ArrayRef<unsigned> shape);

// Return true if the op is a pure elementwise_inline_asm op with a single
// operand and single result.
bool isPureUnaryInlineAsm(Operation *op);

// read the compute capability from the module attributes
int getNVIDIAComputeCapability(Operation *module);

// Read the amd target from the module attributes
std::optional<StringRef> getAMDArch(Operation *module);

// Return true when a global load may legally use a vector instruction whose
// base address is aligned only to the element size. The caller must still
// enforce contiguity, logical-extent, and vector-width limits. For masked
// loads, it must also clamp the width to mask constancy along the pointer's
// vectorized axis.
bool canUseUnalignedVectorizedLoad(Operation *op);
bool canUseUnalignedVectorizedLoad(Operation *op, StringRef targetArch);

std::optional<mlir::triton::gpu::SwizzledSharedEncodingAttr>
getSharedEncIfAllUsersAreDotEnc(Value val, bool &incompatible);

// Replace the CGA layout while preserving intra-CTA layout choices and
// recursing through Slice and DotOperand parents. For example, a blocked
// layout with threadsPerWarp=[1, 32] keeps that value under the new CGA layout.
FailureOr<Attribute> cloneWithCGALayout(RankedTensorType tensorTy,
                                        triton::gpu::CGAEncodingAttr cgaLayout);

// Whether the operand follows the operation's distributed data encoding.
// Descriptor gather/scatter offsets have an independent encoding.
bool isDistributedOpEncodingOperand(OpOperand &operand);

// Convert \param op to use \param encoding attribute.
// Leaves descriptor indices and non-tensor operands unchanged.
Operation *convertDistributedOpEncoding(Attribute encoding, Operation *op);

// Returns the original memory allocation for a memdesc value
triton::gpu::LocalAllocOp findShmemAlloc(Value operand);

// Returns MMAs inside a for loop that are multi-buffered for pipeline analysis
SmallVector<Operation *>
getMMAsWithMultiBufferredOperands(scf::ForOp forOp,
                                  SmallVector<Operation *> &mmaOps);

// Given a list of ops, find the naerest common dominator of all ops or return
// null if one could not be found. The ops are allowed to be in different
// regions. The result op is not necessarily one of the ops in the list.
Operation *findNearestCommonDominator(ArrayRef<Operation *> ops,
                                      DominanceInfo &domInfo);
// Given a list of ops, find the naerest common postdominator of all ops or
// return null if one could not be found. The ops are allowed to be in different
// regions. The result op is not necessarily one of the ops in the list.
Operation *findNearestCommonPostDominator(ArrayRef<Operation *> ops,
                                          PostDominanceInfo &postDomInfo);

/// Visit the operands of `op` and the operands of any nested ops defined
/// outside of `op`.
void visitNestedOperands(Operation *op,
                         function_ref<void(OpOperand &)> visitor);
/// Visit the operands of `op` and the operands of any nested ops defined
/// outside of `op`.
void visitNestedOperands(Operation *op, function_ref<void(Value)> visitor);
/// Get the operands of `op` and the operands of any nested ops defined outside
/// of `op`.
SetVector<Value> getNestedOperands(Operation *op);

// Erase the given loop carried values from the loop, where `loop` is replaced
// with a new loop.
void eraseLoopCarriedValues(scf::ForOp &loop, llvm::BitVector indices);
} // namespace mlir

namespace mlir::triton {
/// Replace all uses of `oldUse` with `val` and propagate the type if needed.
/// This is useful when we need to change a memory descriptor from immutable to
/// mutable.
/// The callback is invoked for each pair of an old and a cloned memdesc op
/// as the type is propagated.
void replaceUsesAndPropagateType(
    OpBuilder &builder, Operation *oldUse, Value val,
    std::function<void(Operation *, Operation *)> callback = nullptr);

/// Replace all uses of `old` with a local load from `alloc` unless the use is a
/// `ttg.local_alloc` with a matching shared encoding, in which case the shared
/// memory is forwarded directly into the use. Returns the `ttg.local_load` if
/// it created one.
triton::gpu::LocalLoadOp
replaceUsesWithLocalLoad(OpBuilder &builder, OpResult old,
                         TypedValue<triton::gpu::MemDescType> alloc,
                         TypedValue<triton::gpu::AsyncTokenType> token = {});

// Return true if the value comes from a load or a block argument.
// This will skip convert layouts and memdesc views.
// This is a helper useful to know if value is likely to come from shared memory
// after converting loads into async loads.
bool comesFromLoadOrBlockArg(Value v);

// For structured control flow ops, returns the values associated with the
// `resultIdx`th result.
SmallVector<Value> getTiedArgs(Operation *op, int resultIdx);

// Get a boolean if the Value is an arith::ConstantOp
std::optional<bool> getBoolFromConstant(Value cst);

// The descriptor load a tensor-level value comes from, walking back
// through convert_layout and single-operand view ops, or null. A 2-CTA
// MMA's B must trace to one: Transform2CTALoads splits only that load.
DescriptorLoadOp getTwoCTADescriptorLoad(Value value);

// True for TLX modules and warp-pipelined modules, which place their LDS
// buffers and stages explicitly; plain Triton leaves that to the compiler.
bool placesLdsByHand(ModuleOp mod);

/// Emit cluster synchronization so every warp in each CTA participates.
///
/// `emit` creates the target-specific cluster synchronization operations using
/// the supplied builder. These operations must not reference SSA values defined
/// outside the region where they are inserted. If `joinWarps` is true, ensure
/// all warps in the CTA finish the emitted operations before execution
/// continues past the synchronization.
///
/// `anchor`, which must be outside any warp_specialize op, provides the context
/// for looking up warp counts, and `builder` determines the insertion point.
void emitClusterSyncForAllWarps(OpBuilder &builder, Location loc,
                                Operation *anchor,
                                function_ref<void(OpBuilder &)> emit,
                                bool joinWarps = false);

} // namespace mlir::triton

#endif // TRITON_DIALECT_TRITONGPU_TRANSFORMS_UTILITY_H_
