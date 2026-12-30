#ifndef TRITONGPU_IR_TRAITS_H_
#define TRITONGPU_IR_TRAITS_H_

#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/Interfaces/InferTypeOpInterface.h"
#include "mlir/Support/LogicalResult.h"
#include "triton/Dialect/Triton/IR/Types.h"

namespace mlir {
namespace OpTrait {

namespace impl {
LogicalResult verifyEquivalentMemDescType(Type typeA, Type typeB);
LogicalResult verifyMemDescLayouts(Operation *op);
LogicalResult verifyMixedRadixSharedAccesses(Operation *op);
} // namespace impl

// Trait applied to all Triton GPU MLIR ops.  Checks that the layouts of
// MemDescs are valid.
template <class ConcreteType>
class VerifyMemDescLayoutsTrait
    : public TraitBase<ConcreteType, VerifyMemDescLayoutsTrait> {
public:
  static LogicalResult verifyTrait(Operation *op) {
    return impl::verifyMemDescLayouts(op);
  }
};

template <typename ConcreteType>
class MemDescViewTrait
    : public mlir::OpTrait::TraitBase<ConcreteType, MemDescViewTrait> {
  // Optional: Add methods or verification logic here
};

template <typename ConcreteType>
class VerifyMixedRadixSharedAccessesTrait
    : public TraitBase<ConcreteType, VerifyMixedRadixSharedAccessesTrait> {
public:
  static LogicalResult verifyTrait(Operation *op) {
    return impl::verifyMixedRadixSharedAccesses(op);
  }
};

// The operation maps shared-memory coordinates through the allocation layout.
template <typename ConcreteType>
class MixedRadixSharedAccessTrait
    : public mlir::OpTrait::TraitBase<ConcreteType,
                                      MixedRadixSharedAccessTrait> {};

template <typename ConcreteType>
class LocalLoadTrait
    : public mlir::OpTrait::TraitBase<ConcreteType, LocalLoadTrait> {
  // Optional: Add methods or verification logic here
};

template <typename ConcreteType>
class MemWaitOpTrait
    : public mlir::OpTrait::TraitBase<ConcreteType, MemWaitOpTrait> {
  // Optional: Add methods or verification logic here
};

// Copies from global memory into local memory. Such copies are asynchronous
template <typename ConcreteType>
class GlobalToLocalCopyTrait
    : public mlir::OpTrait::TraitBase<ConcreteType, GlobalToLocalCopyTrait> {
  // Optional: Add methods or verification logic here
};

// A per-thread asynchronous copy into shared memory whose completion is
// tracked by `ttg.async_commit_group` and the backend's async-copy wait,
// rather than by an mbarrier or a bulk-copy queue. The shared-memory
// destination is the operation's only shared-memory descriptor operand,
// apart from copies that also name a completion barrier for another mode.
template <typename ConcreteType>
class CommitGroupCopyToLocalTrait
    : public mlir::OpTrait::TraitBase<ConcreteType,
                                      CommitGroupCopyToLocalTrait> {};

} // namespace OpTrait
} // namespace mlir

#endif
