#ifndef TRITON_THIRD_PARTY_AMD_LIB_TRITONAMDGPUTOLLVM_ANCHORLDSBASES_H_
#define TRITON_THIRD_PARTY_AMD_LIB_TRITONAMDGPUTOLLVM_ANCHORLDSBASES_H_

namespace llvm {
class Function;
} // namespace llvm

namespace mlir::triton::AMD {

// Anchor large-constant LDS accesses on bases computed where their lane
// offsets are defined. See AnchorLDSBases.cpp. Returns true iff an access
// was rewritten.
bool runAnchorLDSBasesPass(llvm::Function &F);

} // namespace mlir::triton::AMD

#endif // TRITON_THIRD_PARTY_AMD_LIB_TRITONAMDGPUTOLLVM_ANCHORLDSBASES_H_
