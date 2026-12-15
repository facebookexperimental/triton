#include "llvm/IR/PassManager.h"
#include "llvm/Pass.h"
#include "llvm/Support/CodeGen.h"

namespace llvm {

// Pass to pre-process LLVM IR before optimization and break up phi of struct.
// Breaking up those phis into elementary types allows better optimizations
// downstream.
struct BreakStructPhiNodesPass : PassInfoMixin<BreakStructPhiNodesPass> {
  PreservedAnalyses run(Function &F, FunctionAnalysisManager &AM);

  static StringRef name() { return "BreakStructPhiNodesPass"; }
};

// Split FP32 arithmetic pairs with only one demanded lane on NVPTX. Run after
// vectorization, followed by InstSimplify to clean up extracts and repacking.
struct ScalarizePackedFOpsPass
    : OptionalPassInfoMixin<ScalarizePackedFOpsPass> {
  PreservedAnalyses run(Function &F, FunctionAnalysisManager &AM);

  static StringRef name() { return "ScalarizePackedFOpsPass"; }
};

// Split i8/i16 vector add/sub and saturating add/sub with a constant operand,
// i8/i16 vector div/rem, and truncs of an i32 add/sub of a constant, which
// NVPTX lowers to add.s16x2 of a constant on sm_90+. Works around a ptxas bug
// fixed in CUDA 13.2.
struct ScalarizePackedI16AddsPass
    : OptionalPassInfoMixin<ScalarizePackedI16AddsPass> {
  PreservedAnalyses run(Function &F, FunctionAnalysisManager &AM);

  static StringRef name() { return "ScalarizePackedI16AddsPass"; }
};

} // namespace llvm
