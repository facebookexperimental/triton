// RUN: split-file %s %t
// RUN: triton-opt --tlx-print-ttgir-to-tlx %t/control.mlir | FileCheck %s --check-prefix=CONTROL
// RUN: triton-opt --tlx-print-ttgir-to-tlx %t/short-arg.mlir | FileCheck %s

//--- short-arg.mlir

// A host-side TensorDescriptor reaches the kernel as a !tt.tensordesc followed
// by its shape and strides, named desc.shape.N / desc.stride.N. Value names are
// sanitized into Python identifiers before the signature is printed, so the
// expansion has to be recognized in that spelling; left in, every launch of the
// regenerated kernel is missing its arguments.

#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
  // N is shorter than desc_k; scanning for expansion args must stop at N.
  // CHECK-LABEL: def dot_qualified_expansion(sm_scale, desc_q, desc_k, N):
  tt.func public @dot_qualified_expansion(%sm_scale: f32 loc("sm_scale"), %desc_q: !tt.tensordesc<128x128xbf16, #shared> loc("desc_q"), %desc_q.shape.0: i32 loc("desc_q.shape.0"), %desc_q.shape.1: i32 loc("desc_q.shape.1"), %desc_q.stride.0: i64 loc("desc_q.stride.0"), %desc_q.stride.1: i64 loc("desc_q.stride.1"), %desc_k: !tt.tensordesc<128x128xbf16, #shared> loc("desc_k"), %desc_k.shape.0: i32 loc("desc_k.shape.0"), %desc_k.shape.1: i32 loc("desc_k.shape.1"), %desc_k.stride.0: i64 loc("desc_k.stride.0"), %desc_k.stride.1: i64 loc("desc_k.stride.1"), %N: i32 loc("N")) attributes {noinline = false} {
    tt.return
  }
}

//--- control.mlir

#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
  // A scalar that merely shares the descriptor's prefix is a real argument.
  // CONTROL-LABEL: def prefix_is_not_expansion(desc_q, desc_q_shape_extra):
  tt.func public @prefix_is_not_expansion(%desc_q: !tt.tensordesc<128x128xbf16, #shared> loc("desc_q"), %desc_q_shape_extra: i32 loc("desc_q_shape_extra")) attributes {noinline = false} {
    tt.return
  }

  // The legacy underscore-numbered expansion still collapses.
  // CONTROL-LABEL: def underscore_expansion(a_desc, scalar):
  tt.func public @underscore_expansion(%a_desc: !tt.tensordesc<128x128xbf16, #shared> loc("a_desc"), %a_desc_0: i32 loc("a_desc_0"), %a_desc_1: i32 loc("a_desc_1"), %a_desc_2: i64 loc("a_desc_2"), %a_desc_3: i64 loc("a_desc_3"), %scalar: i32 loc("scalar")) attributes {noinline = false} {
    tt.return
  }
}
