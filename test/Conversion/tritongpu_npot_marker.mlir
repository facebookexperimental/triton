// RUN: env TRITON_ALLOW_NPOT=1 triton-opt %s -split-input-file --allocate-shared-memory-nv=compute-capability=90 --convert-triton-gpu-to-llvm=compute-capability=90 | FileCheck %s
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#barriers = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
// CHECK: module attributes {
// CHECK-NOT: ttg.has_npot_shape
// CHECK-SAME: ttg.target = "cuda:90"
// CHECK-LABEL: llvm.func @pipelined_pow2
module attributes {"ttg.target" = "cuda:90", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @pipelined_pow2() {
    %buf = ttg.local_alloc : () -> !ttg.memdesc<3x64x32xf32, #shared, #ttg.shared_memory, mutable>
    %bars = ttg.local_alloc : () -> !ttg.memdesc<3xi64, #barriers, #ttg.shared_memory, mutable>
    tt.return
  }
}
// -----
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
// CHECK: module attributes {{.*}}ttg.has_npot_shape = true
// CHECK-LABEL: llvm.func @npot_memdesc
module attributes {"ttg.target" = "cuda:90", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @npot_memdesc() {
    %buf = ttg.local_alloc : () -> !ttg.memdesc<3x32xf32, #shared, #ttg.shared_memory, mutable>
    tt.return
  }
}
// -----
#npot = #ttg.linear<{register = [[32]], lane = [[1], [2], [4], [8], [16]], warp = [], block = [], inputRadices = {register = [3], lane = [2, 2, 2, 2, 2], warp = [], block = []}, outDimSizes = [96]}>
// CHECK: module attributes {{.*}}ttg.has_npot_shape = true
// CHECK-LABEL: llvm.func @npot_tensor
module attributes {"ttg.target" = "cuda:90", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @npot_tensor() {
    %idx = tt.make_range {start = 0 : i32, end = 96 : i32} : tensor<96xi32, #npot>
    tt.return
  }
}
