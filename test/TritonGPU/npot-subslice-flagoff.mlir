// RUN: env TRITON_ALLOW_NPOT=1 triton-opt --split-input-file %s --verify-diagnostics | FileCheck %s
// RUN: env -u TRITON_ALLOW_NPOT not triton-opt --split-input-file %s 2>&1 | FileCheck %s --check-prefix=OFF

// An NPOT first-dim prefix at the start of its pow2-cover alloc is
// admitted with the flag on; flag off, the split rejects.
// CHECK: ttg.memdesc_subslice {{.*}} -> !ttg.memdesc<12x8xf16
// OFF: error: We don't support splitting along the swizzling pattern
#swz = #ttg.swizzled_shared<{vec = 8, perPhase = 2, maxPhase = 4, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @npot_first_dim_prefix_subslice(%a: !ttg.memdesc<16x8xf16, #swz, #smem, mutable>) {
    %v = ttg.memdesc_subslice %a [0, 0]
        : !ttg.memdesc<16x8xf16, #swz, #smem, mutable>
        -> !ttg.memdesc<12x8xf16, #swz, #smem, mutable, 16x8>
    tt.return
  }
}
