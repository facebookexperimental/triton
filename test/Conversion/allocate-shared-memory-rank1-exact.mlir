// RUN: triton-opt %s -split-input-file --allocate-shared-memory | FileCheck %s
// RUN: env TRITON_ALLOW_NPOT=1 triton-opt %s -split-input-file --allocate-shared-memory | FileCheck %s

// The flag must not change an unsplit rank-1 array's allocation.

#bar = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
// CHECK-LABEL: module @rank1_arrays
// CHECK-SAME: ttg.shared = 272 : i32
module @rank1_arrays attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // CHECK: ttg.local_alloc {allocation.offset = 128 : i32} : () -> !ttg.memdesc<12xi64
  // CHECK: ttg.local_alloc {allocation.offset = 224 : i32} : () -> !ttg.memdesc<6xi64
  // CHECK: ttg.local_alloc {allocation.offset = 0 : i32} : () -> !ttg.memdesc<16xi64
  tt.func @rank1_arrays() {
    %a = ttg.local_alloc : () -> !ttg.memdesc<12xi64, #bar, #smem, mutable>
    %b = ttg.local_alloc : () -> !ttg.memdesc<6xi64, #bar, #smem, mutable>
    %c = ttg.local_alloc : () -> !ttg.memdesc<16xi64, #bar, #smem, mutable>
    ttg.local_dealloc %a : !ttg.memdesc<12xi64, #bar, #smem, mutable>
    ttg.local_dealloc %b : !ttg.memdesc<6xi64, #bar, #smem, mutable>
    ttg.local_dealloc %c : !ttg.memdesc<16xi64, #bar, #smem, mutable>
    tt.return
  }
}

// -----

// Two CTAs that each hold the whole array.
#bar2 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0], CGALayout = [[0]]}>
#smem = #ttg.shared_memory
// CHECK-LABEL: module @rank1_arrays_2cta
// CHECK-SAME: ttg.shared = 224 : i32
module @rank1_arrays_2cta attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32} {
  // CHECK: ttg.local_alloc {allocation.offset = 128 : i32} : () -> !ttg.memdesc<12xi64
  // CHECK: ttg.local_alloc {allocation.offset = 0 : i32} : () -> !ttg.memdesc<16xi64
  tt.func @rank1_arrays_2cta() {
    %a = ttg.local_alloc : () -> !ttg.memdesc<12xi64, #bar2, #smem, mutable>
    %c = ttg.local_alloc : () -> !ttg.memdesc<16xi64, #bar2, #smem, mutable>
    ttg.local_dealloc %a : !ttg.memdesc<12xi64, #bar2, #smem, mutable>
    ttg.local_dealloc %c : !ttg.memdesc<16xi64, #bar2, #smem, mutable>
    tt.return
  }
}
