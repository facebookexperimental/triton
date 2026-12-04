// RUN: triton-opt %s -split-input-file --convert-triton-gpu-to-llvm='compute-capability=100 ptx-version=88' -reconcile-unrealized-casts | FileCheck %s
// RUN: env TRITON_KEEP_EXIT_MBARRIER_INVAL=1 triton-opt %s -split-input-file --convert-triton-gpu-to-llvm='compute-capability=100 ptx-version=88' -reconcile-unrealized-casts | FileCheck --check-prefix=KEEP %s

#shared0 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // A used barrier's invalidation right before the kernel returns is dropped,
  // including through memdesc views.
  // CHECK-LABEL: @exit_inval_dropped
  // CHECK: mbarrier.init
  // CHECK: mbarrier.try_wait
  // CHECK-NOT: mbarrier.inval
  // CHECK: llvm.return
  // KEEP-LABEL: @exit_inval_dropped
  // KEEP-COUNT-2: mbarrier.inval
  tt.func public @exit_inval_dropped(%phase: i32) {
    %alloc = ttg.local_alloc {allocation.offset = 0 : i32} : () -> !ttg.memdesc<2xi64, #shared0, #smem, mutable>
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %b0 = ttg.memdesc_index %alloc[%c0] : !ttg.memdesc<2xi64, #shared0, #smem, mutable> -> !ttg.memdesc<1xi64, #shared0, #smem, mutable>
    %b1 = ttg.memdesc_index %alloc[%c1] : !ttg.memdesc<2xi64, #shared0, #smem, mutable> -> !ttg.memdesc<1xi64, #shared0, #smem, mutable>
    ttng.init_barrier %b0, 1 : !ttg.memdesc<1xi64, #shared0, #smem, mutable>
    ttng.init_barrier %b1, 1 : !ttg.memdesc<1xi64, #shared0, #smem, mutable>
    ttng.wait_barrier %b0, %phase : !ttg.memdesc<1xi64, #shared0, #smem, mutable>
    %v0 = ttg.memdesc_index %alloc[%c0] : !ttg.memdesc<2xi64, #shared0, #smem, mutable> -> !ttg.memdesc<1xi64, #shared0, #smem, mutable>
    ttng.inval_barrier %v0 : !ttg.memdesc<1xi64, #shared0, #smem, mutable>
    %v1 = ttg.memdesc_index %alloc[%c1] : !ttg.memdesc<2xi64, #shared0, #smem, mutable> -> !ttg.memdesc<1xi64, #shared0, #smem, mutable>
    ttng.inval_barrier %v1 : !ttg.memdesc<1xi64, #shared0, #smem, mutable>
    tt.return
  }
}

// -----

#shared0 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // An invalidation that is not at the exit is kept.
  // CHECK-LABEL: @mid_kernel_inval_kept
  // CHECK: mbarrier.inval
  tt.func public @mid_kernel_inval_kept(%phase: i32, %ptr: !tt.ptr<i32>) {
    %alloc = ttg.local_alloc {allocation.offset = 0 : i32} : () -> !ttg.memdesc<1xi64, #shared0, #smem, mutable>
    ttng.init_barrier %alloc, 1 : !ttg.memdesc<1xi64, #shared0, #smem, mutable>
    ttng.wait_barrier %alloc, %phase : !ttg.memdesc<1xi64, #shared0, #smem, mutable>
    ttng.inval_barrier %alloc : !ttg.memdesc<1xi64, #shared0, #smem, mutable>
    tt.store %ptr, %phase : !tt.ptr<i32>
    tt.return
  }
}
