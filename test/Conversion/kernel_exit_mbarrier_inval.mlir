// RUN: triton-opt %s -split-input-file --convert-triton-gpu-to-llvm='compute-capability=100 ptx-version=88' -reconcile-unrealized-casts | FileCheck %s

#shared0 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // CHECK-LABEL: @exit_inval_dropped
  // CHECK: mbarrier.init
  // CHECK: mbarrier.try_wait
  // CHECK-NOT: mbarrier.inval
  // CHECK: llvm.return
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
    ttg.local_dealloc %alloc : !ttg.memdesc<2xi64, #shared0, #smem, mutable>
    ttng.async_tma_store_wait {pendings = 0 : i32}
    tt.return
  }
}

// -----

#shared0 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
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

// -----

#shared0 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // CHECK-LABEL: @device_func_inval_kept
  // CHECK: mbarrier.inval
  tt.func private @device_func_inval_kept(%phase: i32) {
    %alloc = ttg.local_alloc {allocation.offset = 0 : i32} : () -> !ttg.memdesc<1xi64, #shared0, #smem, mutable>
    ttng.init_barrier %alloc, 1 : !ttg.memdesc<1xi64, #shared0, #smem, mutable>
    ttng.wait_barrier %alloc, %phase : !ttg.memdesc<1xi64, #shared0, #smem, mutable>
    ttng.inval_barrier %alloc : !ttg.memdesc<1xi64, #shared0, #smem, mutable>
    tt.return
  }
}

// -----

// An op the walk does not step over, such as a cluster barrier, ends it.
#shared0 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // CHECK-LABEL: @cluster_barrier_inval_kept
  // CHECK: mbarrier.inval
  // CHECK: llvm.return
  tt.func public @cluster_barrier_inval_kept(%phase: i32) {
    %alloc = ttg.local_alloc {allocation.offset = 0 : i32} : () -> !ttg.memdesc<1xi64, #shared0, #smem, mutable>
    ttng.init_barrier %alloc, 1 : !ttg.memdesc<1xi64, #shared0, #smem, mutable>
    ttng.wait_barrier %alloc, %phase : !ttg.memdesc<1xi64, #shared0, #smem, mutable>
    ttng.inval_barrier %alloc : !ttg.memdesc<1xi64, #shared0, #smem, mutable>
    ttng.cluster_arrive {relaxed = false}
    ttng.cluster_wait
    tt.return
  }
}

// -----

// The headline shape: invals after a warp-specialized region, with a constant
// emitted between the views, are dropped.
#shared0 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.total-num-warps" = 8 : i32} {
  // CHECK-LABEL: @ws_exit_inval_dropped
  // CHECK: mbarrier.try_wait
  // CHECK-NOT: mbarrier.inval
  // CHECK: llvm.return
  tt.func public @ws_exit_inval_dropped(%phase: i32) {
    %alloc = ttg.local_alloc {allocation.offset = 0 : i32} : () -> !ttg.memdesc<2xi64, #shared0, #smem, mutable>
    %c0 = arith.constant 0 : i32
    %b0 = ttg.memdesc_index %alloc[%c0] : !ttg.memdesc<2xi64, #shared0, #smem, mutable> -> !ttg.memdesc<1xi64, #shared0, #smem, mutable>
    ttng.init_barrier %b0, 1 : !ttg.memdesc<1xi64, #shared0, #smem, mutable>
    ttg.warp_specialize() attributes {warpGroupStartIds = array<i32: 4>}
    default {
      ttng.wait_barrier %b0, %phase : !ttg.memdesc<1xi64, #shared0, #smem, mutable>
      ttg.warp_yield
    }
    partition0() num_warps(4) {
      ttg.warp_return
    } : () -> ()
    %v0 = ttg.memdesc_index %alloc[%c0] : !ttg.memdesc<2xi64, #shared0, #smem, mutable> -> !ttg.memdesc<1xi64, #shared0, #smem, mutable>
    ttng.inval_barrier %v0 : !ttg.memdesc<1xi64, #shared0, #smem, mutable>
    %c1 = arith.constant 1 : i32
    %v1 = ttg.memdesc_index %alloc[%c1] : !ttg.memdesc<2xi64, #shared0, #smem, mutable> -> !ttg.memdesc<1xi64, #shared0, #smem, mutable>
    ttng.inval_barrier %v1 : !ttg.memdesc<1xi64, #shared0, #smem, mutable>
    tt.return
  }
}

// -----

// A 2-CTA kernel's terminal cluster barrier stops the walk, so its inval stays.
#shared0 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0], CGALayout = [[0]]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32} {
  // CHECK-LABEL: @two_cta_cluster_barrier_inval_kept
  // CHECK: mbarrier.inval
  // CHECK: nvvm.cluster.wait
  // CHECK: llvm.return
  tt.func public @two_cta_cluster_barrier_inval_kept(%phase: i32) {
    %alloc = ttg.local_alloc {allocation.offset = 0 : i32} : () -> !ttg.memdesc<1xi64, #shared0, #smem, mutable>
    ttng.init_barrier %alloc, 1 : !ttg.memdesc<1xi64, #shared0, #smem, mutable>
    ttng.wait_barrier %alloc, %phase : !ttg.memdesc<1xi64, #shared0, #smem, mutable>
    ttng.inval_barrier %alloc : !ttg.memdesc<1xi64, #shared0, #smem, mutable>
    ttng.cluster_arrive {relaxed = false}
    ttng.cluster_wait
    tt.return
  }
}

// -----

// A kernel using programmatic dependent launch keeps its exit invals.
#shared0 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // CHECK-LABEL: @pdl_exit_inval_kept
  // CHECK: griddepcontrol.launch_dependents
  // CHECK: mbarrier.inval
  // CHECK: llvm.return
  tt.func public @pdl_exit_inval_kept(%phase: i32) {
    %alloc = ttg.local_alloc {allocation.offset = 0 : i32} : () -> !ttg.memdesc<1xi64, #shared0, #smem, mutable>
    ttng.init_barrier %alloc, 1 : !ttg.memdesc<1xi64, #shared0, #smem, mutable>
    ttng.wait_barrier %alloc, %phase : !ttg.memdesc<1xi64, #shared0, #smem, mutable>
    %0 = tt.elementwise_inline_asm "griddepcontrol.launch_dependents; // dummy $0" {constraints = "=r", packed_element = 1 : i32, pure = false} -> i32
    ttng.inval_barrier %alloc : !ttg.memdesc<1xi64, #shared0, #smem, mutable>
    tt.return
  }
}
