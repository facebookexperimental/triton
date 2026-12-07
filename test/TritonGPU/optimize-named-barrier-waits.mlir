// RUN: triton-opt %s --triton-nvidia-gpu-optimize-mbarrier-arrivals | FileCheck %s
// RUN: triton-opt %s --triton-nvidia-gpu-optimize-mbarrier-arrivals=preserve-cta-barriers=true | FileCheck %s --check-prefix=PRESERVE

module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @private_named_wait
  // PRESERVE-LABEL: @private_named_wait
  tt.func @private_named_wait() {
    ttg.warp_specialize()
    default {
      ttg.warp_yield
    }
    // CHECK: partition0
    // CHECK-NOT: ttg.barrier local
    partition0() num_warps(4) {
      %c8 = arith.constant 8 : i32
      %c128 = arith.constant 128 : i32
      // PRESERVE: ttg.barrier local
      ttg.barrier local
      %id = ttng.user_named_barrier_id %c8 : i32
      // CHECK: ttng.wait_barrier_named
      // PRESERVE: ttng.wait_barrier_named
      ttng.wait_barrier_named %id, %c128 : !ttng.named_barrier_id, i32
      // PRESERVE-NEXT: ttg.barrier local
      ttg.barrier local
      // CHECK-NEXT: ttg.warp_return
      ttg.warp_return
    } : () -> ()
    tt.return
  }

  // CHECK-LABEL: @shared_or_partial_named_wait
  tt.func @shared_or_partial_named_wait() {
    ttg.warp_specialize()
    default {
      %c8 = arith.constant 8 : i32
      %c256 = arith.constant 256 : i32
      %id = ttng.user_named_barrier_id %c8 : i32
      ttng.arrive_barrier_named %id, %c256 : !ttng.named_barrier_id, i32
      ttg.warp_yield
    }
    // CHECK: partition0
    partition0() num_warps(4) {
      %c8 = arith.constant 8 : i32
      %c9 = arith.constant 9 : i32
      %c64 = arith.constant 64 : i32
      %c128 = arith.constant 128 : i32
      %id = ttng.user_named_barrier_id %c8 : i32
      %partial = ttng.user_named_barrier_id %c9 : i32
      // CHECK: ttng.wait_barrier_named
      // CHECK-NEXT: ttg.barrier local
      // CHECK-NEXT: ttng.wait_barrier_named
      // CHECK-NEXT: ttg.barrier local
      ttng.wait_barrier_named %id, %c128 : !ttng.named_barrier_id, i32
      ttg.barrier local
      ttng.wait_barrier_named %partial, %c64 : !ttng.named_barrier_id, i32
      ttg.barrier local
      ttg.warp_return
    } : () -> ()
    tt.return
  }
}
