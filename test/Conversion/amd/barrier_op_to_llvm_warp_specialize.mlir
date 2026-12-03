// RUN: triton-opt %s --allocate-shared-memory --convert-triton-amdgpu-to-llvm=gfx-arch=gfx1250 --triton-amdgpu-convert-warp-specialize-to-llvm=gfx-arch=gfx1250 | FileCheck %s

// Inside a warp-specialized partition only the partition's warps meet at a
// barrier, so a GPU-scope barrier there becomes a named barrier for those
// warps. Both agent-scope fences must stay around it.
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32, "ttg.total-num-warps" = 6 : i32} {

// CHECK-LABEL: llvm.func @gpu_barrier_in_partition
tt.func public @gpu_barrier_in_partition() {
  ttg.warp_specialize() attributes {warpGroupStartIds = array<i32: 4>}
  default {
    ttg.warp_yield
  }
  partition0() num_warps(2) {
    // CHECK: llvm.fence syncscope("agent") release{{$}}
    // CHECK-NEXT: [[NBAR:%.*]] = llvm.mlir.addressof @nbar2
    // CHECK-NEXT: rocdl.s.barrier.join [[NBAR]]
    // CHECK-NEXT: rocdl.s.barrier.signal.var [[NBAR]] member_cnt = 2
    // CHECK-NEXT: rocdl.s.barrier.wait id = 1
    // CHECK-NEXT: llvm.fence syncscope("agent") acquire{{$}}
    ttg.barrier gpu all
    ttg.warp_return
  } : () -> ()
  tt.return
}

}
