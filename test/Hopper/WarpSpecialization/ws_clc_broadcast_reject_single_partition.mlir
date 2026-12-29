// RUN: triton-opt %s | FileCheck %s
// RUN: not triton-opt %s --nvgpu-test-ws-atomic-broadcast

// A loop-carried clc_read assigned to ONE of the while's partitions -> reject:
// every partition tests the loop condition, so code partitioning would clone the
// fetch and each partition would claim its own tile.
// CHECK-LABEL: @reject_single_partition_clc
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @reject_single_partition_clc() {
    %true = arith.constant true
    %pid = tt.get_program_id x : i32
    %r = scf.while (%v = %true, %x = %pid) : (i1, i32) -> i32 {
      scf.condition(%v) %x : i32
    } do {
    ^bb0(%x: i32):
      %tok = ttng.clc_try_cancel_async {async_task_id = array<i32: 2>} : !ttg.async.token
      %nv, %nx, %ny, %nz = ttng.clc_read %tok {async_task_id = array<i32: 2>} : !ttg.async.token -> i1, i32, i32, i32
      scf.yield %nv, %nx : i1, i32
    } attributes {async_task_id = array<i32: 0, 1, 2>}
    tt.return
  }
}
