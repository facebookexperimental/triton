// RUN: triton-opt %s | FileCheck %s
// RUN: not triton-opt %s --nvgpu-test-ws-atomic-broadcast

// A scalar atomic in ONE partition whose result is consumed in another
// partition must reject warp specialization. Specialization clones a value's
// producer into every task that needs it, so task 0 would repeat the atomic:
// a split-K arrival counter would count twice and the last arriver would never
// see its count. The atomic is {1}; its cmpi user is {0,1}. The first RUN
// checks the module is valid IR, so the `not` reflects a reject.

// CHECK-LABEL: @reject_single_partition_atomic_used_elsewhere
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @reject_single_partition_atomic_used_elsewhere(%counter: !tt.ptr<i32>, %out: !tt.ptr<i32>, %n: i32) {
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %c3_i32 = arith.constant 3 : i32
    %true = arith.constant true
    scf.for %iv = %c0_i32 to %n step %c1_i32 : i32 {
      %old = tt.atomic_rmw add, acq_rel, gpu, %counter, %c1_i32, %true {async_task_id = array<i32: 1>} : (!tt.ptr<i32>, i32, i1) -> i32
      %last = arith.cmpi eq, %old, %c3_i32 {async_task_id = array<i32: 0, 1>} : i32
      scf.if %last {
        tt.store %out, %iv {async_task_id = array<i32: 0>} : !tt.ptr<i32>
      } {async_task_id = array<i32: 0, 1>}
    } {async_task_id = array<i32: 0, 1>}
    tt.return
  }
}
