// RUN: triton-opt %s -tritongpu-pipeline | FileCheck %s

// A one-stage schedule (the upstream warp specialization path expands these)
// whose loop yields a value defined outside the loop has no version 1 to map.

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @one_stage_outside_yield
  // CHECK: %[[R:.*]] = scf.for {{.*}} iter_args(%{{.*}} = %false) -> (i1)
  // CHECK:   tt.store
  // CHECK:   scf.yield %true
  // CHECK: tt.return %[[R]]
  tt.func @one_stage_outside_yield(%p: !tt.ptr<i32>, %n: i32) -> i1 {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %false = arith.constant false
    %true = arith.constant true
    %r = scf.for %iv = %c0 to %n step %c1 iter_args(%flag = %false) -> (i1) : i32 {
      %x = arith.select %flag, %iv, %c0 {loop.cluster = 0 : i32, loop.stage = 0 : i32} : i32
      tt.store %p, %x {loop.cluster = 0 : i32, loop.stage = 0 : i32} : !tt.ptr<i32>
      scf.yield %true : i1
    } {tt.num_stages = 1 : i32, tt.scheduled_max_stage = 0 : i32}
    tt.return %r : i1
  }
}
