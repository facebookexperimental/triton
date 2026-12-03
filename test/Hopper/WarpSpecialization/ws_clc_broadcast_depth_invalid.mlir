// RUN: not triton-opt %s --nvgpu-test-ws-atomic-broadcast 2>&1 | FileCheck %s

// CHECK: tt.tile_prefetch_depth must be in [1, 64], got 0
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @clc_loop_depth_zero() {
    %true = arith.constant true
    %pid = tt.get_program_id x {async_task_id = array<i32: 0, 1, 2>} : i32
    %r:2 = scf.while (%v = %true, %t = %pid) : (i1, i32) -> (i1, i32) {
      scf.condition(%v) {async_task_id = array<i32: 0, 1, 2>} %v, %t : i1, i32
    } do {
    ^bb0(%v: i1, %t: i32):
      %tok = ttng.clc_try_cancel_async {async_task_id = array<i32: 0, 1, 2>} : !ttg.async.token
      %valid, %x, %y, %z = ttng.clc_read %tok {async_task_id = array<i32: 0, 1, 2>} : !ttg.async.token -> i1, i32, i32, i32
      scf.yield {async_task_id = array<i32: 0, 1, 2>} %valid, %x : i1, i32
    } attributes {async_task_id = array<i32: 0, 1, 2>, tt.tile_prefetch_depth = 0 : i32}
    tt.return
  }
}
