// RUN: not triton-opt %s -split-input-file --nvgpu-test-ws-atomic-broadcast 2>&1 | FileCheck %s
// RUN: not env TRITON_USE_META_WS=1 triton-opt %s -split-input-file --nvgpu-warp-specialization 2>&1 | FileCheck %s

// An out-of-range depth fails the pass (not the graceful WS bail-out), on any
// loop that carries it.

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
    } attributes {async_task_id = array<i32: 0, 1, 2>, tt.tile_prefetch_depth = 0 : i32, tt.warp_specialize}
    tt.return
  }
}

// -----

// A static loop uplifted to scf.for keeps the attribute.
// CHECK: tt.tile_prefetch_depth must be in [1, 64], got 65
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @static_loop_depth_too_large(%n: i32) {
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    scf.for %i = %c0_i32 to %n step %c1_i32 : i32 {
    } {tt.tile_prefetch_depth = 65 : i32, tt.warp_specialize}
    tt.return
  }
}
