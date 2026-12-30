// RUN: env TRITON_USE_META_WS=1 triton-opt %s -split-input-file -allow-unregistered-dialect -triton-nvidia-gpu-clc-hoist | FileCheck %s
// release/3.8.x: without Meta autoWS the claim always stays at the tile top.
// RUN: triton-opt %s -split-input-file -allow-unregistered-dialect -triton-nvidia-gpu-clc-hoist | FileCheck %s --check-prefix=ALWAYS
// RUN: env TRITON_USE_META_WS=1 TRITON_CLC_LATE_ISSUE_MIN_K_STEPS=0 triton-opt %s -split-input-file -allow-unregistered-dialect -triton-nvidia-gpu-clc-hoist | FileCheck %s --check-prefix=ALWAYS

// The CLC claim moves to the top of the persistent loop body, so its round trip
// overlaps the tile, unless the loop is warp-specialized and the tile's K loop
// is long: a claim fails while a higher-priority kernel is pending, and one made
// at the top of a long tile holds the SM for a whole tile before it is
// released. Then the claim moves to just after the K loop, ahead of the
// epilogue.

// CHECK-LABEL: @short_k_loop
// CHECK:       } do {
// CHECK-NEXT:  ^bb0
// CHECK-NEXT:    ttng.clc_try_cancel_async
// CHECK:         scf.for
// ALWAYS-LABEL: @short_k_loop
// ALWAYS:       } do {
// ALWAYS-NEXT:  ^bb0
// ALWAYS-NEXT:    ttng.clc_try_cancel_async
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @short_k_loop(%ub: i32, %a: tensor<16x16xf16>, %b: tensor<16x16xf16>) {
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %c127_i32 = arith.constant 127 : i32
    %zero = arith.constant dense<0.0> : tensor<16x16xf32>
    %r:2 = scf.while (%i = %c0_i32, %v = %c1_i32) : (i32, i32) -> (i32, i32) {
      %cond = arith.cmpi slt, %i, %ub : i32
      scf.condition(%cond) %i, %v : i32, i32
    } do {
    ^bb0(%i: i32, %v: i32):
      %acc = scf.for %k = %c0_i32 to %c127_i32 step %c1_i32 iter_args(%c = %zero) -> (tensor<16x16xf32>) : i32 {
        %d = tt.dot %a, %b, %c : tensor<16x16xf16> * tensor<16x16xf16> -> tensor<16x16xf32>
        scf.yield %d : tensor<16x16xf32>
      }
      "test.epilogue"(%acc) : (tensor<16x16xf32>) -> ()
      %tok = ttng.clc_try_cancel_async : !ttg.async.token
      %valid, %x, %y, %z = ttng.clc_read %tok : !ttg.async.token -> i1, i32, i32, i32
      %next = arith.addi %i, %c1_i32 : i32
      scf.yield %next, %x : i32, i32
    } attributes {tt.warp_specialize}
    tt.return
  }
}

// -----

// A K loop of 128 or more steps gets the claim right after it, before the
// epilogue.
// CHECK-LABEL: @long_k_loop
// CHECK:       } do {
// CHECK-NEXT:  ^bb0
// CHECK-NEXT:    scf.for
// CHECK:           tt.dot
// CHECK:         }
// CHECK-NEXT:    ttng.clc_try_cancel_async
// CHECK-NEXT:    "test.epilogue"
// ALWAYS-LABEL: @long_k_loop
// ALWAYS:       } do {
// ALWAYS-NEXT:  ^bb0
// ALWAYS-NEXT:    ttng.clc_try_cancel_async
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @long_k_loop(%ub: i32, %a: tensor<16x16xf16>, %b: tensor<16x16xf16>) {
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %c128_i32 = arith.constant 128 : i32
    %zero = arith.constant dense<0.0> : tensor<16x16xf32>
    %r:2 = scf.while (%i = %c0_i32, %v = %c1_i32) : (i32, i32) -> (i32, i32) {
      %cond = arith.cmpi slt, %i, %ub : i32
      scf.condition(%cond) %i, %v : i32, i32
    } do {
    ^bb0(%i: i32, %v: i32):
      %acc = scf.for %k = %c0_i32 to %c128_i32 step %c1_i32 iter_args(%c = %zero) -> (tensor<16x16xf32>) : i32 {
        %d = tt.dot %a, %b, %c : tensor<16x16xf16> * tensor<16x16xf16> -> tensor<16x16xf32>
        scf.yield %d : tensor<16x16xf32>
      }
      "test.epilogue"(%acc) : (tensor<16x16xf32>) -> ()
      %tok = ttng.clc_try_cancel_async : !ttg.async.token
      %valid, %x, %y, %z = ttng.clc_read %tok : !ttg.async.token -> i1, i32, i32, i32
      %next = arith.addi %i, %c1_i32 : i32
      scf.yield %next, %x : i32, i32
    } attributes {tt.warp_specialize}
    tt.return
  }
}

// -----

// A long loop without an MMA is not a K loop.
// CHECK-LABEL: @long_loop_without_mma
// CHECK:       } do {
// CHECK-NEXT:  ^bb0
// CHECK-NEXT:    ttng.clc_try_cancel_async
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @long_loop_without_mma(%ub: i32) {
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %c64_i32 = arith.constant 128 : i32
    %r:2 = scf.while (%i = %c0_i32, %v = %c1_i32) : (i32, i32) -> (i32, i32) {
      %cond = arith.cmpi slt, %i, %ub : i32
      scf.condition(%cond) %i, %v : i32, i32
    } do {
    ^bb0(%i: i32, %v: i32):
      %s = scf.for %k = %c0_i32 to %c64_i32 step %c1_i32 iter_args(%a = %v) -> (i32) : i32 {
        %t = arith.addi %a, %k : i32
        scf.yield %t : i32
      }
      %tok = ttng.clc_try_cancel_async : !ttg.async.token
      %valid, %x, %y, %z = ttng.clc_read %tok : !ttg.async.token -> i1, i32, i32, i32
      %next = arith.addi %i, %s : i32
      scf.yield %next, %x : i32, i32
    } attributes {tt.warp_specialize}
    tt.return
  }
}

// -----

// A K loop with a runtime trip count is not known to be long.
// CHECK-LABEL: @dynamic_k_loop
// CHECK:       } do {
// CHECK-NEXT:  ^bb0
// CHECK-NEXT:    ttng.clc_try_cancel_async
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @dynamic_k_loop(%ub: i32, %k_tiles: i32, %a: tensor<16x16xf16>, %b: tensor<16x16xf16>) {
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %zero = arith.constant dense<0.0> : tensor<16x16xf32>
    %r:2 = scf.while (%i = %c0_i32, %v = %c1_i32) : (i32, i32) -> (i32, i32) {
      %cond = arith.cmpi slt, %i, %ub : i32
      scf.condition(%cond) %i, %v : i32, i32
    } do {
    ^bb0(%i: i32, %v: i32):
      %acc = scf.for %k = %c0_i32 to %k_tiles step %c1_i32 iter_args(%c = %zero) -> (tensor<16x16xf32>) : i32 {
        %d = tt.dot %a, %b, %c : tensor<16x16xf16> * tensor<16x16xf16> -> tensor<16x16xf32>
        scf.yield %d : tensor<16x16xf32>
      }
      "test.epilogue"(%acc) : (tensor<16x16xf32>) -> ()
      %tok = ttng.clc_try_cancel_async : !ttg.async.token
      %valid, %x, %y, %z = ttng.clc_read %tok : !ttg.async.token -> i1, i32, i32, i32
      %next = arith.addi %i, %c1_i32 : i32
      scf.yield %next, %x : i32, i32
    } attributes {tt.warp_specialize}
    tt.return
  }
}

// -----

// 0 to 256 step 2 runs 128 times: late.
// CHECK-LABEL: @stepped_k_loop
// CHECK:       } do {
// CHECK-NEXT:  ^bb0
// CHECK-NEXT:    scf.for
// CHECK:           tt.dot
// CHECK:         }
// CHECK-NEXT:    ttng.clc_try_cancel_async
// CHECK-NEXT:    "test.epilogue"
// ALWAYS-LABEL: @stepped_k_loop
// ALWAYS:       } do {
// ALWAYS-NEXT:  ^bb0
// ALWAYS-NEXT:    ttng.clc_try_cancel_async
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @stepped_k_loop(%ub: i32, %a: tensor<16x16xf16>, %b: tensor<16x16xf16>) {
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %lb = arith.constant 0 : i32
    %kub = arith.constant 256 : i32
    %kstep = arith.constant 2 : i32
    %zero = arith.constant dense<0.0> : tensor<16x16xf32>
    %r:2 = scf.while (%i = %c0_i32, %v = %c1_i32) : (i32, i32) -> (i32, i32) {
      %cond = arith.cmpi slt, %i, %ub : i32
      scf.condition(%cond) %i, %v : i32, i32
    } do {
    ^bb0(%i: i32, %v: i32):
      %acc = scf.for %k = %lb to %kub step %kstep iter_args(%c = %zero) -> (tensor<16x16xf32>) : i32 {
        %d = tt.dot %a, %b, %c : tensor<16x16xf16> * tensor<16x16xf16> -> tensor<16x16xf32>
        scf.yield %d : tensor<16x16xf32>
      }
      "test.epilogue"(%acc) : (tensor<16x16xf32>) -> ()
      %tok = ttng.clc_try_cancel_async : !ttg.async.token
      %valid, %x, %y, %z = ttng.clc_read %tok : !ttg.async.token -> i1, i32, i32, i32
      %next = arith.addi %i, %c1_i32 : i32
      scf.yield %next, %x : i32, i32
    } attributes {tt.warp_specialize}
    tt.return
  }
}

// -----

// 0 to 254 step 2 runs 127 times: top.
// CHECK-LABEL: @stepped_k_loop_short
// CHECK:       } do {
// CHECK-NEXT:  ^bb0
// CHECK-NEXT:    ttng.clc_try_cancel_async
// ALWAYS-LABEL: @stepped_k_loop_short
// ALWAYS:       } do {
// ALWAYS-NEXT:  ^bb0
// ALWAYS-NEXT:    ttng.clc_try_cancel_async
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @stepped_k_loop_short(%ub: i32, %a: tensor<16x16xf16>, %b: tensor<16x16xf16>) {
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %lb = arith.constant 0 : i32
    %kub = arith.constant 254 : i32
    %kstep = arith.constant 2 : i32
    %zero = arith.constant dense<0.0> : tensor<16x16xf32>
    %r:2 = scf.while (%i = %c0_i32, %v = %c1_i32) : (i32, i32) -> (i32, i32) {
      %cond = arith.cmpi slt, %i, %ub : i32
      scf.condition(%cond) %i, %v : i32, i32
    } do {
    ^bb0(%i: i32, %v: i32):
      %acc = scf.for %k = %lb to %kub step %kstep iter_args(%c = %zero) -> (tensor<16x16xf32>) : i32 {
        %d = tt.dot %a, %b, %c : tensor<16x16xf16> * tensor<16x16xf16> -> tensor<16x16xf32>
        scf.yield %d : tensor<16x16xf32>
      }
      "test.epilogue"(%acc) : (tensor<16x16xf32>) -> ()
      %tok = ttng.clc_try_cancel_async : !ttg.async.token
      %valid, %x, %y, %z = ttng.clc_read %tok : !ttg.async.token -> i1, i32, i32, i32
      %next = arith.addi %i, %c1_i32 : i32
      scf.yield %next, %x : i32, i32
    } attributes {tt.warp_specialize}
    tt.return
  }
}

// -----

// Without warp specialization nothing hides the round trip: top.
// CHECK-LABEL: @long_k_loop_not_ws
// CHECK:       } do {
// CHECK-NEXT:  ^bb0
// CHECK-NEXT:    ttng.clc_try_cancel_async
// ALWAYS-LABEL: @long_k_loop_not_ws
// ALWAYS:       } do {
// ALWAYS-NEXT:  ^bb0
// ALWAYS-NEXT:    ttng.clc_try_cancel_async
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @long_k_loop_not_ws(%ub: i32, %a: tensor<16x16xf16>, %b: tensor<16x16xf16>) {
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %lb = arith.constant 0 : i32
    %kub = arith.constant 128 : i32
    %kstep = arith.constant 1 : i32
    %zero = arith.constant dense<0.0> : tensor<16x16xf32>
    %r:2 = scf.while (%i = %c0_i32, %v = %c1_i32) : (i32, i32) -> (i32, i32) {
      %cond = arith.cmpi slt, %i, %ub : i32
      scf.condition(%cond) %i, %v : i32, i32
    } do {
    ^bb0(%i: i32, %v: i32):
      %acc = scf.for %k = %lb to %kub step %kstep iter_args(%c = %zero) -> (tensor<16x16xf32>) : i32 {
        %d = tt.dot %a, %b, %c : tensor<16x16xf16> * tensor<16x16xf16> -> tensor<16x16xf32>
        scf.yield %d : tensor<16x16xf32>
      }
      "test.epilogue"(%acc) : (tensor<16x16xf32>) -> ()
      %tok = ttng.clc_try_cancel_async : !ttg.async.token
      %valid, %x, %y, %z = ttng.clc_read %tok : !ttg.async.token -> i1, i32, i32, i32
      %next = arith.addi %i, %c1_i32 : i32
      scf.yield %next, %x : i32, i32
    }
    tt.return
  }
}

// -----

// A long MMA-free loop after the K loop (a subtiled epilogue) is skipped: the
// claim goes right after the K loop.
// CHECK-LABEL: @k_loop_then_epilogue_loop
// CHECK:       } do {
// CHECK-NEXT:  ^bb0
// CHECK-NEXT:    scf.for
// CHECK:           tt.dot
// CHECK:         }
// CHECK-NEXT:    ttng.clc_try_cancel_async
// CHECK-NEXT:    scf.for
// ALWAYS-LABEL: @k_loop_then_epilogue_loop
// ALWAYS:       } do {
// ALWAYS-NEXT:  ^bb0
// ALWAYS-NEXT:    ttng.clc_try_cancel_async
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @k_loop_then_epilogue_loop(%ub: i32, %a: tensor<16x16xf16>, %b: tensor<16x16xf16>) {
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %c128_i32 = arith.constant 128 : i32
    %c64_i32 = arith.constant 64 : i32
    %zero = arith.constant dense<0.0> : tensor<16x16xf32>
    %r:2 = scf.while (%i = %c0_i32, %v = %c1_i32) : (i32, i32) -> (i32, i32) {
      %cond = arith.cmpi slt, %i, %ub : i32
      scf.condition(%cond) %i, %v : i32, i32
    } do {
    ^bb0(%i: i32, %v: i32):
      %acc = scf.for %k = %c0_i32 to %c128_i32 step %c1_i32 iter_args(%c = %zero) -> (tensor<16x16xf32>) : i32 {
        %d = tt.dot %a, %b, %c : tensor<16x16xf16> * tensor<16x16xf16> -> tensor<16x16xf32>
        scf.yield %d : tensor<16x16xf32>
      }
      scf.for %j = %c0_i32 to %c64_i32 step %c1_i32 : i32 {
        "test.epilogue"(%acc, %j) : (tensor<16x16xf32>, i32) -> ()
      }
      %tok = ttng.clc_try_cancel_async : !ttg.async.token
      %valid, %x, %y, %z = ttng.clc_read %tok : !ttg.async.token -> i1, i32, i32, i32
      %next = arith.addi %i, %c1_i32 : i32
      scf.yield %next, %x : i32, i32
    } attributes {tt.warp_specialize}
    tt.return
  }
}

// -----

// A K loop nested under scf.if is not in the issue's block: top.
// CHECK-LABEL: @k_loop_under_if
// CHECK:       } do {
// CHECK-NEXT:  ^bb0
// CHECK-NEXT:    ttng.clc_try_cancel_async
// CHECK-NEXT:    scf.if
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @k_loop_under_if(%ub: i32, %p: i1, %a: tensor<16x16xf16>, %b: tensor<16x16xf16>) {
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %c64_i32 = arith.constant 128 : i32
    %zero = arith.constant dense<0.0> : tensor<16x16xf32>
    %r:2 = scf.while (%i = %c0_i32, %v = %c1_i32) : (i32, i32) -> (i32, i32) {
      %cond = arith.cmpi slt, %i, %ub : i32
      scf.condition(%cond) %i, %v : i32, i32
    } do {
    ^bb0(%i: i32, %v: i32):
      scf.if %p {
        %acc = scf.for %k = %c0_i32 to %c64_i32 step %c1_i32 iter_args(%c = %zero) -> (tensor<16x16xf32>) : i32 {
          %d = tt.dot %a, %b, %c : tensor<16x16xf16> * tensor<16x16xf16> -> tensor<16x16xf32>
          scf.yield %d : tensor<16x16xf32>
        }
        "test.epilogue"(%acc) : (tensor<16x16xf32>) -> ()
      }
      %tok = ttng.clc_try_cancel_async : !ttg.async.token
      %valid, %x, %y, %z = ttng.clc_read %tok : !ttg.async.token -> i1, i32, i32, i32
      %next = arith.addi %i, %c1_i32 : i32
      scf.yield %next, %x : i32, i32
    } attributes {tt.warp_specialize}
    tt.return
  }
}

// -----

// Two MMAs per iteration (an FA-style KV loop) is not a GEMM K loop: top.
// CHECK-LABEL: @two_mma_loop
// CHECK:       } do {
// CHECK-NEXT:  ^bb0
// CHECK-NEXT:    ttng.clc_try_cancel_async
// CHECK-NEXT:    scf.for
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @two_mma_loop(%ub: i32, %a: tensor<16x16xf16>, %b: tensor<16x16xf16>) {
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %c64_i32 = arith.constant 128 : i32
    %zero = arith.constant dense<0.0> : tensor<16x16xf32>
    %r:2 = scf.while (%i = %c0_i32, %v = %c1_i32) : (i32, i32) -> (i32, i32) {
      %cond = arith.cmpi slt, %i, %ub : i32
      scf.condition(%cond) %i, %v : i32, i32
    } do {
    ^bb0(%i: i32, %v: i32):
      %acc = scf.for %k = %c0_i32 to %c64_i32 step %c1_i32 iter_args(%c = %zero) -> (tensor<16x16xf32>) : i32 {
        %s = tt.dot %a, %b, %zero : tensor<16x16xf16> * tensor<16x16xf16> -> tensor<16x16xf32>
        %sp = arith.truncf %s : tensor<16x16xf32> to tensor<16x16xf16>
        %o = tt.dot %sp, %b, %c : tensor<16x16xf16> * tensor<16x16xf16> -> tensor<16x16xf32>
        scf.yield %o : tensor<16x16xf32>
      }
      "test.epilogue"(%acc) : (tensor<16x16xf32>) -> ()
      %tok = ttng.clc_try_cancel_async : !ttg.async.token
      %valid, %x, %y, %z = ttng.clc_read %tok : !ttg.async.token -> i1, i32, i32, i32
      %next = arith.addi %i, %c1_i32 : i32
      scf.yield %next, %x : i32, i32
    } attributes {tt.warp_specialize}
    tt.return
  }
}
