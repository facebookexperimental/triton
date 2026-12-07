// RUN: env TRITON_ALLOW_NPOT=1 triton-opt %s -split-input-file \
// RUN:   --tritongpu-assign-latencies=num-stages=2 --tritongpu-schedule-loops \
// RUN:   --tritongpu-pipeline=num-stages=2 | FileCheck %s

// The K tile reaches the dot through a convert to an NPOT layout whose radix-5
// digit only repeats an MMA microtile. The MMA-swizzle check peels that
// digit before divideLeft, so the load is pipelined with the usual swizzle.
// CHECK: #[[$NPOT:shared[0-9]*]] = #ttg.swizzled_shared<{vec = 8, perPhase = 1, maxPhase = 8, order = [1, 0]}>
// CHECK-LABEL: @npot_k_load
// CHECK: ttg.local_alloc : () -> !ttg.memdesc<1x64x160xf16, #[[$NPOT]], #smem, mutable>

#l1 = #ttg.linear<{register = [[0, 1], [0, 2], [0, 4], [32, 0], [0, 32]], lane = [[0, 8], [0, 16], [1, 0], [2, 0], [4, 0]], warp = [[8, 0], [16, 0]], block = [], inputRadices = {register = [2, 2, 2, 2, 5], lane = [2, 2, 2, 2, 2], warp = [2, 2], block = []}, outDimSizes = [64, 160]}>
#l2 = #ttg.linear<{register = [[0, 1], [0, 8], [0, 16], [0, 32], [32, 0]], lane = [[0, 2], [0, 4], [1, 0], [2, 0], [4, 0]], warp = [[8, 0], [16, 0]], block = [], inputRadices = {register = [2, 2, 2, 5, 2], lane = [2, 2, 2, 2, 2], warp = [2, 2], block = []}, outDimSizes = [64, 160]}>
#mma = #ttg.nvidia_mma<{versionMajor = 2, versionMinor = 0, warpsPerCTA = [1, 4], instrShape = [16, 8]}>
#a = #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>
#b = #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:80", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @npot_k_load(%k_ptr: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %n: i32) -> tensor<128x64xf32, #mma> {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %q = arith.constant dense<1.000000e+00> : tensor<128x160xf16, #a>
    %acc0 = arith.constant dense<0.000000e+00> : tensor<128x64xf32, #mma>
    %step = arith.constant dense<10240> : tensor<64x160xi32, #l1>
    %cols = tt.make_range {end = 160 : i32, start = 0 : i32} : tensor<160xi32, #ttg.slice<{dim = 0, parent = #l1}>>
    %row = tt.expand_dims %cols {axis = 0 : i32} : tensor<160xi32, #ttg.slice<{dim = 0, parent = #l1}>> -> tensor<1x160xi32, #l1>
    %offs = tt.broadcast %row : tensor<1x160xi32, #l1> -> tensor<64x160xi32, #l1>
    %base = tt.splat %k_ptr : !tt.ptr<f16> -> tensor<64x160x!tt.ptr<f16>, #l1>
    %p0 = tt.addptr %base, %offs : tensor<64x160x!tt.ptr<f16>, #l1>, tensor<64x160xi32, #l1>
    %r:2 = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %acc0, %p = %p0) -> (tensor<128x64xf32, #mma>, tensor<64x160x!tt.ptr<f16>, #l1>) : i32 {
      %k = tt.load %p : tensor<64x160x!tt.ptr<f16>, #l1>
      %kc = ttg.convert_layout %k : tensor<64x160xf16, #l1> -> tensor<64x160xf16, #l2>
      %kt = tt.trans %kc {order = array<i32: 1, 0>} : tensor<64x160xf16, #l2> -> tensor<160x64xf16, #b>
      %d = tt.dot %q, %kt, %acc : tensor<128x160xf16, #a> * tensor<160x64xf16, #b> -> tensor<128x64xf32, #mma>
      %pn = tt.addptr %p, %step : tensor<64x160x!tt.ptr<f16>, #l1>, tensor<64x160xi32, #l1>
      scf.yield %d, %pn : tensor<128x64xf32, #mma>, tensor<64x160x!tt.ptr<f16>, #l1>
    }
    tt.return %r#0 : tensor<128x64xf32, #mma>
  }
}

// -----

// Control: the same loop at head dim 128.
// CHECK: #[[$POW2:shared[0-9]*]] = #ttg.swizzled_shared<{vec = 8, perPhase = 1, maxPhase = 8, order = [1, 0]}>
// CHECK-LABEL: @pow2_k_load
// CHECK: ttg.local_alloc : () -> !ttg.memdesc<1x64x128xf16, #[[$POW2]], #smem, mutable>

#l1 = #ttg.linear<{register = [[0, 1], [0, 2], [0, 4], [32, 0], [0, 32], [0, 64]], lane = [[0, 8], [0, 16], [1, 0], [2, 0], [4, 0]], warp = [[8, 0], [16, 0]], block = []}>
#l2 = #ttg.linear<{register = [[0, 1], [0, 8], [0, 16], [0, 32], [0, 64], [32, 0]], lane = [[0, 2], [0, 4], [1, 0], [2, 0], [4, 0]], warp = [[8, 0], [16, 0]], block = []}>
#mma = #ttg.nvidia_mma<{versionMajor = 2, versionMinor = 0, warpsPerCTA = [1, 4], instrShape = [16, 8]}>
#a = #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>
#b = #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:80", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @pow2_k_load(%k_ptr: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %n: i32) -> tensor<128x64xf32, #mma> {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %q = arith.constant dense<1.000000e+00> : tensor<128x128xf16, #a>
    %acc0 = arith.constant dense<0.000000e+00> : tensor<128x64xf32, #mma>
    %step = arith.constant dense<8192> : tensor<64x128xi32, #l1>
    %cols = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32, #ttg.slice<{dim = 0, parent = #l1}>>
    %row = tt.expand_dims %cols {axis = 0 : i32} : tensor<128xi32, #ttg.slice<{dim = 0, parent = #l1}>> -> tensor<1x128xi32, #l1>
    %offs = tt.broadcast %row : tensor<1x128xi32, #l1> -> tensor<64x128xi32, #l1>
    %base = tt.splat %k_ptr : !tt.ptr<f16> -> tensor<64x128x!tt.ptr<f16>, #l1>
    %p0 = tt.addptr %base, %offs : tensor<64x128x!tt.ptr<f16>, #l1>, tensor<64x128xi32, #l1>
    %r:2 = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %acc0, %p = %p0) -> (tensor<128x64xf32, #mma>, tensor<64x128x!tt.ptr<f16>, #l1>) : i32 {
      %k = tt.load %p : tensor<64x128x!tt.ptr<f16>, #l1>
      %kc = ttg.convert_layout %k : tensor<64x128xf16, #l1> -> tensor<64x128xf16, #l2>
      %kt = tt.trans %kc {order = array<i32: 1, 0>} : tensor<64x128xf16, #l2> -> tensor<128x64xf16, #b>
      %d = tt.dot %q, %kt, %acc : tensor<128x128xf16, #a> * tensor<128x64xf16, #b> -> tensor<128x64xf32, #mma>
      %pn = tt.addptr %p, %step : tensor<64x128x!tt.ptr<f16>, #l1>, tensor<64x128xi32, #l1>
      scf.yield %d, %pn : tensor<128x64xf32, #mma>, tensor<64x128x!tt.ptr<f16>, #l1>
    }
    tt.return %r#0 : tensor<128x64xf32, #mma>
  }
}
