// RUN: env TRITON_ALLOW_NPOT=1 triton-opt %s -split-input-file -tritonamdgpu-schedule-loops=num_stages=2 -tritonamdgpu-pipeline -canonicalize | FileCheck --enable-var-scope %s
// RUN: env TRITON_ALLOW_NPOT=1 triton-opt %s -split-input-file -tritonamdgpu-schedule-loops=num_stages=2 -tritonamdgpu-pipeline=use_async_copy=1 -canonicalize | FileCheck --enable-var-scope %s --check-prefix=ASYNC

// The stream pipeliner shares the load filter, so an NPOT mixed-radix load is
// scheduled like the power-of-two control.

#p192 = #ttg.linear<{register = [[64]], lane = [[1], [2], [4], [8], [16], [32]], warp = [], block = [], inputRadices = {register = [3], lane = [2, 2, 2, 2, 2, 2], warp = [], block = []}, outDimSizes = [192]}>
module attributes {"ttg.target" = "hip:gfx950", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 64 : i32} {
  // CHECK-LABEL: @mixed_radix_load_pipelined
  // CHECK: tt.load
  // CHECK: scf.for {{.*}} iter_args
  tt.func public @mixed_radix_load_pipelined(%p: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %q: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %n: i32) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %r = tt.make_range {end = 192 : i32, start = 0 : i32} : tensor<192xi32, #p192>
    %s = tt.splat %p : !tt.ptr<f32> -> tensor<192x!tt.ptr<f32>, #p192>
    %a = tt.addptr %s, %r : tensor<192x!tt.ptr<f32>, #p192>, tensor<192xi32, #p192>
    %t = tt.splat %q : !tt.ptr<f32> -> tensor<192x!tt.ptr<f32>, #p192>
    %b = tt.addptr %t, %r : tensor<192x!tt.ptr<f32>, #p192>, tensor<192xi32, #p192>
    scf.for %i = %c0 to %n step %c1 : i32 {
      %v = tt.load %a : tensor<192x!tt.ptr<f32>, #p192>
      tt.store %b, %v : tensor<192x!tt.ptr<f32>, #p192>
    } {tt.num_stages = 2 : i32}
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [64], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.target" = "hip:gfx950", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 64 : i32} {
  // CHECK-LABEL: @pow2_load_pipelined
  // CHECK: tt.load
  // CHECK: scf.for {{.*}} iter_args
  tt.func public @pow2_load_pipelined(%p: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %q: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %n: i32) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %r = tt.make_range {end = 256 : i32, start = 0 : i32} : tensor<256xi32, #blocked>
    %s = tt.splat %p : !tt.ptr<f32> -> tensor<256x!tt.ptr<f32>, #blocked>
    %a = tt.addptr %s, %r : tensor<256x!tt.ptr<f32>, #blocked>, tensor<256xi32, #blocked>
    %t = tt.splat %q : !tt.ptr<f32> -> tensor<256x!tt.ptr<f32>, #blocked>
    %b = tt.addptr %t, %r : tensor<256x!tt.ptr<f32>, #blocked>, tensor<256xi32, #blocked>
    scf.for %i = %c0 to %n step %c1 : i32 {
      %v = tt.load %a : tensor<256x!tt.ptr<f32>, #blocked>
      tt.store %b, %v : tensor<256x!tt.ptr<f32>, #blocked>
    } {tt.num_stages = 2 : i32}
    tt.return
  }
}

// -----

// An NPOT stage in shared memory is filled by async copy. Without it the load
// stays in registers, since local_store can't take the layout.
#p192 = #ttg.linear<{register = [[64]], lane = [[1], [2], [4], [8], [16], [32]], warp = [], block = [], inputRadices = {register = [3], lane = [2, 2, 2, 2, 2, 2], warp = [], block = []}, outDimSizes = [192]}>
#s = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.target" = "hip:gfx950", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 64 : i32} {
  // CHECK-LABEL: @mixed_radix_load_lds
  // CHECK-NOT: ttg.local_store
  // CHECK: scf.for {{.*}} iter_args({{.*}}tensor<192xf32
  // CHECK-NOT: ttg.local_store
  // CHECK: tt.return
  // ASYNC-LABEL: @mixed_radix_load_lds
  // ASYNC: ttg.async_copy_global_to_local
  // ASYNC: scf.for
  // ASYNC: ttg.async_wait
  // ASYNC: ttg.async_copy_global_to_local
  // ASYNC: ttg.local_load
  tt.func public @mixed_radix_load_lds(%p: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %q: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %n: i32) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %r = tt.make_range {end = 192 : i32, start = 0 : i32} : tensor<192xi32, #p192>
    %s = tt.splat %p : !tt.ptr<f32> -> tensor<192x!tt.ptr<f32>, #p192>
    %a = tt.addptr %s, %r : tensor<192x!tt.ptr<f32>, #p192>, tensor<192xi32, #p192>
    %t = tt.splat %q : !tt.ptr<f32> -> tensor<192x!tt.ptr<f32>, #p192>
    %b = tt.addptr %t, %r : tensor<192x!tt.ptr<f32>, #p192>, tensor<192xi32, #p192>
    scf.for %i = %c0 to %n step %c1 : i32 {
      %v = tt.load %a : tensor<192x!tt.ptr<f32>, #p192>
      %m = ttg.local_alloc %v : (tensor<192xf32, #p192>) -> !ttg.memdesc<192xf32, #s, #smem>
      %w = ttg.local_load %m : !ttg.memdesc<192xf32, #s, #smem> -> tensor<192xf32, #p192>
      tt.store %b, %w : tensor<192x!tt.ptr<f32>, #p192>
    } {tt.num_stages = 2 : i32}
    tt.return
  }
}

// -----

// A mixed-radix scale layout in mma tile order cannot be divided by the pow2
// tile, so its load stays in registers instead of aborting.
#ls = #ttg.linear<{register = [[0, 1]], lane = [[1, 0], [2, 0], [4, 0], [8, 0], [16, 0], [32, 0]], warp = [[64, 0], [128, 0]], block = [], inputRadices = {register = [3], lane = [2, 2, 2, 2, 2, 2], warp = [2, 2], block = []}, outDimSizes = [256, 3]}>
#sa = #ttg.linear<{register = [[0, 1], [128, 0]], lane = [[1, 0], [2, 0], [4, 0], [8, 0], [16, 0], [0, 0]], warp = [[32, 0], [64, 0]], block = [], inputRadices = {register = [3, 2], lane = [2, 2, 2, 2, 2, 2], warp = [2, 2], block = []}, outDimSizes = [256, 3]}>
#sb = #ttg.linear<{register = [[0, 1]], lane = [[1, 0], [2, 0], [4, 0], [8, 0], [16, 0], [0, 0]], warp = [[0, 0], [0, 0]], block = [], inputRadices = {register = [3], lane = [2, 2, 2, 2, 2, 2], warp = [2, 2], block = []}, outDimSizes = [32, 3]}>
#mma = #ttg.amd_mfma<{version = 4, warpsPerCTA = [4, 1], instrShape = [32, 32, 64], isTransposed = true}>
#da = #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 16}>
#db = #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 16}>
module attributes {"ttg.target" = "hip:gfx950", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 64 : i32} {
  // CHECK-LABEL: @scaled_k96_scale_load
  // CHECK-NOT: ttg.local_alloc
  // CHECK: scf.for
  // CHECK: tt.load {{.*}} : tensor<256x3x!tt.ptr<i8>
  // ASYNC-LABEL: @scaled_k96_scale_load
  // ASYNC-NOT: ttg.local_alloc
  // ASYNC: scf.for
  // ASYNC: tt.load {{.*}} : tensor<256x3x!tt.ptr<i8>
  tt.func public @scaled_k96_scale_load(%p: !tt.ptr<i8> {tt.divisibility = 16 : i32}, %q: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %n: i32) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %a = arith.constant dense<1.000000e+00> : tensor<256x96xf8E4M3FN, #da>
    %b = arith.constant dense<1.000000e+00> : tensor<96x32xf8E4M3FN, #db>
    %bs = arith.constant dense<127> : tensor<32x3xi8, #sb>
    %acc = arith.constant dense<0.000000e+00> : tensor<256x32xf32, #mma>
    %s0 = tt.splat %p : !tt.ptr<i8> -> tensor<256x3x!tt.ptr<i8>, #ls>
    %step = arith.constant dense<768> : tensor<256x3xi32, #ls>
    %r:2 = scf.for %i = %c0 to %n step %c1 iter_args(%c = %acc, %sp = %s0) -> (tensor<256x32xf32, #mma>, tensor<256x3x!tt.ptr<i8>, #ls>) : i32 {
      %v = tt.load %sp : tensor<256x3x!tt.ptr<i8>, #ls>
      %as = ttg.convert_layout %v : tensor<256x3xi8, #ls> -> tensor<256x3xi8, #sa>
      %d = tt.dot_scaled %a scale %as, %b scale %bs, %c lhs = e4m3 rhs = e4m3 {fastMath = false} : tensor<256x96xf8E4M3FN, #da>, tensor<256x3xi8, #sa> * tensor<96x32xf8E4M3FN, #db>, tensor<32x3xi8, #sb> -> tensor<256x32xf32, #mma>
      %sn = tt.addptr %sp, %step : tensor<256x3x!tt.ptr<i8>, #ls>, tensor<256x3xi32, #ls>
      scf.yield %d, %sn : tensor<256x32xf32, #mma>, tensor<256x3x!tt.ptr<i8>, #ls>
    } {tt.num_stages = 2 : i32}
    %out = tt.splat %q : !tt.ptr<f32> -> tensor<256x32x!tt.ptr<f32>, #mma>
    tt.store %out, %r#0 : tensor<256x32x!tt.ptr<f32>, #mma>
    tt.return
  }
}

// -----

// Control: the pow2 scale load is pipelined through LDS.
#ls = #ttg.linear<{register = [[0, 1], [0, 2]], lane = [[1, 0], [2, 0], [4, 0], [8, 0], [16, 0], [32, 0]], warp = [[64, 0], [128, 0]], block = []}>
#sa = #ttg.linear<{register = [[0, 1], [0, 2], [128, 0]], lane = [[1, 0], [2, 0], [4, 0], [8, 0], [16, 0], [0, 0]], warp = [[32, 0], [64, 0]], block = []}>
#sb = #ttg.linear<{register = [[0, 1], [0, 2]], lane = [[1, 0], [2, 0], [4, 0], [8, 0], [16, 0], [0, 0]], warp = [[0, 0], [0, 0]], block = []}>
#mma = #ttg.amd_mfma<{version = 4, warpsPerCTA = [4, 1], instrShape = [32, 32, 64], isTransposed = true}>
#da = #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 16}>
#db = #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 16}>
module attributes {"ttg.target" = "hip:gfx950", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 64 : i32} {
  // CHECK-LABEL: @scaled_k128_scale_load
  // CHECK: ttg.local_alloc : () -> !ttg.memdesc<1x256x4xi8
  // ASYNC-LABEL: @scaled_k128_scale_load
  // ASYNC: ttg.local_alloc : () -> !ttg.memdesc<2x256x4xi8
  tt.func public @scaled_k128_scale_load(%p: !tt.ptr<i8> {tt.divisibility = 16 : i32}, %q: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %n: i32) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %a = arith.constant dense<1.000000e+00> : tensor<256x128xf8E4M3FN, #da>
    %b = arith.constant dense<1.000000e+00> : tensor<128x32xf8E4M3FN, #db>
    %bs = arith.constant dense<127> : tensor<32x4xi8, #sb>
    %acc = arith.constant dense<0.000000e+00> : tensor<256x32xf32, #mma>
    %s0 = tt.splat %p : !tt.ptr<i8> -> tensor<256x4x!tt.ptr<i8>, #ls>
    %step = arith.constant dense<1024> : tensor<256x4xi32, #ls>
    %r:2 = scf.for %i = %c0 to %n step %c1 iter_args(%c = %acc, %sp = %s0) -> (tensor<256x32xf32, #mma>, tensor<256x4x!tt.ptr<i8>, #ls>) : i32 {
      %v = tt.load %sp : tensor<256x4x!tt.ptr<i8>, #ls>
      %as = ttg.convert_layout %v : tensor<256x4xi8, #ls> -> tensor<256x4xi8, #sa>
      %d = tt.dot_scaled %a scale %as, %b scale %bs, %c lhs = e4m3 rhs = e4m3 {fastMath = false} : tensor<256x128xf8E4M3FN, #da>, tensor<256x4xi8, #sa> * tensor<128x32xf8E4M3FN, #db>, tensor<32x4xi8, #sb> -> tensor<256x32xf32, #mma>
      %sn = tt.addptr %sp, %step : tensor<256x4x!tt.ptr<i8>, #ls>, tensor<256x4xi32, #ls>
      scf.yield %d, %sn : tensor<256x32xf32, #mma>, tensor<256x4x!tt.ptr<i8>, #ls>
    } {tt.num_stages = 2 : i32}
    %out = tt.splat %q : !tt.ptr<f32> -> tensor<256x32x!tt.ptr<f32>, #mma>
    tt.store %out, %r#0 : tensor<256x32x!tt.ptr<f32>, #mma>
    tt.return
  }
}
