// RUN: triton-opt %s -tritongpu-pipeline -canonicalize | FileCheck %s

#blocked = #ttg.blocked<{sizePerThread = [1, 64], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [0, 1]}>
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#barrier = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 128, colStride = 1>
#tmem64 = #ttng.tensor_memory_encoding<blockM = 128, blockN = 64, colStride = 1>
!a = !ttg.memdesc<128x128xf16, #tmem, #ttng.tensor_memory>
!wide = !ttg.memdesc<128x256xf16, #tmem, #ttng.tensor_memory>
!slice = !ttg.memdesc<128x128xf16, #tmem, #ttng.tensor_memory, 128x256>
!b0 = !ttg.memdesc<128x64xf16, #shared, #ttg.shared_memory>
!b1 = !ttg.memdesc<128x128xf16, #shared, #ttg.shared_memory>
!bar = !ttg.memdesc<1xi64, #barrier, #ttg.shared_memory, mutable>
!d0 = !ttg.memdesc<128x64xf32, #tmem64, #ttng.tensor_memory, mutable>
!d1 = !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @shared_tmem_a
  // CHECK: scf.for
  // CHECK-NOT: ttng.tmem_store
  // CHECK: ttng.wait_barrier {{.*}} deps %[[A:[^,]+]], {{.*}}!ttg.memdesc<128x64xf16,
  // CHECK-NOT: ttng.tmem_store
  // CHECK: ttng.wait_barrier {{.*}} deps %[[A]], {{.*}}!ttg.memdesc<128x128xf16, {{[^>]+}}>, !ttg.memdesc<128x128xf16,
  // CHECK: ttng.tmem_store %{{[^,]+}}, %[[A]],
  // CHECK: ttng.tc_gen5_mma %[[A]], {{.*}}!ttg.memdesc<128x64xf32,
  // CHECK: ttng.tc_gen5_mma %[[A]], {{.*}}!ttg.memdesc<128x128xf32,
  // CHECK: scf.yield
  tt.func @shared_tmem_a(%a: tensor<128x128xf16, #blocked>, %b0: !b0, %b1: !b1, %lb: i32, %ub: i32, %step: i32) {
    %true = arith.constant true
    %false = arith.constant false
    %acc0 = ttng.tmem_alloc : () -> !d0
    %acc1 = ttng.tmem_alloc : () -> !d1
    scf.for %iv = %lb to %ub step %step : i32 {
      %step_value = arith.sitofp %iv {loop.cluster = 0 : i32, loop.stage = 2 : i32} : i32 to f16
      %offset = tt.splat %step_value {loop.cluster = 0 : i32, loop.stage = 2 : i32} : f16 -> tensor<128x128xf16, #blocked>
      %input = arith.addf %a, %offset {loop.cluster = 0 : i32, loop.stage = 2 : i32} : tensor<128x128xf16, #blocked>
      %tile = ttng.tmem_alloc %input {loop.cluster = 0 : i32, loop.stage = 2 : i32} : (tensor<128x128xf16, #blocked>) -> !a
      ttng.tc_gen5_mma %tile, %b0, %acc0, %false, %true {loop.cluster = 0 : i32, loop.stage = 2 : i32, tt.self_latency = 1 : i32} : !a, !b0, !d0
      ttng.tc_gen5_mma %tile, %b1, %acc1, %false, %true {loop.cluster = 0 : i32, loop.stage = 2 : i32, tt.self_latency = 1 : i32} : !a, !b1, !d1
    } {tt.scheduled_max_stage = 2 : i32}
    tt.return
  }

  // CHECK-LABEL: @nested_reader
  // CHECK: ttng.init_barrier %[[DRAIN:[^,]+]], 1
  // CHECK: scf.for
  // CHECK-NOT: ttng.tmem_store
  // CHECK: ttng.wait_barrier {{.*}} deps %[[NESTED_A:[^,]+]],
  // CHECK-NOT: ttng.wait_barrier
  // CHECK: ttng.tmem_store %{{[^,]+}}, %[[NESTED_A]],
  // CHECK: ttng.wait_barrier %[[DRAIN]],
  // CHECK: scf.if
  // CHECK-NEXT: ttng.tc_gen5_mma
  // CHECK: scf.yield
  tt.func @nested_reader(%a: tensor<128x128xf16, #blocked>, %b0: !b0, %b1: !b1, %other: !d1, %cond: i1, %lb: i32, %ub: i32, %step: i32) {
    %true = arith.constant true
    %false = arith.constant false
    %acc0 = ttng.tmem_alloc : () -> !d0
    %acc1 = ttng.tmem_alloc : () -> !d1
    %zero = arith.constant 0 : i32
    %one = arith.constant 1 : i32
    %drain = ttg.local_alloc : () -> !bar
    ttng.init_barrier %drain, 1 : !bar
    scf.for %iv = %lb to %ub step %step iter_args(%phase = %zero) -> (i32) : i32 {
      %tile = ttng.tmem_alloc %a {loop.cluster = 0 : i32, loop.stage = 2 : i32} : (tensor<128x128xf16, #blocked>) -> !a
      ttng.tc_gen5_mma %tile, %b0, %acc0, %false, %true {loop.cluster = 0 : i32, loop.stage = 2 : i32, tt.self_latency = 1 : i32} : !a, !b0, !d0
      ttng.tc_gen5_mma %tile, %b1, %acc1, %false, %true, %drain[%true] {is_async, loop.cluster = 0 : i32, loop.stage = 2 : i32, tt.self_latency = 1 : i32} : !a, !b1, !d1, !bar
      // Drain the second MMA in the same iteration regardless of wait placement.
      ttng.wait_barrier %drain, %phase {loop.cluster = 0 : i32, loop.stage = 2 : i32} : !bar
      scf.if %cond {
        ttng.tc_gen5_mma %tile, %b1, %other, %false, %true : !a, !b1, !d1
      } {loop.cluster = 0 : i32, loop.stage = 2 : i32}
      %next = arith.xori %phase, %one {loop.cluster = 0 : i32, loop.stage = 2 : i32} : i32
      scf.yield %next : i32
    } {tt.scheduled_max_stage = 2 : i32}
    ttng.inval_barrier %drain : !bar
    tt.return
  }

  // CHECK-LABEL: @view_readers
  // CHECK: scf.for
  // CHECK-NOT: ttng.tmem_store
  // CHECK: %[[TILE:[^ ]+]] = ttng.tmem_alloc %{{[^ ]+}}{{.*}}128x256xf16
  // CHECK: ttng.tmem_subslice %[[TILE]]
  // CHECK: ttng.tmem_subslice %[[TILE]]
  // CHECK-NOT: ttng.tmem_store
  // CHECK: scf.yield
  tt.func @view_readers(%a: tensor<128x256xf16, #blocked>, %b0: !b0, %b1: !b1, %lb: i32, %ub: i32, %step: i32) {
    %true = arith.constant true
    %false = arith.constant false
    %acc0 = ttng.tmem_alloc : () -> !d0
    %acc1 = ttng.tmem_alloc : () -> !d1
    scf.for %iv = %lb to %ub step %step : i32 {
      %tile = ttng.tmem_alloc %a {loop.cluster = 0 : i32, loop.stage = 2 : i32} : (tensor<128x256xf16, #blocked>) -> !wide
      %left = ttng.tmem_subslice %tile {offset = 0 : i32, loop.cluster = 0 : i32, loop.stage = 2 : i32} : !wide -> !slice
      %right = ttng.tmem_subslice %tile {offset = 128 : i32, loop.cluster = 0 : i32, loop.stage = 2 : i32} : !wide -> !slice
      ttng.tc_gen5_mma %left, %b0, %acc0, %false, %true {loop.cluster = 0 : i32, loop.stage = 2 : i32, tt.self_latency = 1 : i32} : !slice, !b0, !d0
      ttng.tc_gen5_mma %right, %b1, %acc1, %false, %true {loop.cluster = 0 : i32, loop.stage = 2 : i32, tt.self_latency = 1 : i32} : !slice, !b1, !d1
    } {tt.scheduled_max_stage = 2 : i32}
    tt.return
  }
}
