// RUN: triton-opt %s --split-input-file --nvgpu-test-ws-memory-planner="num-buffers=4 smem-alloc-algo=1 smem-budget=232448" | FileCheck %s

// 2-CTA persistent BF16 GEMM, 128x128x128 tiles, num_stages=4, EPILOGUE_SUBTILE=4, separate epilogue store: the
// four 128x32 output subtiles share one fused TMA store staging group. Real IR before the memory planner, from a
// 2048x1024x1648 mm whose 128 tiles fit in one wave, so the persistent loop
// `scf.for %tile_id = program_id to 128 step 148` runs at most once per CTA.
//
// 2-CTA TMA store staging is normally held at one copy, so every subtile's store drains before the next subtile is
// staged. With at most one tile per CTA nothing overlaps that serialized drain, so the group gets up to one copy
// per subtile from the SMEM left after the A/B rings reach their depth.
//
// @single_tile_2cta: staging gets 4 copies, one per subtile, and the A/B rings keep 4.
// @single_tile_2cta_tight_budget: a 228000-byte budget leaves room for only 3 staging copies once the rings have
// their 4; staging stops at 3 rather than taking a ring copy.
// @multi_tile_2cta (bound raised to 1024 tiles), @unknown_lower_bound_2cta (lower bound 2 * program_id, not
// matched) and @unsigned_loop_2cta (unsigned compare) are not provably single-trip and keep one staging copy.

// CHECK-LABEL: @single_tile_2cta(
// CHECK-COUNT-4: ttg.local_alloc {buffer.copy = 4 : i32, buffer.id = 0 : i32, buffer.tmaStaging = 1 : i32} : () -> !ttg.memdesc<128x32xbf16
// CHECK: ttg.local_alloc {buffer.copy = 4 : i32, buffer.id = 4 : i32} : () -> !ttg.memdesc<128x128xbf16
// CHECK: ttg.local_alloc {buffer.copy = 4 : i32, buffer.id = 5 : i32} : () -> !ttg.memdesc<128x64xbf16

// CHECK-LABEL: @single_tile_2cta_tight_budget(
// CHECK-COUNT-4: ttg.local_alloc {buffer.copy = 3 : i32, buffer.id = 0 : i32, buffer.tmaStaging = 1 : i32} : () -> !ttg.memdesc<128x32xbf16
// CHECK: ttg.local_alloc {buffer.copy = 4 : i32, buffer.id = 4 : i32} : () -> !ttg.memdesc<128x128xbf16
// CHECK: ttg.local_alloc {buffer.copy = 4 : i32, buffer.id = 5 : i32} : () -> !ttg.memdesc<128x64xbf16

// CHECK-LABEL: @multi_tile_2cta(
// CHECK-COUNT-4: ttg.local_alloc {buffer.copy = 1 : i32, buffer.id = 0 : i32, buffer.tmaStaging = 1 : i32} : () -> !ttg.memdesc<128x32xbf16
// CHECK: ttg.local_alloc {buffer.copy = 4 : i32, buffer.id = 4 : i32} : () -> !ttg.memdesc<128x128xbf16
// CHECK: ttg.local_alloc {buffer.copy = 4 : i32, buffer.id = 5 : i32} : () -> !ttg.memdesc<128x64xbf16

// CHECK-LABEL: @unknown_lower_bound_2cta(
// CHECK-COUNT-4: ttg.local_alloc {buffer.copy = 1 : i32, buffer.id = 0 : i32, buffer.tmaStaging = 1 : i32} : () -> !ttg.memdesc<128x32xbf16

// CHECK-LABEL: @unsigned_loop_2cta(
// CHECK-COUNT-4: ttg.local_alloc {buffer.copy = 1 : i32, buffer.id = 0 : i32, buffer.tmaStaging = 1 : i32} : () -> !ttg.memdesc<128x32xbf16

#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [8, 4], warpsPerCTA = [4, 1], order = [1, 0]}>
#linear = #ttg.linear<{register = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [0, 32], [0, 64]], lane = [[1, 0], [2, 0], [4, 0], [8, 0], [16, 0]], warp = [[32, 0], [64, 0]], block = []}>
#linear1 = #ttg.linear<{register = [[0, 0, 1], [0, 0, 2], [0, 0, 4], [0, 0, 8], [0, 0, 16], [0, 0, 32], [0, 1, 0]], lane = [[1, 0, 0], [2, 0, 0], [4, 0, 0], [8, 0, 0], [16, 0, 0]], warp = [[32, 0, 0], [64, 0, 0]], block = []}>
#linear2 = #ttg.linear<{register = [[0, 1, 0], [0, 2, 0], [0, 4, 0], [0, 8, 0], [0, 16, 0], [0, 32, 0], [0, 0, 1]], lane = [[1, 0, 0], [2, 0, 0], [4, 0, 0], [8, 0, 0], [16, 0, 0]], warp = [[32, 0, 0], [64, 0, 0]], block = []}>
#linear3 = #ttg.linear<{register = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [0, 32]], lane = [[1, 0], [2, 0], [4, 0], [8, 0], [16, 0]], warp = [[32, 0], [64, 0]], block = []}>
#linear4 = #ttg.linear<{register = [[0, 0, 1], [0, 0, 2], [0, 0, 4], [0, 0, 8], [0, 0, 16], [0, 1, 0]], lane = [[1, 0, 0], [2, 0, 0], [4, 0, 0], [8, 0, 0], [16, 0, 0]], warp = [[32, 0, 0], [64, 0, 0]], block = []}>
#linear5 = #ttg.linear<{register = [[0, 1, 0], [0, 2, 0], [0, 4, 0], [0, 8, 0], [0, 16, 0], [0, 0, 1]], lane = [[1, 0, 0], [2, 0, 0], [4, 0, 0], [8, 0, 0], [16, 0, 0]], warp = [[32, 0, 0], [64, 0, 0]], block = []}>
#linear6 = #ttg.linear<{register = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16]], lane = [[1, 0], [2, 0], [4, 0], [8, 0], [16, 0]], warp = [[32, 0], [64, 0]], block = []}>
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 64, transposed = false, elementBitWidth = 16}>
#shared1 = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#shared2 = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = true, elementBitWidth = 16}>
#smem = #ttg.shared_memory
#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 128, colStride = 1, twoCTAs = true>
module attributes {"ttg.cluster-dim-x" = 2 : i32, "ttg.cluster-dim-y" = 1 : i32, "ttg.cluster-dim-z" = 1 : i32, ttg.early_tma_store_lowering = true, ttg.min_reg_auto_ws = 24 : i32, "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32, ttg.use_meta_ws = true, "ttng.two-ctas" = true} {
  tt.func public @single_tile_2cta(%arg_A: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %arg_B: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %out_ptr0: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %ws_ptr: !tt.ptr<i8> {tt.divisibility = 16 : i32}, %TS: !tt.ptr<i64> {tt.divisibility = 16 : i32}, %tma_descriptor0: !tt.tensordesc<128x32xbf16, #shared>, %tma_descriptor0.shape.0: i32, %tma_descriptor0.shape.1: i32, %tma_descriptor0.stride.0: i64, %tma_descriptor0.stride.1: i64, %a_desc: !tt.tensordesc<128x128xbf16, #shared1>, %a_desc.shape.0: i32, %a_desc.shape.1: i32, %a_desc.stride.0: i64, %a_desc.stride.1: i64, %b_desc: !tt.tensordesc<128x64xbf16, #shared1>, %b_desc.shape.0: i32, %b_desc.shape.1: i32, %b_desc.stride.0: i64, %b_desc.stride.1: i64) attributes {noinline = false} {
    %c32_i32 = arith.constant {async_task_id = array<i32: 2>} 32 : i32
    %b = arith.constant {async_task_id = array<i32: 2, 3>} 64 : i32
    %c96_i32 = arith.constant {async_task_id = array<i32: 2>} 96 : i32
    %c0_i32 = arith.constant {async_task_id = array<i32: 0, 1, 2, 3>} 0 : i32
    %grid_m = arith.constant {async_task_id = array<i32: 2, 3>} 16 : i32
    %k_tiles = arith.constant {async_task_id = array<i32: 0, 1, 2, 3>} 13 : i32
    %c128_i32 = arith.constant {async_task_id = array<i32: 0, 1, 2, 3>} 128 : i32
    %c8_i32 = arith.constant {async_task_id = array<i32: 2, 3>} 8 : i32
    %c148_i32 = arith.constant {async_task_id = array<i32: 0, 1, 2, 3>} 148 : i32
    %c1_i32 = arith.constant {async_task_id = array<i32: 0, 1, 2, 3>} 1 : i32
    %true = arith.constant {async_task_id = array<i32: 0, 1>} true
    %c2_i32 = arith.constant {async_task_id = array<i32: 3>} 2 : i32
    %false = arith.constant {async_task_id = array<i32: 1>} false
    %accumulator, %accumulator_0 = ttng.tmem_alloc : () -> (!ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>, !ttg.async.token)
    %tma_descriptor0_staging_3 = ttg.local_alloc : () -> !ttg.memdesc<128x32xbf16, #shared, #smem, mutable>
    %tma_descriptor0_staging_0 = ttg.local_alloc : () -> !ttg.memdesc<128x32xbf16, #shared, #smem, mutable>
    %tma_descriptor0_staging_2 = ttg.local_alloc : () -> !ttg.memdesc<128x32xbf16, #shared, #smem, mutable>
    %tma_descriptor0_staging_1 = ttg.local_alloc : () -> !ttg.memdesc<128x32xbf16, #shared, #smem, mutable>
    %accumulator_1 = ttg.local_alloc : () -> !ttg.memdesc<128x128xbf16, #shared1, #smem, mutable>
    %b_2 = ttg.local_alloc : () -> !ttg.memdesc<128x64xbf16, #shared1, #smem, mutable>
    %start_pid = tt.get_program_id x {async_task_id = array<i32: 0, 1, 2, 3>} : i32
    %tile_id_c = arith.subi %start_pid, %c148_i32 {async_task_id = array<i32: 2>} : i32
    %b_3 = nvg.cluster_id {async_task_id = array<i32: 3>}
    %b_4 = arith.remsi %b_3, %c2_i32 {async_task_id = array<i32: 3>} : i32
    %b_5 = arith.muli %b_4, %b {async_task_id = array<i32: 3>} : i32
    %tile_id_c_6 = scf.for %tile_id = %start_pid to %c128_i32 step %c148_i32 iter_args(%tile_id_c_7 = %tile_id_c) -> (i32)  : i32 {
      %group_id = arith.divsi %tile_id, %b {async_task_id = array<i32: 3>} : i32
      %first_pid_m = arith.muli %group_id, %c8_i32 {async_task_id = array<i32: 3>} : i32
      %GROUP_M = arith.subi %grid_m, %first_pid_m {async_task_id = array<i32: 3>} : i32
      %GROUP_M_8 = arith.minsi %GROUP_M, %c8_i32 {async_task_id = array<i32: 3>} : i32
      %pid_m = arith.remsi %tile_id, %GROUP_M_8 {async_task_id = array<i32: 3>} : i32
      %pid_m_9 = arith.addi %first_pid_m, %pid_m {async_task_id = array<i32: 3>} : i32
      %pid_n = arith.remsi %tile_id, %b {async_task_id = array<i32: 3>} : i32
      %pid_n_10 = arith.divsi %pid_n, %GROUP_M_8 {async_task_id = array<i32: 3>} : i32
      %offs_am = arith.muli %pid_m_9, %c128_i32 {async_task_id = array<i32: 3>} : i32
      %offs_bn = arith.muli %pid_n_10, %c128_i32 {async_task_id = array<i32: 3>} : i32
      %b_11 = arith.addi %offs_bn, %b_5 {async_task_id = array<i32: 3>} : i32
      %accumulator_12:2 = scf.for %ki = %c0_i32 to %k_tiles step %c1_i32 iter_args(%accumulator_34 = %false, %accumulator_35 = %accumulator_0) -> (i1, !ttg.async.token)  : i32 {
        %offs_k = arith.muli %ki, %c128_i32 {async_task_id = array<i32: 3>, loop.cluster = 3 : i32, loop.stage = 0 : i32} : i32
        nvws.descriptor_load %a_desc[%offs_k, %offs_am] 32768 %accumulator_1 {async_task_id = array<i32: 3>, loop.cluster = 3 : i32, loop.stage = 0 : i32, multicast = false, two_cta_load} : !tt.tensordesc<128x128xbf16, #shared1>, i32, i32, !ttg.memdesc<128x128xbf16, #shared1, #smem, mutable>
        nvws.descriptor_load %b_desc[%offs_k, %b_11] 16384 %b_2 {async_task_id = array<i32: 3>, loop.cluster = 3 : i32, loop.stage = 0 : i32, multicast = false, two_cta_b, two_cta_load} : !tt.tensordesc<128x64xbf16, #shared1>, i32, i32, !ttg.memdesc<128x64xbf16, #shared1, #smem, mutable>
        %accumulator_36 = ttg.memdesc_trans %accumulator_1 {async_task_id = array<i32: 1>, loop.cluster = 0 : i32, loop.stage = 3 : i32, order = array<i32: 1, 0>} : !ttg.memdesc<128x128xbf16, #shared1, #smem, mutable> -> !ttg.memdesc<128x128xbf16, #shared2, #smem, mutable>
        %accumulator_37 = ttng.tc_gen5_mma %accumulator_36, %b_2, %accumulator[%accumulator_35], %accumulator_34, %true {async_task_id = array<i32: 1>, loop.cluster = 0 : i32, loop.stage = 3 : i32, tt.self_latency = 0 : i32, two_ctas} : !ttg.memdesc<128x128xbf16, #shared2, #smem, mutable>, !ttg.memdesc<128x64xbf16, #shared1, #smem, mutable>, !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
        scf.yield {async_task_id = array<i32: 0, 1>} %true, %accumulator_37 : i1, !ttg.async.token
      } {async_task_id = array<i32: 0, 1, 2, 3>, tt.scheduled_max_stage = 3 : i32}
      %tile_id_c_13 = arith.addi %tile_id_c_7, %c148_i32 {async_task_id = array<i32: 2>} : i32
      %group_id_14 = arith.divsi %tile_id_c_13, %b {async_task_id = array<i32: 2>} : i32
      %first_pid_m_15 = arith.muli %group_id_14, %c8_i32 {async_task_id = array<i32: 2>} : i32
      %GROUP_M_16 = arith.subi %grid_m, %first_pid_m_15 {async_task_id = array<i32: 2>} : i32
      %GROUP_M_17 = arith.minsi %GROUP_M_16, %c8_i32 {async_task_id = array<i32: 2>} : i32
      %pid_m_18 = arith.remsi %tile_id_c_13, %GROUP_M_17 {async_task_id = array<i32: 2>} : i32
      %pid_m_19 = arith.addi %first_pid_m_15, %pid_m_18 {async_task_id = array<i32: 2>} : i32
      %pid_n_20 = arith.remsi %tile_id_c_13, %b {async_task_id = array<i32: 2>} : i32
      %pid_n_21 = arith.divsi %pid_n_20, %GROUP_M_17 {async_task_id = array<i32: 2>} : i32
      %offs_cm = arith.muli %pid_m_19, %c128_i32 {async_task_id = array<i32: 2>} : i32
      %offs_cn = arith.muli %pid_n_21, %c128_i32 {async_task_id = array<i32: 2>} : i32
      %accumulator_22, %accumulator_23 = ttng.tmem_load %accumulator[%accumulator_12#1] {async_task_id = array<i32: 0>} : !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable> -> tensor<128x128xf32, #linear>
      %acc = tt.reshape %accumulator_22 {async_task_id = array<i32: 0>} : tensor<128x128xf32, #linear> -> tensor<128x2x64xf32, #linear1>
      %acc_24 = tt.trans %acc {async_task_id = array<i32: 0>, order = array<i32: 0, 2, 1>} : tensor<128x2x64xf32, #linear1> -> tensor<128x64x2xf32, #linear2>
      %subtiles, %subtiles_25 = tt.split %acc_24 {async_task_id = array<i32: 0>} : tensor<128x64x2xf32, #linear2> -> tensor<128x64xf32, #linear3>
      %acc_26 = tt.reshape %subtiles {async_task_id = array<i32: 0>} : tensor<128x64xf32, #linear3> -> tensor<128x2x32xf32, #linear4>
      %acc_27 = tt.trans %acc_26 {async_task_id = array<i32: 0>, order = array<i32: 0, 2, 1>} : tensor<128x2x32xf32, #linear4> -> tensor<128x32x2xf32, #linear5>
      %left_subtiles, %left_subtiles_28 = tt.split %acc_27 {async_task_id = array<i32: 0>} : tensor<128x32x2xf32, #linear5> -> tensor<128x32xf32, #linear6>
      %acc_29 = tt.reshape %subtiles_25 {async_task_id = array<i32: 0>} : tensor<128x64xf32, #linear3> -> tensor<128x2x32xf32, #linear4>
      %acc_30 = tt.trans %acc_29 {async_task_id = array<i32: 0>, order = array<i32: 0, 2, 1>} : tensor<128x2x32xf32, #linear4> -> tensor<128x32x2xf32, #linear5>
      %right_subtiles, %right_subtiles_31 = tt.split %acc_30 {async_task_id = array<i32: 0>} : tensor<128x32x2xf32, #linear5> -> tensor<128x32xf32, #linear6>
      %0 = arith.truncf %left_subtiles {async_task_id = array<i32: 0>} : tensor<128x32xf32, #linear6> to tensor<128x32xbf16, #linear6>
      %1 = ttg.convert_layout %0 {async_task_id = array<i32: 0>} : tensor<128x32xbf16, #linear6> -> tensor<128x32xbf16, #blocked>
      ttg.local_store %1, %tma_descriptor0_staging_3 {async_task_id = array<i32: 0>} : tensor<128x32xbf16, #blocked> -> !ttg.memdesc<128x32xbf16, #shared, #smem, mutable>
      %2 = ttng.async_tma_copy_local_to_global %tma_descriptor0[%offs_cm, %offs_cn] %tma_descriptor0_staging_3 {async_task_id = array<i32: 2>} : !tt.tensordesc<128x32xbf16, #shared>, !ttg.memdesc<128x32xbf16, #shared, #smem, mutable> -> !ttg.async.token
      ttng.async_tma_store_token_wait %2   {async_task_id = array<i32: 2>} : !ttg.async.token
      %offs_cn_i = arith.addi %offs_cn, %c32_i32 {async_task_id = array<i32: 2>} : i32
      %3 = arith.truncf %left_subtiles_28 {async_task_id = array<i32: 0>} : tensor<128x32xf32, #linear6> to tensor<128x32xbf16, #linear6>
      %4 = ttg.convert_layout %3 {async_task_id = array<i32: 0>} : tensor<128x32xbf16, #linear6> -> tensor<128x32xbf16, #blocked>
      ttg.local_store %4, %tma_descriptor0_staging_0 {async_task_id = array<i32: 0>} : tensor<128x32xbf16, #blocked> -> !ttg.memdesc<128x32xbf16, #shared, #smem, mutable>
      %5 = ttng.async_tma_copy_local_to_global %tma_descriptor0[%offs_cm, %offs_cn_i] %tma_descriptor0_staging_0 {async_task_id = array<i32: 2>} : !tt.tensordesc<128x32xbf16, #shared>, !ttg.memdesc<128x32xbf16, #shared, #smem, mutable> -> !ttg.async.token
      ttng.async_tma_store_token_wait %5   {async_task_id = array<i32: 2>} : !ttg.async.token
      %offs_cn_i_32 = arith.addi %offs_cn, %b {async_task_id = array<i32: 2>} : i32
      %6 = arith.truncf %right_subtiles {async_task_id = array<i32: 0>} : tensor<128x32xf32, #linear6> to tensor<128x32xbf16, #linear6>
      %7 = ttg.convert_layout %6 {async_task_id = array<i32: 0>} : tensor<128x32xbf16, #linear6> -> tensor<128x32xbf16, #blocked>
      ttg.local_store %7, %tma_descriptor0_staging_2 {async_task_id = array<i32: 0>} : tensor<128x32xbf16, #blocked> -> !ttg.memdesc<128x32xbf16, #shared, #smem, mutable>
      %8 = ttng.async_tma_copy_local_to_global %tma_descriptor0[%offs_cm, %offs_cn_i_32] %tma_descriptor0_staging_2 {async_task_id = array<i32: 2>} : !tt.tensordesc<128x32xbf16, #shared>, !ttg.memdesc<128x32xbf16, #shared, #smem, mutable> -> !ttg.async.token
      ttng.async_tma_store_token_wait %8   {async_task_id = array<i32: 2>} : !ttg.async.token
      %offs_cn_i_33 = arith.addi %offs_cn, %c96_i32 {async_task_id = array<i32: 2>} : i32
      %9 = arith.truncf %right_subtiles_31 {async_task_id = array<i32: 0>} : tensor<128x32xf32, #linear6> to tensor<128x32xbf16, #linear6>
      %10 = ttg.convert_layout %9 {async_task_id = array<i32: 0>} : tensor<128x32xbf16, #linear6> -> tensor<128x32xbf16, #blocked>
      ttg.local_store %10, %tma_descriptor0_staging_1 {async_task_id = array<i32: 0>} : tensor<128x32xbf16, #blocked> -> !ttg.memdesc<128x32xbf16, #shared, #smem, mutable>
      %11 = ttng.async_tma_copy_local_to_global %tma_descriptor0[%offs_cm, %offs_cn_i_33] %tma_descriptor0_staging_1 {async_task_id = array<i32: 2>} : !tt.tensordesc<128x32xbf16, #shared>, !ttg.memdesc<128x32xbf16, #shared, #smem, mutable> -> !ttg.async.token
      ttng.async_tma_store_token_wait %11   {async_task_id = array<i32: 2>} : !ttg.async.token
      scf.yield {async_task_id = array<i32: 2>} %tile_id_c_13 : i32
    } {async_task_id = array<i32: 0, 1, 2, 3>, tt.data_partition_factor = 2 : i32, tt.separate_epilogue_store = true, tt.warp_specialize, ttg.partition.stages = [0 : i32, 1 : i32, 0 : i32, 0 : i32], ttg.partition.types = ["epilogue", "gemm", "epilogue_store", "load"], ttg.warp_specialize.tag = 0 : i32}
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [8, 4], warpsPerCTA = [4, 1], order = [1, 0]}>
#linear = #ttg.linear<{register = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [0, 32], [0, 64]], lane = [[1, 0], [2, 0], [4, 0], [8, 0], [16, 0]], warp = [[32, 0], [64, 0]], block = []}>
#linear1 = #ttg.linear<{register = [[0, 0, 1], [0, 0, 2], [0, 0, 4], [0, 0, 8], [0, 0, 16], [0, 0, 32], [0, 1, 0]], lane = [[1, 0, 0], [2, 0, 0], [4, 0, 0], [8, 0, 0], [16, 0, 0]], warp = [[32, 0, 0], [64, 0, 0]], block = []}>
#linear2 = #ttg.linear<{register = [[0, 1, 0], [0, 2, 0], [0, 4, 0], [0, 8, 0], [0, 16, 0], [0, 32, 0], [0, 0, 1]], lane = [[1, 0, 0], [2, 0, 0], [4, 0, 0], [8, 0, 0], [16, 0, 0]], warp = [[32, 0, 0], [64, 0, 0]], block = []}>
#linear3 = #ttg.linear<{register = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [0, 32]], lane = [[1, 0], [2, 0], [4, 0], [8, 0], [16, 0]], warp = [[32, 0], [64, 0]], block = []}>
#linear4 = #ttg.linear<{register = [[0, 0, 1], [0, 0, 2], [0, 0, 4], [0, 0, 8], [0, 0, 16], [0, 1, 0]], lane = [[1, 0, 0], [2, 0, 0], [4, 0, 0], [8, 0, 0], [16, 0, 0]], warp = [[32, 0, 0], [64, 0, 0]], block = []}>
#linear5 = #ttg.linear<{register = [[0, 1, 0], [0, 2, 0], [0, 4, 0], [0, 8, 0], [0, 16, 0], [0, 0, 1]], lane = [[1, 0, 0], [2, 0, 0], [4, 0, 0], [8, 0, 0], [16, 0, 0]], warp = [[32, 0, 0], [64, 0, 0]], block = []}>
#linear6 = #ttg.linear<{register = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16]], lane = [[1, 0], [2, 0], [4, 0], [8, 0], [16, 0]], warp = [[32, 0], [64, 0]], block = []}>
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 64, transposed = false, elementBitWidth = 16}>
#shared1 = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#shared2 = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = true, elementBitWidth = 16}>
#smem = #ttg.shared_memory
#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 128, colStride = 1, twoCTAs = true>
module attributes {"ttg.cluster-dim-x" = 2 : i32, "ttg.cluster-dim-y" = 1 : i32, "ttg.cluster-dim-z" = 1 : i32, ttg.early_tma_store_lowering = true, ttg.min_reg_auto_ws = 24 : i32, "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32, ttg.use_meta_ws = true, "ttng.two-ctas" = true} {
  tt.func public @single_tile_2cta_tight_budget(%arg_A: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %arg_B: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %out_ptr0: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %ws_ptr: !tt.ptr<i8> {tt.divisibility = 16 : i32}, %TS: !tt.ptr<i64> {tt.divisibility = 16 : i32}, %tma_descriptor0: !tt.tensordesc<128x32xbf16, #shared>, %tma_descriptor0.shape.0: i32, %tma_descriptor0.shape.1: i32, %tma_descriptor0.stride.0: i64, %tma_descriptor0.stride.1: i64, %a_desc: !tt.tensordesc<128x128xbf16, #shared1>, %a_desc.shape.0: i32, %a_desc.shape.1: i32, %a_desc.stride.0: i64, %a_desc.stride.1: i64, %b_desc: !tt.tensordesc<128x64xbf16, #shared1>, %b_desc.shape.0: i32, %b_desc.shape.1: i32, %b_desc.stride.0: i64, %b_desc.stride.1: i64) attributes {noinline = false} {
    %c32_i32 = arith.constant {async_task_id = array<i32: 2>} 32 : i32
    %b = arith.constant {async_task_id = array<i32: 2, 3>} 64 : i32
    %c96_i32 = arith.constant {async_task_id = array<i32: 2>} 96 : i32
    %c0_i32 = arith.constant {async_task_id = array<i32: 0, 1, 2, 3>} 0 : i32
    %grid_m = arith.constant {async_task_id = array<i32: 2, 3>} 16 : i32
    %k_tiles = arith.constant {async_task_id = array<i32: 0, 1, 2, 3>} 13 : i32
    %c128_i32 = arith.constant {async_task_id = array<i32: 0, 1, 2, 3>} 128 : i32
    %c8_i32 = arith.constant {async_task_id = array<i32: 2, 3>} 8 : i32
    %c148_i32 = arith.constant {async_task_id = array<i32: 0, 1, 2, 3>} 148 : i32
    %c1_i32 = arith.constant {async_task_id = array<i32: 0, 1, 2, 3>} 1 : i32
    %true = arith.constant {async_task_id = array<i32: 0, 1>} true
    %c2_i32 = arith.constant {async_task_id = array<i32: 3>} 2 : i32
    %false = arith.constant {async_task_id = array<i32: 1>} false
    %accumulator, %accumulator_0 = ttng.tmem_alloc : () -> (!ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>, !ttg.async.token)
    %tma_descriptor0_staging_3 = ttg.local_alloc : () -> !ttg.memdesc<128x32xbf16, #shared, #smem, mutable>
    %tma_descriptor0_staging_0 = ttg.local_alloc : () -> !ttg.memdesc<128x32xbf16, #shared, #smem, mutable>
    %tma_descriptor0_staging_2 = ttg.local_alloc : () -> !ttg.memdesc<128x32xbf16, #shared, #smem, mutable>
    %tma_descriptor0_staging_1 = ttg.local_alloc : () -> !ttg.memdesc<128x32xbf16, #shared, #smem, mutable>
    %accumulator_1 = ttg.local_alloc : () -> !ttg.memdesc<128x128xbf16, #shared1, #smem, mutable>
    %b_2 = ttg.local_alloc : () -> !ttg.memdesc<128x64xbf16, #shared1, #smem, mutable>
    %start_pid = tt.get_program_id x {async_task_id = array<i32: 0, 1, 2, 3>} : i32
    %tile_id_c = arith.subi %start_pid, %c148_i32 {async_task_id = array<i32: 2>} : i32
    %b_3 = nvg.cluster_id {async_task_id = array<i32: 3>}
    %b_4 = arith.remsi %b_3, %c2_i32 {async_task_id = array<i32: 3>} : i32
    %b_5 = arith.muli %b_4, %b {async_task_id = array<i32: 3>} : i32
    %tile_id_c_6 = scf.for %tile_id = %start_pid to %c128_i32 step %c148_i32 iter_args(%tile_id_c_7 = %tile_id_c) -> (i32)  : i32 {
      %group_id = arith.divsi %tile_id, %b {async_task_id = array<i32: 3>} : i32
      %first_pid_m = arith.muli %group_id, %c8_i32 {async_task_id = array<i32: 3>} : i32
      %GROUP_M = arith.subi %grid_m, %first_pid_m {async_task_id = array<i32: 3>} : i32
      %GROUP_M_8 = arith.minsi %GROUP_M, %c8_i32 {async_task_id = array<i32: 3>} : i32
      %pid_m = arith.remsi %tile_id, %GROUP_M_8 {async_task_id = array<i32: 3>} : i32
      %pid_m_9 = arith.addi %first_pid_m, %pid_m {async_task_id = array<i32: 3>} : i32
      %pid_n = arith.remsi %tile_id, %b {async_task_id = array<i32: 3>} : i32
      %pid_n_10 = arith.divsi %pid_n, %GROUP_M_8 {async_task_id = array<i32: 3>} : i32
      %offs_am = arith.muli %pid_m_9, %c128_i32 {async_task_id = array<i32: 3>} : i32
      %offs_bn = arith.muli %pid_n_10, %c128_i32 {async_task_id = array<i32: 3>} : i32
      %b_11 = arith.addi %offs_bn, %b_5 {async_task_id = array<i32: 3>} : i32
      %accumulator_12:2 = scf.for %ki = %c0_i32 to %k_tiles step %c1_i32 iter_args(%accumulator_34 = %false, %accumulator_35 = %accumulator_0) -> (i1, !ttg.async.token)  : i32 {
        %offs_k = arith.muli %ki, %c128_i32 {async_task_id = array<i32: 3>, loop.cluster = 3 : i32, loop.stage = 0 : i32} : i32
        nvws.descriptor_load %a_desc[%offs_k, %offs_am] 32768 %accumulator_1 {async_task_id = array<i32: 3>, loop.cluster = 3 : i32, loop.stage = 0 : i32, multicast = false, two_cta_load} : !tt.tensordesc<128x128xbf16, #shared1>, i32, i32, !ttg.memdesc<128x128xbf16, #shared1, #smem, mutable>
        nvws.descriptor_load %b_desc[%offs_k, %b_11] 16384 %b_2 {async_task_id = array<i32: 3>, loop.cluster = 3 : i32, loop.stage = 0 : i32, multicast = false, two_cta_b, two_cta_load} : !tt.tensordesc<128x64xbf16, #shared1>, i32, i32, !ttg.memdesc<128x64xbf16, #shared1, #smem, mutable>
        %accumulator_36 = ttg.memdesc_trans %accumulator_1 {async_task_id = array<i32: 1>, loop.cluster = 0 : i32, loop.stage = 3 : i32, order = array<i32: 1, 0>} : !ttg.memdesc<128x128xbf16, #shared1, #smem, mutable> -> !ttg.memdesc<128x128xbf16, #shared2, #smem, mutable>
        %accumulator_37 = ttng.tc_gen5_mma %accumulator_36, %b_2, %accumulator[%accumulator_35], %accumulator_34, %true {async_task_id = array<i32: 1>, loop.cluster = 0 : i32, loop.stage = 3 : i32, tt.self_latency = 0 : i32, two_ctas} : !ttg.memdesc<128x128xbf16, #shared2, #smem, mutable>, !ttg.memdesc<128x64xbf16, #shared1, #smem, mutable>, !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
        scf.yield {async_task_id = array<i32: 0, 1>} %true, %accumulator_37 : i1, !ttg.async.token
      } {async_task_id = array<i32: 0, 1, 2, 3>, tt.scheduled_max_stage = 3 : i32}
      %tile_id_c_13 = arith.addi %tile_id_c_7, %c148_i32 {async_task_id = array<i32: 2>} : i32
      %group_id_14 = arith.divsi %tile_id_c_13, %b {async_task_id = array<i32: 2>} : i32
      %first_pid_m_15 = arith.muli %group_id_14, %c8_i32 {async_task_id = array<i32: 2>} : i32
      %GROUP_M_16 = arith.subi %grid_m, %first_pid_m_15 {async_task_id = array<i32: 2>} : i32
      %GROUP_M_17 = arith.minsi %GROUP_M_16, %c8_i32 {async_task_id = array<i32: 2>} : i32
      %pid_m_18 = arith.remsi %tile_id_c_13, %GROUP_M_17 {async_task_id = array<i32: 2>} : i32
      %pid_m_19 = arith.addi %first_pid_m_15, %pid_m_18 {async_task_id = array<i32: 2>} : i32
      %pid_n_20 = arith.remsi %tile_id_c_13, %b {async_task_id = array<i32: 2>} : i32
      %pid_n_21 = arith.divsi %pid_n_20, %GROUP_M_17 {async_task_id = array<i32: 2>} : i32
      %offs_cm = arith.muli %pid_m_19, %c128_i32 {async_task_id = array<i32: 2>} : i32
      %offs_cn = arith.muli %pid_n_21, %c128_i32 {async_task_id = array<i32: 2>} : i32
      %accumulator_22, %accumulator_23 = ttng.tmem_load %accumulator[%accumulator_12#1] {async_task_id = array<i32: 0>} : !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable> -> tensor<128x128xf32, #linear>
      %acc = tt.reshape %accumulator_22 {async_task_id = array<i32: 0>} : tensor<128x128xf32, #linear> -> tensor<128x2x64xf32, #linear1>
      %acc_24 = tt.trans %acc {async_task_id = array<i32: 0>, order = array<i32: 0, 2, 1>} : tensor<128x2x64xf32, #linear1> -> tensor<128x64x2xf32, #linear2>
      %subtiles, %subtiles_25 = tt.split %acc_24 {async_task_id = array<i32: 0>} : tensor<128x64x2xf32, #linear2> -> tensor<128x64xf32, #linear3>
      %acc_26 = tt.reshape %subtiles {async_task_id = array<i32: 0>} : tensor<128x64xf32, #linear3> -> tensor<128x2x32xf32, #linear4>
      %acc_27 = tt.trans %acc_26 {async_task_id = array<i32: 0>, order = array<i32: 0, 2, 1>} : tensor<128x2x32xf32, #linear4> -> tensor<128x32x2xf32, #linear5>
      %left_subtiles, %left_subtiles_28 = tt.split %acc_27 {async_task_id = array<i32: 0>} : tensor<128x32x2xf32, #linear5> -> tensor<128x32xf32, #linear6>
      %acc_29 = tt.reshape %subtiles_25 {async_task_id = array<i32: 0>} : tensor<128x64xf32, #linear3> -> tensor<128x2x32xf32, #linear4>
      %acc_30 = tt.trans %acc_29 {async_task_id = array<i32: 0>, order = array<i32: 0, 2, 1>} : tensor<128x2x32xf32, #linear4> -> tensor<128x32x2xf32, #linear5>
      %right_subtiles, %right_subtiles_31 = tt.split %acc_30 {async_task_id = array<i32: 0>} : tensor<128x32x2xf32, #linear5> -> tensor<128x32xf32, #linear6>
      %0 = arith.truncf %left_subtiles {async_task_id = array<i32: 0>} : tensor<128x32xf32, #linear6> to tensor<128x32xbf16, #linear6>
      %1 = ttg.convert_layout %0 {async_task_id = array<i32: 0>} : tensor<128x32xbf16, #linear6> -> tensor<128x32xbf16, #blocked>
      ttg.local_store %1, %tma_descriptor0_staging_3 {async_task_id = array<i32: 0>} : tensor<128x32xbf16, #blocked> -> !ttg.memdesc<128x32xbf16, #shared, #smem, mutable>
      %2 = ttng.async_tma_copy_local_to_global %tma_descriptor0[%offs_cm, %offs_cn] %tma_descriptor0_staging_3 {async_task_id = array<i32: 2>} : !tt.tensordesc<128x32xbf16, #shared>, !ttg.memdesc<128x32xbf16, #shared, #smem, mutable> -> !ttg.async.token
      ttng.async_tma_store_token_wait %2   {async_task_id = array<i32: 2>} : !ttg.async.token
      %offs_cn_i = arith.addi %offs_cn, %c32_i32 {async_task_id = array<i32: 2>} : i32
      %3 = arith.truncf %left_subtiles_28 {async_task_id = array<i32: 0>} : tensor<128x32xf32, #linear6> to tensor<128x32xbf16, #linear6>
      %4 = ttg.convert_layout %3 {async_task_id = array<i32: 0>} : tensor<128x32xbf16, #linear6> -> tensor<128x32xbf16, #blocked>
      ttg.local_store %4, %tma_descriptor0_staging_0 {async_task_id = array<i32: 0>} : tensor<128x32xbf16, #blocked> -> !ttg.memdesc<128x32xbf16, #shared, #smem, mutable>
      %5 = ttng.async_tma_copy_local_to_global %tma_descriptor0[%offs_cm, %offs_cn_i] %tma_descriptor0_staging_0 {async_task_id = array<i32: 2>} : !tt.tensordesc<128x32xbf16, #shared>, !ttg.memdesc<128x32xbf16, #shared, #smem, mutable> -> !ttg.async.token
      ttng.async_tma_store_token_wait %5   {async_task_id = array<i32: 2>} : !ttg.async.token
      %offs_cn_i_32 = arith.addi %offs_cn, %b {async_task_id = array<i32: 2>} : i32
      %6 = arith.truncf %right_subtiles {async_task_id = array<i32: 0>} : tensor<128x32xf32, #linear6> to tensor<128x32xbf16, #linear6>
      %7 = ttg.convert_layout %6 {async_task_id = array<i32: 0>} : tensor<128x32xbf16, #linear6> -> tensor<128x32xbf16, #blocked>
      ttg.local_store %7, %tma_descriptor0_staging_2 {async_task_id = array<i32: 0>} : tensor<128x32xbf16, #blocked> -> !ttg.memdesc<128x32xbf16, #shared, #smem, mutable>
      %8 = ttng.async_tma_copy_local_to_global %tma_descriptor0[%offs_cm, %offs_cn_i_32] %tma_descriptor0_staging_2 {async_task_id = array<i32: 2>} : !tt.tensordesc<128x32xbf16, #shared>, !ttg.memdesc<128x32xbf16, #shared, #smem, mutable> -> !ttg.async.token
      ttng.async_tma_store_token_wait %8   {async_task_id = array<i32: 2>} : !ttg.async.token
      %offs_cn_i_33 = arith.addi %offs_cn, %c96_i32 {async_task_id = array<i32: 2>} : i32
      %9 = arith.truncf %right_subtiles_31 {async_task_id = array<i32: 0>} : tensor<128x32xf32, #linear6> to tensor<128x32xbf16, #linear6>
      %10 = ttg.convert_layout %9 {async_task_id = array<i32: 0>} : tensor<128x32xbf16, #linear6> -> tensor<128x32xbf16, #blocked>
      ttg.local_store %10, %tma_descriptor0_staging_1 {async_task_id = array<i32: 0>} : tensor<128x32xbf16, #blocked> -> !ttg.memdesc<128x32xbf16, #shared, #smem, mutable>
      %11 = ttng.async_tma_copy_local_to_global %tma_descriptor0[%offs_cm, %offs_cn_i_33] %tma_descriptor0_staging_1 {async_task_id = array<i32: 2>} : !tt.tensordesc<128x32xbf16, #shared>, !ttg.memdesc<128x32xbf16, #shared, #smem, mutable> -> !ttg.async.token
      ttng.async_tma_store_token_wait %11   {async_task_id = array<i32: 2>} : !ttg.async.token
      scf.yield {async_task_id = array<i32: 2>} %tile_id_c_13 : i32
    } {async_task_id = array<i32: 0, 1, 2, 3>, tt.data_partition_factor = 2 : i32, tt.smem_budget = 228000 : i32, tt.separate_epilogue_store = true, tt.warp_specialize, ttg.partition.stages = [0 : i32, 1 : i32, 0 : i32, 0 : i32], ttg.partition.types = ["epilogue", "gemm", "epilogue_store", "load"], ttg.warp_specialize.tag = 0 : i32}
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [8, 4], warpsPerCTA = [4, 1], order = [1, 0]}>
#linear = #ttg.linear<{register = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [0, 32], [0, 64]], lane = [[1, 0], [2, 0], [4, 0], [8, 0], [16, 0]], warp = [[32, 0], [64, 0]], block = []}>
#linear1 = #ttg.linear<{register = [[0, 0, 1], [0, 0, 2], [0, 0, 4], [0, 0, 8], [0, 0, 16], [0, 0, 32], [0, 1, 0]], lane = [[1, 0, 0], [2, 0, 0], [4, 0, 0], [8, 0, 0], [16, 0, 0]], warp = [[32, 0, 0], [64, 0, 0]], block = []}>
#linear2 = #ttg.linear<{register = [[0, 1, 0], [0, 2, 0], [0, 4, 0], [0, 8, 0], [0, 16, 0], [0, 32, 0], [0, 0, 1]], lane = [[1, 0, 0], [2, 0, 0], [4, 0, 0], [8, 0, 0], [16, 0, 0]], warp = [[32, 0, 0], [64, 0, 0]], block = []}>
#linear3 = #ttg.linear<{register = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [0, 32]], lane = [[1, 0], [2, 0], [4, 0], [8, 0], [16, 0]], warp = [[32, 0], [64, 0]], block = []}>
#linear4 = #ttg.linear<{register = [[0, 0, 1], [0, 0, 2], [0, 0, 4], [0, 0, 8], [0, 0, 16], [0, 1, 0]], lane = [[1, 0, 0], [2, 0, 0], [4, 0, 0], [8, 0, 0], [16, 0, 0]], warp = [[32, 0, 0], [64, 0, 0]], block = []}>
#linear5 = #ttg.linear<{register = [[0, 1, 0], [0, 2, 0], [0, 4, 0], [0, 8, 0], [0, 16, 0], [0, 0, 1]], lane = [[1, 0, 0], [2, 0, 0], [4, 0, 0], [8, 0, 0], [16, 0, 0]], warp = [[32, 0, 0], [64, 0, 0]], block = []}>
#linear6 = #ttg.linear<{register = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16]], lane = [[1, 0], [2, 0], [4, 0], [8, 0], [16, 0]], warp = [[32, 0], [64, 0]], block = []}>
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 64, transposed = false, elementBitWidth = 16}>
#shared1 = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#shared2 = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = true, elementBitWidth = 16}>
#smem = #ttg.shared_memory
#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 128, colStride = 1, twoCTAs = true>
module attributes {"ttg.cluster-dim-x" = 2 : i32, "ttg.cluster-dim-y" = 1 : i32, "ttg.cluster-dim-z" = 1 : i32, ttg.early_tma_store_lowering = true, ttg.min_reg_auto_ws = 24 : i32, "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32, ttg.use_meta_ws = true, "ttng.two-ctas" = true} {
  tt.func public @multi_tile_2cta(%arg_A: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %arg_B: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %out_ptr0: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %ws_ptr: !tt.ptr<i8> {tt.divisibility = 16 : i32}, %TS: !tt.ptr<i64> {tt.divisibility = 16 : i32}, %tma_descriptor0: !tt.tensordesc<128x32xbf16, #shared>, %tma_descriptor0.shape.0: i32, %tma_descriptor0.shape.1: i32, %tma_descriptor0.stride.0: i64, %tma_descriptor0.stride.1: i64, %a_desc: !tt.tensordesc<128x128xbf16, #shared1>, %a_desc.shape.0: i32, %a_desc.shape.1: i32, %a_desc.stride.0: i64, %a_desc.stride.1: i64, %b_desc: !tt.tensordesc<128x64xbf16, #shared1>, %b_desc.shape.0: i32, %b_desc.shape.1: i32, %b_desc.stride.0: i64, %b_desc.stride.1: i64) attributes {noinline = false} {
    %c32_i32 = arith.constant {async_task_id = array<i32: 2>} 32 : i32
    %b = arith.constant {async_task_id = array<i32: 2, 3>} 64 : i32
    %c96_i32 = arith.constant {async_task_id = array<i32: 2>} 96 : i32
    %c0_i32 = arith.constant {async_task_id = array<i32: 0, 1, 2, 3>} 0 : i32
    %grid_m = arith.constant {async_task_id = array<i32: 2, 3>} 16 : i32
    %k_tiles = arith.constant {async_task_id = array<i32: 0, 1, 2, 3>} 13 : i32
    %c128_i32 = arith.constant {async_task_id = array<i32: 0, 1, 2, 3>} 128 : i32
    %c8_i32 = arith.constant {async_task_id = array<i32: 2, 3>} 8 : i32
    %c148_i32 = arith.constant {async_task_id = array<i32: 0, 1, 2, 3>} 148 : i32
    %c1024_i32 = arith.constant {async_task_id = array<i32: 0, 1, 2, 3>} 1024 : i32
    %c1_i32 = arith.constant {async_task_id = array<i32: 0, 1, 2, 3>} 1 : i32
    %true = arith.constant {async_task_id = array<i32: 0, 1>} true
    %c2_i32 = arith.constant {async_task_id = array<i32: 3>} 2 : i32
    %false = arith.constant {async_task_id = array<i32: 1>} false
    %accumulator, %accumulator_0 = ttng.tmem_alloc : () -> (!ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>, !ttg.async.token)
    %tma_descriptor0_staging_3 = ttg.local_alloc : () -> !ttg.memdesc<128x32xbf16, #shared, #smem, mutable>
    %tma_descriptor0_staging_0 = ttg.local_alloc : () -> !ttg.memdesc<128x32xbf16, #shared, #smem, mutable>
    %tma_descriptor0_staging_2 = ttg.local_alloc : () -> !ttg.memdesc<128x32xbf16, #shared, #smem, mutable>
    %tma_descriptor0_staging_1 = ttg.local_alloc : () -> !ttg.memdesc<128x32xbf16, #shared, #smem, mutable>
    %accumulator_1 = ttg.local_alloc : () -> !ttg.memdesc<128x128xbf16, #shared1, #smem, mutable>
    %b_2 = ttg.local_alloc : () -> !ttg.memdesc<128x64xbf16, #shared1, #smem, mutable>
    %start_pid = tt.get_program_id x {async_task_id = array<i32: 0, 1, 2, 3>} : i32
    %tile_id_c = arith.subi %start_pid, %c148_i32 {async_task_id = array<i32: 2>} : i32
    %b_3 = nvg.cluster_id {async_task_id = array<i32: 3>}
    %b_4 = arith.remsi %b_3, %c2_i32 {async_task_id = array<i32: 3>} : i32
    %b_5 = arith.muli %b_4, %b {async_task_id = array<i32: 3>} : i32
    %tile_id_c_6 = scf.for %tile_id = %start_pid to %c1024_i32 step %c148_i32 iter_args(%tile_id_c_7 = %tile_id_c) -> (i32)  : i32 {
      %group_id = arith.divsi %tile_id, %b {async_task_id = array<i32: 3>} : i32
      %first_pid_m = arith.muli %group_id, %c8_i32 {async_task_id = array<i32: 3>} : i32
      %GROUP_M = arith.subi %grid_m, %first_pid_m {async_task_id = array<i32: 3>} : i32
      %GROUP_M_8 = arith.minsi %GROUP_M, %c8_i32 {async_task_id = array<i32: 3>} : i32
      %pid_m = arith.remsi %tile_id, %GROUP_M_8 {async_task_id = array<i32: 3>} : i32
      %pid_m_9 = arith.addi %first_pid_m, %pid_m {async_task_id = array<i32: 3>} : i32
      %pid_n = arith.remsi %tile_id, %b {async_task_id = array<i32: 3>} : i32
      %pid_n_10 = arith.divsi %pid_n, %GROUP_M_8 {async_task_id = array<i32: 3>} : i32
      %offs_am = arith.muli %pid_m_9, %c128_i32 {async_task_id = array<i32: 3>} : i32
      %offs_bn = arith.muli %pid_n_10, %c128_i32 {async_task_id = array<i32: 3>} : i32
      %b_11 = arith.addi %offs_bn, %b_5 {async_task_id = array<i32: 3>} : i32
      %accumulator_12:2 = scf.for %ki = %c0_i32 to %k_tiles step %c1_i32 iter_args(%accumulator_34 = %false, %accumulator_35 = %accumulator_0) -> (i1, !ttg.async.token)  : i32 {
        %offs_k = arith.muli %ki, %c128_i32 {async_task_id = array<i32: 3>, loop.cluster = 3 : i32, loop.stage = 0 : i32} : i32
        nvws.descriptor_load %a_desc[%offs_k, %offs_am] 32768 %accumulator_1 {async_task_id = array<i32: 3>, loop.cluster = 3 : i32, loop.stage = 0 : i32, multicast = false, two_cta_load} : !tt.tensordesc<128x128xbf16, #shared1>, i32, i32, !ttg.memdesc<128x128xbf16, #shared1, #smem, mutable>
        nvws.descriptor_load %b_desc[%offs_k, %b_11] 16384 %b_2 {async_task_id = array<i32: 3>, loop.cluster = 3 : i32, loop.stage = 0 : i32, multicast = false, two_cta_b, two_cta_load} : !tt.tensordesc<128x64xbf16, #shared1>, i32, i32, !ttg.memdesc<128x64xbf16, #shared1, #smem, mutable>
        %accumulator_36 = ttg.memdesc_trans %accumulator_1 {async_task_id = array<i32: 1>, loop.cluster = 0 : i32, loop.stage = 3 : i32, order = array<i32: 1, 0>} : !ttg.memdesc<128x128xbf16, #shared1, #smem, mutable> -> !ttg.memdesc<128x128xbf16, #shared2, #smem, mutable>
        %accumulator_37 = ttng.tc_gen5_mma %accumulator_36, %b_2, %accumulator[%accumulator_35], %accumulator_34, %true {async_task_id = array<i32: 1>, loop.cluster = 0 : i32, loop.stage = 3 : i32, tt.self_latency = 0 : i32, two_ctas} : !ttg.memdesc<128x128xbf16, #shared2, #smem, mutable>, !ttg.memdesc<128x64xbf16, #shared1, #smem, mutable>, !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
        scf.yield {async_task_id = array<i32: 0, 1>} %true, %accumulator_37 : i1, !ttg.async.token
      } {async_task_id = array<i32: 0, 1, 2, 3>, tt.scheduled_max_stage = 3 : i32}
      %tile_id_c_13 = arith.addi %tile_id_c_7, %c148_i32 {async_task_id = array<i32: 2>} : i32
      %group_id_14 = arith.divsi %tile_id_c_13, %b {async_task_id = array<i32: 2>} : i32
      %first_pid_m_15 = arith.muli %group_id_14, %c8_i32 {async_task_id = array<i32: 2>} : i32
      %GROUP_M_16 = arith.subi %grid_m, %first_pid_m_15 {async_task_id = array<i32: 2>} : i32
      %GROUP_M_17 = arith.minsi %GROUP_M_16, %c8_i32 {async_task_id = array<i32: 2>} : i32
      %pid_m_18 = arith.remsi %tile_id_c_13, %GROUP_M_17 {async_task_id = array<i32: 2>} : i32
      %pid_m_19 = arith.addi %first_pid_m_15, %pid_m_18 {async_task_id = array<i32: 2>} : i32
      %pid_n_20 = arith.remsi %tile_id_c_13, %b {async_task_id = array<i32: 2>} : i32
      %pid_n_21 = arith.divsi %pid_n_20, %GROUP_M_17 {async_task_id = array<i32: 2>} : i32
      %offs_cm = arith.muli %pid_m_19, %c128_i32 {async_task_id = array<i32: 2>} : i32
      %offs_cn = arith.muli %pid_n_21, %c128_i32 {async_task_id = array<i32: 2>} : i32
      %accumulator_22, %accumulator_23 = ttng.tmem_load %accumulator[%accumulator_12#1] {async_task_id = array<i32: 0>} : !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable> -> tensor<128x128xf32, #linear>
      %acc = tt.reshape %accumulator_22 {async_task_id = array<i32: 0>} : tensor<128x128xf32, #linear> -> tensor<128x2x64xf32, #linear1>
      %acc_24 = tt.trans %acc {async_task_id = array<i32: 0>, order = array<i32: 0, 2, 1>} : tensor<128x2x64xf32, #linear1> -> tensor<128x64x2xf32, #linear2>
      %subtiles, %subtiles_25 = tt.split %acc_24 {async_task_id = array<i32: 0>} : tensor<128x64x2xf32, #linear2> -> tensor<128x64xf32, #linear3>
      %acc_26 = tt.reshape %subtiles {async_task_id = array<i32: 0>} : tensor<128x64xf32, #linear3> -> tensor<128x2x32xf32, #linear4>
      %acc_27 = tt.trans %acc_26 {async_task_id = array<i32: 0>, order = array<i32: 0, 2, 1>} : tensor<128x2x32xf32, #linear4> -> tensor<128x32x2xf32, #linear5>
      %left_subtiles, %left_subtiles_28 = tt.split %acc_27 {async_task_id = array<i32: 0>} : tensor<128x32x2xf32, #linear5> -> tensor<128x32xf32, #linear6>
      %acc_29 = tt.reshape %subtiles_25 {async_task_id = array<i32: 0>} : tensor<128x64xf32, #linear3> -> tensor<128x2x32xf32, #linear4>
      %acc_30 = tt.trans %acc_29 {async_task_id = array<i32: 0>, order = array<i32: 0, 2, 1>} : tensor<128x2x32xf32, #linear4> -> tensor<128x32x2xf32, #linear5>
      %right_subtiles, %right_subtiles_31 = tt.split %acc_30 {async_task_id = array<i32: 0>} : tensor<128x32x2xf32, #linear5> -> tensor<128x32xf32, #linear6>
      %0 = arith.truncf %left_subtiles {async_task_id = array<i32: 0>} : tensor<128x32xf32, #linear6> to tensor<128x32xbf16, #linear6>
      %1 = ttg.convert_layout %0 {async_task_id = array<i32: 0>} : tensor<128x32xbf16, #linear6> -> tensor<128x32xbf16, #blocked>
      ttg.local_store %1, %tma_descriptor0_staging_3 {async_task_id = array<i32: 0>} : tensor<128x32xbf16, #blocked> -> !ttg.memdesc<128x32xbf16, #shared, #smem, mutable>
      %2 = ttng.async_tma_copy_local_to_global %tma_descriptor0[%offs_cm, %offs_cn] %tma_descriptor0_staging_3 {async_task_id = array<i32: 2>} : !tt.tensordesc<128x32xbf16, #shared>, !ttg.memdesc<128x32xbf16, #shared, #smem, mutable> -> !ttg.async.token
      ttng.async_tma_store_token_wait %2   {async_task_id = array<i32: 2>} : !ttg.async.token
      %offs_cn_i = arith.addi %offs_cn, %c32_i32 {async_task_id = array<i32: 2>} : i32
      %3 = arith.truncf %left_subtiles_28 {async_task_id = array<i32: 0>} : tensor<128x32xf32, #linear6> to tensor<128x32xbf16, #linear6>
      %4 = ttg.convert_layout %3 {async_task_id = array<i32: 0>} : tensor<128x32xbf16, #linear6> -> tensor<128x32xbf16, #blocked>
      ttg.local_store %4, %tma_descriptor0_staging_0 {async_task_id = array<i32: 0>} : tensor<128x32xbf16, #blocked> -> !ttg.memdesc<128x32xbf16, #shared, #smem, mutable>
      %5 = ttng.async_tma_copy_local_to_global %tma_descriptor0[%offs_cm, %offs_cn_i] %tma_descriptor0_staging_0 {async_task_id = array<i32: 2>} : !tt.tensordesc<128x32xbf16, #shared>, !ttg.memdesc<128x32xbf16, #shared, #smem, mutable> -> !ttg.async.token
      ttng.async_tma_store_token_wait %5   {async_task_id = array<i32: 2>} : !ttg.async.token
      %offs_cn_i_32 = arith.addi %offs_cn, %b {async_task_id = array<i32: 2>} : i32
      %6 = arith.truncf %right_subtiles {async_task_id = array<i32: 0>} : tensor<128x32xf32, #linear6> to tensor<128x32xbf16, #linear6>
      %7 = ttg.convert_layout %6 {async_task_id = array<i32: 0>} : tensor<128x32xbf16, #linear6> -> tensor<128x32xbf16, #blocked>
      ttg.local_store %7, %tma_descriptor0_staging_2 {async_task_id = array<i32: 0>} : tensor<128x32xbf16, #blocked> -> !ttg.memdesc<128x32xbf16, #shared, #smem, mutable>
      %8 = ttng.async_tma_copy_local_to_global %tma_descriptor0[%offs_cm, %offs_cn_i_32] %tma_descriptor0_staging_2 {async_task_id = array<i32: 2>} : !tt.tensordesc<128x32xbf16, #shared>, !ttg.memdesc<128x32xbf16, #shared, #smem, mutable> -> !ttg.async.token
      ttng.async_tma_store_token_wait %8   {async_task_id = array<i32: 2>} : !ttg.async.token
      %offs_cn_i_33 = arith.addi %offs_cn, %c96_i32 {async_task_id = array<i32: 2>} : i32
      %9 = arith.truncf %right_subtiles_31 {async_task_id = array<i32: 0>} : tensor<128x32xf32, #linear6> to tensor<128x32xbf16, #linear6>
      %10 = ttg.convert_layout %9 {async_task_id = array<i32: 0>} : tensor<128x32xbf16, #linear6> -> tensor<128x32xbf16, #blocked>
      ttg.local_store %10, %tma_descriptor0_staging_1 {async_task_id = array<i32: 0>} : tensor<128x32xbf16, #blocked> -> !ttg.memdesc<128x32xbf16, #shared, #smem, mutable>
      %11 = ttng.async_tma_copy_local_to_global %tma_descriptor0[%offs_cm, %offs_cn_i_33] %tma_descriptor0_staging_1 {async_task_id = array<i32: 2>} : !tt.tensordesc<128x32xbf16, #shared>, !ttg.memdesc<128x32xbf16, #shared, #smem, mutable> -> !ttg.async.token
      ttng.async_tma_store_token_wait %11   {async_task_id = array<i32: 2>} : !ttg.async.token
      scf.yield {async_task_id = array<i32: 2>} %tile_id_c_13 : i32
    } {async_task_id = array<i32: 0, 1, 2, 3>, tt.data_partition_factor = 2 : i32, tt.separate_epilogue_store = true, tt.warp_specialize, ttg.partition.stages = [0 : i32, 1 : i32, 0 : i32, 0 : i32], ttg.partition.types = ["epilogue", "gemm", "epilogue_store", "load"], ttg.warp_specialize.tag = 0 : i32}
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [8, 4], warpsPerCTA = [4, 1], order = [1, 0]}>
#linear = #ttg.linear<{register = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [0, 32], [0, 64]], lane = [[1, 0], [2, 0], [4, 0], [8, 0], [16, 0]], warp = [[32, 0], [64, 0]], block = []}>
#linear1 = #ttg.linear<{register = [[0, 0, 1], [0, 0, 2], [0, 0, 4], [0, 0, 8], [0, 0, 16], [0, 0, 32], [0, 1, 0]], lane = [[1, 0, 0], [2, 0, 0], [4, 0, 0], [8, 0, 0], [16, 0, 0]], warp = [[32, 0, 0], [64, 0, 0]], block = []}>
#linear2 = #ttg.linear<{register = [[0, 1, 0], [0, 2, 0], [0, 4, 0], [0, 8, 0], [0, 16, 0], [0, 32, 0], [0, 0, 1]], lane = [[1, 0, 0], [2, 0, 0], [4, 0, 0], [8, 0, 0], [16, 0, 0]], warp = [[32, 0, 0], [64, 0, 0]], block = []}>
#linear3 = #ttg.linear<{register = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [0, 32]], lane = [[1, 0], [2, 0], [4, 0], [8, 0], [16, 0]], warp = [[32, 0], [64, 0]], block = []}>
#linear4 = #ttg.linear<{register = [[0, 0, 1], [0, 0, 2], [0, 0, 4], [0, 0, 8], [0, 0, 16], [0, 1, 0]], lane = [[1, 0, 0], [2, 0, 0], [4, 0, 0], [8, 0, 0], [16, 0, 0]], warp = [[32, 0, 0], [64, 0, 0]], block = []}>
#linear5 = #ttg.linear<{register = [[0, 1, 0], [0, 2, 0], [0, 4, 0], [0, 8, 0], [0, 16, 0], [0, 0, 1]], lane = [[1, 0, 0], [2, 0, 0], [4, 0, 0], [8, 0, 0], [16, 0, 0]], warp = [[32, 0, 0], [64, 0, 0]], block = []}>
#linear6 = #ttg.linear<{register = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16]], lane = [[1, 0], [2, 0], [4, 0], [8, 0], [16, 0]], warp = [[32, 0], [64, 0]], block = []}>
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 64, transposed = false, elementBitWidth = 16}>
#shared1 = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#shared2 = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = true, elementBitWidth = 16}>
#smem = #ttg.shared_memory
#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 128, colStride = 1, twoCTAs = true>
module attributes {"ttg.cluster-dim-x" = 2 : i32, "ttg.cluster-dim-y" = 1 : i32, "ttg.cluster-dim-z" = 1 : i32, ttg.early_tma_store_lowering = true, ttg.min_reg_auto_ws = 24 : i32, "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32, ttg.use_meta_ws = true, "ttng.two-ctas" = true} {
  tt.func public @unknown_lower_bound_2cta(%arg_A: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %arg_B: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %out_ptr0: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %ws_ptr: !tt.ptr<i8> {tt.divisibility = 16 : i32}, %TS: !tt.ptr<i64> {tt.divisibility = 16 : i32}, %tma_descriptor0: !tt.tensordesc<128x32xbf16, #shared>, %tma_descriptor0.shape.0: i32, %tma_descriptor0.shape.1: i32, %tma_descriptor0.stride.0: i64, %tma_descriptor0.stride.1: i64, %a_desc: !tt.tensordesc<128x128xbf16, #shared1>, %a_desc.shape.0: i32, %a_desc.shape.1: i32, %a_desc.stride.0: i64, %a_desc.stride.1: i64, %b_desc: !tt.tensordesc<128x64xbf16, #shared1>, %b_desc.shape.0: i32, %b_desc.shape.1: i32, %b_desc.stride.0: i64, %b_desc.stride.1: i64) attributes {noinline = false} {
    %c32_i32 = arith.constant {async_task_id = array<i32: 2>} 32 : i32
    %b = arith.constant {async_task_id = array<i32: 2, 3>} 64 : i32
    %c96_i32 = arith.constant {async_task_id = array<i32: 2>} 96 : i32
    %c0_i32 = arith.constant {async_task_id = array<i32: 0, 1, 2, 3>} 0 : i32
    %grid_m = arith.constant {async_task_id = array<i32: 2, 3>} 16 : i32
    %k_tiles = arith.constant {async_task_id = array<i32: 0, 1, 2, 3>} 13 : i32
    %c128_i32 = arith.constant {async_task_id = array<i32: 0, 1, 2, 3>} 128 : i32
    %c8_i32 = arith.constant {async_task_id = array<i32: 2, 3>} 8 : i32
    %c148_i32 = arith.constant {async_task_id = array<i32: 0, 1, 2, 3>} 148 : i32
    %c1_i32 = arith.constant {async_task_id = array<i32: 0, 1, 2, 3>} 1 : i32
    %true = arith.constant {async_task_id = array<i32: 0, 1>} true
    %c2_i32 = arith.constant {async_task_id = array<i32: 3>} 2 : i32
    %false = arith.constant {async_task_id = array<i32: 1>} false
    %accumulator, %accumulator_0 = ttng.tmem_alloc : () -> (!ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>, !ttg.async.token)
    %tma_descriptor0_staging_3 = ttg.local_alloc : () -> !ttg.memdesc<128x32xbf16, #shared, #smem, mutable>
    %tma_descriptor0_staging_0 = ttg.local_alloc : () -> !ttg.memdesc<128x32xbf16, #shared, #smem, mutable>
    %tma_descriptor0_staging_2 = ttg.local_alloc : () -> !ttg.memdesc<128x32xbf16, #shared, #smem, mutable>
    %tma_descriptor0_staging_1 = ttg.local_alloc : () -> !ttg.memdesc<128x32xbf16, #shared, #smem, mutable>
    %accumulator_1 = ttg.local_alloc : () -> !ttg.memdesc<128x128xbf16, #shared1, #smem, mutable>
    %b_2 = ttg.local_alloc : () -> !ttg.memdesc<128x64xbf16, #shared1, #smem, mutable>
    %start_pid = tt.get_program_id x {async_task_id = array<i32: 0, 1, 2, 3>} : i32
    %lb = arith.muli %start_pid, %c2_i32 {async_task_id = array<i32: 0, 1, 2, 3>} : i32
    %tile_id_c = arith.subi %start_pid, %c148_i32 {async_task_id = array<i32: 2>} : i32
    %b_3 = nvg.cluster_id {async_task_id = array<i32: 3>}
    %b_4 = arith.remsi %b_3, %c2_i32 {async_task_id = array<i32: 3>} : i32
    %b_5 = arith.muli %b_4, %b {async_task_id = array<i32: 3>} : i32
    %tile_id_c_6 = scf.for %tile_id = %lb to %c128_i32 step %c148_i32 iter_args(%tile_id_c_7 = %tile_id_c) -> (i32)  : i32 {
      %group_id = arith.divsi %tile_id, %b {async_task_id = array<i32: 3>} : i32
      %first_pid_m = arith.muli %group_id, %c8_i32 {async_task_id = array<i32: 3>} : i32
      %GROUP_M = arith.subi %grid_m, %first_pid_m {async_task_id = array<i32: 3>} : i32
      %GROUP_M_8 = arith.minsi %GROUP_M, %c8_i32 {async_task_id = array<i32: 3>} : i32
      %pid_m = arith.remsi %tile_id, %GROUP_M_8 {async_task_id = array<i32: 3>} : i32
      %pid_m_9 = arith.addi %first_pid_m, %pid_m {async_task_id = array<i32: 3>} : i32
      %pid_n = arith.remsi %tile_id, %b {async_task_id = array<i32: 3>} : i32
      %pid_n_10 = arith.divsi %pid_n, %GROUP_M_8 {async_task_id = array<i32: 3>} : i32
      %offs_am = arith.muli %pid_m_9, %c128_i32 {async_task_id = array<i32: 3>} : i32
      %offs_bn = arith.muli %pid_n_10, %c128_i32 {async_task_id = array<i32: 3>} : i32
      %b_11 = arith.addi %offs_bn, %b_5 {async_task_id = array<i32: 3>} : i32
      %accumulator_12:2 = scf.for %ki = %c0_i32 to %k_tiles step %c1_i32 iter_args(%accumulator_34 = %false, %accumulator_35 = %accumulator_0) -> (i1, !ttg.async.token)  : i32 {
        %offs_k = arith.muli %ki, %c128_i32 {async_task_id = array<i32: 3>, loop.cluster = 3 : i32, loop.stage = 0 : i32} : i32
        nvws.descriptor_load %a_desc[%offs_k, %offs_am] 32768 %accumulator_1 {async_task_id = array<i32: 3>, loop.cluster = 3 : i32, loop.stage = 0 : i32, multicast = false, two_cta_load} : !tt.tensordesc<128x128xbf16, #shared1>, i32, i32, !ttg.memdesc<128x128xbf16, #shared1, #smem, mutable>
        nvws.descriptor_load %b_desc[%offs_k, %b_11] 16384 %b_2 {async_task_id = array<i32: 3>, loop.cluster = 3 : i32, loop.stage = 0 : i32, multicast = false, two_cta_b, two_cta_load} : !tt.tensordesc<128x64xbf16, #shared1>, i32, i32, !ttg.memdesc<128x64xbf16, #shared1, #smem, mutable>
        %accumulator_36 = ttg.memdesc_trans %accumulator_1 {async_task_id = array<i32: 1>, loop.cluster = 0 : i32, loop.stage = 3 : i32, order = array<i32: 1, 0>} : !ttg.memdesc<128x128xbf16, #shared1, #smem, mutable> -> !ttg.memdesc<128x128xbf16, #shared2, #smem, mutable>
        %accumulator_37 = ttng.tc_gen5_mma %accumulator_36, %b_2, %accumulator[%accumulator_35], %accumulator_34, %true {async_task_id = array<i32: 1>, loop.cluster = 0 : i32, loop.stage = 3 : i32, tt.self_latency = 0 : i32, two_ctas} : !ttg.memdesc<128x128xbf16, #shared2, #smem, mutable>, !ttg.memdesc<128x64xbf16, #shared1, #smem, mutable>, !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
        scf.yield {async_task_id = array<i32: 0, 1>} %true, %accumulator_37 : i1, !ttg.async.token
      } {async_task_id = array<i32: 0, 1, 2, 3>, tt.scheduled_max_stage = 3 : i32}
      %tile_id_c_13 = arith.addi %tile_id_c_7, %c148_i32 {async_task_id = array<i32: 2>} : i32
      %group_id_14 = arith.divsi %tile_id_c_13, %b {async_task_id = array<i32: 2>} : i32
      %first_pid_m_15 = arith.muli %group_id_14, %c8_i32 {async_task_id = array<i32: 2>} : i32
      %GROUP_M_16 = arith.subi %grid_m, %first_pid_m_15 {async_task_id = array<i32: 2>} : i32
      %GROUP_M_17 = arith.minsi %GROUP_M_16, %c8_i32 {async_task_id = array<i32: 2>} : i32
      %pid_m_18 = arith.remsi %tile_id_c_13, %GROUP_M_17 {async_task_id = array<i32: 2>} : i32
      %pid_m_19 = arith.addi %first_pid_m_15, %pid_m_18 {async_task_id = array<i32: 2>} : i32
      %pid_n_20 = arith.remsi %tile_id_c_13, %b {async_task_id = array<i32: 2>} : i32
      %pid_n_21 = arith.divsi %pid_n_20, %GROUP_M_17 {async_task_id = array<i32: 2>} : i32
      %offs_cm = arith.muli %pid_m_19, %c128_i32 {async_task_id = array<i32: 2>} : i32
      %offs_cn = arith.muli %pid_n_21, %c128_i32 {async_task_id = array<i32: 2>} : i32
      %accumulator_22, %accumulator_23 = ttng.tmem_load %accumulator[%accumulator_12#1] {async_task_id = array<i32: 0>} : !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable> -> tensor<128x128xf32, #linear>
      %acc = tt.reshape %accumulator_22 {async_task_id = array<i32: 0>} : tensor<128x128xf32, #linear> -> tensor<128x2x64xf32, #linear1>
      %acc_24 = tt.trans %acc {async_task_id = array<i32: 0>, order = array<i32: 0, 2, 1>} : tensor<128x2x64xf32, #linear1> -> tensor<128x64x2xf32, #linear2>
      %subtiles, %subtiles_25 = tt.split %acc_24 {async_task_id = array<i32: 0>} : tensor<128x64x2xf32, #linear2> -> tensor<128x64xf32, #linear3>
      %acc_26 = tt.reshape %subtiles {async_task_id = array<i32: 0>} : tensor<128x64xf32, #linear3> -> tensor<128x2x32xf32, #linear4>
      %acc_27 = tt.trans %acc_26 {async_task_id = array<i32: 0>, order = array<i32: 0, 2, 1>} : tensor<128x2x32xf32, #linear4> -> tensor<128x32x2xf32, #linear5>
      %left_subtiles, %left_subtiles_28 = tt.split %acc_27 {async_task_id = array<i32: 0>} : tensor<128x32x2xf32, #linear5> -> tensor<128x32xf32, #linear6>
      %acc_29 = tt.reshape %subtiles_25 {async_task_id = array<i32: 0>} : tensor<128x64xf32, #linear3> -> tensor<128x2x32xf32, #linear4>
      %acc_30 = tt.trans %acc_29 {async_task_id = array<i32: 0>, order = array<i32: 0, 2, 1>} : tensor<128x2x32xf32, #linear4> -> tensor<128x32x2xf32, #linear5>
      %right_subtiles, %right_subtiles_31 = tt.split %acc_30 {async_task_id = array<i32: 0>} : tensor<128x32x2xf32, #linear5> -> tensor<128x32xf32, #linear6>
      %0 = arith.truncf %left_subtiles {async_task_id = array<i32: 0>} : tensor<128x32xf32, #linear6> to tensor<128x32xbf16, #linear6>
      %1 = ttg.convert_layout %0 {async_task_id = array<i32: 0>} : tensor<128x32xbf16, #linear6> -> tensor<128x32xbf16, #blocked>
      ttg.local_store %1, %tma_descriptor0_staging_3 {async_task_id = array<i32: 0>} : tensor<128x32xbf16, #blocked> -> !ttg.memdesc<128x32xbf16, #shared, #smem, mutable>
      %2 = ttng.async_tma_copy_local_to_global %tma_descriptor0[%offs_cm, %offs_cn] %tma_descriptor0_staging_3 {async_task_id = array<i32: 2>} : !tt.tensordesc<128x32xbf16, #shared>, !ttg.memdesc<128x32xbf16, #shared, #smem, mutable> -> !ttg.async.token
      ttng.async_tma_store_token_wait %2   {async_task_id = array<i32: 2>} : !ttg.async.token
      %offs_cn_i = arith.addi %offs_cn, %c32_i32 {async_task_id = array<i32: 2>} : i32
      %3 = arith.truncf %left_subtiles_28 {async_task_id = array<i32: 0>} : tensor<128x32xf32, #linear6> to tensor<128x32xbf16, #linear6>
      %4 = ttg.convert_layout %3 {async_task_id = array<i32: 0>} : tensor<128x32xbf16, #linear6> -> tensor<128x32xbf16, #blocked>
      ttg.local_store %4, %tma_descriptor0_staging_0 {async_task_id = array<i32: 0>} : tensor<128x32xbf16, #blocked> -> !ttg.memdesc<128x32xbf16, #shared, #smem, mutable>
      %5 = ttng.async_tma_copy_local_to_global %tma_descriptor0[%offs_cm, %offs_cn_i] %tma_descriptor0_staging_0 {async_task_id = array<i32: 2>} : !tt.tensordesc<128x32xbf16, #shared>, !ttg.memdesc<128x32xbf16, #shared, #smem, mutable> -> !ttg.async.token
      ttng.async_tma_store_token_wait %5   {async_task_id = array<i32: 2>} : !ttg.async.token
      %offs_cn_i_32 = arith.addi %offs_cn, %b {async_task_id = array<i32: 2>} : i32
      %6 = arith.truncf %right_subtiles {async_task_id = array<i32: 0>} : tensor<128x32xf32, #linear6> to tensor<128x32xbf16, #linear6>
      %7 = ttg.convert_layout %6 {async_task_id = array<i32: 0>} : tensor<128x32xbf16, #linear6> -> tensor<128x32xbf16, #blocked>
      ttg.local_store %7, %tma_descriptor0_staging_2 {async_task_id = array<i32: 0>} : tensor<128x32xbf16, #blocked> -> !ttg.memdesc<128x32xbf16, #shared, #smem, mutable>
      %8 = ttng.async_tma_copy_local_to_global %tma_descriptor0[%offs_cm, %offs_cn_i_32] %tma_descriptor0_staging_2 {async_task_id = array<i32: 2>} : !tt.tensordesc<128x32xbf16, #shared>, !ttg.memdesc<128x32xbf16, #shared, #smem, mutable> -> !ttg.async.token
      ttng.async_tma_store_token_wait %8   {async_task_id = array<i32: 2>} : !ttg.async.token
      %offs_cn_i_33 = arith.addi %offs_cn, %c96_i32 {async_task_id = array<i32: 2>} : i32
      %9 = arith.truncf %right_subtiles_31 {async_task_id = array<i32: 0>} : tensor<128x32xf32, #linear6> to tensor<128x32xbf16, #linear6>
      %10 = ttg.convert_layout %9 {async_task_id = array<i32: 0>} : tensor<128x32xbf16, #linear6> -> tensor<128x32xbf16, #blocked>
      ttg.local_store %10, %tma_descriptor0_staging_1 {async_task_id = array<i32: 0>} : tensor<128x32xbf16, #blocked> -> !ttg.memdesc<128x32xbf16, #shared, #smem, mutable>
      %11 = ttng.async_tma_copy_local_to_global %tma_descriptor0[%offs_cm, %offs_cn_i_33] %tma_descriptor0_staging_1 {async_task_id = array<i32: 2>} : !tt.tensordesc<128x32xbf16, #shared>, !ttg.memdesc<128x32xbf16, #shared, #smem, mutable> -> !ttg.async.token
      ttng.async_tma_store_token_wait %11   {async_task_id = array<i32: 2>} : !ttg.async.token
      scf.yield {async_task_id = array<i32: 2>} %tile_id_c_13 : i32
    } {async_task_id = array<i32: 0, 1, 2, 3>, tt.data_partition_factor = 2 : i32, tt.separate_epilogue_store = true, tt.warp_specialize, ttg.partition.stages = [0 : i32, 1 : i32, 0 : i32, 0 : i32], ttg.partition.types = ["epilogue", "gemm", "epilogue_store", "load"], ttg.warp_specialize.tag = 0 : i32}
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [8, 4], warpsPerCTA = [4, 1], order = [1, 0]}>
#linear = #ttg.linear<{register = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [0, 32], [0, 64]], lane = [[1, 0], [2, 0], [4, 0], [8, 0], [16, 0]], warp = [[32, 0], [64, 0]], block = []}>
#linear1 = #ttg.linear<{register = [[0, 0, 1], [0, 0, 2], [0, 0, 4], [0, 0, 8], [0, 0, 16], [0, 0, 32], [0, 1, 0]], lane = [[1, 0, 0], [2, 0, 0], [4, 0, 0], [8, 0, 0], [16, 0, 0]], warp = [[32, 0, 0], [64, 0, 0]], block = []}>
#linear2 = #ttg.linear<{register = [[0, 1, 0], [0, 2, 0], [0, 4, 0], [0, 8, 0], [0, 16, 0], [0, 32, 0], [0, 0, 1]], lane = [[1, 0, 0], [2, 0, 0], [4, 0, 0], [8, 0, 0], [16, 0, 0]], warp = [[32, 0, 0], [64, 0, 0]], block = []}>
#linear3 = #ttg.linear<{register = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [0, 32]], lane = [[1, 0], [2, 0], [4, 0], [8, 0], [16, 0]], warp = [[32, 0], [64, 0]], block = []}>
#linear4 = #ttg.linear<{register = [[0, 0, 1], [0, 0, 2], [0, 0, 4], [0, 0, 8], [0, 0, 16], [0, 1, 0]], lane = [[1, 0, 0], [2, 0, 0], [4, 0, 0], [8, 0, 0], [16, 0, 0]], warp = [[32, 0, 0], [64, 0, 0]], block = []}>
#linear5 = #ttg.linear<{register = [[0, 1, 0], [0, 2, 0], [0, 4, 0], [0, 8, 0], [0, 16, 0], [0, 0, 1]], lane = [[1, 0, 0], [2, 0, 0], [4, 0, 0], [8, 0, 0], [16, 0, 0]], warp = [[32, 0, 0], [64, 0, 0]], block = []}>
#linear6 = #ttg.linear<{register = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16]], lane = [[1, 0], [2, 0], [4, 0], [8, 0], [16, 0]], warp = [[32, 0], [64, 0]], block = []}>
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 64, transposed = false, elementBitWidth = 16}>
#shared1 = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#shared2 = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = true, elementBitWidth = 16}>
#smem = #ttg.shared_memory
#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 128, colStride = 1, twoCTAs = true>
module attributes {"ttg.cluster-dim-x" = 2 : i32, "ttg.cluster-dim-y" = 1 : i32, "ttg.cluster-dim-z" = 1 : i32, ttg.early_tma_store_lowering = true, ttg.min_reg_auto_ws = 24 : i32, "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32, ttg.use_meta_ws = true, "ttng.two-ctas" = true} {
  tt.func public @unsigned_loop_2cta(%arg_A: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %arg_B: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %out_ptr0: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %ws_ptr: !tt.ptr<i8> {tt.divisibility = 16 : i32}, %TS: !tt.ptr<i64> {tt.divisibility = 16 : i32}, %tma_descriptor0: !tt.tensordesc<128x32xbf16, #shared>, %tma_descriptor0.shape.0: i32, %tma_descriptor0.shape.1: i32, %tma_descriptor0.stride.0: i64, %tma_descriptor0.stride.1: i64, %a_desc: !tt.tensordesc<128x128xbf16, #shared1>, %a_desc.shape.0: i32, %a_desc.shape.1: i32, %a_desc.stride.0: i64, %a_desc.stride.1: i64, %b_desc: !tt.tensordesc<128x64xbf16, #shared1>, %b_desc.shape.0: i32, %b_desc.shape.1: i32, %b_desc.stride.0: i64, %b_desc.stride.1: i64) attributes {noinline = false} {
    %c32_i32 = arith.constant {async_task_id = array<i32: 2>} 32 : i32
    %b = arith.constant {async_task_id = array<i32: 2, 3>} 64 : i32
    %c96_i32 = arith.constant {async_task_id = array<i32: 2>} 96 : i32
    %c0_i32 = arith.constant {async_task_id = array<i32: 0, 1, 2, 3>} 0 : i32
    %grid_m = arith.constant {async_task_id = array<i32: 2, 3>} 16 : i32
    %k_tiles = arith.constant {async_task_id = array<i32: 0, 1, 2, 3>} 13 : i32
    %c128_i32 = arith.constant {async_task_id = array<i32: 0, 1, 2, 3>} 128 : i32
    %c8_i32 = arith.constant {async_task_id = array<i32: 2, 3>} 8 : i32
    %c148_i32 = arith.constant {async_task_id = array<i32: 0, 1, 2, 3>} 148 : i32
    %c1_i32 = arith.constant {async_task_id = array<i32: 0, 1, 2, 3>} 1 : i32
    %true = arith.constant {async_task_id = array<i32: 0, 1>} true
    %c2_i32 = arith.constant {async_task_id = array<i32: 3>} 2 : i32
    %false = arith.constant {async_task_id = array<i32: 1>} false
    %accumulator, %accumulator_0 = ttng.tmem_alloc : () -> (!ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>, !ttg.async.token)
    %tma_descriptor0_staging_3 = ttg.local_alloc : () -> !ttg.memdesc<128x32xbf16, #shared, #smem, mutable>
    %tma_descriptor0_staging_0 = ttg.local_alloc : () -> !ttg.memdesc<128x32xbf16, #shared, #smem, mutable>
    %tma_descriptor0_staging_2 = ttg.local_alloc : () -> !ttg.memdesc<128x32xbf16, #shared, #smem, mutable>
    %tma_descriptor0_staging_1 = ttg.local_alloc : () -> !ttg.memdesc<128x32xbf16, #shared, #smem, mutable>
    %accumulator_1 = ttg.local_alloc : () -> !ttg.memdesc<128x128xbf16, #shared1, #smem, mutable>
    %b_2 = ttg.local_alloc : () -> !ttg.memdesc<128x64xbf16, #shared1, #smem, mutable>
    %start_pid = tt.get_program_id x {async_task_id = array<i32: 0, 1, 2, 3>} : i32
    %tile_id_c = arith.subi %start_pid, %c148_i32 {async_task_id = array<i32: 2>} : i32
    %b_3 = nvg.cluster_id {async_task_id = array<i32: 3>}
    %b_4 = arith.remsi %b_3, %c2_i32 {async_task_id = array<i32: 3>} : i32
    %b_5 = arith.muli %b_4, %b {async_task_id = array<i32: 3>} : i32
    %tile_id_c_6 = scf.for unsigned %tile_id = %start_pid to %c128_i32 step %c148_i32 iter_args(%tile_id_c_7 = %tile_id_c) -> (i32)  : i32 {
      %group_id = arith.divsi %tile_id, %b {async_task_id = array<i32: 3>} : i32
      %first_pid_m = arith.muli %group_id, %c8_i32 {async_task_id = array<i32: 3>} : i32
      %GROUP_M = arith.subi %grid_m, %first_pid_m {async_task_id = array<i32: 3>} : i32
      %GROUP_M_8 = arith.minsi %GROUP_M, %c8_i32 {async_task_id = array<i32: 3>} : i32
      %pid_m = arith.remsi %tile_id, %GROUP_M_8 {async_task_id = array<i32: 3>} : i32
      %pid_m_9 = arith.addi %first_pid_m, %pid_m {async_task_id = array<i32: 3>} : i32
      %pid_n = arith.remsi %tile_id, %b {async_task_id = array<i32: 3>} : i32
      %pid_n_10 = arith.divsi %pid_n, %GROUP_M_8 {async_task_id = array<i32: 3>} : i32
      %offs_am = arith.muli %pid_m_9, %c128_i32 {async_task_id = array<i32: 3>} : i32
      %offs_bn = arith.muli %pid_n_10, %c128_i32 {async_task_id = array<i32: 3>} : i32
      %b_11 = arith.addi %offs_bn, %b_5 {async_task_id = array<i32: 3>} : i32
      %accumulator_12:2 = scf.for %ki = %c0_i32 to %k_tiles step %c1_i32 iter_args(%accumulator_34 = %false, %accumulator_35 = %accumulator_0) -> (i1, !ttg.async.token)  : i32 {
        %offs_k = arith.muli %ki, %c128_i32 {async_task_id = array<i32: 3>, loop.cluster = 3 : i32, loop.stage = 0 : i32} : i32
        nvws.descriptor_load %a_desc[%offs_k, %offs_am] 32768 %accumulator_1 {async_task_id = array<i32: 3>, loop.cluster = 3 : i32, loop.stage = 0 : i32, multicast = false, two_cta_load} : !tt.tensordesc<128x128xbf16, #shared1>, i32, i32, !ttg.memdesc<128x128xbf16, #shared1, #smem, mutable>
        nvws.descriptor_load %b_desc[%offs_k, %b_11] 16384 %b_2 {async_task_id = array<i32: 3>, loop.cluster = 3 : i32, loop.stage = 0 : i32, multicast = false, two_cta_b, two_cta_load} : !tt.tensordesc<128x64xbf16, #shared1>, i32, i32, !ttg.memdesc<128x64xbf16, #shared1, #smem, mutable>
        %accumulator_36 = ttg.memdesc_trans %accumulator_1 {async_task_id = array<i32: 1>, loop.cluster = 0 : i32, loop.stage = 3 : i32, order = array<i32: 1, 0>} : !ttg.memdesc<128x128xbf16, #shared1, #smem, mutable> -> !ttg.memdesc<128x128xbf16, #shared2, #smem, mutable>
        %accumulator_37 = ttng.tc_gen5_mma %accumulator_36, %b_2, %accumulator[%accumulator_35], %accumulator_34, %true {async_task_id = array<i32: 1>, loop.cluster = 0 : i32, loop.stage = 3 : i32, tt.self_latency = 0 : i32, two_ctas} : !ttg.memdesc<128x128xbf16, #shared2, #smem, mutable>, !ttg.memdesc<128x64xbf16, #shared1, #smem, mutable>, !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
        scf.yield {async_task_id = array<i32: 0, 1>} %true, %accumulator_37 : i1, !ttg.async.token
      } {async_task_id = array<i32: 0, 1, 2, 3>, tt.scheduled_max_stage = 3 : i32}
      %tile_id_c_13 = arith.addi %tile_id_c_7, %c148_i32 {async_task_id = array<i32: 2>} : i32
      %group_id_14 = arith.divsi %tile_id_c_13, %b {async_task_id = array<i32: 2>} : i32
      %first_pid_m_15 = arith.muli %group_id_14, %c8_i32 {async_task_id = array<i32: 2>} : i32
      %GROUP_M_16 = arith.subi %grid_m, %first_pid_m_15 {async_task_id = array<i32: 2>} : i32
      %GROUP_M_17 = arith.minsi %GROUP_M_16, %c8_i32 {async_task_id = array<i32: 2>} : i32
      %pid_m_18 = arith.remsi %tile_id_c_13, %GROUP_M_17 {async_task_id = array<i32: 2>} : i32
      %pid_m_19 = arith.addi %first_pid_m_15, %pid_m_18 {async_task_id = array<i32: 2>} : i32
      %pid_n_20 = arith.remsi %tile_id_c_13, %b {async_task_id = array<i32: 2>} : i32
      %pid_n_21 = arith.divsi %pid_n_20, %GROUP_M_17 {async_task_id = array<i32: 2>} : i32
      %offs_cm = arith.muli %pid_m_19, %c128_i32 {async_task_id = array<i32: 2>} : i32
      %offs_cn = arith.muli %pid_n_21, %c128_i32 {async_task_id = array<i32: 2>} : i32
      %accumulator_22, %accumulator_23 = ttng.tmem_load %accumulator[%accumulator_12#1] {async_task_id = array<i32: 0>} : !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable> -> tensor<128x128xf32, #linear>
      %acc = tt.reshape %accumulator_22 {async_task_id = array<i32: 0>} : tensor<128x128xf32, #linear> -> tensor<128x2x64xf32, #linear1>
      %acc_24 = tt.trans %acc {async_task_id = array<i32: 0>, order = array<i32: 0, 2, 1>} : tensor<128x2x64xf32, #linear1> -> tensor<128x64x2xf32, #linear2>
      %subtiles, %subtiles_25 = tt.split %acc_24 {async_task_id = array<i32: 0>} : tensor<128x64x2xf32, #linear2> -> tensor<128x64xf32, #linear3>
      %acc_26 = tt.reshape %subtiles {async_task_id = array<i32: 0>} : tensor<128x64xf32, #linear3> -> tensor<128x2x32xf32, #linear4>
      %acc_27 = tt.trans %acc_26 {async_task_id = array<i32: 0>, order = array<i32: 0, 2, 1>} : tensor<128x2x32xf32, #linear4> -> tensor<128x32x2xf32, #linear5>
      %left_subtiles, %left_subtiles_28 = tt.split %acc_27 {async_task_id = array<i32: 0>} : tensor<128x32x2xf32, #linear5> -> tensor<128x32xf32, #linear6>
      %acc_29 = tt.reshape %subtiles_25 {async_task_id = array<i32: 0>} : tensor<128x64xf32, #linear3> -> tensor<128x2x32xf32, #linear4>
      %acc_30 = tt.trans %acc_29 {async_task_id = array<i32: 0>, order = array<i32: 0, 2, 1>} : tensor<128x2x32xf32, #linear4> -> tensor<128x32x2xf32, #linear5>
      %right_subtiles, %right_subtiles_31 = tt.split %acc_30 {async_task_id = array<i32: 0>} : tensor<128x32x2xf32, #linear5> -> tensor<128x32xf32, #linear6>
      %0 = arith.truncf %left_subtiles {async_task_id = array<i32: 0>} : tensor<128x32xf32, #linear6> to tensor<128x32xbf16, #linear6>
      %1 = ttg.convert_layout %0 {async_task_id = array<i32: 0>} : tensor<128x32xbf16, #linear6> -> tensor<128x32xbf16, #blocked>
      ttg.local_store %1, %tma_descriptor0_staging_3 {async_task_id = array<i32: 0>} : tensor<128x32xbf16, #blocked> -> !ttg.memdesc<128x32xbf16, #shared, #smem, mutable>
      %2 = ttng.async_tma_copy_local_to_global %tma_descriptor0[%offs_cm, %offs_cn] %tma_descriptor0_staging_3 {async_task_id = array<i32: 2>} : !tt.tensordesc<128x32xbf16, #shared>, !ttg.memdesc<128x32xbf16, #shared, #smem, mutable> -> !ttg.async.token
      ttng.async_tma_store_token_wait %2   {async_task_id = array<i32: 2>} : !ttg.async.token
      %offs_cn_i = arith.addi %offs_cn, %c32_i32 {async_task_id = array<i32: 2>} : i32
      %3 = arith.truncf %left_subtiles_28 {async_task_id = array<i32: 0>} : tensor<128x32xf32, #linear6> to tensor<128x32xbf16, #linear6>
      %4 = ttg.convert_layout %3 {async_task_id = array<i32: 0>} : tensor<128x32xbf16, #linear6> -> tensor<128x32xbf16, #blocked>
      ttg.local_store %4, %tma_descriptor0_staging_0 {async_task_id = array<i32: 0>} : tensor<128x32xbf16, #blocked> -> !ttg.memdesc<128x32xbf16, #shared, #smem, mutable>
      %5 = ttng.async_tma_copy_local_to_global %tma_descriptor0[%offs_cm, %offs_cn_i] %tma_descriptor0_staging_0 {async_task_id = array<i32: 2>} : !tt.tensordesc<128x32xbf16, #shared>, !ttg.memdesc<128x32xbf16, #shared, #smem, mutable> -> !ttg.async.token
      ttng.async_tma_store_token_wait %5   {async_task_id = array<i32: 2>} : !ttg.async.token
      %offs_cn_i_32 = arith.addi %offs_cn, %b {async_task_id = array<i32: 2>} : i32
      %6 = arith.truncf %right_subtiles {async_task_id = array<i32: 0>} : tensor<128x32xf32, #linear6> to tensor<128x32xbf16, #linear6>
      %7 = ttg.convert_layout %6 {async_task_id = array<i32: 0>} : tensor<128x32xbf16, #linear6> -> tensor<128x32xbf16, #blocked>
      ttg.local_store %7, %tma_descriptor0_staging_2 {async_task_id = array<i32: 0>} : tensor<128x32xbf16, #blocked> -> !ttg.memdesc<128x32xbf16, #shared, #smem, mutable>
      %8 = ttng.async_tma_copy_local_to_global %tma_descriptor0[%offs_cm, %offs_cn_i_32] %tma_descriptor0_staging_2 {async_task_id = array<i32: 2>} : !tt.tensordesc<128x32xbf16, #shared>, !ttg.memdesc<128x32xbf16, #shared, #smem, mutable> -> !ttg.async.token
      ttng.async_tma_store_token_wait %8   {async_task_id = array<i32: 2>} : !ttg.async.token
      %offs_cn_i_33 = arith.addi %offs_cn, %c96_i32 {async_task_id = array<i32: 2>} : i32
      %9 = arith.truncf %right_subtiles_31 {async_task_id = array<i32: 0>} : tensor<128x32xf32, #linear6> to tensor<128x32xbf16, #linear6>
      %10 = ttg.convert_layout %9 {async_task_id = array<i32: 0>} : tensor<128x32xbf16, #linear6> -> tensor<128x32xbf16, #blocked>
      ttg.local_store %10, %tma_descriptor0_staging_1 {async_task_id = array<i32: 0>} : tensor<128x32xbf16, #blocked> -> !ttg.memdesc<128x32xbf16, #shared, #smem, mutable>
      %11 = ttng.async_tma_copy_local_to_global %tma_descriptor0[%offs_cm, %offs_cn_i_33] %tma_descriptor0_staging_1 {async_task_id = array<i32: 2>} : !tt.tensordesc<128x32xbf16, #shared>, !ttg.memdesc<128x32xbf16, #shared, #smem, mutable> -> !ttg.async.token
      ttng.async_tma_store_token_wait %11   {async_task_id = array<i32: 2>} : !ttg.async.token
      scf.yield {async_task_id = array<i32: 2>} %tile_id_c_13 : i32
    } {async_task_id = array<i32: 0, 1, 2, 3>, tt.data_partition_factor = 2 : i32, tt.separate_epilogue_store = true, tt.warp_specialize, ttg.partition.stages = [0 : i32, 1 : i32, 0 : i32, 0 : i32], ttg.partition.types = ["epilogue", "gemm", "epilogue_store", "load"], ttg.warp_specialize.tag = 0 : i32}
    tt.return
  }
}
