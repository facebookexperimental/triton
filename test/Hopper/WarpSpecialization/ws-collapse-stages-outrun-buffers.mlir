// RUN: triton-opt %s --nvgpu-warp-specialization="num-stages=6 capability=100 smem-budget=232448" | FileCheck %s

// Persistent GEMM with a single K tile (no inner loop) and a TMA-loaded
// epilogue input that is converted in the load partition. In the original
// loop schedule the operand loads are in stage 0 and the epilogue-input
// conversion in stage 3, and code partitioning puts both in the load
// partition. Expanding that loop would issue the operand loads of tile i + 3
// before the epilogue input of tile i is handed off. The operand buffers have
// 2 copies and the staging buffer 1, so the producer either waits on a buffer
// that the MMA releases only after the epilogue consumed the input it has not
// sent yet (deadlock), or overwrites the staging buffer before reading it.
// The load partition's loop is given a single stage instead. The
// computation partition only reads channels filled by other partitions (each
// synchronized by its own barrier), so its schedule is kept.

// CHECK-LABEL: @k1_epi
// CHECK: default {
// CHECK: scf.for
// CHECK: } {{.*}}tt.scheduled_max_stage = 5
// CHECK: partition0(
// CHECK: scf.for
// CHECK-NOT: loop.stage = {{[1-9]}}
// CHECK: } {{.*}}tt.scheduled_max_stage = 0
// CHECK: partition1(
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [1, 4], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked2 = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [2, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
#linear = #ttg.linear<{register = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [0, 32], [0, 64]], lane = [[1, 0], [2, 0], [4, 0], [8, 0], [16, 0]], warp = [[32, 0], [64, 0]], block = []}>
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#shared1 = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = true, elementBitWidth = 16}>
#smem = #ttg.shared_memory
#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 128, colStride = 1>
module attributes {"ttg.cluster-dim-x" = 1 : i32, "ttg.cluster-dim-y" = 1 : i32, "ttg.cluster-dim-z" = 1 : i32, ttg.early_tma_store_lowering = true, ttg.min_reg_auto_ws = 24 : i32, "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32, ttg.use_meta_ws = true, "ttng.two-ctas" = false} {
  tt.func public @k1_epi(%a_desc: !tt.tensordesc<128x64xbf16, #shared>, %a_desc.shape.0: i32, %a_desc.shape.1: i32, %a_desc.stride.0: i64, %a_desc.stride.1: i64, %b_desc: !tt.tensordesc<128x64xbf16, #shared>, %b_desc.shape.0: i32, %b_desc.shape.1: i32, %b_desc.stride.0: i64, %b_desc.stride.1: i64, %c_desc: !tt.tensordesc<128x128xbf16, #shared>, %c_desc.shape.0: i32, %c_desc.shape.1: i32, %c_desc.stride.0: i64, %c_desc.stride.1: i64, %out_ptr: !tt.ptr<f32>, %M: i32, %N: i32) attributes {noinline = false} {
    %true = arith.constant true
    %c148_i32 = arith.constant 148 : i32
    %c0_i32 = arith.constant 0 : i32
    %c128_i32 = arith.constant 128 : i32
    %num_tiles = arith.divsi %M, %c128_i32 : i32
    %num_tiles_0 = arith.divsi %N, %c128_i32 : i32
    %num_tiles_1 = arith.muli %num_tiles, %num_tiles_0 : i32
    %0 = tt.get_program_id x : i32
    %offs_m = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %offs_m_2 = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %1 = tt.splat %N : i32 -> tensor<128x1xi32, #blocked>
    %2 = tt.splat %out_ptr : !tt.ptr<f32> -> tensor<128x1x!tt.ptr<f32>, #blocked>
    %acc, %acc_3 = ttng.tmem_alloc : () -> (!ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>, !ttg.async.token)
    %3 = scf.for %tile = %0 to %num_tiles_1 step %c148_i32 iter_args(%acc_4 = %acc_3) -> (!ttg.async.token)  : i32 {
      %pm = arith.divsi %tile, %num_tiles_0 {loop.cluster = 5 : i32, loop.stage = 0 : i32, ttg.partition = array<i32: 1>} : i32
      %pn = arith.remsi %tile, %num_tiles_0 {loop.cluster = 5 : i32, loop.stage = 0 : i32, ttg.partition = array<i32: 1>} : i32
      %a = arith.muli %pm, %c128_i32 {loop.cluster = 5 : i32, loop.stage = 0 : i32, ttg.partition = array<i32: 1>} : i32
      %a_5 = tt.descriptor_load %a_desc[%a, %c0_i32] {loop.cluster = 5 : i32, loop.stage = 0 : i32, ttg.partition = array<i32: 1>} : !tt.tensordesc<128x64xbf16, #shared> -> tensor<128x64xbf16, #blocked1>
      %a_6 = ttg.local_alloc %a_5 {loop.cluster = 2 : i32, loop.stage = 3 : i32, ttg.partition = array<i32: 1>} : (tensor<128x64xbf16, #blocked1>) -> !ttg.memdesc<128x64xbf16, #shared, #smem>
      %b = arith.muli %pn, %c128_i32 {loop.cluster = 5 : i32, loop.stage = 0 : i32, ttg.partition = array<i32: 1>} : i32
      %b_7 = tt.descriptor_load %b_desc[%b, %c0_i32] {loop.cluster = 5 : i32, loop.stage = 0 : i32, ttg.partition = array<i32: 1>} : !tt.tensordesc<128x64xbf16, #shared> -> tensor<128x64xbf16, #blocked1>
      %acc_8 = ttg.local_alloc %b_7 {loop.cluster = 2 : i32, loop.stage = 3 : i32, ttg.partition = array<i32: 1>} : (tensor<128x64xbf16, #blocked1>) -> !ttg.memdesc<128x64xbf16, #shared, #smem>
      %acc_9 = ttg.memdesc_trans %acc_8 {loop.cluster = 2 : i32, loop.stage = 3 : i32, order = array<i32: 1, 0>, ttg.partition = array<i32: 2>} : !ttg.memdesc<128x64xbf16, #shared, #smem> -> !ttg.memdesc<64x128xbf16, #shared1, #smem>
      %c = tt.descriptor_load %c_desc[%a, %b] {loop.cluster = 5 : i32, loop.stage = 0 : i32, ttg.partition = array<i32: 1>} : !tt.tensordesc<128x128xbf16, #shared> -> tensor<128x128xbf16, #blocked2>
      %acc_10 = ttg.convert_layout %c {loop.cluster = 2 : i32, loop.stage = 3 : i32, ttg.partition = array<i32: 1>} : tensor<128x128xbf16, #blocked2> -> tensor<128x128xbf16, #linear>
      %c_11 = arith.extf %acc_10 {loop.cluster = 2 : i32, loop.stage = 3 : i32, ttg.partition = array<i32: 1>} : tensor<128x128xbf16, #linear> to tensor<128x128xf32, #linear>
      %acc_12 = ttng.tmem_store %c_11, %acc[%acc_4], %true {loop.cluster = 2 : i32, loop.stage = 3 : i32, ttg.partition = array<i32: 0>} : tensor<128x128xf32, #linear> -> !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
      %acc_13 = ttng.tc_gen5_mma %a_6, %acc_9, %acc[%acc_12], %true, %true {loop.cluster = 2 : i32, loop.stage = 3 : i32, tt.self_latency = 0 : i32, ttg.partition = array<i32: 2>} : !ttg.memdesc<128x64xbf16, #shared, #smem>, !ttg.memdesc<64x128xbf16, #shared1, #smem>, !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
      %offs_m_14 = tt.splat %a {loop.cluster = 0 : i32, loop.stage = 5 : i32} : i32 -> tensor<128xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
      %offs_m_15 = arith.addi %offs_m_14, %offs_m {loop.cluster = 0 : i32, loop.stage = 5 : i32} : tensor<128xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
      %offs_n = tt.splat %b {loop.cluster = 0 : i32, loop.stage = 5 : i32} : i32 -> tensor<128xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
      %offs_n_16 = arith.addi %offs_n, %offs_m_2 {loop.cluster = 0 : i32, loop.stage = 5 : i32} : tensor<128xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
      %4 = tt.expand_dims %offs_m_15 {axis = 1 : i32, loop.cluster = 0 : i32, loop.stage = 5 : i32} : tensor<128xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<128x1xi32, #blocked>
      %5 = arith.muli %4, %1 {loop.cluster = 0 : i32, loop.stage = 5 : i32} : tensor<128x1xi32, #blocked>
      %6 = tt.addptr %2, %5 {loop.cluster = 0 : i32, loop.stage = 5 : i32} : tensor<128x1x!tt.ptr<f32>, #blocked>, tensor<128x1xi32, #blocked>
      %7 = tt.expand_dims %offs_n_16 {axis = 0 : i32, loop.cluster = 0 : i32, loop.stage = 5 : i32} : tensor<128xi32, #ttg.slice<{dim = 0, parent = #blocked}>> -> tensor<1x128xi32, #blocked>
      %8 = tt.broadcast %6 {loop.cluster = 0 : i32, loop.stage = 5 : i32} : tensor<128x1x!tt.ptr<f32>, #blocked> -> tensor<128x128x!tt.ptr<f32>, #blocked>
      %9 = tt.broadcast %7 {loop.cluster = 0 : i32, loop.stage = 5 : i32} : tensor<1x128xi32, #blocked> -> tensor<128x128xi32, #blocked>
      %10 = tt.addptr %8, %9 {loop.cluster = 0 : i32, loop.stage = 5 : i32} : tensor<128x128x!tt.ptr<f32>, #blocked>, tensor<128x128xi32, #blocked>
      %acc_17, %acc_18 = ttng.tmem_load %acc[%acc_13] {loop.cluster = 0 : i32, loop.stage = 5 : i32, ttg.partition = array<i32: 0>} : !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable> -> tensor<128x128xf32, #linear>
      %11 = ttg.convert_layout %acc_17 {loop.cluster = 0 : i32, loop.stage = 5 : i32, ttg.partition = array<i32: 0>} : tensor<128x128xf32, #linear> -> tensor<128x128xf32, #blocked>
      tt.store %10, %11 {loop.cluster = 0 : i32, loop.stage = 5 : i32, ttg.partition = array<i32: 0>} : tensor<128x128x!tt.ptr<f32>, #blocked>
      scf.yield %acc_18 : !ttg.async.token
    } {tt.scheduled_max_stage = 5 : i32, tt.warp_specialize, ttg.partition.stages = [0 : i32, 0 : i32, 1 : i32], ttg.partition.types = ["computation", "load", "gemm"], ttg.warp_specialize.tag = 0 : i32}
    tt.return
  }
}
