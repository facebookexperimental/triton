// RUN: triton-opt %s -split-input-file --nvgpu-ws-data-partition=num-warp-groups=3 | FileCheck %s

// Data partitioning groups the ops of each slice. An op that is not sliced but
// has side effects must keep its place: this flag store publishes the result,
// so it stays after both sliced stores. So does the atomic.

// CHECK-LABEL: @flag_store_after_sliced_stores
// CHECK: ttng.warp_group_dot
// CHECK: tt.store {{.*}} : tensor<64x256x!tt.ptr<f16>
// CHECK: ttng.warp_group_dot
// CHECK: tt.store {{.*}} : tensor<64x256x!tt.ptr<f16>
// CHECK: tt.store %{{.*}}, %{{.*}} : !tt.ptr<i32>
// CHECK: tt.atomic_rmw
// CHECK: tt.return
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [2, 2], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [1, 4], order = [1, 0]}>
#mma = #ttg.nvidia_mma<{versionMajor = 3, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 256, 16]}>
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @flag_store_after_sliced_stores(
      %desc_a_multi: !tt.tensordesc<128x64xf16>,
      %desc_b_multi: !tt.tensordesc<64x256xf16>,
      %desc_a_single: !tt.tensordesc<128x64xf16>,
      %desc_b_single: !tt.tensordesc<64x256xf16>,
      %out_multi: !tt.ptr<f16>,
      %out_single: !tt.ptr<f16>, %flag: !tt.ptr<i32>) {
    %c0_i32 = arith.constant {async_task_id = array<i32: 0, 1, 2>} 0 : i32
    %acc_multi = arith.constant {async_task_id = array<i32: 1, 2>} dense<0.000000e+00> : tensor<128x256xf32, #mma>

    %a_multi = tt.descriptor_load %desc_a_multi[%c0_i32, %c0_i32] {async_task_id = array<i32: 0>} : !tt.tensordesc<128x64xf16> -> tensor<128x64xf16, #blocked>
    %a_multi_smem = ttg.local_alloc %a_multi {async_task_id = array<i32: 1, 2>} : (tensor<128x64xf16, #blocked>) -> !ttg.memdesc<128x64xf16, #shared, #smem>
    %b_multi = tt.descriptor_load %desc_b_multi[%c0_i32, %c0_i32] {async_task_id = array<i32: 0>} : !tt.tensordesc<64x256xf16> -> tensor<64x256xf16, #blocked1>
    %b_multi_smem = ttg.local_alloc %b_multi {async_task_id = array<i32: 1, 2>} : (tensor<64x256xf16, #blocked1>) -> !ttg.memdesc<64x256xf16, #shared, #smem>
    %dot_multi = ttng.warp_group_dot %a_multi_smem, %b_multi_smem, %acc_multi {async_task_id = array<i32: 1, 2>, inputPrecision = 0 : i32} : !ttg.memdesc<128x64xf16, #shared, #smem> * !ttg.memdesc<64x256xf16, #shared, #smem> -> tensor<128x256xf32, #mma>
    %multi_f16 = arith.truncf %dot_multi {async_task_id = array<i32: 1, 2>} : tensor<128x256xf32, #mma> to tensor<128x256xf16, #mma>
    %multi_out = ttg.convert_layout %multi_f16 {async_task_id = array<i32: 1, 2>} : tensor<128x256xf16, #mma> -> tensor<128x256xf16, #blocked1>
    %multi_ptr = tt.splat %out_multi {async_task_id = array<i32: 1, 2>} : !tt.ptr<f16> -> tensor<128x256x!tt.ptr<f16>, #blocked1>
    tt.store %multi_ptr, %multi_out {async_task_id = array<i32: 1, 2>} : tensor<128x256x!tt.ptr<f16>, #blocked1>

    tt.store %flag, %c0_i32 {async_task_id = array<i32: 1>} : !tt.ptr<i32>
    %old = tt.atomic_rmw add, acq_rel, gpu, %flag, %c0_i32 {async_task_id = array<i32: 1>} : (!tt.ptr<i32>, i32) -> i32
    tt.return
  }
}

// -----

// The first dot is sliced, the second is not and keeps its buffer id 1. The
// slices of buffer 0 would be 0 and 1, so they move past it to 2 and 3.

// CHECK-LABEL: @buffer_ids_of_unsliced_dot
// CHECK: ttng.warp_group_dot {{.*}}opnd_A,shmem,2,1{{.*}} -> tensor<128x256xf32
// CHECK: ttng.warp_group_dot {{.*}}opnd_A,shmem,2,2{{.*}} -> tensor<64x256xf32
// CHECK: ttng.warp_group_dot {{.*}}opnd_A,shmem,2,3{{.*}} -> tensor<64x256xf32
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [2, 2], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [1, 4], order = [1, 0]}>
#mma = #ttg.nvidia_mma<{versionMajor = 3, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 256, 16]}>
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @buffer_ids_of_unsliced_dot(
      %desc_a_multi: !tt.tensordesc<128x64xf16>,
      %desc_b_multi: !tt.tensordesc<64x256xf16>,
      %desc_a_single: !tt.tensordesc<128x64xf16>,
      %desc_b_single: !tt.tensordesc<64x256xf16>,
      %out_multi: !tt.ptr<f16>,
      %out_single: !tt.ptr<f16>) {
    %c0_i32 = arith.constant {async_task_id = array<i32: 0, 1, 2>} 0 : i32
    %acc_multi = arith.constant {async_task_id = array<i32: 1, 2>} dense<0.000000e+00> : tensor<128x256xf32, #mma>
    %acc_single = arith.constant {async_task_id = array<i32: 1>} dense<0.000000e+00> : tensor<128x256xf32, #mma>

    %a_multi = tt.descriptor_load %desc_a_multi[%c0_i32, %c0_i32] {async_task_id = array<i32: 0>} : !tt.tensordesc<128x64xf16> -> tensor<128x64xf16, #blocked>
    %a_multi_smem = ttg.local_alloc %a_multi {async_task_id = array<i32: 1, 2>} : (tensor<128x64xf16, #blocked>) -> !ttg.memdesc<128x64xf16, #shared, #smem>
    %b_multi = tt.descriptor_load %desc_b_multi[%c0_i32, %c0_i32] {async_task_id = array<i32: 0>} : !tt.tensordesc<64x256xf16> -> tensor<64x256xf16, #blocked1>
    %b_multi_smem = ttg.local_alloc %b_multi {async_task_id = array<i32: 1, 2>} : (tensor<64x256xf16, #blocked1>) -> !ttg.memdesc<64x256xf16, #shared, #smem>
    %dot_multi = ttng.warp_group_dot %a_multi_smem, %b_multi_smem, %acc_multi {async_task_id = array<i32: 1, 2>, tt.autows = "{\22stage\22: \220\22, \22order\22: \220\22, \22channels\22: [\22opnd_A,shmem,2,0\22]}", inputPrecision = 0 : i32} : !ttg.memdesc<128x64xf16, #shared, #smem> * !ttg.memdesc<64x256xf16, #shared, #smem> -> tensor<128x256xf32, #mma>
    %multi_f16 = arith.truncf %dot_multi {async_task_id = array<i32: 1, 2>} : tensor<128x256xf32, #mma> to tensor<128x256xf16, #mma>
    %multi_out = ttg.convert_layout %multi_f16 {async_task_id = array<i32: 1, 2>} : tensor<128x256xf16, #mma> -> tensor<128x256xf16, #blocked1>
    %multi_ptr = tt.splat %out_multi {async_task_id = array<i32: 1, 2>} : !tt.ptr<f16> -> tensor<128x256x!tt.ptr<f16>, #blocked1>
    tt.store %multi_ptr, %multi_out {async_task_id = array<i32: 1, 2>} : tensor<128x256x!tt.ptr<f16>, #blocked1>

    %a_single = tt.descriptor_load %desc_a_single[%c0_i32, %c0_i32] {async_task_id = array<i32: 0>} : !tt.tensordesc<128x64xf16> -> tensor<128x64xf16, #blocked>
    %a_single_smem = ttg.local_alloc %a_single {async_task_id = array<i32: 1>} : (tensor<128x64xf16, #blocked>) -> !ttg.memdesc<128x64xf16, #shared, #smem>
    %b_single = tt.descriptor_load %desc_b_single[%c0_i32, %c0_i32] {async_task_id = array<i32: 0>} : !tt.tensordesc<64x256xf16> -> tensor<64x256xf16, #blocked1>
    %b_single_smem = ttg.local_alloc %b_single {async_task_id = array<i32: 1>} : (tensor<64x256xf16, #blocked1>) -> !ttg.memdesc<64x256xf16, #shared, #smem>
    %dot_single = ttng.warp_group_dot %a_single_smem, %b_single_smem, %acc_single {async_task_id = array<i32: 1>, tt.autows = "{\22stage\22: \220\22, \22order\22: \220\22, \22channels\22: [\22opnd_A,shmem,2,1\22]}", inputPrecision = 0 : i32} : !ttg.memdesc<128x64xf16, #shared, #smem> * !ttg.memdesc<64x256xf16, #shared, #smem> -> tensor<128x256xf32, #mma>
    %single_f16 = arith.truncf %dot_single {async_task_id = array<i32: 1>} : tensor<128x256xf32, #mma> to tensor<128x256xf16, #mma>
    %single_out = ttg.convert_layout %single_f16 {async_task_id = array<i32: 1>} : tensor<128x256xf16, #mma> -> tensor<128x256xf16, #blocked1>
    %single_ptr = tt.splat %out_single {async_task_id = array<i32: 1>} : !tt.ptr<f16> -> tensor<128x256x!tt.ptr<f16>, #blocked1>
    tt.store %single_ptr, %single_out {async_task_id = array<i32: 1>} : tensor<128x256x!tt.ptr<f16>, #blocked1>
    tt.return
  }
}

// -----

// Loads are regrouped after partitioning, but not past a store to the memory
// they read, and not past an atomic.

// CHECK-LABEL: @reload_after_store
// CHECK-NOT: tt.load
// CHECK: tt.store %{{.*}}, %{{.*}} : !tt.ptr<i32>
// CHECK: tt.load %{{.*}} : !tt.ptr<i32>
// CHECK: tt.atomic_rmw
// CHECK: tt.load %{{.*}} : !tt.ptr<f16>
// CHECK: tt.return
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [2, 2], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [1, 4], order = [1, 0]}>
#mma = #ttg.nvidia_mma<{versionMajor = 3, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 256, 16]}>
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @reload_after_store(
      %desc_a_multi: !tt.tensordesc<128x64xf16>,
      %desc_b_multi: !tt.tensordesc<64x256xf16>,
      %desc_a_single: !tt.tensordesc<128x64xf16>,
      %desc_b_single: !tt.tensordesc<64x256xf16>,
      %out_multi: !tt.ptr<f16>,
      %out_single: !tt.ptr<f16>, %flag: !tt.ptr<i32>) {
    %c0_i32 = arith.constant {async_task_id = array<i32: 0, 1, 2>} 0 : i32
    %acc_multi = arith.constant {async_task_id = array<i32: 1, 2>} dense<0.000000e+00> : tensor<128x256xf32, #mma>

    %a_multi = tt.descriptor_load %desc_a_multi[%c0_i32, %c0_i32] {async_task_id = array<i32: 0>} : !tt.tensordesc<128x64xf16> -> tensor<128x64xf16, #blocked>
    %a_multi_smem = ttg.local_alloc %a_multi {async_task_id = array<i32: 1, 2>} : (tensor<128x64xf16, #blocked>) -> !ttg.memdesc<128x64xf16, #shared, #smem>
    %b_multi = tt.descriptor_load %desc_b_multi[%c0_i32, %c0_i32] {async_task_id = array<i32: 0>} : !tt.tensordesc<64x256xf16> -> tensor<64x256xf16, #blocked1>
    %b_multi_smem = ttg.local_alloc %b_multi {async_task_id = array<i32: 1, 2>} : (tensor<64x256xf16, #blocked1>) -> !ttg.memdesc<64x256xf16, #shared, #smem>
    %dot_multi = ttng.warp_group_dot %a_multi_smem, %b_multi_smem, %acc_multi {async_task_id = array<i32: 1, 2>, inputPrecision = 0 : i32} : !ttg.memdesc<128x64xf16, #shared, #smem> * !ttg.memdesc<64x256xf16, #shared, #smem> -> tensor<128x256xf32, #mma>
    %multi_f16 = arith.truncf %dot_multi {async_task_id = array<i32: 1, 2>} : tensor<128x256xf32, #mma> to tensor<128x256xf16, #mma>
    %multi_out = ttg.convert_layout %multi_f16 {async_task_id = array<i32: 1, 2>} : tensor<128x256xf16, #mma> -> tensor<128x256xf16, #blocked1>
    %multi_ptr = tt.splat %out_multi {async_task_id = array<i32: 1, 2>} : !tt.ptr<f16> -> tensor<128x256x!tt.ptr<f16>, #blocked1>
    tt.store %multi_ptr, %multi_out {async_task_id = array<i32: 1, 2>} : tensor<128x256x!tt.ptr<f16>, #blocked1>

    tt.store %flag, %c0_i32 {async_task_id = array<i32: 1>} : !tt.ptr<i32>
    %stored = tt.load %flag {async_task_id = array<i32: 1>} : !tt.ptr<i32>
    %old = tt.atomic_rmw add, acq_rel, gpu, %flag, %stored {async_task_id = array<i32: 1>} : (!tt.ptr<i32>, i32) -> i32
    %guarded = tt.load %out_single {async_task_id = array<i32: 1>} : !tt.ptr<f16>
    tt.store %out_single, %guarded {async_task_id = array<i32: 1>} : !tt.ptr<f16>
    tt.return
  }
}

// -----

// The flag's value comes from slice 0, so the flag store is grouped with slice 0.
// It still stays after slice 1's store.

// CHECK-LABEL: @flag_store_with_inferred_slice
// CHECK: tt.store {{.*}} : tensor<64x256x!tt.ptr<f16>
// CHECK: tt.store {{.*}} : tensor<64x256x!tt.ptr<f16>
// CHECK: tt.store %{{.*}}, %{{.*}} : !tt.ptr<i32>
// CHECK: tt.return
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [2, 2], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [1, 4], order = [1, 0]}>
#mma = #ttg.nvidia_mma<{versionMajor = 3, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 256, 16]}>
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @flag_store_with_inferred_slice(
      %desc_a_multi: !tt.tensordesc<128x64xf16>,
      %desc_b_multi: !tt.tensordesc<64x256xf16>,
      %desc_a_single: !tt.tensordesc<128x64xf16>,
      %desc_b_single: !tt.tensordesc<64x256xf16>,
      %out_multi: !tt.ptr<f16>,
      %out_single: !tt.ptr<f16>, %flag: !tt.ptr<i32>) {
    %c0_i32 = arith.constant {async_task_id = array<i32: 0, 1, 2>} 0 : i32
    %acc_multi = arith.constant {async_task_id = array<i32: 1, 2>} dense<0.000000e+00> : tensor<128x256xf32, #mma>

    %a_multi = tt.descriptor_load %desc_a_multi[%c0_i32, %c0_i32] {async_task_id = array<i32: 0>} : !tt.tensordesc<128x64xf16> -> tensor<128x64xf16, #blocked>
    %a_multi_smem = ttg.local_alloc %a_multi {async_task_id = array<i32: 1, 2>} : (tensor<128x64xf16, #blocked>) -> !ttg.memdesc<128x64xf16, #shared, #smem>
    %b_multi = tt.descriptor_load %desc_b_multi[%c0_i32, %c0_i32] {async_task_id = array<i32: 0>} : !tt.tensordesc<64x256xf16> -> tensor<64x256xf16, #blocked1>
    %b_multi_smem = ttg.local_alloc %b_multi {async_task_id = array<i32: 1, 2>} : (tensor<64x256xf16, #blocked1>) -> !ttg.memdesc<64x256xf16, #shared, #smem>
    %dot_multi = ttng.warp_group_dot %a_multi_smem, %b_multi_smem, %acc_multi {async_task_id = array<i32: 1, 2>, inputPrecision = 0 : i32} : !ttg.memdesc<128x64xf16, #shared, #smem> * !ttg.memdesc<64x256xf16, #shared, #smem> -> tensor<128x256xf32, #mma>
    %multi_f16 = arith.truncf %dot_multi {async_task_id = array<i32: 1, 2>} : tensor<128x256xf32, #mma> to tensor<128x256xf16, #mma>
    %multi_out = ttg.convert_layout %multi_f16 {async_task_id = array<i32: 1, 2>} : tensor<128x256xf16, #mma> -> tensor<128x256xf16, #blocked1>
    %multi_ptr = tt.splat %out_multi {async_task_id = array<i32: 1, 2>} : !tt.ptr<f16> -> tensor<128x256x!tt.ptr<f16>, #blocked1>
    tt.store %multi_ptr, %multi_out {async_task_id = array<i32: 1, 2>} : tensor<128x256x!tt.ptr<f16>, #blocked1>

    %value = tt.get_program_id x {async_task_id = array<i32: 1>, tt.data_partition_id = 0 : i32} : i32
    tt.store %flag, %value {async_task_id = array<i32: 1>} : !tt.ptr<i32>
    tt.return
  }
}

// -----

// Slice 0's store waits for a value from slice 1. Slice 0's load of the same
// memory must wait with it.

// CHECK-LABEL: @conflict_within_a_slice
// CHECK: tt.store %[[OUT:.*]], %{{.*}} : !tt.ptr<f16>
// CHECK: tt.load %[[OUT]] {{.*}}: !tt.ptr<f16>
// CHECK: tt.return
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [2, 2], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [1, 4], order = [1, 0]}>
#mma = #ttg.nvidia_mma<{versionMajor = 3, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 256, 16]}>
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @conflict_within_a_slice(
      %desc_a_multi: !tt.tensordesc<128x64xf16>,
      %desc_b_multi: !tt.tensordesc<64x256xf16>,
      %desc_a_single: !tt.tensordesc<128x64xf16>,
      %desc_b_single: !tt.tensordesc<64x256xf16>,
      %out_multi: !tt.ptr<f16>,
      %out_single: !tt.ptr<f16>, %flag: !tt.ptr<i32>) {
    %c0_i32 = arith.constant {async_task_id = array<i32: 0, 1, 2>} 0 : i32
    %acc_multi = arith.constant {async_task_id = array<i32: 1, 2>} dense<0.000000e+00> : tensor<128x256xf32, #mma>

    %a_multi = tt.descriptor_load %desc_a_multi[%c0_i32, %c0_i32] {async_task_id = array<i32: 0>} : !tt.tensordesc<128x64xf16> -> tensor<128x64xf16, #blocked>
    %a_multi_smem = ttg.local_alloc %a_multi {async_task_id = array<i32: 1, 2>} : (tensor<128x64xf16, #blocked>) -> !ttg.memdesc<128x64xf16, #shared, #smem>
    %b_multi = tt.descriptor_load %desc_b_multi[%c0_i32, %c0_i32] {async_task_id = array<i32: 0>} : !tt.tensordesc<64x256xf16> -> tensor<64x256xf16, #blocked1>
    %b_multi_smem = ttg.local_alloc %b_multi {async_task_id = array<i32: 1, 2>} : (tensor<64x256xf16, #blocked1>) -> !ttg.memdesc<64x256xf16, #shared, #smem>
    %dot_multi = ttng.warp_group_dot %a_multi_smem, %b_multi_smem, %acc_multi {async_task_id = array<i32: 1, 2>, inputPrecision = 0 : i32} : !ttg.memdesc<128x64xf16, #shared, #smem> * !ttg.memdesc<64x256xf16, #shared, #smem> -> tensor<128x256xf32, #mma>
    %multi_f16 = arith.truncf %dot_multi {async_task_id = array<i32: 1, 2>} : tensor<128x256xf32, #mma> to tensor<128x256xf16, #mma>
    %multi_out = ttg.convert_layout %multi_f16 {async_task_id = array<i32: 1, 2>} : tensor<128x256xf16, #mma> -> tensor<128x256xf16, #blocked1>
    %multi_ptr = tt.splat %out_multi {async_task_id = array<i32: 1, 2>} : !tt.ptr<f16> -> tensor<128x256x!tt.ptr<f16>, #blocked1>
    tt.store %multi_ptr, %multi_out {async_task_id = array<i32: 1, 2>} : tensor<128x256x!tt.ptr<f16>, #blocked1>

    %other = arith.constant {async_task_id = array<i32: 1>, tt.data_partition_id = 1 : i32} 1.000000e+00 : f16
    tt.store %out_single, %other {async_task_id = array<i32: 1>, tt.data_partition_id = 0 : i32} : !tt.ptr<f16>
    %reload = tt.load %out_single {async_task_id = array<i32: 1>, tt.data_partition_id = 0 : i32} : !tt.ptr<f16>
    %int = arith.fptosi %reload {async_task_id = array<i32: 1>, tt.data_partition_id = 0 : i32} : f16 to i32
    tt.store %flag, %int {async_task_id = array<i32: 1>, tt.data_partition_id = 0 : i32} : !tt.ptr<i32>
    tt.return
  }
}
