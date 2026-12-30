// RUN: triton-opt %s -split-input-file --nvgpu-ws-data-partition=num-warp-groups=3 | FileCheck %s

// This flag store has no slice of its own; it only gets one from the value it
// stores. It must still follow the stores of both slices.

// CHECK-LABEL: @flag_store_with_inferred_slice
// CHECK-COUNT-2: tt.store {{.*}} : tensor<64x256x!tt.ptr<f16>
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
      %out_single: !tt.ptr<f16>, %flag: !tt.ptr<i32>, %val: !tt.ptr<i32>) {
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

    %v = tt.load %val {async_task_id = array<i32: 1>, tt.data_partition_id = 0 : i32} : !tt.ptr<i32>
    tt.store %flag, %v {async_task_id = array<i32: 1>} : !tt.ptr<i32>
    tt.return
  }
}

// -----

// Within one slice, a load follows the store to the same memory even when the
// store has to wait for a value of the other slice.

// CHECK-LABEL: @reload_in_same_slice
// CHECK: tt.store %[[P:[a-z0-9]+]], %{{[a-z0-9]+}} {{.*}} : !tt.ptr<i32>
// CHECK: %[[R:[a-z0-9]+]] = tt.load %[[P]] {{.*}} : !tt.ptr<i32>
// CHECK: tt.store %{{.*}}, %[[R]] {{.*}} : !tt.ptr<i32>
// CHECK: tt.return
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [2, 2], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [1, 4], order = [1, 0]}>
#mma = #ttg.nvidia_mma<{versionMajor = 3, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 256, 16]}>
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @reload_in_same_slice(
      %desc_a_multi: !tt.tensordesc<128x64xf16>,
      %desc_b_multi: !tt.tensordesc<64x256xf16>,
      %desc_a_single: !tt.tensordesc<128x64xf16>,
      %desc_b_single: !tt.tensordesc<64x256xf16>,
      %out_multi: !tt.ptr<f16>,
      %out_single: !tt.ptr<f16>, %p: !tt.ptr<i32>, %val: !tt.ptr<i32>, %q: !tt.ptr<i32>) {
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

    %v = tt.load %val {async_task_id = array<i32: 1>, tt.data_partition_id = 1 : i32} : !tt.ptr<i32>
    tt.store %p, %v {async_task_id = array<i32: 1>, tt.data_partition_id = 0 : i32} : !tt.ptr<i32>
    %r = tt.load %p {async_task_id = array<i32: 1>, tt.data_partition_id = 0 : i32} : !tt.ptr<i32>
    tt.store %q, %r {async_task_id = array<i32: 1>, tt.data_partition_id = 0 : i32} : !tt.ptr<i32>
    tt.return
  }
}
