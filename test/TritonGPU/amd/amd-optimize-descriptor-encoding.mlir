// RUN: triton-opt %s -split-input-file --tritonamdgpu-optimize-descriptor-encoding | FileCheck %s

// Reusing a descriptor across differently sized allocations preserves the
// common non-default padding. The slice has the same physical tile strides.
#large = #ttg.padded_shared<[256:+8] {order = [1, 0], shape = [64, 128]}>
#tile = #ttg.padded_shared<[256:+8] {order = [1, 0], shape = [32, 128]}>
#smem = #ttg.shared_memory
// CHECK-DAG: #[[$REUSE_LOAD:.*]] = #ttg.padded_shared<[256:+8] {order = [1, 0], shape = [32, 128]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @tdm_load_reused_descriptor
  // CHECK-SAME: !tt.tensordesc<32x128xf16, #[[$REUSE_LOAD]]>
  tt.func @tdm_load_reused_descriptor(%desc: !tt.tensordesc<32x128xf16>) {
    %large = ttg.local_alloc : () -> !ttg.memdesc<64x128xf16, #large, #smem, mutable>
    %small = ttg.local_alloc : () -> !ttg.memdesc<32x128xf16, #tile, #smem, mutable>
    %slice = ttg.memdesc_subslice %large[0, 0] : !ttg.memdesc<64x128xf16, #large, #smem, mutable> -> !ttg.memdesc<32x128xf16, #large, #smem, mutable, 64x128>
    %token0 = amdg.async_tdm_copy_global_to_local %desc into %slice : !tt.tensordesc<32x128xf16> -> !ttg.memdesc<32x128xf16, #large, #smem, mutable, 64x128>
    %token1 = amdg.async_tdm_copy_global_to_local %desc into %small : !tt.tensordesc<32x128xf16> -> !ttg.memdesc<32x128xf16, #tile, #smem, mutable>
    tt.return
  }
}

// -----

// Reusing a descriptor across differently sized allocations preserves the
// common non-default padding. The slice has the same physical tile strides.
#large = #ttg.padded_shared<[256:+8] {order = [1, 0], shape = [64, 128]}>
#tile = #ttg.padded_shared<[256:+8] {order = [1, 0], shape = [32, 128]}>
#smem = #ttg.shared_memory
// CHECK-DAG: #[[$REUSE_FUSED:.*]] = #ttg.padded_shared<[256:+8] {order = [1, 0], shape = [32, 128]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @tdm_fused_reused_descriptor
  // CHECK-SAME: !tt.tensordesc<32x128xf16, #[[$REUSE_FUSED]]>
  tt.func @tdm_fused_reused_descriptor(%desc: !tt.tensordesc<32x128xf16>) {
    %large = ttg.local_alloc : () -> !ttg.memdesc<64x128xf16, #large, #smem, mutable>
    %small = ttg.local_alloc : () -> !ttg.memdesc<32x128xf16, #tile, #smem, mutable>
    %slice = ttg.memdesc_subslice %large[0, 0] : !ttg.memdesc<64x128xf16, #large, #smem, mutable> -> !ttg.memdesc<32x128xf16, #large, #smem, mutable, 64x128>
    %token = amdg.async_tdm_fused_copy_global_to_local %desc, %desc into %slice, %small {warp_used_hints = array<i32: 3, 12>} : !tt.tensordesc<32x128xf16>, !tt.tensordesc<32x128xf16> -> !ttg.memdesc<32x128xf16, #large, #smem, mutable, 64x128>, !ttg.memdesc<32x128xf16, #tile, #smem, mutable>
    tt.return
  }
}

// -----

// Test that gather/scatter are assigned padded encodings

#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [1, 4], order = [1, 0]}>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250"} {
// CHECK-DAG: #[[$PADDED:.*]] = #ttg.padded_shared<[32:+16] {order = [1, 0], shape = [1, 32]}>
// CHECK-LABEL: @descriptor_gather
tt.func public @descriptor_gather(%arg0: !tt.ptr<i8> {tt.divisibility = 16 : i32}, %arg1: i32 {tt.divisibility = 16 : i32}, %arg2: i32 {tt.divisibility = 16 : i32}, %arg3: tensor<32xi32, #blocked> ) -> tensor<32x32xi8, #blocked1> {
  // CHECK: tt.make_tensor_descriptor {{.*}} : !tt.ptr<i8>, !tt.tensordesc<1x32xi8, #[[$PADDED]]>
  // CHECK: tt.descriptor_gather {{.*}} : (!tt.tensordesc<1x32xi8, #[[$PADDED]]>
  %c1_i64 = arith.constant 1 : i64
  %cst = arith.constant dense<32> : tensor<8x1xi32>
  %c64_i32 = arith.constant 64 : i32
  %c8_i32 = arith.constant 8 : i32
  %0 = arith.extsi %arg2 : i32 to i64
  %1 = tt.make_tensor_descriptor %arg0, [%arg1, %arg2], [%0, %c1_i64] : !tt.ptr<i8>, !tt.tensordesc<1x32xi8>
  %2 = tt.descriptor_gather %1[%arg3, %c8_i32] : (!tt.tensordesc<1x32xi8>, tensor<32xi32, #blocked>, i32) -> tensor<32x32xi8, #blocked1>
  tt.return %2 : tensor<32x32xi8, #blocked1>
}
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [1, 4], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250"} {
// CHECK-DAG: #[[$PADDED:.*]] = #ttg.padded_shared<[32:+16] {order = [1, 0], shape = [1, 32]}>
// CHECK-LABEL: @descriptor_scatter
tt.func public @descriptor_scatter(%arg0: !tt.ptr<i8> {tt.divisibility = 16 : i32}, %arg1: i32 {tt.divisibility = 16 : i32}, %arg2: i32 {tt.divisibility = 16 : i32}, %arg3: tensor<32xi32, #blocked>, %arg4: tensor<32x32xi8, #blocked1>) {
  // CHECK: tt.make_tensor_descriptor {{.*}} : !tt.ptr<i8>, !tt.tensordesc<1x32xi8, #[[$PADDED]]>
  // CHECK: tt.descriptor_scatter {{.*}} : !tt.tensordesc<1x32xi8, #[[$PADDED]]>, {{.*}}
  %c1_i64 = arith.constant 1 : i64
  %cst = arith.constant dense<32> : tensor<8x1xi32>
  %c64_i32 = arith.constant 64 : i32
  %c8_i32 = arith.constant 8 : i32
  %0 = arith.extsi %arg2 : i32 to i64
  %1 = tt.make_tensor_descriptor %arg0, [%arg1, %arg2], [%0, %c1_i64] : !tt.ptr<i8>, !tt.tensordesc<1x32xi8>
  tt.descriptor_scatter %1[%arg3, %c8_i32], %arg4 : !tt.tensordesc<1x32xi8>, tensor<32xi32, #blocked>, i32, tensor<32x32xi8, #blocked1>
  tt.return
}
}

// -----
// Test that descriptor gets the encoding last use of descriptor load
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [4, 1], order = [1, 0]}>
#shared = #ttg.padded_shared<[32:+2] { order = [1, 0], shape = [256, 32] }>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250"} {
// CHECK-DAG: #[[$BLOCKED:.*]] = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [4, 1], order = [1, 0]}>
// CHECK-DAG: #[[$PADDED:.*]] = #ttg.padded_shared<[32:+2] {order = [2, 1, 0], shape = [1, 256, 32]}>
// CHECK-DAG: #[[$PADDED_ALLOC:.*]] = #ttg.padded_shared<[32:+2] {order = [1, 0], shape = [256, 32]}>
// CHECK-LABEL: @descriptor_load
tt.func public @descriptor_load(%arg0: !tt.ptr<f32>, %arg1: i32, %arg2: i32, %arg3: i64, %arg4: i64) {
  // CHECK: tt.make_tensor_descriptor {{.*}} : !tt.ptr<f32>, !tt.tensordesc<1x256x32xf32, #[[$PADDED]]>
  // CHECK: %[[LOAD:.*]] = tt.descriptor_load {{.*}} : !tt.tensordesc<1x256x32xf32, #[[$PADDED]]> -> tensor<256x32xf32, #[[$BLOCKED]]>
  // CHECK: ttg.local_alloc %[[LOAD]] : (tensor<256x32xf32, #[[$BLOCKED]]>) -> !ttg.memdesc<256x32xf32, #[[$PADDED_ALLOC]], #smem>
  %c1_i32 = arith.constant 1 : i32
  %c1_i64 = arith.constant 1 : i64
  %0 = tt.make_tensor_descriptor %arg0, [%c1_i32, %arg1, %arg2], [%arg3, %arg4, %c1_i64] : !tt.ptr<f32>, !tt.tensordesc<1x256x32xf32>
  %1 = tt.descriptor_load %0[%c1_i32, %c1_i32, %c1_i32] : !tt.tensordesc<1x256x32xf32> -> tensor<256x32xf32, #blocked>
  %2 = ttg.local_alloc %1 : (tensor<256x32xf32, #blocked>) -> !ttg.memdesc<256x32xf32, #shared, #smem>
  tt.return
}
}

// -----
// Test that host tensor descriptor in kernel argument gets the encoding
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [4, 1], order = [1, 0]}>
#shared = #ttg.padded_shared<[64:+8] { order = [1, 0], shape = [64, 64] }>
#smem = #ttg.shared_memory
// CHECK-DAG: #[[$BLOCKED:.*]] = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [4, 1], order = [1, 0]}>
// CHECK-DAG: #[[$PADDED:.*]] = #ttg.padded_shared<[64:+8] {order = [1, 0], shape = [64, 64]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250"} {
// CHECK-LABEL: @descriptor_kernel_arg
tt.func public @descriptor_kernel_arg(%arg0: !tt.tensordesc<64x64xf16>, %arg1: i32, %arg2: i32, %arg3: i64, %arg4: i64) {
  // CHECK: %arg0: !tt.tensordesc<64x64xf16, #[[$PADDED]]>
  // CHECK: %[[LOAD:.*]] = tt.descriptor_load %arg0[{{.*}}] : !tt.tensordesc<64x64xf16, #[[$PADDED]]> -> tensor<64x64xf16, #[[$BLOCKED]]>
  // CHECK: ttg.local_alloc %[[LOAD]] : (tensor<64x64xf16, #[[$BLOCKED]]>) -> !ttg.memdesc<64x64xf16, #[[$PADDED]], #smem>
  %c1_i32 = arith.constant 1 : i32
  %1 = tt.descriptor_load %arg0[%c1_i32, %c1_i32] : !tt.tensordesc<64x64xf16> -> tensor<64x64xf16, #blocked>
  %2 = ttg.local_alloc %1 : (tensor<64x64xf16, #blocked>) -> !ttg.memdesc<64x64xf16, #shared, #smem>
  tt.return
}
}

// -----
// Test propagation of descriptor encoding through while loop
#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [1, 4], order = [1, 0]}>
#shared = #ttg.padded_shared<[32:+16] { order = [1, 0], shape = [32, 32] }>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250"} {
// CHECK-DAG: #[[$BLOCKED:.*]] = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
// CHECK-DAG: #[[$PADDED_DESC:.*]] = #ttg.padded_shared<[32:+16] {order = [1, 0], shape = [1, 32]}>
// CHECK-DAG: #[[$PADDED_ALLOC:.*]] = #ttg.padded_shared<[32:+16] {order = [1, 0], shape = [32, 32]}>
// CHECK-LABEL: @descriptor_load_while
tt.func public @descriptor_load_while(%arg0: !tt.ptr<i8> {tt.divisibility = 16 : i32}, %arg1: i32 {tt.divisibility = 16 : i32}, %arg2: i32 {tt.divisibility = 16 : i32}, %arg3: tensor<32xi32, #blocked>, %cond: i1) {
    %c1_i32 = arith.constant 1 : i32
    %c8_i32 = arith.constant 8 : i32
    %c1_i64 = arith.constant 1 : i64

    %0 = arith.extsi %arg2 : i32 to i64
    // CHECK: tt.make_tensor_descriptor {{.*}} : !tt.ptr<i8>, !tt.tensordesc<1x32xi8, #[[$PADDED_DESC]]>
    %1 = tt.make_tensor_descriptor %arg0, [%arg1, %arg2], [%0, %c1_i64] : !tt.ptr<i8>, !tt.tensordesc<1x32xi8>

    %2 = scf.while (%arg4 = %1) : (!tt.tensordesc<1x32xi8>) -> (!tt.tensordesc<1x32xi8>) {
        scf.condition(%cond) %arg4 : !tt.tensordesc<1x32xi8>
    } do {
        ^bb0(%arg4: !tt.tensordesc<1x32xi8>):
          // CHECK: ^bb0(%[[ARG4:.*]]: !tt.tensordesc<1x32xi8, #[[$PADDED_DESC]]>):
          // CHECK: tt.descriptor_gather %[[ARG4]][{{.*}}] : (!tt.tensordesc<1x32xi8, #[[$PADDED_DESC]]>
          %3 = tt.descriptor_gather %arg4[%arg3, %c8_i32] : (!tt.tensordesc<1x32xi8>, tensor<32xi32, #blocked>, i32) -> tensor<32x32xi8, #blocked1>

        scf.yield %arg4 : !tt.tensordesc<1x32xi8>
    }

  // CHECK: %[[GATHER:.*]] = tt.descriptor_gather {{.*}} : (!tt.tensordesc<1x32xi8, #[[$PADDED_DESC]]>
    %4 = tt.descriptor_gather %1[%arg3, %c8_i32] : (!tt.tensordesc<1x32xi8>, tensor<32xi32, #blocked>, i32) -> tensor<32x32xi8, #blocked1>
    // CHECK: ttg.local_alloc %[[GATHER]] {{.*}} : (tensor<32x32xi8, #blocked1>) -> !ttg.memdesc<32x32xi8, #[[$PADDED_ALLOC]], #smem>
    %8 = ttg.local_alloc %4 {loop.cluster = 0 : i32, loop.stage = 2 : i32} : (tensor<32x32xi8, #blocked1>) -> !ttg.memdesc<32x32xi8, #shared, #smem>

  tt.return
}
}

// -----
// Test propagation of descriptor encoding through dot operand
#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [8, 4], warpsPerCTA = [8, 1], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 8], warpsPerCTA = [8, 1], order = [1, 0]}>
#mma = #ttg.amd_wmma<{version = 3, isTranspose = true, ctaLayout = {warp = [[1, 0], [2, 0], [4, 0]]}, instrShape = [16, 16, 32]}>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
// CHECK-DAG: #[[$PADDED_A:.*]] = #ttg.padded_shared<[128:+8] {
// CHECK-DAG: #[[$PADDED_B:.*]] = #ttg.padded_shared<[128:+16] {
// CHECK-LABEL: @descriptor_load_dot_operand
tt.func public @descriptor_load_dot_operand(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg2: i32, %arg3: i32, %arg4: i64, %arg5: i64) {
  // CHECK: tt.make_tensor_descriptor {{.*}} : !tt.ptr<f16>, !tt.tensordesc<512x32xf16, #[[$PADDED_A]]>
  // CHECK: tt.make_tensor_descriptor {{.*}} : !tt.ptr<f16>, !tt.tensordesc<32x64xf16, #[[$PADDED_B]]
  %c0_i32 = arith.constant 0 : i32
  %c1_i64 = arith.constant 1 : i64
  %cst = arith.constant dense<0.000000e+00> : tensor<512x64xf32, #mma>
  %0 = tt.make_tensor_descriptor %arg0, [%arg2, %arg3], [%arg4, %c1_i64] : !tt.ptr<f16>, !tt.tensordesc<512x32xf16>
  %1 = tt.make_tensor_descriptor %arg1, [%arg3, %arg2], [%arg5, %c1_i64] : !tt.ptr<f16>, !tt.tensordesc<32x64xf16>
  %2 = tt.descriptor_load %0[%c0_i32, %c0_i32] : !tt.tensordesc<512x32xf16> -> tensor<512x32xf16, #blocked>
  %3 = tt.descriptor_load %1[%c0_i32, %c0_i32] : !tt.tensordesc<32x64xf16> -> tensor<32x64xf16, #blocked1>
  %4 = ttg.convert_layout %2 : tensor<512x32xf16, #blocked> -> tensor<512x32xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 8}>>
  %5 = ttg.convert_layout %3 : tensor<32x64xf16, #blocked1> -> tensor<32x64xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 8}>>
  %6 = tt.dot %4, %5, %cst : tensor<512x32xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 8}>> * tensor<32x64xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 8}>> -> tensor<512x64xf32, #mma>
  tt.return
}
}

// -----
// A K-major B tile ([N, K], K contiguous) that reaches the dot through tt.trans
// is read without ds_load_tr, so it gets the non-transposed padding, as A does.
#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#linear = #ttg.linear<{register = [[0, 1], [0, 2], [0, 4], [0, 16], [0, 32], [32, 0], [64, 0]], lane = [[1, 0], [2, 0], [4, 0], [8, 0], [0, 8]], warp = [[16, 0], [0, 0]], block = []}>
#mma = #ttg.amd_wmma<{version = 3, isTranspose = true, ctaLayout = {warp = [[0, 1], [1, 0]]}, instrShape = [16, 16, 32]}>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
// CHECK-DAG: #[[$PADDED_KMAJOR:.*]] = #ttg.padded_shared<[128:+8] {order = [1, 0], shape = [128, 64]}>
// CHECK-LABEL: @descriptor_load_transposed_dot_operand
tt.func public @descriptor_load_transposed_dot_operand(%arg0: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %arg1: i32, %arg2: i32, %arg3: i64) -> tensor<128x128xf32, #mma> {
  // CHECK: tt.make_tensor_descriptor {{.*}} : !tt.ptr<bf16>, !tt.tensordesc<128x64xbf16, #[[$PADDED_KMAJOR]]>
  %c0_i32 = arith.constant 0 : i32
  %c1_i64 = arith.constant 1 : i64
  %0 = tt.make_tensor_descriptor %arg0, [%arg1, %arg2], [%arg3, %c1_i64] : !tt.ptr<bf16>, !tt.tensordesc<128x64xbf16>
  %1 = tt.descriptor_load %0[%c0_i32, %c0_i32] : !tt.tensordesc<128x64xbf16> -> tensor<128x64xbf16, #blocked>
  %2 = ttg.convert_layout %1 : tensor<128x64xbf16, #blocked> -> tensor<128x64xbf16, #linear>
  %3 = tt.trans %2 {order = array<i32: 1, 0>} : tensor<128x64xbf16, #linear> -> tensor<64x128xbf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 8}>>
  %a = arith.constant dense<0.000000e+00> : tensor<128x64xbf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 8}>>
  %acc = arith.constant dense<0.000000e+00> : tensor<128x128xf32, #mma>
  %4 = tt.dot %a, %3, %acc : tensor<128x64xbf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 8}>> * tensor<64x128xbf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 8}>> -> tensor<128x128xf32, #mma>
  tt.return %4 : tensor<128x128xf32, #mma>
}
}

// -----
// Test propagation of descriptor encoding through for and if (load in both then and else)
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [4, 1], order = [1, 0]}>
#shared = #ttg.padded_shared<[32:+2] { order = [1, 0], shape = [64, 32] }>
#shared1 = #ttg.padded_shared<[32:+8] { order = [1, 0], shape = [64, 32] }>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250"} {
// CHECK-DAG: #[[$BLOCKED:.*]] = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [4, 1], order = [1, 0]}>
// CHECK-DAG: #[[$PADDED1:.*]] = #ttg.padded_shared<[32:+2] {order = [1, 0], shape = [64, 32]}>
// CHECK-DAG: #[[$PADDED2:.*]] = #ttg.padded_shared<[32:+8] {order = [1, 0], shape = [64, 32]}>
// CHECK-DAG: #[[$PADDED_FALLBACK:.*]] = #ttg.padded_shared<[32:+4] {order = [2, 1, 0], shape = [1, 64, 32]}>
// CHECK-LABEL: @descriptor_fallback
tt.func public @descriptor_fallback(%arg0: !tt.ptr<f32>, %arg1: i32, %arg2: i32, %arg3: i64, %arg4: i64, %cond: i1) {
  %c0_i32 = arith.constant 0 : i32
  %c1_i32 = arith.constant 1 : i32
  %c1_i64 = arith.constant 1 : i64
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %rng = arith.constant 5 : index
  // CHECK: tt.make_tensor_descriptor {{.*}} : !tt.ptr<f32>, !tt.tensordesc<1x64x32xf32, #[[$PADDED_FALLBACK]]>
  %0 = tt.make_tensor_descriptor %arg0, [%c1_i32, %arg1, %arg2], [%c1_i64, %arg3, %arg4] : !tt.ptr<f32>, !tt.tensordesc<1x64x32xf32>
  // CHECK: scf.for {{.*}} -> (!tt.tensordesc<1x64x32xf32, #[[$PADDED_FALLBACK]]>)
  %1 = scf.for %iv = %c0 to %rng step %c1 iter_args(%iter_desc = %0) -> (!tt.tensordesc<1x64x32xf32>) {
    // CHECK: scf.if {{.*}} -> (!tt.tensordesc<1x64x32xf32, #[[$PADDED_FALLBACK]]>)
    %2 = scf.if %cond -> (!tt.tensordesc<1x64x32xf32>) {
      // CHECK: tt.descriptor_load {{.*}} : !tt.tensordesc<1x64x32xf32, #[[$PADDED_FALLBACK]]> -> tensor<64x32xf32, #[[$BLOCKED]]>
      %3 = tt.descriptor_load %iter_desc[%c1_i32, %c1_i32, %c1_i32] : !tt.tensordesc<1x64x32xf32> -> tensor<64x32xf32, #blocked>
      %4 = ttg.local_alloc %3 : (tensor<64x32xf32, #blocked>) -> !ttg.memdesc<64x32xf32, #shared, #smem, mutable>
      scf.yield %iter_desc : !tt.tensordesc<1x64x32xf32>
    } else {
      // CHECK: tt.descriptor_load {{.*}} : !tt.tensordesc<1x64x32xf32, #[[$PADDED_FALLBACK]]> -> tensor<64x32xf32, #[[$BLOCKED]]>
      %5 = tt.descriptor_load %iter_desc[%c0_i32, %c0_i32, %c1_i32] : !tt.tensordesc<1x64x32xf32> -> tensor<64x32xf32, #blocked>
      %6 = ttg.local_alloc %5 : (tensor<64x32xf32, #blocked>) -> !ttg.memdesc<64x32xf32, #shared1, #smem, mutable>
      scf.yield %iter_desc : !tt.tensordesc<1x64x32xf32>
    }
    scf.yield %2 : !tt.tensordesc<1x64x32xf32>
  }
  tt.return
}
}

// -----
// Test that TDM loads inherit the explicit shared allocation encoding through
// descriptor updates.
#padded = #ttg.padded_shared<[128:+8] {order = [1, 0], shape = [128, 32]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250"} {
// CHECK-DAG: #[[$TDM_PADDED:.*]] = #ttg.padded_shared<[128:+8] {order = [1, 0], shape = [128, 32]}>
// CHECK-LABEL: @tdm_load_allocation_encoding
tt.func public @tdm_load_allocation_encoding(%desc: !tt.tensordesc<128x32xf16>, %m: i32, %k: i32) {
  // CHECK-SAME: %[[DESC:.*]]: !tt.tensordesc<128x32xf16, #[[$TDM_PADDED]]>
  %alloc = ttg.local_alloc : () -> !ttg.memdesc<128x32xf16, #padded, #smem, mutable>
  // CHECK: %[[POSITIONED:.*]] = amdg.update_tensor_descriptor %[[DESC]] {{.*}} : !tt.tensordesc<128x32xf16, #[[$TDM_PADDED]]>
  %positioned = amdg.update_tensor_descriptor %desc add_offsets = [%m, %k] : !tt.tensordesc<128x32xf16>
  // CHECK: amdg.async_tdm_copy_global_to_local %[[POSITIONED]] into {{.*}} : !tt.tensordesc<128x32xf16, #[[$TDM_PADDED]]> -> !ttg.memdesc<128x32xf16, #[[$TDM_PADDED]], #smem, mutable>
  %token = amdg.async_tdm_copy_global_to_local %positioned into %alloc : !tt.tensordesc<128x32xf16> -> !ttg.memdesc<128x32xf16, #padded, #smem, mutable>
  tt.return
}
}

// -----
// Test that TDM stores inherit a swizzled source allocation encoding.
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250"} {
// CHECK-DAG: #[[$TDM_SHARED:.*]] = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
// CHECK-LABEL: @tdm_store_allocation_encoding
tt.func public @tdm_store_allocation_encoding(%desc: !tt.tensordesc<32x32xf16>) {
  // CHECK-SAME: %[[DESC:.*]]: !tt.tensordesc<32x32xf16, #[[$TDM_SHARED]]>
  %alloc = ttg.local_alloc : () -> !ttg.memdesc<32x32xf16, #shared, #smem, mutable>
  // CHECK: amdg.async_tdm_copy_local_to_global %[[DESC]] from {{.*}} : !ttg.memdesc<32x32xf16, #[[$TDM_SHARED]], #smem, mutable> -> !tt.tensordesc<32x32xf16, #[[$TDM_SHARED]]>
  amdg.async_tdm_copy_local_to_global %desc from %alloc : !ttg.memdesc<32x32xf16, #shared, #smem, mutable> -> !tt.tensordesc<32x32xf16>
  tt.return
}
}

// -----
// A pinned allocation is valid for TDM, and descriptor assignment uses the
// concrete physical layout under the pin rather than the wrapper.
#padded = #ttg.padded_shared<[128:+8] {order = [1, 0], shape = [128, 32]}>
#pinned = #tlx.user_layout<#padded>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
// CHECK-DAG: #[[$PINNED_TDM_PADDED:.*]] = #ttg.padded_shared<[128:+8] {order = [1, 0], shape = [128, 32]}>
// CHECK-DAG: #[[$PINNED_TDM:.*]] = #tlx.user_layout<#[[$PINNED_TDM_PADDED]]>
// CHECK-LABEL: @tdm_load_pinned_allocation_encoding
tt.func public @tdm_load_pinned_allocation_encoding(%desc: !tt.tensordesc<128x32xf16>) {
  // CHECK-SAME: %[[PINNED_DESC:.*]]: !tt.tensordesc<128x32xf16, #[[$PINNED_TDM_PADDED]]>
  %alloc = ttg.local_alloc : () -> !ttg.memdesc<128x32xf16, #pinned, #smem, mutable>
  // CHECK: amdg.async_tdm_copy_global_to_local %[[PINNED_DESC]] into {{.*}} : !tt.tensordesc<128x32xf16, #[[$PINNED_TDM_PADDED]]> -> !ttg.memdesc<128x32xf16, #[[$PINNED_TDM]], #smem, mutable>
  %token = amdg.async_tdm_copy_global_to_local %desc into %alloc : !tt.tensordesc<128x32xf16> -> !ttg.memdesc<128x32xf16, #pinned, #smem, mutable>
  tt.return
}
}

// -----
// Store descriptor assignment also reads through the allocation pin.
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#pinned = #tlx.user_layout<#shared>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
// CHECK-DAG: #[[$PINNED_TDM_SHARED:.*]] = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
// CHECK-DAG: #[[$PINNED_TDM_STORE:.*]] = #tlx.user_layout<#[[$PINNED_TDM_SHARED]]>
// CHECK-LABEL: @tdm_store_pinned_allocation_encoding
tt.func public @tdm_store_pinned_allocation_encoding(%desc: !tt.tensordesc<32x32xf16>) {
  // CHECK-SAME: %[[PINNED_STORE_DESC:.*]]: !tt.tensordesc<32x32xf16, #[[$PINNED_TDM_SHARED]]>
  %alloc = ttg.local_alloc : () -> !ttg.memdesc<32x32xf16, #pinned, #smem, mutable>
  // CHECK: amdg.async_tdm_copy_local_to_global %[[PINNED_STORE_DESC]] from {{.*}} : !ttg.memdesc<32x32xf16, #[[$PINNED_TDM_STORE]], #smem, mutable> -> !tt.tensordesc<32x32xf16, #[[$PINNED_TDM_SHARED]]>
  amdg.async_tdm_copy_local_to_global %desc from %alloc : !ttg.memdesc<32x32xf16, #pinned, #smem, mutable> -> !tt.tensordesc<32x32xf16>
  tt.return
}
}

// -----
// Pins nested inside a partitioned layout are normalized before descriptor
// assignment and verification as well.
#padded = #ttg.padded_shared<[128:+8] {order = [1, 0], shape = [64, 32]}>
#pinned_inner = #tlx.user_layout<#padded>
#partitioned = #ttg.partitioned_shared<{numPartitions = 2, numGroups = 1, partitionDim = 0, partitionLayout = #pinned_inner}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
// CHECK-DAG: #[[$PARTITIONED_TDM_PADDED:.*]] = #ttg.padded_shared<[128:+8] {order = [1, 0], shape = [64, 32]}>
// CHECK-DAG: #[[$PARTITIONED_TDM:.*]] = #ttg.partitioned_shared<{numPartitions = 2, numGroups = 1, partitionDim = 0, partitionLayout = #[[$PARTITIONED_TDM_PADDED]]}>
// CHECK-LABEL: @tdm_load_partitioned_pinned_inner_encoding
tt.func public @tdm_load_partitioned_pinned_inner_encoding(%desc: !tt.tensordesc<128x32xf16>) {
  // CHECK-SAME: %[[PARTITIONED_DESC:.*]]: !tt.tensordesc<128x32xf16, #[[$PARTITIONED_TDM]]>
  %alloc = ttg.local_alloc : () -> !ttg.memdesc<128x32xf16, #partitioned, #smem, mutable>
  // CHECK: amdg.async_tdm_copy_global_to_local %[[PARTITIONED_DESC]] into
  %token = amdg.async_tdm_copy_global_to_local %desc into %alloc : !tt.tensordesc<128x32xf16> -> !ttg.memdesc<128x32xf16, #partitioned, #smem, mutable>
  tt.return
}
}

// -----
// Fused TDM assigns each descriptor from its corresponding destination.
#padded_a = #ttg.padded_shared<[32:+8] {order = [1, 0], shape = [64, 32]}>
#padded_b = #ttg.padded_shared<[64:+8] {order = [1, 0], shape = [32, 64]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250"} {
// CHECK-DAG: #[[$FUSED_A:.*]] = #ttg.padded_shared<[32:+8] {order = [1, 0], shape = [64, 32]}>
// CHECK-DAG: #[[$FUSED_B:.*]] = #ttg.padded_shared<[64:+8] {order = [1, 0], shape = [32, 64]}>
// CHECK-LABEL: @fused_tdm_allocation_encodings
tt.func public @fused_tdm_allocation_encodings(
    %a: !tt.tensordesc<64x32xf16>, %b: !tt.tensordesc<32x64xf16>,
    %m: i32, %n: i32) {
  // CHECK-SAME: %[[A:.*]]: !tt.tensordesc<64x32xf16, #[[$FUSED_A]]>
  // CHECK-SAME: %[[B:.*]]: !tt.tensordesc<32x64xf16, #[[$FUSED_B]]>
  %da = ttg.local_alloc : () -> !ttg.memdesc<64x32xf16, #padded_a, #smem, mutable>
  %db = ttg.local_alloc : () -> !ttg.memdesc<32x64xf16, #padded_b, #smem, mutable>
  %pa = amdg.update_tensor_descriptor %a add_offsets = [%m, %n] : !tt.tensordesc<64x32xf16>
  %pb = amdg.update_tensor_descriptor %b add_offsets = [%m, %n] : !tt.tensordesc<32x64xf16>
  // CHECK: amdg.async_tdm_fused_copy_global_to_local %{{.*}}, %{{.*}} into %{{.*}}, %{{.*}} {warp_used_hints = array<i32: 3, 12>} : !tt.tensordesc<64x32xf16, #[[$FUSED_A]]>, !tt.tensordesc<32x64xf16, #[[$FUSED_B]]> -> !ttg.memdesc<64x32xf16, #[[$FUSED_A]], #smem, mutable>, !ttg.memdesc<32x64xf16, #[[$FUSED_B]], #smem, mutable>
  %token = amdg.async_tdm_fused_copy_global_to_local %pa, %pb into %da, %db {warp_used_hints = array<i32: 3, 12>} : !tt.tensordesc<64x32xf16>, !tt.tensordesc<32x64xf16> -> !ttg.memdesc<64x32xf16, #padded_a, #smem, mutable>, !ttg.memdesc<32x64xf16, #padded_b, #smem, mutable>
  tt.return
}
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [4, 1], order = [1, 0]}>
// CHECK: #[[$FP4_PADDED:.*]] = #ttg.padded_shared<[32:+16] {order = [1, 0], shape = [32, 32]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32, ttg.target = "hip:gfx1250"} {
  // CHECK-LABEL: native_fp4_descriptor_fallback
  tt.func @native_fp4_descriptor_fallback(%desc: !tt.tensordesc<32x32x!tt.fp4e2m1x2>) -> tensor<32x32x!tt.fp4e2m1x2, #blocked> {
    %zero = arith.constant 0 : i32
    // CHECK: tt.descriptor_load {{.*}} : !tt.tensordesc<32x32x!tt.fp4e2m1x2, #[[$FP4_PADDED]]>
    %value = tt.descriptor_load %desc[%zero, %zero] : !tt.tensordesc<32x32x!tt.fp4e2m1x2> -> tensor<32x32x!tt.fp4e2m1x2, #blocked>
    tt.return %value : tensor<32x32x!tt.fp4e2m1x2, #blocked>
  }
}

// -----
// ds_load_b64 serves the whole wave, so an f32 operand at kWidth 2 pads four
// dwords rather than two.
// CHECK-DAG: #[[$PADDED_F32:.*]] = #ttg.padded_shared<[64:+4] {order = [1, 0], shape = [128, 32]}>
#blocked = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [8, 4], warpsPerCTA = [4, 1], order = [1, 0]}>
#mma = #ttg.amd_wmma<{version = 3, isTranspose = true, ctaLayout = {warp = [[0, 1], [1, 0]]}, instrShape = [16, 16, 4]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
// CHECK-LABEL: @descriptor_load_f32_dot_operand
tt.func public @descriptor_load_f32_dot_operand(%arg0: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %arg1: i32, %arg2: i32, %arg3: i64) -> tensor<128x128xf32, #mma> {
  // CHECK: tt.make_tensor_descriptor {{.*}} : !tt.ptr<f32>, !tt.tensordesc<128x32xf32, #[[$PADDED_F32]]>
  %c0_i32 = arith.constant 0 : i32
  %c1_i64 = arith.constant 1 : i64
  %0 = tt.make_tensor_descriptor %arg0, [%arg1, %arg2], [%arg3, %c1_i64] : !tt.ptr<f32>, !tt.tensordesc<128x32xf32>
  %1 = tt.descriptor_load %0[%c0_i32, %c0_i32] : !tt.tensordesc<128x32xf32> -> tensor<128x32xf32, #blocked>
  %2 = ttg.convert_layout %1 : tensor<128x32xf32, #blocked> -> tensor<128x32xf32, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>>
  %b = arith.constant dense<0.000000e+00> : tensor<32x128xf32, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>>
  %acc = arith.constant dense<0.000000e+00> : tensor<128x128xf32, #mma>
  %3 = tt.dot %2, %b, %acc : tensor<128x32xf32, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>> * tensor<32x128xf32, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>> -> tensor<128x128xf32, #mma>
  tt.return %3 : tensor<128x128xf32, #mma>
}
}
