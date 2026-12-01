// RUN: triton-opt %s -split-input-file --nvgpu-2cta-transform-loads | FileCheck %s
// Cooperative marking is a performance choice; the knob selects the per-CTA
// protocol for A/B benchmarking while leaving B splitting in place.
// RUN: env TRITON_DISABLE_2CTA_COOPERATIVE_LOADS=1 triton-opt %s -split-input-file --nvgpu-2cta-transform-loads | FileCheck %s --check-prefix=PERCTA

// Test: Transform B descriptor loads for 2-CTA mode.
// When TCGen5MMAOp has two_ctas=true, the pass should:
// 1. Clone the MakeTensorDescOp with half-width block shape (64x64 instead of 64x128)
// 2. Insert ClusterCTAIdOp + CTA-based offset computation
// 3. Create new DescriptorLoadOp with half-width result

// CHECK-LABEL: @matmul_2cta_transform_loads
// PERCTA-LABEL: @matmul_2cta_transform_loads
// PERCTA: ttng.tc_gen5_mma
// PERCTA-NOT: two_cta_load
// Two make_tensor_descriptor ops: original A and cloned half-width B
// CHECK: tt.make_tensor_descriptor %{{.*}} : !tt.ptr<f16>, !tt.tensordesc<128x64xf16>
// CHECK: tt.make_tensor_descriptor %{{.*}} : !tt.ptr<f16>, !tt.tensordesc<64x64xf16>
// Rank-2 A operand also uses the hardware CTA-group TMA protocol.
// CHECK: tt.descriptor_load %{{.*}} {{.*}}two_cta_load{{.*}} : !tt.tensordesc<128x64xf16>
// CTA offset computation inside the loop
// CHECK: %[[CTA_ID:.*]] = nvg.cluster_id
// CHECK: %[[C2:.*]] = arith.constant 2 : i32
// CHECK: %[[MOD:.*]] = arith.remsi %[[CTA_ID]], %[[C2]]
// CHECK: %[[HALF:.*]] = arith.constant 64 : i32
// CHECK: %[[OFF:.*]] = arith.muli %[[MOD]], %[[HALF]]
// CHECK: arith.addi %{{.*}}, %[[OFF]]
// Rank-2 B uses the same protocol. Rank-1 metadata remains per-CTA.
// CHECK: tt.descriptor_load %{{.*}} {{.*}}two_cta_load{{.*}} : !tt.tensordesc<64x64xf16>
// Half-width B alloc
// CHECK: ttg.local_alloc %{{.*}} : {{.*}} -> !ttg.memdesc<64x64xf16
// CHECK: tt.descriptor_load %{{.*}} : !tt.tensordesc<128xf32>
// MMA with two_ctas and half-width B
// CHECK: ttng.tc_gen5_mma {{.*}} {two_ctas}

#blocked = #ttg.blocked<{sizePerThread = [4, 4], threadsPerWarp = [1, 32], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked3 = #ttg.blocked<{sizePerThread = [1, 128], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [0, 1]}>
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#smem = #ttg.shared_memory
#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 128, colStride = 1>

module attributes {"ttg.cluster-dim-x" = 2 : i32, "ttg.cluster-dim-y" = 1 : i32, "ttg.cluster-dim-z" = 1 : i32, "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @matmul_2cta_transform_loads(
      %a_ptr: !tt.ptr<f16>,
      %b_ptr: !tt.ptr<f16>,
      %m_desc: !tt.tensordesc<128xf32>,
      %M: i32 {tt.divisibility = 16 : i32},
      %N: i32 {tt.divisibility = 16 : i32},
      %K: i32 {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %true = arith.constant true
    %c128_i32 = arith.constant 128 : i32
    %c64_i32 = arith.constant 64 : i32
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %cN_i64 = arith.extsi %N : i32 to i64
    %c1_i64 = arith.constant 1 : i64
    %cst = arith.constant dense<0.000000e+00> : tensor<128x128xf32, #blocked>

    %pid = tt.get_program_id x : i32
    %offs_am = arith.muli %pid, %c128_i32 : i32
    %offs_bn = arith.muli %pid, %c128_i32 : i32

    // A descriptor: 128x64 block
    %a_desc = tt.make_tensor_descriptor %a_ptr, [%M, %K], [%cN_i64, %c1_i64] : !tt.ptr<f16>, !tt.tensordesc<128x64xf16>
    // B descriptor: 64x128 block (pass should clone this with 64x64)
    %b_desc = tt.make_tensor_descriptor %b_ptr, [%K, %N], [%cN_i64, %c1_i64] : !tt.ptr<f16>, !tt.tensordesc<64x128xf16>

    %accumulator = scf.for %k = %c0_i32 to %c1_i32 step %c1_i32 iter_args(%acc = %cst) -> (tensor<128x128xf32, #blocked>) : i32 {
      %offs_k = arith.muli %k, %c64_i32 : i32

      // A load (not modified)
      %a = tt.descriptor_load %a_desc[%offs_am, %offs_k] : !tt.tensordesc<128x64xf16> -> tensor<128x64xf16, #blocked1>
      %a_smem = ttg.local_alloc %a : (tensor<128x64xf16, #blocked1>) -> !ttg.memdesc<128x64xf16, #shared, #smem>

      // B load (should be transformed to half-width with CTA offset)
      %b = tt.descriptor_load %b_desc[%offs_k, %offs_bn] : !tt.tensordesc<64x128xf16> -> tensor<64x128xf16, #blocked1>
      %b_smem = ttg.local_alloc %b : (tensor<64x128xf16, #blocked1>) -> !ttg.memdesc<64x128xf16, #shared, #smem>
      %m = tt.descriptor_load %m_desc[%offs_am] : !tt.tensordesc<128xf32> -> tensor<128xf32>

      %acc_layout = ttg.convert_layout %acc : tensor<128x128xf32, #blocked> -> tensor<128x128xf32, #blocked3>
      %acc_tmem, %token = ttng.tmem_alloc %acc_layout : (tensor<128x128xf32, #blocked3>) -> (!ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>, !ttg.async.token)

      // 2-CTA MMA: pass should transform B load above
      %mma_token = ttng.tc_gen5_mma %a_smem, %b_smem, %acc_tmem[%token], %true, %true {two_ctas} : !ttg.memdesc<128x64xf16, #shared, #smem>, !ttg.memdesc<64x128xf16, #shared, #smem>, !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>

      %result, %load_token = ttng.tmem_load %acc_tmem[%mma_token] : !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable> -> tensor<128x128xf32, #blocked3>
      %result_layout = ttg.convert_layout %result : tensor<128x128xf32, #blocked3> -> tensor<128x128xf32, #blocked>

      scf.yield %result_layout : tensor<128x128xf32, #blocked>
    }

    tt.return
  }
}

// -----

// Rank-3 BMM descriptors use a leading unit block dimension so a globally
// persistent worker can change batches without reconstructing descriptors.
// The descriptor load still produces the rank-2 tile consumed by dot.  The B
// transform must split the descriptor's last dimension, not the result's
// dimension number, and preserve the leading batch index.
// CHECK-LABEL: @matmul_2cta_rank3_descriptors
// CHECK: tt.make_tensor_descriptor %{{.*}} : !tt.ptr<f16>, !tt.tensordesc<1x128x64xf16>
// CHECK: tt.make_tensor_descriptor %{{.*}} : !tt.ptr<f16>, !tt.tensordesc<1x64x64xf16>
// CHECK: tt.descriptor_load %{{.*}}[%{{.*}}, %{{.*}}, %{{.*}}] {{.*}}two_cta_load{{.*}} : !tt.tensordesc<1x128x64xf16>
// CHECK: %[[CTA_ID_3D:.*]] = nvg.cluster_id
// CHECK: %[[MOD_3D:.*]] = arith.remsi %[[CTA_ID_3D]], %{{.*}}
// CHECK: %[[OFF_3D:.*]] = arith.muli %[[MOD_3D]], %{{.*}}
// CHECK: %[[N_3D:.*]] = arith.addi %{{.*}}, %[[OFF_3D]]
// CHECK: tt.descriptor_load %{{.*}}[%{{.*}}, %{{.*}}, %[[N_3D]]] {{.*}}two_cta_load{{.*}} : !tt.tensordesc<1x64x64xf16> -> tensor<64x64xf16
// CHECK: ttng.tc_gen5_mma {{.*}} {two_ctas}

#blocked_r3 = #ttg.blocked<{sizePerThread = [4, 4], threadsPerWarp = [1, 32], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked1_r3 = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked3_r3 = #ttg.blocked<{sizePerThread = [1, 128], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [0, 1]}>
#shared_r3 = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#smem_r3 = #ttg.shared_memory
#tmem_r3 = #ttng.tensor_memory_encoding<blockM = 128, blockN = 128, colStride = 1>

module attributes {"ttg.cluster-dim-x" = 2 : i32, "ttg.cluster-dim-y" = 1 : i32, "ttg.cluster-dim-z" = 1 : i32, "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @matmul_2cta_rank3_descriptors(
      %a_ptr: !tt.ptr<f16>,
      %b_ptr: !tt.ptr<f16>,
      %B: i32 {tt.divisibility = 16 : i32},
      %M: i32 {tt.divisibility = 16 : i32},
      %N: i32 {tt.divisibility = 16 : i32},
      %K: i32 {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %true = arith.constant true
    %c128_i32 = arith.constant 128 : i32
    %c64_i32 = arith.constant 64 : i32
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %c1_i64 = arith.constant 1 : i64
    %c128_i64 = arith.constant 128 : i64
    %stride_b = arith.extsi %K : i32 to i64
    %n_i64 = arith.extsi %N : i32 to i64
    %stride_a_batch = arith.muli %stride_b, %c128_i64 : i64
    %stride_b_batch = arith.muli %stride_b, %n_i64 : i64
    %cst = arith.constant dense<0.000000e+00> : tensor<128x128xf32, #blocked_r3>
    %batch = tt.get_program_id y : i32
    %pid = tt.get_program_id x : i32
    %offs_am = arith.muli %pid, %c128_i32 : i32
    %offs_bn = arith.muli %pid, %c128_i32 : i32

    %a_desc = tt.make_tensor_descriptor %a_ptr, [%B, %M, %K], [%stride_a_batch, %stride_b, %c1_i64] : !tt.ptr<f16>, !tt.tensordesc<1x128x64xf16>
    %b_desc = tt.make_tensor_descriptor %b_ptr, [%B, %K, %N], [%stride_b_batch, %n_i64, %c1_i64] : !tt.ptr<f16>, !tt.tensordesc<1x64x128xf16>

    %accumulator = scf.for %k = %c0_i32 to %c1_i32 step %c1_i32 iter_args(%acc = %cst) -> (tensor<128x128xf32, #blocked_r3>) : i32 {
      %offs_k = arith.muli %k, %c64_i32 : i32
      %a = tt.descriptor_load %a_desc[%batch, %offs_am, %offs_k] : !tt.tensordesc<1x128x64xf16> -> tensor<128x64xf16, #blocked1_r3>
      %a_smem = ttg.local_alloc %a : (tensor<128x64xf16, #blocked1_r3>) -> !ttg.memdesc<128x64xf16, #shared_r3, #smem_r3>
      %b = tt.descriptor_load %b_desc[%batch, %offs_k, %offs_bn] : !tt.tensordesc<1x64x128xf16> -> tensor<64x128xf16, #blocked1_r3>
      %b_smem = ttg.local_alloc %b : (tensor<64x128xf16, #blocked1_r3>) -> !ttg.memdesc<64x128xf16, #shared_r3, #smem_r3>
      %acc_layout = ttg.convert_layout %acc : tensor<128x128xf32, #blocked_r3> -> tensor<128x128xf32, #blocked3_r3>
      %acc_tmem, %token = ttng.tmem_alloc %acc_layout : (tensor<128x128xf32, #blocked3_r3>) -> (!ttg.memdesc<128x128xf32, #tmem_r3, #ttng.tensor_memory, mutable>, !ttg.async.token)
      %mma_token = ttng.tc_gen5_mma %a_smem, %b_smem, %acc_tmem[%token], %true, %true {two_ctas} : !ttg.memdesc<128x64xf16, #shared_r3, #smem_r3>, !ttg.memdesc<64x128xf16, #shared_r3, #smem_r3>, !ttg.memdesc<128x128xf32, #tmem_r3, #ttng.tensor_memory, mutable>
      %result, %load_token = ttng.tmem_load %acc_tmem[%mma_token] : !ttg.memdesc<128x128xf32, #tmem_r3, #ttng.tensor_memory, mutable> -> tensor<128x128xf32, #blocked3_r3>
      %result_layout = ttg.convert_layout %result : tensor<128x128xf32, #blocked3_r3> -> tensor<128x128xf32, #blocked_r3>
      scf.yield %result_layout : tensor<128x128xf32, #blocked_r3>
    }
    tt.return
  }
}

// -----

// Test: descriptor_load -> trans -> truncf -> local_alloc is split to half width
// and, since each CTA writes its B half from registers, tagged two_cta_register_b.
// CHECK-LABEL: @matmul_2cta_transposed_truncated_b
// CHECK-SAME: %[[B_DESC:.*]]: !tt.tensordesc<64x64xf32>
// CHECK-NOT: !tt.tensordesc<128x64xf32>
// CHECK: %[[B_LOAD:.*]] = tt.descriptor_load %[[B_DESC]]{{.*}}two_cta_b{{.*}} : !tt.tensordesc<64x64xf32> -> tensor<64x64xf32
// CHECK: %[[B_TRANS:.*]] = tt.trans %[[B_LOAD]] {order = array<i32: 1, 0>}
// CHECK: %[[B_TRUNC:.*]] = arith.truncf %[[B_TRANS]] to_nearest_even fastmath<contract>
// CHECK: ttg.local_alloc %[[B_TRUNC]]
// CHECK: ttng.tc_gen5_mma {{.*}} {two_cta_register_b, two_ctas}

#trunc_src = #ttg.blocked<{sizePerThread = [1, 64], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [0, 1]}>
#trunc_dst = #ttg.blocked<{sizePerThread = [64, 1], threadsPerWarp = [1, 32], warpsPerCTA = [1, 4], order = [1, 0]}>
#trunc_shared_a = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#trunc_shared_b = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = true, elementBitWidth = 16}>
#trunc_smem = #ttg.shared_memory
#trunc_tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 128, colStride = 1>

module attributes {"ttg.cluster-dim-x" = 2 : i32, "ttg.cluster-dim-y" = 1 : i32, "ttg.cluster-dim-z" = 1 : i32, "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @matmul_2cta_transposed_truncated_b(
      %b_desc: !tt.tensordesc<128x64xf32>,
      %a_smem: !ttg.memdesc<128x64xbf16, #trunc_shared_a, #trunc_smem>,
      %acc: !ttg.memdesc<128x128xf32, #trunc_tmem, #ttng.tensor_memory, mutable>,
      %token: !ttg.async.token) attributes {noinline = false} {
    %true = arith.constant true
    %c0_i32 = arith.constant 0 : i32

    %b = tt.descriptor_load %b_desc[%c0_i32, %c0_i32] : !tt.tensordesc<128x64xf32> -> tensor<128x64xf32, #trunc_src>
    %b_trans = tt.trans %b {order = array<i32: 1, 0>} : tensor<128x64xf32, #trunc_src> -> tensor<64x128xf32, #trunc_dst>
    %b_trunc = arith.truncf %b_trans to_nearest_even fastmath<contract> : tensor<64x128xf32, #trunc_dst> to tensor<64x128xbf16, #trunc_dst>
    %b_smem = ttg.local_alloc %b_trunc : (tensor<64x128xbf16, #trunc_dst>) -> !ttg.memdesc<64x128xbf16, #trunc_shared_b, #trunc_smem>
    %mma = ttng.tc_gen5_mma %a_smem, %b_smem, %acc[%token], %true, %true {two_ctas} : !ttg.memdesc<128x64xbf16, #trunc_shared_a, #trunc_smem>, !ttg.memdesc<64x128xbf16, #trunc_shared_b, #trunc_smem>, !ttg.memdesc<128x128xf32, #trunc_tmem, #ttng.tensor_memory, mutable>
    tt.return
  }
}

// -----

// Test: A single full V descriptor load split between two 2-CTA PV MMAs must
// become one cooperative half-width load and two zero-copy shared-memory
// views. This avoids two TMA loads without staging V through registers.
// CHECK-LABEL: @fa_split_v_load
// CHECK-SAME: %[[DESC:.*]]: !tt.tensordesc<128x64xbf16>
// CHECK: %[[V:.*]] = tt.descriptor_load %[[DESC]]{{.*}}two_cta_b{{.*}} : !tt.tensordesc<128x64xbf16>
// CHECK: %[[FULL:.*]] = ttg.local_alloc %[[V]] : {{.*}} -> !ttg.memdesc<128x64xbf16
// CHECK: %[[V0:.*]] = ttg.memdesc_subslice %[[FULL]][0, 0] : {{.*}} -> !ttg.memdesc<64x64xbf16, {{.*}}, {{.*}}, 128x64>
// CHECK: %[[V1:.*]] = ttg.memdesc_subslice %[[FULL]][64, 0] : {{.*}} -> !ttg.memdesc<64x64xbf16, {{.*}}, {{.*}}, 128x64>
// CHECK-NOT: tt.split
// CHECK: ttng.tc_gen5_mma %{{.*}}, %[[V0]], {{.*}} {two_ctas}
// CHECK: ttng.tc_gen5_mma %{{.*}}, %[[V1]], {{.*}} {two_ctas}

#v_blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [2, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
#v_reshape = #ttg.blocked<{sizePerThread = [1, 1, 8], threadsPerWarp = [1, 2, 16], warpsPerCTA = [1, 4, 1], order = [2, 1, 0]}>
#v_trans = #ttg.blocked<{sizePerThread = [1, 8, 1], threadsPerWarp = [2, 16, 1], warpsPerCTA = [4, 1, 1], order = [1, 0, 2]}>
#v_leaf = #ttg.linear<{register = [[0, 1], [0, 2], [0, 4], [8, 0], [16, 0], [32, 0]], lane = [[0, 8], [0, 16], [0, 32], [0, 64], [1, 0]], warp = [[2, 0], [4, 0]], block = []}>
#v_shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#v_smem = #ttg.shared_memory
#v_tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 128, colStride = 1>

module attributes {"ttg.cluster-dim-x" = 2 : i32, "ttg.cluster-dim-y" = 1 : i32, "ttg.cluster-dim-z" = 1 : i32, "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @fa_split_v_load(
      %v_desc: !tt.tensordesc<128x128xbf16>,
      %a0: !ttg.memdesc<256x64xbf16, #v_shared, #v_smem>,
      %a1: !ttg.memdesc<256x64xbf16, #v_shared, #v_smem>,
      %acc0: !ttg.memdesc<256x128xf32, #v_tmem, #ttng.tensor_memory, mutable>,
      %acc1: !ttg.memdesc<256x128xf32, #v_tmem, #ttng.tensor_memory, mutable>,
      %token0: !ttg.async.token,
      %token1: !ttg.async.token) attributes {noinline = false} {
    %true = arith.constant true
    %c0_i32 = arith.constant 0 : i32

    %v = tt.descriptor_load %v_desc[%c0_i32, %c0_i32] : !tt.tensordesc<128x128xbf16> -> tensor<128x128xbf16, #v_blocked>
    %v_reshape_value = tt.reshape %v : tensor<128x128xbf16, #v_blocked> -> tensor<2x64x128xbf16, #v_reshape>
    %v_trans_value = tt.trans %v_reshape_value {order = array<i32: 1, 2, 0>} : tensor<2x64x128xbf16, #v_reshape> -> tensor<64x128x2xbf16, #v_trans>
    %v0, %v1 = tt.split %v_trans_value : tensor<64x128x2xbf16, #v_trans> -> tensor<64x128xbf16, #v_leaf>
    %v0_smem = ttg.local_alloc %v0 : (tensor<64x128xbf16, #v_leaf>) -> !ttg.memdesc<64x128xbf16, #v_shared, #v_smem>
    %v1_smem = ttg.local_alloc %v1 : (tensor<64x128xbf16, #v_leaf>) -> !ttg.memdesc<64x128xbf16, #v_shared, #v_smem>

    %mma0 = ttng.tc_gen5_mma %a0, %v0_smem, %acc0[%token0], %true, %true {two_ctas} : !ttg.memdesc<256x64xbf16, #v_shared, #v_smem>, !ttg.memdesc<64x128xbf16, #v_shared, #v_smem>, !ttg.memdesc<256x128xf32, #v_tmem, #ttng.tensor_memory, mutable>
    %mma1 = ttng.tc_gen5_mma %a1, %v1_smem, %acc1[%token1], %true, %true {two_ctas} : !ttg.memdesc<256x64xbf16, #v_shared, #v_smem>, !ttg.memdesc<64x128xbf16, #v_shared, #v_smem>, !ttg.memdesc<256x128xf32, #v_tmem, #ttng.tensor_memory, mutable>
    tt.return
  }
}

// -----

// Test: Host-side TMA descriptor (function argument) with 2-CTA.
// The pass should update the argument's TensorDescType to half-width and
// transform the load, same as device-side but without cloning MakeTensorDescOp.
// CHECK-LABEL: @matmul_2cta_host_tma
// The function argument type should be updated to half-width
// CHECK-SAME: !tt.tensordesc<64x64xf16>
// CTA offset computation
// CHECK: %[[CTA_ID:.*]] = nvg.cluster_id
// CHECK: arith.remsi
// CHECK: arith.muli
// CHECK: arith.addi
// Half-width B load
// CHECK: tt.descriptor_load %{{.*}} : !tt.tensordesc<64x64xf16>
// CHECK: ttg.local_alloc %{{.*}} : {{.*}} -> !ttg.memdesc<64x64xf16
// CHECK: ttng.tc_gen5_mma {{.*}} {two_ctas}

#blocked_h = #ttg.blocked<{sizePerThread = [4, 4], threadsPerWarp = [1, 32], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked1_h = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked3_h = #ttg.blocked<{sizePerThread = [1, 128], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [0, 1]}>
#shared_h = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#smem_h = #ttg.shared_memory
#tmem_h = #ttng.tensor_memory_encoding<blockM = 128, blockN = 128, colStride = 1>

module attributes {"ttg.cluster-dim-x" = 2 : i32, "ttg.cluster-dim-y" = 1 : i32, "ttg.cluster-dim-z" = 1 : i32, "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @matmul_2cta_host_tma(
      %a_desc: !tt.tensordesc<128x64xf16>,
      %b_desc: !tt.tensordesc<64x128xf16>) attributes {noinline = false} {
    %true = arith.constant true
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %c64_i32 = arith.constant 64 : i32
    %c128_i32 = arith.constant 128 : i32
    %cst = arith.constant dense<0.000000e+00> : tensor<128x128xf32, #blocked_h>

    %pid = tt.get_program_id x : i32
    %offs_am = arith.muli %pid, %c128_i32 : i32
    %offs_bn = arith.muli %pid, %c128_i32 : i32

    %accumulator = scf.for %k = %c0_i32 to %c1_i32 step %c1_i32 iter_args(%acc = %cst) -> (tensor<128x128xf32, #blocked_h>) : i32 {
      %offs_k = arith.muli %k, %c64_i32 : i32

      %a = tt.descriptor_load %a_desc[%offs_am, %offs_k] : !tt.tensordesc<128x64xf16> -> tensor<128x64xf16, #blocked1_h>
      %a_smem = ttg.local_alloc %a : (tensor<128x64xf16, #blocked1_h>) -> !ttg.memdesc<128x64xf16, #shared_h, #smem_h>

      // Host-side B descriptor — pass should update the func arg type to half-width
      %b = tt.descriptor_load %b_desc[%offs_k, %offs_bn] : !tt.tensordesc<64x128xf16> -> tensor<64x128xf16, #blocked1_h>
      %b_smem = ttg.local_alloc %b : (tensor<64x128xf16, #blocked1_h>) -> !ttg.memdesc<64x128xf16, #shared_h, #smem_h>

      %acc_layout = ttg.convert_layout %acc : tensor<128x128xf32, #blocked_h> -> tensor<128x128xf32, #blocked3_h>
      %acc_tmem, %token = ttng.tmem_alloc %acc_layout : (tensor<128x128xf32, #blocked3_h>) -> (!ttg.memdesc<128x128xf32, #tmem_h, #ttng.tensor_memory, mutable>, !ttg.async.token)

      %mma_token = ttng.tc_gen5_mma %a_smem, %b_smem, %acc_tmem[%token], %true, %true {two_ctas} : !ttg.memdesc<128x64xf16, #shared_h, #smem_h>, !ttg.memdesc<64x128xf16, #shared_h, #smem_h>, !ttg.memdesc<128x128xf32, #tmem_h, #ttng.tensor_memory, mutable>

      %result, %load_token = ttng.tmem_load %acc_tmem[%mma_token] : !ttg.memdesc<128x128xf32, #tmem_h, #ttng.tensor_memory, mutable> -> tensor<128x128xf32, #blocked3_h>
      %result_layout = ttg.convert_layout %result : tensor<128x128xf32, #blocked3_h> -> tensor<128x128xf32, #blocked_h>

      scf.yield %result_layout : tensor<128x128xf32, #blocked_h>
    }

    tt.return
  }
}

// -----

// Test: Multiple B loads from the same host-side TMA descriptor should all use
// the same original block shape. The descriptor argument must be halved once,
// not once per MMA user.
// CHECK-LABEL: @matmul_2cta_host_tma_reused_desc
// CHECK-SAME: !tt.tensordesc<64x64xf16>
// CHECK-NOT: tensor<64x32xf16>
// CHECK: tt.descriptor_load %{{.*}} : !tt.tensordesc<64x64xf16> -> tensor<64x64xf16
// CHECK: tt.descriptor_load %{{.*}} : !tt.tensordesc<64x64xf16> -> tensor<64x64xf16
// CHECK: ttng.tc_gen5_mma {{.*}} {two_ctas}
// CHECK: ttng.tc_gen5_mma {{.*}} {two_ctas}

#blocked_r = #ttg.blocked<{sizePerThread = [4, 4], threadsPerWarp = [1, 32], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked1_r = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked3_r = #ttg.blocked<{sizePerThread = [1, 128], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [0, 1]}>
#shared_r = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#smem_r = #ttg.shared_memory
#tmem_r = #ttng.tensor_memory_encoding<blockM = 128, blockN = 128, colStride = 1>

module attributes {"ttg.cluster-dim-x" = 2 : i32, "ttg.cluster-dim-y" = 1 : i32, "ttg.cluster-dim-z" = 1 : i32, "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @matmul_2cta_host_tma_reused_desc(
      %a_desc: !tt.tensordesc<128x64xf16>,
      %b_desc: !tt.tensordesc<64x128xf16>) attributes {noinline = false} {
    %true = arith.constant true
    %c0_i32 = arith.constant 0 : i32
    %c64_i32 = arith.constant 64 : i32
    %c128_i32 = arith.constant 128 : i32
    %cst = arith.constant dense<0.000000e+00> : tensor<128x128xf32, #blocked_r>

    %a = tt.descriptor_load %a_desc[%c0_i32, %c0_i32] : !tt.tensordesc<128x64xf16> -> tensor<128x64xf16, #blocked1_r>
    %a_smem = ttg.local_alloc %a : (tensor<128x64xf16, #blocked1_r>) -> !ttg.memdesc<128x64xf16, #shared_r, #smem_r>

    %b0 = tt.descriptor_load %b_desc[%c0_i32, %c0_i32] : !tt.tensordesc<64x128xf16> -> tensor<64x128xf16, #blocked1_r>
    %b0_smem = ttg.local_alloc %b0 : (tensor<64x128xf16, #blocked1_r>) -> !ttg.memdesc<64x128xf16, #shared_r, #smem_r>

    %b1 = tt.descriptor_load %b_desc[%c64_i32, %c128_i32] : !tt.tensordesc<64x128xf16> -> tensor<64x128xf16, #blocked1_r>
    %b1_smem = ttg.local_alloc %b1 : (tensor<64x128xf16, #blocked1_r>) -> !ttg.memdesc<64x128xf16, #shared_r, #smem_r>

    %acc_layout0 = ttg.convert_layout %cst : tensor<128x128xf32, #blocked_r> -> tensor<128x128xf32, #blocked3_r>
    %acc_tmem0, %token0 = ttng.tmem_alloc %acc_layout0 : (tensor<128x128xf32, #blocked3_r>) -> (!ttg.memdesc<128x128xf32, #tmem_r, #ttng.tensor_memory, mutable>, !ttg.async.token)
    %mma_token0 = ttng.tc_gen5_mma %a_smem, %b0_smem, %acc_tmem0[%token0], %true, %true {two_ctas} : !ttg.memdesc<128x64xf16, #shared_r, #smem_r>, !ttg.memdesc<64x128xf16, #shared_r, #smem_r>, !ttg.memdesc<128x128xf32, #tmem_r, #ttng.tensor_memory, mutable>

    %acc_layout1 = ttg.convert_layout %cst : tensor<128x128xf32, #blocked_r> -> tensor<128x128xf32, #blocked3_r>
    %acc_tmem1, %token1 = ttng.tmem_alloc %acc_layout1 : (tensor<128x128xf32, #blocked3_r>) -> (!ttg.memdesc<128x128xf32, #tmem_r, #ttng.tensor_memory, mutable>, !ttg.async.token)
    %mma_token1 = ttng.tc_gen5_mma %a_smem, %b1_smem, %acc_tmem1[%token1], %true, %true {two_ctas} : !ttg.memdesc<128x64xf16, #shared_r, #smem_r>, !ttg.memdesc<64x128xf16, #shared_r, #smem_r>, !ttg.memdesc<128x128xf32, #tmem_r, #ttng.tensor_memory, mutable>

    tt.return
  }
}

// -----

// Test: No two_ctas attribute - pass should not modify anything
// CHECK-LABEL: @matmul_no_2cta
// CHECK-NOT: nvg.cluster_id
// CHECK: ttng.tc_gen5_mma
// CHECK-NOT: two_ctas

#blocked_b = #ttg.blocked<{sizePerThread = [4, 4], threadsPerWarp = [1, 32], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked1_b = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked2_b = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [2, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked3_b = #ttg.blocked<{sizePerThread = [1, 128], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [0, 1]}>
#shared_b = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#smem_b = #ttg.shared_memory
#tmem_b = #ttng.tensor_memory_encoding<blockM = 128, blockN = 128, colStride = 1>

module attributes {"ttg.cluster-dim-x" = 1 : i32, "ttg.cluster-dim-y" = 1 : i32, "ttg.cluster-dim-z" = 1 : i32, "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @matmul_no_2cta(
      %a_ptr: !tt.ptr<f16>,
      %b_ptr: !tt.ptr<f16>,
      %M: i32, %N: i32, %K: i32) attributes {noinline = false} {
    %true = arith.constant true
    %c128_i32 = arith.constant 128 : i32
    %c64_i32 = arith.constant 64 : i32
    %c0_i32 = arith.constant 0 : i32
    %cN_i64 = arith.extsi %N : i32 to i64
    %c1_i64 = arith.constant 1 : i64
    %cst = arith.constant dense<0.000000e+00> : tensor<128x128xf32, #blocked_b>

    %pid = tt.get_program_id x : i32
    %offs = arith.muli %pid, %c128_i32 : i32

    %a_desc = tt.make_tensor_descriptor %a_ptr, [%M, %K], [%cN_i64, %c1_i64] : !tt.ptr<f16>, !tt.tensordesc<128x64xf16>
    %b_desc = tt.make_tensor_descriptor %b_ptr, [%K, %N], [%cN_i64, %c1_i64] : !tt.ptr<f16>, !tt.tensordesc<64x128xf16>

    %a = tt.descriptor_load %a_desc[%offs, %c0_i32] : !tt.tensordesc<128x64xf16> -> tensor<128x64xf16, #blocked1_b>
    %a_smem = ttg.local_alloc %a : (tensor<128x64xf16, #blocked1_b>) -> !ttg.memdesc<128x64xf16, #shared_b, #smem_b>

    %b = tt.descriptor_load %b_desc[%c0_i32, %offs] : !tt.tensordesc<64x128xf16> -> tensor<64x128xf16, #blocked2_b>
    %b_smem = ttg.local_alloc %b : (tensor<64x128xf16, #blocked2_b>) -> !ttg.memdesc<64x128xf16, #shared_b, #smem_b>

    %acc_layout = ttg.convert_layout %cst : tensor<128x128xf32, #blocked_b> -> tensor<128x128xf32, #blocked3_b>
    %acc_tmem, %token = ttng.tmem_alloc %acc_layout : (tensor<128x128xf32, #blocked3_b>) -> (!ttg.memdesc<128x128xf32, #tmem_b, #ttng.tensor_memory, mutable>, !ttg.async.token)

    // No two_ctas - pass should not modify
    %mma_token = ttng.tc_gen5_mma %a_smem, %b_smem, %acc_tmem[%token], %true, %true : !ttg.memdesc<128x64xf16, #shared_b, #smem_b>, !ttg.memdesc<64x128xf16, #shared_b, #smem_b>, !ttg.memdesc<128x128xf32, #tmem_b, #ttng.tensor_memory, mutable>

    %result, %load_token = ttng.tmem_load %acc_tmem[%mma_token] : !ttg.memdesc<128x128xf32, #tmem_b, #ttng.tensor_memory, mutable> -> tensor<128x128xf32, #blocked3_b>
    tt.return
  }
}

// -----

// Test: halving the B block along the contiguous dimension must shrink the
// swizzle byte width to one that is legal for the halved shape. A 64-element
// fp16 contiguous dimension supports a 128B swizzle, but its 32-element half
// only supports 64B; carrying the 128B swizzle over produces an invalid
// NVMMASharedLayout ("block shape along the contiguous dimension 1 is too
// small for the swizzle byte size 128").
// CHECK-LABEL: @matmul_2cta_shrink_swizzle
// CHECK-SAME: !tt.tensordesc<64x32xf16, #[[SW64:[a-z0-9_]+]]>
// CHECK: tt.descriptor_load %{{.*}} : !tt.tensordesc<64x32xf16, #[[SW64]]>
// CHECK: ttg.local_alloc %{{.*}} -> !ttg.memdesc<64x32xf16, #[[SW64]]
// CHECK: ttng.tc_gen5_mma {{.*}} {two_ctas}

#blocked_s = #ttg.blocked<{sizePerThread = [4, 4], threadsPerWarp = [1, 32], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked1_s = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked3_s = #ttg.blocked<{sizePerThread = [1, 128], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [0, 1]}>
#shared_s = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#smem_s = #ttg.shared_memory
#tmem_s = #ttng.tensor_memory_encoding<blockM = 128, blockN = 64, colStride = 1>

module attributes {"ttg.cluster-dim-x" = 2 : i32, "ttg.cluster-dim-y" = 1 : i32, "ttg.cluster-dim-z" = 1 : i32, "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @matmul_2cta_shrink_swizzle(
      %a_desc: !tt.tensordesc<128x64xf16, #shared_s>,
      %b_desc: !tt.tensordesc<64x64xf16, #shared_s>) attributes {noinline = false} {
    %true = arith.constant true
    %c0_i32 = arith.constant 0 : i32
    %cst = arith.constant dense<0.000000e+00> : tensor<128x64xf32, #blocked_s>

    %a = tt.descriptor_load %a_desc[%c0_i32, %c0_i32] : !tt.tensordesc<128x64xf16, #shared_s> -> tensor<128x64xf16, #blocked1_s>
    %a_smem = ttg.local_alloc %a : (tensor<128x64xf16, #blocked1_s>) -> !ttg.memdesc<128x64xf16, #shared_s, #smem_s>

    %b = tt.descriptor_load %b_desc[%c0_i32, %c0_i32] : !tt.tensordesc<64x64xf16, #shared_s> -> tensor<64x64xf16, #blocked1_s>
    %b_smem = ttg.local_alloc %b : (tensor<64x64xf16, #blocked1_s>) -> !ttg.memdesc<64x64xf16, #shared_s, #smem_s>

    %acc_layout = ttg.convert_layout %cst : tensor<128x64xf32, #blocked_s> -> tensor<128x64xf32, #blocked3_s>
    %acc_tmem, %token = ttng.tmem_alloc %acc_layout : (tensor<128x64xf32, #blocked3_s>) -> (!ttg.memdesc<128x64xf32, #tmem_s, #ttng.tensor_memory, mutable>, !ttg.async.token)

    %mma_token = ttng.tc_gen5_mma %a_smem, %b_smem, %acc_tmem[%token], %true, %true {two_ctas} : !ttg.memdesc<128x64xf16, #shared_s, #smem_s>, !ttg.memdesc<64x64xf16, #shared_s, #smem_s>, !ttg.memdesc<128x64xf32, #tmem_s, #ttng.tensor_memory, mutable>

    tt.return
  }
}

// -----

// Test: a B transposed in registers is tagged two_cta_register_b.
// CHECK-LABEL: @matmul_2cta_register_trans_b
// CHECK: tt.descriptor_load {{.*}} -> tensor<32x64xf16
// CHECK: tt.trans
// CHECK: ttg.local_alloc {{.*}} -> !ttg.memdesc<64x32xf16
// CHECK: ttng.tc_gen5_mma {{.*}} {two_cta_register_b, two_ctas}

#blocked_t = #ttg.blocked<{sizePerThread = [4, 4], threadsPerWarp = [1, 32], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked1_t = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked2_t = #ttg.blocked<{sizePerThread = [8, 1], threadsPerWarp = [8, 4], warpsPerCTA = [1, 4], order = [0, 1]}>
#blocked3_t = #ttg.blocked<{sizePerThread = [1, 128], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [0, 1]}>
#shared_t = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#shared_tt = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = true, elementBitWidth = 16}>
#smem_t = #ttg.shared_memory
#tmem_t = #ttng.tensor_memory_encoding<blockM = 128, blockN = 64, colStride = 1>

module attributes {"ttg.cluster-dim-x" = 2 : i32, "ttg.cluster-dim-y" = 1 : i32, "ttg.cluster-dim-z" = 1 : i32, "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @matmul_2cta_register_trans_b(
      %a_desc: !tt.tensordesc<128x64xf16, #shared_t>,
      %b_desc: !tt.tensordesc<64x64xf16, #shared_t>) attributes {noinline = false} {
    %true = arith.constant true
    %c0_i32 = arith.constant 0 : i32
    %cst = arith.constant dense<0.000000e+00> : tensor<128x64xf32, #blocked_t>

    %a = tt.descriptor_load %a_desc[%c0_i32, %c0_i32] : !tt.tensordesc<128x64xf16, #shared_t> -> tensor<128x64xf16, #blocked1_t>
    %a_smem = ttg.local_alloc %a : (tensor<128x64xf16, #blocked1_t>) -> !ttg.memdesc<128x64xf16, #shared_t, #smem_t>

    %bt = tt.descriptor_load %b_desc[%c0_i32, %c0_i32] : !tt.tensordesc<64x64xf16, #shared_t> -> tensor<64x64xf16, #blocked1_t>
    %b = tt.trans %bt {order = array<i32: 1, 0>} : tensor<64x64xf16, #blocked1_t> -> tensor<64x64xf16, #blocked2_t>
    %b_smem = ttg.local_alloc %b : (tensor<64x64xf16, #blocked2_t>) -> !ttg.memdesc<64x64xf16, #shared_tt, #smem_t>

    %acc_layout = ttg.convert_layout %cst : tensor<128x64xf32, #blocked_t> -> tensor<128x64xf32, #blocked3_t>
    %acc_tmem, %token = ttng.tmem_alloc %acc_layout : (tensor<128x64xf32, #blocked3_t>) -> (!ttg.memdesc<128x64xf32, #tmem_t, #ttng.tensor_memory, mutable>, !ttg.async.token)

    %mma_token = ttng.tc_gen5_mma %a_smem, %b_smem, %acc_tmem[%token], %true, %true {two_ctas} : !ttg.memdesc<128x64xf16, #shared_t, #smem_t>, !ttg.memdesc<64x64xf16, #shared_tt, #smem_t>, !ttg.memdesc<128x64xf32, #tmem_t, #ttng.tensor_memory, mutable>

    tt.return
  }
}

// -----

// Test: an A tile that is also read in registers keeps a register-written
// bridge copy under 2-CTA, so the MMA is tagged two_cta_register_a. The A of
// @matmul_2cta_register_trans_b (descriptor load used only by its alloc) is not.
// CHECK-LABEL: @matmul_2cta_register_a_bridge
// CHECK: ttg.local_alloc {{.*}} -> !ttg.memdesc<128x64xf16
// CHECK: ttng.tc_gen5_mma {{.*}} {two_cta_register_a, two_ctas}
// CHECK-LABEL: @matmul_2cta_computed_a
// CHECK: ttng.tc_gen5_mma {{.*}} {two_cta_register_a, two_ctas}

#blocked_ra = #ttg.blocked<{sizePerThread = [4, 4], threadsPerWarp = [1, 32], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked1_ra = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked3_ra = #ttg.blocked<{sizePerThread = [1, 128], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [0, 1]}>
#shared_ra = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#shared_rat = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = true, elementBitWidth = 16}>
#smem_ra = #ttg.shared_memory
#tmem_ra = #ttng.tensor_memory_encoding<blockM = 128, blockN = 64, colStride = 1>

module attributes {"ttg.cluster-dim-x" = 2 : i32, "ttg.cluster-dim-y" = 1 : i32, "ttg.cluster-dim-z" = 1 : i32, "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @matmul_2cta_register_a_bridge(
      %a_desc: !tt.tensordesc<128x64xf16, #shared_ra>,
      %b_desc: !tt.tensordesc<64x64xf16, #shared_ra>,
      %out: !tt.ptr<f32>) attributes {noinline = false} {
    %true = arith.constant true
    %c0_i32 = arith.constant 0 : i32
    %cst = arith.constant dense<0.000000e+00> : tensor<128x64xf32, #blocked_ra>

    %a = tt.descriptor_load %a_desc[%c0_i32, %c0_i32] : !tt.tensordesc<128x64xf16, #shared_ra> -> tensor<128x64xf16, #blocked1_ra>
    %a_smem = ttg.local_alloc %a : (tensor<128x64xf16, #blocked1_ra>) -> !ttg.memdesc<128x64xf16, #shared_ra, #smem_ra>
    // Register consumer of the same A tile.
    %a_f32 = arith.extf %a : tensor<128x64xf16, #blocked1_ra> to tensor<128x64xf32, #blocked1_ra>
    %a_sum = "tt.reduce"(%a_f32) <{axis = 1 : i32}> ({
    ^bb0(%x: f32, %y: f32):
      %s = arith.addf %x, %y : f32
      tt.reduce.return %s : f32
    }) : (tensor<128x64xf32, #blocked1_ra>) -> tensor<128xf32, #ttg.slice<{dim = 1, parent = #blocked1_ra}>>

    %bt = tt.descriptor_load %b_desc[%c0_i32, %c0_i32] : !tt.tensordesc<64x64xf16, #shared_ra> -> tensor<64x64xf16, #blocked1_ra>
    %bt_smem = ttg.local_alloc %bt : (tensor<64x64xf16, #blocked1_ra>) -> !ttg.memdesc<64x64xf16, #shared_ra, #smem_ra>
    %b_smem = ttg.memdesc_trans %bt_smem {order = array<i32: 1, 0>} : !ttg.memdesc<64x64xf16, #shared_ra, #smem_ra> -> !ttg.memdesc<64x64xf16, #shared_rat, #smem_ra>

    %acc_layout = ttg.convert_layout %cst : tensor<128x64xf32, #blocked_ra> -> tensor<128x64xf32, #blocked3_ra>
    %acc_tmem, %token = ttng.tmem_alloc %acc_layout : (tensor<128x64xf32, #blocked3_ra>) -> (!ttg.memdesc<128x64xf32, #tmem_ra, #ttng.tensor_memory, mutable>, !ttg.async.token)

    %mma_token = ttng.tc_gen5_mma %a_smem, %b_smem, %acc_tmem[%token], %true, %true {two_ctas} : !ttg.memdesc<128x64xf16, #shared_ra, #smem_ra>, !ttg.memdesc<64x64xf16, #shared_rat, #smem_ra>, !ttg.memdesc<128x64xf32, #tmem_ra, #ttng.tensor_memory, mutable>

    tt.return
  }

  // An A computed in registers and stored to shared memory is tagged too.
  tt.func public @matmul_2cta_computed_a(
      %a_desc: !tt.tensordesc<128x64xf16, #shared_ra>,
      %b_desc: !tt.tensordesc<64x64xf16, #shared_ra>) attributes {noinline = false} {
    %true = arith.constant true
    %c0_i32 = arith.constant 0 : i32
    %cst = arith.constant dense<0.000000e+00> : tensor<128x64xf32, #blocked_ra>
    %a_in = tt.descriptor_load %a_desc[%c0_i32, %c0_i32] : !tt.tensordesc<128x64xf16, #shared_ra> -> tensor<128x64xf16, #blocked1_ra>
    %a = arith.negf %a_in : tensor<128x64xf16, #blocked1_ra>
    %a_smem = ttg.local_alloc %a : (tensor<128x64xf16, #blocked1_ra>) -> !ttg.memdesc<128x64xf16, #shared_ra, #smem_ra>
    %bt = tt.descriptor_load %b_desc[%c0_i32, %c0_i32] : !tt.tensordesc<64x64xf16, #shared_ra> -> tensor<64x64xf16, #blocked1_ra>
    %bt_smem = ttg.local_alloc %bt : (tensor<64x64xf16, #blocked1_ra>) -> !ttg.memdesc<64x64xf16, #shared_ra, #smem_ra>
    %b_smem = ttg.memdesc_trans %bt_smem {order = array<i32: 1, 0>} : !ttg.memdesc<64x64xf16, #shared_ra, #smem_ra> -> !ttg.memdesc<64x64xf16, #shared_rat, #smem_ra>
    %acc_layout = ttg.convert_layout %cst : tensor<128x64xf32, #blocked_ra> -> tensor<128x64xf32, #blocked3_ra>
    %acc_tmem, %token = ttng.tmem_alloc %acc_layout : (tensor<128x64xf32, #blocked3_ra>) -> (!ttg.memdesc<128x64xf32, #tmem_ra, #ttng.tensor_memory, mutable>, !ttg.async.token)
    %mma_token = ttng.tc_gen5_mma %a_smem, %b_smem, %acc_tmem[%token], %true, %true {two_ctas} : !ttg.memdesc<128x64xf16, #shared_ra, #smem_ra>, !ttg.memdesc<64x64xf16, #shared_rat, #smem_ra>, !ttg.memdesc<128x64xf32, #tmem_ra, #ttng.tensor_memory, mutable>
    tt.return
  }
}


// -----

// Test: an A written by local_store into a sourceless alloc, and an A carried
// through an scf.for iter_arg from a computed alloc, are tagged
// two_cta_register_a. A TMA-only A carried the same way is not.
// CHECK-LABEL: @matmul_2cta_local_store_a
// CHECK: ttng.tc_gen5_mma {{.*}} {two_cta_register_a, two_ctas}
// CHECK-LABEL: @matmul_2cta_loop_carried_computed_a
// CHECK: ttng.tc_gen5_mma {{.*}} {two_cta_register_a, two_ctas}
// CHECK-LABEL: @matmul_2cta_loop_carried_tma_a
// CHECK: ttng.tc_gen5_mma {{.*}} {two_ctas}
// CHECK-LABEL: @matmul_2cta_loop_carried_store_target_a
// CHECK: ttng.tc_gen5_mma {{.*}} {two_cta_register_a, two_ctas}
// CHECK-LABEL: @matmul_2cta_while_arg_a
// CHECK: ttng.tc_gen5_mma {{.*}} {two_cta_register_a, two_ctas}

#blocked_lc = #ttg.blocked<{sizePerThread = [4, 4], threadsPerWarp = [1, 32], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked1_lc = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked3_lc = #ttg.blocked<{sizePerThread = [1, 128], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [0, 1]}>
#shared_lc = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#shared_lct = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = true, elementBitWidth = 16}>
#smem_lc = #ttg.shared_memory
#tmem_lc = #ttng.tensor_memory_encoding<blockM = 128, blockN = 64, colStride = 1>

module attributes {"ttg.cluster-dim-x" = 2 : i32, "ttg.cluster-dim-y" = 1 : i32, "ttg.cluster-dim-z" = 1 : i32, "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @matmul_2cta_local_store_a(
      %a_desc: !tt.tensordesc<128x64xf16, #shared_lc>,
      %b_desc: !tt.tensordesc<64x64xf16, #shared_lc>) attributes {noinline = false} {
    %true = arith.constant true
    %c0_i32 = arith.constant 0 : i32
    %cst = arith.constant dense<0.000000e+00> : tensor<128x64xf32, #blocked_lc>
    %a_in = tt.descriptor_load %a_desc[%c0_i32, %c0_i32] : !tt.tensordesc<128x64xf16, #shared_lc> -> tensor<128x64xf16, #blocked1_lc>
    %a = arith.negf %a_in : tensor<128x64xf16, #blocked1_lc>
    %a_smem = ttg.local_alloc : () -> !ttg.memdesc<128x64xf16, #shared_lc, #smem_lc, mutable>
    ttg.local_store %a, %a_smem : tensor<128x64xf16, #blocked1_lc> -> !ttg.memdesc<128x64xf16, #shared_lc, #smem_lc, mutable>
    %bt = tt.descriptor_load %b_desc[%c0_i32, %c0_i32] : !tt.tensordesc<64x64xf16, #shared_lc> -> tensor<64x64xf16, #blocked1_lc>
    %bt_smem = ttg.local_alloc %bt : (tensor<64x64xf16, #blocked1_lc>) -> !ttg.memdesc<64x64xf16, #shared_lc, #smem_lc>
    %b_smem = ttg.memdesc_trans %bt_smem {order = array<i32: 1, 0>} : !ttg.memdesc<64x64xf16, #shared_lc, #smem_lc> -> !ttg.memdesc<64x64xf16, #shared_lct, #smem_lc>
    %acc_layout = ttg.convert_layout %cst : tensor<128x64xf32, #blocked_lc> -> tensor<128x64xf32, #blocked3_lc>
    %acc_tmem, %token = ttng.tmem_alloc %acc_layout : (tensor<128x64xf32, #blocked3_lc>) -> (!ttg.memdesc<128x64xf32, #tmem_lc, #ttng.tensor_memory, mutable>, !ttg.async.token)
    %mma_token = ttng.tc_gen5_mma %a_smem, %b_smem, %acc_tmem[%token], %true, %true {two_ctas} : !ttg.memdesc<128x64xf16, #shared_lc, #smem_lc, mutable>, !ttg.memdesc<64x64xf16, #shared_lct, #smem_lc>, !ttg.memdesc<128x64xf32, #tmem_lc, #ttng.tensor_memory, mutable>
    tt.return
  }

  tt.func public @matmul_2cta_loop_carried_computed_a(
      %a_desc: !tt.tensordesc<128x64xf16, #shared_lc>,
      %b_desc: !tt.tensordesc<64x64xf16, #shared_lc>) attributes {noinline = false} {
    %true = arith.constant true
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %c4_i32 = arith.constant 4 : i32
    %cst = arith.constant dense<0.000000e+00> : tensor<128x64xf32, #blocked_lc>
    %a_in = tt.descriptor_load %a_desc[%c0_i32, %c0_i32] : !tt.tensordesc<128x64xf16, #shared_lc> -> tensor<128x64xf16, #blocked1_lc>
    %a = arith.negf %a_in : tensor<128x64xf16, #blocked1_lc>
    %a0 = ttg.local_alloc %a : (tensor<128x64xf16, #blocked1_lc>) -> !ttg.memdesc<128x64xf16, #shared_lc, #smem_lc>
    %bt = tt.descriptor_load %b_desc[%c0_i32, %c0_i32] : !tt.tensordesc<64x64xf16, #shared_lc> -> tensor<64x64xf16, #blocked1_lc>
    %bt_smem = ttg.local_alloc %bt : (tensor<64x64xf16, #blocked1_lc>) -> !ttg.memdesc<64x64xf16, #shared_lc, #smem_lc>
    %b_smem = ttg.memdesc_trans %bt_smem {order = array<i32: 1, 0>} : !ttg.memdesc<64x64xf16, #shared_lc, #smem_lc> -> !ttg.memdesc<64x64xf16, #shared_lct, #smem_lc>
    %acc_layout = ttg.convert_layout %cst : tensor<128x64xf32, #blocked_lc> -> tensor<128x64xf32, #blocked3_lc>
    %acc_tmem, %token = ttng.tmem_alloc %acc_layout : (tensor<128x64xf32, #blocked3_lc>) -> (!ttg.memdesc<128x64xf32, #tmem_lc, #ttng.tensor_memory, mutable>, !ttg.async.token)
    %r = scf.for %i = %c0_i32 to %c4_i32 step %c1_i32 iter_args(%a_cur = %a0) -> (!ttg.memdesc<128x64xf16, #shared_lc, #smem_lc>) : i32 {
      %t = ttng.tc_gen5_mma %a_cur, %b_smem, %acc_tmem[%token], %true, %true {two_ctas} : !ttg.memdesc<128x64xf16, #shared_lc, #smem_lc>, !ttg.memdesc<64x64xf16, #shared_lct, #smem_lc>, !ttg.memdesc<128x64xf32, #tmem_lc, #ttng.tensor_memory, mutable>
      scf.yield %a_cur : !ttg.memdesc<128x64xf16, #shared_lc, #smem_lc>
    }
    tt.return
  }

  tt.func public @matmul_2cta_loop_carried_tma_a(
      %a_desc: !tt.tensordesc<128x64xf16, #shared_lc>,
      %b_desc: !tt.tensordesc<64x64xf16, #shared_lc>) attributes {noinline = false} {
    %true = arith.constant true
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %c4_i32 = arith.constant 4 : i32
    %cst = arith.constant dense<0.000000e+00> : tensor<128x64xf32, #blocked_lc>
    %a = tt.descriptor_load %a_desc[%c0_i32, %c0_i32] : !tt.tensordesc<128x64xf16, #shared_lc> -> tensor<128x64xf16, #blocked1_lc>
    %a0 = ttg.local_alloc %a : (tensor<128x64xf16, #blocked1_lc>) -> !ttg.memdesc<128x64xf16, #shared_lc, #smem_lc>
    %bt = tt.descriptor_load %b_desc[%c0_i32, %c0_i32] : !tt.tensordesc<64x64xf16, #shared_lc> -> tensor<64x64xf16, #blocked1_lc>
    %bt_smem = ttg.local_alloc %bt : (tensor<64x64xf16, #blocked1_lc>) -> !ttg.memdesc<64x64xf16, #shared_lc, #smem_lc>
    %b_smem = ttg.memdesc_trans %bt_smem {order = array<i32: 1, 0>} : !ttg.memdesc<64x64xf16, #shared_lc, #smem_lc> -> !ttg.memdesc<64x64xf16, #shared_lct, #smem_lc>
    %acc_layout = ttg.convert_layout %cst : tensor<128x64xf32, #blocked_lc> -> tensor<128x64xf32, #blocked3_lc>
    %acc_tmem, %token = ttng.tmem_alloc %acc_layout : (tensor<128x64xf32, #blocked3_lc>) -> (!ttg.memdesc<128x64xf32, #tmem_lc, #ttng.tensor_memory, mutable>, !ttg.async.token)
    %r = scf.for %i = %c0_i32 to %c4_i32 step %c1_i32 iter_args(%a_cur = %a0) -> (!ttg.memdesc<128x64xf16, #shared_lc, #smem_lc>) : i32 {
      %t = ttng.tc_gen5_mma %a_cur, %b_smem, %acc_tmem[%token], %true, %true {two_ctas} : !ttg.memdesc<128x64xf16, #shared_lc, #smem_lc>, !ttg.memdesc<64x64xf16, #shared_lct, #smem_lc>, !ttg.memdesc<128x64xf32, #tmem_lc, #ttng.tensor_memory, mutable>
      scf.yield %a_cur : !ttg.memdesc<128x64xf16, #shared_lc, #smem_lc>
    }
    tt.return
  }

  // A sourceless alloc carried into the loop and written there by local_store.
  tt.func public @matmul_2cta_loop_carried_store_target_a(
      %a_desc: !tt.tensordesc<128x64xf16, #shared_lc>,
      %b_desc: !tt.tensordesc<64x64xf16, #shared_lc>) attributes {noinline = false} {
    %true = arith.constant true
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %c4_i32 = arith.constant 4 : i32
    %cst = arith.constant dense<0.000000e+00> : tensor<128x64xf32, #blocked_lc>
    %a0 = ttg.local_alloc : () -> !ttg.memdesc<128x64xf16, #shared_lc, #smem_lc, mutable>
    %bt = tt.descriptor_load %b_desc[%c0_i32, %c0_i32] : !tt.tensordesc<64x64xf16, #shared_lc> -> tensor<64x64xf16, #blocked1_lc>
    %bt_smem = ttg.local_alloc %bt : (tensor<64x64xf16, #blocked1_lc>) -> !ttg.memdesc<64x64xf16, #shared_lc, #smem_lc>
    %b_smem = ttg.memdesc_trans %bt_smem {order = array<i32: 1, 0>} : !ttg.memdesc<64x64xf16, #shared_lc, #smem_lc> -> !ttg.memdesc<64x64xf16, #shared_lct, #smem_lc>
    %acc_layout = ttg.convert_layout %cst : tensor<128x64xf32, #blocked_lc> -> tensor<128x64xf32, #blocked3_lc>
    %acc_tmem, %token = ttng.tmem_alloc %acc_layout : (tensor<128x64xf32, #blocked3_lc>) -> (!ttg.memdesc<128x64xf32, #tmem_lc, #ttng.tensor_memory, mutable>, !ttg.async.token)
    %r = scf.for %i = %c0_i32 to %c4_i32 step %c1_i32 iter_args(%a_cur = %a0) -> (!ttg.memdesc<128x64xf16, #shared_lc, #smem_lc, mutable>) : i32 {
      %a_in = tt.descriptor_load %a_desc[%c0_i32, %c0_i32] : !tt.tensordesc<128x64xf16, #shared_lc> -> tensor<128x64xf16, #blocked1_lc>
      %a = arith.negf %a_in : tensor<128x64xf16, #blocked1_lc>
      ttg.local_store %a, %a_cur : tensor<128x64xf16, #blocked1_lc> -> !ttg.memdesc<128x64xf16, #shared_lc, #smem_lc, mutable>
      %t = ttng.tc_gen5_mma %a_cur, %b_smem, %acc_tmem[%token], %true, %true {two_ctas} : !ttg.memdesc<128x64xf16, #shared_lc, #smem_lc, mutable>, !ttg.memdesc<64x64xf16, #shared_lct, #smem_lc>, !ttg.memdesc<128x64xf32, #tmem_lc, #ttng.tensor_memory, mutable>
      scf.yield %a_cur : !ttg.memdesc<128x64xf16, #shared_lc, #smem_lc, mutable>
    }
    tt.return
  }

  // An A reaching the MMA through an scf.while argument is not traced and
  // counts as register-written.
  tt.func public @matmul_2cta_while_arg_a(
      %a_desc: !tt.tensordesc<128x64xf16, #shared_lc>,
      %b_desc: !tt.tensordesc<64x64xf16, #shared_lc>, %n: i32) attributes {noinline = false} {
    %true = arith.constant true
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %cst = arith.constant dense<0.000000e+00> : tensor<128x64xf32, #blocked_lc>
    %a = tt.descriptor_load %a_desc[%c0_i32, %c0_i32] : !tt.tensordesc<128x64xf16, #shared_lc> -> tensor<128x64xf16, #blocked1_lc>
    %a0 = ttg.local_alloc %a : (tensor<128x64xf16, #blocked1_lc>) -> !ttg.memdesc<128x64xf16, #shared_lc, #smem_lc>
    %bt = tt.descriptor_load %b_desc[%c0_i32, %c0_i32] : !tt.tensordesc<64x64xf16, #shared_lc> -> tensor<64x64xf16, #blocked1_lc>
    %bt_smem = ttg.local_alloc %bt : (tensor<64x64xf16, #blocked1_lc>) -> !ttg.memdesc<64x64xf16, #shared_lc, #smem_lc>
    %b_smem = ttg.memdesc_trans %bt_smem {order = array<i32: 1, 0>} : !ttg.memdesc<64x64xf16, #shared_lc, #smem_lc> -> !ttg.memdesc<64x64xf16, #shared_lct, #smem_lc>
    %acc_layout = ttg.convert_layout %cst : tensor<128x64xf32, #blocked_lc> -> tensor<128x64xf32, #blocked3_lc>
    %acc_tmem, %token = ttng.tmem_alloc %acc_layout : (tensor<128x64xf32, #blocked3_lc>) -> (!ttg.memdesc<128x64xf32, #tmem_lc, #ttng.tensor_memory, mutable>, !ttg.async.token)
    %w:2 = scf.while (%i = %c0_i32, %a_cur = %a0) : (i32, !ttg.memdesc<128x64xf16, #shared_lc, #smem_lc>) -> (i32, !ttg.memdesc<128x64xf16, #shared_lc, #smem_lc>) {
      %c = arith.cmpi slt, %i, %n : i32
      scf.condition(%c) %i, %a_cur : i32, !ttg.memdesc<128x64xf16, #shared_lc, #smem_lc>
    } do {
    ^bb0(%j: i32, %a_body: !ttg.memdesc<128x64xf16, #shared_lc, #smem_lc>):
      %t = ttng.tc_gen5_mma %a_body, %b_smem, %acc_tmem[%token], %true, %true {two_ctas} : !ttg.memdesc<128x64xf16, #shared_lc, #smem_lc>, !ttg.memdesc<64x64xf16, #shared_lct, #smem_lc>, !ttg.memdesc<128x64xf32, #tmem_lc, #ttng.tensor_memory, mutable>
      %j1 = arith.addi %j, %c1_i32 : i32
      scf.yield %j1, %a_body : i32, !ttg.memdesc<128x64xf16, #shared_lc, #smem_lc>
    }
    tt.return
  }
}
// -----

// Scaled (MXFP8) 2-CTA MMA. The B *operand* descriptor is halved exactly like
// the plain case, but the B-*scale* descriptor must keep its full width:
// tcgen05.mma.cta_group::2.block_scale addresses each CTA's N-half out of the
// full scale, so halving it silently produces wrong results.

// CHECK-LABEL: @matmul_2cta_scaled_transform_loads
// PERCTA-LABEL: @matmul_2cta_scaled_transform_loads
// A operand descriptor is untouched.
// CHECK: tt.make_tensor_descriptor %{{.*}} : !tt.ptr<i8>, !tt.tensordesc<128x64xi8>
// B operand descriptor is cloned at half width: 64x128 -> 64x64.
// CHECK: tt.make_tensor_descriptor %{{.*}} : !tt.ptr<i8>, !tt.tensordesc<64x64xi8>
// Both scale descriptors keep their full 128x2 shape -- never halved.
// CHECK: tt.make_tensor_descriptor %{{.*}} : !tt.ptr<i8>, !tt.tensordesc<128x2xi8>
// CHECK: tt.make_tensor_descriptor %{{.*}} : !tt.ptr<i8>, !tt.tensordesc<128x2xi8>
// CHECK-NOT: !tt.tensordesc<64x2xi8>
// CTA-based offset for the halved B.
// CHECK: nvg.cluster_id
// CHECK: arith.remsi
// Only the B operand load is marked as split; scale loads are cooperative-only.
// CHECK: tt.descriptor_load %{{.*}} {two_cta_b, two_cta_load} : !tt.tensordesc<64x64xi8>
// CHECK: tt.descriptor_load %{{.*}} {two_cta_load} : !tt.tensordesc<128x2xi8>
// CHECK: ttng.tc_gen5_mma_scaled
// CHECK-SAME: two_ctas
// With cooperative loads disabled the B split still happens; only the
// cooperative marking is dropped.
// PERCTA: tt.make_tensor_descriptor %{{.*}} : !tt.ptr<i8>, !tt.tensordesc<64x64xi8>
// PERCTA: tt.descriptor_load %{{.*}} {two_cta_b} : !tt.tensordesc<64x64xi8>
// PERCTA-NOT: two_cta_load

#blocked1 = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked3 = #ttg.blocked<{sizePerThread = [1, 128], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [0, 1]}>
#scale_ll = #ttg.linear<{register = [[0, 1], [32, 0], [64, 0]], lane = [[1, 0], [2, 0], [4, 0], [8, 0], [16, 0]], warp = [[0, 0], [0, 0]], block = []}>
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 64, transposed = false, elementBitWidth = 8}>
#smem = #ttg.shared_memory
#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 128, colStride = 1, twoCTAs = true>
#tmem_scales = #ttng.tensor_memory_scales_encoding<>

module attributes {"ttg.cluster-dim-x" = 2 : i32, "ttg.cluster-dim-y" = 1 : i32, "ttg.cluster-dim-z" = 1 : i32, "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @matmul_2cta_scaled_transform_loads(
      %a_ptr: !tt.ptr<i8>,
      %b_ptr: !tt.ptr<i8>,
      %sa_ptr: !tt.ptr<i8>,
      %sb_ptr: !tt.ptr<i8>,
      %M: i32 {tt.divisibility = 16 : i32},
      %N: i32 {tt.divisibility = 16 : i32},
      %K: i32 {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %true = arith.constant true
    %c128_i32 = arith.constant 128 : i32
    %c64_i32 = arith.constant 64 : i32
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %cN_i64 = arith.extsi %N : i32 to i64
    %c1_i64 = arith.constant 1 : i64
    %cst = arith.constant dense<0.000000e+00> : tensor<128x128xf32, #blocked3>

    %pid = tt.get_program_id x : i32
    %offs_am = arith.muli %pid, %c128_i32 : i32
    %offs_bn = arith.muli %pid, %c128_i32 : i32

    %a_desc = tt.make_tensor_descriptor %a_ptr, [%M, %K], [%cN_i64, %c1_i64] : !tt.ptr<i8>, !tt.tensordesc<128x64xi8>
    %b_desc = tt.make_tensor_descriptor %b_ptr, [%K, %N], [%cN_i64, %c1_i64] : !tt.ptr<i8>, !tt.tensordesc<64x128xi8>
    %sa_desc = tt.make_tensor_descriptor %sa_ptr, [%M, %K], [%cN_i64, %c1_i64] : !tt.ptr<i8>, !tt.tensordesc<128x2xi8>
    %sb_desc = tt.make_tensor_descriptor %sb_ptr, [%N, %K], [%cN_i64, %c1_i64] : !tt.ptr<i8>, !tt.tensordesc<128x2xi8>

    %accumulator = scf.for %k = %c0_i32 to %c1_i32 step %c1_i32 iter_args(%acc = %cst) -> (tensor<128x128xf32, #blocked3>) : i32 {
      %offs_k = arith.muli %k, %c64_i32 : i32

      %a = tt.descriptor_load %a_desc[%offs_am, %offs_k] : !tt.tensordesc<128x64xi8> -> tensor<128x64xi8, #blocked1>
      %a_smem = ttg.local_alloc %a : (tensor<128x64xi8, #blocked1>) -> !ttg.memdesc<128x64xi8, #shared, #smem>

      %b = tt.descriptor_load %b_desc[%offs_k, %offs_bn] : !tt.tensordesc<64x128xi8> -> tensor<64x128xi8, #blocked1>
      %b_smem = ttg.local_alloc %b : (tensor<64x128xi8, #blocked1>) -> !ttg.memdesc<64x128xi8, #shared, #smem>

      %sa = tt.descriptor_load %sa_desc[%offs_am, %c0_i32] : !tt.tensordesc<128x2xi8> -> tensor<128x2xi8, #scale_ll>
      %sb = tt.descriptor_load %sb_desc[%offs_bn, %c0_i32] : !tt.tensordesc<128x2xi8> -> tensor<128x2xi8, #scale_ll>
      %sa_tmem = ttng.tmem_alloc %sa : (tensor<128x2xi8, #scale_ll>) -> !ttg.memdesc<128x2xi8, #tmem_scales, #ttng.tensor_memory>
      %sb_tmem = ttng.tmem_alloc %sb : (tensor<128x2xi8, #scale_ll>) -> !ttg.memdesc<128x2xi8, #tmem_scales, #ttng.tensor_memory>

      %acc_tmem, %token = ttng.tmem_alloc %acc : (tensor<128x128xf32, #blocked3>) -> (!ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>, !ttg.async.token)

      %mma_token = ttng.tc_gen5_mma_scaled %a_smem, %b_smem, %acc_tmem[%token], %sa_tmem, %sb_tmem, %true, %true lhs = e4m3 rhs = e4m3 {two_ctas} : !ttg.memdesc<128x64xi8, #shared, #smem>, !ttg.memdesc<64x128xi8, #shared, #smem>, !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>, !ttg.memdesc<128x2xi8, #tmem_scales, #ttng.tensor_memory>, !ttg.memdesc<128x2xi8, #tmem_scales, #ttng.tensor_memory>

      %result, %load_token = ttng.tmem_load %acc_tmem[%mma_token] : !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable> -> tensor<128x128xf32, #blocked3>

      scf.yield %result : tensor<128x128xf32, #blocked3>
    }

    tt.return
  }
}

// -----

// One B allocation shared by two 2-CTA MMAs is split once; the second MMA
// already sees the half-width B and must not be treated as unsplittable.
// CHECK-LABEL: @k
// CHECK: tt.descriptor_load {{.*}}two_cta_b{{.*}} -> tensor<64x64xbf16
// CHECK: %[[B:.*]] = ttg.local_alloc {{.*}} -> !ttg.memdesc<64x64xbf16
// CHECK: ttng.tc_gen5_mma %{{.*}}, %[[B]],
// CHECK: ttng.tc_gen5_mma %{{.*}}, %[[B]],

#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [1, 32], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked2 = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#smem = #ttg.shared_memory
#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 128, colStride = 1, twoCTAs = true>
module attributes {"ttg.cluster-dim-x" = 2 : i32, "ttg.cluster-dim-y" = 1 : i32, "ttg.cluster-dim-z" = 1 : i32, "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32, "ttng.two-ctas" = true} {
  tt.func public @k(%a: !ttg.memdesc<128x64xbf16, #shared, #smem>, %bd: !tt.tensordesc<64x128xbf16>, %acc: !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>, %acc2: !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>, %i: i32, %j: i32) {
    %true = arith.constant true
    %b = tt.descriptor_load %bd[%i, %j] : !tt.tensordesc<64x128xbf16> -> tensor<64x128xbf16, #blocked1>
    %s = ttg.local_alloc %b : (tensor<64x128xbf16, #blocked1>) -> !ttg.memdesc<64x128xbf16, #shared, #smem>
    ttng.tc_gen5_mma %a, %s, %acc, %true, %true {two_ctas} : !ttg.memdesc<128x64xbf16, #shared, #smem>, !ttg.memdesc<64x128xbf16, #shared, #smem>, !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
    ttng.tc_gen5_mma %a, %s, %acc2, %true, %true {two_ctas} : !ttg.memdesc<128x64xbf16, #shared, #smem>, !ttg.memdesc<64x128xbf16, #shared, #smem>, !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
    tt.return
  }
}
