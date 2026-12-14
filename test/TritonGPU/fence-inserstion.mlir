// RUN: triton-opt %s -split-input-file --triton-nvidia-gpu-fence-insertion | FileCheck %s

#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [2, 16], warpsPerCTA = [8, 1], order = [1, 0]}>
#blocked2 = #ttg.blocked<{sizePerThread = [8, 1], threadsPerWarp = [16, 2], warpsPerCTA = [1, 8], order = [0, 1]}>
#mma = #ttg.nvidia_mma<{versionMajor = 3, versionMinor = 0, warpsPerCTA = [8, 1], instrShape = [16, 64, 16]}>
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#shared1 = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = true, elementBitWidth = 16}>
#smem = #ttg.shared_memory
module attributes {"ttg.target" = "cuda:90", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: matmul_like_fence
  tt.func public @matmul_like_fence(%arg0: tensor<128x128xf16, #blocked>, %arg1: tensor<128x64xf16, #blocked2>) {
    %cst = arith.constant dense<0.000000e+00> : tensor<128x64xf32, #mma>
    %0 = ttg.local_alloc %arg0 : (tensor<128x128xf16, #blocked>) -> !ttg.memdesc<128x128xf16, #shared, #smem>
    %1 = ttg.local_alloc %arg1 : (tensor<128x64xf16, #blocked2>) -> !ttg.memdesc<128x64xf16, #shared1, #smem>
    // CHECK: ttng.fence_async_shared
    %2 = ttng.warp_group_dot %0, %1, %cst : !ttg.memdesc<128x128xf16, #shared, #smem> * !ttg.memdesc<128x64xf16, #shared1, #smem> -> tensor<128x64xf32, #mma>
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [2, 16], warpsPerCTA = [8, 1], order = [1, 0]}>
#blocked2 = #ttg.blocked<{sizePerThread = [8, 1], threadsPerWarp = [16, 2], warpsPerCTA = [1, 8], order = [0, 1]}>
#mma = #ttg.nvidia_mma<{versionMajor = 3, versionMinor = 0, warpsPerCTA = [8, 1], instrShape = [16, 64, 16]}>
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#shared1 = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = true, elementBitWidth = 16}>
#smem = #ttg.shared_memory
module attributes {"ttg.target" = "cuda:90", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: matmul_like_fence_local_store
  tt.func public @matmul_like_fence_local_store(%arg0: tensor<128x128xf16, #blocked>, %arg1: tensor<128x64xf16, #blocked2>) {
    %cst = arith.constant dense<0.000000e+00> : tensor<128x64xf32, #mma>
    %0 = ttg.local_alloc : () -> !ttg.memdesc<128x128xf16, #shared, #smem, mutable>
    %1 = ttg.local_alloc : () -> !ttg.memdesc<128x64xf16, #shared1, #smem, mutable>
    ttg.local_store %arg0, %0 : tensor<128x128xf16, #blocked> -> !ttg.memdesc<128x128xf16, #shared, #smem, mutable>
    // CHECK: ttng.fence_async_shared
    %2 = ttng.warp_group_dot %0, %1, %cst : !ttg.memdesc<128x128xf16, #shared, #smem, mutable> * !ttg.memdesc<128x64xf16, #shared1, #smem, mutable> -> tensor<128x64xf32, #mma>
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [2, 16], warpsPerCTA = [8, 1], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 32], threadsPerWarp = [32, 1], warpsPerCTA = [4, 2], order = [0, 1]}>
#blocked2 = #ttg.blocked<{sizePerThread = [8, 1], threadsPerWarp = [16, 2], warpsPerCTA = [1, 8], order = [0, 1]}>
#mma = #ttg.nvidia_mma<{versionMajor = 3, versionMinor = 0, warpsPerCTA = [8, 1], instrShape = [16, 64, 16]}>
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#shared1 = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = true, elementBitWidth = 16}>
#smem = #ttg.shared_memory
#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 64, colStride = 1>
module attributes {"ttg.target" = "cuda:100", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: matmul_like_fence_mma_v5
  tt.func public @matmul_like_fence_mma_v5(%arg0: tensor<128x128xf16, #blocked>, %arg1: tensor<128x64xf16, #blocked2>) {
    %true = arith.constant true
    %cst = arith.constant dense<0.000000e+00> : tensor<128x64xf32, #blocked1>
    %0 = ttg.local_alloc %arg0 : (tensor<128x128xf16, #blocked>) -> !ttg.memdesc<128x128xf16, #shared, #smem>
    %1 = ttg.local_alloc %arg1 : (tensor<128x64xf16, #blocked2>) -> !ttg.memdesc<128x64xf16, #shared1, #smem>
    %acc_tm = ttng.tmem_alloc %cst : (tensor<128x64xf32, #blocked1>) -> !ttg.memdesc<128x64xf32, #tmem, #ttng.tensor_memory>
    // CHECK: ttng.fence_async_shared
    ttng.tc_gen5_mma %0, %1, %acc_tm, %true, %true : !ttg.memdesc<128x128xf16, #shared, #ttg.shared_memory>, !ttg.memdesc<128x64xf16, #shared1, #ttg.shared_memory>, !ttg.memdesc<128x64xf32, #tmem, #ttng.tensor_memory>
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [2, 16], warpsPerCTA = [8, 1], order = [1, 0]}>
#blocked2 = #ttg.blocked<{sizePerThread = [8, 1], threadsPerWarp = [16, 2], warpsPerCTA = [1, 8], order = [0, 1]}>
#mma = #ttg.nvidia_mma<{versionMajor = 3, versionMinor = 0, warpsPerCTA = [8, 1], instrShape = [16, 64, 16]}>
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#shared1 = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = true, elementBitWidth = 16}>
#smem = #ttg.shared_memory
module attributes {"ttg.target" = "cuda:90", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: fence_outside_loop
  tt.func public @fence_outside_loop(%arg0: tensor<128x128xf16, #blocked>, %arg1: tensor<128x64xf16, #blocked>) {
    %cst = arith.constant dense<0.000000e+00> : tensor<128x64xf32, #mma>
    %c64_i32 = arith.constant 64 : i32
    %c0_i32 = arith.constant 0 : i32
    %c32_i32 = arith.constant 32 : i32
    %0 = ttg.local_alloc %arg0 : (tensor<128x128xf16, #blocked>) -> !ttg.memdesc<128x128xf16, #shared, #smem>
    %1 = ttg.local_alloc %arg1 : (tensor<128x64xf16, #blocked>) -> !ttg.memdesc<128x64xf16, #shared1, #smem>
    // CHECK: ttng.fence_async_shared
    // CHECK: scf.for
    // CHECK-NOT: ttng.fence_async_shared
    // CHECK:   ttng.warp_group_dot
    scf.for %iv0 = %c0_i32 to %c64_i32 step %c32_i32 : i32 {
      scf.for %iv1 = %c0_i32 to %c64_i32 step %c32_i32 : i32 {
        %2 = ttng.warp_group_dot %0, %1, %cst : !ttg.memdesc<128x128xf16, #shared, #smem> * !ttg.memdesc<128x64xf16, #shared1, #smem> -> tensor<128x64xf32, #mma>
      }
    }
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [2, 16], warpsPerCTA = [8, 1], order = [1, 0]}>
#blocked2 = #ttg.blocked<{sizePerThread = [8, 1], threadsPerWarp = [16, 2], warpsPerCTA = [1, 8], order = [0, 1]}>
#mma = #ttg.nvidia_mma<{versionMajor = 3, versionMinor = 0, warpsPerCTA = [8, 1], instrShape = [16, 64, 16]}>
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#shared1 = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = true, elementBitWidth = 16}>
#smem = #ttg.shared_memory
module attributes {"ttg.target" = "cuda:90", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: fence_store_in_loop
  tt.func public @fence_store_in_loop(%arg0: tensor<128x128xf16, #blocked>, %arg1: tensor<128x64xf16, #blocked>) {
    %cst = arith.constant dense<0.000000e+00> : tensor<128x64xf32, #mma>
    %c64_i32 = arith.constant 64 : i32
    %c0_i32 = arith.constant 0 : i32
    %c32_i32 = arith.constant 32 : i32
    %0 = ttg.local_alloc %arg0 : (tensor<128x128xf16, #blocked>) -> !ttg.memdesc<128x128xf16, #shared, #smem, mutable>
    %1 = ttg.local_alloc %arg1 : (tensor<128x64xf16, #blocked>) -> !ttg.memdesc<128x64xf16, #shared1, #smem>
    // CHECK-NOT: ttng.fence_async_shared
    // CHECK: scf.for
    // CHECK: ttng.fence_async_shared
    // CHECK: ttng.warp_group_dot
    scf.for %iv0 = %c0_i32 to %c64_i32 step %c32_i32 : i32 {
      scf.for %iv1 = %c0_i32 to %c64_i32 step %c32_i32 : i32 {
        ttg.local_store %arg0, %0 : tensor<128x128xf16, #blocked> -> !ttg.memdesc<128x128xf16, #shared, #smem, mutable>
        %2 = ttng.warp_group_dot %0, %1, %cst : !ttg.memdesc<128x128xf16, #shared, #smem, mutable> * !ttg.memdesc<128x64xf16, #shared1, #smem> -> tensor<128x64xf32, #mma>
      }
    }
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [2, 16], warpsPerCTA = [8, 1], order = [1, 0]}>
#blocked2 = #ttg.blocked<{sizePerThread = [8, 1], threadsPerWarp = [16, 2], warpsPerCTA = [1, 8], order = [0, 1]}>
#mma = #ttg.nvidia_mma<{versionMajor = 3, versionMinor = 0, warpsPerCTA = [8, 1], instrShape = [16, 64, 16]}>
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#shared1 = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = true, elementBitWidth = 16}>
#smem = #ttg.shared_memory
module attributes {"ttg.target" = "cuda:90", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: reg_argument
  tt.func public @reg_argument(%arg0: tensor<128x128xbf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>>, %arg1: tensor<128x64xf16, #blocked>) {
    // CHECK-NOT: ttng.fence_async_shared
    // CHECK: ttng.warp_group_dot
    %cst = arith.constant dense<0.000000e+00> : tensor<128x64xf32, #mma>
    %1 = ttg.local_alloc : () -> !ttg.memdesc<128x64xf16, #shared1, #smem, mutable>
    %2 = ttng.warp_group_dot %arg0, %1, %cst : tensor<128x128xbf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>> * !ttg.memdesc<128x64xf16, #shared1, #smem, mutable> -> tensor<128x64xf32, #mma>
    tt.return
  }
}

// -----

#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#smem = #ttg.shared_memory
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [0, 1]}>
#tmem = #ttng.tensor_memory_encoding<blockM = 64, blockN = 64, colStride = 1>

module attributes {ttg.target = "cuda:100", "ttg.num-warps" = 4 : i32} {

// CHECK-LABEL: @mma_inside_warp_specialize
tt.func @mma_inside_warp_specialize(%src: tensor<64x64xf16, #blocked>) {
  %A = ttg.local_alloc %src : (tensor<64x64xf16, #blocked>) -> !ttg.memdesc<64x64xf16, #shared, #smem>
  %B = ttg.local_alloc : () -> !ttg.memdesc<64x64xf16, #shared, #smem, mutable>
  %D = ttng.tmem_alloc : () -> !ttg.memdesc<64x64xf32, #tmem, #ttng.tensor_memory, mutable>

  ttg.warp_specialize(%A, %B, %D)
  default {
    ttg.warp_yield
  }
  // CHECK: partition0
  partition0(%lhs: !ttg.memdesc<64x64xf16, #shared, #smem>, %rhs: !ttg.memdesc<64x64xf16, #shared, #smem, mutable>, %acc: !ttg.memdesc<64x64xf32, #tmem, #ttng.tensor_memory, mutable>) num_warps(4) {
    %true = arith.constant true
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %c32_i32 = arith.constant 32 : i32
    // CHECK: ttng.fence_async_shared
    // CHECK-NEXT: scf.for
    scf.for %i = %c0_i32 to %c32_i32 step %c1_i32 : i32 {
      // CHECK-NEXT: ttng.tc_gen5_mma
      ttng.tc_gen5_mma %lhs, %rhs, %acc, %true, %true : !ttg.memdesc<64x64xf16, #shared, #smem>, !ttg.memdesc<64x64xf16, #shared, #smem, mutable>, !ttg.memdesc<64x64xf32, #tmem, #ttng.tensor_memory, mutable>
      // CHECK-NEXT: ttng.tc_gen5_mma
      ttng.tc_gen5_mma %lhs, %rhs, %acc, %true, %true : !ttg.memdesc<64x64xf16, #shared, #smem>, !ttg.memdesc<64x64xf16, #shared, #smem, mutable>, !ttg.memdesc<64x64xf32, #tmem, #ttng.tensor_memory, mutable>
    }
    ttg.warp_return
  }
  // CHECK: partition1
  partition1(%lhs: !ttg.memdesc<64x64xf16, #shared, #smem>, %rhs: !ttg.memdesc<64x64xf16, #shared, #smem, mutable>, %acc: !ttg.memdesc<64x64xf32, #tmem, #ttng.tensor_memory, mutable>) num_warps(4) {
    // CHECK-NOT: ttng.fence_async_shared
    %true = arith.constant true
    // CHECK: ttng.tc_gen5_mma
    ttng.tc_gen5_mma %rhs, %rhs, %acc, %true, %true : !ttg.memdesc<64x64xf16, #shared, #smem, mutable>, !ttg.memdesc<64x64xf16, #shared, #smem, mutable>, !ttg.memdesc<64x64xf32, #tmem, #ttng.tensor_memory, mutable>
    ttg.warp_return
  } : (!ttg.memdesc<64x64xf16, #shared, #smem>, !ttg.memdesc<64x64xf16, #shared, #smem, mutable>, !ttg.memdesc<64x64xf32, #tmem, #ttng.tensor_memory, mutable>) -> ()
  tt.return
}

}

// -----

#linear = #ttg.linear<{register = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16]], lane = [[1, 0], [2, 0], [4, 0], [8, 0], [16, 0]], warp = [[32, 0], [64, 0]], block = []}>
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 64, transposed = false, elementBitWidth = 16}>
#smem = #ttg.shared_memory
module attributes {"ttg.target" = "cuda:100", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // One fence covers TMA stores and reductions until the next generic write.
  // CHECK-LABEL: no_duplicate_fence_tma_store
  tt.func public @no_duplicate_fence_tma_store(
      %desc: !tt.tensordesc<128x32xf16, #shared>,
      %data: tensor<128x32xf16, #linear>,
      %smem: !ttg.memdesc<128x32xf16, #shared, #smem, mutable>,
      %offs_am: i32, %offs_bn: i32) {
    %c32_i32 = arith.constant 32 : i32
    ttg.local_store %data, %smem : tensor<128x32xf16, #linear> -> !ttg.memdesc<128x32xf16, #shared, #smem, mutable>
    ttng.fence_async_shared {bCluster = false}
    %offs_bn_1 = arith.addi %offs_bn, %c32_i32 : i32
    %offs_bn_2 = arith.addi %offs_bn_1, %c32_i32 : i32
    // CHECK: ttng.fence_async_shared
    // CHECK: arith.addi
    // CHECK-NOT: ttng.fence_async_shared
    // CHECK: ttng.async_tma_copy_local_to_global
    ttng.async_tma_copy_local_to_global %desc[%offs_am, %offs_bn_1] %smem : !tt.tensordesc<128x32xf16, #shared>, !ttg.memdesc<128x32xf16, #shared, #smem, mutable>
    // CHECK-NEXT: ttng.async_tma_reduce
    ttng.async_tma_reduce add, %desc[%offs_am, %offs_bn_2] %smem : !tt.tensordesc<128x32xf16, #shared>, !ttg.memdesc<128x32xf16, #shared, #smem, mutable>
    // CHECK-NEXT: ttng.async_tma_copy_local_to_global
    ttng.async_tma_copy_local_to_global %desc[%offs_am, %offs_bn] %smem : !tt.tensordesc<128x32xf16, #shared>, !ttg.memdesc<128x32xf16, #shared, #smem, mutable>
    ttng.async_tma_store_wait {pendings = 0 : i32}
    // CHECK: ttg.local_store
    ttg.local_store %data, %smem : tensor<128x32xf16, #linear> -> !ttg.memdesc<128x32xf16, #shared, #smem, mutable>
    // CHECK-NEXT: ttng.fence_async_shared
    // CHECK-NEXT: ttng.async_tma_copy_local_to_global
    ttng.async_tma_copy_local_to_global %desc[%offs_am, %offs_bn] %smem : !tt.tensordesc<128x32xf16, #shared>, !ttg.memdesc<128x32xf16, #shared, #smem, mutable>
    tt.return
  }
}

// -----

#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#bar = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [0, 1]}>
#tmem = #ttng.tensor_memory_encoding<blockM = 64, blockN = 64, colStride = 1>

module attributes {ttg.target = "cuda:100", "ttg.num-warps" = 4 : i32} {

// The producer partition fences its generic-proxy write before the mbarrier
// arrive that publishes it, so the consumer partition needs no fence.
// CHECK-LABEL: @ws_producer_fenced_before_arrive
tt.func @ws_producer_fenced_before_arrive() {
  %A = ttg.local_alloc : () -> !ttg.memdesc<64x64xf16, #shared, #smem, mutable>
  %D = ttng.tmem_alloc : () -> !ttg.memdesc<64x64xf32, #tmem, #ttng.tensor_memory, mutable>
  %full = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #bar, #smem, mutable>
  ttng.init_barrier %full, 1 : !ttg.memdesc<1xi64, #bar, #smem, mutable>
  ttg.warp_specialize(%A, %D, %full)
  default {
    ttg.warp_yield
  }
  // CHECK: partition0
  partition0(%a: !ttg.memdesc<64x64xf16, #shared, #smem, mutable>, %acc: !ttg.memdesc<64x64xf32, #tmem, #ttng.tensor_memory, mutable>, %bar: !ttg.memdesc<1xi64, #bar, #smem, mutable>) num_warps(4) {
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %c32_i32 = arith.constant 32 : i32
    %x = arith.constant dense<1.000000e+00> : tensor<64x64xf16, #blocked>
    // CHECK: ttg.local_store
    // CHECK-NEXT: ttng.fence_async_shared
    // CHECK-NEXT: ttng.arrive_barrier
    scf.for %i = %c0_i32 to %c32_i32 step %c1_i32 : i32 {
      ttg.local_store %x, %a : tensor<64x64xf16, #blocked> -> !ttg.memdesc<64x64xf16, #shared, #smem, mutable>
      ttng.fence_async_shared {bCluster = false}
      ttng.arrive_barrier %bar, 1 : !ttg.memdesc<1xi64, #bar, #smem, mutable>
    }
    ttg.warp_return
  }
  // CHECK: partition1
  partition1(%a: !ttg.memdesc<64x64xf16, #shared, #smem, mutable>, %acc: !ttg.memdesc<64x64xf32, #tmem, #ttng.tensor_memory, mutable>, %bar: !ttg.memdesc<1xi64, #bar, #smem, mutable>) num_warps(4) {
    %true = arith.constant true
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %c32_i32 = arith.constant 32 : i32
    // CHECK-NOT: ttng.fence_async_shared
    // CHECK: ttng.wait_barrier
    // CHECK-NEXT: ttng.tc_gen5_mma
    scf.for %i = %c0_i32 to %c32_i32 step %c1_i32 : i32 {
      ttng.wait_barrier %bar, %c0_i32 : !ttg.memdesc<1xi64, #bar, #smem, mutable>
      ttng.tc_gen5_mma %a, %a, %acc, %true, %true : !ttg.memdesc<64x64xf16, #shared, #smem, mutable>, !ttg.memdesc<64x64xf16, #shared, #smem, mutable>, !ttg.memdesc<64x64xf32, #tmem, #ttng.tensor_memory, mutable>
    }
    ttg.warp_return
  } : (!ttg.memdesc<64x64xf16, #shared, #smem, mutable>, !ttg.memdesc<64x64xf32, #tmem, #ttng.tensor_memory, mutable>, !ttg.memdesc<1xi64, #bar, #smem, mutable>) -> ()
  tt.return
}

}

// -----

#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#bar = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [0, 1]}>
#tmem = #ttng.tensor_memory_encoding<blockM = 64, blockN = 64, colStride = 1>

module attributes {ttg.target = "cuda:100", "ttg.num-warps" = 4 : i32} {

// The producer fences only after the arrive, so the consumer keeps its fence.
// CHECK-LABEL: @ws_producer_fenced_after_arrive
tt.func @ws_producer_fenced_after_arrive() {
  %A = ttg.local_alloc : () -> !ttg.memdesc<64x64xf16, #shared, #smem, mutable>
  %D = ttng.tmem_alloc : () -> !ttg.memdesc<64x64xf32, #tmem, #ttng.tensor_memory, mutable>
  %full = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #bar, #smem, mutable>
  ttng.init_barrier %full, 1 : !ttg.memdesc<1xi64, #bar, #smem, mutable>
  ttg.warp_specialize(%A, %D, %full)
  default {
    ttg.warp_yield
  }
  partition0(%a: !ttg.memdesc<64x64xf16, #shared, #smem, mutable>, %acc: !ttg.memdesc<64x64xf32, #tmem, #ttng.tensor_memory, mutable>, %bar: !ttg.memdesc<1xi64, #bar, #smem, mutable>) num_warps(4) {
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %c32_i32 = arith.constant 32 : i32
    %x = arith.constant dense<1.000000e+00> : tensor<64x64xf16, #blocked>
    scf.for %i = %c0_i32 to %c32_i32 step %c1_i32 : i32 {
      ttg.local_store %x, %a : tensor<64x64xf16, #blocked> -> !ttg.memdesc<64x64xf16, #shared, #smem, mutable>
      ttng.arrive_barrier %bar, 1 : !ttg.memdesc<1xi64, #bar, #smem, mutable>
      ttng.fence_async_shared {bCluster = false}
    }
    ttg.warp_return
  }
  // CHECK: partition1
  partition1(%a: !ttg.memdesc<64x64xf16, #shared, #smem, mutable>, %acc: !ttg.memdesc<64x64xf32, #tmem, #ttng.tensor_memory, mutable>, %bar: !ttg.memdesc<1xi64, #bar, #smem, mutable>) num_warps(4) {
    %true = arith.constant true
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %c32_i32 = arith.constant 32 : i32
    // CHECK: ttng.wait_barrier
    // CHECK-NEXT: ttng.fence_async_shared
    // CHECK-NEXT: ttng.tc_gen5_mma
    scf.for %i = %c0_i32 to %c32_i32 step %c1_i32 : i32 {
      ttng.wait_barrier %bar, %c0_i32 : !ttg.memdesc<1xi64, #bar, #smem, mutable>
      ttng.tc_gen5_mma %a, %a, %acc, %true, %true : !ttg.memdesc<64x64xf16, #shared, #smem, mutable>, !ttg.memdesc<64x64xf16, #shared, #smem, mutable>, !ttg.memdesc<64x64xf32, #tmem, #ttng.tensor_memory, mutable>
    }
    ttg.warp_return
  } : (!ttg.memdesc<64x64xf16, #shared, #smem, mutable>, !ttg.memdesc<64x64xf32, #tmem, #ttng.tensor_memory, mutable>, !ttg.memdesc<1xi64, #bar, #smem, mutable>) -> ()
  tt.return
}

}

// -----

#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#bar = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [0, 1]}>
#tmem = #ttng.tensor_memory_encoding<blockM = 64, blockN = 64, colStride = 1>

module attributes {ttg.target = "cuda:100", "ttg.num-warps" = 4 : i32} {

// One slice of the MMA's allocation is fenced but another is not, so the
// consumer keeps its fence.
// CHECK-LABEL: @ws_same_alloc_other_slice_unfenced
tt.func @ws_same_alloc_other_slice_unfenced() {
  %A = ttg.local_alloc : () -> !ttg.memdesc<2x64x64xf16, #shared, #smem, mutable>
  %D = ttng.tmem_alloc : () -> !ttg.memdesc<64x64xf32, #tmem, #ttng.tensor_memory, mutable>
  %full = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #bar, #smem, mutable>
  ttng.init_barrier %full, 1 : !ttg.memdesc<1xi64, #bar, #smem, mutable>
  ttg.warp_specialize(%A, %D, %full)
  default {
    ttg.warp_yield
  }
  partition0(%a: !ttg.memdesc<2x64x64xf16, #shared, #smem, mutable>, %acc: !ttg.memdesc<64x64xf32, #tmem, #ttng.tensor_memory, mutable>, %bar: !ttg.memdesc<1xi64, #bar, #smem, mutable>) num_warps(4) {
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %x = arith.constant dense<1.000000e+00> : tensor<64x64xf16, #blocked>
    %a0 = ttg.memdesc_index %a[%c0_i32] : !ttg.memdesc<2x64x64xf16, #shared, #smem, mutable> -> !ttg.memdesc<64x64xf16, #shared, #smem, mutable>
    ttg.local_store %x, %a0 : tensor<64x64xf16, #blocked> -> !ttg.memdesc<64x64xf16, #shared, #smem, mutable>
    ttng.fence_async_shared {bCluster = false}
    %a1 = ttg.memdesc_index %a[%c1_i32] : !ttg.memdesc<2x64x64xf16, #shared, #smem, mutable> -> !ttg.memdesc<64x64xf16, #shared, #smem, mutable>
    ttg.local_store %x, %a1 : tensor<64x64xf16, #blocked> -> !ttg.memdesc<64x64xf16, #shared, #smem, mutable>
    ttng.arrive_barrier %bar, 1 : !ttg.memdesc<1xi64, #bar, #smem, mutable>
    ttg.warp_return
  }
  // CHECK: partition1
  partition1(%a: !ttg.memdesc<2x64x64xf16, #shared, #smem, mutable>, %acc: !ttg.memdesc<64x64xf32, #tmem, #ttng.tensor_memory, mutable>, %bar: !ttg.memdesc<1xi64, #bar, #smem, mutable>) num_warps(4) {
    %true = arith.constant true
    %c0_i32 = arith.constant 0 : i32
    %a0 = ttg.memdesc_index %a[%c0_i32] : !ttg.memdesc<2x64x64xf16, #shared, #smem, mutable> -> !ttg.memdesc<64x64xf16, #shared, #smem, mutable>
    // CHECK: ttng.wait_barrier
    // CHECK-NEXT: ttng.fence_async_shared
    // CHECK-NEXT: ttng.tc_gen5_mma
    ttng.wait_barrier %bar, %c0_i32 : !ttg.memdesc<1xi64, #bar, #smem, mutable>
    ttng.tc_gen5_mma %a0, %a0, %acc, %true, %true : !ttg.memdesc<64x64xf16, #shared, #smem, mutable>, !ttg.memdesc<64x64xf16, #shared, #smem, mutable>, !ttg.memdesc<64x64xf32, #tmem, #ttng.tensor_memory, mutable>
    ttg.warp_return
  } : (!ttg.memdesc<2x64x64xf16, #shared, #smem, mutable>, !ttg.memdesc<64x64xf32, #tmem, #ttng.tensor_memory, mutable>, !ttg.memdesc<1xi64, #bar, #smem, mutable>) -> ()
  tt.return
}

}

// -----

#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#bar = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [0, 1]}>
#tmem = #ttng.tensor_memory_encoding<blockM = 64, blockN = 64, colStride = 1>

module attributes {ttg.target = "cuda:100", "ttg.num-warps" = 4 : i32} {

// The unfenced write goes to an allocation no async-proxy op reads, so it
// does not keep the consumer's fence.
// CHECK-LABEL: @ws_unfenced_write_to_generic_only_alloc
tt.func @ws_unfenced_write_to_generic_only_alloc() {
  %A = ttg.local_alloc : () -> !ttg.memdesc<64x64xf16, #shared, #smem, mutable>
  %S = ttg.local_alloc : () -> !ttg.memdesc<64x64xf16, #shared, #smem, mutable>
  %D = ttng.tmem_alloc : () -> !ttg.memdesc<64x64xf32, #tmem, #ttng.tensor_memory, mutable>
  %full = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #bar, #smem, mutable>
  ttng.init_barrier %full, 1 : !ttg.memdesc<1xi64, #bar, #smem, mutable>
  ttg.warp_specialize(%A, %S, %D, %full)
  default {
    ttg.warp_yield
  }
  partition0(%a: !ttg.memdesc<64x64xf16, #shared, #smem, mutable>, %s: !ttg.memdesc<64x64xf16, #shared, #smem, mutable>, %acc: !ttg.memdesc<64x64xf32, #tmem, #ttng.tensor_memory, mutable>, %bar: !ttg.memdesc<1xi64, #bar, #smem, mutable>) num_warps(4) {
    %x = arith.constant dense<1.000000e+00> : tensor<64x64xf16, #blocked>
    ttg.local_store %x, %a : tensor<64x64xf16, #blocked> -> !ttg.memdesc<64x64xf16, #shared, #smem, mutable>
    ttng.fence_async_shared {bCluster = false}
    ttng.arrive_barrier %bar, 1 : !ttg.memdesc<1xi64, #bar, #smem, mutable>
    ttg.local_store %x, %s : tensor<64x64xf16, #blocked> -> !ttg.memdesc<64x64xf16, #shared, #smem, mutable>
    %y = ttg.local_load %s : !ttg.memdesc<64x64xf16, #shared, #smem, mutable> -> tensor<64x64xf16, #blocked>
    ttg.warp_return
  }
  // CHECK: partition1
  partition1(%a: !ttg.memdesc<64x64xf16, #shared, #smem, mutable>, %s: !ttg.memdesc<64x64xf16, #shared, #smem, mutable>, %acc: !ttg.memdesc<64x64xf32, #tmem, #ttng.tensor_memory, mutable>, %bar: !ttg.memdesc<1xi64, #bar, #smem, mutable>) num_warps(4) {
    %true = arith.constant true
    %c0_i32 = arith.constant 0 : i32
    // CHECK-NOT: ttng.fence_async_shared
    // CHECK: ttng.wait_barrier
    // CHECK-NEXT: ttng.tc_gen5_mma
    ttng.wait_barrier %bar, %c0_i32 : !ttg.memdesc<1xi64, #bar, #smem, mutable>
    ttng.tc_gen5_mma %a, %a, %acc, %true, %true : !ttg.memdesc<64x64xf16, #shared, #smem, mutable>, !ttg.memdesc<64x64xf16, #shared, #smem, mutable>, !ttg.memdesc<64x64xf32, #tmem, #ttng.tensor_memory, mutable>
    ttg.warp_return
  } : (!ttg.memdesc<64x64xf16, #shared, #smem, mutable>, !ttg.memdesc<64x64xf16, #shared, #smem, mutable>, !ttg.memdesc<64x64xf32, #tmem, #ttng.tensor_memory, mutable>, !ttg.memdesc<1xi64, #bar, #smem, mutable>) -> ()
  tt.return
}

}

// -----

#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#bar = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [0, 1]}>

module attributes {ttg.target = "cuda:100", "ttg.num-warps" = 4 : i32} {

// TMA store and TMA reduce in the consumer partition read a buffer the
// producer fenced before its arrive, so neither gets a fence.
// CHECK-LABEL: @ws_producer_fenced_tma_store_reduce
tt.func @ws_producer_fenced_tma_store_reduce(%desc: !tt.tensordesc<64x64xf16, #shared>) {
  %A = ttg.local_alloc : () -> !ttg.memdesc<64x64xf16, #shared, #smem, mutable>
  %full = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #bar, #smem, mutable>
  ttng.init_barrier %full, 1 : !ttg.memdesc<1xi64, #bar, #smem, mutable>
  ttg.warp_specialize(%A, %full, %desc)
  default {
    ttg.warp_yield
  }
  partition0(%a: !ttg.memdesc<64x64xf16, #shared, #smem, mutable>, %bar: !ttg.memdesc<1xi64, #bar, #smem, mutable>, %d: !tt.tensordesc<64x64xf16, #shared>) num_warps(4) {
    %x = arith.constant dense<1.000000e+00> : tensor<64x64xf16, #blocked>
    ttg.local_store %x, %a : tensor<64x64xf16, #blocked> -> !ttg.memdesc<64x64xf16, #shared, #smem, mutable>
    ttng.fence_async_shared {bCluster = false}
    ttng.arrive_barrier %bar, 1 : !ttg.memdesc<1xi64, #bar, #smem, mutable>
    ttg.warp_return
  }
  // CHECK: partition1
  partition1(%a: !ttg.memdesc<64x64xf16, #shared, #smem, mutable>, %bar: !ttg.memdesc<1xi64, #bar, #smem, mutable>, %d: !tt.tensordesc<64x64xf16, #shared>) num_warps(4) {
    %c0_i32 = arith.constant 0 : i32
    // CHECK-NOT: ttng.fence_async_shared
    // CHECK: ttng.wait_barrier
    // CHECK-NEXT: ttng.async_tma_copy_local_to_global
    // CHECK-NEXT: ttng.async_tma_reduce
    ttng.wait_barrier %bar, %c0_i32 : !ttg.memdesc<1xi64, #bar, #smem, mutable>
    ttng.async_tma_copy_local_to_global %d[%c0_i32, %c0_i32] %a : !tt.tensordesc<64x64xf16, #shared>, !ttg.memdesc<64x64xf16, #shared, #smem, mutable>
    ttng.async_tma_reduce add, %d[%c0_i32, %c0_i32] %a : !tt.tensordesc<64x64xf16, #shared>, !ttg.memdesc<64x64xf16, #shared, #smem, mutable>
    ttg.warp_return
  } : (!ttg.memdesc<64x64xf16, #shared, #smem, mutable>, !ttg.memdesc<1xi64, #bar, #smem, mutable>, !tt.tensordesc<64x64xf16, #shared>) -> ()
  tt.return
}

}

// -----

#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#smem = #ttg.shared_memory
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [0, 1]}>
#tmem = #ttng.tensor_memory_encoding<blockM = 64, blockN = 64, colStride = 1>

module attributes {ttg.target = "cuda:100", "ttg.num-warps" = 4 : i32} {

// Written through one memdesc_reinterpret alias and fenced, read by the MMA
// through another alias of the same allocation: no compiler fence.
// CHECK-LABEL: @reinterpret_alias_fenced
tt.func @reinterpret_alias_fenced() {
  %true = arith.constant true
  %x = arith.constant dense<1.000000e+00> : tensor<64x64xf16, #blocked>
  %backing = ttg.local_alloc : () -> !ttg.memdesc<64x64xf16, #shared, #smem, mutable>
  %w = ttg.memdesc_reinterpret %backing : !ttg.memdesc<64x64xf16, #shared, #smem, mutable> -> !ttg.memdesc<64x64xf16, #shared, #smem, mutable>
  %r = ttg.memdesc_reinterpret %backing : !ttg.memdesc<64x64xf16, #shared, #smem, mutable> -> !ttg.memdesc<64x64xf16, #shared, #smem, mutable>
  // CHECK: ttg.local_store
  // CHECK-NEXT: ttng.fence_async_shared
  // CHECK-NEXT: ttng.tmem_alloc
  // CHECK-NEXT: ttng.tc_gen5_mma
  ttg.local_store %x, %w : tensor<64x64xf16, #blocked> -> !ttg.memdesc<64x64xf16, #shared, #smem, mutable>
  ttng.fence_async_shared {bCluster = false}
  %acc = ttng.tmem_alloc : () -> !ttg.memdesc<64x64xf32, #tmem, #ttng.tensor_memory, mutable>
  ttng.tc_gen5_mma %r, %r, %acc, %true, %true : !ttg.memdesc<64x64xf16, #shared, #smem, mutable>, !ttg.memdesc<64x64xf16, #shared, #smem, mutable>, !ttg.memdesc<64x64xf32, #tmem, #ttng.tensor_memory, mutable>
  tt.return
}

// A second alias of the same allocation is written after the fence, so the
// MMA keeps its fence.
// CHECK-LABEL: @reinterpret_alias_unfenced
tt.func @reinterpret_alias_unfenced() {
  %true = arith.constant true
  %x = arith.constant dense<1.000000e+00> : tensor<64x64xf16, #blocked>
  %backing = ttg.local_alloc : () -> !ttg.memdesc<64x64xf16, #shared, #smem, mutable>
  %w = ttg.memdesc_reinterpret %backing : !ttg.memdesc<64x64xf16, #shared, #smem, mutable> -> !ttg.memdesc<64x64xf16, #shared, #smem, mutable>
  %v = ttg.memdesc_reinterpret %backing : !ttg.memdesc<64x64xf16, #shared, #smem, mutable> -> !ttg.memdesc<64x64xf16, #shared, #smem, mutable>
  %r = ttg.memdesc_reinterpret %backing : !ttg.memdesc<64x64xf16, #shared, #smem, mutable> -> !ttg.memdesc<64x64xf16, #shared, #smem, mutable>
  ttg.local_store %x, %w : tensor<64x64xf16, #blocked> -> !ttg.memdesc<64x64xf16, #shared, #smem, mutable>
  ttng.fence_async_shared {bCluster = false}
  ttg.local_store %x, %v : tensor<64x64xf16, #blocked> -> !ttg.memdesc<64x64xf16, #shared, #smem, mutable>
  // CHECK: ttng.tmem_alloc
  // CHECK-NEXT: ttng.fence_async_shared
  // CHECK-NEXT: ttng.tc_gen5_mma
  %acc = ttng.tmem_alloc : () -> !ttg.memdesc<64x64xf32, #tmem, #ttng.tensor_memory, mutable>
  ttng.tc_gen5_mma %r, %r, %acc, %true, %true : !ttg.memdesc<64x64xf16, #shared, #smem, mutable>, !ttg.memdesc<64x64xf16, #shared, #smem, mutable>, !ttg.memdesc<64x64xf32, #tmem, #ttng.tensor_memory, mutable>
  tt.return
}

// A ring buffer carried through iter_args whose initial and yielded slots are
// views of the same allocation, all writes fenced: no compiler fence.
// CHECK-LABEL: @loop_carried_ring_fenced
tt.func @loop_carried_ring_fenced() {
  %true = arith.constant true
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c2 = arith.constant 2 : i32
  %c8 = arith.constant 8 : i32
  %x = arith.constant dense<1.000000e+00> : tensor<64x64xf16, #blocked>
  %buf = ttg.local_alloc : () -> !ttg.memdesc<2x64x64xf16, #shared, #smem, mutable>
  %s0 = ttg.memdesc_index %buf[%c0] : !ttg.memdesc<2x64x64xf16, #shared, #smem, mutable> -> !ttg.memdesc<64x64xf16, #shared, #smem, mutable>
  ttg.local_store %x, %s0 : tensor<64x64xf16, #blocked> -> !ttg.memdesc<64x64xf16, #shared, #smem, mutable>
  // CHECK: ttng.fence_async_shared
  // CHECK-NEXT: ttng.tmem_alloc
  // CHECK-NEXT: scf.for
  // CHECK-NEXT: ttng.tc_gen5_mma
  ttng.fence_async_shared {bCluster = false}
  %acc = ttng.tmem_alloc : () -> !ttg.memdesc<64x64xf32, #tmem, #ttng.tensor_memory, mutable>
  %r = scf.for %i = %c0 to %c8 step %c1 iter_args(%cur = %s0) -> (!ttg.memdesc<64x64xf16, #shared, #smem, mutable>) : i32 {
    ttng.tc_gen5_mma %cur, %cur, %acc, %true, %true : !ttg.memdesc<64x64xf16, #shared, #smem, mutable>, !ttg.memdesc<64x64xf16, #shared, #smem, mutable>, !ttg.memdesc<64x64xf32, #tmem, #ttng.tensor_memory, mutable>
    %j = arith.remsi %i, %c2 : i32
    %nxt = ttg.memdesc_index %buf[%j] : !ttg.memdesc<2x64x64xf16, #shared, #smem, mutable> -> !ttg.memdesc<64x64xf16, #shared, #smem, mutable>
    scf.yield %nxt : !ttg.memdesc<64x64xf16, #shared, #smem, mutable>
  }
  tt.return
}

}

// -----

// A register-built B split across the CTA pair gets a cluster-scoped fence.
#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [2, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#smem = #ttg.shared_memory
#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 128, colStride = 1, twoCTAs = true>
module attributes {"ttg.cluster-dim-x" = 2 : i32, "ttg.cluster-dim-y" = 1 : i32, "ttg.cluster-dim-z" = 1 : i32, "ttg.target" = "cuda:100", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32, "ttng.two-ctas" = true} {
  // CHECK-LABEL: two_cta_mma_register_operand_fence
  tt.func public @two_cta_mma_register_operand_fence(%a: !ttg.memdesc<128x64xbf16, #shared, #smem>, %b: tensor<64x64xbf16, #blocked>, %acc: !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>) {
    %true = arith.constant true
    %b_smem = ttg.local_alloc %b : (tensor<64x64xbf16, #blocked>) -> !ttg.memdesc<64x64xbf16, #shared, #smem>
    // CHECK: ttng.fence_async_shared {bCluster = true}
    // CHECK-NEXT: ttng.tc_gen5_mma
    ttng.tc_gen5_mma %a, %b_smem, %acc, %true, %true {two_cta_register_b, two_ctas} : !ttg.memdesc<128x64xbf16, #shared, #smem>, !ttg.memdesc<64x64xbf16, #shared, #smem>, !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
    tt.return
  }
  // A CTA-scoped fence after the write does not stand in for the cluster fence.
  // CHECK-LABEL: two_cta_mma_register_b_cta_fenced
  tt.func public @two_cta_mma_register_b_cta_fenced(%b: tensor<64x64xbf16, #blocked>, %acc: !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>) {
    %true = arith.constant true
    %a = ttg.local_alloc : () -> !ttg.memdesc<128x64xbf16, #shared, #smem, mutable>
    %b_smem = ttg.local_alloc %b : (tensor<64x64xbf16, #blocked>) -> !ttg.memdesc<64x64xbf16, #shared, #smem>
    ttng.fence_async_shared {bCluster = false}
    // CHECK: ttng.fence_async_shared {bCluster = true}
    // CHECK-NEXT: ttng.tc_gen5_mma
    ttng.tc_gen5_mma %a, %b_smem, %acc, %true, %true {two_cta_register_b, two_ctas} : !ttg.memdesc<128x64xbf16, #shared, #smem, mutable>, !ttg.memdesc<64x64xbf16, #shared, #smem>, !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
    tt.return
  }
  // A B yielded out of scf.if is traced through both branches.
  // CHECK-LABEL: two_cta_mma_if_yielded_register_b_fence
  tt.func public @two_cta_mma_if_yielded_register_b_fence(%a: !ttg.memdesc<128x64xbf16, #shared, #smem>, %b: tensor<64x64xbf16, #blocked>, %c: i1, %acc: !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>) {
    %true = arith.constant true
    %e = ttg.local_alloc : () -> !ttg.memdesc<64x64xbf16, #shared, #smem, mutable>
    %r = scf.if %c -> (!ttg.memdesc<64x64xbf16, #shared, #smem, mutable>) {
      %w = ttg.local_alloc %b : (tensor<64x64xbf16, #blocked>) -> !ttg.memdesc<64x64xbf16, #shared, #smem, mutable>
      scf.yield %w : !ttg.memdesc<64x64xbf16, #shared, #smem, mutable>
    } else {
      scf.yield %e : !ttg.memdesc<64x64xbf16, #shared, #smem, mutable>
    }
    // CHECK: ttng.fence_async_shared {bCluster = true}
    // CHECK-NEXT: ttng.tc_gen5_mma
    ttng.tc_gen5_mma %a, %r, %acc, %true, %true {two_cta_register_b, two_ctas} : !ttg.memdesc<128x64xbf16, #shared, #smem>, !ttg.memdesc<64x64xbf16, #shared, #smem, mutable>, !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
    tt.return
  }
}

// -----

#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#bar = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [0, 1]}>
#tmem = #ttng.tensor_memory_encoding<blockM = 64, blockN = 64, colStride = 1>

module attributes {ttg.target = "cuda:100", "ttg.num-warps" = 4 : i32} {

// One partition reads a ring slot with local_load and releases it; another
// waits for the release and refills the slot with a TMA load. The fence goes
// after the wait, right before the refill.
// CHECK-LABEL: @ws_cross_task_refill
tt.func @ws_cross_task_refill(%desc: !tt.tensordesc<64x64xf16, #shared>) {
  %buf = ttg.local_alloc : () -> !ttg.memdesc<2x64x64xf16, #shared, #smem, mutable>
  %empty = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #bar, #smem, mutable>
  %full = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #bar, #smem, mutable>
  ttg.warp_specialize(%buf, %empty, %full, %desc)
  default {
    ttg.warp_yield
  }
  // CHECK: partition0
  partition0(%b: !ttg.memdesc<2x64x64xf16, #shared, #smem, mutable>, %e: !ttg.memdesc<1xi64, #bar, #smem, mutable>, %f: !ttg.memdesc<1xi64, #bar, #smem, mutable>, %d: !tt.tensordesc<64x64xf16, #shared>) num_warps(4) {
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %c2_i32 = arith.constant 2 : i32
    %c32_i32 = arith.constant 32 : i32
    // CHECK-NOT: ttng.fence_async_shared
    // CHECK: partition1
    scf.for %i = %c0_i32 to %c32_i32 step %c1_i32 : i32 {
      %j = arith.remsi %i, %c2_i32 : i32
      %slot = ttg.memdesc_index %b[%j] : !ttg.memdesc<2x64x64xf16, #shared, #smem, mutable> -> !ttg.memdesc<64x64xf16, #shared, #smem, mutable>
      ttng.wait_barrier %f, %c0_i32 : !ttg.memdesc<1xi64, #bar, #smem, mutable>
      %x = ttg.local_load %slot : !ttg.memdesc<64x64xf16, #shared, #smem, mutable> -> tensor<64x64xf16, #blocked>
      ttng.arrive_barrier %e, 1 : !ttg.memdesc<1xi64, #bar, #smem, mutable>
    }
    ttg.warp_return
  }
  partition1(%b: !ttg.memdesc<2x64x64xf16, #shared, #smem, mutable>, %e: !ttg.memdesc<1xi64, #bar, #smem, mutable>, %f: !ttg.memdesc<1xi64, #bar, #smem, mutable>, %d: !tt.tensordesc<64x64xf16, #shared>) num_warps(1) {
    %true = arith.constant true
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %c2_i32 = arith.constant 2 : i32
    %c32_i32 = arith.constant 32 : i32
    // CHECK: ttng.wait_barrier
    // CHECK-NEXT: ttng.barrier_expect
    // CHECK-NEXT: ttng.fence_async_shared
    // CHECK-NEXT: ttng.async_tma_copy_global_to_local
    scf.for %i = %c0_i32 to %c32_i32 step %c1_i32 : i32 {
      %j = arith.remsi %i, %c2_i32 : i32
      %slot = ttg.memdesc_index %b[%j] : !ttg.memdesc<2x64x64xf16, #shared, #smem, mutable> -> !ttg.memdesc<64x64xf16, #shared, #smem, mutable>
      ttng.wait_barrier %e, %c0_i32 : !ttg.memdesc<1xi64, #bar, #smem, mutable>
      ttng.barrier_expect %f, 8192, %true : !ttg.memdesc<1xi64, #bar, #smem, mutable>
      ttng.async_tma_copy_global_to_local %d[%c0_i32, %c0_i32] %slot, %f, %true : !tt.tensordesc<64x64xf16, #shared>, !ttg.memdesc<1xi64, #bar, #smem, mutable> -> !ttg.memdesc<64x64xf16, #shared, #smem, mutable>
    }
    ttg.warp_return
  } : (!ttg.memdesc<2x64x64xf16, #shared, #smem, mutable>, !ttg.memdesc<1xi64, #bar, #smem, mutable>, !ttg.memdesc<1xi64, #bar, #smem, mutable>, !tt.tensordesc<64x64xf16, #shared>) -> ()
  tt.return
}

// The refill is already fenced after the wait: no second fence.
// CHECK-LABEL: @ws_cross_task_refill_fenced_by_refiller
tt.func @ws_cross_task_refill_fenced_by_refiller(%desc: !tt.tensordesc<64x64xf16, #shared>) {
  %buf = ttg.local_alloc : () -> !ttg.memdesc<64x64xf16, #shared, #smem, mutable>
  %empty = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #bar, #smem, mutable>
  %full = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #bar, #smem, mutable>
  ttg.warp_specialize(%buf, %empty, %full, %desc)
  default {
    ttg.warp_yield
  }
  partition0(%b: !ttg.memdesc<64x64xf16, #shared, #smem, mutable>, %e: !ttg.memdesc<1xi64, #bar, #smem, mutable>, %f: !ttg.memdesc<1xi64, #bar, #smem, mutable>, %d: !tt.tensordesc<64x64xf16, #shared>) num_warps(4) {
    %c0_i32 = arith.constant 0 : i32
    ttng.wait_barrier %f, %c0_i32 : !ttg.memdesc<1xi64, #bar, #smem, mutable>
    %x = ttg.local_load %b : !ttg.memdesc<64x64xf16, #shared, #smem, mutable> -> tensor<64x64xf16, #blocked>
    ttng.arrive_barrier %e, 1 : !ttg.memdesc<1xi64, #bar, #smem, mutable>
    ttg.warp_return
  }
  // CHECK: partition1
  partition1(%b: !ttg.memdesc<64x64xf16, #shared, #smem, mutable>, %e: !ttg.memdesc<1xi64, #bar, #smem, mutable>, %f: !ttg.memdesc<1xi64, #bar, #smem, mutable>, %d: !tt.tensordesc<64x64xf16, #shared>) num_warps(1) {
    %true = arith.constant true
    %c0_i32 = arith.constant 0 : i32
    // CHECK: ttng.wait_barrier
    // CHECK-NEXT: ttng.fence_async_shared
    // CHECK-NEXT: ttng.barrier_expect
    // CHECK-NEXT: ttng.async_tma_copy_global_to_local
    ttng.wait_barrier %e, %c0_i32 : !ttg.memdesc<1xi64, #bar, #smem, mutable>
    ttng.fence_async_shared {bCluster = false}
    ttng.barrier_expect %f, 8192, %true : !ttg.memdesc<1xi64, #bar, #smem, mutable>
    ttng.async_tma_copy_global_to_local %d[%c0_i32, %c0_i32] %b, %f, %true : !tt.tensordesc<64x64xf16, #shared>, !ttg.memdesc<1xi64, #bar, #smem, mutable> -> !ttg.memdesc<64x64xf16, #shared, #smem, mutable>
    ttg.warp_return
  } : (!ttg.memdesc<64x64xf16, #shared, #smem, mutable>, !ttg.memdesc<1xi64, #bar, #smem, mutable>, !ttg.memdesc<1xi64, #bar, #smem, mutable>, !tt.tensordesc<64x64xf16, #shared>) -> ()
  tt.return
}

// The reader fences before its release arrive: the refill needs no fence.
// CHECK-LABEL: @ws_cross_task_refill_fenced_by_reader
tt.func @ws_cross_task_refill_fenced_by_reader(%desc: !tt.tensordesc<64x64xf16, #shared>) {
  %buf = ttg.local_alloc : () -> !ttg.memdesc<64x64xf16, #shared, #smem, mutable>
  %empty = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #bar, #smem, mutable>
  %full = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #bar, #smem, mutable>
  ttg.warp_specialize(%buf, %empty, %full, %desc)
  default {
    ttg.warp_yield
  }
  partition0(%b: !ttg.memdesc<64x64xf16, #shared, #smem, mutable>, %e: !ttg.memdesc<1xi64, #bar, #smem, mutable>, %f: !ttg.memdesc<1xi64, #bar, #smem, mutable>, %d: !tt.tensordesc<64x64xf16, #shared>) num_warps(4) {
    %c0_i32 = arith.constant 0 : i32
    ttng.wait_barrier %f, %c0_i32 : !ttg.memdesc<1xi64, #bar, #smem, mutable>
    %x = ttg.local_load %b : !ttg.memdesc<64x64xf16, #shared, #smem, mutable> -> tensor<64x64xf16, #blocked>
    ttng.fence_async_shared {bCluster = false}
    ttng.arrive_barrier %e, 1 : !ttg.memdesc<1xi64, #bar, #smem, mutable>
    ttg.warp_return
  }
  // CHECK: partition1
  partition1(%b: !ttg.memdesc<64x64xf16, #shared, #smem, mutable>, %e: !ttg.memdesc<1xi64, #bar, #smem, mutable>, %f: !ttg.memdesc<1xi64, #bar, #smem, mutable>, %d: !tt.tensordesc<64x64xf16, #shared>) num_warps(1) {
    %true = arith.constant true
    %c0_i32 = arith.constant 0 : i32
    // CHECK-NOT: ttng.fence_async_shared
    // CHECK: ttng.async_tma_copy_global_to_local
    ttng.wait_barrier %e, %c0_i32 : !ttg.memdesc<1xi64, #bar, #smem, mutable>
    ttng.barrier_expect %f, 8192, %true : !ttg.memdesc<1xi64, #bar, #smem, mutable>
    ttng.async_tma_copy_global_to_local %d[%c0_i32, %c0_i32] %b, %f, %true : !tt.tensordesc<64x64xf16, #shared>, !ttg.memdesc<1xi64, #bar, #smem, mutable> -> !ttg.memdesc<64x64xf16, #shared, #smem, mutable>
    ttg.warp_return
  } : (!ttg.memdesc<64x64xf16, #shared, #smem, mutable>, !ttg.memdesc<1xi64, #bar, #smem, mutable>, !ttg.memdesc<1xi64, #bar, #smem, mutable>, !tt.tensordesc<64x64xf16, #shared>) -> ()
  tt.return
}

// The reader reaches the slot through an scf.while-carried memdesc; the
// refill still gets its fence.
// CHECK-LABEL: @ws_cross_task_refill_while_carried
tt.func @ws_cross_task_refill_while_carried(%desc: !tt.tensordesc<64x64xf16, #shared>) {
  %buf = ttg.local_alloc : () -> !ttg.memdesc<64x64xf16, #shared, #smem, mutable>
  %empty = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #bar, #smem, mutable>
  %full = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #bar, #smem, mutable>
  ttg.warp_specialize(%buf, %empty, %full, %desc)
  default {
    ttg.warp_yield
  }
  partition0(%b: !ttg.memdesc<64x64xf16, #shared, #smem, mutable>, %e: !ttg.memdesc<1xi64, #bar, #smem, mutable>, %f: !ttg.memdesc<1xi64, #bar, #smem, mutable>, %d: !tt.tensordesc<64x64xf16, #shared>) num_warps(4) {
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %c32_i32 = arith.constant 32 : i32
    %r:2 = scf.while (%i = %c0_i32, %slot = %b) : (i32, !ttg.memdesc<64x64xf16, #shared, #smem, mutable>) -> (i32, !ttg.memdesc<64x64xf16, #shared, #smem, mutable>) {
      %go = arith.cmpi slt, %i, %c32_i32 : i32
      scf.condition(%go) %i, %slot : i32, !ttg.memdesc<64x64xf16, #shared, #smem, mutable>
    } do {
    ^bb0(%j: i32, %s: !ttg.memdesc<64x64xf16, #shared, #smem, mutable>):
      ttng.wait_barrier %f, %c0_i32 : !ttg.memdesc<1xi64, #bar, #smem, mutable>
      %x = ttg.local_load %s : !ttg.memdesc<64x64xf16, #shared, #smem, mutable> -> tensor<64x64xf16, #blocked>
      ttng.arrive_barrier %e, 1 : !ttg.memdesc<1xi64, #bar, #smem, mutable>
      %n = arith.addi %j, %c1_i32 : i32
      scf.yield %n, %s : i32, !ttg.memdesc<64x64xf16, #shared, #smem, mutable>
    }
    ttg.warp_return
  }
  // CHECK: partition1
  partition1(%b: !ttg.memdesc<64x64xf16, #shared, #smem, mutable>, %e: !ttg.memdesc<1xi64, #bar, #smem, mutable>, %f: !ttg.memdesc<1xi64, #bar, #smem, mutable>, %d: !tt.tensordesc<64x64xf16, #shared>) num_warps(1) {
    %true = arith.constant true
    %c0_i32 = arith.constant 0 : i32
    // CHECK: ttng.wait_barrier
    // CHECK-NEXT: ttng.barrier_expect
    // CHECK-NEXT: ttng.fence_async_shared
    // CHECK-NEXT: ttng.async_tma_copy_global_to_local
    ttng.wait_barrier %e, %c0_i32 : !ttg.memdesc<1xi64, #bar, #smem, mutable>
    ttng.barrier_expect %f, 8192, %true : !ttg.memdesc<1xi64, #bar, #smem, mutable>
    ttng.async_tma_copy_global_to_local %d[%c0_i32, %c0_i32] %b, %f, %true : !tt.tensordesc<64x64xf16, #shared>, !ttg.memdesc<1xi64, #bar, #smem, mutable> -> !ttg.memdesc<64x64xf16, #shared, #smem, mutable>
    ttg.warp_return
  } : (!ttg.memdesc<64x64xf16, #shared, #smem, mutable>, !ttg.memdesc<1xi64, #bar, #smem, mutable>, !ttg.memdesc<1xi64, #bar, #smem, mutable>, !tt.tensordesc<64x64xf16, #shared>) -> ()
  tt.return
}

// A TMA-loaded buffer read only by an MMA (async proxy) needs no fence.
// CHECK-LABEL: @tma_load_mma_only
tt.func @tma_load_mma_only(%desc: !tt.tensordesc<64x64xf16, #shared>) {
  %true = arith.constant true
  %c0_i32 = arith.constant 0 : i32
  %buf = ttg.local_alloc : () -> !ttg.memdesc<64x64xf16, #shared, #smem, mutable>
  %full = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #bar, #smem, mutable>
  %acc = ttng.tmem_alloc : () -> !ttg.memdesc<64x64xf32, #tmem, #ttng.tensor_memory, mutable>
  // CHECK-NOT: ttng.fence_async_shared
  // CHECK: tt.return
  ttng.async_tma_copy_global_to_local %desc[%c0_i32, %c0_i32] %buf, %full, %true : !tt.tensordesc<64x64xf16, #shared>, !ttg.memdesc<1xi64, #bar, #smem, mutable> -> !ttg.memdesc<64x64xf16, #shared, #smem, mutable>
  ttng.wait_barrier %full, %c0_i32 : !ttg.memdesc<1xi64, #bar, #smem, mutable>
  ttng.tc_gen5_mma %buf, %buf, %acc, %true, %true : !ttg.memdesc<64x64xf16, #shared, #smem, mutable>, !ttg.memdesc<64x64xf16, #shared, #smem, mutable>, !ttg.memdesc<64x64xf32, #tmem, #ttng.tensor_memory, mutable>
  tt.return
}

}

// -----

#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16, CGALayout = [[0, 0]]}>
#bar = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0], CGALayout = [[1]]}>
#bar1 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0], CGALayout = [[0]]}>
#smem = #ttg.shared_memory
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [0, 1], CGALayout = [[0, 0]]}>

module attributes {ttg.target = "cuda:100", "ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32} {

// A multicast copy also writes the other CTAs' copies of the buffer. A fence
// in the issuing CTA must then be cluster-scoped: the CTA-scope fence after
// the wait does not count.
// CHECK-LABEL: @multicast_refill_needs_cluster_fence
tt.func @multicast_refill_needs_cluster_fence(%desc: !tt.tensordesc<64x64xf16, #shared>, %bar: !ttg.memdesc<2xi64, #bar, #smem>, %empty: !ttg.memdesc<1xi64, #bar1, #smem, mutable>) {
  %true = arith.constant true
  %c0_i32 = arith.constant 0 : i32
  %buf = ttg.local_alloc : () -> !ttg.memdesc<64x64xf16, #shared, #smem, mutable>
  %x = ttg.local_load %buf : !ttg.memdesc<64x64xf16, #shared, #smem, mutable> -> tensor<64x64xf16, #blocked>
  // CHECK: ttng.wait_barrier
  // CHECK-NEXT: ttng.fence_async_shared {bCluster = false}
  // CHECK-NEXT: ttng.fence_async_shared {bCluster = true}
  // CHECK-NEXT: ttng.async_tma_copy_global_to_local
  ttng.wait_barrier %empty, %c0_i32 : !ttg.memdesc<1xi64, #bar1, #smem, mutable>
  ttng.fence_async_shared {bCluster = false}
  ttng.async_tma_copy_global_to_local %desc[%c0_i32, %c0_i32] %buf, %bar, %true {multicast} : !tt.tensordesc<64x64xf16, #shared>, !ttg.memdesc<2xi64, #bar, #smem> -> !ttg.memdesc<64x64xf16, #shared, #smem, mutable>
  tt.return
}

// The reader fenced its own CTA's accesses before the copy: a CTA-scope fence
// covers them, so no cluster-scope fence is added.
// CHECK-LABEL: @multicast_refill_reader_fenced
tt.func @multicast_refill_reader_fenced(%desc: !tt.tensordesc<64x64xf16, #shared>, %bar: !ttg.memdesc<2xi64, #bar, #smem>) {
  %true = arith.constant true
  %c0_i32 = arith.constant 0 : i32
  %buf = ttg.local_alloc : () -> !ttg.memdesc<64x64xf16, #shared, #smem, mutable>
  %x = ttg.local_load %buf : !ttg.memdesc<64x64xf16, #shared, #smem, mutable> -> tensor<64x64xf16, #blocked>
  // CHECK: ttg.local_load
  // CHECK-NEXT: ttng.fence_async_shared {bCluster = false}
  // CHECK-NEXT: ttng.async_tma_copy_global_to_local
  ttng.fence_async_shared {bCluster = false}
  ttng.async_tma_copy_global_to_local %desc[%c0_i32, %c0_i32] %buf, %bar, %true {multicast} : !tt.tensordesc<64x64xf16, #shared>, !ttg.memdesc<2xi64, #bar, #smem> -> !ttg.memdesc<64x64xf16, #shared, #smem, mutable>
  tt.return
}

}
