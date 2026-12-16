// RUN: triton-opt %s -tritongpu-allocate-warp-groups -triton-tensor-memory-allocation -allocate-shared-memory-nv='compute-capability=100 ptx-version=88' -tritongpu-global-scratch-memory-allocation -convert-triton-gpu-to-llvm='compute-capability=100 ptx-version=88' -convert-nv-gpu-to-llvm -convert-warp-specialize-to-llvm -canonicalize | FileCheck %s

// A 512-column TMEM allocation gets an opaque zero base. After the real MMAv5
// lowering, the partition that issues tcgen05.mma must rematerialize that zero
// and address TMEM from it; a partition without MMAs gets a literal zero.

#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#shared1 = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = true, elementBitWidth = 16}>
#shared2 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 256, colStride = 1>
#blocked = #ttg.blocked<{sizePerThread = [1, 256], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [0, 1]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @mma_partition_gets_opaque_tmem_base
  // CHECK: [[ZERO:%.*]] = llvm.mlir.constant(0 : i32) : i32
  // CHECK: llvm.switch
  // CHECK: [[Z:%.*]] = llvm.inline_asm has_side_effects {{.*}}%nctaid.x
  // CHECK-NEXT: llvm.inttoptr [[Z]] : i32 to !llvm.ptr<6>
  // CHECK-NOT: llvm.switch
  // CHECK: tcgen05.mma.cta_group::1
  // CHECK: llvm.inttoptr [[ZERO]] : i32 to !llvm.ptr<6>
  // CHECK-NOT: nctaid
  // CHECK: tcgen05.st
  // CHECK: tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [$1], 512;
  tt.func @mma_partition_gets_opaque_tmem_base() {
    %a = ttg.local_alloc : () -> !ttg.memdesc<128x64xf16, #shared, #smem, mutable>
    %b = ttg.local_alloc : () -> !ttg.memdesc<64x256xf16, #shared1, #smem, mutable>
    %bar = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #shared2, #smem, mutable>
    %acc0 = ttng.tmem_alloc : () -> !ttg.memdesc<128x256xf32, #tmem, #ttng.tensor_memory, mutable>
    %acc1 = ttng.tmem_alloc : () -> !ttg.memdesc<128x256xf32, #tmem, #ttng.tensor_memory, mutable>
    ttg.warp_specialize(%a, %b, %acc0, %acc1, %bar)
    default {
      ttg.warp_yield
    }
    partition0(%a0: !ttg.memdesc<128x64xf16, #shared, #smem, mutable>, %b0: !ttg.memdesc<64x256xf16, #shared1, #smem, mutable>, %c0: !ttg.memdesc<128x256xf32, #tmem, #ttng.tensor_memory, mutable>, %c1: !ttg.memdesc<128x256xf32, #tmem, #ttng.tensor_memory, mutable>, %bar0: !ttg.memdesc<1xi64, #shared2, #smem, mutable>) num_warps(1) {
      %true = arith.constant true
      ttng.tc_gen5_mma %a0, %b0, %c0, %true, %true, %bar0[%true] {is_async} : !ttg.memdesc<128x64xf16, #shared, #smem, mutable>, !ttg.memdesc<64x256xf16, #shared1, #smem, mutable>, !ttg.memdesc<128x256xf32, #tmem, #ttng.tensor_memory, mutable>, !ttg.memdesc<1xi64, #shared2, #smem, mutable>
      ttg.warp_return
    }
    partition1(%a1: !ttg.memdesc<128x64xf16, #shared, #smem, mutable>, %b1: !ttg.memdesc<64x256xf16, #shared1, #smem, mutable>, %c2: !ttg.memdesc<128x256xf32, #tmem, #ttng.tensor_memory, mutable>, %c3: !ttg.memdesc<128x256xf32, #tmem, #ttng.tensor_memory, mutable>, %bar1: !ttg.memdesc<1xi64, #shared2, #smem, mutable>) num_warps(4) {
      %true = arith.constant true
      %zero = arith.constant dense<0.0> : tensor<128x256xf32, #blocked>
      ttng.tmem_store %zero, %c3, %true : tensor<128x256xf32, #blocked> -> !ttg.memdesc<128x256xf32, #tmem, #ttng.tensor_memory, mutable>
      ttg.warp_return
    } : (!ttg.memdesc<128x64xf16, #shared, #smem, mutable>, !ttg.memdesc<64x256xf16, #shared1, #smem, mutable>, !ttg.memdesc<128x256xf32, #tmem, #ttng.tensor_memory, mutable>, !ttg.memdesc<128x256xf32, #tmem, #ttng.tensor_memory, mutable>, !ttg.memdesc<1xi64, #shared2, #smem, mutable>) -> ()
    tt.return
  }
}
