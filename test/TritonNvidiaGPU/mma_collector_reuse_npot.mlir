// RUN: env TRITON_ALLOW_NPOT=1 triton-opt %s --triton-nvidia-mma-collector-reuse | FileCheck %s

// K-slices of an NPOT K would be pow2 views of an NPOT allocation, which
// tcgen05 operands reject, so MMAs sharing a K80 A are left whole.
#a = #ttg.nvmma_shared<{swizzlingByteWidth = 32, transposed = false, elementBitWidth = 16}>
#b = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 128, colStride = 1>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @shared_a_k80
  // CHECK-NOT: memdesc_subslice
  // CHECK-NOT: collector_a
  // CHECK: tt.return
  tt.func public @shared_a_k80(
    %a: !ttg.memdesc<128x80xf16, #a, #smem>,
    %b: !ttg.memdesc<80x128xf16, #b, #smem>,
    %b2: !ttg.memdesc<80x128xf16, #b, #smem>,
    %d: !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>,
    %d2: !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>,
    %use_d: i1) {
    %true = arith.constant true
    ttng.tc_gen5_mma %a, %b, %d, %use_d, %true {is_async} : !ttg.memdesc<128x80xf16, #a, #smem>, !ttg.memdesc<80x128xf16, #b, #smem>, !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
    ttng.tc_gen5_mma %a, %b2, %d2, %use_d, %true {is_async} : !ttg.memdesc<128x80xf16, #a, #smem>, !ttg.memdesc<80x128xf16, #b, #smem>, !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
    tt.return
  }
}
