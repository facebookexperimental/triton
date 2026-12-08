// RUN: env TRITON_ALLOW_NPOT=1 triton-opt %s --convert-scf-to-cf --triton-nvidia-gpu-membar='compute-capability=100 ptx-version=87' --triton-nvidia-gpu-tmem-barrier-insertion --triton-nvidia-gpu-optimize-mbarrier-arrivals | FileCheck %s

#tmem128 = #ttng.tensor_memory_encoding<blockM = 128, blockN = 128, colStride = 1>
#npot_rows = #ttg.linear<{register = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16]], lane = [[1, 0], [2, 0], [4, 0], [8, 0], [16, 0]], warp = [[32, 0], [64, 0]], block = [], inputRadices = {register = [2, 2, 2, 2, 5], lane = [2, 2, 2, 2, 2], warp = [2, 2], block = []}, outDimSizes = [128, 80]}>
#npot_halves = #ttg.linear<{register = [[0, 1], [0, 2], [0, 4], [16, 0], [0, 16]], lane = [[1, 0], [2, 0], [4, 0], [8, 0], [0, 8]], warp = [[32, 0], [64, 0]], block = [], inputRadices = {register = [2, 2, 2, 2, 5], lane = [2, 2, 2, 2, 2], warp = [2, 2], block = []}, outDimSizes = [128, 80]}>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // An NPOT N steps the lowering's 16-column plan across 5 chunks; each thread
  // still reloads only the row it stored, so tmem_wait alone orders the load.
  // CHECK-LABEL: @npot_st_then_ld_same_thread
  // CHECK: ttng.tmem_store
  // CHECK-NEXT: ttng.tmem_wait store
  // CHECK-NEXT: ttng.tmem_load
  tt.func @npot_st_then_ld_same_thread() {
    %true = arith.constant true
    %data = arith.constant dense<1.0> : tensor<128x80xf32, #npot_rows>
    %0 = ttng.tmem_alloc {tensor_memory_col_offset = 0 : i32, tensor_memory_row_offset = 0 : i32} : () -> !ttg.memdesc<128x80xf32, #tmem128, #ttng.tensor_memory, mutable, 128x128>
    ttg.barrier local
    ttng.tmem_store %data, %0, %true : tensor<128x80xf32, #npot_rows> -> !ttg.memdesc<128x80xf32, #tmem128, #ttng.tensor_memory, mutable, 128x128>
    %1 = ttng.tmem_load %0 : !ttg.memdesc<128x80xf32, #tmem128, #ttng.tensor_memory, mutable, 128x128> -> tensor<128x80xf32, #npot_rows>
    tt.return
  }

  // The 16x32bx2 load gives lanes 16-31 columns 8-15 of rows that lanes 0-15
  // stored, so the load needs a barrier.
  // CHECK-LABEL: @npot_st_then_ld_cross_thread
  // CHECK: ttng.tmem_store
  // CHECK-NEXT: ttng.tmem_wait store
  // CHECK-NEXT: ttg.barrier local
  // CHECK-NEXT: ttng.tmem_load
  tt.func @npot_st_then_ld_cross_thread() {
    %true = arith.constant true
    %data = arith.constant dense<1.0> : tensor<128x80xf32, #npot_rows>
    %0 = ttng.tmem_alloc {tensor_memory_col_offset = 0 : i32, tensor_memory_row_offset = 0 : i32} : () -> !ttg.memdesc<128x80xf32, #tmem128, #ttng.tensor_memory, mutable, 128x128>
    ttg.barrier local
    ttng.tmem_store %data, %0, %true : tensor<128x80xf32, #npot_rows> -> !ttg.memdesc<128x80xf32, #tmem128, #ttng.tensor_memory, mutable, 128x128>
    %1 = ttng.tmem_load %0 : !ttg.memdesc<128x80xf32, #tmem128, #ttng.tensor_memory, mutable, 128x128> -> tensor<128x80xf32, #npot_halves>
    tt.return
  }
}
