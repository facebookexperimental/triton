// RUN: split-file %s %t
// RUN: env TRITON_ALLOW_NPOT=1 triton-opt %t/partial.mlir --convert-scf-to-cf --triton-nvidia-gpu-membar='compute-capability=100 ptx-version=87' --triton-nvidia-gpu-tmem-barrier-insertion | FileCheck %s --check-prefix=PARTIAL
// RUN: env -u TRITON_ALLOW_NPOT triton-opt %t/pow2.mlir --convert-scf-to-cf --triton-nvidia-gpu-membar='compute-capability=100 ptx-version=87' --triton-nvidia-gpu-tmem-barrier-insertion | FileCheck %s --check-prefix=POW2

//--- partial.mlir
#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 256, colStride = 1>
#rows = #ttg.linear<{register = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16]], lane = [[1, 0], [2, 0], [4, 0], [8, 0], [16, 0]], warp = [[32, 0], [64, 0]], block = [], inputRadices = {register = [2, 2, 2, 2, 5], lane = [2, 2, 2, 2, 2], warp = [2, 2], block = []}, outDimSizes = [128, 80]}>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // The footprint retains allocation padding that the thread plan doesn't own.
  // PARTIAL-LABEL: @partial_thread_plan
  // PARTIAL: ttng.tmem_store
  // PARTIAL-NEXT: ttng.tmem_wait store
  // PARTIAL-NEXT: ttg.barrier local
  // PARTIAL-NEXT: {{.*}}ttng.tmem_load
  tt.func @partial_thread_plan() {
    %true = arith.constant true
    %data = arith.constant dense<1.0> : tensor<128x80xf32, #rows>
    %buf = ttng.tmem_alloc {tensor_memory_col_offset = 0 : i32, tensor_memory_row_offset = 0 : i32} : () -> !ttg.memdesc<128x80xf32, #tmem, #ttng.tensor_memory, mutable, 128x128>
    ttng.tmem_store %data, %buf, %true : tensor<128x80xf32, #rows> -> !ttg.memdesc<128x80xf32, #tmem, #ttng.tensor_memory, mutable, 128x128>
    %loaded = ttng.tmem_load %buf : !ttg.memdesc<128x80xf32, #tmem, #ttng.tensor_memory, mutable, 128x128> -> tensor<128x80xf32, #rows>
    tt.return
  }
}

//--- pow2.mlir
#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 256, colStride = 1>
#rows = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [1, 0]}>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // POW2-LABEL: @pow2_thread_plan
  // POW2: ttng.tmem_store
  // POW2-NEXT: ttng.tmem_wait store
  // POW2-NEXT: {{.*}}ttng.tmem_load
  tt.func @pow2_thread_plan() {
    %true = arith.constant true
    %data = arith.constant dense<1.0> : tensor<128x128xf32, #rows>
    %buf = ttng.tmem_alloc {tensor_memory_col_offset = 0 : i32, tensor_memory_row_offset = 0 : i32} : () -> !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
    ttng.tmem_store %data, %buf, %true : tensor<128x128xf32, #rows> -> !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
    %loaded = ttng.tmem_load %buf : !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable> -> tensor<128x128xf32, #rows>
    tt.return
  }
}
