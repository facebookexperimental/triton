// RUN: env TRITON_ALLOW_NPOT=1 triton-opt %s -nvws-insert-tmem-aref | FileCheck %s --check-prefix=INSERT
// RUN: env TRITON_ALLOW_NPOT=1 triton-opt %s -nvws-lower-aref | FileCheck %s --check-prefix=LOWER

#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 128, colStride = 1>
#linear = #ttg.linear<{register = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [0, 32]], lane = [[1, 0], [2, 0], [4, 0], [8, 0], [16, 0]], warp = [[32, 0], [64, 0]], block = [], inputRadices = {register = [2, 2, 2, 2, 2, 3], lane = [2, 2, 2, 2, 2], warp = [2, 2], block = []}, outDimSizes = [128, 96]}>
!acc = !ttg.memdesc<128x96xf32, #tmem, #ttng.tensor_memory, mutable, 128x128>
!staged = !ttg.memdesc<2x128x96xf32, #tmem, #ttng.tensor_memory, mutable, 2x128x128>
module attributes {"ttg.target" = "cuda:100", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // INSERT-LABEL: @insert_two_owner
  tt.func @insert_two_owner(%ub: i32) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %true = arith.constant true
    %zero = arith.constant dense<0.0> : tensor<128x96xf32, #linear>
    // INSERT: [[STAGED:%[^ ]+]] = ttng.tmem_alloc : () -> !ttg.memdesc<1x128x96xf32, #tmem, #ttng.tensor_memory, mutable, 1x128x128>
    // INSERT-NEXT: [[AREF:%[^ ]+]] = nvws.aref.create [[STAGED]]
    %acc, %token = ttng.tmem_alloc : () -> (!acc, !ttg.async.token)
    %init = ttng.tmem_store %zero, %acc[%token], %true : tensor<128x96xf32, #linear> -> !acc
    %loop = scf.for %i = %c0 to %ub step %c1 iter_args(%iter = %init) -> (!ttg.async.token) : i32 {
      // INSERT: nvws.aref.buffer [[AREF]], {{.*}} {ttg.partition = array<i32: 1>} : {{.*}} -> !ttg.memdesc<128x96xf32, #tmem, #ttng.tensor_memory, mutable, 128x128>
      %next = ttng.tmem_store %zero, %acc[%iter], %true {ttg.partition = array<i32: 1>} : tensor<128x96xf32, #linear> -> !acc
      scf.yield %next : !ttg.async.token
    } {tt.warp_specialize, ttg.partition = array<i32: 0, 1>, ttg.partition.outputs = [array<i32: 1>], ttg.warp_specialize.tag = 0 : i32}
    %out, %done = ttng.tmem_load %acc[%loop] : !acc -> tensor<128x96xf32, #linear>
    tt.return
  }

  // LOWER-LABEL: @lower_two_owner
  tt.func @lower_two_owner() {
    %c0 = arith.constant 0 : i32
    %true = arith.constant true
    %zero = arith.constant dense<0.0> : tensor<128x96xf32, #linear>
    %alloc = ttng.tmem_alloc : () -> !staged
    %aref = nvws.aref.create %alloc : <[!staged]>
    // LOWER: [[VIEW:%[^ ]+]] = ttg.memdesc_index {{.*}} : !ttg.memdesc<2x128x96xf32, #tmem, #ttng.tensor_memory, mutable, 2x128x128> -> !ttg.memdesc<128x96xf32, #tmem, #ttng.tensor_memory, mutable, 128x128>
    // LOWER: ttng.tmem_store {{.*}}, [[VIEW]]
    %buf, %token = nvws.aref.put.enter %aref[%c0, %c0] : <[!staged]> -> !acc, !ttg.async.token
    ttng.tmem_store %zero, %buf, %true : tensor<128x96xf32, #linear> -> !acc
    nvws.aref.put.exit %aref[%c0], %token [#nvws.async_op<none>] : <[!staged]>, !ttg.async.token
    tt.return
  }
}
