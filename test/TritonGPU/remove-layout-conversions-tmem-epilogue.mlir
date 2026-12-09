// RUN: triton-opt %s -split-input-file -tritongpu-remove-layout-conversions | FileCheck %s

// GEMM epilogue: the accumulator comes out of TMEM in the tmem_load layout and
// is combined with a TMA-loaded tile, a broadcast row, a broadcast column and a
// mask, then reduced along N. Every operand except the accumulator can follow
// the accumulator for free or nearly free (the TMA tile's convert folds into
// its local_load, the row/column converts are hoisted above their broadcasts),
// so the chain and the reduction must stay in the tmem_load layout and no
// 64x128 f32 tile may be converted.

#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [2, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked2 = #ttg.blocked<{sizePerThread = [4, 4], threadsPerWarp = [1, 32], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked3 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [1, 4], order = [1, 0]}>
#blocked5 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [32, 1], warpsPerCTA = [2, 2], order = [0, 1]}>
#blocked9 = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [1, 32], warpsPerCTA = [4, 1], order = [1, 0]}>
#linear = #ttg.linear<{register = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [0, 32]], lane = [[1, 0], [2, 0], [4, 0], [8, 0], [0, 64]], warp = [[16, 0], [32, 0]], block = []}>
#tmem = #ttng.tensor_memory_encoding<blockM = 64, blockN = 128, colStride = 1>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @tmem_epilogue_row_reduce
  // CHECK: %[[ACC:.*]] = ttng.tmem_load {{.*}} -> tensor<64x128xf32, #linear>
  // CHECK-NOT: ttg.convert_layout {{.*}} : tensor<64x128xf32, #linear> ->
  // CHECK-NOT: ttg.convert_layout {{.*}} : tensor<64x128xbf16, #linear> ->
  // CHECK: "tt.reduce"({{.*}}) <{axis = 1 : i32{{.*}}}>
  // CHECK: (tensor<64x128xf32, #linear>) -> tensor<64xf32, #ttg.slice<{dim = 1, parent = #linear}>>
  tt.func public @tmem_epilogue_row_reduce(%acc_mem: !ttg.memdesc<64x128xf32, #tmem, #ttng.tensor_memory, mutable>,
      %desc: !tt.tensordesc<64x128xbf16>, %desc2: !tt.tensordesc<64x128xf32>,
      %col_ptr: tensor<64x1x!tt.ptr<f32>, #blocked>, %row_ptr: tensor<1x128x!tt.ptr<f32>, #blocked3>,
      %row_mask: tensor<1x128xi1, #blocked>, %col_mask: tensor<64x1xi1, #blocked>,
      %out_ptr: tensor<64x1x!tt.ptr<f32>, #blocked5>, %row: i32, %col: i32) {
    %cst = arith.constant dense<0.000000e+00> : tensor<64x128xf32, #blocked>
    %acc = ttng.tmem_load %acc_mem : !ttg.memdesc<64x128xf32, #tmem, #ttng.tensor_memory, mutable> -> tensor<64x128xf32, #linear>
    %acc_b = ttg.convert_layout %acc : tensor<64x128xf32, #linear> -> tensor<64x128xf32, #blocked2>
    %acc_bf = arith.truncf %acc_b : tensor<64x128xf32, #blocked2> to tensor<64x128xbf16, #blocked2>
    %acc_bf_c = ttg.convert_layout %acc_bf : tensor<64x128xbf16, #blocked2> -> tensor<64x128xbf16, #blocked>
    %acc_f = arith.extf %acc_bf_c : tensor<64x128xbf16, #blocked> to tensor<64x128xf32, #blocked>
    %x = tt.descriptor_load %desc[%row, %col] : !tt.tensordesc<64x128xbf16> -> tensor<64x128xbf16, #blocked>
    %x_f = arith.extf %x : tensor<64x128xbf16, #blocked> to tensor<64x128xf32, #blocked>
    %y = tt.descriptor_load %desc2[%row, %col] : !tt.tensordesc<64x128xf32> -> tensor<64x128xf32, #blocked9>
    %y_c = ttg.convert_layout %y : tensor<64x128xf32, #blocked9> -> tensor<64x128xf32, #blocked>
    %colv = tt.load %col_ptr, %col_mask : tensor<64x1x!tt.ptr<f32>, #blocked>
    %rowv = tt.load %row_ptr : tensor<1x128x!tt.ptr<f32>, #blocked3>
    %s = arith.addf %x_f, %acc_f : tensor<64x128xf32, #blocked>
    %colb = tt.broadcast %colv : tensor<64x1xf32, #blocked> -> tensor<64x128xf32, #blocked>
    %t = arith.mulf %s, %colb : tensor<64x128xf32, #blocked>
    %rowc = ttg.convert_layout %rowv : tensor<1x128xf32, #blocked3> -> tensor<1x128xf32, #blocked>
    %rowb = tt.broadcast %rowc : tensor<1x128xf32, #blocked> -> tensor<64x128xf32, #blocked>
    %u = arith.mulf %t, %rowb : tensor<64x128xf32, #blocked>
    %v = arith.mulf %u, %y_c : tensor<64x128xf32, #blocked>
    %mr = tt.broadcast %row_mask : tensor<1x128xi1, #blocked> -> tensor<64x128xi1, #blocked>
    %mc = tt.broadcast %col_mask : tensor<64x1xi1, #blocked> -> tensor<64x128xi1, #blocked>
    %m = arith.andi %mr, %mc : tensor<64x128xi1, #blocked>
    %w = arith.select %m, %v, %cst : tensor<64x128xi1, #blocked>, tensor<64x128xf32, #blocked>
    %r = "tt.reduce"(%w) <{axis = 1 : i32}> ({
    ^bb0(%a: f32, %b: f32):
      %sum = arith.addf %a, %b : f32
      tt.reduce.return %sum : f32
    }) : (tensor<64x128xf32, #blocked>) -> tensor<64xf32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %re = tt.expand_dims %r {axis = 1 : i32} : tensor<64xf32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<64x1xf32, #blocked>
    %rc = ttg.convert_layout %re : tensor<64x1xf32, #blocked> -> tensor<64x1xf32, #blocked5>
    tt.store %out_ptr, %rc : tensor<64x1x!tt.ptr<f32>, #blocked5>
    tt.return
  }
}

// -----

// A descriptor-loaded tile that is scaled before it meets the accumulator is
// not free to relayout: the convert would land on the f32 product, which
// backward rematerialization cannot rebuild from the descriptor load. The
// cheapest convert is the bf16 accumulator before its extf.

#nv = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 32}>
#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [2, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
#linear = #ttg.linear<{register = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [0, 32]], lane = [[1, 0], [2, 0], [4, 0], [8, 0], [0, 64]], warp = [[16, 0], [32, 0]], block = []}>
#tmem = #ttng.tensor_memory_encoding<blockM = 64, blockN = 128, colStride = 1>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @scaled_descriptor_tile
  // CHECK-NOT: ttg.convert_layout {{.*}} : tensor<64x128xf32
  // CHECK: ttg.convert_layout {{.*}} : tensor<64x128xbf16, #linear> -> tensor<64x128xbf16, #blocked>
  // CHECK-NOT: ttg.convert_layout {{.*}} : tensor<64x128xf32
  // CHECK: tt.return
  tt.func public @scaled_descriptor_tile(%acc_mem: !ttg.memdesc<64x128xf32, #tmem, #ttng.tensor_memory, mutable>,
      %desc: !tt.tensordesc<64x128xf32, #nv>, %odesc: !tt.tensordesc<64x128xf32, #nv>, %row: i32, %col: i32) {
    %scale = arith.constant dense<2.000000e+00> : tensor<64x128xf32, #blocked>
    %acc = ttng.tmem_load %acc_mem : !ttg.memdesc<64x128xf32, #tmem, #ttng.tensor_memory, mutable> -> tensor<64x128xf32, #linear>
    %acc_b = ttg.convert_layout %acc : tensor<64x128xf32, #linear> -> tensor<64x128xf32, #blocked>
    %acc_h = arith.truncf %acc_b : tensor<64x128xf32, #blocked> to tensor<64x128xbf16, #blocked>
    %acc_e = arith.extf %acc_h : tensor<64x128xbf16, #blocked> to tensor<64x128xf32, #blocked>
    %y = tt.descriptor_load %desc[%row, %col] : !tt.tensordesc<64x128xf32, #nv> -> tensor<64x128xf32, #blocked>
    %ys = arith.mulf %y, %scale : tensor<64x128xf32, #blocked>
    %s = arith.addf %acc_e, %ys : tensor<64x128xf32, #blocked>
    %r = "tt.reduce"(%s) <{axis = 1 : i32}> ({
    ^bb0(%a: f32, %b: f32):
      %sum = arith.addf %a, %b : f32
      tt.reduce.return %sum : f32
    }) : (tensor<64x128xf32, #blocked>) -> tensor<64xf32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %re = tt.expand_dims %r {axis = 1 : i32} : tensor<64xf32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<64x1xf32, #blocked>
    %rb = tt.broadcast %re : tensor<64x1xf32, #blocked> -> tensor<64x128xf32, #blocked>
    tt.descriptor_store %odesc[%row, %col], %rb : !tt.tensordesc<64x128xf32, #nv>, tensor<64x128xf32, #blocked>
    tt.return
  }
}

// -----

// A persistent epilogue keeps a loop-carried sum of the accumulator in the
// tmem_load layout and stores it under a mask that only holds on the last
// iteration. The store is made in that layout: its pointer and mask are index
// math and rematerialize, while converting the 64x128 f32 sum would go through
// shared memory on every iteration. A store of a value that is not loop-carried
// (the per-tile output) keeps its coalesced layout.

#blocked = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [1, 32], warpsPerCTA = [4, 1], order = [1, 0]}>
#linear = #ttg.linear<{register = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [0, 32]], lane = [[1, 0], [2, 0], [4, 0], [8, 0], [0, 64]], warp = [[16, 0], [32, 0]], block = []}>
#tmem = #ttng.tensor_memory_encoding<blockM = 64, blockN = 128, colStride = 1>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @loop_carried_sum_store
  // CHECK: scf.for
  // CHECK: %[[OUT:.*]] = ttg.convert_layout %{{.*}} : tensor<64x128xf32, #linear> -> tensor<64x128xf32, #blocked>
  // CHECK-NOT: ttg.convert_layout
  // CHECK: tt.store {{.*}} : tensor<64x128x!tt.ptr<f32>, #linear>
  // CHECK-NOT: ttg.convert_layout
  // CHECK: tt.store {{.*}}, %[[OUT]] : tensor<64x128x!tt.ptr<f32>, #blocked>
  // CHECK: scf.yield
  tt.func public @loop_carried_sum_store(%acc_mem: !ttg.memdesc<64x128xf32, #tmem, #ttng.tensor_memory, mutable>,
      %ws: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %out: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %n: i32) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c128 = arith.constant dense<128> : tensor<64x1xi32, #blocked>
    %zero = arith.constant dense<0.000000e+00> : tensor<64x128xf32, #blocked>
    %r = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %c = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %re = tt.expand_dims %r {axis = 1 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<64x1xi32, #blocked>
    %ce = tt.expand_dims %c {axis = 0 : i32} : tensor<128xi32, #ttg.slice<{dim = 0, parent = #blocked}>> -> tensor<1x128xi32, #blocked>
    %rm = arith.muli %re, %c128 : tensor<64x1xi32, #blocked>
    %rb = tt.broadcast %rm : tensor<64x1xi32, #blocked> -> tensor<64x128xi32, #blocked>
    %cb = tt.broadcast %ce : tensor<1x128xi32, #blocked> -> tensor<64x128xi32, #blocked>
    %off = arith.addi %rb, %cb : tensor<64x128xi32, #blocked>
    %wsb = tt.splat %ws : !tt.ptr<f32> -> tensor<64x128x!tt.ptr<f32>, #blocked>
    %wsp = tt.addptr %wsb, %off : tensor<64x128x!tt.ptr<f32>, #blocked>, tensor<64x128xi32, #blocked>
    %ob = tt.splat %out : !tt.ptr<f32> -> tensor<64x128x!tt.ptr<f32>, #blocked>
    %op = tt.addptr %ob, %off : tensor<64x128x!tt.ptr<f32>, #blocked>, tensor<64x128xi32, #blocked>
    %nm1 = arith.subi %n, %c1 : i32
    %sum = scf.for %i = %c0 to %n step %c1 iter_args(%s = %zero) -> (tensor<64x128xf32, #blocked>) : i32 {
      %acc = ttng.tmem_load %acc_mem : !ttg.memdesc<64x128xf32, #tmem, #ttng.tensor_memory, mutable> -> tensor<64x128xf32, #linear>
      %acc_b = ttg.convert_layout %acc : tensor<64x128xf32, #linear> -> tensor<64x128xf32, #blocked>
      %s2 = arith.addf %s, %acc_b : tensor<64x128xf32, #blocked>
      %last = arith.cmpi eq, %i, %nm1 : i32
      %lastm = tt.splat %last : i1 -> tensor<64x128xi1, #blocked>
      tt.store %wsp, %s2, %lastm : tensor<64x128x!tt.ptr<f32>, #blocked>
      tt.store %op, %acc_b : tensor<64x128x!tt.ptr<f32>, #blocked>
      scf.yield %s2 : tensor<64x128xf32, #blocked>
    }
    tt.return
  }
}
