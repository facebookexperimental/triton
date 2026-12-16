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

// A looped reduction (no TMEM accumulator) carries a [2, 1024] f32
// accumulator across the loop. The body must not convert the 2x1024 f32 tile on
// every iteration (reduced from an Inductor reduction kernel).
// CHECK-LABEL: @looped_reduction_carried_acc
// CHECK: scf.for
// CHECK-NOT: ttg.convert_layout {{.*}} : tensor<2x1024xf32
// CHECK: scf.yield
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [1, 16], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [32, 1], warpsPerCTA = [16, 1], order = [1, 0]}>
#blocked2 = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [16], order = [0]}>
#blocked3 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [32, 1], warpsPerCTA = [16, 1], order = [0, 1]}>
#blocked4 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [1, 16], order = [0, 1]}>
#blocked5 = #ttg.blocked<{sizePerThread = [2, 1], threadsPerWarp = [1, 32], warpsPerCTA = [1, 16], order = [0, 1]}>
#blocked6 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [2, 16], warpsPerCTA = [1, 16], order = [0, 1]}>
module attributes {"ttg.cluster-dim-x" = 1 : i32, "ttg.cluster-dim-y" = 1 : i32, "ttg.cluster-dim-z" = 1 : i32, ttg.early_tma_store_lowering = true, ttg.min_reg_auto_ws = 24 : i32, "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 16 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32, ttg.use_meta_ws = false} {
  tt.func public @looped_reduction_carried_acc(%in_ptr0: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %in_ptr1: !tt.ptr<i1> {tt.divisibility = 16 : i32}, %out_ptr0: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %ks0: i64, %xnumel: i32, %r0_numel: i32) attributes {noinline = false} {
    %cst = arith.constant dense<0.000000e+00> : tensor<2x1024xbf16, #blocked>
    %c1024_i32 = arith.constant 1024 : i32
    %c0_i32 = arith.constant 0 : i32
    %cst_0 = arith.constant dense<0> : tensor<2x1024xi8, #blocked>
    %cst_1 = arith.constant dense<25> : tensor<1x1024xi32, #blocked>
    %cst_2 = arith.constant dense<424> : tensor<2x1xi32, #blocked1>
    %cst_3 = arith.constant dense<424> : tensor<1x1024xi32, #blocked>
    %c613_i64 = arith.constant 613 : i64
    %c612_i64 = arith.constant 612 : i64
    %cst_4 = arith.constant dense<0.000000e+00> : tensor<2x1024xf32, #blocked>
    %cst_5 = arith.constant dense<25> : tensor<2x1xi32, #blocked1>
    %x1 = arith.constant dense<8> : tensor<2x1xi32, #blocked1>
    %cst_6 = arith.constant dense<200> : tensor<2x1xi32, #blocked1>
    %xmask = arith.constant dense<122600> : tensor<2x1xi32, #blocked1>
    %xoffset = arith.constant 2 : i32
    %xoffset_7 = tt.get_program_id x : i32
    %xoffset_8 = arith.muli %xoffset_7, %xoffset : i32
    %xindex = tt.make_range {end = 2 : i32, start = 0 : i32} : tensor<2xi32, #blocked2>
    %xindex_9 = ttg.convert_layout %xindex : tensor<2xi32, #blocked2> -> tensor<2xi32, #ttg.slice<{dim = 1, parent = #blocked3}>>
    %xindex_10 = tt.expand_dims %xindex_9 {axis = 1 : i32} : tensor<2xi32, #ttg.slice<{dim = 1, parent = #blocked3}>> -> tensor<2x1xi32, #blocked3>
    %xindex_11 = ttg.convert_layout %xindex_10 : tensor<2x1xi32, #blocked3> -> tensor<2x1xi32, #blocked1>
    %xindex_12 = tt.splat %xoffset_8 : i32 -> tensor<2x1xi32, #blocked1>
    %xindex_13 = arith.addi %xindex_12, %xindex_11 : tensor<2x1xi32, #blocked1>
    %xmask_14 = arith.cmpi slt, %xindex_13, %xmask : tensor<2x1xi32, #blocked1>
    %r0_base = tt.make_range {end = 1024 : i32, start = 0 : i32} : tensor<1024xi32, #blocked2>
    %r0_base_15 = ttg.convert_layout %r0_base : tensor<1024xi32, #blocked2> -> tensor<1024xi32, #ttg.slice<{dim = 0, parent = #blocked4}>>
    %r0_base_16 = tt.expand_dims %r0_base_15 {axis = 0 : i32} : tensor<1024xi32, #ttg.slice<{dim = 0, parent = #blocked4}>> -> tensor<1x1024xi32, #blocked4>
    %r0_index = ttg.convert_layout %r0_base_16 : tensor<1x1024xi32, #blocked4> -> tensor<1x1024xi32, #blocked>
    %x2 = arith.divsi %xindex_13, %cst_6 : tensor<2x1xi32, #blocked1>
    %x4 = arith.remsi %xindex_13, %cst_6 : tensor<2x1xi32, #blocked1>
    %x1_17 = arith.divsi %xindex_13, %x1 : tensor<2x1xi32, #blocked1>
    %x1_18 = arith.remsi %x1_17, %cst_5 : tensor<2x1xi32, #blocked1>
    %r0_mask = tt.splat %r0_numel : i32 -> tensor<1x1024xi32, #blocked>
    %tmp0 = arith.addi %ks0, %c612_i64 : i64
    %tmp0_19 = arith.divsi %tmp0, %c613_i64 : i64
    %tmp0_20 = arith.extsi %x2 : tensor<2x1xi32, #blocked1> to tensor<2x1xi64, #blocked1>
    %tmp0_21 = tt.splat %tmp0_19 : i64 -> tensor<2x1xi64, #blocked1>
    %tmp0_22 = arith.muli %tmp0_20, %tmp0_21 : tensor<2x1xi64, #blocked1>
    %tmp0_23 = tt.broadcast %tmp0_22 : tensor<2x1xi64, #blocked1> -> tensor<2x1024xi64, #blocked1>
    %tmp0_24 = ttg.convert_layout %tmp0_23 : tensor<2x1024xi64, #blocked1> -> tensor<2x1024xi64, #blocked>
    %tmp1 = arith.trunci %ks0 : i64 to i32
    %tmp2 = tt.splat %tmp1 : i32 -> tensor<2x1024xi32, #blocked>
    %tmp3 = tt.broadcast %x4 : tensor<2x1xi32, #blocked1> -> tensor<2x1024xi32, #blocked1>
    %tmp3_25 = ttg.convert_layout %tmp3 : tensor<2x1024xi32, #blocked1> -> tensor<2x1024xi32, #blocked>
    %tmp3_26 = arith.muli %x2, %cst_2 : tensor<2x1xi32, #blocked1>
    %tmp3_27 = arith.extsi %tmp3_26 : tensor<2x1xi32, #blocked1> to tensor<2x1xi64, #blocked1>
    %tmp3_28 = arith.muli %tmp3_27, %tmp0_21 : tensor<2x1xi64, #blocked1>
    %tmp3_29 = tt.broadcast %tmp3_28 : tensor<2x1xi64, #blocked1> -> tensor<2x1024xi64, #blocked1>
    %tmp3_30 = ttg.convert_layout %tmp3_29 : tensor<2x1024xi64, #blocked1> -> tensor<2x1024xi64, #blocked>
    %tmp3_31 = tt.splat %in_ptr0 : !tt.ptr<bf16> -> tensor<2x1024x!tt.ptr<bf16>, #blocked>
    %tmp3_32 = tt.broadcast %xmask_14 : tensor<2x1xi1, #blocked1> -> tensor<2x1024xi1, #blocked1>
    %_tmp11 = ttg.convert_layout %tmp3_32 : tensor<2x1024xi1, #blocked1> -> tensor<2x1024xi1, #blocked>
    %tmp3_33 = ttg.convert_layout %tmp3_32 : tensor<2x1024xi1, #blocked1> -> tensor<2x1024xi1, #blocked>
    %tmp5 = tt.broadcast %x1_18 : tensor<2x1xi32, #blocked1> -> tensor<2x1024xi32, #blocked1>
    %tmp5_34 = ttg.convert_layout %tmp5 : tensor<2x1024xi32, #blocked1> -> tensor<2x1024xi32, #blocked>
    %tmp5_35 = arith.muli %x2, %cst_5 : tensor<2x1xi32, #blocked1>
    %tmp5_36 = arith.extsi %tmp5_35 : tensor<2x1xi32, #blocked1> to tensor<2x1xi64, #blocked1>
    %tmp5_37 = arith.muli %tmp5_36, %tmp0_21 : tensor<2x1xi64, #blocked1>
    %tmp5_38 = tt.broadcast %tmp5_37 : tensor<2x1xi64, #blocked1> -> tensor<2x1024xi64, #blocked1>
    %tmp5_39 = ttg.convert_layout %tmp5_38 : tensor<2x1024xi64, #blocked1> -> tensor<2x1024xi64, #blocked>
    %tmp5_40 = tt.splat %in_ptr1 : !tt.ptr<i1> -> tensor<2x1024x!tt.ptr<i1>, #blocked>
    %_tmp11_41 = scf.for %arg6 = %c0_i32 to %r0_numel step %c1024_i32 iter_args(%arg7 = %cst_4) -> (tensor<2x1024xf32, #blocked>)  : i32 {
      %r0_index_45 = tt.splat %arg6 : i32 -> tensor<1x1024xi32, #blocked>
      %r0_index_46 = arith.addi %r0_index_45, %r0_index : tensor<1x1024xi32, #blocked>
      %r0_mask_47 = arith.cmpi slt, %r0_index_46, %r0_mask : tensor<1x1024xi32, #blocked>
      %tmp0_48 = arith.extsi %r0_index_46 : tensor<1x1024xi32, #blocked> to tensor<1x1024xi64, #blocked>
      %tmp0_49 = tt.broadcast %tmp0_48 : tensor<1x1024xi64, #blocked> -> tensor<2x1024xi64, #blocked>
      %tmp0_50 = arith.addi %tmp0_49, %tmp0_24 : tensor<2x1024xi64, #blocked>
      %tmp0_51 = arith.trunci %tmp0_50 : tensor<2x1024xi64, #blocked> to tensor<2x1024xi32, #blocked>
      %tmp2_52 = arith.cmpi slt, %tmp0_51, %tmp2 : tensor<2x1024xi32, #blocked>
      %tmp3_53 = arith.muli %r0_index_46, %cst_3 : tensor<1x1024xi32, #blocked>
      %tmp3_54 = tt.broadcast %tmp3_53 : tensor<1x1024xi32, #blocked> -> tensor<2x1024xi32, #blocked>
      %tmp3_55 = arith.addi %tmp3_25, %tmp3_54 : tensor<2x1024xi32, #blocked>
      %tmp3_56 = arith.extsi %tmp3_55 : tensor<2x1024xi32, #blocked> to tensor<2x1024xi64, #blocked>
      %tmp3_57 = arith.addi %tmp3_56, %tmp3_30 : tensor<2x1024xi64, #blocked>
      %tmp3_58 = tt.addptr %tmp3_31, %tmp3_57 : tensor<2x1024x!tt.ptr<bf16>, #blocked>, tensor<2x1024xi64, #blocked>
      %tmp3_59 = tt.broadcast %r0_mask_47 : tensor<1x1024xi1, #blocked> -> tensor<2x1024xi1, #blocked>
      %tmp3_60 = arith.andi %tmp3_59, %tmp2_52 : tensor<2x1024xi1, #blocked>
      %tmp3_61 = arith.andi %tmp3_60, %tmp3_33 : tensor<2x1024xi1, #blocked>
      %tmp3_62 = ttg.convert_layout %tmp3_58 : tensor<2x1024x!tt.ptr<bf16>, #blocked> -> tensor<2x1024x!tt.ptr<bf16>, #blocked5>
      %tmp3_63 = ttg.convert_layout %tmp3_61 : tensor<2x1024xi1, #blocked> -> tensor<2x1024xi1, #blocked5>
      %tmp3_64 = ttg.convert_layout %cst : tensor<2x1024xbf16, #blocked> -> tensor<2x1024xbf16, #blocked5>
      %tmp3_65 = tt.load %tmp3_62, %tmp3_63, %tmp3_64 {cachePolicy = #tt.cache_policy<cache_modifier = none, eviction_policy = evict_first>} : tensor<2x1024x!tt.ptr<bf16>, #blocked5>
      %tmp3_66 = ttg.convert_layout %tmp3_65 : tensor<2x1024xbf16, #blocked5> -> tensor<2x1024xbf16, #blocked>
      %tmp3_67 = arith.extf %tmp3_66 : tensor<2x1024xbf16, #blocked> to tensor<2x1024xf32, #blocked>
      %tmp5_68 = arith.muli %r0_index_46, %cst_1 : tensor<1x1024xi32, #blocked>
      %tmp5_69 = tt.broadcast %tmp5_68 : tensor<1x1024xi32, #blocked> -> tensor<2x1024xi32, #blocked>
      %tmp5_70 = arith.addi %tmp5_34, %tmp5_69 : tensor<2x1024xi32, #blocked>
      %tmp5_71 = arith.extsi %tmp5_70 : tensor<2x1024xi32, #blocked> to tensor<2x1024xi64, #blocked>
      %tmp5_72 = arith.addi %tmp5_71, %tmp5_39 : tensor<2x1024xi64, #blocked>
      %tmp5_73 = tt.addptr %tmp5_40, %tmp5_72 : tensor<2x1024x!tt.ptr<i1>, #blocked>, tensor<2x1024xi64, #blocked>
      %tmp5_74 = tt.bitcast %tmp5_73 : tensor<2x1024x!tt.ptr<i1>, #blocked> -> tensor<2x1024x!tt.ptr<i8>, #blocked>
      %tmp5_75 = ttg.convert_layout %tmp5_74 : tensor<2x1024x!tt.ptr<i8>, #blocked> -> tensor<2x1024x!tt.ptr<i8>, #blocked>
      %tmp5_76 = ttg.convert_layout %tmp3_61 : tensor<2x1024xi1, #blocked> -> tensor<2x1024xi1, #blocked>
      %tmp5_77 = ttg.convert_layout %cst_0 : tensor<2x1024xi8, #blocked> -> tensor<2x1024xi8, #blocked>
      %tmp5_78 = tt.load %tmp5_75, %tmp5_76, %tmp5_77 {cachePolicy = #tt.cache_policy<cache_modifier = none, eviction_policy = evict_last>} : tensor<2x1024x!tt.ptr<i8>, #blocked>
      %tmp5_79 = arith.cmpi ne, %tmp5_78, %cst_0 : tensor<2x1024xi8, #blocked>
      %tmp6 = arith.uitofp %tmp5_79 : tensor<2x1024xi1, #blocked> to tensor<2x1024xf32, #blocked>
      %tmp7 = arith.mulf %tmp3_67, %tmp6 : tensor<2x1024xf32, #blocked>
      %tmp9 = arith.select %tmp2_52, %tmp7, %cst_4 : tensor<2x1024xi1, #blocked>, tensor<2x1024xf32, #blocked>
      %tmp12 = arith.addf %arg7, %tmp9 : tensor<2x1024xf32, #blocked>
      %_tmp11_80 = arith.andi %tmp3_59, %_tmp11 : tensor<2x1024xi1, #blocked>
      %_tmp11_81 = arith.select %_tmp11_80, %tmp12, %arg7 : tensor<2x1024xi1, #blocked>, tensor<2x1024xf32, #blocked>
      scf.yield %_tmp11_81 : tensor<2x1024xf32, #blocked>
    }
    %tmp11 = "tt.reduce"(%_tmp11_41) <{axis = 1 : i32, reduction_ordering = "unordered"}> ({
    ^bb0(%tmp11_45: f32, %tmp11_46: f32):
      %tmp11_47 = arith.addf %tmp11_45, %tmp11_46 : f32
      tt.reduce.return %tmp11_47 : f32
    }) : (tensor<2x1024xf32, #blocked>) -> tensor<2xf32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %tmp11_42 = ttg.convert_layout %tmp11 : tensor<2xf32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<2xf32, #blocked2>
    %tmp11_43 = ttg.convert_layout %tmp11_42 : tensor<2xf32, #blocked2> -> tensor<2xf32, #ttg.slice<{dim = 1, parent = #blocked3}>>
    %tmp11_44 = tt.expand_dims %tmp11_43 {axis = 1 : i32} : tensor<2xf32, #ttg.slice<{dim = 1, parent = #blocked3}>> -> tensor<2x1xf32, #blocked3>
    %0 = ttg.convert_layout %tmp11_44 : tensor<2x1xf32, #blocked3> -> tensor<2x1xf32, #blocked1>
    %1 = tt.splat %out_ptr0 : !tt.ptr<f32> -> tensor<2x1x!tt.ptr<f32>, #blocked1>
    %2 = tt.addptr %1, %xindex_13 : tensor<2x1x!tt.ptr<f32>, #blocked1>, tensor<2x1xi32, #blocked1>
    %3 = ttg.convert_layout %2 : tensor<2x1x!tt.ptr<f32>, #blocked1> -> tensor<2x1x!tt.ptr<f32>, #blocked6>
    %4 = ttg.convert_layout %0 : tensor<2x1xf32, #blocked1> -> tensor<2x1xf32, #blocked6>
    %5 = ttg.convert_layout %xmask_14 : tensor<2x1xi1, #blocked1> -> tensor<2x1xi1, #blocked6>
    tt.store %3, %4, %5 : tensor<2x1x!tt.ptr<f32>, #blocked6>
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

// -----

// A persistent reduction (no TMEM accumulator) scales an [8, 128] f32 tile by a
// broadcast [1, 128] row, reduced from an Inductor norm kernel. Converting the
// row is 8x cheaper than converting the tile into the row's layout.
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [1, 2], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [32, 1], warpsPerCTA = [2, 1], order = [1, 0]}>
#blocked2 = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [2], order = [0]}>
#blocked3 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [32, 1], warpsPerCTA = [2, 1], order = [0, 1]}>
#blocked4 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [1, 2], order = [0, 1]}>
#blocked5 = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [2, 16], warpsPerCTA = [2, 1], order = [1, 0]}>
#blocked6 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [8, 4], warpsPerCTA = [1, 2], order = [0, 1]}>
#blocked7 = #ttg.blocked<{sizePerThread = [1, 2], threadsPerWarp = [1, 32], warpsPerCTA = [1, 2], order = [1, 0]}>
module attributes {"ttg.cluster-dim-x" = 1 : i32, "ttg.cluster-dim-y" = 1 : i32, "ttg.cluster-dim-z" = 1 : i32, "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 2 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32, ttg.use_meta_ws = false} {
  // CHECK-LABEL: @tile_times_broadcast_row
  // CHECK-NOT: ttg.convert_layout {{.*}} : tensor<8x128xf32
  // CHECK: ttg.convert_layout {{.*}} : tensor<1x128xf32
  // CHECK-NOT: ttg.convert_layout {{.*}} : tensor<8x128xf32
  // CHECK: tt.return
  tt.func public @tile_times_broadcast_row(%in_out_ptr0: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %in_ptr0: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %in_ptr1: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %in_ptr2: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %in_ptr3: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %out_ptr1: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %xnumel: i32 {tt.divisibility = 16 : i32}, %r0_numel: i32 {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %cst = arith.constant dense<0.000000e+00> : tensor<8x128xbf16, #blocked>
    %cst_0 = arith.constant dense<1.280000e+02> : tensor<8x1xf32, #blocked1>
    %cst_1 = arith.constant dense<0.000000e+00> : tensor<8x128xf32, #blocked>
    %cst_2 = arith.constant dense<128> : tensor<8x1xi32, #blocked1>
    %xmask = arith.constant dense<733312> : tensor<8x1xi32, #blocked1>
    %xoffset = arith.constant 8 : i32
    %xoffset_3 = tt.get_program_id x : i32
    %xoffset_4 = arith.muli %xoffset_3, %xoffset : i32
    %xindex = tt.make_range {end = 8 : i32, start = 0 : i32} : tensor<8xi32, #blocked2>
    %xindex_5 = ttg.convert_layout %xindex : tensor<8xi32, #blocked2> -> tensor<8xi32, #ttg.slice<{dim = 1, parent = #blocked3}>>
    %xindex_6 = tt.expand_dims %xindex_5 {axis = 1 : i32} : tensor<8xi32, #ttg.slice<{dim = 1, parent = #blocked3}>> -> tensor<8x1xi32, #blocked3>
    %xindex_7 = ttg.convert_layout %xindex_6 : tensor<8x1xi32, #blocked3> -> tensor<8x1xi32, #blocked1>
    %xindex_8 = tt.splat %xoffset_4 : i32 -> tensor<8x1xi32, #blocked1>
    %xindex_9 = arith.addi %xindex_8, %xindex_7 : tensor<8x1xi32, #blocked1>
    %xmask_10 = arith.cmpi slt, %xindex_9, %xmask : tensor<8x1xi32, #blocked1>
    %r0_index = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32, #blocked2>
    %r0_index_11 = ttg.convert_layout %r0_index : tensor<128xi32, #blocked2> -> tensor<128xi32, #ttg.slice<{dim = 0, parent = #blocked4}>>
    %r0_index_12 = tt.expand_dims %r0_index_11 {axis = 0 : i32} : tensor<128xi32, #ttg.slice<{dim = 0, parent = #blocked4}>> -> tensor<1x128xi32, #blocked4>
    %tmp13 = ttg.convert_layout %r0_index_12 : tensor<1x128xi32, #blocked4> -> tensor<1x128xi32, #blocked>
    %tmp0 = ttg.convert_layout %r0_index_12 : tensor<1x128xi32, #blocked4> -> tensor<1x128xi32, #blocked>
    %tmp0_13 = arith.muli %xindex_9, %cst_2 : tensor<8x1xi32, #blocked1>
    %tmp0_14 = tt.broadcast %tmp0 : tensor<1x128xi32, #blocked> -> tensor<8x128xi32, #blocked>
    %tmp0_15 = tt.broadcast %tmp0_13 : tensor<8x1xi32, #blocked1> -> tensor<8x128xi32, #blocked1>
    %tmp0_16 = ttg.convert_layout %tmp0_15 : tensor<8x128xi32, #blocked1> -> tensor<8x128xi32, #blocked>
    %tmp0_17 = arith.addi %tmp0_14, %tmp0_16 : tensor<8x128xi32, #blocked>
    %tmp0_18 = tt.splat %in_ptr0 : !tt.ptr<bf16> -> tensor<8x128x!tt.ptr<bf16>, #blocked>
    %tmp0_19 = tt.addptr %tmp0_18, %tmp0_17 : tensor<8x128x!tt.ptr<bf16>, #blocked>, tensor<8x128xi32, #blocked>
    %tmp0_20 = tt.broadcast %xmask_10 : tensor<8x1xi1, #blocked1> -> tensor<8x128xi1, #blocked1>
    %tmp19 = ttg.convert_layout %tmp0_20 : tensor<8x128xi1, #blocked1> -> tensor<8x128xi1, #blocked>
    %tmp7 = ttg.convert_layout %tmp0_20 : tensor<8x128xi1, #blocked1> -> tensor<8x128xi1, #blocked>
    %tmp1 = ttg.convert_layout %tmp0_20 : tensor<8x128xi1, #blocked1> -> tensor<8x128xi1, #blocked>
    %tmp0_21 = ttg.convert_layout %tmp0_20 : tensor<8x128xi1, #blocked1> -> tensor<8x128xi1, #blocked>
    %tmp0_22 = ttg.convert_layout %tmp0_19 : tensor<8x128x!tt.ptr<bf16>, #blocked> -> tensor<8x128x!tt.ptr<bf16>, #blocked5>
    %tmp0_23 = ttg.convert_layout %tmp0_21 : tensor<8x128xi1, #blocked> -> tensor<8x128xi1, #blocked5>
    %tmp0_24 = ttg.convert_layout %cst : tensor<8x128xbf16, #blocked> -> tensor<8x128xbf16, #blocked5>
    %tmp0_25 = tt.load %tmp0_22, %tmp0_23, %tmp0_24 {cachePolicy = #tt.cache_policy<cache_modifier = none, eviction_policy = evict_first>} : tensor<8x128x!tt.ptr<bf16>, #blocked5>
    %tmp0_26 = ttg.convert_layout %tmp0_25 : tensor<8x128xbf16, #blocked5> -> tensor<8x128xbf16, #blocked>
    %tmp0_27 = arith.extf %tmp0_26 : tensor<8x128xbf16, #blocked> to tensor<8x128xf32, #blocked>
    %tmp1_28 = tt.splat %in_ptr1 : !tt.ptr<bf16> -> tensor<8x128x!tt.ptr<bf16>, #blocked>
    %tmp1_29 = tt.addptr %tmp1_28, %tmp0_17 : tensor<8x128x!tt.ptr<bf16>, #blocked>, tensor<8x128xi32, #blocked>
    %tmp1_30 = ttg.convert_layout %tmp1_29 : tensor<8x128x!tt.ptr<bf16>, #blocked> -> tensor<8x128x!tt.ptr<bf16>, #blocked5>
    %tmp1_31 = ttg.convert_layout %tmp1 : tensor<8x128xi1, #blocked> -> tensor<8x128xi1, #blocked5>
    %tmp1_32 = ttg.convert_layout %cst : tensor<8x128xbf16, #blocked> -> tensor<8x128xbf16, #blocked5>
    %tmp1_33 = tt.load %tmp1_30, %tmp1_31, %tmp1_32 {cachePolicy = #tt.cache_policy<cache_modifier = none, eviction_policy = evict_first>} : tensor<8x128x!tt.ptr<bf16>, #blocked5>
    %tmp1_34 = ttg.convert_layout %tmp1_33 : tensor<8x128xbf16, #blocked5> -> tensor<8x128xbf16, #blocked>
    %tmp1_35 = arith.extf %tmp1_34 : tensor<8x128xbf16, #blocked> to tensor<8x128xf32, #blocked>
    %tmp11 = tt.splat %in_ptr2 : !tt.ptr<f32> -> tensor<8x1x!tt.ptr<f32>, #blocked1>
    %tmp11_36 = tt.addptr %tmp11, %xindex_9 : tensor<8x1x!tt.ptr<f32>, #blocked1>, tensor<8x1xi32, #blocked1>
    %tmp11_37 = ttg.convert_layout %tmp11_36 : tensor<8x1x!tt.ptr<f32>, #blocked1> -> tensor<8x1x!tt.ptr<f32>, #blocked6>
    %tmp11_38 = ttg.convert_layout %xmask_10 : tensor<8x1xi1, #blocked1> -> tensor<8x1xi1, #blocked6>
    %tmp11_39 = tt.load %tmp11_37, %tmp11_38 {cachePolicy = #tt.cache_policy<cache_modifier = none, eviction_policy = evict_last>} : tensor<8x1x!tt.ptr<f32>, #blocked6>
    %tmp11_40 = ttg.convert_layout %tmp11_39 : tensor<8x1xf32, #blocked6> -> tensor<8x1xf32, #blocked1>
    %tmp13_41 = tt.splat %in_ptr3 : !tt.ptr<f32> -> tensor<1x128x!tt.ptr<f32>, #blocked>
    %tmp13_42 = tt.addptr %tmp13_41, %tmp13 : tensor<1x128x!tt.ptr<f32>, #blocked>, tensor<1x128xi32, #blocked>
    %tmp13_43 = ttg.convert_layout %tmp13_42 : tensor<1x128x!tt.ptr<f32>, #blocked> -> tensor<1x128x!tt.ptr<f32>, #blocked7>
    %tmp13_44 = tt.load %tmp13_43 {cachePolicy = #tt.cache_policy<cache_modifier = none, eviction_policy = evict_last>} : tensor<1x128x!tt.ptr<f32>, #blocked7>
    %tmp13_45 = ttg.convert_layout %tmp13_44 : tensor<1x128xf32, #blocked7> -> tensor<1x128xf32, #blocked>
    %tmp2 = arith.addf %tmp0_27, %tmp1_35 : tensor<8x128xf32, #blocked>
    %tmp4 = arith.mulf %tmp2, %tmp2 : tensor<8x128xf32, #blocked>
    %tmp7_46 = arith.select %tmp7, %tmp4, %cst_1 : tensor<8x128xi1, #blocked>, tensor<8x128xf32, #blocked>
    %tmp8 = "tt.reduce"(%tmp7_46) <{axis = 1 : i32, reduction_ordering = "unordered"}> ({
    ^bb0(%tmp8_59: f32, %tmp8_60: f32):
      %tmp8_61 = arith.addf %tmp8_59, %tmp8_60 : f32
      tt.reduce.return %tmp8_61 : f32
    }) : (tensor<8x128xf32, #blocked>) -> tensor<8xf32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %tmp8_47 = ttg.convert_layout %tmp8 : tensor<8xf32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<8xf32, #blocked2>
    %tmp8_48 = ttg.convert_layout %tmp8_47 : tensor<8xf32, #blocked2> -> tensor<8xf32, #ttg.slice<{dim = 1, parent = #blocked3}>>
    %tmp8_49 = tt.expand_dims %tmp8_48 {axis = 1 : i32} : tensor<8xf32, #ttg.slice<{dim = 1, parent = #blocked3}>> -> tensor<8x1xf32, #blocked3>
    %tmp10 = ttg.convert_layout %tmp8_49 : tensor<8x1xf32, #blocked3> -> tensor<8x1xf32, #blocked1>
    %tmp10_50 = arith.divf %tmp10, %cst_0 : tensor<8x1xf32, #blocked1>
    %tmp12 = tt.broadcast %tmp11_40 : tensor<8x1xf32, #blocked1> -> tensor<8x128xf32, #blocked1>
    %tmp12_51 = ttg.convert_layout %tmp12 : tensor<8x128xf32, #blocked1> -> tensor<8x128xf32, #blocked>
    %tmp12_52 = arith.mulf %tmp2, %tmp12_51 : tensor<8x128xf32, #blocked>
    %tmp14 = tt.broadcast %tmp13_45 : tensor<1x128xf32, #blocked> -> tensor<8x128xf32, #blocked>
    %tmp14_53 = arith.mulf %tmp12_52, %tmp14 : tensor<8x128xf32, #blocked>
    %tmp19_54 = arith.select %tmp19, %tmp14_53, %cst_1 : tensor<8x128xi1, #blocked>, tensor<8x128xf32, #blocked>
    %tmp20 = "tt.reduce"(%tmp19_54) <{axis = 1 : i32, reduction_ordering = "unordered"}> ({
    ^bb0(%tmp20_59: f32, %tmp20_60: f32):
      %tmp20_61 = arith.addf %tmp20_59, %tmp20_60 : f32
      tt.reduce.return %tmp20_61 : f32
    }) : (tensor<8x128xf32, #blocked>) -> tensor<8xf32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %tmp20_55 = ttg.convert_layout %tmp20 : tensor<8xf32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<8xf32, #blocked2>
    %tmp20_56 = ttg.convert_layout %tmp20_55 : tensor<8xf32, #blocked2> -> tensor<8xf32, #ttg.slice<{dim = 1, parent = #blocked3}>>
    %tmp20_57 = tt.expand_dims %tmp20_56 {axis = 1 : i32} : tensor<8xf32, #ttg.slice<{dim = 1, parent = #blocked3}>> -> tensor<8x1xf32, #blocked3>
    %tmp21 = ttg.convert_layout %tmp20_57 : tensor<8x1xf32, #blocked3> -> tensor<8x1xf32, #blocked1>
    %tmp21_58 = arith.divf %tmp21, %cst_0 : tensor<8x1xf32, #blocked1>
    %0 = tt.splat %in_out_ptr0 : !tt.ptr<f32> -> tensor<8x1x!tt.ptr<f32>, #blocked1>
    %1 = tt.addptr %0, %xindex_9 : tensor<8x1x!tt.ptr<f32>, #blocked1>, tensor<8x1xi32, #blocked1>
    %2 = ttg.convert_layout %1 : tensor<8x1x!tt.ptr<f32>, #blocked1> -> tensor<8x1x!tt.ptr<f32>, #blocked6>
    %3 = ttg.convert_layout %tmp10_50 : tensor<8x1xf32, #blocked1> -> tensor<8x1xf32, #blocked6>
    %4 = ttg.convert_layout %xmask_10 : tensor<8x1xi1, #blocked1> -> tensor<8x1xi1, #blocked6>
    tt.store %2, %3, %4 : tensor<8x1x!tt.ptr<f32>, #blocked6>
    %5 = tt.splat %out_ptr1 : !tt.ptr<bf16> -> tensor<8x1x!tt.ptr<bf16>, #blocked1>
    %6 = tt.addptr %5, %xindex_9 : tensor<8x1x!tt.ptr<bf16>, #blocked1>, tensor<8x1xi32, #blocked1>
    %7 = arith.truncf %tmp21_58 : tensor<8x1xf32, #blocked1> to tensor<8x1xbf16, #blocked1>
    %8 = ttg.convert_layout %6 : tensor<8x1x!tt.ptr<bf16>, #blocked1> -> tensor<8x1x!tt.ptr<bf16>, #blocked6>
    %9 = ttg.convert_layout %7 : tensor<8x1xbf16, #blocked1> -> tensor<8x1xbf16, #blocked6>
    %10 = ttg.convert_layout %xmask_10 : tensor<8x1xi1, #blocked1> -> tensor<8x1xi1, #blocked6>
    tt.store %8, %9, %10 : tensor<8x1x!tt.ptr<bf16>, #blocked6>
    tt.return
  }
}


