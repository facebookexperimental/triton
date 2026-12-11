// RUN: triton-opt %s -split-input-file -tritongpu-remove-layout-conversions | FileCheck %s

// The first GEMM epilogue of remove-layout-conversions-tmem-epilogue.mlir, but
// before AccelerateMatmul: the accumulator is still a tt.dot result on an sm100
// target, so there is no tmem_load yet. The dot will become a tcgen05 MMA and
// the layouts chosen here persist, so the epilogue cost model applies: the
// chain and the reduction stay in the dot's layout.

#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [2, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked2 = #ttg.blocked<{sizePerThread = [4, 4], threadsPerWarp = [2, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked3 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [1, 4], order = [1, 0]}>
#blocked5 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [32, 1], warpsPerCTA = [2, 2], order = [0, 1]}>
#blocked9 = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [1, 32], warpsPerCTA = [4, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @dot_epilogue_before_accelerate_matmul
  // CHECK: tt.dot {{.*}} -> tensor<64x128xf32, #[[DOT:blocked[0-9]*]]>
  // CHECK-NOT: ttg.convert_layout {{.*}} : tensor<64x128xf32, #[[DOT]]> ->
  // CHECK: "tt.reduce"
  // CHECK: (tensor<64x128xf32, #[[DOT]]>) -> tensor<64xf32
  tt.func public @dot_epilogue_before_accelerate_matmul(%a: tensor<64x64xbf16, #ttg.dot_op<{opIdx = 0, parent = #blocked2}>>,
      %b: tensor<64x128xbf16, #ttg.dot_op<{opIdx = 1, parent = #blocked2}>>,
      %desc: !tt.tensordesc<64x128xbf16>, %desc2: !tt.tensordesc<64x128xf32>,
      %col_ptr: tensor<64x1x!tt.ptr<f32>, #blocked>, %row_ptr: tensor<1x128x!tt.ptr<f32>, #blocked3>,
      %row_mask: tensor<1x128xi1, #blocked>, %col_mask: tensor<64x1xi1, #blocked>,
      %out_ptr: tensor<64x1x!tt.ptr<f32>, #blocked5>, %row: i32, %col: i32) {
    %cst = arith.constant dense<0.000000e+00> : tensor<64x128xf32, #blocked>
    %zero = arith.constant dense<0.000000e+00> : tensor<64x128xf32, #blocked2>
    %acc = tt.dot %a, %b, %zero : tensor<64x64xbf16, #ttg.dot_op<{opIdx = 0, parent = #blocked2}>> * tensor<64x128xbf16, #ttg.dot_op<{opIdx = 1, parent = #blocked2}>> -> tensor<64x128xf32, #blocked2>
    %acc_bf = arith.truncf %acc : tensor<64x128xf32, #blocked2> to tensor<64x128xbf16, #blocked2>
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
    ^bb0(%p: f32, %q: f32):
      %sum = arith.addf %p, %q : f32
      tt.reduce.return %sum : f32
    }) : (tensor<64x128xf32, #blocked>) -> tensor<64xf32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %re = tt.expand_dims %r {axis = 1 : i32} : tensor<64xf32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<64x1xf32, #blocked>
    %rc = ttg.convert_layout %re : tensor<64x1xf32, #blocked> -> tensor<64x1xf32, #blocked5>
    tt.store %out_ptr, %rc : tensor<64x1x!tt.ptr<f32>, #blocked5>
    tt.return
  }
}

// -----

// On sm90 the dot never gets a TMEM accumulator, so the original cost model
// still decides (it converts the f32 tile before the reduction).

#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [2, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked2 = #ttg.blocked<{sizePerThread = [4, 4], threadsPerWarp = [2, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked3 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [1, 4], order = [1, 0]}>
#blocked5 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [32, 1], warpsPerCTA = [2, 2], order = [0, 1]}>
#blocked9 = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [1, 32], warpsPerCTA = [4, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @dot_epilogue_sm90_keeps_legacy_cost_model
  // CHECK: tt.descriptor_load {{.*}} : !tt.tensordesc<64x128xf32>
  // CHECK: ttg.convert_layout {{.*}} : tensor<64x128xf32, #{{.*}}> -> tensor<64x128xf32
  // CHECK: ttg.convert_layout {{.*}} : tensor<64x128xf32, #{{.*}}> -> tensor<64x128xf32
  // CHECK-NEXT: "tt.reduce"
  tt.func public @dot_epilogue_sm90_keeps_legacy_cost_model(%a: tensor<64x64xbf16, #ttg.dot_op<{opIdx = 0, parent = #blocked2}>>,
      %b: tensor<64x128xbf16, #ttg.dot_op<{opIdx = 1, parent = #blocked2}>>,
      %desc: !tt.tensordesc<64x128xbf16>, %desc2: !tt.tensordesc<64x128xf32>,
      %col_ptr: tensor<64x1x!tt.ptr<f32>, #blocked>, %row_ptr: tensor<1x128x!tt.ptr<f32>, #blocked3>,
      %row_mask: tensor<1x128xi1, #blocked>, %col_mask: tensor<64x1xi1, #blocked>,
      %out_ptr: tensor<64x1x!tt.ptr<f32>, #blocked5>, %row: i32, %col: i32) {
    %cst = arith.constant dense<0.000000e+00> : tensor<64x128xf32, #blocked>
    %zero = arith.constant dense<0.000000e+00> : tensor<64x128xf32, #blocked2>
    %acc = tt.dot %a, %b, %zero : tensor<64x64xbf16, #ttg.dot_op<{opIdx = 0, parent = #blocked2}>> * tensor<64x128xbf16, #ttg.dot_op<{opIdx = 1, parent = #blocked2}>> -> tensor<64x128xf32, #blocked2>
    %acc_bf = arith.truncf %acc : tensor<64x128xf32, #blocked2> to tensor<64x128xbf16, #blocked2>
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
    ^bb0(%p: f32, %q: f32):
      %sum = arith.addf %p, %q : f32
      tt.reduce.return %sum : f32
    }) : (tensor<64x128xf32, #blocked>) -> tensor<64xf32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %re = tt.expand_dims %r {axis = 1 : i32} : tensor<64xf32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<64x1xf32, #blocked>
    %rc = ttg.convert_layout %re : tensor<64x1xf32, #blocked> -> tensor<64x1xf32, #blocked5>
    tt.store %out_ptr, %rc : tensor<64x1x!tt.ptr<f32>, #blocked5>
    tt.return
  }
}
