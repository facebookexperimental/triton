// RUN: env TRITON_USE_META_WS=1 triton-opt %s -split-input-file -tritongpu-remove-layout-conversions | FileCheck %s
// release/3.8.x: without Meta autoWS the original cost model decides.
// RUN: triton-opt %s -split-input-file -tritongpu-remove-layout-conversions | FileCheck %s --check-prefix=NOMETAWS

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
  // NOMETAWS-LABEL: @dot_epilogue_before_accelerate_matmul
  // NOMETAWS: arith.select
  // NOMETAWS-NEXT: %[[TILE:.*]] = ttg.convert_layout {{.*}} : tensor<64x128xf32, {{.*}} -> tensor<64x128xf32,
  // NOMETAWS-NEXT: "tt.reduce"(%[[TILE]])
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

// -----

// A dot that AccelerateMatmul lowers to an MMAv2 (K = 8 is below the tcgen05
// minimum) never gets a TMEM accumulator, so the original cost model decides,
// as on sm90.

#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [2, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked2 = #ttg.blocked<{sizePerThread = [4, 4], threadsPerWarp = [2, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked3 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [1, 4], order = [1, 0]}>
#blocked5 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [32, 1], warpsPerCTA = [2, 2], order = [0, 1]}>
#blocked9 = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [1, 32], warpsPerCTA = [4, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @dot_epilogue_mmav2_fallback
  // CHECK: tt.descriptor_load {{.*}} : !tt.tensordesc<64x128xf32>
  // CHECK: ttg.convert_layout {{.*}} : tensor<64x128xf32, #{{.*}}> -> tensor<64x128xf32
  // CHECK: ttg.convert_layout {{.*}} : tensor<64x128xf32, #{{.*}}> -> tensor<64x128xf32
  // CHECK-NEXT: "tt.reduce"
  tt.func public @dot_epilogue_mmav2_fallback(%a: tensor<64x8xbf16, #ttg.dot_op<{opIdx = 0, parent = #blocked2}>>,
      %b: tensor<8x128xbf16, #ttg.dot_op<{opIdx = 1, parent = #blocked2}>>,
      %desc: !tt.tensordesc<64x128xbf16>, %desc2: !tt.tensordesc<64x128xf32>,
      %col_ptr: tensor<64x1x!tt.ptr<f32>, #blocked>, %row_ptr: tensor<1x128x!tt.ptr<f32>, #blocked3>,
      %row_mask: tensor<1x128xi1, #blocked>, %col_mask: tensor<64x1xi1, #blocked>,
      %out_ptr: tensor<64x1x!tt.ptr<f32>, #blocked5>, %row: i32, %col: i32) {
    %cst = arith.constant dense<0.000000e+00> : tensor<64x128xf32, #blocked>
    %zero = arith.constant dense<0.000000e+00> : tensor<64x128xf32, #blocked2>
    %acc = tt.dot %a, %b, %zero : tensor<64x8xbf16, #ttg.dot_op<{opIdx = 0, parent = #blocked2}>> * tensor<8x128xbf16, #ttg.dot_op<{opIdx = 1, parent = #blocked2}>> -> tensor<64x128xf32, #blocked2>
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

// A TMEM epilogue and an unrelated looped reduction in one function: the
// epilogue cost model applies only to the accumulator's chain, so the loop
// keeps the original model's layout (the @looped_reduction_carried_acc loop of
// remove-layout-conversions-tmem-epilogue.mlir, at 4 warps) and converts no
// 2x1024 tile per iteration.

#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [2, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked2 = #ttg.blocked<{sizePerThread = [4, 4], threadsPerWarp = [2, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked3 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [1, 4], order = [1, 0]}>
#blocked5 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [32, 1], warpsPerCTA = [2, 2], order = [0, 1]}>
#blocked9 = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [1, 32], warpsPerCTA = [4, 1], order = [1, 0]}>
#lr0 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [1, 4], order = [1, 0]}>
#lr1 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [1, 0]}>
#lr2 = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#lr3 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [0, 1]}>
#lr4 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [1, 4], order = [0, 1]}>
#lr5 = #ttg.blocked<{sizePerThread = [2, 1], threadsPerWarp = [1, 32], warpsPerCTA = [1, 4], order = [0, 1]}>
#lr6 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [2, 16], warpsPerCTA = [1, 4], order = [0, 1]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @dot_epilogue_and_looped_reduction
  // CHECK: tt.dot {{.*}} -> tensor<64x128xf32, #[[DOT:blocked[0-9]*]]>
  // CHECK-NOT: ttg.convert_layout {{.*}} : tensor<64x128xf32, #[[DOT]]> ->
  // CHECK: "tt.reduce"
  // CHECK: (tensor<64x128xf32, #[[DOT]]>) -> tensor<64xf32
  // CHECK: scf.for
  // CHECK-NOT: ttg.convert_layout {{.*}} : tensor<2x1024xf32
  // CHECK: scf.yield
  tt.func public @dot_epilogue_and_looped_reduction(%a: tensor<64x64xbf16, #ttg.dot_op<{opIdx = 0, parent = #blocked2}>>,
      %b: tensor<64x128xbf16, #ttg.dot_op<{opIdx = 1, parent = #blocked2}>>,
      %desc: !tt.tensordesc<64x128xbf16>, %desc2: !tt.tensordesc<64x128xf32>,
      %col_ptr: tensor<64x1x!tt.ptr<f32>, #blocked>, %row_ptr: tensor<1x128x!tt.ptr<f32>, #blocked3>,
      %row_mask: tensor<1x128xi1, #blocked>, %col_mask: tensor<64x1xi1, #blocked>,
      %out_ptr: tensor<64x1x!tt.ptr<f32>, #blocked5>, %row: i32, %col: i32, %lr_in_ptr0: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %lr_in_ptr1: !tt.ptr<i1> {tt.divisibility = 16 : i32}, %lr_out_ptr0: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %lr_ks0: i64, %lr_xnumel: i32, %lr_r0_numel: i32) {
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
    %lr_cst = arith.constant dense<0.000000e+00> : tensor<2x1024xbf16, #lr0>
    %lr_c1024_i32 = arith.constant 1024 : i32
    %lr_c0_i32 = arith.constant 0 : i32
    %lr_cst_0 = arith.constant dense<0> : tensor<2x1024xi8, #lr0>
    %lr_cst_1 = arith.constant dense<25> : tensor<1x1024xi32, #lr0>
    %lr_cst_2 = arith.constant dense<424> : tensor<2x1xi32, #lr1>
    %lr_cst_3 = arith.constant dense<424> : tensor<1x1024xi32, #lr0>
    %lr_c613_i64 = arith.constant 613 : i64
    %lr_c612_i64 = arith.constant 612 : i64
    %lr_cst_4 = arith.constant dense<0.000000e+00> : tensor<2x1024xf32, #lr0>
    %lr_cst_5 = arith.constant dense<25> : tensor<2x1xi32, #lr1>
    %lr_x1 = arith.constant dense<8> : tensor<2x1xi32, #lr1>
    %lr_cst_6 = arith.constant dense<200> : tensor<2x1xi32, #lr1>
    %lr_xmask = arith.constant dense<122600> : tensor<2x1xi32, #lr1>
    %lr_xoffset = arith.constant 2 : i32
    %lr_xoffset_7 = tt.get_program_id x : i32
    %lr_xoffset_8 = arith.muli %lr_xoffset_7, %lr_xoffset : i32
    %lr_xindex = tt.make_range {end = 2 : i32, start = 0 : i32} : tensor<2xi32, #lr2>
    %lr_xindex_9 = ttg.convert_layout %lr_xindex : tensor<2xi32, #lr2> -> tensor<2xi32, #ttg.slice<{dim = 1, parent = #lr3}>>
    %lr_xindex_10 = tt.expand_dims %lr_xindex_9 {axis = 1 : i32} : tensor<2xi32, #ttg.slice<{dim = 1, parent = #lr3}>> -> tensor<2x1xi32, #lr3>
    %lr_xindex_11 = ttg.convert_layout %lr_xindex_10 : tensor<2x1xi32, #lr3> -> tensor<2x1xi32, #lr1>
    %lr_xindex_12 = tt.splat %lr_xoffset_8 : i32 -> tensor<2x1xi32, #lr1>
    %lr_xindex_13 = arith.addi %lr_xindex_12, %lr_xindex_11 : tensor<2x1xi32, #lr1>
    %lr_xmask_14 = arith.cmpi slt, %lr_xindex_13, %lr_xmask : tensor<2x1xi32, #lr1>
    %lr_r0_base = tt.make_range {end = 1024 : i32, start = 0 : i32} : tensor<1024xi32, #lr2>
    %lr_r0_base_15 = ttg.convert_layout %lr_r0_base : tensor<1024xi32, #lr2> -> tensor<1024xi32, #ttg.slice<{dim = 0, parent = #lr4}>>
    %lr_r0_base_16 = tt.expand_dims %lr_r0_base_15 {axis = 0 : i32} : tensor<1024xi32, #ttg.slice<{dim = 0, parent = #lr4}>> -> tensor<1x1024xi32, #lr4>
    %lr_r0_index = ttg.convert_layout %lr_r0_base_16 : tensor<1x1024xi32, #lr4> -> tensor<1x1024xi32, #lr0>
    %lr_x2 = arith.divsi %lr_xindex_13, %lr_cst_6 : tensor<2x1xi32, #lr1>
    %lr_x4 = arith.remsi %lr_xindex_13, %lr_cst_6 : tensor<2x1xi32, #lr1>
    %lr_x1_17 = arith.divsi %lr_xindex_13, %lr_x1 : tensor<2x1xi32, #lr1>
    %lr_x1_18 = arith.remsi %lr_x1_17, %lr_cst_5 : tensor<2x1xi32, #lr1>
    %lr_r0_mask = tt.splat %lr_r0_numel : i32 -> tensor<1x1024xi32, #lr0>
    %lr_tmp0 = arith.addi %lr_ks0, %lr_c612_i64 : i64
    %lr_tmp0_19 = arith.divsi %lr_tmp0, %lr_c613_i64 : i64
    %lr_tmp0_20 = arith.extsi %lr_x2 : tensor<2x1xi32, #lr1> to tensor<2x1xi64, #lr1>
    %lr_tmp0_21 = tt.splat %lr_tmp0_19 : i64 -> tensor<2x1xi64, #lr1>
    %lr_tmp0_22 = arith.muli %lr_tmp0_20, %lr_tmp0_21 : tensor<2x1xi64, #lr1>
    %lr_tmp0_23 = tt.broadcast %lr_tmp0_22 : tensor<2x1xi64, #lr1> -> tensor<2x1024xi64, #lr1>
    %lr_tmp0_24 = ttg.convert_layout %lr_tmp0_23 : tensor<2x1024xi64, #lr1> -> tensor<2x1024xi64, #lr0>
    %lr_tmp1 = arith.trunci %lr_ks0 : i64 to i32
    %lr_tmp2 = tt.splat %lr_tmp1 : i32 -> tensor<2x1024xi32, #lr0>
    %lr_tmp3 = tt.broadcast %lr_x4 : tensor<2x1xi32, #lr1> -> tensor<2x1024xi32, #lr1>
    %lr_tmp3_25 = ttg.convert_layout %lr_tmp3 : tensor<2x1024xi32, #lr1> -> tensor<2x1024xi32, #lr0>
    %lr_tmp3_26 = arith.muli %lr_x2, %lr_cst_2 : tensor<2x1xi32, #lr1>
    %lr_tmp3_27 = arith.extsi %lr_tmp3_26 : tensor<2x1xi32, #lr1> to tensor<2x1xi64, #lr1>
    %lr_tmp3_28 = arith.muli %lr_tmp3_27, %lr_tmp0_21 : tensor<2x1xi64, #lr1>
    %lr_tmp3_29 = tt.broadcast %lr_tmp3_28 : tensor<2x1xi64, #lr1> -> tensor<2x1024xi64, #lr1>
    %lr_tmp3_30 = ttg.convert_layout %lr_tmp3_29 : tensor<2x1024xi64, #lr1> -> tensor<2x1024xi64, #lr0>
    %lr_tmp3_31 = tt.splat %lr_in_ptr0 : !tt.ptr<bf16> -> tensor<2x1024x!tt.ptr<bf16>, #lr0>
    %lr_tmp3_32 = tt.broadcast %lr_xmask_14 : tensor<2x1xi1, #lr1> -> tensor<2x1024xi1, #lr1>
    %lr__tmp11 = ttg.convert_layout %lr_tmp3_32 : tensor<2x1024xi1, #lr1> -> tensor<2x1024xi1, #lr0>
    %lr_tmp3_33 = ttg.convert_layout %lr_tmp3_32 : tensor<2x1024xi1, #lr1> -> tensor<2x1024xi1, #lr0>
    %lr_tmp5 = tt.broadcast %lr_x1_18 : tensor<2x1xi32, #lr1> -> tensor<2x1024xi32, #lr1>
    %lr_tmp5_34 = ttg.convert_layout %lr_tmp5 : tensor<2x1024xi32, #lr1> -> tensor<2x1024xi32, #lr0>
    %lr_tmp5_35 = arith.muli %lr_x2, %lr_cst_5 : tensor<2x1xi32, #lr1>
    %lr_tmp5_36 = arith.extsi %lr_tmp5_35 : tensor<2x1xi32, #lr1> to tensor<2x1xi64, #lr1>
    %lr_tmp5_37 = arith.muli %lr_tmp5_36, %lr_tmp0_21 : tensor<2x1xi64, #lr1>
    %lr_tmp5_38 = tt.broadcast %lr_tmp5_37 : tensor<2x1xi64, #lr1> -> tensor<2x1024xi64, #lr1>
    %lr_tmp5_39 = ttg.convert_layout %lr_tmp5_38 : tensor<2x1024xi64, #lr1> -> tensor<2x1024xi64, #lr0>
    %lr_tmp5_40 = tt.splat %lr_in_ptr1 : !tt.ptr<i1> -> tensor<2x1024x!tt.ptr<i1>, #lr0>
    %lr__tmp11_41 = scf.for %lr_arg6 = %lr_c0_i32 to %lr_r0_numel step %lr_c1024_i32 iter_args(%lr_arg7 = %lr_cst_4) -> (tensor<2x1024xf32, #lr0>)  : i32 {
      %lr_r0_index_45 = tt.splat %lr_arg6 : i32 -> tensor<1x1024xi32, #lr0>
      %lr_r0_index_46 = arith.addi %lr_r0_index_45, %lr_r0_index : tensor<1x1024xi32, #lr0>
      %lr_r0_mask_47 = arith.cmpi slt, %lr_r0_index_46, %lr_r0_mask : tensor<1x1024xi32, #lr0>
      %lr_tmp0_48 = arith.extsi %lr_r0_index_46 : tensor<1x1024xi32, #lr0> to tensor<1x1024xi64, #lr0>
      %lr_tmp0_49 = tt.broadcast %lr_tmp0_48 : tensor<1x1024xi64, #lr0> -> tensor<2x1024xi64, #lr0>
      %lr_tmp0_50 = arith.addi %lr_tmp0_49, %lr_tmp0_24 : tensor<2x1024xi64, #lr0>
      %lr_tmp0_51 = arith.trunci %lr_tmp0_50 : tensor<2x1024xi64, #lr0> to tensor<2x1024xi32, #lr0>
      %lr_tmp2_52 = arith.cmpi slt, %lr_tmp0_51, %lr_tmp2 : tensor<2x1024xi32, #lr0>
      %lr_tmp3_53 = arith.muli %lr_r0_index_46, %lr_cst_3 : tensor<1x1024xi32, #lr0>
      %lr_tmp3_54 = tt.broadcast %lr_tmp3_53 : tensor<1x1024xi32, #lr0> -> tensor<2x1024xi32, #lr0>
      %lr_tmp3_55 = arith.addi %lr_tmp3_25, %lr_tmp3_54 : tensor<2x1024xi32, #lr0>
      %lr_tmp3_56 = arith.extsi %lr_tmp3_55 : tensor<2x1024xi32, #lr0> to tensor<2x1024xi64, #lr0>
      %lr_tmp3_57 = arith.addi %lr_tmp3_56, %lr_tmp3_30 : tensor<2x1024xi64, #lr0>
      %lr_tmp3_58 = tt.addptr %lr_tmp3_31, %lr_tmp3_57 : tensor<2x1024x!tt.ptr<bf16>, #lr0>, tensor<2x1024xi64, #lr0>
      %lr_tmp3_59 = tt.broadcast %lr_r0_mask_47 : tensor<1x1024xi1, #lr0> -> tensor<2x1024xi1, #lr0>
      %lr_tmp3_60 = arith.andi %lr_tmp3_59, %lr_tmp2_52 : tensor<2x1024xi1, #lr0>
      %lr_tmp3_61 = arith.andi %lr_tmp3_60, %lr_tmp3_33 : tensor<2x1024xi1, #lr0>
      %lr_tmp3_62 = ttg.convert_layout %lr_tmp3_58 : tensor<2x1024x!tt.ptr<bf16>, #lr0> -> tensor<2x1024x!tt.ptr<bf16>, #lr5>
      %lr_tmp3_63 = ttg.convert_layout %lr_tmp3_61 : tensor<2x1024xi1, #lr0> -> tensor<2x1024xi1, #lr5>
      %lr_tmp3_64 = ttg.convert_layout %lr_cst : tensor<2x1024xbf16, #lr0> -> tensor<2x1024xbf16, #lr5>
      %lr_tmp3_65 = tt.load %lr_tmp3_62, %lr_tmp3_63, %lr_tmp3_64 evictionPolicy = evict_first : tensor<2x1024x!tt.ptr<bf16>, #lr5>
      %lr_tmp3_66 = ttg.convert_layout %lr_tmp3_65 : tensor<2x1024xbf16, #lr5> -> tensor<2x1024xbf16, #lr0>
      %lr_tmp3_67 = arith.extf %lr_tmp3_66 : tensor<2x1024xbf16, #lr0> to tensor<2x1024xf32, #lr0>
      %lr_tmp5_68 = arith.muli %lr_r0_index_46, %lr_cst_1 : tensor<1x1024xi32, #lr0>
      %lr_tmp5_69 = tt.broadcast %lr_tmp5_68 : tensor<1x1024xi32, #lr0> -> tensor<2x1024xi32, #lr0>
      %lr_tmp5_70 = arith.addi %lr_tmp5_34, %lr_tmp5_69 : tensor<2x1024xi32, #lr0>
      %lr_tmp5_71 = arith.extsi %lr_tmp5_70 : tensor<2x1024xi32, #lr0> to tensor<2x1024xi64, #lr0>
      %lr_tmp5_72 = arith.addi %lr_tmp5_71, %lr_tmp5_39 : tensor<2x1024xi64, #lr0>
      %lr_tmp5_73 = tt.addptr %lr_tmp5_40, %lr_tmp5_72 : tensor<2x1024x!tt.ptr<i1>, #lr0>, tensor<2x1024xi64, #lr0>
      %lr_tmp5_74 = tt.bitcast %lr_tmp5_73 : tensor<2x1024x!tt.ptr<i1>, #lr0> -> tensor<2x1024x!tt.ptr<i8>, #lr0>
      %lr_tmp5_75 = ttg.convert_layout %lr_tmp5_74 : tensor<2x1024x!tt.ptr<i8>, #lr0> -> tensor<2x1024x!tt.ptr<i8>, #lr0>
      %lr_tmp5_76 = ttg.convert_layout %lr_tmp3_61 : tensor<2x1024xi1, #lr0> -> tensor<2x1024xi1, #lr0>
      %lr_tmp5_77 = ttg.convert_layout %lr_cst_0 : tensor<2x1024xi8, #lr0> -> tensor<2x1024xi8, #lr0>
      %lr_tmp5_78 = tt.load %lr_tmp5_75, %lr_tmp5_76, %lr_tmp5_77 evictionPolicy = evict_last : tensor<2x1024x!tt.ptr<i8>, #lr0>
      %lr_tmp5_79 = arith.cmpi ne, %lr_tmp5_78, %lr_cst_0 : tensor<2x1024xi8, #lr0>
      %lr_tmp6 = arith.uitofp %lr_tmp5_79 : tensor<2x1024xi1, #lr0> to tensor<2x1024xf32, #lr0>
      %lr_tmp7 = arith.mulf %lr_tmp3_67, %lr_tmp6 : tensor<2x1024xf32, #lr0>
      %lr_tmp9 = arith.select %lr_tmp2_52, %lr_tmp7, %lr_cst_4 : tensor<2x1024xi1, #lr0>, tensor<2x1024xf32, #lr0>
      %lr_tmp12 = arith.addf %lr_arg7, %lr_tmp9 : tensor<2x1024xf32, #lr0>
      %lr__tmp11_80 = arith.andi %lr_tmp3_59, %lr__tmp11 : tensor<2x1024xi1, #lr0>
      %lr__tmp11_81 = arith.select %lr__tmp11_80, %lr_tmp12, %lr_arg7 : tensor<2x1024xi1, #lr0>, tensor<2x1024xf32, #lr0>
      scf.yield %lr__tmp11_81 : tensor<2x1024xf32, #lr0>
    }
    %lr_tmp11 = "tt.reduce"(%lr__tmp11_41) <{axis = 1 : i32, reduction_ordering = "unordered"}> ({
    ^bb0(%lr_tmp11_45: f32, %lr_tmp11_46: f32):
      %lr_tmp11_47 = arith.addf %lr_tmp11_45, %lr_tmp11_46 : f32
      tt.reduce.return %lr_tmp11_47 : f32
    }) : (tensor<2x1024xf32, #lr0>) -> tensor<2xf32, #ttg.slice<{dim = 1, parent = #lr0}>>
    %lr_tmp11_42 = ttg.convert_layout %lr_tmp11 : tensor<2xf32, #ttg.slice<{dim = 1, parent = #lr0}>> -> tensor<2xf32, #lr2>
    %lr_tmp11_43 = ttg.convert_layout %lr_tmp11_42 : tensor<2xf32, #lr2> -> tensor<2xf32, #ttg.slice<{dim = 1, parent = #lr3}>>
    %lr_tmp11_44 = tt.expand_dims %lr_tmp11_43 {axis = 1 : i32} : tensor<2xf32, #ttg.slice<{dim = 1, parent = #lr3}>> -> tensor<2x1xf32, #lr3>
    %lr_n0 = ttg.convert_layout %lr_tmp11_44 : tensor<2x1xf32, #lr3> -> tensor<2x1xf32, #lr1>
    %lr_n1 = tt.splat %lr_out_ptr0 : !tt.ptr<f32> -> tensor<2x1x!tt.ptr<f32>, #lr1>
    %lr_n2 = tt.addptr %lr_n1, %lr_xindex_13 : tensor<2x1x!tt.ptr<f32>, #lr1>, tensor<2x1xi32, #lr1>
    %lr_n3 = ttg.convert_layout %lr_n2 : tensor<2x1x!tt.ptr<f32>, #lr1> -> tensor<2x1x!tt.ptr<f32>, #lr6>
    %lr_n4 = ttg.convert_layout %lr_n0 : tensor<2x1xf32, #lr1> -> tensor<2x1xf32, #lr6>
    %lr_n5 = ttg.convert_layout %lr_xmask_14 : tensor<2x1xi1, #lr1> -> tensor<2x1xi1, #lr6>
    tt.store %lr_n3, %lr_n4, %lr_n5 : tensor<2x1x!tt.ptr<f32>, #lr6>
    tt.return
  }
}

// -----

// release/3.8.x only: its AccelerateMatmul lowers an fp6 (e2m3) scaled dot to a
// tcgen05 MMA (main decomposes it), so lowersToTcgen05MMA says yes and the
// epilogue keeps the dot's layout, as in the first case.

#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [2, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked2 = #ttg.blocked<{sizePerThread = [4, 4], threadsPerWarp = [2, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked3 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [1, 4], order = [1, 0]}>
#blocked5 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [32, 1], warpsPerCTA = [2, 2], order = [0, 1]}>
#blocked9 = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [1, 32], warpsPerCTA = [4, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @fp6_scaled_dot_epilogue
  // CHECK: tt.dot_scaled {{.*}} -> tensor<128x128xf32, #[[DOT:blocked[0-9]*]]>
  // CHECK-NOT: ttg.convert_layout {{.*}} : tensor<128x128xf32, #[[DOT]]> ->
  // CHECK: "tt.reduce"
  // CHECK: (tensor<128x128xf32, #[[DOT]]>) -> tensor<128xf32
  tt.func public @fp6_scaled_dot_epilogue(%a: tensor<128x64xi8, #blocked2>, %sa: tensor<128x2xi8, #blocked2>,
      %b: tensor<64x128xi8, #blocked2>, %sb: tensor<128x2xi8, #blocked2>,
      %desc: !tt.tensordesc<128x128xbf16>, %desc2: !tt.tensordesc<128x128xf32>,
      %col_ptr: tensor<128x1x!tt.ptr<f32>, #blocked>, %row_ptr: tensor<1x128x!tt.ptr<f32>, #blocked3>,
      %row_mask: tensor<1x128xi1, #blocked>, %col_mask: tensor<128x1xi1, #blocked>,
      %out_ptr: tensor<128x1x!tt.ptr<f32>, #blocked5>, %row: i32, %col: i32) {
    %cst = arith.constant dense<0.000000e+00> : tensor<128x128xf32, #blocked>
    %zero = arith.constant dense<0.000000e+00> : tensor<128x128xf32, #blocked2>
    %acc = tt.dot_scaled %a scale %sa, %b scale %sb, %zero lhs = e2m3 rhs = e2m3 {fastMath = false} : tensor<128x64xi8, #blocked2>, tensor<128x2xi8, #blocked2> * tensor<64x128xi8, #blocked2>, tensor<128x2xi8, #blocked2> -> tensor<128x128xf32, #blocked2>
    %acc_bf = arith.truncf %acc : tensor<128x128xf32, #blocked2> to tensor<128x128xbf16, #blocked2>
    %acc_bf_c = ttg.convert_layout %acc_bf : tensor<128x128xbf16, #blocked2> -> tensor<128x128xbf16, #blocked>
    %acc_f = arith.extf %acc_bf_c : tensor<128x128xbf16, #blocked> to tensor<128x128xf32, #blocked>
    %x = tt.descriptor_load %desc[%row, %col] : !tt.tensordesc<128x128xbf16> -> tensor<128x128xbf16, #blocked>
    %x_f = arith.extf %x : tensor<128x128xbf16, #blocked> to tensor<128x128xf32, #blocked>
    %y = tt.descriptor_load %desc2[%row, %col] : !tt.tensordesc<128x128xf32> -> tensor<128x128xf32, #blocked9>
    %y_c = ttg.convert_layout %y : tensor<128x128xf32, #blocked9> -> tensor<128x128xf32, #blocked>
    %colv = tt.load %col_ptr, %col_mask : tensor<128x1x!tt.ptr<f32>, #blocked>
    %rowv = tt.load %row_ptr : tensor<1x128x!tt.ptr<f32>, #blocked3>
    %s = arith.addf %x_f, %acc_f : tensor<128x128xf32, #blocked>
    %colb = tt.broadcast %colv : tensor<128x1xf32, #blocked> -> tensor<128x128xf32, #blocked>
    %t = arith.mulf %s, %colb : tensor<128x128xf32, #blocked>
    %rowc = ttg.convert_layout %rowv : tensor<1x128xf32, #blocked3> -> tensor<1x128xf32, #blocked>
    %rowb = tt.broadcast %rowc : tensor<1x128xf32, #blocked> -> tensor<128x128xf32, #blocked>
    %u = arith.mulf %t, %rowb : tensor<128x128xf32, #blocked>
    %v = arith.mulf %u, %y_c : tensor<128x128xf32, #blocked>
    %mr = tt.broadcast %row_mask : tensor<1x128xi1, #blocked> -> tensor<128x128xi1, #blocked>
    %mc = tt.broadcast %col_mask : tensor<128x1xi1, #blocked> -> tensor<128x128xi1, #blocked>
    %m = arith.andi %mr, %mc : tensor<128x128xi1, #blocked>
    %w = arith.select %m, %v, %cst : tensor<128x128xi1, #blocked>, tensor<128x128xf32, #blocked>
    %r = "tt.reduce"(%w) <{axis = 1 : i32}> ({
    ^bb0(%p: f32, %q: f32):
      %sum = arith.addf %p, %q : f32
      tt.reduce.return %sum : f32
    }) : (tensor<128x128xf32, #blocked>) -> tensor<128xf32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %re = tt.expand_dims %r {axis = 1 : i32} : tensor<128xf32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<128x1xf32, #blocked>
    %rc = ttg.convert_layout %re : tensor<128x1xf32, #blocked> -> tensor<128x1xf32, #blocked5>
    tt.store %out_ptr, %rc : tensor<128x1x!tt.ptr<f32>, #blocked5>
    tt.return
  }
}
