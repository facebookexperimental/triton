// RUN: triton-opt %s --allocate-shared-memory --convert-triton-gpu-to-llvm='compute-capability=100 ptx-version=88' | FileCheck %s
// RUN: env TRITON_DISABLE_REDUCE_SCATTER=1 triton-opt %s --allocate-shared-memory --convert-triton-gpu-to-llvm='compute-capability=100 ptx-version=88' | FileCheck %s --check-prefix=OFF

// Lanes and warps both run along the reduced axis, and every thread holds 32
// independent outputs (one per row).
#rows = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [1, 4], order = [1, 0]}>
#out = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {

// The partial sums go through shared memory for the cross-warp step, so the
// warp step reduce-scatters them: 16 + 8 + 4 + 2 + 1 = 31 shuffles instead of
// 32 outputs x 5 lane bits = 160, each lane keeping one output.
// CHECK-LABEL: llvm.func {{.*}}@reduce_scatter_cross_warp(
// CHECK-COUNT-31: nvvm.shfl.sync bfly
// CHECK-NOT: nvvm.shfl.sync
// CHECK: st.shared
// CHECK: nvvm.barrier
// OFF-LABEL: llvm.func {{.*}}@reduce_scatter_cross_warp(
// OFF-COUNT-160: nvvm.shfl.sync bfly
// OFF-NOT: nvvm.shfl.sync
// OFF: st.shared
// OFF: nvvm.barrier
tt.func private @reduce_scatter_cross_warp(%arg0: tensor<32x128xf32, #rows>) -> tensor<32xf32, #ttg.slice<{dim = 1, parent = #rows}>> {
  %0 = "tt.reduce"(%arg0) ({
  ^bb0(%a: f32, %b: f32):
    %s = arith.addf %a, %b : f32
    tt.reduce.return %s : f32
  }) {axis = 1 : i32} : (tensor<32x128xf32, #rows>) -> tensor<32xf32, #ttg.slice<{dim = 1, parent = #rows}>>
  tt.return %0 : tensor<32xf32, #ttg.slice<{dim = 1, parent = #rows}>>
}

// A convert_layout as the only user of the result folds into the final read
// of the reduction scratch: the values are loaded once, straight into #out,
// with no second shared-memory round trip for the convert. Without the fold
// every thread loads all 32 outputs (slice layout) and the convert stores
// them back to shared memory and loads them again.
// CHECK-LABEL: llvm.func {{.*}}@reduce_fold_convert(
// CHECK: nvvm.barrier
// CHECK: nvvm.barrier
// CHECK: llvm.load {{.*}} : !llvm.ptr<3> -> f32
// CHECK-NOT: !llvm.ptr<3>
// CHECK-NOT: st.shared
// CHECK-NOT: nvvm.barrier
// CHECK: llvm.return
// OFF-LABEL: llvm.func {{.*}}@reduce_fold_convert(
// OFF: nvvm.barrier
// OFF: nvvm.barrier
// OFF-COUNT-32: llvm.load {{.*}} : !llvm.ptr<3> -> f32
// OFF: st.shared
// OFF: nvvm.barrier
// OFF: llvm.return
tt.func private @reduce_fold_convert(%arg0: tensor<32x128xf32, #rows>) -> tensor<32xf32, #out> {
  %0 = "tt.reduce"(%arg0) ({
  ^bb0(%a: f32, %b: f32):
    %s = arith.addf %a, %b : f32
    tt.reduce.return %s : f32
  }) {axis = 1 : i32} : (tensor<32x128xf32, #rows>) -> tensor<32xf32, #ttg.slice<{dim = 1, parent = #rows}>>
  %1 = ttg.convert_layout %0 : tensor<32xf32, #ttg.slice<{dim = 1, parent = #rows}>> -> tensor<32xf32, #out>
  tt.return %1 : tensor<32xf32, #out>
}

tt.func @anchor(%ptr: !llvm.ptr, %arg0: tensor<32x128xf32, #rows>) {
  %0 = tt.call @reduce_scatter_cross_warp(%arg0) : (tensor<32x128xf32, #rows>) -> tensor<32xf32, #ttg.slice<{dim = 1, parent = #rows}>>
  %1 = builtin.unrealized_conversion_cast %0 : tensor<32xf32, #ttg.slice<{dim = 1, parent = #rows}>> to !llvm.struct<(f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32)>
  llvm.store volatile %1, %ptr : !llvm.struct<(f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32)>, !llvm.ptr
  %2 = tt.call @reduce_fold_convert(%arg0) : (tensor<32x128xf32, #rows>) -> tensor<32xf32, #out>
  %3 = builtin.unrealized_conversion_cast %2 : tensor<32xf32, #out> to !llvm.struct<(f32)>
  llvm.store volatile %3, %ptr : !llvm.struct<(f32)>, !llvm.ptr
  tt.return
}
}
