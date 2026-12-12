// RUN: triton-opt %s -split-input-file --allocate-shared-memory --convert-triton-gpu-to-llvm='compute-capability=100 ptx-version=88' | FileCheck %s
// RUN: env TRITON_DISABLE_REDUCE_SCATTER=1 triton-opt %s -split-input-file --allocate-shared-memory --convert-triton-gpu-to-llvm='compute-capability=100 ptx-version=88' | FileCheck %s --check-prefix=OFF

// Lanes and warps both run along the reduced axis, and every thread holds 32
// independent outputs (one per row).
#rows = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [1, 4], order = [1, 0]}>
#out = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {

// The partial sums go through shared memory for the cross-warp step, so the
// warp step reduce-scatters them over the two highest lane bits (16 + 8
// shuffles, each lane keeping 8 outputs) and finishes the other three bits with
// the butterfly (8 x 3): 48 shuffles instead of 32 outputs x 5 lane bits = 160.
// CHECK-LABEL: llvm.func {{.*}}@reduce_scatter_cross_warp(
// CHECK-COUNT-48: nvvm.shfl.sync bfly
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

// Integer and min/max warp reductions keep the target's warp-reduce path
// (redux.sync here); the scatter only replaces shuffle butterflies.
// CHECK-LABEL: llvm.func {{.*}}@reduce_scatter_skips_redux(
// CHECK: nvvm.redux.sync
// CHECK-NOT: nvvm.shfl.sync
// CHECK: st.shared
// OFF-LABEL: llvm.func {{.*}}@reduce_scatter_skips_redux(
// OFF: nvvm.redux.sync
tt.func @reduce_scatter_skips_redux(%arg0: tensor<32x128xi32, #rows>, %p: !tt.ptr<i32>) {
  %0 = "tt.reduce"(%arg0) ({
  ^bb0(%a: i32, %b: i32):
    %s = arith.addi %a, %b : i32
    tt.reduce.return %s : i32
  }) {axis = 1 : i32} : (tensor<32x128xi32, #rows>) -> tensor<32xi32, #ttg.slice<{dim = 1, parent = #rows}>>
  %ps = tt.splat %p : !tt.ptr<i32> -> tensor<32x!tt.ptr<i32>, #ttg.slice<{dim = 1, parent = #rows}>>
  tt.store %ps, %0 : tensor<32x!tt.ptr<i32>, #ttg.slice<{dim = 1, parent = #rows}>>
  tt.return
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

// -----

// A convert that moves the outputs between CTAs is not folded: the reduction
// scratch only holds this CTA's outputs, so the convert keeps its cluster sync.
#src = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [1, 4], order = [1, 0], CGALayout = [[1, 0]]}>
#bcast = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0], CGALayout = [[0]]}>
module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
// CHECK-LABEL: llvm.func {{.*}}@reduce_no_fold_across_ctas(
// CHECK: nvvm.cluster.arrive
// CHECK: nvvm.cluster.wait
// OFF-LABEL: llvm.func {{.*}}@reduce_no_fold_across_ctas(
// OFF: nvvm.cluster.arrive
// OFF: nvvm.cluster.wait
tt.func @reduce_no_fold_across_ctas(%arg0: tensor<64x128xf32, #src>, %p: !tt.ptr<f32>) {
  %0 = "tt.reduce"(%arg0) ({
  ^bb0(%a: f32, %b: f32):
    %s = arith.addf %a, %b : f32
    tt.reduce.return %s : f32
  }) {axis = 1 : i32} : (tensor<64x128xf32, #src>) -> tensor<64xf32, #ttg.slice<{dim = 1, parent = #src}>>
  %1 = ttg.convert_layout %0 : tensor<64xf32, #ttg.slice<{dim = 1, parent = #src}>> -> tensor<64xf32, #bcast>
  %ps = tt.splat %p : !tt.ptr<f32> -> tensor<64x!tt.ptr<f32>, #bcast>
  %r = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #bcast>
  %pp = tt.addptr %ps, %r : tensor<64x!tt.ptr<f32>, #bcast>, tensor<64xi32, #bcast>
  tt.store %pp, %1 : tensor<64x!tt.ptr<f32>, #bcast>
  tt.return
}
}
