// RUN: triton-opt %s --split-input-file | FileCheck %s --check-prefix=TTG
// RUN: triton-opt %s --split-input-file --allocate-shared-memory --convert-triton-amdgpu-to-llvm=gfx-arch=gfx1250 --convert-builtin-func-to-llvm | FileCheck %s --check-prefix=LLVM
// RUN: triton-opt %s --split-input-file --allocate-shared-memory --convert-triton-amdgpu-to-llvm=gfx-arch=gfx1250 --convert-builtin-func-to-llvm --canonicalize --cse | FileCheck %s --check-prefix=FOLD

#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.cluster-dim-x" = 4 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // TTG-LABEL: tdm_fused_explicit_multicast
  // LLVM-LABEL: tdm_fused_explicit_multicast
  // FOLD-LABEL: tdm_fused_explicit_multicast
  tt.func public @tdm_fused_explicit_multicast(
      %a: !tt.tensordesc<64x64xf16, #shared>,
      %b: !tt.tensordesc<64x64xf16, #shared>,
      %da: !ttg.memdesc<64x64xf16, #shared, #smem, mutable>,
      %db: !ttg.memdesc<64x64xf16, #shared, #smem, mutable>,
      %mask_a: i32, %mask_b: i32) {
    // TTG: amdg.async_tdm_fused_copy_global_to_local
    // TTG-SAME: multicast %{{.*}}, %{{.*}}
    // LLVM: llvm.or %{{.*}}, %arg4 : i32
    // LLVM: llvm.or %{{.*}}, %arg5 : i32
    // LLVM: "llvm.amdgcn.tensor.load.to.lds"
    // LLVM-NOT: "llvm.amdgcn.tensor.load.to.lds"
    // FOLD: "llvm.amdgcn.tensor.load.to.lds"
    %0 = amdg.async_tdm_fused_copy_global_to_local %a, %b into %da, %db multicast %mask_a, %mask_b {warp_used_hints = array<i32: 3, 12>} : !tt.tensordesc<64x64xf16, #shared>, !tt.tensordesc<64x64xf16, #shared> -> !ttg.memdesc<64x64xf16, #shared, #smem, mutable>, !ttg.memdesc<64x64xf16, #shared, #smem, mutable>
    tt.return
  }
}

// -----

#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0], CGALayout = [[0, 1], [0, 0]]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 4 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // TTG-LABEL: tdm_fused_distributed_explicit_multicast
  // LLVM-LABEL: tdm_fused_distributed_explicit_multicast
  // FOLD-LABEL: tdm_fused_distributed_explicit_multicast
  tt.func public @tdm_fused_distributed_explicit_multicast(
      %a: !tt.tensordesc<64x64xf16, #shared>,
      %b: !tt.tensordesc<64x64xf16, #shared>,
      %da: !ttg.memdesc<64x64xf16, #shared, #smem, mutable>,
      %db: !ttg.memdesc<64x64xf16, #shared, #smem, mutable>,
      %mask_a: i32, %mask_b: i32) {
    // Explicit masks replace the inferred {0,2}/{1,3} recipient groups while
    // the layout still determines the per-CTA column partition.
    // TTG: amdg.async_tdm_fused_copy_global_to_local
    // TTG-SAME: multicast %{{.*}}, %{{.*}}
    // LLVM: rocdl.cluster.workgroup.id.x
    // LLVM: llvm.or %{{.*}}, %arg4 : i32
    // LLVM: llvm.or %{{.*}}, %arg5 : i32
    // LLVM: "llvm.amdgcn.tensor.load.to.lds"
    // LLVM-NOT: "llvm.amdgcn.tensor.load.to.lds"
    // FOLD: rocdl.cluster.workgroup.id.x
    // FOLD: llvm.getelementptr
    // FOLD: "llvm.amdgcn.tensor.load.to.lds"
    %0 = amdg.async_tdm_fused_copy_global_to_local %a, %b into %da, %db multicast %mask_a, %mask_b {warp_used_hints = array<i32: 3, 12>} : !tt.tensordesc<64x64xf16, #shared>, !tt.tensordesc<64x64xf16, #shared> -> !ttg.memdesc<64x64xf16, #shared, #smem, mutable>, !ttg.memdesc<64x64xf16, #shared, #smem, mutable>
    tt.return
  }
}

// -----

#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // TTG-LABEL: tdm_manual_hints_stay_separate
  // LLVM-LABEL: tdm_manual_hints_stay_separate
  tt.func public @tdm_manual_hints_stay_separate(
      %arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32},
      %arg1: !tt.ptr<f16> {tt.divisibility = 16 : i32}) {
    %c_shape = arith.constant 128 : i32
    %c_stride0 = arith.constant 128 : i64
    %c_stride1 = arith.constant 1 : i64
    %c0 = arith.constant 0 : i32
    %pred = arith.constant 1 : i32
    %desc0_base = tt.make_tensor_descriptor %arg0, [%c_shape, %c_shape], [%c_stride0, %c_stride1] : !tt.ptr<f16>, !tt.tensordesc<64x64xf16, #shared>
    %desc1_base = tt.make_tensor_descriptor %arg1, [%c_shape, %c_shape], [%c_stride0, %c_stride1] : !tt.ptr<f16>, !tt.tensordesc<64x64xf16, #shared>
    %desc0 = amdg.update_tensor_descriptor %desc0_base add_offsets = [%c0, %c0] pred = %pred : !tt.tensordesc<64x64xf16, #shared>
    %desc1 = amdg.update_tensor_descriptor %desc1_base add_offsets = [%c0, %c0] pred = %pred : !tt.tensordesc<64x64xf16, #shared>
    %dst0 = ttg.local_alloc : () -> !ttg.memdesc<64x64xf16, #shared, #smem, mutable>
    %dst1 = ttg.local_alloc : () -> !ttg.memdesc<64x64xf16, #shared, #smem, mutable>

    // Explicit hints on regular copies do not request implicit fusion.
    // TTG-NOT: amdg.async_tdm_fused_copy_global_to_local
    // TTG: amdg.async_tdm_copy_global_to_local
    // TTG-SAME: warp_used_hint = 3 : i32
    // TTG: amdg.async_tdm_copy_global_to_local
    // TTG-SAME: warp_used_hint = 12 : i32
    // TTG-NOT: amdg.async_tdm_fused_copy_global_to_local
    // LLVM: "llvm.amdgcn.tensor.load.to.lds"
    // LLVM: "llvm.amdgcn.tensor.load.to.lds"
    // LLVM-NOT: "llvm.amdgcn.tensor.load.to.lds"
    %0 = amdg.async_tdm_copy_global_to_local %desc0 into %dst0 {warp_used_hint = 3 : i32} : !tt.tensordesc<64x64xf16, #shared> -> !ttg.memdesc<64x64xf16, #shared, #smem, mutable>
    %1 = amdg.async_tdm_copy_global_to_local %desc1 into %dst1 {warp_used_hint = 12 : i32} : !tt.tensordesc<64x64xf16, #shared> -> !ttg.memdesc<64x64xf16, #shared, #smem, mutable>
    tt.return
  }
}

// -----

#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // TTG-LABEL: tdm_fused_fold_position
  // LLVM-LABEL: tdm_fused_fold_position
  // FOLD-LABEL: llvm.func @tdm_fused_fold_position
  tt.func public @tdm_fused_fold_position(
      %desc: !tt.tensordesc<32x32xf16, #shared>,
      %offset: i32,
      %da: !ttg.memdesc<32x32xf16, #shared, #smem, mutable>,
      %db: !ttg.memdesc<32x32xf16, #shared, #smem, mutable>) {
    %c0 = arith.constant 0 : i32
    // Share the positioned descriptor between two destinations. Its address
    // must not be updated/repacked before the copy stamps its LDS address.
    // The dynamic offset retains the signed descriptor-update semantics.
    // FOLD-NOT: llvm.bitcast
    // FOLD: llvm.sext %arg1 : i32 to i64
    // FOLD-NOT: llvm.bitcast
    // FOLD: llvm.ptrtoint
    // FOLD: llvm.call_intrinsic "llvm.amdgcn.tensor.load.to.lds"
    %positioned = amdg.update_tensor_descriptor %desc add_offsets = [%c0, %offset] : !tt.tensordesc<32x32xf16, #shared>
    %0 = amdg.async_tdm_fused_copy_global_to_local %positioned, %positioned into %da, %db {warp_used_hints = array<i32: 1, 2>} : !tt.tensordesc<32x32xf16, #shared>, !tt.tensordesc<32x32xf16, #shared> -> !ttg.memdesc<32x32xf16, #shared, #smem, mutable>, !ttg.memdesc<32x32xf16, #shared, #smem, mutable>
    tt.return
  }
}

// -----

#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // TTG-LABEL: tdm_fused_scalar_address_selection
  // LLVM-LABEL: tdm_fused_scalar_address_selection
  // FOLD-LABEL: llvm.func @tdm_fused_scalar_address_selection
  tt.func public @tdm_fused_scalar_address_selection(
      %a: !tt.tensordesc<32x32xf16, #shared>,
      %b: !tt.tensordesc<32x32xf16, #shared>,
      %row_a: i32, %row_b: i32, %k: i32,
      %da: !ttg.memdesc<32x32xf16, #shared, #smem, mutable>,
      %db: !ttg.memdesc<32x32xf16, #shared, #smem, mutable>) {
    // Each member's address ends with the same add of the inner offset %k,
    // after its other offsets. Group 0 is selected per field, the global
    // address as one i64, and is never bitcast. In a K loop LLVM can then
    // hoist each member's invariant base address and factor the common
    // advance out of the selection. Signed extension preserves negative
    // descriptor-position updates.
    // FOLD-NOT: llvm.bitcast
    // FOLD: llvm.sext %arg2 : i32 to i64
    // FOLD: %[[K:.*]] = llvm.sext %arg4 : i32 to i64
    // FOLD: %[[K_ELEMS:.*]] = llvm.mul %[[K]], {{.*}} : i64
    // FOLD: %[[K_BYTES:.*]] = llvm.mul %[[K_ELEMS]], {{.*}} : i64
    // FOLD: llvm.add {{.*}}, %[[K_BYTES]] : i64
    // FOLD: llvm.sext %arg3 : i32 to i64
    // FOLD: llvm.add {{.*}}, %[[K_BYTES]] : i64
    // FOLD-NOT: : i1, vector<4xi32>
    // FOLD: llvm.select {{.*}} : i1, i64
    // FOLD-NOT: : i1, vector<4xi32>
    // FOLD: llvm.select {{.*}} : i1, vector<8xi32>
    // FOLD-NOT: llvm.bitcast
    // FOLD: llvm.call_intrinsic "llvm.amdgcn.tensor.load.to.lds"
    %ad = amdg.update_tensor_descriptor %a add_offsets = [%row_a, %k] : !tt.tensordesc<32x32xf16, #shared>
    %bd = amdg.update_tensor_descriptor %b add_offsets = [%row_b, %k] : !tt.tensordesc<32x32xf16, #shared>
    %0 = amdg.async_tdm_fused_copy_global_to_local %ad, %bd into %da, %db {warp_used_hints = array<i32: 3, 12>} : !tt.tensordesc<32x32xf16, #shared>, !tt.tensordesc<32x32xf16, #shared> -> !ttg.memdesc<32x32xf16, #shared, #smem, mutable>, !ttg.memdesc<32x32xf16, #shared, #smem, mutable>
    tt.return
  }
}

// -----

#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // TTG-LABEL: tdm_fused_heterogeneous_members
  // LLVM-LABEL: tdm_fused_heterogeneous_members
  tt.func public @tdm_fused_heterogeneous_members(
      %a: !tt.tensordesc<64x64xf16, #shared>,
      %b: !tt.tensordesc<32x32xf32, #shared>,
      %c: !tt.tensordesc<128x16xf16, #shared>,
      %da: !ttg.memdesc<64x64xf16, #shared, #smem, mutable>,
      %db: !ttg.memdesc<32x32xf32, #shared, #smem, mutable>,
      %dc: !ttg.memdesc<128x16xf16, #shared, #smem, mutable>) {
    // Hints may leave warps unused, and members may differ in shape and type.
    // TTG: amdg.async_tdm_fused_copy_global_to_local
    // TTG-SAME: warp_used_hints = array<i32: 1, 2, 4>
    // LLVM: "llvm.amdgcn.tensor.load.to.lds"
    // LLVM-NOT: "llvm.amdgcn.tensor.load.to.lds"
    %0 = amdg.async_tdm_fused_copy_global_to_local %a, %b, %c into %da, %db, %dc {warp_used_hints = array<i32: 1, 2, 4>} : !tt.tensordesc<64x64xf16, #shared>, !tt.tensordesc<32x32xf32, #shared>, !tt.tensordesc<128x16xf16, #shared> -> !ttg.memdesc<64x64xf16, #shared, #smem, mutable>, !ttg.memdesc<32x32xf32, #shared, #smem, mutable>, !ttg.memdesc<128x16xf16, #shared, #smem, mutable>
    tt.return
  }
}

// -----

#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // TTG-LABEL: tdm_explicit_fused
  // LLVM-LABEL: tdm_explicit_fused
  tt.func public @tdm_explicit_fused(
      %arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32},
      %arg1: !tt.ptr<f16> {tt.divisibility = 16 : i32}) {
    %c_shape = arith.constant 128 : i32
    %c_stride0 = arith.constant 128 : i64
    %c_stride1 = arith.constant 1 : i64
    %c0 = arith.constant 0 : i32
    %pred = arith.constant 1 : i32
    %desc0_base = tt.make_tensor_descriptor %arg0, [%c_shape, %c_shape], [%c_stride0, %c_stride1] : !tt.ptr<f16>, !tt.tensordesc<64x64xf16, #shared>
    %desc1_base = tt.make_tensor_descriptor %arg1, [%c_shape, %c_shape], [%c_stride0, %c_stride1] : !tt.ptr<f16>, !tt.tensordesc<64x64xf16, #shared>
    %desc0 = amdg.update_tensor_descriptor %desc0_base add_offsets = [%c0, %c0] pred = %pred : !tt.tensordesc<64x64xf16, #shared>
    %desc1 = amdg.update_tensor_descriptor %desc1_base add_offsets = [%c0, %c0] pred = %pred : !tt.tensordesc<64x64xf16, #shared>
    %dst0 = ttg.local_alloc : () -> !ttg.memdesc<64x64xf16, #shared, #smem, mutable>
    %dst1 = ttg.local_alloc : () -> !ttg.memdesc<64x64xf16, #shared, #smem, mutable>

    // TTG: amdg.async_tdm_fused_copy_global_to_local
    // TTG-SAME: warp_used_hints = array<i32: 3, 12>
    // TTG-NOT: amdg.async_tdm_copy_global_to_local
    // LLVM: "llvm.amdgcn.tensor.load.to.lds"
    // LLVM-NOT: "llvm.amdgcn.tensor.load.to.lds"
    %0 = amdg.async_tdm_fused_copy_global_to_local %desc0, %desc1 into %dst0, %dst1 {warp_used_hints = array<i32: 3, 12>} : !tt.tensordesc<64x64xf16, #shared>, !tt.tensordesc<64x64xf16, #shared> -> !ttg.memdesc<64x64xf16, #shared, #smem, mutable>, !ttg.memdesc<64x64xf16, #shared, #smem, mutable>
    tt.return
  }
}

// -----

#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // TTG-LABEL: tdm_fused_scope_cache_policy
  // LLVM-LABEL: tdm_fused_scope_cache_policy
  tt.func public @tdm_fused_scope_cache_policy(
    %desc0: !tt.tensordesc<64x64xf16, #shared>,
    %desc1: !tt.tensordesc<64x64xf16, #shared>,
    %dst0: !ttg.memdesc<64x64xf16, #shared, #smem, mutable>,
    %dst1: !ttg.memdesc<64x64xf16, #shared, #smem, mutable>
  ) {
    // TTG: amdg.async_tdm_fused_copy_global_to_local
    // TTG-SAME: cachePolicy = #amdg.cache_policy_gfx12<temporal = none>, scope = 3 : i32
    // LLVM-DAG: %[[AUX:.*]] = llvm.mlir.constant(25 : i32) : i32
    // LLVM: "llvm.amdgcn.tensor.load.to.lds"(%{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %[[AUX]])
    %0 = amdg.async_tdm_fused_copy_global_to_local %desc0, %desc1 into %dst0, %dst1 {warp_used_hints = array<i32: 3, 12>, cachePolicy = #amdg.cache_policy_gfx12<temporal = none>, scope = 3 : i32} : !tt.tensordesc<64x64xf16, #shared>, !tt.tensordesc<64x64xf16, #shared> -> !ttg.memdesc<64x64xf16, #shared, #smem, mutable>, !ttg.memdesc<64x64xf16, #shared, #smem, mutable>
    tt.return
  }
}

// -----

#desc = #ttg.padded_shared<[64:+8] {order = [1, 0], shape = [32, 64]}>
#alloc = #ttg.padded_shared<[64:+8] {order = [1, 0], shape = [256, 64]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // TTG-LABEL: tdm_explicit_fused_padded_row_slices
  // LLVM-LABEL: tdm_explicit_fused_padded_row_slices
  tt.func public @tdm_explicit_fused_padded_row_slices(
      %arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32},
      %arg1: !tt.ptr<f16> {tt.divisibility = 16 : i32}) {
    %c_rows = arith.constant 32 : i32
    %c_cols = arith.constant 64 : i32
    %c_stride0 = arith.constant 64 : i64
    %c_stride1 = arith.constant 1 : i64
    %desc0 = tt.make_tensor_descriptor %arg0, [%c_rows, %c_cols], [%c_stride0, %c_stride1] : !tt.ptr<f16>, !tt.tensordesc<32x64xf16, #desc>
    %desc1 = tt.make_tensor_descriptor %arg1, [%c_rows, %c_cols], [%c_stride0, %c_stride1] : !tt.ptr<f16>, !tt.tensordesc<32x64xf16, #desc>
    // [64:+8] pads each subview origin before adding the per-warp offset:
    // rows 64 and 160 start at elements 4608 and 11520, respectively.
    // LLVM: %[[SMEM:.*]] = llvm.mlir.addressof @global_smem
    // LLVM-DAG: %[[INTERVAL:.*]] = llvm.mlir.constant(6 : i32) : i32
    // LLVM-DAG: %[[PADDING:.*]] = llvm.mlir.constant(3 : i32) : i32
    %alloc = ttg.local_alloc : () -> !ttg.memdesc<256x64xf16, #alloc, #smem, mutable>
    %dst0 = ttg.memdesc_subslice %alloc[64, 0] : !ttg.memdesc<256x64xf16, #alloc, #smem, mutable> -> !ttg.memdesc<32x64xf16, #alloc, #smem, mutable, 256x64>
    %dst1 = ttg.memdesc_subslice %alloc[160, 0] : !ttg.memdesc<256x64xf16, #alloc, #smem, mutable> -> !ttg.memdesc<32x64xf16, #alloc, #smem, mutable, 256x64>
    // LLVM: %[[CHUNKS0:.*]] = llvm.lshr %[[OFFSET0:.*]], %[[INTERVAL]] : i32
    // LLVM: %[[PAD0:.*]] = llvm.shl %[[CHUNKS0]], %[[PADDING]] : i32
    // LLVM: %[[PADS0:.*]] = llvm.add {{.*}}%[[PAD0]]{{.*}} : i32
    // LLVM: %[[PADDED0:.*]] = llvm.add %[[OFFSET0]], %[[PADS0]] : i32
    // LLVM: %[[BASE0:.*]] = llvm.getelementptr %[[SMEM]][%[[PADDED0]]] : (!llvm.ptr<3>, i32) -> !llvm.ptr<3>, f16
    // LLVM: %[[CHUNKS1:.*]] = llvm.lshr %[[OFFSET1:.*]], %[[INTERVAL]] : i32
    // LLVM: %[[PAD1:.*]] = llvm.shl %[[CHUNKS1]], %[[PADDING]] : i32
    // LLVM: %[[PADS1:.*]] = llvm.add {{.*}}%[[PAD1]]{{.*}} : i32
    // LLVM: %[[PADDED1:.*]] = llvm.add %[[OFFSET1]], %[[PADS1]] : i32
    // LLVM: %[[BASE1:.*]] = llvm.getelementptr %[[SMEM]][%[[PADDED1]]] : (!llvm.ptr<3>, i32) -> !llvm.ptr<3>, f16
    // LLVM: %[[WARP0:.*]] = llvm.getelementptr %[[BASE0]][%{{.*}}] : (!llvm.ptr<3>, i32) -> !llvm.ptr<3>, f16
    // LLVM: %[[ADDR0:.*]] = llvm.ptrtoint %[[WARP0]] : !llvm.ptr<3> to i32
    // LLVM: llvm.insertelement %[[ADDR0]], %{{.*}}[%{{.*}} : i32] : vector<4xi32>
    // LLVM: %[[WARP1:.*]] = llvm.getelementptr %[[BASE1]][%{{.*}}] : (!llvm.ptr<3>, i32) -> !llvm.ptr<3>, f16
    // LLVM: %[[ADDR1:.*]] = llvm.ptrtoint %[[WARP1]] : !llvm.ptr<3> to i32
    // LLVM: llvm.insertelement %[[ADDR1]], %{{.*}}[%{{.*}} : i32] : vector<4xi32>
    // LLVM: "llvm.amdgcn.tensor.load.to.lds"
    // LLVM-NOT: "llvm.amdgcn.tensor.load.to.lds"
    // TTG: amdg.async_tdm_fused_copy_global_to_local
    // TTG-SAME: warp_used_hints = array<i32: 3, 12>
    %0 = amdg.async_tdm_fused_copy_global_to_local %desc0, %desc1 into %dst0, %dst1 {warp_used_hints = array<i32: 3, 12>} : !tt.tensordesc<32x64xf16, #desc>, !tt.tensordesc<32x64xf16, #desc> -> !ttg.memdesc<32x64xf16, #alloc, #smem, mutable, 256x64>, !ttg.memdesc<32x64xf16, #alloc, #smem, mutable, 256x64>
    tt.return
  }
}

// -----

#desc = #ttg.padded_shared<[64:+8] {order = [1, 0], shape = [1, 64]}>
#alloc = #ttg.padded_shared<[64:+8] {order = [0], shape = [128]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // TTG-LABEL: tdm_fused_partial_selected_buffers
  // LLVM-LABEL: tdm_fused_partial_selected_buffers
  tt.func @tdm_fused_partial_selected_buffers(%desc0: !tt.tensordesc<1x64xf16, #desc>, %desc1: !tt.tensordesc<1x64xf16, #desc>) {
    %c0 = arith.constant 0 : i32
    %alloc0 = ttg.local_alloc : () -> !ttg.memdesc<1x128xf16, #alloc, #smem, mutable>
    %dst0 = ttg.memdesc_index %alloc0[%c0] : !ttg.memdesc<1x128xf16, #alloc, #smem, mutable> -> !ttg.memdesc<128xf16, #alloc, #smem, mutable>
    %alloc1 = ttg.local_alloc : () -> !ttg.memdesc<1x128xf16, #alloc, #smem, mutable>
    %dst1 = ttg.memdesc_index %alloc1[%c0] : !ttg.memdesc<1x128xf16, #alloc, #smem, mutable> -> !ttg.memdesc<128xf16, #alloc, #smem, mutable>
    // TTG: amdg.async_tdm_fused_copy_global_to_local
    // TTG-SAME: warp_used_hints = array<i32: 3, 12>
    // LLVM: "llvm.amdgcn.tensor.load.to.lds"
    // LLVM-NOT: "llvm.amdgcn.tensor.load.to.lds"
    amdg.async_tdm_fused_copy_global_to_local %desc0, %desc1 into %dst0, %dst1 {warp_used_hints = array<i32: 3, 12>} : !tt.tensordesc<1x64xf16, #desc>, !tt.tensordesc<1x64xf16, #desc> -> !ttg.memdesc<128xf16, #alloc, #smem, mutable>, !ttg.memdesc<128xf16, #alloc, #smem, mutable>
    tt.return
  }
}
