// RUN: triton-opt %s --convert-nv-gpu-to-llvm -allow-unregistered-dialect -split-input-file | FileCheck %s

// CHECK-LABEL: @cluster_id
llvm.func @cluster_id() -> i32 {
  // CHECK: nvvm.read.ptx.sreg.cluster.ctarank
  // CHECK-NOT: nvvm.read.ptx.sreg.cluster.ctaid.x
  // CHECK-NOT: nvvm.read.ptx.sreg.cluster.ctaid.y
  // CHECK-NOT: nvvm.read.ptx.sreg.cluster.ctaid.z
  // CHECK-NOT: nvvm.read.ptx.sreg.cluster.nctaid.x
  // CHECK-NOT: nvvm.read.ptx.sreg.cluster.nctaid.y
  %id = nvg.cluster_id
  llvm.return %id : i32
}

// -----

!struct_128xf32 = !llvm.struct<(
  f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32,
  f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32,
  f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32,
  f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32,
  f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32,
  f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32,
  f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32,
  f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32
)>

!struct_64xf32 = !llvm.struct<(
  f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32,
  f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32,
  f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32,
  f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32,
  f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32,
  f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32,
  f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32,
  f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32
)>

// CHECK-LABEL: @wgmma
llvm.func @wgmma(%desc: i64, %in: !struct_64xf32) {
// CHECK: wgmma.mma_async.sync.aligned.m64n256k32.f32.e5m2.e5m2
%false = llvm.mlir.constant(false) : i1
%acc0 = nvg.wgmma %desc, %desc, %false {
  eltTypeA = 3 : i32,
  eltTypeB = 3 : i32,
  eltTypeC = 7 : i32,
  layoutA = 0 : i32,
  layoutB = 1 : i32,
  m = 64 : i32,
  n = 256 : i32,
  k = 32 : i32
} : (i64, i64, i1) -> !struct_128xf32

  // CHECK: // wait for regs: $0,$1,$2,{{.*}},$127
  // CHECK: wgmma.wait_group.sync.aligned 0;
  %out = nvg.wgmma_wait_group %in {pendings = 0 : i32} : !struct_64xf32
  llvm.return
}

// -----

!struct = !llvm.struct<(f32, f32, i32, i32, f16, f16)>

// CHECK-LABEL: @wgmma_wait
llvm.func @wgmma_wait(%in: !struct) {
  // CHECK: // wait for regs: $0,$1,$2,$3,$4,$5
  // CHECK: wgmma.wait_group.sync.aligned 0;
  // CHECK: "=f,=f,=r,=r,=h,=h,0,1,2,3,4,5"
  %out = nvg.wgmma_wait_group %in {pendings = 0 : i32} : !struct
  llvm.return
}

// -----

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.shared = 65544 : i32, ttg.target = "cuda:100", ttg.tensor_memory_size = 128 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @tensor_memory_base_lowering
  //      CHECK:    %[[TID:.+]] = nvvm.read.ptx.sreg.tid.x : i32
  //      CHECK:    %[[C32:.+]] = llvm.mlir.constant(32 : i32) : i32
  //      CHECK:    %[[PRED:.+]] = llvm.icmp "ult" %[[TID]], %[[C32]] : i32
  //      CHECK:    %[[SHMEM:.+]] = llvm.mlir.addressof @global_smem : !llvm.ptr<3>
  //      CHECK:    %[[A:.+]] = llvm.inline_asm has_side_effects
  // CHECK-SAME:    "@$0 tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [$1], 128;", "b,r" %[[PRED]], %[[SHMEM]] : (i1, !llvm.ptr<3>) -> !llvm.void
  //      CHECK:    %[[AR:.+]] = llvm.load %[[SHMEM]] : !llvm.ptr<3> -> i32
  //      CHECK:    nvvm.barrier
  //      CHECK:    "@$0 tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;", "b" %[[PRED]]  : (i1) -> !llvm.void
  //      CHECK:    nvvm.barrier
  // CHECK-SAME:    aligned = false
  // CHECK-NEXT:    llvm.inline_asm has_side_effects asm_dialect = att operand_attrs = [] "@$0 tcgen05.dealloc.cta_group::1.sync.aligned.b32 $1, 128;", "b,r" %[[PRED]], %{{.+}} : (i1, !llvm.ptr<6>) -> !llvm.void
  llvm.mlir.global external @global_smem() {addr_space = 3 : i32, alignment = 16 : i64} : !llvm.array<0 x i8>
  llvm.func @tensor_memory_base_lowering() -> i32 attributes {nvvm.kernel = 1 : ui1, nvvm.maxntid = array<i32: 128>} {
    %263 = nvg.tensor_memory_base
    %264 = llvm.ptrtoint %263 : !llvm.ptr<6> to i32
    llvm.return %264 : i32
  }
}

// -----

module attributes {tlx.enable_paired_cta_mma = true, "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.shared = 65544 : i32, ttg.target = "cuda:100", ttg.tensor_memory_size = 128 : i32, "ttg.threads-per-warp" = 32 : i32, "ttng.two-ctas" = true} {
  // CHECK-LABEL: @tensor_memory_base_lowering_tlx_2cta
  //      CHECK:    llvm.inline_asm has_side_effects
  // CHECK-SAME:    "@$0 tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [$1], 128;", "b,r"
  //      CHECK:    llvm.inline_asm has_side_effects
  // CHECK-SAME:    "@$0 tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;", "b"
  //      CHECK:    llvm.inline_asm has_side_effects
  // CHECK-SAME:    "@$0 tcgen05.dealloc.cta_group::2.sync.aligned.b32 $1, 128;", "b,r"
  llvm.mlir.global external @global_smem() {addr_space = 3 : i32, alignment = 16 : i64} : !llvm.array<0 x i8>
  llvm.func @tensor_memory_base_lowering_tlx_2cta() -> i32 attributes {nvvm.kernel = 1 : ui1, nvvm.maxntid = array<i32: 128>} {
    %263 = nvg.tensor_memory_base
    %264 = llvm.ptrtoint %263 : !llvm.ptr<6> to i32
    llvm.return %264 : i32
  }
}

// -----

// 2-CTA single-WS: workers exit without joining the default warps, so the
// default warps cluster-sync before freeing paired TMEM, and the module is
// marked so the WS lowering adds the workers' matching cluster arrives.
// CHECK: module attributes
// CHECK-SAME: tlx.cluster_sync_kernel_cleanup = true
// CHECK-NOT: ttg.single-warp-specialize-join
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.shared = 65544 : i32, "ttg.single-warp-specialize" = true, ttg.target = "cuda:100", ttg.tensor_memory_size = 128 : i32, "ttg.threads-per-warp" = 32 : i32, "ttng.two-ctas" = true} {
  // CHECK-LABEL: @tensor_memory_2cta_single_ws
  //      CHECK:    "@$0 tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [$1], 128;"
  //      CHECK:    ttg.warp_specialize
  //      CHECK:    nvvm.cluster.arrive aligned
  // CHECK-NEXT:    nvvm.cluster.wait aligned
  // CHECK-NEXT:    "@$0 tcgen05.dealloc.cta_group::2.sync.aligned.b32 $1, 128;"
  llvm.mlir.global external @global_smem() {addr_space = 3 : i32, alignment = 16 : i64} : !llvm.array<0 x i8>
  llvm.func @tensor_memory_2cta_single_ws() attributes {nvvm.kernel = 1 : ui1, nvvm.maxntid = array<i32: 160>} {
    %0 = nvg.tensor_memory_base
    ttg.warp_specialize(%0)
    default {
      ttg.warp_yield
    }
    partition0(%arg0: !llvm.ptr<6>) num_warps(1) {
      "use"(%arg0) : (!llvm.ptr<6>) -> ()
      ttg.warp_return
    } : (!llvm.ptr<6>) -> ()
    llvm.return
  }
}

// -----

// 1-CTA single-WS: the module is marked so the WS lowering keeps the all-warp
// join at the end of the warp_specialize; no cluster barrier.
// CHECK: module attributes
// CHECK-SAME: "ttg.single-warp-specialize-join"
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.shared = 65544 : i32, "ttg.single-warp-specialize" = true, ttg.target = "cuda:100", ttg.tensor_memory_size = 128 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @tensor_memory_1cta_single_ws
  //  CHECK-NOT:    nvvm.cluster
  //      CHECK:    nvvm.barrier aligned = false
  // CHECK-NEXT:    "@$0 tcgen05.dealloc.cta_group::1.sync.aligned.b32 $1, 128;"
  llvm.mlir.global external @global_smem() {addr_space = 3 : i32, alignment = 16 : i64} : !llvm.array<0 x i8>
  llvm.func @tensor_memory_1cta_single_ws() attributes {nvvm.kernel = 1 : ui1, nvvm.maxntid = array<i32: 160>} {
    %0 = nvg.tensor_memory_base
    ttg.warp_specialize(%0)
    default {
      ttg.warp_yield
    }
    partition0(%arg0: !llvm.ptr<6>) num_warps(1) {
      "use"(%arg0) : (!llvm.ptr<6>) -> ()
      ttg.warp_return
    } : (!llvm.ptr<6>) -> ()
    llvm.return
  }
}

// -----

// Manual TLX warp specialization is not marked.
// CHECK: module attributes
// CHECK-NOT: ttg.single-warp-specialize-join
module attributes {tlx.has_warp_spec_ops = true, "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.shared = 65544 : i32, "ttg.single-warp-specialize" = true, ttg.target = "cuda:100", ttg.tensor_memory_size = 128 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @tensor_memory_1cta_single_ws_tlx
  llvm.mlir.global external @global_smem() {addr_space = 3 : i32, alignment = 16 : i64} : !llvm.array<0 x i8>
  llvm.func @tensor_memory_1cta_single_ws_tlx() attributes {nvvm.kernel = 1 : ui1, nvvm.maxntid = array<i32: 160>} {
    %0 = nvg.tensor_memory_base
    ttg.warp_specialize(%0)
    default {
      ttg.warp_yield
    }
    partition0(%arg0: !llvm.ptr<6>) num_warps(1) {
      "use"(%arg0) : (!llvm.ptr<6>) -> ()
      ttg.warp_return
    } : (!llvm.ptr<6>) -> ()
    llvm.return
  }
}

// -----

// 2-CTA multi-region WS keeps the CTA barrier: workers wait in the switch loop
// after each region's all-warp join and cannot reach a cluster barrier here.
// CHECK: module attributes
// CHECK-NOT: tlx.cluster_sync_kernel_cleanup
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.shared = 65544 : i32, ttg.target = "cuda:100", ttg.tensor_memory_size = 128 : i32, "ttg.threads-per-warp" = 32 : i32, "ttng.two-ctas" = true} {
  // CHECK-LABEL: @tensor_memory_2cta_multi_region_ws
  //  CHECK-NOT:    nvvm.cluster
  //      CHECK:    ttg.warp_specialize
  //  CHECK-NOT:    nvvm.cluster
  //      CHECK:    nvvm.barrier aligned = false
  // CHECK-NEXT:    "@$0 tcgen05.dealloc.cta_group::2.sync.aligned.b32 $1, 128;"
  llvm.mlir.global external @global_smem() {addr_space = 3 : i32, alignment = 16 : i64} : !llvm.array<0 x i8>
  llvm.func @tensor_memory_2cta_multi_region_ws() attributes {nvvm.kernel = 1 : ui1, nvvm.maxntid = array<i32: 160>} {
    %0 = nvg.tensor_memory_base
    ttg.warp_specialize(%0)
    default {
      ttg.warp_yield
    }
    partition0(%arg0: !llvm.ptr<6>) num_warps(1) {
      "use"(%arg0) : (!llvm.ptr<6>) -> ()
      ttg.warp_return
    } : (!llvm.ptr<6>) -> ()
    llvm.return
  }
}

// -----

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.shared = 65544 : i32, ttg.target = "cuda:100", ttg.tensor_memory_size = 128 : i32, "ttg.threads-per-warp" = 32 : i32} {

llvm.mlir.global external @global_smem() {addr_space = 3 : i32, alignment = 16 : i64} : !llvm.array<0 x i8>

// CHECK-LABEL: @tensor_memory_base_warpgroup
llvm.func @tensor_memory_base_warpgroup() attributes {nvvm.kernel = 1 : ui1, nvvm.maxntid = array<i32: 128>} {
  // CHECK: [[PTR:%.*]] = llvm.inttoptr %{{.*}} : i32 to !llvm.ptr<6>
  // CHECK: ttg.warp_specialize([[PTR]])
  ttg.warp_specialize()
  default {
    ttg.warp_yield
  }
  // CHECK: partition0
  partition0() num_warps(1) {
    %0 = nvg.tensor_memory_base
    // CHECK-NEXT: "use"(%arg0)
    "use"(%0) : (!llvm.ptr<6>) -> ()
    ttg.warp_return
  } : () -> ()
  llvm.return
}

}

// -----

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.shared = 65544 : i32, ttg.target = "cuda:107", ttg.tensor_memory_size = 576 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @tensor_memory_exclusive_rubin
  //      CHECK:    %[[TID:.+]] = nvvm.read.ptx.sreg.tid.x : i32
  //      CHECK:    %[[C32:.+]] = llvm.mlir.constant(32 : i32) : i32
  //      CHECK:    %[[PRED:.+]] = llvm.icmp "ult" %[[TID]], %[[C32]] : i32
  //      CHECK:    %[[SHMEM:.+]] = llvm.mlir.addressof @global_smem : !llvm.ptr<3>
  //      CHECK:    %[[A:.+]] = llvm.inline_asm has_side_effects
  // CHECK-SAME:    "@$0 tcgen05.alloc.exclusive.cta_group::1.sync.aligned.shared::cta.b32 [$1], 576;", "b,r" %[[PRED]], %[[SHMEM]] : (i1, !llvm.ptr<3>) -> !llvm.void
  //      CHECK:    %[[AR:.+]] = llvm.load %[[SHMEM]] : !llvm.ptr<3> -> i32
  //      CHECK:    nvvm.barrier
  //      CHECK:    "@$0 tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;", "b" %[[PRED]]  : (i1) -> !llvm.void
  //      CHECK:    nvvm.barrier
  // CHECK-SAME:    aligned = false
  // CHECK-NEXT:    llvm.inline_asm has_side_effects asm_dialect = att operand_attrs = [] "@$0 tcgen05.dealloc.exclusive.cta_group::1.sync.aligned.b32 $1, 576;", "b,r" %[[PRED]], %{{.+}} : (i1, !llvm.ptr<6>) -> !llvm.void
  llvm.mlir.global external @global_smem() {addr_space = 3 : i32, alignment = 16 : i64} : !llvm.array<0 x i8>
  llvm.func @tensor_memory_exclusive_rubin() -> i32 attributes {nvvm.kernel = 1 : ui1, nvvm.maxntid = array<i32: 128>} {
    %263 = nvg.tensor_memory_base
    %264 = llvm.ptrtoint %263 : !llvm.ptr<6> to i32
    llvm.return %264 : i32
  }
}

// -----

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.shared = 65544 : i32, ttg.target = "cuda:107", ttg.tensor_memory_size = 512 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @tensor_memory_no_exclusive_rubin
  //      CHECK:    %[[TID:.+]] = nvvm.read.ptx.sreg.tid.x : i32
  //      CHECK:    %[[C32:.+]] = llvm.mlir.constant(32 : i32) : i32
  //      CHECK:    %[[PRED:.+]] = llvm.icmp "ult" %[[TID]], %[[C32]] : i32
  //      CHECK:    %[[SHMEM:.+]] = llvm.mlir.addressof @global_smem : !llvm.ptr<3>
  //      CHECK:    %[[A:.+]] = llvm.inline_asm has_side_effects
  // CHECK-SAME:    "@$0 tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [$1], 512;", "b,r" %[[PRED]], %[[SHMEM]] : (i1, !llvm.ptr<3>) -> !llvm.void
  //      CHECK-NOT:  .exclusive
  //      CHECK:    %[[AR:.+]] = llvm.load %[[SHMEM]] : !llvm.ptr<3> -> i32
  //      CHECK:    nvvm.barrier
  //      CHECK:    "@$0 tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;", "b" %[[PRED]]  : (i1) -> !llvm.void
  //      CHECK:    nvvm.barrier
  // CHECK-SAME:    aligned = false
  // CHECK-NEXT:    llvm.inline_asm has_side_effects asm_dialect = att operand_attrs = [] "@$0 tcgen05.dealloc.cta_group::1.sync.aligned.b32 $1, 512;", "b,r" %[[PRED]], %{{.+}} : (i1, !llvm.ptr<6>) -> !llvm.void
  //      CHECK-NOT:  .exclusive
  llvm.mlir.global external @global_smem() {addr_space = 3 : i32, alignment = 16 : i64} : !llvm.array<0 x i8>
  llvm.func @tensor_memory_no_exclusive_rubin() -> i32 attributes {nvvm.kernel = 1 : ui1, nvvm.maxntid = array<i32: 128>} {
    %263 = nvg.tensor_memory_base
    %264 = llvm.ptrtoint %263 : !llvm.ptr<6> to i32
    llvm.return %264 : i32
  }
}

// -----

module attributes {"ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 32 : i32} {

// CHECK-LABEL: @one_warp
tt.func @one_warp() -> i32 {
  // CHECK-NEXT: [[C0:%.*]] = llvm.mlir.constant(0 : i32)
  %0 = ttg.warp_id
  // CHECK-NEXT: return [[C0]]
  tt.return %0 : i32
}

}

// -----

module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {

// CHECK-LABEL: @one_contextual_warp
tt.func @one_contextual_warp() {
  ttg.warp_specialize()
  default {
    ttg.warp_yield
  }
  // CHECK: partition0
  partition0() num_warps(1) {
    // CHECK-NEXT: [[C0:%.*]] = llvm.mlir.constant(0 : i32)
    %0 = ttg.warp_id
    // CHECK-NEXT: "use"([[C0]])
    "use"(%0) : (i32) -> ()
    ttg.warp_return
  } : () -> ()
  tt.return
}

}

// -----

module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {

// CHECK-LABEL: @warp_id_hoisted_to_partition_entry
tt.func @warp_id_hoisted_to_partition_entry() {
  ttg.warp_specialize()
  default {
    ttg.warp_yield
  }
  // CHECK: partition0
  partition0() num_warps(4) {
    // CHECK: [[WARP_ID:%.*]] = nvvm.shfl.sync idx
    // CHECK-NOT: nvvm.shfl.sync
    // CHECK: "use"([[WARP_ID]])
    "use"() : () -> ()
    %0 = ttg.warp_id
    "use"(%0) : (i32) -> ()
    llvm.br ^bb1
  ^bb1:
    // CHECK: "use"([[WARP_ID]])
    %1 = ttg.warp_id
    "use"(%1) : (i32) -> ()
    ttg.warp_return
  } : () -> ()
  tt.return
}

}
