// RUN: triton-opt %s -split-input-file -mlir-print-local-scope -allow-unregistered-dialect -convert-warp-specialize-to-llvm -canonicalize=region-simplify=disabled | FileCheck %s --check-prefixes=COMMON,CHECK
// RUN: triton-opt %s -split-input-file -mlir-print-local-scope -allow-unregistered-dialect -triton-amdgpu-convert-warp-specialize-to-llvm=gfx-arch=gfx1250 -canonicalize=region-simplify=disabled | FileCheck %s --check-prefixes=COMMON,AMD

module attributes {"ttg.num-warps" = 4 : i32, "ttg.total-num-warps" = 11 : i32} {

llvm.mlir.global external @global_smem() {addr_space = 3 : i32, alignment = 16 : i64} : !llvm.array<0 x i8>

// CHECK-LABEL: @rewrite_barriers
llvm.func @rewrite_barriers() attributes {allocation.offset = 32 : i32} {
  // CHECK-DAG: [[C0:%.*]] = llvm.mlir.constant(0 : i32)
  // CHECK-DAG: [[C1:%.*]] = llvm.mlir.constant(1 : i32)
  // CHECK-DAG: [[C2:%.*]] = llvm.mlir.constant(2 : i32)
  // CHECK-DAG: [[C3:%.*]] = llvm.mlir.constant(3 : i32)
  // CHECK-DAG: [[C64:%.*]] = llvm.mlir.constant(64 : i32)
  // CHECK-DAG: [[C128:%.*]] = llvm.mlir.constant(128 : i32)

  // CHECK: llvm.cond_br {{.*}}, [[DEFAULT:\^bb[0-9]+]], {{\^bb[0-9]+}}
  // CHECK: nvvm.barrier id = [[C2]] number_of_threads = [[C128]]
  // CHECK: nvvm.barrier id = [[C3]] number_of_threads = [[C64]]
  // CHECK: bar.warp.sync

  // CHECK: [[DEFAULT]]:
  // CHECK-NEXT: nvvm.barrier id = [[C0]] number_of_threads = [[C128]]
  nvvm.barrier
  ttg.warp_specialize() attributes {allocation.offset = 0 : i32, warpGroupStartIds = array<i32: 4, 8, 10>}
  default {
    // CHECK: nvvm.barrier id = [[C0]] number_of_threads = [[C128]]
    nvvm.barrier
    ttg.warp_yield
  }
  partition0() num_warps(4) {
    nvvm.barrier
    ttg.warp_return
  }
  partition1() num_warps(2) {
    nvvm.barrier
    ttg.warp_return
  }
  partition2() num_warps(1) {
    nvvm.barrier
    ttg.warp_return
  } : () -> ()
  // CHECK: nvvm.barrier id = [[C0]] number_of_threads = [[C128]]
  nvvm.barrier
  llvm.return
}

}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [64], warpsPerCTA = [1], order = [0]}>
#bridge = #ttg.linear<{register = [], lane = [[32], [16], [8], [4], [2], [1]], warp = [], block = []}>
#predicate_register_order = #ttg.linear<{register = [[1], [2]], lane = [[4], [8], [16], [32], [64], [128]], warp = [], block = []}>
#carried_register_order = #ttg.linear<{register = [[2], [1]], lane = [[4], [8], [16], [32], [64], [128]], warp = [], block = []}>
module attributes {"ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 64 : i32, "ttg.target" = "hip:gfx950"} {
// AMD-LABEL: llvm.func @lower_warp_predicate
llvm.func @lower_warp_predicate(
    %predicate_struct: !llvm.struct<(i1)>,
    %init_struct: !llvm.struct<(i32)>) -> !llvm.struct<(i32)> {
  %predicate = builtin.unrealized_conversion_cast %predicate_struct : !llvm.struct<(i1)> to tensor<64xi1, #blocked>

  %init = builtin.unrealized_conversion_cast %init_struct : !llvm.struct<(i32)> to tensor<64xi32, #blocked>

  // AMD: cf.cond_br %{{.*}}, ^[[BODY:bb[0-9]+]], ^[[MERGE:bb[0-9]+]](%{{.*}} : !llvm.struct<(i32)>)
  %result = ttg.warp_predicate %predicate (%init) {
    %two = llvm.mlir.constant(2 : i32) : i32
    %yield_undef = llvm.mlir.undef : !llvm.struct<(i32)>
    %yield_struct = llvm.insertvalue %two, %yield_undef[0] : !llvm.struct<(i32)>
    %yield = builtin.unrealized_conversion_cast %yield_struct : !llvm.struct<(i32)> to tensor<64xi32, #blocked>
    ttg.predicate_yield %yield : tensor<64xi32, #blocked>
  } : (tensor<64xi1, #blocked>, tensor<64xi32, #blocked>) -> tensor<64xi32, #blocked>
  %result_struct = builtin.unrealized_conversion_cast %result : tensor<64xi32, #blocked> to !llvm.struct<(i32)>
  // AMD: ^[[BODY]]:
  // AMD: cf.br ^[[MERGE]](%{{.*}} : !llvm.struct<(i32)>)
  // AMD: ^[[MERGE]](%{{.*}}: !llvm.struct<(i32)>):
  // AMD-NOT: ttg.warp_predicate
  llvm.return %result_struct : !llvm.struct<(i32)>
}

// Partial conversion can add a tensor-to-tensor bridge on top of the LLVM
// bridge when layout propagation retags a carried value. Lowering must walk the
// complete chain to recover the false-path LLVM value.
// AMD-LABEL: llvm.func @lower_bridged_warp_predicate
// AMD: cf.cond_br %{{.*}}, ^[[BODY:bb[0-9]+]], ^[[MERGE:bb[0-9]+]](%{{.*}} : !llvm.struct<(i32)>)
// AMD: ^[[BODY]]:
// AMD: cf.br ^[[MERGE]](%{{.*}} : !llvm.struct<(i32)>)
// AMD: ^[[MERGE]](%{{.*}}: !llvm.struct<(i32)>):
// AMD-NOT: ttg.warp_predicate
llvm.func @lower_bridged_warp_predicate(
    %predicate_struct: !llvm.struct<(i1)>,
    %init_struct: !llvm.struct<(i32)>) -> !llvm.struct<(i32)> {
  %predicate = builtin.unrealized_conversion_cast %predicate_struct : !llvm.struct<(i1)> to tensor<64xi1, #blocked>
  %init_bridge = builtin.unrealized_conversion_cast %init_struct : !llvm.struct<(i32)> to tensor<64xi32, #bridge>
  %init = builtin.unrealized_conversion_cast %init_bridge : tensor<64xi32, #bridge> to tensor<64xi32, #blocked>
  %result = ttg.warp_predicate %predicate (%init) {
    %two = llvm.mlir.constant(2 : i32) : i32
    %yield_undef = llvm.mlir.undef : !llvm.struct<(i32)>
    %yield_struct = llvm.insertvalue %two, %yield_undef[0] : !llvm.struct<(i32)>
    %yield = builtin.unrealized_conversion_cast %yield_struct : !llvm.struct<(i32)> to tensor<64xi32, #blocked>
    ttg.predicate_yield %yield : tensor<64xi32, #blocked>
  } : (tensor<64xi1, #blocked>, tensor<64xi32, #blocked>) -> tensor<64xi32, #blocked>
  %result_struct = builtin.unrealized_conversion_cast %result : tensor<64xi32, #blocked> to !llvm.struct<(i32)>
  llvm.return %result_struct : !llvm.struct<(i32)>
}

// AMD-LABEL: llvm.func @lower_scalar_warp_predicate(
// AMD-SAME: %[[PREDICATE:.*]]: i1
llvm.func @lower_scalar_warp_predicate(
    %predicate: i1,
    %init_struct: !llvm.struct<(i32)>) -> !llvm.struct<(i32)> {
  %init = builtin.unrealized_conversion_cast %init_struct : !llvm.struct<(i32)> to tensor<64xi32, #blocked>

  // AMD: cf.cond_br %[[PREDICATE]], ^[[BODY:bb[0-9]+]], ^[[MERGE:bb[0-9]+]](%{{.*}} : !llvm.struct<(i32)>)
  %result = ttg.warp_predicate %predicate (%init) {
    %two = llvm.mlir.constant(2 : i32) : i32
    %yield_undef = llvm.mlir.undef : !llvm.struct<(i32)>
    %yield_struct = llvm.insertvalue %two, %yield_undef[0] : !llvm.struct<(i32)>
    %yield = builtin.unrealized_conversion_cast %yield_struct : !llvm.struct<(i32)> to tensor<64xi32, #blocked>
    ttg.predicate_yield %yield : tensor<64xi32, #blocked>
  } : (i1, tensor<64xi32, #blocked>) -> tensor<64xi32, #blocked>
  %result_struct = builtin.unrealized_conversion_cast %result : tensor<64xi32, #blocked> to !llvm.struct<(i32)>
  // AMD: ^[[BODY]]:
  // AMD: cf.br ^[[MERGE]](%{{.*}} : !llvm.struct<(i32)>)
  // AMD: ^[[MERGE]](%{{.*}}: !llvm.struct<(i32)>):
  // AMD-NOT: ttg.warp_predicate
  llvm.return %result_struct : !llvm.struct<(i32)>
}

// AMD-LABEL: llvm.func @lower_scalar_carried_warp_predicate(
// AMD-SAME: %[[PREDICATE:.*]]: i1,
// AMD-SAME: %[[INIT:.*]]: i32
llvm.func @lower_scalar_carried_warp_predicate(
    %predicate: i1,
    %init: i32) -> i32 {
  // AMD: cf.cond_br %[[PREDICATE]], ^[[BODY:bb[0-9]+]], ^[[MERGE:bb[0-9]+]](%[[INIT]] : i32)
  %result = ttg.warp_predicate %predicate (%init) {
    %one = llvm.mlir.constant(1 : i32) : i32
    %yield = llvm.add %init, %one : i32
    ttg.predicate_yield %yield : i32
  } : (i1, i32) -> i32
  %two = llvm.mlir.constant(2 : i32) : i32
  // AMD: ^[[BODY]]:
  // AMD: cf.br ^[[MERGE]](%{{.*}} : i32)
  // AMD: ^[[MERGE]](%[[RESULT:.*]]: i32):
  // AMD: %[[SUM:.*]] = llvm.add %[[RESULT]], %{{.*}} : i32
  %sum = llvm.add %result, %two : i32
  // AMD: llvm.return %[[SUM]] : i32
  // AMD-NOT: ttg.warp_predicate
  llvm.return %sum : i32
}

// AMD-LABEL: llvm.func @lower_register_reordered_warp_predicate
// AMD: cf.cond_br %{{.*}}, ^[[BODY:bb[0-9]+]], ^[[MERGE:bb[0-9]+]](%{{.*}} : !llvm.struct<(i32, i32, i32, i32)>)
// AMD: ^[[BODY]]:
// AMD: cf.br ^[[MERGE]](%{{.*}} : !llvm.struct<(i32, i32, i32, i32)>)
// AMD: ^[[MERGE]](%{{.*}}: !llvm.struct<(i32, i32, i32, i32)>):
// AMD-NOT: ttg.warp_predicate
llvm.func @lower_register_reordered_warp_predicate(
    %predicate_struct: !llvm.struct<(i1, i1, i1, i1)>,
    %init_struct: !llvm.struct<(i32, i32, i32, i32)>) -> !llvm.struct<(i32, i32, i32, i32)> {
  %predicate = builtin.unrealized_conversion_cast %predicate_struct : !llvm.struct<(i1, i1, i1, i1)> to tensor<256xi1, #predicate_register_order>
  %init = builtin.unrealized_conversion_cast %init_struct : !llvm.struct<(i32, i32, i32, i32)> to tensor<256xi32, #carried_register_order>
  %result = ttg.warp_predicate %predicate (%init) {
    %one = llvm.mlir.constant(1 : i32) : i32
    %undef = llvm.mlir.undef : !llvm.struct<(i32, i32, i32, i32)>
    %yield_struct = llvm.insertvalue %one, %undef[0] : !llvm.struct<(i32, i32, i32, i32)>
    %yield = builtin.unrealized_conversion_cast %yield_struct : !llvm.struct<(i32, i32, i32, i32)> to tensor<256xi32, #carried_register_order>
    ttg.predicate_yield %yield : tensor<256xi32, #carried_register_order>
  } : (tensor<256xi1, #predicate_register_order>, tensor<256xi32, #carried_register_order>) -> tensor<256xi32, #carried_register_order>
  %result_struct = builtin.unrealized_conversion_cast %result : tensor<256xi32, #carried_register_order> to !llvm.struct<(i32, i32, i32, i32)>
  llvm.return %result_struct : !llvm.struct<(i32, i32, i32, i32)>
}

// AMD-LABEL: llvm.func @lower_chained_warp_predicates
// AMD-COUNT-2: cf.cond_br
// AMD-NOT: ttg.warp_predicate
llvm.func @lower_chained_warp_predicates(
    %predicate_struct: !llvm.struct<(i1)>,
    %init_struct: !llvm.struct<(i32)>) -> !llvm.struct<(i32)> {
  %predicate = builtin.unrealized_conversion_cast %predicate_struct : !llvm.struct<(i1)> to tensor<64xi1, #blocked>
  %init = builtin.unrealized_conversion_cast %init_struct : !llvm.struct<(i32)> to tensor<64xi32, #blocked>

  %first = ttg.warp_predicate %predicate (%init) {
    %two = llvm.mlir.constant(2 : i32) : i32
    %undef = llvm.mlir.undef : !llvm.struct<(i32)>
    %struct = llvm.insertvalue %two, %undef[0] : !llvm.struct<(i32)>
    %yield = builtin.unrealized_conversion_cast %struct : !llvm.struct<(i32)> to tensor<64xi32, #blocked>
    ttg.predicate_yield %yield : tensor<64xi32, #blocked>
  } : (tensor<64xi1, #blocked>, tensor<64xi32, #blocked>) -> tensor<64xi32, #blocked>

  %second = ttg.warp_predicate %predicate (%first) {
    %three = llvm.mlir.constant(3 : i32) : i32
    %undef = llvm.mlir.undef : !llvm.struct<(i32)>
    %struct = llvm.insertvalue %three, %undef[0] : !llvm.struct<(i32)>
    %yield = builtin.unrealized_conversion_cast %struct : !llvm.struct<(i32)> to tensor<64xi32, #blocked>
    ttg.predicate_yield %yield : tensor<64xi32, #blocked>
  } : (tensor<64xi1, #blocked>, tensor<64xi32, #blocked>) -> tensor<64xi32, #blocked>

  %result = builtin.unrealized_conversion_cast %second : tensor<64xi32, #blocked> to !llvm.struct<(i32)>
  llvm.return %result : !llvm.struct<(i32)>
}

// AMD-LABEL: llvm.func @lower_nested_warp_predicates
// AMD-COUNT-2: cf.cond_br
// AMD-NOT: ttg.warp_predicate
llvm.func @lower_nested_warp_predicates(
    %predicate_struct: !llvm.struct<(i1)>,
    %init_struct: !llvm.struct<(i32)>) -> !llvm.struct<(i32)> {
  %predicate = builtin.unrealized_conversion_cast %predicate_struct : !llvm.struct<(i1)> to tensor<64xi1, #blocked>
  %init = builtin.unrealized_conversion_cast %init_struct : !llvm.struct<(i32)> to tensor<64xi32, #blocked>

  %outer = ttg.warp_predicate %predicate (%init) {
    %inner = ttg.warp_predicate %predicate (%init) {
      %two = llvm.mlir.constant(2 : i32) : i32
      %undef = llvm.mlir.undef : !llvm.struct<(i32)>
      %struct = llvm.insertvalue %two, %undef[0] : !llvm.struct<(i32)>
      %yield = builtin.unrealized_conversion_cast %struct : !llvm.struct<(i32)> to tensor<64xi32, #blocked>
      ttg.predicate_yield %yield : tensor<64xi32, #blocked>
    } : (tensor<64xi1, #blocked>, tensor<64xi32, #blocked>) -> tensor<64xi32, #blocked>
    ttg.predicate_yield %inner : tensor<64xi32, #blocked>
  } : (tensor<64xi1, #blocked>, tensor<64xi32, #blocked>) -> tensor<64xi32, #blocked>

  %result = builtin.unrealized_conversion_cast %outer : tensor<64xi32, #blocked> to !llvm.struct<(i32)>
  llvm.return %result : !llvm.struct<(i32)>
}
}

// -----

module attributes {"ttg.num-warps" = 4 : i32, "ttg.total-num-warps" = 11 : i32, "ttg.threads-per-warp" = 32 : i32, "ttg.target" = "hip:gfx1250"} {

llvm.mlir.global external @global_smem() {addr_space = 3 : i32, alignment = 16 : i64} : !llvm.array<0 x i8>

// AMD-DAG: llvm.mlir.global internal @nbar1() {addr_space = 15 : i32}
// AMD-DAG: llvm.mlir.global internal @nbar2() {addr_space = 15 : i32}
// AMD-DAG: llvm.mlir.global internal @nbar3() {addr_space = 15 : i32}
// AMD-DAG: llvm.mlir.global internal @nbar4() {addr_space = 15 : i32}
// AMD-LABEL: @rewrite_barriers

llvm.func @rewrite_barriers() attributes {allocation.offset = 32 : i32} {
  // AMD-DAG: [[NBAR1:%.*]] = llvm.mlir.addressof @nbar1 : !llvm.ptr<15>
  // AMD-DAG: [[NBAR2:%.*]] = llvm.mlir.addressof @nbar2 : !llvm.ptr<15>
  // AMD-DAG: [[NBAR3:%.*]] = llvm.mlir.addressof @nbar3 : !llvm.ptr<15>

  // AMD: llvm.cond_br %{{[0-9]+}}, [[DEFAULT:\^bb[0-9]+]], [[WORKERS:\^bb[0-9]+]]

  // AMD: [[WORKERS]]:
  // AMD-NEXT: rocdl.barrier
  // AMD: llvm.switch {{.*}} : i32, [[PARTITION0:\^bb[0-9]+]] [
  // AMD-NEXT: 8: [[PARTITION1:\^bb[0-9]+]],
  // AMD: 10: [[PARTITION2:\^bb[0-9]+]]

  // AMD: [[JOIN:\^bb[0-9]+]]:
  // AMD-NEXT: rocdl.barrier

  // partition0
  // AMD: [[PARTITION0]]:
  // AMD-NEXT: rocdl.s.barrier.join [[NBAR2]]
  // AMD-NEXT: rocdl.s.barrier.signal.var [[NBAR2]] member_cnt = 4
  // AMD-NEXT: rocdl.s.barrier.wait id = 1
  // AMD-NEXT: llvm.br [[JOIN]]

  // partition1
  // AMD: [[PARTITION1]]:
  // AMD-NEXT: rocdl.s.barrier.join [[NBAR3]]
  // AMD-NEXT: rocdl.s.barrier.signal.var [[NBAR3]] member_cnt = 2
  // AMD-NEXT: rocdl.s.barrier.wait id = 1
  // AMD-NEXT: llvm.br [[JOIN]]

  // partition2
  // AMD: [[PARTITION2]]:
  // AMD-NEXT: rocdl.wave.barrier
  // AMD-NEXT: llvm.br [[JOIN]]

  // default partition
  // AMD: [[DEFAULT]]:
  // AMD: rocdl.barrier
  // AMD-NEXT: rocdl.s.barrier.join [[NBAR1]]
  // AMD-NEXT: rocdl.s.barrier.signal.var [[NBAR1]] member_cnt = 4
  // AMD-NEXT: rocdl.s.barrier.wait id = 1

  rocdl.barrier
  ttg.warp_specialize() attributes {allocation.offset = 0 : i32, warpGroupStartIds = array<i32: 4, 8, 10>}
  default {
    rocdl.barrier
    ttg.warp_yield
  }
  partition0() num_warps(4) {
    rocdl.barrier
    ttg.warp_return
  }
  partition1() num_warps(2) {
    rocdl.barrier
    ttg.warp_return
  }
  partition2() num_warps(1) {
    rocdl.barrier
    ttg.warp_return
  } : () -> ()
  rocdl.barrier
  llvm.return
}

}

// -----

module attributes {"ttg.num-warps" = 4 : i32, "ttg.total-num-warps" = 11 : i32, "ttng.warp_specialize_barrier_ids" = array<i32: 2, 4, 5>} {

llvm.mlir.global external @global_smem() {addr_space = 3 : i32, alignment = 16 : i64} : !llvm.array<0 x i8>

// CHECK: llvm.func internal @inner_func_nw4_ws(%arg0: i32)
llvm.func internal @inner_func_nw4() attributes {"ws_num_warps" = 4 : i32} {
  // CHECK: [[C128:%.*]] = llvm.mlir.constant(128 : i32)
  // CHECK: "use.barrier_id"(%arg0) : (i32) -> ()
  %barrier_id = nvg.warp_group_barrier_id
  "use.barrier_id"(%barrier_id) : (i32) -> ()
  // CHECK: nvvm.barrier id = %arg0 number_of_threads = [[C128]]
  // CHECK: llvm.call @inner_func_nw4_ws(%arg0) : (i32) -> ()
  nvvm.barrier
  llvm.call @inner_func_nw4() : () -> ()
  llvm.return
}

// CHECK: llvm.func internal @inner_func_nw2_ws(%arg0: f32 {some.attr = "some_value"}, %arg1: i32)
llvm.func internal @inner_func_nw2(%arg0: f32 {some.attr = "some_value"}) attributes {"ws_num_warps" = 2 : i32} {
  // CHECK: [[C64:%.*]] = llvm.mlir.constant(64 : i32)
  // CHECK: nvvm.barrier id = %arg1 number_of_threads = [[C64]]
  nvvm.barrier
  llvm.return
}

// CHECK: llvm.func internal @inner_func_nw1_ws(%arg0: i32)
llvm.func internal @inner_func_nw1() attributes {"ws_num_warps" = 1 : i32} {
  // CHECK: nvvm.bar.warp.sync
  nvvm.barrier
  llvm.return
}

llvm.func @__libdevice_function()

// CHECK: llvm.func @rewrite_barriers()
llvm.func @rewrite_barriers() attributes {allocation.offset = 32 : i32} {
  // CHECK-DAG: [[CST:%.*]] = llvm.mlir.constant({{.*}}) : f32
  // CHECK-DAG: [[C0:%.*]] = llvm.mlir.constant(0 : i32)
  // CHECK-DAG: [[C2:%.*]] = llvm.mlir.constant(2 : i32)
  // CHECK-DAG: [[C4:%.*]] = llvm.mlir.constant(4 : i32)
  // CHECK-DAG: [[C5:%.*]] = llvm.mlir.constant(5 : i32)
  ttg.warp_specialize() attributes {allocation.offset = 0 : i32, warpGroupStartIds = array<i32: 4, 8, 10>}
  default {
    llvm.call @inner_func_nw4() : () -> ()
    ttg.warp_yield
  }
  partition0() num_warps(4) {
    // CHECK: call @inner_func_nw4_ws([[C2]]) : (i32) -> ()
    llvm.call @inner_func_nw4() : () -> ()
    // CHEC: call @__libdevice_function() : () -> ()
    llvm.call @__libdevice_function() : () -> ()
    ttg.warp_return
  }
  partition1() num_warps(2) {
    // CHECK: call @inner_func_nw2_ws([[CST]], [[C4]]) : (f32, i32) -> ()
    %cst = llvm.mlir.constant(4.2 : f32) : f32
    llvm.call @inner_func_nw2(%cst) : (f32) -> ()
    ttg.warp_return
  }
  partition2() num_warps(1) {
    // CHECK: call @inner_func_nw1_ws([[C5]]) : (i32) -> ()
    llvm.call @inner_func_nw1() : () -> ()
    ttg.warp_return
  } : () -> ()
  // CHECK: call @inner_func_nw4_ws([[C0]]) : (i32) -> ()

  // CHECK: call @inner_func_nw4_ws([[C0]]) : (i32) -> ()
  llvm.call @inner_func_nw4() : () -> ()
  llvm.return
}

}

// -----

module attributes {"ttg.num-warps" = 4 : i32, "ttg.total-num-warps" = 11 : i32} {

llvm.mlir.global external @global_smem() {addr_space = 3 : i32, alignment = 16 : i64} : !llvm.array<0 x i8>

// COMMON-LABEL: @generate_switch_loop
llvm.func @generate_switch_loop(%again: i1) attributes {allocation.offset = 32 : i32} {
  // CHECK-DAG: [[CNEG1:%.*]] = llvm.mlir.constant(-1 : i32)
  // CHECK-DAG: [[C0:%.*]] = llvm.mlir.constant(0 : i32)
  // CHECK-DAG: [[C1:%.*]] = llvm.mlir.constant(1 : i32)
  // COMMON-DAG: [[C4:%.*]] = llvm.mlir.constant(4 : i32)
  // CHECK-DAG: [[C31:%.*]] = llvm.mlir.constant(31 : i32)
  // CHECK-DAG: [[C32:%.*]] = llvm.mlir.constant(32 : i32)

  // COMMON-DAG: [[C0_i8:%.*]] = llvm.mlir.constant(0 : i8)
  // COMMON-DAG: [[C1_i8:%.*]] = llvm.mlir.constant(1 : i8)
  // COMMON-DAG: [[C2_i8:%.*]] = llvm.mlir.constant(2 : i8)
  // COMMON-DAG: [[C3_i8:%.*]] = llvm.mlir.constant(3 : i8)

  // COMMON-DAG: [[SMEM_ADDR:%.*]] = llvm.mlir.addressof @global_smem

  // CHECK-NEXT: [[TIDX:%.*]] = nvvm.read.ptx.sreg.tid.x
  // CHECK-NEXT: [[WID:%.*]] = llvm.udiv [[TIDX]], [[C32]]
  // CHECK-NEXT: [[WARP_ID:%.*]] = nvvm.shfl.sync idx [[CNEG1]], [[WID]], [[C0]], [[C31]]
  // CHECK-NEXT: [[IS_DEFAULT:%.*]] = llvm.icmp "ult" [[WARP_ID]], [[C4]]
  // CHECK-NEXT: llvm.cond_br [[IS_DEFAULT]] weights([4, 7]), [[BODY:\^.*]], [[SWITCH_LOOP:\^.*]]

  // CHECK: [[SWITCH_LOOP]]:
  // CHECK-NEXT: nvvm.barrier id = [[C1]] aligned = false
  // CHECK-NEXT: [[SMEM_BASE:%.*]] = llvm.getelementptr [[SMEM_ADDR]][32] : (!llvm.ptr<3>) -> !llvm.ptr<3>, i8
  // CHECK-NEXT: [[REL_WID:%.*]] = llvm.sub [[WARP_ID]], [[C4]]

  // CHECK-NEXT: [[STATE_PTR:%.*]] = llvm.getelementptr [[SMEM_BASE]][[[REL_WID]]]
  // CHECK-NEXT: [[STATE:%.*]] = llvm.load [[STATE_PTR]]
  // CHECK-NEXT: llvm.switch [[STATE]] : i8, [[EXIT:\^.*]] [
  // CHECK-NEXT: 0: [[PARTITION0:\^.*]],
  // CHECK-NEXT: 1: [[PARTITION1:\^.*]],
  // CHECK-NEXT: 2: [[PARTITION2:\^.*]]
  // CHECK-NEXT: ]

  // CHECK: [[EXIT]]:
  // CHECK-NEXT: llvm.return

  // CHECK: [[PARTITION0]]:
  // CHECK: nvvm.barrier id = [[C1]] aligned = false
  // CHECK-NEXT: "partition0"
  // CHECK-NEXT: nvvm.barrier id = [[C1]] aligned = false
  // CHECK-NEXT: llvm.br [[SWITCH_LOOP]] loop_annotation = <licm = <disable = true>>

  // CHECK: [[PARTITION1]]:
  // CHECK: nvvm.barrier id = [[C1]] aligned = false
  // CHECK-NEXT: "partition1"
  // CHECK-NEXT: nvvm.barrier id = [[C1]] aligned = false
  // CHECK-NEXT: llvm.br [[SWITCH_LOOP]] loop_annotation = <licm = <disable = true>>

  // CHECK: [[PARTITION2]]:
  // CHECK: nvvm.barrier id = [[C1]] aligned = false
  // CHECK-NEXT: "partition2"
  // CHECK-NEXT: nvvm.barrier id = [[C1]] aligned = false
  // CHECK-NEXT: llvm.br [[SWITCH_LOOP]] loop_annotation = <licm = <disable = true>>

  // CHECK: [[BODY]]:
  // CHECK-NEXT: "before"
  // CHECK: [[SMEM_BASE:%.*]] = llvm.getelementptr [[SMEM_ADDR]][32]

  // CHECK-NEXT: llvm.store [[C0_i8]], [[SMEM_BASE]]
  // CHECK-NEXT: [[PTR:%.*]] = llvm.getelementptr [[SMEM_BASE]][1]
  // CHECK-NEXT: llvm.store [[C0_i8]], [[PTR]]
  // CHECK-NEXT: [[PTR:%.*]] = llvm.getelementptr [[SMEM_BASE]][2]
  // CHECK-NEXT: llvm.store [[C0_i8]], [[PTR]]
  // CHECK-NEXT: [[PTR:%.*]] = llvm.getelementptr [[SMEM_BASE]][3]
  // CHECK-NEXT: llvm.store [[C0_i8]], [[PTR]]

  // CHECK-NEXT: [[PTR:%.*]] = llvm.getelementptr [[SMEM_BASE]][4]
  // CHECK-NEXT: llvm.store [[C1_i8]], [[PTR]]
  // CHECK-NEXT: [[PTR:%.*]] = llvm.getelementptr [[SMEM_BASE]][5]
  // CHECK-NEXT: llvm.store [[C1_i8]], [[PTR]]

  // CHECK-NEXT: [[PTR:%.*]] = llvm.getelementptr [[SMEM_BASE]][6]
  // CHECK-NEXT: llvm.store [[C2_i8]], [[PTR]]

  // CHECK: nvvm.barrier id = [[C1]] aligned = false
  // CHECK-NEXT: nvvm.barrier id = [[C1]] aligned = false
  // CHECK-NEXT: "default"
  // CHECK-NEXT: llvm.br [[AFTER:\^.*]]

  // AMD: [[WID:%.*]] = rocdl.wave.id : i32
  // AMD-NEXT: [[IS_DEFAULT:%.*]] = llvm.icmp "ult" [[WID]], [[C4]]
  // AMD-NEXT: llvm.cond_br [[IS_DEFAULT]], [[BODY:\^bb[0-9]+]], [[SWITCH_LOOP:\^bb[0-9]+]]

  // AMD: [[SWITCH_LOOP]]:
  // AMD-NEXT: rocdl.barrier
  // AMD-NEXT: [[SMEM_BASE:%.*]] = llvm.getelementptr [[SMEM_ADDR]][32] : (!llvm.ptr<3>) -> !llvm.ptr<3>, i8
  // AMD-NEXT: [[REL_WID:%.*]] = llvm.sub [[WID]], [[C4]]

  // AMD-NEXT: [[STATE_PTR:%.*]] = llvm.getelementptr [[SMEM_BASE]][[[REL_WID]]]
  // AMD-NEXT: [[STATE:%.*]] = llvm.load [[STATE_PTR]]
  // AMD-NEXT: llvm.switch [[STATE]] : i8, [[EXIT:\^bb[0-9]+]] [
  // AMD-NEXT: 0: [[PARTITION0:\^bb[0-9]+]],
  // AMD-NEXT: 1: [[PARTITION1:\^bb[0-9]+]],
  // AMD-NEXT: 2: [[PARTITION2:\^bb[0-9]+]]
  // AMD-NEXT: ]

  // AMD: [[EXIT]]:
  // AMD-NEXT: llvm.return

  // AMD: [[PARTITION0]]:
  // AMD-NEXT: rocdl.barrier
  // AMD-NEXT: "partition0"
  // AMD-NEXT: rocdl.barrier
  // AMD-NEXT: llvm.br [[SWITCH_LOOP]] loop_annotation = <licm = <disable = true>>

  // AMD: [[PARTITION1]]:
  // AMD-NEXT: rocdl.barrier
  // AMD-NEXT: "partition1"
  // AMD-NEXT: rocdl.barrier
  // AMD-NEXT: llvm.br [[SWITCH_LOOP]] loop_annotation = <licm = <disable = true>>

  // AMD: [[PARTITION2]]:
  // AMD-NEXT: rocdl.barrier
  // AMD-NEXT: "partition2"
  // AMD-NEXT: rocdl.barrier
  // AMD-NEXT: llvm.br [[SWITCH_LOOP]] loop_annotation = <licm = <disable = true>>

  // AMD: [[BODY]]:
  // AMD-NEXT: "before"
  // AMD: [[SMEM_BASE:%.*]] = llvm.getelementptr [[SMEM_ADDR]][32]

  // AMD-NEXT: llvm.store [[C0_i8]], [[SMEM_BASE]]
  // AMD-NEXT: [[PTR:%.*]] = llvm.getelementptr [[SMEM_BASE]][1]
  // AMD-NEXT: llvm.store [[C0_i8]], [[PTR]]
  // AMD-NEXT: [[PTR:%.*]] = llvm.getelementptr [[SMEM_BASE]][2]
  // AMD-NEXT: llvm.store [[C0_i8]], [[PTR]]
  // AMD-NEXT: [[PTR:%.*]] = llvm.getelementptr [[SMEM_BASE]][3]
  // AMD-NEXT: llvm.store [[C0_i8]], [[PTR]]

  // AMD-NEXT: [[PTR:%.*]] = llvm.getelementptr [[SMEM_BASE]][4]
  // AMD-NEXT: llvm.store [[C1_i8]], [[PTR]]
  // AMD-NEXT: [[PTR:%.*]] = llvm.getelementptr [[SMEM_BASE]][5]
  // AMD-NEXT: llvm.store [[C1_i8]], [[PTR]]

  // AMD-NEXT: [[PTR:%.*]] = llvm.getelementptr [[SMEM_BASE]][6]
  // AMD-NEXT: llvm.store [[C2_i8]], [[PTR]]

  // AMD: rocdl.barrier
  // AMD-NEXT: rocdl.barrier
  // AMD-NEXT: "default"
  // AMD-NEXT: llvm.br [[AFTER:\^bb[0-9]+]]

  "before"() : () -> ()
  %false = llvm.mlir.constant(false) : i1
  llvm.br ^loop(%again : i1)
^loop(%repeat: i1):
  ttg.warp_specialize() attributes {allocation.offset = 0 : i32, warpGroupStartIds = array<i32: 4, 8, 10>}
  default {
    "default"() : () -> ()
    ttg.warp_yield
  }
  partition0() num_warps(4) {
    "partition0"() : () -> ()
    ttg.warp_return
  }
  partition1() num_warps(2) {
    "partition1"() : () -> ()
    ttg.warp_return
  }
  partition2() num_warps(1) {
    "partition2"() : () -> ()
    ttg.warp_return
  } : () -> ()
  // CHECK: [[AFTER]]:
  // CHECK-NEXT: nvvm.barrier id = [[C1]] aligned = false
  // CHECK-NEXT: "after"

  // CHECK: [[SMEM_BASE:%.*]] = llvm.getelementptr [[SMEM_ADDR]][32]

  // CHECK-NEXT: llvm.store [[C3_i8]], [[SMEM_BASE]]
  // CHECK-NEXT: [[PTR:%.*]] = llvm.getelementptr [[SMEM_BASE]][1]
  // CHECK-NEXT: llvm.store [[C3_i8]], [[PTR]]
  // CHECK-NEXT: [[PTR:%.*]] = llvm.getelementptr [[SMEM_BASE]][2]
  // CHECK-NEXT: llvm.store [[C3_i8]], [[PTR]]
  // CHECK-NEXT: [[PTR:%.*]] = llvm.getelementptr [[SMEM_BASE]][3]
  // CHECK-NEXT: llvm.store [[C3_i8]], [[PTR]]
  // CHECK-NEXT: [[PTR:%.*]] = llvm.getelementptr [[SMEM_BASE]][4]
  // CHECK-NEXT: llvm.store [[C3_i8]], [[PTR]]
  // CHECK-NEXT: [[PTR:%.*]] = llvm.getelementptr [[SMEM_BASE]][5]
  // CHECK-NEXT: llvm.store [[C3_i8]], [[PTR]]
  // CHECK-NEXT: [[PTR:%.*]] = llvm.getelementptr [[SMEM_BASE]][6]
  // CHECK-NEXT: llvm.store [[C3_i8]], [[PTR]]
  // CHECK-NEXT: nvvm.barrier id = [[C1]] aligned = false
  // CHECK-NEXT: llvm.return

  // AMD: [[AFTER:\^bb[0-9]+]]:
  // AMD-NEXT: rocdl.barrier
  // AMD-NEXT: "after"

  // AMD: [[SMEM_BASE:%.*]] = llvm.getelementptr [[SMEM_ADDR]][32]

  // AMD-NEXT: llvm.store [[C3_i8]], [[SMEM_BASE]]
  // AMD-NEXT: [[PTR:%.*]] = llvm.getelementptr [[SMEM_BASE]][1]
  // AMD-NEXT: llvm.store [[C3_i8]], [[PTR]]
  // AMD-NEXT: [[PTR:%.*]] = llvm.getelementptr [[SMEM_BASE]][2]
  // AMD-NEXT: llvm.store [[C3_i8]], [[PTR]]
  // AMD-NEXT: [[PTR:%.*]] = llvm.getelementptr [[SMEM_BASE]][3]
  // AMD-NEXT: llvm.store [[C3_i8]], [[PTR]]
  // AMD-NEXT: [[PTR:%.*]] = llvm.getelementptr [[SMEM_BASE]][4]
  // AMD-NEXT: llvm.store [[C3_i8]], [[PTR]]
  // AMD-NEXT: [[PTR:%.*]] = llvm.getelementptr [[SMEM_BASE]][5]
  // AMD-NEXT: llvm.store [[C3_i8]], [[PTR]]
  // AMD-NEXT: [[PTR:%.*]] = llvm.getelementptr [[SMEM_BASE]][6]
  // AMD-NEXT: llvm.store [[C3_i8]], [[PTR]]
  // AMD-NEXT: rocdl.barrier
  // AMD-NEXT: llvm.return

  "after"() : () -> ()
  llvm.cond_br %repeat, ^loop(%false : i1), ^done
^done:
  llvm.return
}

}

// -----

module attributes {"ttg.num-warps" = 4 : i32, "ttg.total-num-warps" = 8 : i32} {

llvm.mlir.global external @global_smem() {addr_space = 3 : i32, alignment = 16 : i64} : !llvm.array<0 x i8>

// COMMON-LABEL: @pass_captures
llvm.func @pass_captures() attributes {allocation.offset = 32 : i32} {
  // CHECK-DAG: [[C0:%.*]] = llvm.mlir.constant(0 : i32)
  // CHECK-DAG: [[C1:%.*]] = llvm.mlir.constant(1 : i32)
  // COMMON-DAG: [[SMEM_ADDR:%.*]] = llvm.mlir.addressof @global_smem
  // COMMON: llvm.cond_br {{.*}}, [[DEFAULT:\^bb[0-9]+]], {{\^bb[0-9]+}}
  // COMMON: llvm.switch {{.*}} : i32, [[PAYLOAD:\^bb[0-9]+]] [
  // COMMON-NEXT: 6: [[PADDING:\^bb[0-9]+]]
  // COMMON-NEXT: 7: [[PADDING]]
  // COMMON: [[JOIN:\^bb[0-9]+]]:
  // CHECK-NEXT: nvvm.barrier id = [[C1]] aligned = false
  // AMD-NEXT: rocdl.barrier

  // CHECK: [[PAYLOAD]]:
  // CHECK-NEXT: [[ARG0_PTR:%.*]] = llvm.getelementptr [[SMEM_ADDR]][0, 0] : (!llvm.ptr<3>) -> !llvm.ptr<3>, !llvm.struct<packed (i32, i64)>
  // CHECK-NEXT: [[ARG0:%.*]] = llvm.load [[ARG0_PTR]] <alignment = 1>
  // CHECK-NEXT: [[ARG1_PTR:%.*]] = llvm.getelementptr [[SMEM_ADDR]][0, 1] : (!llvm.ptr<3>) -> !llvm.ptr<3>, !llvm.struct<packed (i32, i64)>
  // CHECK-NEXT: [[ARG1:%.*]] = llvm.load [[ARG1_PTR]] <alignment = 1>
  // CHECK-NEXT: nvvm.barrier id = [[C1]] aligned = false
  // CHECK-NEXT: "use"([[ARG0]], [[ARG1]])
  // CHECK-NEXT: llvm.br [[JOIN]]
  // CHECK: [[PADDING]]:
  // CHECK-NEXT: nvvm.barrier id = [[C1]] aligned = false
  // CHECK-NEXT: llvm.br [[JOIN]]

  // CHECK: [[DEFAULT]]:
  // CHECK: [[INS:%.*]]:2 = "produce"()
  // CHECK: [[ARG0_PTR:%.*]] = llvm.getelementptr [[SMEM_ADDR]][0, 0] : (!llvm.ptr<3>) -> !llvm.ptr<3>, !llvm.struct<packed (i32, i64)>
  // CHECK-NEXT: llvm.store [[INS]]#0, [[ARG0_PTR]] <alignment = 1>
  // CHECK-NEXT: [[ARG1_PTR:%.*]] = llvm.getelementptr [[SMEM_ADDR]][0, 1] : (!llvm.ptr<3>) -> !llvm.ptr<3>, !llvm.struct<packed (i32, i64)>
  // CHECK-NEXT: llvm.store [[INS]]#1, [[ARG1_PTR]] <alignment = 1>
  // CHECK-NEXT: nvvm.barrier id = [[C1]] aligned = false
  // CHECK-NEXT: nvvm.barrier id = [[C1]] aligned = false

  // AMD: [[PAYLOAD]]:
  // AMD-NEXT: [[ARG0_PTR:%.*]] = llvm.getelementptr [[SMEM_ADDR]][0, 0] : (!llvm.ptr<3>) -> !llvm.ptr<3>, !llvm.struct<packed (i32, i64)>
  // AMD-NEXT: [[ARG0:%.*]] = llvm.load [[ARG0_PTR]] <alignment = 1>
  // AMD-NEXT: [[ARG1_PTR:%.*]] = llvm.getelementptr [[SMEM_ADDR]][0, 1] : (!llvm.ptr<3>) -> !llvm.ptr<3>, !llvm.struct<packed (i32, i64)>
  // AMD-NEXT: [[ARG1:%.*]] = llvm.load [[ARG1_PTR]] <alignment = 1>
  // AMD-NEXT: rocdl.barrier
  // AMD-NEXT: "use"([[ARG0]], [[ARG1]])
  // AMD-NEXT: llvm.br [[JOIN]]
  // AMD: [[PADDING]]:
  // AMD-NEXT: rocdl.barrier
  // AMD-NEXT: llvm.br [[JOIN]]

  // AMD: [[DEFAULT]]:
  // AMD: [[INS:%.*]]:2 = "produce"()
  // AMD: [[ARG0_PTR:%.*]] = llvm.getelementptr [[SMEM_ADDR]][0, 0] : (!llvm.ptr<3>) -> !llvm.ptr<3>, !llvm.struct<packed (i32, i64)>
  // AMD-NEXT: llvm.store [[INS]]#0, [[ARG0_PTR]] <alignment = 1>
  // AMD-NEXT: [[ARG1_PTR:%.*]] = llvm.getelementptr [[SMEM_ADDR]][0, 1] : (!llvm.ptr<3>) -> !llvm.ptr<3>, !llvm.struct<packed (i32, i64)>
  // AMD-NEXT: llvm.store [[INS]]#1, [[ARG1_PTR]] <alignment = 1>
  // AMD-NEXT: rocdl.barrier
  // AMD-NEXT: rocdl.barrier

  %ins:2 = "produce"() : () -> (i32, i64)
  ttg.warp_specialize(%ins#0, %ins#1) attributes {allocation.offset = 0 : i32, warpGroupStartIds = array<i32: 4, 6>}
  default {
    ttg.warp_yield
  }
  partition0(%arg2: i32, %arg3: i64) num_warps(2) {
    "use"(%arg2, %arg3) : (i32, i64) -> ()
    ttg.warp_return
  }
  partition1(%arg2: i32, %arg3: i64) num_warps(2) {
    ttg.warp_return
  } : (i32, i64) -> ()
  llvm.return
}

}

// -----

module attributes {"ttg.num-warps" = 4 : i32, "ttg.total-num-warps" = 18 : i32} {

llvm.mlir.global external @global_smem() {addr_space = 3 : i32, alignment = 16 : i64} : !llvm.array<0 x i8>

// COMMON-LABEL: @partition_warpid_order
llvm.func @partition_warpid_order(%enabled: i1) attributes {allocation.offset = 32 : i32} {
  // COMMON-DAG: [[SMEM_ADDR:%.*]] = llvm.mlir.addressof @global_smem
  // COMMON-DAG: [[C0_i8:%.*]] = llvm.mlir.constant(0 : i8)
  // COMMON-DAG: [[C1_i8:%.*]] = llvm.mlir.constant(1 : i8)
  // COMMON-DAG: [[C2_i8:%.*]] = llvm.mlir.constant(2 : i8)
  // COMMON-DAG: [[EXIT_STATE:%.*]] = llvm.mlir.constant(3 : i8)

  // COMMON: [[STATE:%.*]] = llvm.load {{.*}} : !llvm.ptr<3> -> i8
  // COMMON-NEXT: llvm.switch [[STATE]] : i8
  // COMMON-NEXT: 0: [[PARTITION0:\^.*]],
  // COMMON-NEXT: 1: [[PARTITION1:\^.*]],
  // COMMON-NEXT: 2: [[PARTITION2:\^.*]]

  // COMMON: [[PARTITION0]]:
  // COMMON: "ws0_partition0"
  // COMMON: [[PARTITION1]]:
  // COMMON: "ws0_partition1"
  // COMMON: [[PARTITION2]]:
  // COMMON: "ws0_partition2"

  // COMMON: [[SMEM_BASE:%.*]] = llvm.getelementptr [[SMEM_ADDR]]

  // COMMON-NEXT: llvm.store [[C1_i8]], [[SMEM_BASE]]
  // COMMON-NEXT: [[PTR:%.*]] = llvm.getelementptr %{{[0-9]+}}[1]
  // COMMON-NEXT: llvm.store [[C1_i8]], [[PTR]]

  // COMMON-NEXT: [[PTR:%.*]] = llvm.getelementptr %{{[0-9]+}}[2]
  // COMMON-NEXT: llvm.store [[C0_i8]], [[PTR]]
  // COMMON-NEXT: [[PTR:%.*]] = llvm.getelementptr %{{[0-9]+}}[3]
  // COMMON-NEXT: llvm.store [[C0_i8]], [[PTR]]
  // COMMON-NEXT: [[PTR:%.*]] = llvm.getelementptr %{{[0-9]+}}[4]
  // COMMON-NEXT: llvm.store [[C0_i8]], [[PTR]]
  // COMMON-NEXT: [[PTR:%.*]] = llvm.getelementptr %{{[0-9]+}}[5]
  // COMMON-NEXT: llvm.store [[C0_i8]], [[PTR]]

  // COMMON-NEXT: [[PTR:%.*]] = llvm.getelementptr %{{[0-9]+}}[6]
  // COMMON-NEXT: llvm.store [[C2_i8]], [[PTR]]
  // COMMON-NEXT: [[PTR:%.*]] = llvm.getelementptr %{{[0-9]+}}[7]
  // COMMON-NEXT: llvm.store [[C2_i8]], [[PTR]]
  // COMMON-NEXT: [[PTR:%.*]] = llvm.getelementptr %{{[0-9]+}}[8]
  // COMMON-NEXT: llvm.store [[C2_i8]], [[PTR]]
  // COMMON-NEXT: [[PTR:%.*]] = llvm.getelementptr %{{[0-9]+}}[9]
  // COMMON-NEXT: llvm.store [[C2_i8]], [[PTR]]
  // COMMON-NEXT: [[PTR:%.*]] = llvm.getelementptr %{{[0-9]+}}[10]
  // COMMON-NEXT: llvm.store [[C2_i8]], [[PTR]]
  // COMMON-NEXT: [[PTR:%.*]] = llvm.getelementptr %{{[0-9]+}}[11]
  // COMMON-NEXT: llvm.store [[C2_i8]], [[PTR]]
  // COMMON-NEXT: [[PTR:%.*]] = llvm.getelementptr %{{[0-9]+}}[12]
  // COMMON-NEXT: llvm.store [[C2_i8]], [[PTR]]
  // COMMON-NEXT: [[PTR:%.*]] = llvm.getelementptr %{{[0-9]+}}[13]
  // COMMON-NEXT: llvm.store [[C2_i8]], [[PTR]]
  llvm.cond_br %enabled, ^specialize, ^done
^specialize:
  ttg.warp_specialize() attributes {allocation.offset = 0 : i32, warpGroupStartIds = array<i32: 6, 4, 10>}
  default {
    "ws0_default"() : () -> ()
    ttg.warp_yield
  }
  partition0() num_warps(4) {
    "ws0_partition0"() : () -> ()
    ttg.warp_return
  }
  partition1() num_warps(2) {
    "ws0_partition1"() : () -> ()
    ttg.warp_return
  }
  partition2() num_warps(8) {
    "ws0_partition2"() : () -> ()
    ttg.warp_return
  } : () -> ()
  llvm.br ^done
^done:
  // COMMON: llvm.store [[EXIT_STATE]],
  // CHECK: nvvm.barrier
  // AMD: rocdl.barrier
  // COMMON-NEXT: llvm.return
  llvm.return
}

}

// -----

module attributes {"ttg.num-warps" = 4 : i32, "ttg.total-num-warps" = 12 : i32} {

llvm.mlir.global external @global_smem() {addr_space = 3 : i32, alignment = 16 : i64} : !llvm.array<0 x i8>

// COMMON-LABEL: @multiple_specialize
llvm.func @multiple_specialize() attributes {allocation.offset = 32 : i32} {
  // COMMON-DAG: llvm.mlir.addressof @global_smem
  // CHECK-DAG: [[C1:%.*]] = llvm.mlir.constant(1 : i32)
  // COMMON-DAG: [[C0_i8:%.*]] = llvm.mlir.constant(0 : i8)
  // COMMON-DAG: [[C1_i8:%.*]] = llvm.mlir.constant(1 : i8)
  // COMMON-DAG: [[C2_i8:%.*]] = llvm.mlir.constant(2 : i8)
  // COMMON-DAG: [[C3_i8:%.*]] = llvm.mlir.constant(3 : i8)
  // COMMON-DAG: [[C4_i8:%.*]] = llvm.mlir.constant(4 : i8)
  // COMMON-DAG: [[C5_i8:%.*]] = llvm.mlir.constant(5 : i8)
  // COMMON-DAG: [[C6_i8:%.*]] = llvm.mlir.constant(6 : i8)

  // CHECK: llvm.switch
  // CHECK-NEXT: 0: [[WS0_PARTITION0:\^.*]],
  // CHECK-NEXT: 1: [[WS0_PARTITION1:\^.*]],
  // CHECK-NEXT: 2: [[WS0_PARTITION2:\^.*]],
  // CHECK-NEXT: 3: [[WS1_PARTITION0:\^.*]],
  // CHECK-NEXT: 4: [[WS1_PARTITION1:\^.*]],
  // CHECK-NEXT: 5: [[WS3_PARTITION0:\^.*]]
  // CHECK-NEXT: ]

  // CHECK: [[WS0_PARTITION0]]:
  // CHECK: "ws0_partition0"
  // CHECK: [[WS0_PARTITION1]]:
  // CHECK: "ws0_partition1"
  // CHECK: [[WS0_PARTITION2]]:
  // CHECK: "ws0_partition2"
  // CHECK: [[WS1_PARTITION0]]:
  // CHECK: "ws1_partition0"
  // CHECK: [[WS1_PARTITION1]]:
  // CHECK: "ws1_partition1"
  // CHECK: [[WS3_PARTITION0]]:
  // CHECK: "ws3_partition0"

  // CHECK: getelementptr
  // CHECK-NEXT: llvm.store [[C0_i8]], [[SMEM_BASE:%[0-9]+]]
  // CHECK-NEXT: [[PTR:%.*]] = llvm.getelementptr [[SMEM_BASE]][1]
  // CHECK-NEXT: llvm.store [[C0_i8]], [[PTR]]
  // CHECK-NEXT: [[PTR:%.*]] = llvm.getelementptr %{{[0-9]+}}[2]
  // CHECK-NEXT: llvm.store [[C0_i8]], [[PTR]]
  // CHECK-NEXT: [[PTR:%.*]] = llvm.getelementptr %{{[0-9]+}}[3]
  // CHECK-NEXT: llvm.store [[C0_i8]], [[PTR]]
  // CHECK-NEXT: [[PTR:%.*]] = llvm.getelementptr %{{[0-9]+}}[4]
  // CHECK-NEXT: llvm.store [[C1_i8]], [[PTR]]
  // CHECK-NEXT: [[PTR:%.*]] = llvm.getelementptr %{{[0-9]+}}[5]
  // CHECK-NEXT: llvm.store [[C1_i8]], [[PTR]]
  // CHECK-NEXT: [[PTR:%.*]] = llvm.getelementptr %{{[0-9]+}}[6]
  // CHECK-NEXT: llvm.store [[C2_i8]], [[PTR]]
  // CHECK-NEXT: [[PTR:%.*]] = llvm.getelementptr %{{[0-9]+}}[7]
  // CHECK-NEXT: llvm.store [[C2_i8]], [[PTR]]
  // CHECK: nvvm.barrier id = [[C1]] aligned = false
  // CHECK: "ws0_default"

  // AMD: llvm.switch
  // AMD-NEXT: 0: [[WS0_PARTITION0:\^bb[0-9]+]],
  // AMD-NEXT: 1: [[WS0_PARTITION1:\^bb[0-9]+]],
  // AMD-NEXT: 2: [[WS0_PARTITION2:\^bb[0-9]+]],
  // AMD-NEXT: 3: [[WS1_PARTITION0:\^bb[0-9]+]],
  // AMD-NEXT: 4: [[WS1_PARTITION1:\^bb[0-9]+]],
  // AMD-NEXT: 5: [[WS3_PARTITION0:\^bb[0-9]+]]
  // AMD-NEXT: ]

  // AMD: [[WS0_PARTITION0]]:
  // AMD: "ws0_partition0"
  // AMD: [[WS0_PARTITION1]]:
  // AMD: "ws0_partition1"
  // AMD: [[WS0_PARTITION2]]:
  // AMD: "ws0_partition2"
  // AMD: [[WS1_PARTITION0]]:
  // AMD: "ws1_partition0"
  // AMD: [[WS1_PARTITION1]]:
  // AMD: "ws1_partition1"
  // AMD: [[WS3_PARTITION0]]:
  // AMD: "ws3_partition0"

  // AMD: getelementptr
  // AMD-NEXT: llvm.store [[C0_i8]], [[SMEM_BASE:%[0-9]+]]
  // AMD-NEXT: [[PTR:%.*]] = llvm.getelementptr [[SMEM_BASE]][1]
  // AMD-NEXT: llvm.store [[C0_i8]], [[PTR]]
  // AMD-NEXT: [[PTR:%.*]] = llvm.getelementptr %{{[0-9]+}}[2]
  // AMD-NEXT: llvm.store [[C0_i8]], [[PTR]]
  // AMD-NEXT: [[PTR:%.*]] = llvm.getelementptr %{{[0-9]+}}[3]
  // AMD-NEXT: llvm.store [[C0_i8]], [[PTR]]
  // AMD-NEXT: [[PTR:%.*]] = llvm.getelementptr %{{[0-9]+}}[4]
  // AMD-NEXT: llvm.store [[C1_i8]], [[PTR]]
  // AMD-NEXT: [[PTR:%.*]] = llvm.getelementptr %{{[0-9]+}}[5]
  // AMD-NEXT: llvm.store [[C1_i8]], [[PTR]]
  // AMD-NEXT: [[PTR:%.*]] = llvm.getelementptr %{{[0-9]+}}[6]
  // AMD-NEXT: llvm.store [[C2_i8]], [[PTR]]
  // AMD-NEXT: [[PTR:%.*]] = llvm.getelementptr %{{[0-9]+}}[7]
  // AMD-NEXT: llvm.store [[C2_i8]], [[PTR]]
  // AMD: rocdl.barrier
  // AMD: "ws0_default"

  ttg.warp_specialize() attributes {allocation.offset = 0 : i32, warpGroupStartIds = array<i32: 4, 8, 10>}
  default {
    "ws0_default"() : () -> ()
    ttg.warp_yield
  }
  partition0() num_warps(4) {
    "ws0_partition0"() : () -> ()
    ttg.warp_return
  }
  partition1() num_warps(2) {
    "ws0_partition1"() : () -> ()
    ttg.warp_return
  }
  partition2() num_warps(2) {
    "ws0_partition2"() : () -> ()
    ttg.warp_return
  } : () -> ()

  // CHECK: getelementptr
  // CHECK-NEXT: llvm.store [[C4_i8]], [[SMEM_BASE:%[0-9]+]]
  // CHECK-NEXT: [[PTR:%.*]] = llvm.getelementptr [[SMEM_BASE]][1]
  // CHECK-NEXT: llvm.store [[C4_i8]], [[PTR]]
  // CHECK-NEXT: [[PTR:%.*]] = llvm.getelementptr %{{[0-9]+}}[2]
  // CHECK-NEXT: llvm.store [[C4_i8]], [[PTR]]
  // CHECK-NEXT: [[PTR:%.*]] = llvm.getelementptr %{{[0-9]+}}[3]
  // CHECK-NEXT: llvm.store [[C4_i8]], [[PTR]]
  // CHECK-NEXT: [[PTR:%.*]] = llvm.getelementptr %{{[0-9]+}}[4]
  // CHECK-NEXT: llvm.store [[C3_i8]], [[PTR]]
  // CHECK-NEXT: [[PTR:%.*]] = llvm.getelementptr %{{[0-9]+}}[5]
  // CHECK-NEXT: llvm.store [[C3_i8]], [[PTR]]
  // CHECK-NEXT: [[PTR:%.*]] = llvm.getelementptr %{{[0-9]+}}[6]
  // CHECK-NEXT: llvm.store [[C3_i8]], [[PTR]]
  // CHECK-NEXT: [[PTR:%.*]] = llvm.getelementptr %{{[0-9]+}}[7]
  // CHECK-NEXT: llvm.store [[C3_i8]], [[PTR]]
  // CHECK: nvvm.barrier id = [[C1]] aligned = false
  // CHECK: "ws1_default"

  // AMD: getelementptr
  // AMD-NEXT: llvm.store [[C4_i8]], [[SMEM_BASE:%[0-9]+]]
  // AMD-NEXT: [[PTR:%.*]] = llvm.getelementptr [[SMEM_BASE]][1]
  // AMD-NEXT: llvm.store [[C4_i8]], [[PTR]]
  // AMD-NEXT: [[PTR:%.*]] = llvm.getelementptr %{{[0-9]+}}[2]
  // AMD-NEXT: llvm.store [[C4_i8]], [[PTR]]
  // AMD-NEXT: [[PTR:%.*]] = llvm.getelementptr %{{[0-9]+}}[3]
  // AMD-NEXT: llvm.store [[C4_i8]], [[PTR]]
  // AMD-NEXT: [[PTR:%.*]] = llvm.getelementptr %{{[0-9]+}}[4]
  // AMD-NEXT: llvm.store [[C3_i8]], [[PTR]]
  // AMD-NEXT: [[PTR:%.*]] = llvm.getelementptr %{{[0-9]+}}[5]
  // AMD-NEXT: llvm.store [[C3_i8]], [[PTR]]
  // AMD-NEXT: [[PTR:%.*]] = llvm.getelementptr %{{[0-9]+}}[6]
  // AMD-NEXT: llvm.store [[C3_i8]], [[PTR]]
  // AMD-NEXT: [[PTR:%.*]] = llvm.getelementptr %{{[0-9]+}}[7]
  // AMD-NEXT: llvm.store [[C3_i8]], [[PTR]]
  // AMD: rocdl.barrier
  // AMD: "ws1_default"

  ttg.warp_specialize() attributes {allocation.offset = 0 : i32, warpGroupStartIds = array<i32: 8, 4>}
  default {
    "ws1_default"() : () -> ()
    ttg.warp_yield
  }
  partition0() num_warps(4) {
    "ws1_partition0"() : () -> ()
    ttg.warp_return
  }
  partition1() num_warps(4) {
    "ws1_partition1"() : () -> ()
    ttg.warp_return
  } : () -> ()

  // CHECK: "ws2_default"
  // AMD: "ws2_default"
  "ws2_default"() : () -> ()

  // CHECK: getelementptr
  // CHECK-NEXT: llvm.store [[C5_i8]], [[SMEM_BASE:%[0-9]+]]
  // CHECK-NEXT: [[PTR:%.*]] = llvm.getelementptr [[SMEM_BASE]][1]
  // CHECK-NEXT: llvm.store [[C5_i8]], [[PTR]]
  // CHECK-NEXT: [[PTR:%.*]] = llvm.getelementptr %{{[0-9]+}}[2]
  // CHECK-NEXT: llvm.store [[C5_i8]], [[PTR]]
  // CHECK-NEXT: [[PTR:%.*]] = llvm.getelementptr %{{[0-9]+}}[3]
  // CHECK-NEXT: llvm.store [[C5_i8]], [[PTR]]
  // CHECK-NEXT: [[PTR:%.*]] = llvm.getelementptr %{{[0-9]+}}[4]
  // CHECK-NEXT: llvm.store [[C5_i8]], [[PTR]]
  // CHECK-NEXT: [[PTR:%.*]] = llvm.getelementptr %{{[0-9]+}}[5]
  // CHECK-NEXT: llvm.store [[C5_i8]], [[PTR]]
  // CHECK-NEXT: [[PTR:%.*]] = llvm.getelementptr %{{[0-9]+}}[6]
  // CHECK-NEXT: llvm.store [[C5_i8]], [[PTR]]
  // CHECK-NEXT: [[PTR:%.*]] = llvm.getelementptr %{{[0-9]+}}[7]
  // CHECK-NEXT: llvm.store [[C5_i8]], [[PTR]]
  // CHECK: nvvm.barrier id = [[C1]] aligned = false
  // CHECK: "ws3_default"

  // AMD: getelementptr
  // AMD-NEXT: llvm.store [[C5_i8]], [[SMEM_BASE:%[0-9]+]]
  // AMD-NEXT: [[PTR:%.*]] = llvm.getelementptr [[SMEM_BASE]][1]
  // AMD-NEXT: llvm.store [[C5_i8]], [[PTR]]
  // AMD-NEXT: [[PTR:%.*]] = llvm.getelementptr %{{[0-9]+}}[2]
  // AMD-NEXT: llvm.store [[C5_i8]], [[PTR]]
  // AMD-NEXT: [[PTR:%.*]] = llvm.getelementptr %{{[0-9]+}}[3]
  // AMD-NEXT: llvm.store [[C5_i8]], [[PTR]]
  // AMD-NEXT: [[PTR:%.*]] = llvm.getelementptr %{{[0-9]+}}[4]
  // AMD-NEXT: llvm.store [[C5_i8]], [[PTR]]
  // AMD-NEXT: [[PTR:%.*]] = llvm.getelementptr %{{[0-9]+}}[5]
  // AMD-NEXT: llvm.store [[C5_i8]], [[PTR]]
  // AMD-NEXT: [[PTR:%.*]] = llvm.getelementptr %{{[0-9]+}}[6]
  // AMD-NEXT: llvm.store [[C5_i8]], [[PTR]]
  // AMD-NEXT: [[PTR:%.*]] = llvm.getelementptr %{{[0-9]+}}[7]
  // AMD-NEXT: llvm.store [[C5_i8]], [[PTR]]
  // AMD: rocdl.barrier
  // AMD: "ws3_default"

  ttg.warp_specialize() attributes {allocation.offset = 0 : i32, warpGroupStartIds = array<i32: 4>}
  default {
    "ws3_default"() : () -> ()
    ttg.warp_yield
  }
  partition0() num_warps(8) {
    "ws3_partition0"() : () -> ()
    ttg.warp_return
  }: () -> ()
  // COMMON: llvm.store [[C6_i8]],
  // COMMON: llvm.return
  llvm.return
}

}

// -----

module attributes {"ttg.num-warps" = 4 : i32, "ttg.total-num-warps" = 8 : i32} {

llvm.mlir.global external @global_smem() {addr_space = 3 : i32, alignment = 16 : i64} : !llvm.array<0 x i8>

// COMMON-LABEL: @cfg
llvm.func @cfg() attributes {allocation.offset = 32 : i32} {
  // CHECK-DAG: [[C1:%.*]] = llvm.mlir.constant(1 : i32)

  // COMMON: llvm.cond_br {{.*}}, [[DEFAULT:\^bb[0-9]+]], {{\^bb[0-9]+}}

  // CHECK: nvvm.barrier id = [[C1]] aligned = false
  // CHECK: "something"()[[[A:\^.*]], [[B:\^.*]]]
  // CHECK: [[A]]:
  // CHECK-NEXT: "A"
  // CHECK-NEXT: llvm.br [[JOIN:\^.*]]
  // CHECK: [[B]]:
  // CHECK-NEXT: "B"
  // CHECK-NEXT: llvm.br [[JOIN]]

  // CHECK: [[DEFAULT]]:
  // CHECK-NEXT: nvvm.barrier id = [[C1]] aligned = false
  // CHECK-NEXT: "something"()[[[A:\^.*]], [[B:\^.*]]]
  // CHECK: [[A]]:
  // CHECK-NEXT: "A"
  // CHECK-NEXT: llvm.br [[AFTER:\^.*]]
  // CHECK: [[B]]:
  // CHECK-NEXT: "B"
  // CHECK-NEXT: llvm.br [[AFTER]]
  // CHECK: [[AFTER]]:
  // CHECK-NEXT: nvvm.barrier id = [[C1]] aligned = false
  // CHECK-NEXT: llvm.return

  // AMD: rocdl.barrier
  // AMD: "something"()[[[A:\^bb[0-9]+]], [[B:\^bb[0-9]+]]]
  // AMD: [[A]]:
  // AMD-NEXT: "A"
  // AMD-NEXT: llvm.br [[JOIN:\^bb[0-9]+]]
  // AMD: [[B]]:
  // AMD-NEXT: "B"
  // AMD-NEXT: llvm.br [[JOIN]]

  // AMD: [[DEFAULT]]:
  // AMD-NEXT: rocdl.barrier
  // AMD-NEXT: "something"()[[[A:\^bb[0-9]+]], [[B:\^bb[0-9]+]]]
  // AMD: [[A]]:
  // AMD-NEXT: "A"
  // AMD-NEXT: llvm.br [[AFTER:\^bb[0-9]+]]
  // AMD: [[B]]:
  // AMD-NEXT: "B"
  // AMD-NEXT: llvm.br [[AFTER]]
  // AMD: [[AFTER]]:
  // AMD-NEXT: rocdl.barrier
  // AMD-NEXT: llvm.return

  ttg.warp_specialize() attributes {allocation.offset = 0 : i32, warpGroupStartIds = array<i32: 4>}
  default {
    "something"()[^A, ^B] : () -> ()
  ^A:
   "A"() : () -> ()
    ttg.warp_yield
  ^B:
   "B"() : () -> ()
    ttg.warp_yield
  }
  partition0() num_warps(4) {
    "something"()[^A, ^B] : () -> ()
  ^A:
   "A"() : () -> ()
    ttg.warp_return
  ^B:
   "B"() : () -> ()
    ttg.warp_return
  } : () -> ()
  llvm.return
}

}

// -----

module attributes {"ttg.num-warps" = 4 : i32, "ttg.total-num-warps" = 8 : i32} {

llvm.mlir.global external @global_smem() {addr_space = 3 : i32, alignment = 16 : i64} : !llvm.array<0 x i8>

// COMMON-LABEL: @no_captures
// COMMON-NOT: llvm.load
// COMMON-NOT: llvm.store
llvm.func @no_captures() attributes {allocation.offset = 0 : i32} {
  ttg.warp_specialize() attributes {warpGroupStartIds = array<i32: 4>}
  default {
    ttg.warp_yield
  }
  partition0() num_warps(4) {
    ttg.warp_return
  } : () -> ()
  llvm.return
}

}

// -----

module attributes {"ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.total-num-warps" = 6 : i32} {

llvm.mlir.global external @global_smem() {addr_space = 3 : i32, alignment = 16 : i64} : !llvm.array<0 x i8>

// COMMON-LABEL: @type_conversion_results
// COMMON-NOT: !tt.ptr<i32>
// COMMON-NOT: unrealized_conversion_cast
llvm.func @type_conversion_results() attributes {allocation.offset = 0 : i32} {
  // COMMON: [[CAP:%.*]] = "produce"
  %cap = "produce"() : () -> !llvm.ptr<1>
  %0 = builtin.unrealized_conversion_cast %cap : !llvm.ptr<1> to !tt.ptr<i32>
  %1 = ttg.warp_specialize(%0) attributes {allocation.offset = 0 : i32, warpGroupStartIds = array<i32: 4>}
  default {
    // COMMON: llvm.br [[AFTER:\^.*]]([[CAP]] : !llvm.ptr<1>)
    ttg.warp_yield %0 : !tt.ptr<i32>
  }
  partition0(%arg1: !tt.ptr<i32>) num_warps(2) {
    %3 = builtin.unrealized_conversion_cast %arg1 : !tt.ptr<i32> to !llvm.ptr<1>
    %4 = llvm.load %3 : !llvm.ptr<1> -> i32
    ttg.warp_return
  } : (!tt.ptr<i32>) -> !tt.ptr<i32>
  // COMMON: [[AFTER]]([[OUT:%.*]]: !llvm.ptr<1>):
  %2 = builtin.unrealized_conversion_cast %1 : !tt.ptr<i32> to !llvm.ptr<1>
  // COMMON: "use"([[OUT]])
  "use"(%2) : (!llvm.ptr<1>) -> ()
  llvm.return
}

}

// -----

module attributes {"ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.total-num-warps" = 8 : i32} {

llvm.mlir.global external @global_smem() {addr_space = 3 : i32, alignment = 16 : i64} : !llvm.array<0 x i8>

// COMMON-LABEL: @capture_function_arg
llvm.func @capture_function_arg(%arg0: i32) attributes {allocation.offset = 0 : i32} {
  ttg.warp_specialize(%arg0) attributes {allocation.offset = 0 : i32, warpGroupStartIds = array<i32: 4>}
  default {
    ttg.warp_yield
  }
  partition0(%arg1: i32) num_warps(4) {
    // COMMON: "use"(%arg0)
    "use"(%arg1) : (i32) -> ()
    ttg.warp_return
  } : (i32) -> ()
  llvm.return
}

// COMMON-LABEL: @type_conversion_func_arg
llvm.func @type_conversion_func_arg(%arg0: !llvm.ptr<1>) attributes {allocation.offset = 0 : i32} {
  %0 = builtin.unrealized_conversion_cast %arg0 : !llvm.ptr<1> to !tt.ptr<i32>
  ttg.warp_specialize(%0) attributes {allocation.offset = 0 : i32, warpGroupStartIds = array<i32: 4>}
  default {
    ttg.warp_yield
  }
  partition0(%arg1: !tt.ptr<i32>) num_warps(4) {
    %1 = builtin.unrealized_conversion_cast %arg1 : !tt.ptr<i32> to !llvm.ptr<1>
    // COMMON: "use"(%arg0)
    "use"(%1) : (!llvm.ptr<1>) -> ()
    ttg.warp_return
  } : (!tt.ptr<i32>) -> ()
  llvm.return
}

// COMMON-LABEL: @trivial_remat
llvm.func @trivial_remat() attributes {allocation.offset = 0 : i32} {
  // COMMON-DAG: [[CAP0:%.*]] = llvm.mlir.constant(0 : i32)
  // COMMON-DAG: [[CAP1:%.*]] = llvm.mlir.addressof @global_smem : !llvm.ptr<3>

  %0 = llvm.mlir.constant(0 : i32) : i32
  %1 = llvm.mlir.addressof @global_smem : !llvm.ptr<3>
  ttg.warp_specialize(%0, %1) attributes {allocation.offset = 0 : i32, warpGroupStartIds = array<i32: 4>}
  default {
    ttg.warp_yield
  }
  partition0(%arg0: i32, %arg1: !llvm.ptr<3>) num_warps(4) {
  // CHECK: ^bb4:
    // CHECK-NEXT: "use"([[CAP0]], [[CAP1]])
  // AMD: ^bb4:
    // AMD-NEXT: "use"([[CAP0]], [[CAP1]])
    "use"(%arg0, %arg1) : (i32, !llvm.ptr<3>) -> ()
    // COMMON-NEXT: llvm.br
    ttg.warp_return
  } : (i32, !llvm.ptr<3>) -> ()
  llvm.return
}

// COMMON-LABEL: @remat_subgraph
llvm.func @remat_subgraph(%arg0: i32, %arg1: i32) attributes {allocation.offset = 0 : i32} {
  // COMMON-DAG: [[ADDR:%.*]] = llvm.mlir.addressof @global_smem : !llvm.ptr<3>

  %0 = llvm.mlir.addressof @global_smem : !llvm.ptr<3>
  %1 = llvm.getelementptr %0[%arg0] : (!llvm.ptr<3>, i32) -> !llvm.ptr<3>, i32
  %2 = llvm.add %arg0, %arg1 : i32
  %3 = llvm.mul %2, %arg1 : i32
  %4 = llvm.urem %2, %3 : i32
  ttg.warp_specialize(%1, %4) attributes {allocation.offset = 0 : i32, warpGroupStartIds = array<i32: 4>}
  default {
    ttg.warp_yield
  }
  partition0(%arg2: !llvm.ptr<3>, %arg3: i32) num_warps(4) {
  // CHECK: ^bb4:
    // CHECK-NEXT: [[ADD:%.*]] = llvm.add %arg0, %arg1 : i32
    // CHECK-NEXT: [[MUL:%.*]] = llvm.mul [[ADD]], %arg1 : i32
    // CHECK-NEXT: [[UREM:%.*]] = llvm.urem [[ADD]], [[MUL]] : i32
    // CHECK-NEXT: [[PTR:%.*]] = llvm.getelementptr [[ADDR]][%arg0]
    // CHECK-NEXT: "use"([[PTR]], [[UREM]])
  // AMD: ^bb4:
    // AMD-NEXT: [[ADD:%.*]] = llvm.add %arg0, %arg1 : i32
    // AMD-NEXT: [[MUL:%.*]] = llvm.mul [[ADD]], %arg1 : i32
    // AMD-NEXT: [[UREM:%.*]] = llvm.urem [[ADD]], [[MUL]] : i32
    // AMD-NEXT: [[PTR:%.*]] = llvm.getelementptr [[ADDR]][%arg0]
    // AMD-NEXT: "use"([[PTR]], [[UREM]])
    "use"(%arg2, %arg3) : (!llvm.ptr<3>, i32) -> ()
    // COMMON-NEXT: llvm.br
    ttg.warp_return
  } : (!llvm.ptr<3>, i32) -> ()
  llvm.return
}

}

// -----

module attributes {ttg.maxnreg = 80 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.total-num-warps" = 16 : i32} {

llvm.mlir.global external @global_smem() {addr_space = 3 : i32, alignment = 16 : i64} : !llvm.array<0 x i8>

// CHECK-LABEL: @dynamic_register_reallocation
llvm.func @dynamic_register_reallocation(%run: i1) attributes {allocation.offset = 0 : i32} {
  // CHECK-DAG: [[C1:%.*]] = llvm.mlir.constant(1 : i32)

  // CHECK: cond_br %{{.*}}, [[ENTRY:\^.*]], [[SWITCH_LOOP:\^.*]]

  // CHECK: [[SWITCH_LOOP]]:
  // CHECK-NEXT: nvvm.setmaxregister decrease 24
  // CHECK-NEXT: nvvm.barrier id = [[C1]] aligned = false
  // CHECK: llvm.switch
  // CHECK-NEXT: 0: [[PARTITION0:\^.*]],
  // CHECK-NEXT: 1: [[PARTITION1:\^.*]],
  // CHECK-NEXT: 2: [[PARTITION2:\^.*]]
  // CHECK-NEXT: ]

  // CHECK: [[PARTITION0]]:
  // CHECK-NEXT: nvvm.setmaxregister increase 80
  // CHECK-NEXT: nvvm.barrier id = [[C1]] aligned = false
  // CHECK-NEXT: "partition0"()
  // CHECK-NEXT: nvvm.barrier id = [[C1]] aligned = false
  // CHECK-NEXT: nvvm.setmaxregister decrease 24

  // CHECK: [[PARTITION1]]:
  // CHECK-NEXT: nvvm.setmaxregister increase 48
  // CHECK-NEXT: nvvm.barrier id = [[C1]] aligned = false
  // CHECK-NEXT: "partition1"()
  // CHECK-NEXT: nvvm.barrier id = [[C1]] aligned = false
  // CHECK-NEXT: nvvm.setmaxregister decrease 24

  // CHECK: [[PARTITION2]]:
  // CHECK-NEXT: nvvm.setmaxregister increase 128
  // CHECK-NEXT: nvvm.barrier id = [[C1]] aligned = false
  // CHECK-NEXT: "partition2"()
  // CHECK-NEXT: nvvm.barrier id = [[C1]] aligned = false
  // CHECK-NEXT: nvvm.setmaxregister decrease 24

  // CHECK: [[ENTRY]]:
  // CHECK-NEXT: nvvm.setmaxregister increase 248

  // CHECK: nvvm.barrier id = [[C1]] aligned = false
  // CHECK-NEXT: setmaxregister decrease 152
  // CHECK-NEXT: nvvm.barrier id = [[C1]] aligned = false
  // CHECK: "default"
  // CHECK: nvvm.barrier id = [[C1]] aligned = false
  // CHECK-NEXT: setmaxregister increase 248

  llvm.cond_br %run, ^launch, ^exit
^launch:
  ttg.warp_specialize() attributes {allocation.offset = 0 : i32, warpGroupStartIds = array<i32: 4, 8, 12>, actualRegisters = array<i32: 152, 80, 48, 128>}
  default {
    "default"() : () -> ()
    ttg.warp_yield
  }
  partition0() num_warps(4) {
    "partition0"() : () -> ()
    ttg.warp_return
  }
  partition1() num_warps(4) {
    "partition1"() : () -> ()
    ttg.warp_return
  }
  partition2() num_warps(4) {
    "partition2"() : () -> ()
    ttg.warp_return
  } : () -> ()
  llvm.br ^exit
^exit:
  llvm.return
}

}

// -----

module attributes {ttg.maxnreg = 128 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.total-num-warps" = 16 : i32} {

llvm.mlir.global external @global_smem() {addr_space = 3 : i32, alignment = 16 : i64} : !llvm.array<0 x i8>

// CHECK-LABEL: @dynamic_register_reallocation
llvm.func @dynamic_register_reallocation_overalloc() attributes {allocation.offset = 0 : i32} {
  // CHECK-DAG: [[C1:%.*]] = llvm.mlir.constant(1 : i32)

  // CHECK: cond_br %{{.*}}, [[ENTRY:\^.*]], [[SWITCH_LOOP:\^.*]]

  // CHECK: [[SWITCH_LOOP]]:
  // CHECK-NEXT: nvvm.setmaxregister decrease 80
  // CHECK-NEXT: nvvm.barrier id = [[C1]] aligned = false
  // CHECK-NEXT: llvm.switch [[WID:%.*]] : i32, [[LOW:\^bb[0-9]+]] [
  // CHECK-NEXT: 8: [[HIGH:\^bb[0-9]+]]
  // CHECK: 15: [[HIGH]]

  // CHECK: [[LOW]]:
  // CHECK-NEXT: nvvm.setmaxregister decrease 24
  // CHECK-NEXT: llvm.br [[PARTITION0:\^bb[0-9]+]]
  // CHECK: [[LOW_DONE:\^bb[0-9]+]]:
  // CHECK-NEXT: nvvm.barrier id = [[C1]] aligned = false
  // CHECK-NEXT: nvvm.setmaxregister increase 80

  // The split quartet and the adjacent quartet use the same high cap.
  // CHECK: [[HIGH]]:
  // CHECK-NEXT: nvvm.setmaxregister increase 192
  // CHECK-NEXT: llvm.switch [[WID]] : i32, [[PARTITION1:\^bb[0-9]+]] [
  // CHECK-NEXT: 12: [[PARTITION2:\^bb[0-9]+]],
  // CHECK-NEXT: 13: [[PARTITION2]],
  // CHECK-NEXT: 14: [[PARTITION3:\^bb[0-9]+]],
  // CHECK-NEXT: 15: [[PARTITION3]]
  // CHECK-NEXT: ]
  // CHECK: [[HIGH_DONE:\^bb[0-9]+]]:
  // CHECK-NEXT: nvvm.barrier id = [[C1]] aligned = false
  // CHECK-NEXT: nvvm.setmaxregister decrease 80

  // CHECK: [[PARTITION0]]:
  // CHECK-NEXT: "partition0"()
  // CHECK-NEXT: llvm.br [[LOW_DONE]]
  // CHECK: [[PARTITION1]]:
  // CHECK-NEXT: "partition1"()
  // CHECK-NEXT: llvm.br [[HIGH_DONE]]
  // CHECK: [[PARTITION2]]:
  // CHECK-NEXT: "partition2"()
  // CHECK-NEXT: llvm.br [[HIGH_DONE]]
  // CHECK: [[PARTITION3]]:
  // CHECK-NEXT: "partition3"()
  // CHECK-NEXT: llvm.br [[HIGH_DONE]]

  // CHECK: [[ENTRY]]:
  // CHECK-NEXT: nvvm.setmaxregister increase 256

  // CHECK: nvvm.barrier id = [[C1]] aligned = false
  // CHECK-NEXT: setmaxregister decrease 104
  // CHECK: "default"
  // CHECK: nvvm.barrier id = [[C1]] aligned = false
  // CHECK-NEXT: setmaxregister increase 256

  ttg.warp_specialize() attributes {allocation.offset = 0 : i32, warpGroupStartIds = array<i32: 4, 8, 12, 14>, actualRegisters = array<i32: 104, 24, 192, 192, 192>}
  default {
    "default"() : () -> ()
    ttg.warp_yield
  }
  partition0() num_warps(4) {
    "partition0"() : () -> ()
    ttg.warp_return
  }
  partition1() num_warps(4) {
    "partition1"() : () -> ()
    ttg.warp_return
  }
  partition2() num_warps(2) {
    "partition2"() : () -> ()
    ttg.warp_return
  }
  partition3() num_warps(2) {
    "partition3"() : () -> ()
    ttg.warp_return
  } : () -> ()
  llvm.return
}

}

// -----

module attributes {tlx.enable_paired_cta_mma = true, "tlx.cluster_sync_kernel_init" = true, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.total-num-warps" = 6 : i32, "ttg.cluster-dim-x" = 2 : i32} {

llvm.mlir.global external @global_smem() {addr_space = 3 : i32, alignment = 16 : i64} : !llvm.array<0 x i8>

// CHECK-LABEL: @paired_cta_cluster_sync

// non default warps arrive before jumping to switch loop
// CHECK: llvm.inline_asm
// CHECK-SAME: @!$0 barrier.cluster.arrive.relaxed.aligned
// CHECK-NEXT: llvm.cond_br

// default warps keep arrive/wait after bar init
// CHECK: mbarrier.init.shared::cta.b64
// CHECK-NEXT: nvvm.cluster.arrive aligned
// CHECK-NEXT: nvvm.cluster.wait aligned

llvm.func @paired_cta_cluster_sync(%a: !llvm.ptr<3>, %b: i1) attributes {allocation.offset = 0 : i32} {
  %c = llvm.inline_asm has_side_effects asm_dialect = att operand_attrs = [] "@$0 mbarrier.init.shared::cta.b64 [$1], 2;", "b,r" %b, %a : (i1, !llvm.ptr<3>) -> !llvm.void
  nvvm.cluster.arrive aligned
  nvvm.cluster.wait aligned
  ttg.warp_specialize() attributes {allocation.offset = 0 : i32, warpGroupStartIds = array<i32: 4>}
  default {
    ttg.warp_yield
  }
  partition0() num_warps(1) {
    %1 = llvm.mlir.constant(32 : i32) : i32
    ttg.warp_return
  } : () -> ()
  llvm.return
}
}

// -----

// Test that explicit_cluster_sync suppresses the auto-inserted
// barrier.cluster.arrive.aligned for non-default warps. When the user manages
// cluster sync manually, the compiler must not inject the predicated arrive
// before the default/partition branch.
module attributes {tlx.enable_paired_cta_mma = true, tlx.explicit_cluster_sync = true, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.total-num-warps" = 6 : i32, "ttg.cluster-dim-x" = 2 : i32} {

llvm.mlir.global external @global_smem() {addr_space = 3 : i32, alignment = 16 : i64} : !llvm.array<0 x i8>

// CHECK-LABEL: @explicit_cluster_sync_no_ws_arrive

// No cluster arrive for non-default warps, because of explicit cluster sync mod attr
// CHECK-NOT: barrier.cluster.arrive
// CHECK-NOT: nvvm.cluster.arrive

llvm.func @explicit_cluster_sync_no_ws_arrive(%a: !llvm.ptr<3>, %b: i1) attributes {allocation.offset = 0 : i32} {
  %c = llvm.inline_asm has_side_effects asm_dialect = att operand_attrs = [] "@$0 mbarrier.init.shared::cta.b64 [$1], 2;", "b,r" %b, %a : (i1, !llvm.ptr<3>) -> !llvm.void
  nvvm.cluster.wait aligned
  ttg.warp_specialize() attributes {allocation.offset = 0 : i32, warpGroupStartIds = array<i32: 4>}
  default {
    ttg.warp_yield
  }
  partition0() num_warps(1) {
    %1 = llvm.mlir.constant(32 : i32) : i32
    ttg.warp_return
  } : () -> ()
  llvm.return
}
}

// -----

// Test cluster sync insertion for both init and cleanup phases.
// Init: non-default warps arrive before entering the switch loop so default
//       warps can complete cluster-wide bar init.
// Cleanup: non-default warps arrive at partition end so default warps can
//          proceed with cluster-wide TMEM dealloc.
module attributes {"tlx.cluster_sync_kernel_init" = true, "tlx.cluster_sync_kernel_cleanup" = true, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.total-num-warps" = 6 : i32, "ttg.cluster-dim-x" = 2 : i32} {

llvm.mlir.global external @global_smem() {addr_space = 3 : i32, alignment = 16 : i64} : !llvm.array<0 x i8>

// CHECK-LABEL: @cluster_sync_init_and_cleanup

// Init: non-default warps arrive before the default/partition branch
// CHECK: llvm.inline_asm
// CHECK-SAME: @!$0 barrier.cluster.arrive.relaxed.aligned
// CHECK-NEXT: llvm.cond_br

// Cleanup: non-default warps arrive at partition end before looping back
// CHECK: "use"
// CHECK: nvvm.cluster.arrive aligned
// CHECK-NEXT: llvm.br

// Default warps: arrive/wait after bar init
// CHECK: mbarrier.init.shared::cta.b64
// CHECK-NEXT: nvvm.cluster.arrive aligned
// CHECK-NEXT: nvvm.cluster.wait aligned

llvm.func @cluster_sync_init_and_cleanup(%a: !llvm.ptr<3>, %b: i1) attributes {allocation.offset = 0 : i32} {
  %c = llvm.inline_asm has_side_effects asm_dialect = att operand_attrs = [] "@$0 mbarrier.init.shared::cta.b64 [$1], 2;", "b,r" %b, %a : (i1, !llvm.ptr<3>) -> !llvm.void
  nvvm.cluster.arrive aligned
  nvvm.cluster.wait aligned
  ttg.warp_specialize() attributes {allocation.offset = 0 : i32, warpGroupStartIds = array<i32: 4>}
  default {
    ttg.warp_yield
  }
  partition0() num_warps(1) {
    %1 = llvm.mlir.constant(42 : i32) : i32
    "use"(%1) : (i32) -> ()
    ttg.warp_return
  } : () -> ()
  llvm.return
}
}

// -----

module attributes {ttg.maxnreg = 80 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.total-num-warps" = 8 : i32} {

llvm.mlir.global external @global_smem() {addr_space = 3 : i32, alignment = 16 : i64} : !llvm.array<0 x i8>

// CHECK-LABEL: @gsan_dynamic_register_reallocation_disabled
llvm.func @gsan_dynamic_register_reallocation_disabled() attributes {allocation.offset = 0 : i32} {
  // CHECK-NOT: nvvm.setmaxregister
  // CHECK: llvm.return
  ttg.warp_specialize() attributes {allocation.offset = 0 : i32, warpGroupStartIds = array<i32: 4>, actualRegisters = array<i32: 152, 80>, "tti.disable_setmaxregister"}
  default {
    "default"() : () -> ()
    ttg.warp_yield
  }
  partition0() num_warps(4) {
    "partition0"() : () -> ()
    ttg.warp_return
  } : () -> ()
  llvm.return
}

}

// -----

// When the module is marked single-warp-specialize, worker warps are dispatched
// to their partition directly from `wid` -- there is no SMEM state-id load and
// no switch table, and each partition branches to the shared exit/return block
// instead of looping back to the switch. The dispatch is target independent, so
// it is checked with COMMON for both the NVIDIA and AMD backends.
module attributes {"ttg.num-warps" = 4 : i32, "ttg.total-num-warps" = 16 : i32, "ttg.single-warp-specialize" = true} {

llvm.mlir.global external @global_smem() {addr_space = 3 : i32, alignment = 16 : i64} : !llvm.array<0 x i8>

// COMMON-LABEL: @single_ws_dispatch
llvm.func @single_ws_dispatch() attributes {allocation.offset = 32 : i32} {
  // COMMON: llvm.cond_br %{{.*}}, [[BODY:\^bb[0-9]+]], [[SWITCH_LOOP:\^bb[0-9]+]]

  // COMMON: [[SWITCH_LOOP]]:
  // No SMEM state id: neither a state load nor a switch table is generated.
  // COMMON-NOT: llvm.switch
  // COMMON-NOT: llvm.load
  // COMMON: [[UGE_HI:%.*]] = llvm.icmp "uge" [[WID:%.*]], %{{.*}}
  // COMMON-NEXT: llvm.cond_br [[UGE_HI]], [[P2:\^bb[0-9]+]], [[NEXT:\^bb[0-9]+]]
  // COMMON: [[NEXT]]:
  // COMMON-NEXT: [[UGE_LO:%.*]] = llvm.icmp "uge" [[WID]], %{{.*}}
  // COMMON-NEXT: llvm.cond_br [[UGE_LO]], [[P1:\^bb[0-9]+]], [[P0PRE:\^bb[0-9]+]]
  // COMMON: [[P0PRE]]:
  // COMMON-NEXT: llvm.br [[P0:\^bb[0-9]+]]

  // COMMON: [[EXIT:\^bb[0-9]+]]:
  // COMMON-NEXT: llvm.return

  // Each partition runs once and branches to the exit block (no loop back).
  // COMMON: [[P0]]:
  // COMMON: "partition0"
  // COMMON-NEXT: llvm.br [[EXIT]]
  ttg.warp_specialize() attributes {allocation.offset = 0 : i32, warpGroupStartIds = array<i32: 4, 8, 12>}
  default {
    "default"() : () -> ()
    ttg.warp_yield
  }
  partition0() num_warps(4) {
    "partition0"() : () -> ()
    ttg.warp_return
  }
  partition1() num_warps(4) {
    "partition1"() : () -> ()
    ttg.warp_return
  }
  partition2() num_warps(4) {
    "partition2"() : () -> ()
    ttg.warp_return
  } : () -> ()
  llvm.return
}

}

// -----

// Single-warp-specialize keeps the register de-allocation on entry to each
// region (SwitchLoopStart / WorkerPartitionStart / DefaultPartitionStart) but
// drops the restoration at region end: warp_return and warp_yield no longer
// emit a trailing barrier or setmaxregister. NVIDIA-specific (setmaxregister).
module attributes {ttg.maxnreg = 80 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.total-num-warps" = 16 : i32, "ttg.single-warp-specialize" = true} {

llvm.mlir.global external @global_smem() {addr_space = 3 : i32, alignment = 16 : i64} : !llvm.array<0 x i8>

// CHECK-LABEL: @single_ws_no_end_realloc
llvm.func @single_ws_no_end_realloc() attributes {allocation.offset = 0 : i32} {
  // Entry de-allocation in the switch loop is preserved.
  // CHECK: nvvm.setmaxregister decrease 24

  // A partition restores its registers on entry, then ends with just a branch:
  // no trailing barrier and no setmaxregister restore.
  // CHECK: nvvm.setmaxregister increase 80
  // CHECK-NEXT: nvvm.barrier id = %{{[0-9]+}} aligned = false
  // CHECK-NEXT: "partition0"
  // CHECK-NEXT: llvm.br

  // The default region likewise ends with just a branch.
  // CHECK: "default"
  // CHECK-NEXT: llvm.br
  ttg.warp_specialize() attributes {allocation.offset = 0 : i32, warpGroupStartIds = array<i32: 4, 8, 12>, actualRegisters = array<i32: 152, 80, 48, 128>}
  default {
    "default"() : () -> ()
    ttg.warp_yield
  }
  partition0() num_warps(4) {
    "partition0"() : () -> ()
    ttg.warp_return
  }
  partition1() num_warps(4) {
    "partition1"() : () -> ()
    ttg.warp_return
  }
  partition2() num_warps(4) {
    "partition2"() : () -> ()
    ttg.warp_return
  } : () -> ()
  llvm.return
}

}

// -----

module attributes {"ttg.num-warps" = 4 : i32, "ttg.total-num-warps" = 12 : i32} {

llvm.mlir.global external @global_smem() {addr_space = 3 : i32, alignment = 16 : i64} : !llvm.array<0 x i8>

// The opaque zero TMEM base is rematerialized only into a partition that issues
// tcgen05 MMAs; other partitions get a literal zero.
// COMMON-LABEL: @remat_tmem_opaque_zero
llvm.func @remat_tmem_opaque_zero() attributes {allocation.offset = 0 : i32} {
  %z = llvm.inline_asm has_side_effects asm_dialect = att "{ .reg .b32 tz; mov.u32 tz, %nctaid.x; shr.u32 $0, tz, 31; }", "=r" : () -> i32
  %c = llvm.mlir.constant(128 : i32) : i32
  %a = llvm.add %z, %c : i32
  %p = llvm.inttoptr %a : i32 to !llvm.ptr<6>
  %c2 = llvm.mlir.constant(256 : i32) : i32
  %a2 = llvm.add %z, %c2 : i32
  %p2 = llvm.inttoptr %a2 : i32 to !llvm.ptr<6>
  ttg.warp_specialize(%p, %p2) attributes {allocation.offset = 0 : i32, warpGroupStartIds = array<i32: 4, 8>}
  default {
    ttg.warp_yield
  }
  partition0(%arg0: !llvm.ptr<6>, %arg1: !llvm.ptr<6>) num_warps(4) {
    // Both captures share one opaque zero, and their clones come after it.
    // COMMON: [[Z:%.*]] = llvm.inline_asm has_side_effects {{.*}}%nctaid.x
    // COMMON-NEXT: [[A2:%.*]] = llvm.add [[Z]],
    // COMMON-NEXT: [[P2:%.*]] = llvm.inttoptr [[A2]]
    // COMMON-NEXT: [[A:%.*]] = llvm.add [[Z]],
    // COMMON-NEXT: [[P:%.*]] = llvm.inttoptr [[A]]
    // COMMON-NEXT: llvm.inline_asm has_side_effects {{.*}}tcgen05.mma{{.*}} [[P]], [[P2]]
    llvm.inline_asm has_side_effects asm_dialect = att "tcgen05.mma.cta_group::1.kind::f16 [$0], [$1], 0, 0, 0;", "r,r" %arg0, %arg1 : (!llvm.ptr<6>, !llvm.ptr<6>) -> ()
    ttg.warp_return
  }
  partition1(%arg0: !llvm.ptr<6>, %arg1: !llvm.ptr<6>) num_warps(4) {
    // COMMON-NOT: nctaid.x
    // COMMON: [[Q2:%.*]] = llvm.inttoptr
    // COMMON: [[Q:%.*]] = llvm.inttoptr
    // COMMON-NEXT: "use"([[Q]], [[Q2]])
    "use"(%arg0, %arg1) : (!llvm.ptr<6>, !llvm.ptr<6>) -> ()
    ttg.warp_return
  } : (!llvm.ptr<6>, !llvm.ptr<6>) -> ()
  llvm.return
}

}

// -----

module attributes {"ttg.num-warps" = 4 : i32, "ttg.total-num-warps" = 8 : i32, "ttg.tensor_memory_size" = 128 : i32} {

llvm.mlir.global external @global_smem() {addr_space = 3 : i32, alignment = 16 : i64} : !llvm.array<0 x i8>

// With tensor memory, direct-dispatch workers wait at their return until the
// default warp group reaches its return, after the tensor memory teardown.
// COMMON-LABEL: @direct_dispatch_tmem_teardown
llvm.func @direct_dispatch_tmem_teardown() attributes {allocation.offset = 32 : i32} {
  // CHECK-DAG: [[C1:%.*]] = llvm.mlir.constant(1 : i32)
  // CHECK-NOT: llvm.switch
  // CHECK: "partition0"
  // CHECK-NEXT: llvm.br
  // CHECK-NEXT: ^bb{{[0-9]+}}:
  // CHECK-NEXT: nvvm.barrier id = [[C1]] aligned = false
  // CHECK-NEXT: llvm.return
  // CHECK: "teardown"
  // CHECK-NEXT: nvvm.barrier id = [[C1]] aligned = false
  // CHECK-NEXT: llvm.return
  ttg.warp_specialize() attributes {allocation.offset = 0 : i32, warpGroupStartIds = array<i32: 4>}
  default {
    "default"() : () -> ()
    ttg.warp_yield
  }
  partition0() num_warps(4) {
    "partition0"() : () -> ()
    ttg.warp_return
  } : () -> ()
  "teardown"() : () -> ()
  llvm.return
}

}
