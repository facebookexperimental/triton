// RUN: triton-opt %s --triton-nvidia-interleave-tmem --allow-unregistered-dialect | FileCheck %s
// RUN: env TRITON_DISABLE_WSBARRIER_REORDER=1 triton-opt %s --triton-nvidia-interleave-tmem --allow-unregistered-dialect | FileCheck %s --check-prefix=TARGETED

#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [4, 2], order = [1, 0]}>
#linear64 = #ttg.linear<{register = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16]], lane = [[1, 0], [2, 0], [4, 0], [8, 0], [16, 0]], warp = [[32, 0], [64, 0], [0, 32]], block = []}>
#linear128 = #ttg.linear<{register = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [0, 32]], lane = [[1, 0], [2, 0], [4, 0], [8, 0], [16, 0]], warp = [[32, 0], [64, 0], [0, 64]], block = []}>

#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#barrier_shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 64, colStride = 1>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, ttg.target = "cuda:100"} {

// CHECK-LABEL: @sink_load
tt.func public @sink_load(%arg0: !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>,
                          %arg1: tensor<128x128xf16, #blocked>,
                          %arg2: !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>)
                          -> (tensor<128x64xf16, #blocked>, tensor<128x64xf16, #blocked>, tensor<128x128xf16, #blocked>) {

  %subslice0 = ttng.tmem_subslice %arg0 {offset = 0 : i32} : !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable> -> !ttg.memdesc<128x64xf32, #tmem, #ttng.tensor_memory, mutable, 128x128>
  %subtile0 = ttng.tmem_load %subslice0 : !ttg.memdesc<128x64xf32, #tmem, #ttng.tensor_memory, mutable, 128x128> -> tensor<128x64xf32, #linear64>
  %outLHS = ttg.convert_layout %subtile0 : tensor<128x64xf32, #linear64> -> tensor<128x64xf32, #blocked>
  %subslice1 = ttng.tmem_subslice %arg0 {offset = 64 : i32} : !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable> -> !ttg.memdesc<128x64xf32, #tmem, #ttng.tensor_memory, mutable, 128x128>
  %subtile1 = ttng.tmem_load %subslice1 : !ttg.memdesc<128x64xf32, #tmem, #ttng.tensor_memory, mutable, 128x128> -> tensor<128x64xf32, #linear64>
  %outRHS = ttg.convert_layout %subtile1 : tensor<128x64xf32, #linear64> -> tensor<128x64xf32, #blocked>

  // CHECK: ttg.local_alloc
  // CHECK: [[LHS:%.+]] = ttng.tmem_load
  // CHECK-NEXT: [[LHS_LAYOUT:%.+]] = ttg.convert_layout [[LHS]]
  // CHECK-NEXT: arith.truncf [[LHS_LAYOUT]]
  // CHECK-NEXT: [[RHS:%.+]] = ttng.tmem_load
  // CHECK-NEXT: [[RHS_LAYOUT:%.+]] = ttg.convert_layout [[RHS]]
  %4 = ttg.local_alloc %arg1 : (tensor<128x128xf16, #blocked>) -> !ttg.memdesc<128x128xf16, #shared, #smem>
  %5 = arith.truncf %outLHS : tensor<128x64xf32, #blocked> to tensor<128x64xf16, #blocked>

  %true = arith.constant true
  %cst = arith.constant dense<0.000000e+00> : tensor<128x128xf32, #linear128>
  ttng.tmem_store %cst, %arg2, %true : tensor<128x128xf32, #linear128> -> !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
  %6 = arith.truncf %outRHS : tensor<128x64xf32, #blocked> to tensor<128x64xf16, #blocked>

  // CHECK: ttng.tmem_store
  // CHECK-NEXT: arith.truncf [[RHS_LAYOUT]]
  // CHECK: ttng.tmem_load
  // CHECK-NEXT: ttg.convert_layout
  // CHECK-NEXT: "unknow_may_side_effect"() : () -> ()
  // CHECK-NEXT: arith.truncf
  %7 = ttng.tmem_load %arg2 : !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable> -> tensor<128x128xf32, #linear128>
  %8 = ttg.convert_layout %7 : tensor<128x128xf32, #linear128> -> tensor<128x128xf32, #blocked>
  "unknow_may_side_effect"() : () -> ()
  %9 = arith.truncf %8 : tensor<128x128xf32, #blocked> to tensor<128x128xf16, #blocked>

  ttg.local_dealloc %4 : !ttg.memdesc<128x128xf16, #shared, #smem>
  tt.return %5, %6, %9 : tensor<128x64xf16, #blocked>, tensor<128x64xf16, #blocked>, tensor<128x128xf16, #blocked>
}

// CHECK-LABEL: @sink_split_loads_greedily
tt.func public @sink_split_loads_greedily(%arg0: !ttg.memdesc<128x256xf32, #tmem, #ttng.tensor_memory, mutable>)
    -> (tensor<128x64xf32, #blocked>, tensor<128x64xf32, #blocked>, tensor<128x64xf32, #blocked>, tensor<128x64xf32, #blocked>) {
  %bias0_h = arith.constant dense<1.0> : tensor<128x1xf16, #blocked>
  %bias1_h = arith.constant dense<2.0> : tensor<128x1xf16, #blocked>
  %bias2_h = arith.constant dense<3.0> : tensor<128x1xf16, #blocked>
  %bias3_h = arith.constant dense<4.0> : tensor<128x1xf16, #blocked>
  %slice0 = ttng.tmem_subslice %arg0 {offset = 0 : i32} : !ttg.memdesc<128x256xf32, #tmem, #ttng.tensor_memory, mutable> -> !ttg.memdesc<128x64xf32, #tmem, #ttng.tensor_memory, mutable, 128x256>
  %slice1 = ttng.tmem_subslice %arg0 {offset = 64 : i32} : !ttg.memdesc<128x256xf32, #tmem, #ttng.tensor_memory, mutable> -> !ttg.memdesc<128x64xf32, #tmem, #ttng.tensor_memory, mutable, 128x256>
  %slice2 = ttng.tmem_subslice %arg0 {offset = 128 : i32} : !ttg.memdesc<128x256xf32, #tmem, #ttng.tensor_memory, mutable> -> !ttg.memdesc<128x64xf32, #tmem, #ttng.tensor_memory, mutable, 128x256>
  %slice3 = ttng.tmem_subslice %arg0 {offset = 192 : i32} : !ttg.memdesc<128x256xf32, #tmem, #ttng.tensor_memory, mutable> -> !ttg.memdesc<128x64xf32, #tmem, #ttng.tensor_memory, mutable, 128x256>

  %load0 = ttng.tmem_load %slice0 : !ttg.memdesc<128x64xf32, #tmem, #ttng.tensor_memory, mutable, 128x256> -> tensor<128x64xf32, #linear64>
  %val0 = ttg.convert_layout %load0 : tensor<128x64xf32, #linear64> -> tensor<128x64xf32, #blocked>
  %load1 = ttng.tmem_load %slice1 : !ttg.memdesc<128x64xf32, #tmem, #ttng.tensor_memory, mutable, 128x256> -> tensor<128x64xf32, #linear64>
  %val1 = ttg.convert_layout %load1 : tensor<128x64xf32, #linear64> -> tensor<128x64xf32, #blocked>
  %load2 = ttng.tmem_load %slice2 : !ttg.memdesc<128x64xf32, #tmem, #ttng.tensor_memory, mutable, 128x256> -> tensor<128x64xf32, #linear64>
  %val2 = ttg.convert_layout %load2 : tensor<128x64xf32, #linear64> -> tensor<128x64xf32, #blocked>
  %load3 = ttng.tmem_load %slice3 : !ttg.memdesc<128x64xf32, #tmem, #ttng.tensor_memory, mutable, 128x256> -> tensor<128x64xf32, #linear64>
  %val3 = ttg.convert_layout %load3 : tensor<128x64xf32, #linear64> -> tensor<128x64xf32, #blocked>

  // CHECK: [[B0F:%.+]] = arith.extf
  // CHECK-NEXT: [[B0:%.+]] = tt.broadcast [[B0F]]
  %bias0_f = arith.extf %bias0_h : tensor<128x1xf16, #blocked> to tensor<128x1xf32, #blocked>
  %bias0 = tt.broadcast %bias0_f : tensor<128x1xf32, #blocked> -> tensor<128x64xf32, #blocked>
  %out0 = arith.addf %val0, %bias0 : tensor<128x64xf32, #blocked>

  // CHECK-NEXT: [[B1F:%.+]] = arith.extf
  // CHECK-NEXT: [[B1:%.+]] = tt.broadcast [[B1F]]
  %bias1_f = arith.extf %bias1_h : tensor<128x1xf16, #blocked> to tensor<128x1xf32, #blocked>
  %bias1 = tt.broadcast %bias1_f : tensor<128x1xf32, #blocked> -> tensor<128x64xf32, #blocked>
  %out1 = arith.addf %val1, %bias1 : tensor<128x64xf32, #blocked>

  // CHECK-NEXT: [[B2F:%.+]] = arith.extf
  // CHECK-NEXT: [[B2:%.+]] = tt.broadcast [[B2F]]
  %bias2_f = arith.extf %bias2_h : tensor<128x1xf16, #blocked> to tensor<128x1xf32, #blocked>
  %bias2 = tt.broadcast %bias2_f : tensor<128x1xf32, #blocked> -> tensor<128x64xf32, #blocked>
  %out2 = arith.addf %val2, %bias2 : tensor<128x64xf32, #blocked>

  // CHECK-NEXT: [[B3F:%.+]] = arith.extf
  // CHECK-NEXT: [[B3:%.+]] = tt.broadcast [[B3F]]
  // CHECK-NEXT: [[L0:%.+]] = ttng.tmem_load
  // CHECK-NEXT: [[V0:%.+]] = ttg.convert_layout [[L0]]
  // CHECK-NEXT: [[O0:%.+]] = arith.addf [[V0]], [[B0]]
  // CHECK-NEXT: [[L1:%.+]] = ttng.tmem_load
  // CHECK-NEXT: [[V1:%.+]] = ttg.convert_layout [[L1]]
  // CHECK-NEXT: [[O1:%.+]] = arith.addf [[V1]], [[B1]]
  // CHECK-NEXT: [[L2:%.+]] = ttng.tmem_load
  // CHECK-NEXT: [[V2:%.+]] = ttg.convert_layout [[L2]]
  // CHECK-NEXT: [[O2:%.+]] = arith.addf [[V2]], [[B2]]
  // CHECK-NEXT: [[L3:%.+]] = ttng.tmem_load
  // CHECK-NEXT: [[V3:%.+]] = ttg.convert_layout [[L3]]
  // CHECK-NEXT: [[O3:%.+]] = arith.addf [[V3]], [[B3]]
  %bias3_f = arith.extf %bias3_h : tensor<128x1xf16, #blocked> to tensor<128x1xf32, #blocked>
  %bias3 = tt.broadcast %bias3_f : tensor<128x1xf32, #blocked> -> tensor<128x64xf32, #blocked>
  %out3 = arith.addf %val3, %bias3 : tensor<128x64xf32, #blocked>

  tt.return %out0, %out1, %out2, %out3 : tensor<128x64xf32, #blocked>, tensor<128x64xf32, #blocked>, tensor<128x64xf32, #blocked>, tensor<128x64xf32, #blocked>
}

// CHECK-LABEL: @interleave_load_store_ws
tt.func @interleave_load_store_ws() {
  %0 = ttng.tmem_alloc : () -> (!ttg.memdesc<2x128x128xf32, #tmem, #ttng.tensor_memory, mutable>)
  ttg.warp_specialize(%0)
  default{
    ttg.warp_yield
  }
  // CHECK: partition0
  partition0(%arg0: !ttg.memdesc<2x128x128xf32, #tmem, #ttng.tensor_memory, mutable>) num_warps(8) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c32 = arith.constant 32 : i32
    %alpha = arith.constant dense<0.5> : tensor<128x64xf32, #linear64>
    %true = arith.constant true

    // CHECK: scf.for
    scf.for %i = %c0 to %c32 step %c1 : i32 {
      // CHECK: memdesc_index
      %cur_acc = ttg.memdesc_index %arg0[%i] : !ttg.memdesc<2x128x128xf32, #tmem, #ttng.tensor_memory, mutable> -> !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>

      // CHECK-NEXT: [[S0:%.+]] = ttng.tmem_subslice %{{.+}} {offset = 0 : i32}
      // CHECK-NEXT: [[S1:%.+]] = ttng.tmem_subslice %{{.+}} {offset = 64 : i32}
      // CHECK-NEXT: [[L0:%.+]] = ttng.tmem_load [[S0]]
      // CHECK-NEXT: [[M0:%.+]] = arith.mulf [[L0]]
      // CHECK-NEXT: ttng.tmem_store [[M0]], [[S0]]
      %slice0 = ttng.tmem_subslice %cur_acc {offset = 0 : i32} : !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable> -> !ttg.memdesc<128x64xf32, #tmem, #ttng.tensor_memory, mutable, 128x128>
      %val0 = ttng.tmem_load %slice0 : !ttg.memdesc<128x64xf32, #tmem, #ttng.tensor_memory, mutable, 128x128> -> tensor<128x64xf32, #linear64>
      %mul0 = arith.mulf %val0, %alpha : tensor<128x64xf32, #linear64>

      // CHECK-NEXT: [[L1:%.+]] = ttng.tmem_load [[S1]]
      // CHECK-NEXT: [[M1:%.+]] = arith.mulf [[L1]]
      // CHECK-NEXT: ttng.tmem_store [[M1]], [[S1]]
      %slice1 = ttng.tmem_subslice %cur_acc {offset = 64 : i32} : !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable> -> !ttg.memdesc<128x64xf32, #tmem, #ttng.tensor_memory, mutable, 128x128>
      %val1 = ttng.tmem_load %slice1 : !ttg.memdesc<128x64xf32, #tmem, #ttng.tensor_memory, mutable, 128x128> -> tensor<128x64xf32, #linear64>
      %mul1 = arith.mulf %val1, %alpha : tensor<128x64xf32, #linear64>

      ttng.tmem_store %mul0, %slice0, %true : tensor<128x64xf32, #linear64> -> !ttg.memdesc<128x64xf32, #tmem, #ttng.tensor_memory, mutable, 128x128>
      ttng.tmem_store %mul1, %slice1, %true : tensor<128x64xf32, #linear64> -> !ttg.memdesc<128x64xf32, #tmem, #ttng.tensor_memory, mutable, 128x128>

    }
    ttg.warp_return
  } : (!ttg.memdesc<2x128x128xf32, #tmem, #ttng.tensor_memory, mutable>) -> ()
  tt.return
}

// CHECK-LABEL: @arrive_barrier
tt.func @arrive_barrier(%arg0: !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>) {
  %true = arith.constant true
  %cst = arith.constant dense<0.0> : tensor<128x128xf32, #linear128>

  %alloc = ttng.tmem_alloc : () -> !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
  %noalias_alloc = ttng.tmem_alloc : () -> !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
  // The unmarked load sinks past the store because the allocations do not
  // alias, and stops at the unconstrained arrive. The marked load stays early.
  // CHECK: [[EARLY:%.+]] = ttng.tmem_load {{.*}} {ttng.tmem_no_sink}
  // CHECK: tmem_store
  // CHECK-NEXT: [[LATE:%.+]] = ttng.tmem_load
  %early = ttng.tmem_load %alloc {ttng.tmem_no_sink} : !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable> -> tensor<128x128xf32, #linear128>
  %0 = ttng.tmem_load %alloc : !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable> -> tensor<128x128xf32, #linear128>
  ttng.tmem_store %cst, %noalias_alloc, %true : tensor<128x128xf32, #linear128> -> !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
  // CHECK-NEXT: arrive_barrier
  ttng.arrive_barrier %arg0, 1 : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  // CHECK-NEXT: "user"([[EARLY]], [[LATE]])
  "user"(%early, %0) : (tensor<128x128xf32, #linear128>, tensor<128x128xf32, #linear128>) -> ()
  tt.return
}

// CHECK-LABEL: @arrive_restore_after_operand_defs
tt.func @arrive_restore_after_operand_defs(
    %arg0: !ttg.memdesc<1x1xi64, #barrier_shared, #smem, mutable>) {
  %true = arith.constant true
  %c0 = arith.constant 0 : i32
  %cst = arith.constant dense<0.0> : tensor<128x128xf32, #linear128>
  %alloc = ttng.tmem_alloc : () -> !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
  // The load cannot sink past a store to the same allocation.
  // CHECK: ttng.tmem_load
  // CHECK-NEXT: ttng.tmem_store
  %unused = ttng.tmem_load %alloc : !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable> -> tensor<128x128xf32, #linear128>
  ttng.tmem_store %cst, %alloc, %true : tensor<128x128xf32, #linear128> -> !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
  // The restored arrive must still land after the def of its barrier operand.
  // CHECK-NEXT: [[BAR:%.+]] = ttg.memdesc_index
  %bar = ttg.memdesc_index %arg0[%c0] : !ttg.memdesc<1x1xi64, #barrier_shared, #smem, mutable> -> !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  %use0 = arith.addi %c0, %c0 : i32
  // CHECK-NEXT: ttng.arrive_barrier [[BAR]], 1
  ttng.arrive_barrier %bar, 1 {constraints = {WSBarrier = {channelGraph = array<i32: 1>}}} : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  // CHECK-NEXT: arith.addi
  // CHECK-NEXT: arith.addi
  %use1 = arith.addi %use0, %c0 : i32
  "user"(%unused, %use1) : (tensor<128x128xf32, #linear128>, i32) -> ()
  tt.return
}

// CHECK-LABEL: @sink_alloc_op
// The block holds allocs and no load, so the worklist gate admits it on the
// allocs alone. Each alloc/subview pair sinks to just before the store that
// consumes it, which reverses the two pairs relative to program order.
tt.func @sink_alloc_op(%arg0: tensor<128x128xf32, #linear128>) {
  %c0 = arith.constant 0 : i32
  %true = arith.constant true

  // CHECK: [[ALLOC1:%.+]] = ttng.tmem_alloc
  // CHECK-NEXT: [[SUBVIEW1:%.+]] = ttg.memdesc_index [[ALLOC1]]
  // CHECK-NEXT: tmem_store %arg0, [[SUBVIEW1]]
  // CHECK-NEXT: [[ALLOC0:%.+]] = ttng.tmem_alloc
  // CHECK-NEXT: [[SUBVIEW0:%.+]] = ttg.memdesc_index [[ALLOC0]]
  // CHECK-NEXT: tmem_store %arg0, [[SUBVIEW0]]
  %alloc0 = ttng.tmem_alloc : () -> !ttg.memdesc<1x128x128xf32, #tmem, #ttng.tensor_memory, mutable>
  %subview0 = ttg.memdesc_index %alloc0[%c0] : !ttg.memdesc<1x128x128xf32, #tmem, #ttng.tensor_memory, mutable> -> !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
  %alloc1 = ttng.tmem_alloc : () -> !ttg.memdesc<1x128x128xf32, #tmem, #ttng.tensor_memory, mutable>
  %subview1 = ttg.memdesc_index %alloc1[%c0] : !ttg.memdesc<1x128x128xf32, #tmem, #ttng.tensor_memory, mutable> -> !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
  ttng.tmem_store %arg0, %subview1, %true : tensor<128x128xf32, #linear128> -> !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
  ttng.tmem_store %arg0, %subview0, %true : tensor<128x128xf32, #linear128> -> !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
  tt.return
}

// An arrive with channelGraph disjoint from a wait's channelGraph should be
// sunk past the wait.
// CHECK-LABEL: @sink_arrive_past_wait_disjoint
tt.func @sink_arrive_past_wait_disjoint(
    %bar1: !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>,
    %bar2: !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>,
    %phase: i32) {
  %alloc = ttng.tmem_alloc : () -> !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
  %unused = ttng.tmem_load %alloc : !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable> -> tensor<128x128xf32, #linear128>
  // The cg2 arrive sinks past the disjoint cg1 wait, and the cg1 wait rises past
  // the disjoint cg2 arrive, leaving both waits ahead of both arrives.
  //
  // The two arrives are intentionally left unordered. Both scan back to the
  // same tmem_load when barrier restoration builds its barrier-to-memory-op
  // map, and that map is a DenseMap, so whichever arrive restoration visits
  // second is the one that ends up adjacent to the load. CHECK-NEXT here would
  // pin an order that varies with DenseMap iteration.
  // CHECK:      ttng.wait_barrier {{.*}}channelGraph = array<i32: 2>
  // CHECK-NEXT: ttng.wait_barrier {{.*}}channelGraph = array<i32: 1>
  // CHECK:      ttng.tmem_load
  // CHECK-DAG:  ttng.arrive_barrier {{.*}}channelGraph = array<i32: 2>
  // CHECK-DAG:  ttng.arrive_barrier {{.*}}channelGraph = array<i32: 1>
  ttng.wait_barrier %bar1, %phase {constraints = {WSBarrier = {channelGraph = array<i32: 2>}}} : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  ttng.arrive_barrier %bar1, 1 {constraints = {WSBarrier = {channelGraph = array<i32: 2>}}} : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  ttng.wait_barrier %bar2, %phase {constraints = {WSBarrier = {channelGraph = array<i32: 1>}}} : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  ttng.arrive_barrier %bar2, 1 {constraints = {WSBarrier = {channelGraph = array<i32: 1>}}} : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  tt.return
}

// An arrive whose channelGraph overlaps the wait's channelGraph must NOT be
// sunk past the wait.
// CHECK-LABEL: @no_reorder_overlapping_graph
tt.func @no_reorder_overlapping_graph(
    %bar1: !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>,
    %bar2: !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>,
    %phase: i32) {
  %alloc = ttng.tmem_alloc : () -> !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
  %unused = ttng.tmem_load %alloc : !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable> -> tensor<128x128xf32, #linear128>
  // CHECK: ttng.arrive_barrier
  // CHECK-SAME: channelGraph = array<i32: 1, 2>
  // CHECK-NEXT: ttng.wait_barrier
  // CHECK-SAME: channelGraph = array<i32: 2, 3>
  ttng.arrive_barrier %bar1, 1 {constraints = {WSBarrier = {channelGraph = array<i32: 1, 2>}}} : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  ttng.wait_barrier %bar2, %phase {constraints = {WSBarrier = {channelGraph = array<i32: 2, 3>}}} : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  tt.return
}

// Barriers without constraints are not moved.
// CHECK-LABEL: @no_reorder_without_constraints
tt.func @no_reorder_without_constraints(
    %bar1: !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>,
    %bar2: !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>,
    %phase: i32) {
  %alloc = ttng.tmem_alloc : () -> !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
  %unused = ttng.tmem_load %alloc : !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable> -> tensor<128x128xf32, #linear128>
  // CHECK: ttng.arrive_barrier
  // CHECK-NEXT: ttng.wait_barrier
  ttng.arrive_barrier %bar1, 1 : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  ttng.wait_barrier %bar2, %phase : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  tt.return
}

// WS barriers are not reordered in a parent block without a direct tmem_load,
// even if a nested region contains one.
// CHECK-LABEL: @no_reorder_without_tmem_load_in_parent_block
tt.func @no_reorder_without_tmem_load_in_parent_block(
    %bar1: !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>,
    %bar2: !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>,
    %phase: i32) {
  // CHECK: ttng.arrive_barrier
  // CHECK-SAME: channelGraph = array<i32: 2>
  // CHECK-NEXT: ttng.wait_barrier
  // CHECK-SAME: channelGraph = array<i32: 1>
  ttng.arrive_barrier %bar1, 1 {constraints = {WSBarrier = {channelGraph = array<i32: 2>}}} : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  ttng.wait_barrier %bar2, %phase {constraints = {WSBarrier = {channelGraph = array<i32: 1>}}} : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  scf.for %i = %c0 to %c1 step %c1 : i32 {
    %alloc = ttng.tmem_alloc : () -> !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
    %unused = ttng.tmem_load %alloc : !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable> -> tensor<128x128xf32, #linear128>
  }
  tt.return
}

// WS arrives cannot sink past a non-WS arrive barrier.
// CHECK-LABEL: @sink_arrive_stops_at_non_ws_arrive
tt.func @sink_arrive_stops_at_non_ws_arrive(
    %bar1: !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>,
    %bar2: !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>) {
  %alloc = ttng.tmem_alloc : () -> !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
  %unused = ttng.tmem_load %alloc : !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable> -> tensor<128x128xf32, #linear128>
  // CHECK: ttng.arrive_barrier
  // CHECK-SAME: WSBarrier
  // CHECK-NEXT: ttng.arrive_barrier
  // CHECK-SAME: loweringMask
  ttng.arrive_barrier %bar1, 1 {constraints = {WSBarrier = {channelGraph = array<i32: 2>}}} : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  ttng.arrive_barrier %bar2, 1 {constraints = {loweringMask = array<i32: 0, 1>}} : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  tt.return
}

// WS waits cannot rise past a non-WS wait barrier.
// CHECK-LABEL: @raise_wait_stops_at_non_ws_wait
tt.func @raise_wait_stops_at_non_ws_wait(
    %bar1: !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>,
    %bar2: !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>,
    %phase: i32) {
  %alloc = ttng.tmem_alloc : () -> !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
  %unused = ttng.tmem_load %alloc : !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable> -> tensor<128x128xf32, #linear128>
  // CHECK: ttng.wait_barrier
  // CHECK-SAME: loweringMask
  // CHECK-NEXT: ttng.wait_barrier
  // CHECK-SAME: WSBarrier
  ttng.wait_barrier %bar1, %phase {constraints = {loweringMask = array<i32: 1, 0>}} : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  ttng.wait_barrier %bar2, %phase {constraints = {WSBarrier = {channelGraph = array<i32: 2>}}} : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  tt.return
}

// A WS wait cannot be raised above an init_barrier. Nothing about init is
// arrive-like, so the older hasArriveLikeSemantics fallthrough let the wait
// cross it; routing raiseWSWaits through canRaiseWSWaitPast rejects every
// barrier-like op instead, which keeps a wait from rising above the
// initialization of the barrier it waits on.
// CHECK-LABEL: @raise_wait_stops_at_init_barrier
tt.func @raise_wait_stops_at_init_barrier(
    %bar1: !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>,
    %phase: i32) {
  %alloc = ttng.tmem_alloc : () -> !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
  %unused = ttng.tmem_load %alloc : !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable> -> tensor<128x128xf32, #linear128>
  // CHECK: ttng.init_barrier
  // CHECK-NEXT: ttng.tmem_load
  // CHECK-NEXT: ttng.wait_barrier
  // CHECK-SAME: WSBarrier
  ttng.init_barrier %bar1, 1 : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  ttng.wait_barrier %bar1, %phase {constraints = {WSBarrier = {channelGraph = array<i32: 2>}}} : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  tt.return
}

// WS barriers cannot move past non-barrier ops with arrive-like semantics.
// CHECK-LABEL: @no_reorder_across_arrive_like_op
tt.func @no_reorder_across_arrive_like_op(
    %bar1: !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>,
    %bar2: !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>,
    %phase: i32) {
  %alloc = ttng.tmem_alloc : () -> !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
  %unused = ttng.tmem_load %alloc : !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable> -> tensor<128x128xf32, #linear128>
  // CHECK: ttng.arrive_barrier
  // CHECK-SAME: channelGraph = array<i32: 2>
  // CHECK-NEXT: ttng.async_tma_store_wait
  // CHECK-NEXT: ttng.wait_barrier
  // CHECK-SAME: channelGraph = array<i32: 1>
  ttng.arrive_barrier %bar1, 1 {constraints = {WSBarrier = {channelGraph = array<i32: 2>}}} : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  ttng.async_tma_store_wait {pendings = 0 : i32}
  ttng.wait_barrier %bar2, %phase {constraints = {WSBarrier = {channelGraph = array<i32: 1>}}} : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  tt.return
}

// A plain TMA store token wait has no associated barrier and should not block
// TMEM load sinking.
// CHECK-LABEL: @plain_tma_store_token_wait_does_not_block_tmem_load
tt.func @plain_tma_store_token_wait_does_not_block_tmem_load(
    %desc: !tt.tensordesc<128x64xf16, #shared>,
    %smem_buf: !ttg.memdesc<128x64xf16, #shared, #smem, mutable>) {
  %c0 = arith.constant 0 : i32
  %alloc = ttng.tmem_alloc : () -> !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
  %s0 = ttng.tmem_subslice %alloc {offset = 0 : i32} : !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable> -> !ttg.memdesc<128x64xf32, #tmem, #ttng.tensor_memory, mutable, 128x128>
  %v0 = ttng.tmem_load %s0 : !ttg.memdesc<128x64xf32, #tmem, #ttng.tensor_memory, mutable, 128x128> -> tensor<128x64xf32, #linear64>
  %s1 = ttng.tmem_subslice %alloc {offset = 64 : i32} : !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable> -> !ttg.memdesc<128x64xf32, #tmem, #ttng.tensor_memory, mutable, 128x128>
  %v1 = ttng.tmem_load %s1 : !ttg.memdesc<128x64xf32, #tmem, #ttng.tensor_memory, mutable, 128x128> -> tensor<128x64xf32, #linear64>
  // CHECK:      ttng.async_tma_copy_local_to_global
  // CHECK-NEXT: ttng.tmem_load
  // CHECK-NEXT: arith.truncf
  // CHECK-NEXT: ttng.async_tma_store_token_wait
  // CHECK-NEXT: ttg.local_store
  // CHECK-NEXT: ttng.tmem_load
  // CHECK-NEXT: arith.truncf
  // CHECK-NEXT: ttg.local_store
  %tok = ttng.async_tma_copy_local_to_global %desc[%c0, %c0] %smem_buf : !tt.tensordesc<128x64xf16, #shared>, !ttg.memdesc<128x64xf16, #shared, #smem, mutable> -> !ttg.async.token
  ttng.async_tma_store_token_wait %tok : !ttg.async.token
  %u0 = arith.truncf %v0 : tensor<128x64xf32, #linear64> to tensor<128x64xf16, #linear64>
  ttg.local_store %u0, %smem_buf : tensor<128x64xf16, #linear64> -> !ttg.memdesc<128x64xf16, #shared, #smem, mutable>
  %u1 = arith.truncf %v1 : tensor<128x64xf32, #linear64> to tensor<128x64xf16, #linear64>
  ttg.local_store %u1, %smem_buf : tensor<128x64xf16, #linear64> -> !ttg.memdesc<128x64xf16, #shared, #smem, mutable>
  tt.return
}

// A queue-wide token wait must not be delayed across a later TMA launch. That
// would make the wait cover an additional async reader and change its pending
// count before the first staging buffer is reused.
// CHECK-LABEL: @plain_wait_does_not_cross_next_tma_launch
// CHECK: %[[TOK0:.*]] = ttng.async_tma_copy_local_to_global
// CHECK-NEXT: ttng.async_tma_store_token_wait %[[TOK0]]
// CHECK-NEXT: %[[TOK1:.*]] = ttng.async_tma_copy_local_to_global
// CHECK-NEXT: ttg.local_store
tt.func @plain_wait_does_not_cross_next_tma_launch(
    %desc: !tt.tensordesc<128x64xf16, #shared>,
    %src: tensor<128x64xf16, #linear64>,
    %buf0: !ttg.memdesc<128x64xf16, #shared, #smem, mutable>,
    %buf1: !ttg.memdesc<128x64xf16, #shared, #smem, mutable>) {
  %c0 = arith.constant 0 : i32
  %tok0 = ttng.async_tma_copy_local_to_global %desc[%c0, %c0] %buf0 : !tt.tensordesc<128x64xf16, #shared>, !ttg.memdesc<128x64xf16, #shared, #smem, mutable> -> !ttg.async.token
  ttng.async_tma_store_token_wait %tok0 : !ttg.async.token
  %tok1 = ttng.async_tma_copy_local_to_global %desc[%c0, %c0] %buf1 : !tt.tensordesc<128x64xf16, #shared>, !ttg.memdesc<128x64xf16, #shared, #smem, mutable> -> !ttg.async.token
  ttg.local_store %src, %buf0 : tensor<128x64xf16, #linear64> -> !ttg.memdesc<128x64xf16, #shared, #smem, mutable>
  ttng.async_tma_store_token_wait %tok1 : !ttg.async.token
  // The worklist gate admits a block only if it holds a TMEM load or alloc, so
  // without these the pass would skip the block and never run token-wait
  // delaying at all. They sit after the stores so they cannot perturb the
  // sequence above: the alloc is pinned by its use and the load has nowhere
  // left to sink.
  %alloc = ttng.tmem_alloc : () -> !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
  %unused = ttng.tmem_load %alloc : !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable> -> tensor<128x128xf32, #linear128>
  tt.return
}

// WS barriers cannot move past tcgen05 commits.
// CHECK-LABEL: @no_reorder_across_tcgen5_commit
tt.func @no_reorder_across_tcgen5_commit(
    %bar1: !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>,
    %bar2: !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>,
    %phase: i32) {
  %alloc = ttng.tmem_alloc : () -> !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
  %unused = ttng.tmem_load %alloc : !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable> -> tensor<128x128xf32, #linear128>
  // CHECK: ttng.arrive_barrier
  // CHECK-SAME: channelGraph = array<i32: 2>
  // CHECK-NEXT: ttng.tc_gen5_commit
  // CHECK-NEXT: ttng.wait_barrier
  // CHECK-SAME: channelGraph = array<i32: 1>
  ttng.arrive_barrier %bar1, 1 {constraints = {WSBarrier = {channelGraph = array<i32: 2>}}} : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  ttng.tc_gen5_commit %bar1 : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  ttng.wait_barrier %bar2, %phase {constraints = {WSBarrier = {channelGraph = array<i32: 1>}}} : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  tt.return
}

// WS barriers cannot move past control-flow ops.
// CHECK-LABEL: @no_reorder_across_control_flow
tt.func @no_reorder_across_control_flow(
    %bar1: !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>,
    %bar2: !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>,
    %phase: i32) {
  %alloc = ttng.tmem_alloc : () -> !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
  %unused = ttng.tmem_load %alloc : !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable> -> tensor<128x128xf32, #linear128>
  // CHECK: ttng.arrive_barrier
  // CHECK-SAME: channelGraph = array<i32: 2>
  // CHECK: scf.for
  // CHECK: ttng.wait_barrier
  // CHECK-SAME: channelGraph = array<i32: 1>
  ttng.arrive_barrier %bar1, 1 {constraints = {WSBarrier = {channelGraph = array<i32: 2>}}} : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  scf.for %i = %c0 to %c1 step %c1 : i32 {
  }
  ttng.wait_barrier %bar2, %phase {constraints = {WSBarrier = {channelGraph = array<i32: 1>}}} : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  tt.return
}

// After barrier reordering, tmem_load can sink past the wait that was
// previously blocked by an arrive from a different channel.
// CHECK-LABEL: @tmem_load_sinks_after_barrier_reorder
tt.func @tmem_load_sinks_after_barrier_reorder(
    %bar1: !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>,
    %bar2: !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>,
    %phase: i32) {
  %alloc = ttng.tmem_alloc : () -> !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
  // tmem_load is followed by its own arrive (channel 2), then a wait from
  // channel 1. The arrive should sink past the wait, letting the tmem_load
  // sink further.
  //
  // CHECK: ttng.tmem_alloc
  // CHECK-NEXT: tmem_load
  // CHECK-NEXT: ttng.arrive_barrier
  // CHECK-SAME: channelGraph = array<i32: 2>
  // CHECK-NEXT: ttng.wait_barrier
  // CHECK-SAME: channelGraph = array<i32: 1>
  // CHECK-NEXT: "user"
  %0 = ttng.tmem_load %alloc : !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable> -> tensor<128x128xf32, #linear128>
  ttng.arrive_barrier %bar1, 1 {constraints = {WSBarrier = {channelGraph = array<i32: 2>}}} : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  ttng.wait_barrier %bar2, %phase {constraints = {WSBarrier = {channelGraph = array<i32: 1>}}} : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  "user"(%0) : (tensor<128x128xf32, #linear128>) -> ()
  tt.return
}

// A wait whose slot load is dead must not sink below its own slot's release.
// CHECK-LABEL: @wait_not_lowered_past_own_release
tt.func @wait_not_lowered_past_own_release(
    %full: !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>,
    %empty: !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>,
    %acc_full: !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>,
    %acc_empty: !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>,
    %phase: i32) {
  %alloc = ttng.tmem_alloc : () -> !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
  // CHECK: ttng.wait_barrier %arg0
  // CHECK: ttng.arrive_barrier %arg1
  ttng.wait_barrier %full, %phase {constraints = {WSBarrier = {channelGraph = array<i32: 1, 2, 3>, dstTask = 3 : i32, maxRegionId = 3 : i32, minRegionId = 3 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  ttng.arrive_barrier %empty, 1 {constraints = {WSBarrier = {channelGraph = array<i32: 1, 2, 3>, dstTask = 3 : i32, maxRegionId = 6 : i32, minRegionId = 6 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  ttng.wait_barrier %acc_full, %phase {constraints = {WSBarrier = {channelGraph = array<i32: 1, 2, 3>, direction = "forward", dstTask = 1 : i32, maxRegionId = 3 : i32, minRegionId = 3 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  %0 = ttng.tmem_load %alloc : !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable> -> tensor<128x128xf32, #linear128>
  ttng.arrive_barrier %acc_empty, 1 {constraints = {WSBarrier = {channelGraph = array<i32: 1, 2, 3>, dstTask = 1 : i32, maxRegionId = 6 : i32, minRegionId = 6 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  "user"(%0) : (tensor<128x128xf32, #linear128>) -> ()
  tt.return
}

// Endpoints with different peers sharing a barrier array may share a channel.
// CHECK-LABEL: @arrive_not_raised_past_shared_array_wait
tt.func @arrive_not_raised_past_shared_array_wait(
    %full: !ttg.memdesc<2x1xi64, #barrier_shared, #smem, mutable>,
    %empty: !ttg.memdesc<2x1xi64, #barrier_shared, #smem, mutable>,
    %acc_full: !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>,
    %phase: i32) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %alloc = ttng.tmem_alloc : () -> !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
  %f0 = ttg.memdesc_index %full[%c0] : !ttg.memdesc<2x1xi64, #barrier_shared, #smem, mutable> -> !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  %e0 = ttg.memdesc_index %empty[%c0] : !ttg.memdesc<2x1xi64, #barrier_shared, #smem, mutable> -> !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  %f1 = ttg.memdesc_index %full[%c1] : !ttg.memdesc<2x1xi64, #barrier_shared, #smem, mutable> -> !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  %e1 = ttg.memdesc_index %empty[%c1] : !ttg.memdesc<2x1xi64, #barrier_shared, #smem, mutable> -> !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  // CHECK: ttng.wait_barrier %{{.*}}, %arg3 {{.*}}dstTask = 1 : i32, maxRegionId = 1
  // CHECK: ttng.arrive_barrier %{{.*}}, 1 {{.*}}dstTask = 2 : i32, maxRegionId = 2
  ttng.wait_barrier %f1, %phase {constraints = {WSBarrier = {channelGraph = array<i32: 1, 2, 3>, dstTask = 1 : i32, maxRegionId = 1 : i32, minRegionId = 1 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  ttng.arrive_barrier %e1, 1 {constraints = {WSBarrier = {channelGraph = array<i32: 1, 2, 3>, dstTask = 2 : i32, maxRegionId = 2 : i32, minRegionId = 2 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  ttng.wait_barrier %f0, %phase {constraints = {WSBarrier = {channelGraph = array<i32: 1, 2, 3>, dstTask = 2 : i32, maxRegionId = 3 : i32, minRegionId = 3 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  ttng.arrive_barrier %e0, 1 {constraints = {WSBarrier = {channelGraph = array<i32: 1, 2, 3>, dstTask = 1 : i32, maxRegionId = 6 : i32, minRegionId = 6 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  ttng.wait_barrier %acc_full, %phase {constraints = {WSBarrier = {channelGraph = array<i32: 1, 2, 3>, dstTask = 4 : i32, maxRegionId = 3 : i32, minRegionId = 3 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  %0 = ttng.tmem_load %alloc : !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable> -> tensor<128x128xf32, #linear128>
  "user"(%0) : (tensor<128x128xf32, #linear128>) -> ()
  tt.return
}

// Same as above, but with the barriers in a loop body while the enclosing
// block is processed too: the shared-array vote comes from every block the
// barrier map touches, not only the first entry's block.
// CHECK-LABEL: @arrive_not_raised_past_shared_array_wait_in_loop
tt.func @arrive_not_raised_past_shared_array_wait_in_loop(
    %full: !ttg.memdesc<2x1xi64, #barrier_shared, #smem, mutable>,
    %empty: !ttg.memdesc<2x1xi64, #barrier_shared, #smem, mutable>,
    %acc_full: !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>,
    %outer_full: !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>,
    %phase: i32) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c4 = arith.constant 4 : i32
  %outer = ttng.tmem_alloc : () -> !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
  ttng.wait_barrier %outer_full, %phase {constraints = {WSBarrier = {channelGraph = array<i32: 1, 2, 3>, dstTask = 4 : i32, maxRegionId = 1 : i32, minRegionId = 1 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  %o = ttng.tmem_load %outer : !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable> -> tensor<128x128xf32, #linear128>
  "user"(%o) : (tensor<128x128xf32, #linear128>) -> ()
  // CHECK: scf.for
  scf.for %i = %c0 to %c4 step %c1 : i32 {
    %alloc = ttng.tmem_alloc : () -> !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
    %f0 = ttg.memdesc_index %full[%c0] : !ttg.memdesc<2x1xi64, #barrier_shared, #smem, mutable> -> !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
    %e0 = ttg.memdesc_index %empty[%c0] : !ttg.memdesc<2x1xi64, #barrier_shared, #smem, mutable> -> !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
    %f1 = ttg.memdesc_index %full[%c1] : !ttg.memdesc<2x1xi64, #barrier_shared, #smem, mutable> -> !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
    %e1 = ttg.memdesc_index %empty[%c1] : !ttg.memdesc<2x1xi64, #barrier_shared, #smem, mutable> -> !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
    // CHECK: ttng.wait_barrier %{{.*}}, %arg4 {{.*}}dstTask = 1 : i32, maxRegionId = 1
    // CHECK: ttng.arrive_barrier %{{.*}}, 1 {{.*}}dstTask = 2 : i32, maxRegionId = 2
    ttng.wait_barrier %f1, %phase {constraints = {WSBarrier = {channelGraph = array<i32: 1, 2, 3>, dstTask = 1 : i32, maxRegionId = 1 : i32, minRegionId = 1 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
    ttng.arrive_barrier %e1, 1 {constraints = {WSBarrier = {channelGraph = array<i32: 1, 2, 3>, dstTask = 2 : i32, maxRegionId = 2 : i32, minRegionId = 2 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
    ttng.wait_barrier %f0, %phase {constraints = {WSBarrier = {channelGraph = array<i32: 1, 2, 3>, dstTask = 2 : i32, maxRegionId = 3 : i32, minRegionId = 3 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
    ttng.arrive_barrier %e0, 1 {constraints = {WSBarrier = {channelGraph = array<i32: 1, 2, 3>, dstTask = 1 : i32, maxRegionId = 6 : i32, minRegionId = 6 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
    ttng.wait_barrier %acc_full, %phase {constraints = {WSBarrier = {channelGraph = array<i32: 1, 2, 3>, dstTask = 4 : i32, maxRegionId = 3 : i32, minRegionId = 3 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
    %0 = ttng.tmem_load %alloc : !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable> -> tensor<128x128xf32, #linear128>
    "user"(%0) : (tensor<128x128xf32, #linear128>) -> ()
  }
  tt.return
}

// Ordered WSBarrier metadata lets a tmem_load inherit constraints and sink past
// an overlapping wait when the wait's region is earlier than the arrive's
// region in the same parent.
// CHECK-LABEL: @tmem_load_sinks_with_ordered_regions
tt.func @tmem_load_sinks_with_ordered_regions(
    %bar1: !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>,
    %bar2: !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>,
    %phase: i32) {
  %alloc = ttng.tmem_alloc : () -> !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
  // CHECK: ttng.tmem_alloc
  // CHECK-NEXT: tmem_load
  // CHECK-NEXT: ttng.arrive_barrier
  // CHECK-SAME: minRegionId = 3 : i32
  // CHECK-NEXT: ttng.wait_barrier
  // CHECK-SAME: minRegionId = 1 : i32
  // CHECK-NEXT: "user"
  %0 = ttng.tmem_load %alloc : !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable> -> tensor<128x128xf32, #linear128>
  ttng.arrive_barrier %bar1, 1 {constraints = {WSBarrier = {channelGraph = array<i32: 1>, maxRegionId = 3 : i32, minRegionId = 3 : i32, parentId = 0 : i32}}} : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  ttng.wait_barrier %bar2, %phase {constraints = {WSBarrier = {channelGraph = array<i32: 1>, maxRegionId = 1 : i32, minRegionId = 1 : i32, parentId = 0 : i32}}} : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  "user"(%0) : (tensor<128x128xf32, #linear128>) -> ()
  tt.return
}

// Ordered WSBarrier metadata does not let a tmem_load sink past an overlapping
// wait when the wait's region is not before the arrive's region.
// CHECK-LABEL: @tmem_load_does_not_sink_with_later_wait_region
tt.func @tmem_load_does_not_sink_with_later_wait_region(
    %bar1: !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>,
    %bar2: !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>,
    %phase: i32) {
  %alloc = ttng.tmem_alloc : () -> !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
  // CHECK: ttng.tmem_load
  // CHECK-NEXT: ttng.arrive_barrier
  // CHECK-SAME: minRegionId = 1 : i32
  // CHECK-NEXT: ttng.wait_barrier
  // CHECK-SAME: minRegionId = 3 : i32
  %0 = ttng.tmem_load %alloc : !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable> -> tensor<128x128xf32, #linear128>
  ttng.arrive_barrier %bar1, 1 {constraints = {WSBarrier = {channelGraph = array<i32: 1>, maxRegionId = 1 : i32, minRegionId = 1 : i32, parentId = 0 : i32}}} : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  ttng.wait_barrier %bar2, %phase {constraints = {WSBarrier = {channelGraph = array<i32: 1>, maxRegionId = 3 : i32, minRegionId = 3 : i32, parentId = 0 : i32}}} : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  "user"(%0) : (tensor<128x128xf32, #linear128>) -> ()
  tt.return
}

// All split tmem_loads should inherit the channelGraph from their arrive
// barrier and sink past store-channel barriers independently.
// CHECK-LABEL: @split_tmem_loads_all_sink
// TARGETED-LABEL: @split_tmem_loads_all_sink
tt.func @split_tmem_loads_all_sink(
    %tmem_wait_bar: !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>,
    %store_bar0: !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>,
    %store_bar1: !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>,
    %smem_buf: !ttg.memdesc<128x64xf16, #shared, #smem, mutable>,
    %phase: i32) {
  %alloc = ttng.tmem_alloc : () -> !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
  %s0 = ttng.tmem_subslice %alloc {offset = 0 : i32} : !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable> -> !ttg.memdesc<128x64xf32, #tmem, #ttng.tensor_memory, mutable, 128x128>
  %s1 = ttng.tmem_subslice %alloc {offset = 64 : i32} : !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable> -> !ttg.memdesc<128x64xf32, #tmem, #ttng.tensor_memory, mutable, 128x128>

  // tmem_load wait (no constraints — from MMA channel)
  ttng.wait_barrier %tmem_wait_bar, %phase : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>

  // Two split tmem_loads
  %v0 = ttng.tmem_load %s0 : !ttg.memdesc<128x64xf32, #tmem, #ttng.tensor_memory, mutable, 128x128> -> tensor<128x64xf32, #linear64>
  %v1 = ttng.tmem_load %s1 : !ttg.memdesc<128x64xf32, #tmem, #ttng.tensor_memory, mutable, 128x128> -> tensor<128x64xf32, #linear64>

  // tmem_load arrive (channelGraph disjoint from store channel)
  ttng.arrive_barrier %tmem_wait_bar, 1 {constraints = {WSBarrier = {channelGraph = array<i32: 1, 3>}}} : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>

  // Store channel: wait → local_store → arrive, repeated for each subtile
  ttng.wait_barrier %store_bar0, %phase {constraints = {WSBarrier = {channelGraph = array<i32: 2>}}} : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  %t0 = arith.truncf %v0 : tensor<128x64xf32, #linear64> to tensor<128x64xf16, #linear64>
  ttg.local_store %t0, %smem_buf : tensor<128x64xf16, #linear64> -> !ttg.memdesc<128x64xf16, #shared, #smem, mutable>
  ttng.arrive_barrier %store_bar0, 1 {constraints = {WSBarrier = {channelGraph = array<i32: 2>}}} : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>

  ttng.wait_barrier %store_bar1, %phase {constraints = {WSBarrier = {channelGraph = array<i32: 2>}}} : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  %t1 = arith.truncf %v1 : tensor<128x64xf32, #linear64> to tensor<128x64xf16, #linear64>
  ttg.local_store %t1, %smem_buf : tensor<128x64xf16, #linear64> -> !ttg.memdesc<128x64xf16, #shared, #smem, mutable>
  ttng.arrive_barrier %store_bar1, 1 {constraints = {WSBarrier = {channelGraph = array<i32: 2>}}} : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>

  // Expected: the second load sinks past the first load's consumer, so the two
  // subtile values are no longer live at the same time.
  //
  // CHECK:      ttng.wait_barrier %{{.*}}, %{{.*}} :
  // CHECK-NEXT: ttng.tmem_load
  // CHECK-NEXT: arith.truncf
  // CHECK-NEXT: ttng.wait_barrier {{.*}}channelGraph = array<i32: 2>
  // CHECK-NEXT: ttg.local_store
  // CHECK-NEXT: ttng.arrive_barrier {{.*}}channelGraph = array<i32: 2>
  // CHECK-NEXT: ttng.tmem_load
  // CHECK-NEXT: ttng.arrive_barrier {{.*}}channelGraph = array<i32: 1, 3>
  // CHECK-NEXT: arith.truncf
  // With global barrier normalization disabled, each load carries its own
  // arrive across the independent store-channel wait, so each subtile reaches
  // its own consumer and the two are never live at once. The arrive ends up
  // behind both loads, which is what keeps the release correct. This covers
  // the targeted epilogue path used by FA backward.
  // TARGETED:      ttng.wait_barrier %{{.*}}, %{{.*}} :
  // TARGETED-NEXT: ttng.wait_barrier {{.*}}channelGraph = array<i32: 2>
  // TARGETED-NEXT: ttng.tmem_load
  // TARGETED-NEXT: arith.truncf
  // TARGETED-NEXT: ttg.local_store
  // TARGETED-NEXT: ttng.arrive_barrier {{.*}}channelGraph = array<i32: 2>
  // TARGETED-NEXT: ttng.wait_barrier {{.*}}channelGraph = array<i32: 2>
  // TARGETED-NEXT: ttng.tmem_load
  // TARGETED-NEXT: ttng.arrive_barrier {{.*}}channelGraph = array<i32: 1, 3>
  // TARGETED-NEXT: arith.truncf
  tt.return
}

// Only an arrive that already follows the load is absorbed. The leading
// same-channel arrive is never visited by the forward walk, so it stays put
// while the trailing one is carried across the store-channel wait.
// CHECK-LABEL: @arrive_before_load_not_absorbed
// TARGETED-LABEL: @arrive_before_load_not_absorbed
tt.func @arrive_before_load_not_absorbed(
    %bar: !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>,
    %store_bar: !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>,
    %smem_buf: !ttg.memdesc<128x64xf16, #shared, #smem, mutable>,
    %phase: i32) {
  %alloc = ttng.tmem_alloc : () -> !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
  %s0 = ttng.tmem_subslice %alloc {offset = 0 : i32} : !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable> -> !ttg.memdesc<128x64xf32, #tmem, #ttng.tensor_memory, mutable, 128x128>

  // TARGETED:      ttng.arrive_barrier {{.*}}channelGraph = array<i32: 1, 3>
  // TARGETED-NEXT: ttng.wait_barrier {{.*}}channelGraph = array<i32: 2>
  // TARGETED-NEXT: ttng.tmem_load
  // TARGETED-NEXT: ttng.arrive_barrier {{.*}}channelGraph = array<i32: 1, 3>
  // TARGETED-NEXT: arith.truncf
  // TARGETED-NEXT: ttg.local_store
  ttng.arrive_barrier %bar, 1 {constraints = {WSBarrier = {channelGraph = array<i32: 1, 3>}}} : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  %v0 = ttng.tmem_load %s0 : !ttg.memdesc<128x64xf32, #tmem, #ttng.tensor_memory, mutable, 128x128> -> tensor<128x64xf32, #linear64>
  ttng.arrive_barrier %bar, 1 {constraints = {WSBarrier = {channelGraph = array<i32: 1, 3>}}} : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  ttng.wait_barrier %store_bar, %phase {constraints = {WSBarrier = {channelGraph = array<i32: 2>}}} : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  %t0 = arith.truncf %v0 : tensor<128x64xf32, #linear64> to tensor<128x64xf16, #linear64>
  ttg.local_store %t0, %smem_buf : tensor<128x64xf16, #linear64> -> !ttg.memdesc<128x64xf16, #shared, #smem, mutable>
  tt.return
}

// An op with unknown side effects blocks sinking. Both loads move up to that
// boundary but do not cross it.
// CHECK-LABEL: @unknown_side_effect_blocks_sinking
tt.func @unknown_side_effect_blocks_sinking() {
  %alloc = ttng.tmem_alloc : () -> !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>

  // CHECK:      [[S0:%.+]] = ttng.tmem_subslice %{{.*}} {offset = 0 : i32}
  // CHECK-NEXT: [[S1:%.+]] = ttng.tmem_subslice %{{.*}} {offset = 64 : i32}
  // CHECK-NEXT: [[V0:%.+]] = ttng.tmem_load [[S0]]
  // CHECK-NEXT: [[V1:%.+]] = ttng.tmem_load [[S1]]
  // CHECK-NEXT: "unknown_may_side_effect"
  // CHECK-NEXT: "user"([[V0]])
  // CHECK-NEXT: "user"([[V1]])
  %s0 = ttng.tmem_subslice %alloc {offset = 0 : i32} : !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable> -> !ttg.memdesc<128x64xf32, #tmem, #ttng.tensor_memory, mutable, 128x128>
  %v0 = ttng.tmem_load %s0 : !ttg.memdesc<128x64xf32, #tmem, #ttng.tensor_memory, mutable, 128x128> -> tensor<128x64xf32, #linear64>
  %s1 = ttng.tmem_subslice %alloc {offset = 64 : i32} : !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable> -> !ttg.memdesc<128x64xf32, #tmem, #ttng.tensor_memory, mutable, 128x128>
  %v1 = ttng.tmem_load %s1 : !ttg.memdesc<128x64xf32, #tmem, #ttng.tensor_memory, mutable, 128x128> -> tensor<128x64xf32, #linear64>
  "unknown_may_side_effect"() : () -> ()
  "user"(%v0) : (tensor<128x64xf32, #linear64>) -> ()
  "user"(%v1) : (tensor<128x64xf32, #linear64>) -> ()
  tt.return
}

// Named barriers are ordering barriers. WS barrier restore must not move an
// arrive across one when searching for the guarded memory op.
// CHECK-LABEL: @restore_ws_arrive_stops_at_named_barrier
tt.func @restore_ws_arrive_stops_at_named_barrier(
    %bar: !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>)
    -> (tensor<128x64xf32, #linear64>, tensor<128x64xf32, #linear64>) {
  %c9 = arith.constant 9 : i32
  %c128 = arith.constant 128 : i32
  %true = arith.constant true
  %bias0 = arith.constant dense<1.0> : tensor<128x64xf32, #linear64>
  %bias1 = arith.constant dense<2.0> : tensor<128x64xf32, #linear64>
  %zero = arith.constant dense<0.0> : tensor<128x128xf32, #linear128>
  %alloc = ttng.tmem_alloc : () -> !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
  %noalias_alloc = ttng.tmem_alloc : () -> !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
  %s0 = ttng.tmem_subslice %alloc {offset = 0 : i32} : !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable> -> !ttg.memdesc<128x64xf32, #tmem, #ttng.tensor_memory, mutable, 128x128>
  %v0 = ttng.tmem_load %s0 : !ttg.memdesc<128x64xf32, #tmem, #ttng.tensor_memory, mutable, 128x128> -> tensor<128x64xf32, #linear64>
  %s1 = ttng.tmem_subslice %alloc {offset = 64 : i32} : !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable> -> !ttg.memdesc<128x64xf32, #tmem, #ttng.tensor_memory, mutable, 128x128>
  %v1 = ttng.tmem_load %s1 : !ttg.memdesc<128x64xf32, #tmem, #ttng.tensor_memory, mutable, 128x128> -> tensor<128x64xf32, #linear64>
  %out0 = arith.addf %v0, %bias0 : tensor<128x64xf32, #linear64>
  %out1 = arith.addf %v1, %bias1 : tensor<128x64xf32, #linear64>

  // CHECK: ttng.tmem_store
  // CHECK-NEXT: ttng.user_named_barrier_id
  // CHECK-NEXT: ttng.tmem_load
  // CHECK-NEXT: arith.addf
  // CHECK-NEXT: ttng.tmem_load
  // CHECK-NEXT: arith.addf
  // CHECK-NEXT: ttng.wait_barrier_named
  // CHECK-NEXT: ttng.arrive_barrier
  // CHECK-SAME: channelGraph = array<i32: 4>
  ttng.tmem_store %zero, %noalias_alloc, %true : tensor<128x128xf32, #linear128> -> !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
  %user_barrier = ttng.user_named_barrier_id %c9 : i32
  ttng.wait_barrier_named %user_barrier, %c128 : !ttng.named_barrier_id, i32
  ttng.arrive_barrier %bar, 1 {constraints = {WSBarrier = {channelGraph = array<i32: 4>}}} : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  tt.return %out0, %out1 : tensor<128x64xf32, #linear64>, tensor<128x64xf32, #linear64>
}


// Two shared-memory block arguments cannot be proven distinct: a warp
// specialization capture list, or a caller, can bind both to the same buffer.
// The TMA store token wait must therefore stop at the first store through
// either argument rather than sinking past one that may clobber the staging
// buffer while the store is still in flight.
// CHECK-LABEL: @wait_stops_at_possibly_aliasing_arg
// CHECK: = ttng.async_tma_copy_local_to_global {{.*}} %[[BUF0:[0-9a-zA-Z_]+]] :
// CHECK-NEXT: ttng.async_tma_store_token_wait
// CHECK-NEXT: ttg.local_store
// CHECK-NEXT: ttg.local_store %{{.*}}, %[[BUF0]] :
tt.func public @wait_stops_at_possibly_aliasing_arg(
    %arg0: !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>,
    %arg2: !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>,
    %desc: !tt.tensordesc<128x64xf16, #shared>,
    %buf0: !ttg.memdesc<128x64xf16, #shared, #smem, mutable>,
    %buf1: !ttg.memdesc<128x64xf16, #shared, #smem, mutable>,
    %v: tensor<128x64xf16, #linear64>)
    -> (tensor<128x64xf16, #blocked>, tensor<128x64xf16, #blocked>, tensor<128x128xf16, #blocked>) {
  %c0 = arith.constant 0 : i32
  %subslice0 = ttng.tmem_subslice %arg0 {offset = 0 : i32} : !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable> -> !ttg.memdesc<128x64xf32, #tmem, #ttng.tensor_memory, mutable, 128x128>
  %subtile0 = ttng.tmem_load %subslice0 : !ttg.memdesc<128x64xf32, #tmem, #ttng.tensor_memory, mutable, 128x128> -> tensor<128x64xf32, #linear64>
  %outLHS = ttg.convert_layout %subtile0 : tensor<128x64xf32, #linear64> -> tensor<128x64xf32, #blocked>
  %subslice1 = ttng.tmem_subslice %arg0 {offset = 64 : i32} : !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable> -> !ttg.memdesc<128x64xf32, #tmem, #ttng.tensor_memory, mutable, 128x128>
  %subtile1 = ttng.tmem_load %subslice1 : !ttg.memdesc<128x64xf32, #tmem, #ttng.tensor_memory, mutable, 128x128> -> tensor<128x64xf32, #linear64>
  %outRHS = ttg.convert_layout %subtile1 : tensor<128x64xf32, #linear64> -> tensor<128x64xf32, #blocked>

  %tok = ttng.async_tma_copy_local_to_global %desc[%c0, %c0] %buf0 : !tt.tensordesc<128x64xf16, #shared>, !ttg.memdesc<128x64xf16, #shared, #smem, mutable> -> !ttg.async.token
  ttng.async_tma_store_token_wait %tok : !ttg.async.token
  ttg.local_store %v, %buf1 : tensor<128x64xf16, #linear64> -> !ttg.memdesc<128x64xf16, #shared, #smem, mutable>
  ttg.local_store %v, %buf0 : tensor<128x64xf16, #linear64> -> !ttg.memdesc<128x64xf16, #shared, #smem, mutable>

  %5 = arith.truncf %outLHS : tensor<128x64xf32, #blocked> to tensor<128x64xf16, #blocked>
  %true = arith.constant true
  %cst = arith.constant dense<0.000000e+00> : tensor<128x128xf32, #linear128>
  ttng.tmem_store %cst, %arg2, %true : tensor<128x128xf32, #linear128> -> !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
  %6 = arith.truncf %outRHS : tensor<128x64xf32, #blocked> to tensor<128x64xf16, #blocked>
  %7 = ttng.tmem_load %arg2 : !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable> -> tensor<128x128xf32, #linear128>
  %8 = ttg.convert_layout %7 : tensor<128x128xf32, #linear128> -> tensor<128x128xf32, #blocked>
  "unknow_may_side_effect"() : () -> ()
  %9 = arith.truncf %8 : tensor<128x128xf32, #blocked> to tensor<128x128xf16, #blocked>
  tt.return %5, %6, %9 : tensor<128x64xf16, #blocked>, tensor<128x64xf16, #blocked>, tensor<128x128xf16, #blocked>
}

// A subtile read twice (once per epilogue consumer) must not end up above the
// wait that guards the accumulator. The wait is tied to the first tmem_load
// after it; that load sinks to its late consumer, while the duplicate read of
// the same subtile only sinks to its earlier consumer. Moving the wait down to
// its tied load would leave the duplicate read ahead of the wait.
// CHECK-LABEL: @wait_not_moved_past_duplicate_subtile_load
// TARGETED-LABEL: @wait_not_moved_past_duplicate_subtile_load
tt.func @wait_not_moved_past_duplicate_subtile_load(
    %acc_bar: !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>,
    %buf0: !ttg.memdesc<128x64xf16, #shared, #smem, mutable>,
    %buf1: !ttg.memdesc<128x64xf16, #shared, #smem, mutable>,
    %buf2: !ttg.memdesc<128x64xf16, #shared, #smem, mutable>,
    %buf3: !ttg.memdesc<128x64xf16, #shared, #smem, mutable>,
    %phase: i32) {
  %alloc = ttng.tmem_alloc : () -> !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
  %s0 = ttng.tmem_subslice %alloc {offset = 0 : i32} : !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable> -> !ttg.memdesc<128x64xf32, #tmem, #ttng.tensor_memory, mutable, 128x128>
  %s1 = ttng.tmem_subslice %alloc {offset = 64 : i32} : !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable> -> !ttg.memdesc<128x64xf32, #tmem, #ttng.tensor_memory, mutable, 128x128>
  ttng.wait_barrier %acc_bar, %phase {constraints = {WSBarrier = {channelGraph = array<i32: 0, 1>}}} : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  %a = ttng.tmem_load %s0 : !ttg.memdesc<128x64xf32, #tmem, #ttng.tensor_memory, mutable, 128x128> -> tensor<128x64xf32, #linear64>
  %b = ttng.tmem_load %s1 : !ttg.memdesc<128x64xf32, #tmem, #ttng.tensor_memory, mutable, 128x128> -> tensor<128x64xf32, #linear64>
  %c = ttng.tmem_load %s0 : !ttg.memdesc<128x64xf32, #tmem, #ttng.tensor_memory, mutable, 128x128> -> tensor<128x64xf32, #linear64>
  %d = ttng.tmem_load %s1 : !ttg.memdesc<128x64xf32, #tmem, #ttng.tensor_memory, mutable, 128x128> -> tensor<128x64xf32, #linear64>
  ttng.arrive_barrier %acc_bar, 1 {constraints = {WSBarrier = {channelGraph = array<i32: 0, 1>}}} : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  %tc = arith.truncf %c : tensor<128x64xf32, #linear64> to tensor<128x64xf16, #linear64>
  ttg.local_store %tc, %buf0 : tensor<128x64xf16, #linear64> -> !ttg.memdesc<128x64xf16, #shared, #smem, mutable>
  %td = arith.truncf %d : tensor<128x64xf32, #linear64> to tensor<128x64xf16, #linear64>
  ttg.local_store %td, %buf1 : tensor<128x64xf16, #linear64> -> !ttg.memdesc<128x64xf16, #shared, #smem, mutable>
  %ta = arith.truncf %a : tensor<128x64xf32, #linear64> to tensor<128x64xf16, #linear64>
  ttg.local_store %ta, %buf2 : tensor<128x64xf16, #linear64> -> !ttg.memdesc<128x64xf16, #shared, #smem, mutable>
  %tb = arith.truncf %b : tensor<128x64xf32, #linear64> to tensor<128x64xf16, #linear64>
  ttg.local_store %tb, %buf3 : tensor<128x64xf16, #linear64> -> !ttg.memdesc<128x64xf16, #shared, #smem, mutable>
  // CHECK-NOT: ttng.tmem_load
  // CHECK:     ttng.wait_barrier
  // CHECK:     ttng.tmem_load
  // TARGETED-NOT: ttng.tmem_load
  // TARGETED:     ttng.wait_barrier
  // TARGETED:     ttng.tmem_load
  tt.return
}

// A tmem_load may sink past an arrive barrier whose guarded set provably
// excludes the load's buffer, even with an overlapping channel graph and no
// ordered-region metadata. The trailing wait pins the arrive in place so the
// load (not the arrive) is what moves. Holds in both barrier-reorder modes:
// disjointness is a proof about this pair, not normalization.
// CHECK-LABEL: @tmem_load_sinks_past_disjoint_guarded_arrive
// TARGETED-LABEL: @tmem_load_sinks_past_disjoint_guarded_arrive
tt.func @tmem_load_sinks_past_disjoint_guarded_arrive(
    %bar: !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>,
    %bar2: !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>,
    %phase: i32) {
  %alloc = ttng.tmem_alloc {buffer.id = 6 : i32} : () -> !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
  %s0 = ttng.tmem_subslice %alloc {offset = 0 : i32} : !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable> -> !ttg.memdesc<128x64xf32, #tmem, #ttng.tensor_memory, mutable, 128x128>
  // CHECK: ttng.arrive_barrier
  // CHECK-NEXT: ttng.tmem_load
  // CHECK-NEXT: ttng.wait_barrier
  // With normalization disabled, waits never block sinking, so the load
  // crosses the wait as well.
  // TARGETED: ttng.arrive_barrier
  // TARGETED-NEXT: ttng.wait_barrier
  // TARGETED-NEXT: ttng.tmem_load
  %v0 = ttng.tmem_load %s0 : !ttg.memdesc<128x64xf32, #tmem, #ttng.tensor_memory, mutable, 128x128> -> tensor<128x64xf32, #linear64>
  ttng.arrive_barrier %bar, 1 {constraints = {WSBarrier = {channelGraph = array<i32: 1, 2>, guardedBufferIds = array<i32: 0>}}} : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  ttng.wait_barrier %bar2, %phase : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  "user"(%v0) : (tensor<128x64xf32, #linear64>) -> ()
  tt.return
}

// ... but not past an arrive that guards its own buffer: the load carries
// the arrive as its own and the pair stays put.
// CHECK-LABEL: @tmem_load_blocked_by_guarded_arrive
// TARGETED-LABEL: @tmem_load_blocked_by_guarded_arrive
tt.func @tmem_load_blocked_by_guarded_arrive(
    %bar: !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>) {
  %alloc = ttng.tmem_alloc {buffer.id = 6 : i32} : () -> !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
  %s0 = ttng.tmem_subslice %alloc {offset = 0 : i32} : !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable> -> !ttg.memdesc<128x64xf32, #tmem, #ttng.tensor_memory, mutable, 128x128>
  // CHECK: ttng.tmem_load
  // CHECK-NEXT: ttng.arrive_barrier
  // TARGETED: ttng.tmem_load
  // TARGETED-NEXT: ttng.arrive_barrier
  %v0 = ttng.tmem_load %s0 : !ttg.memdesc<128x64xf32, #tmem, #ttng.tensor_memory, mutable, 128x128> -> tensor<128x64xf32, #linear64>
  ttng.arrive_barrier %bar, 1 {constraints = {WSBarrier = {channelGraph = array<i32: 1, 2>, guardedBufferIds = array<i32: 6>}}} : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  "user"(%v0) : (tensor<128x64xf32, #linear64>) -> ()
  tt.return
}

// A dynamic-persistent (CLC) epilogue: barrier reordering sinks the tile-id
// broadcast's release arrive (guards buffer 7) below the accumulator wait, to
// between the split TMEM loads and the accumulator release (guards buffer 8).
// The loads' buffer id is unknown (memdesc_index), so they must keep the
// accumulator release as their own arrive rather than take the broadcast
// arrive's constraints; neither load may cross the release of its own buffer,
// or the next tile's MMA could overwrite the accumulator before it is read.
// CHECK-LABEL: @tmem_load_stays_before_own_release_past_other_arrive
// CHECK: ttng.tmem_load
// CHECK: ttng.tmem_load
// CHECK: ttng.arrive_barrier {{.*}}guardedBufferIds = array<i32: 8>
// CHECK-NOT: ttng.tmem_load
// CHECK: tt.return
// TARGETED-LABEL: @tmem_load_stays_before_own_release_past_other_arrive
// TARGETED: ttng.arrive_barrier {{.*}}guardedBufferIds = array<i32: 8>
// TARGETED-NOT: ttng.tmem_load
// TARGETED: tt.return
tt.func @tmem_load_stays_before_own_release_past_other_arrive(
    %bcast_full: !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>,
    %bcast_empty: !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>,
    %acc_full: !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>,
    %acc_empty: !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>,
    %store_bar: !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>,
    %smem_buf: !ttg.memdesc<128x64xf16, #shared, #smem, mutable>,
    %idx: i32, %phase: i32) {
  %alloc = ttng.tmem_alloc {buffer.id = 8 : i32} : () -> !ttg.memdesc<2x128x128xf32, #tmem, #ttng.tensor_memory, mutable>
  %acc = ttg.memdesc_index %alloc[%idx] : !ttg.memdesc<2x128x128xf32, #tmem, #ttng.tensor_memory, mutable> -> !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
  %s0 = ttng.tmem_subslice %acc {offset = 0 : i32} : !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable> -> !ttg.memdesc<128x64xf32, #tmem, #ttng.tensor_memory, mutable, 128x128>
  %s1 = ttng.tmem_subslice %acc {offset = 64 : i32} : !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable> -> !ttg.memdesc<128x64xf32, #tmem, #ttng.tensor_memory, mutable, 128x128>
  ttng.wait_barrier %bcast_full, %phase {constraints = {WSBarrier = {channelGraph = array<i32: 1, 2, 3>, dstTask = 3 : i32, guardedBufferIds = array<i32: 7>, maxRegionId = 3 : i32, minRegionId = 3 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  ttng.arrive_barrier %bcast_empty, 1 {constraints = {WSBarrier = {channelGraph = array<i32: 1, 2, 3>, dstTask = 3 : i32, guardedBufferIds = array<i32: 7>, maxRegionId = 6 : i32, minRegionId = 6 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  ttng.wait_barrier %acc_full, %phase {constraints = {WSBarrier = {channelGraph = array<i32: 1, 2, 3>, direction = "forward", dstTask = 1 : i32, guardedBufferIds = array<i32: 8>, maxRegionId = 3 : i32, minRegionId = 3 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  %v0 = ttng.tmem_load %s0 : !ttg.memdesc<128x64xf32, #tmem, #ttng.tensor_memory, mutable, 128x128> -> tensor<128x64xf32, #linear64>
  %v1 = ttng.tmem_load %s1 : !ttg.memdesc<128x64xf32, #tmem, #ttng.tensor_memory, mutable, 128x128> -> tensor<128x64xf32, #linear64>
  ttng.arrive_barrier %acc_empty, 1 {constraints = {WSBarrier = {channelGraph = array<i32: 1, 2, 3>, dstTask = 1 : i32, guardedBufferIds = array<i32: 8>, maxRegionId = 6 : i32, minRegionId = 6 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  ttng.wait_barrier %store_bar, %phase {constraints = {WSBarrier = {channelGraph = array<i32: 1, 2, 3>, dstTask = 2 : i32, guardedBufferIds = array<i32: 0>, maxRegionId = 7 : i32, minRegionId = 7 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  %t0 = arith.truncf %v0 : tensor<128x64xf32, #linear64> to tensor<128x64xf16, #linear64>
  ttg.local_store %t0, %smem_buf : tensor<128x64xf16, #linear64> -> !ttg.memdesc<128x64xf16, #shared, #smem, mutable>
  %t1 = arith.truncf %v1 : tensor<128x64xf32, #linear64> to tensor<128x64xf16, #linear64>
  ttg.local_store %t1, %smem_buf : tensor<128x64xf16, #linear64> -> !ttg.memdesc<128x64xf16, #shared, #smem, mutable>
  tt.return
}


// A load carrying its own release (guards buffer 8) must not swap past a second
// arrive that also releases buffer 8, e.g. a buffer read by two consumers.
// CHECK-LABEL: @tmem_load_not_past_second_release_of_its_buffer
// CHECK: ttng.tmem_load
// CHECK: ttng.arrive_barrier {{.*}}channelGraph = array<i32: 1, 3, 4>, guardedBufferIds = array<i32: 8>
// CHECK-NOT: ttng.tmem_load
// CHECK: tt.return
// TARGETED-LABEL: @tmem_load_not_past_second_release_of_its_buffer
// TARGETED: ttng.tmem_load
// TARGETED: ttng.arrive_barrier {{.*}}channelGraph = array<i32: 1, 3, 4>, guardedBufferIds = array<i32: 8>
// TARGETED-NOT: ttng.tmem_load
// TARGETED: tt.return
tt.func @tmem_load_not_past_second_release_of_its_buffer(
    %acc: !ttg.memdesc<128x64xf32, #tmem, #ttng.tensor_memory, mutable>,
    %acc_full: !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>,
    %rel0: !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>,
    %rel1: !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>,
    %store_bar: !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>,
    %smem_buf: !ttg.memdesc<128x64xf16, #shared, #smem, mutable>,
    %phase: i32) {
  ttng.wait_barrier %acc_full, %phase : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  %v0 = ttng.tmem_load %acc : !ttg.memdesc<128x64xf32, #tmem, #ttng.tensor_memory, mutable> -> tensor<128x64xf32, #linear64>
  ttng.arrive_barrier %rel0, 1 {constraints = {WSBarrier = {channelGraph = array<i32: 1, 3>, guardedBufferIds = array<i32: 8>}}} : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  ttng.arrive_barrier %rel1, 1 {constraints = {WSBarrier = {channelGraph = array<i32: 1, 3, 4>, guardedBufferIds = array<i32: 8>}}} : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  ttng.wait_barrier %store_bar, %phase {constraints = {WSBarrier = {channelGraph = array<i32: 2>}}} : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  %t0 = arith.truncf %v0 : tensor<128x64xf32, #linear64> to tensor<128x64xf16, #linear64>
  ttg.local_store %t0, %smem_buf : tensor<128x64xf16, #linear64> -> !ttg.memdesc<128x64xf16, #shared, #smem, mutable>
  tt.return
}

// The MMA reads guarded buffer 5 through a block argument it can't resolve, so
// the arrive releasing that buffer stays after the MMA.
// CHECK-LABEL: @arrive_not_raised_past_partly_resolved_access
// CHECK: ttng.tc_gen5_mma
// CHECK-NEXT: ttng.arrive_barrier
// TARGETED-LABEL: @arrive_not_raised_past_partly_resolved_access
// TARGETED: ttng.tc_gen5_mma
// TARGETED-NEXT: ttng.arrive_barrier
tt.func @arrive_not_raised_past_partly_resolved_access(
    %guarded: !ttg.memdesc<64x64xf16, #shared, #smem, mutable>,
    %other: !ttg.memdesc<128x64xf16, #shared, #smem, mutable>,
    %acc: !ttg.memdesc<128x64xf32, #tmem, #ttng.tensor_memory, mutable>,
    %bar: !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>) {
  %true = arith.constant true
  %a = ttg.local_alloc {buffer.id = 3 : i32} : () -> !ttg.memdesc<128x64xf16, #shared, #smem, mutable>
  %t = ttng.tmem_alloc {buffer.id = 6 : i32} : () -> !ttg.memdesc<128x64xf32, #tmem, #ttng.tensor_memory, mutable>
  %v = ttng.tmem_load %t : !ttg.memdesc<128x64xf32, #tmem, #ttng.tensor_memory, mutable> -> tensor<128x64xf32, #linear64>
  %x = ttg.local_load %other : !ttg.memdesc<128x64xf16, #shared, #smem, mutable> -> tensor<128x64xf16, #blocked>
  ttng.tc_gen5_mma %a, %guarded, %acc, %true, %true : !ttg.memdesc<128x64xf16, #shared, #smem, mutable>, !ttg.memdesc<64x64xf16, #shared, #smem, mutable>, !ttg.memdesc<128x64xf32, #tmem, #ttng.tensor_memory, mutable>
  ttng.arrive_barrier %bar, 1 {constraints = {WSBarrier = {channelGraph = array<i32: 1, 2>, guardedBufferIds = array<i32: 5>}}} : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  "user"(%v, %x) : (tensor<128x64xf32, #linear64>, tensor<128x64xf16, #blocked>) -> ()
  tt.return
}

}
