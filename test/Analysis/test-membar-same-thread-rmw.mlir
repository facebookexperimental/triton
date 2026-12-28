// RUN: triton-opt %s -split-input-file --convert-scf-to-cf --allocate-shared-memory '-test-print-membar=membar-skip-same-thread-rmw=true' | FileCheck %s --check-prefix=SKIP
// RUN: triton-opt %s -split-input-file --convert-scf-to-cf --allocate-shared-memory -test-print-membar | FileCheck %s --check-prefix=DEFAULT

#lay = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#lay2 = #ttg.linear<{register = [], lane = [[4], [8], [16], [32], [64]], warp = [[1], [2]], block = []}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
!buf = !ttg.memdesc<128xf32, #shared, #ttg.shared_memory, mutable>
!small = !ttg.memdesc<32xf32, #shared, #ttg.shared_memory, mutable>
!bar = !ttg.memdesc<1xi64, #shared, #ttg.shared_memory, mutable>
!ibuf = !ttg.memdesc<128xi32, #shared, #ttg.shared_memory, mutable>

module attributes {"ttg.num-warps" = 4 : i32, "ttg.num-ctas" = 1 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // SKIP-LABEL: @inplace_rmw_loop
  // SKIP-NOT: ttg.barrier
  // SKIP: ttg.local_load
  // SKIP-NOT: ttg.barrier
  // SKIP: ttg.local_store
  // SKIP-NOT: ttg.barrier
  // SKIP: tt.return
  // DEFAULT-LABEL: @inplace_rmw_loop
  // DEFAULT: ttg.barrier local
  // DEFAULT: ttg.local_load
  // DEFAULT: ttg.barrier local
  // DEFAULT: ttg.local_store
  tt.func @inplace_rmw_loop(%count: i32) {
    %zero = arith.constant 0 : i32
    %one = arith.constant 1 : i32
    %buf = ttg.local_alloc : () -> !buf
    scf.for %i = %zero to %count step %one : i32 {
      %v = ttg.local_load %buf : !buf -> tensor<128xf32, #lay>
      ttg.local_store %v, %buf : tensor<128xf32, #lay> -> !buf
    }
    tt.return
  }

  // Another layout maps an address to another thread.
  // SKIP-LABEL: @rmw_other_layout
  // SKIP: ttg.local_load
  // SKIP: ttg.barrier local
  // SKIP: ttg.local_store
  tt.func @rmw_other_layout(%w: tensor<128xf32, #lay2>) {
    %buf = ttg.local_alloc : () -> !buf
    %v = ttg.local_load %buf : !buf -> tensor<128xf32, #lay>
    ttg.local_store %w, %buf : tensor<128xf32, #lay2> -> !buf
    tt.return
  }

  // Every warp holds a copy of each of the 32 elements.
  // SKIP-LABEL: @rmw_replicated_layout
  // SKIP: ttg.local_load
  // SKIP: ttg.barrier local
  // SKIP: ttg.local_store
  tt.func @rmw_replicated_layout() {
    %buf = ttg.local_alloc : () -> !small
    %v = ttg.local_load %buf : !small -> tensor<32xf32, #lay>
    ttg.local_store %v, %buf : tensor<32xf32, #lay> -> !small
    tt.return
  }

  // The load before a remote store is the owner thread's own read.
  // SKIP-LABEL: @load_then_remote_store
  // SKIP: ttg.local_load
  // SKIP-NOT: ttg.barrier
  // SKIP: ttg.async_remote_shmem_store
  // SKIP-NOT: ttg.barrier
  // SKIP: tt.return
  // DEFAULT-LABEL: @load_then_remote_store
  // DEFAULT: ttg.local_load
  // DEFAULT: ttg.barrier local
  // DEFAULT: ttg.async_remote_shmem_store
  tt.func @load_then_remote_store(%rank: i32) {
    %buf = ttg.local_alloc : () -> !buf
    %bar = ttg.local_alloc : () -> !bar
    %v = ttg.local_load %buf : !buf -> tensor<128xf32, #lay>
    ttg.async_remote_shmem_store %v, rank %rank, %buf barrier %bar : tensor<128xf32, #lay> -> !buf barrier_ty !bar
    tt.return
  }

  // The other direction never qualifies. st.async may not have landed in
  // this CTA, and only the mbarrier wait completes it.
  // SKIP-LABEL: @remote_store_then_load
  // SKIP: ttg.async_remote_shmem_store
  // SKIP: ttg.barrier local
  // SKIP: ttg.local_load
  tt.func @remote_store_then_load(%v: tensor<128xf32, #lay>, %rank: i32) {
    %buf = ttg.local_alloc : () -> !buf
    %bar = ttg.local_alloc : () -> !bar
    ttg.async_remote_shmem_store %v, rank %rank, %buf barrier %bar : tensor<128xf32, #lay> -> !buf barrier_ty !bar
    %w = ttg.local_load %buf : !buf -> tensor<128xf32, #lay>
    tt.return
  }
  // A remote reduction is not st.async, so the load before it does not
  // qualify either.
  // SKIP-LABEL: @load_then_remote_reduce
  // SKIP: ttg.local_load
  // SKIP: ttg.barrier local
  // SKIP: ttg.async_remote_shmem_store
  tt.func @load_then_remote_reduce(%rank: i32) {
    %buf = ttg.local_alloc : () -> !ibuf
    %bar = ttg.local_alloc : () -> !bar
    %v = ttg.local_load %buf : !ibuf -> tensor<128xi32, #lay>
    ttg.async_remote_shmem_store %v, rank %rank, %buf barrier %bar {store_reduce = 1 : i32} : tensor<128xi32, #lay> -> !ibuf barrier_ty !bar
    tt.return
  }

  // Thread sync is not a slice hazard. A pending completion still
  // synchronizes the store, even though the pair itself would clear.
  // SKIP-LABEL: @rmw_after_completion
  // SKIP: ttg.local_load
  // SKIP: ttg.async_wait
  // SKIP: ttg.barrier local
  // SKIP: ttg.local_store
  tt.func @rmw_after_completion() {
    %buf = ttg.local_alloc : () -> !buf
    %v = ttg.local_load %buf : !buf -> tensor<128xf32, #lay>
    ttg.async_wait {num = 0 : i32}
    ttg.local_store %v, %buf : tensor<128xf32, #lay> -> !buf
    tt.return
  }

  // The elision removes the barrier inside the pair, not the one that
  // publishes the store to another partition.
  // SKIP-LABEL: @rmw_then_arrive
  // SKIP: ttg.local_load
  // SKIP-NOT: ttg.barrier
  // SKIP: ttg.local_store
  // SKIP: ttg.barrier local
  // SKIP: ttng.arrive_barrier
  // DEFAULT-LABEL: @rmw_then_arrive
  // DEFAULT: ttg.local_load
  // DEFAULT: ttg.barrier local
  // DEFAULT: ttg.local_store
  // DEFAULT: ttg.barrier local
  // DEFAULT: ttng.arrive_barrier
  tt.func @rmw_then_arrive() {
    %buf = ttg.local_alloc : () -> !buf
    %bar = ttg.local_alloc : () -> !bar
    %v = ttg.local_load %buf : !buf -> tensor<128xf32, #lay>
    ttg.local_store %v, %buf : tensor<128xf32, #lay> -> !buf
    ttng.arrive_barrier %bar, 1 : !bar
    tt.return
  }

}

// -----

#linear = #ttg.linear<{register = [[0, 1], [0, 2], [8, 0]], lane = [[0, 4], [0, 8], [0, 16], [0, 32], [1, 0]], warp = [[2, 0], [4, 0]], block = []}>
#shared32 = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 32}>
#shared16 = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#bar_shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
!tile = !ttg.memdesc<128x64xi32, #shared32, #ttg.shared_memory, mutable>
!slice = !ttg.memdesc<16x64xi32, #shared32, #ttg.shared_memory, mutable, 128x64>
!ring = !ttg.memdesc<2x128x128xbf16, #shared16, #ttg.shared_memory, mutable>
!stage16 = !ttg.memdesc<128x128xbf16, #shared16, #ttg.shared_memory, mutable>
!xbar = !ttg.memdesc<1xi64, #bar_shared, #ttg.shared_memory, mutable>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
  // A fixed base: the two 16-row slices stay apart in every execution.
  // SKIP-LABEL: @disjoint_fixed_base
  // SKIP-NOT: ttg.barrier
  // SKIP: ttg.local_store
  // SKIP-NOT: ttg.barrier
  // SKIP: tt.return
  // DEFAULT-LABEL: @disjoint_fixed_base
  // DEFAULT: ttg.local_load
  // DEFAULT: ttg.barrier local
  // DEFAULT: ttg.local_store
  // DEFAULT: ttg.barrier local
  // DEFAULT: ttg.local_load
  // DEFAULT: ttg.barrier local
  // DEFAULT: ttg.local_store
  tt.func @disjoint_fixed_base(%base: i32) {
    %c0 = arith.constant 0 : i32
    %c16 = arith.constant 16 : i32
    %alloc = ttg.local_alloc : () -> !tile
    %row1 = arith.addi %base, %c16 : i32
    %s0 = ttg.memdesc_dynamic_subslice %alloc[%base, %c0] : !tile -> !slice
    %s1 = ttg.memdesc_dynamic_subslice %alloc[%row1, %c0] : !tile -> !slice
    %v0 = ttg.local_load %s0 : !slice -> tensor<16x64xi32, #linear>
    ttg.local_store %v0, %s0 : tensor<16x64xi32, #linear> -> !slice
    %v1 = ttg.local_load %s1 : !slice -> tensor<16x64xi32, #linear>
    ttg.local_store %v1, %s1 : tensor<16x64xi32, #linear> -> !slice
    tt.return
  }

  // The base advances by 8, so the next load overlaps
  // half of what the previous store wrote, from other threads.
  // SKIP-LABEL: @disjoint_loop_carried_base
  // SKIP: ttg.barrier local
  // SKIP: ttg.local_load
  // SKIP: ttg.barrier local
  // SKIP: ttg.local_store
  tt.func @disjoint_loop_carried_base(%count: i32) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c8 = arith.constant 8 : i32
    %c16 = arith.constant 16 : i32
    %alloc = ttg.local_alloc : () -> !tile
    %end = scf.for %i = %c0 to %count step %c1 iter_args(%row = %c0) -> (i32) : i32 {
      %row1 = arith.addi %row, %c16 : i32
      %s0 = ttg.memdesc_dynamic_subslice %alloc[%row, %c0] : !tile -> !slice
      %s1 = ttg.memdesc_dynamic_subslice %alloc[%row1, %c0] : !tile -> !slice
      %v = ttg.local_load %s0 : !slice -> tensor<16x64xi32, #linear>
      ttg.local_store %v, %s1 : tensor<16x64xi32, #linear> -> !slice
      %next = arith.addi %row, %c8 : i32
      scf.yield %next : i32
    }
    tt.return
  }

  // Same SSA view, but the view itself slides by half a tile an iteration.
  // SKIP-LABEL: @rmw_loop_carried_base
  // SKIP: ttg.barrier local
  // SKIP: ttg.local_load
  tt.func @rmw_loop_carried_base(%count: i32) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c8 = arith.constant 8 : i32
    %alloc = ttg.local_alloc : () -> !tile
    %end = scf.for %i = %c0 to %count step %c1 iter_args(%row = %c0) -> (i32) : i32 {
      %s = ttg.memdesc_dynamic_subslice %alloc[%row, %c0] : !tile -> !slice
      %v = ttg.local_load %s : !slice -> tensor<16x64xi32, #linear>
      ttg.local_store %v, %s : tensor<16x64xi32, #linear> -> !slice
      %next = arith.addi %row, %c8 : i32
      scf.yield %next : i32
    }
    tt.return
  }

  // The consumer's chain: a varying stage index, a bitwidth reinterpret, and
  // two unrolled dynamic subslices at a fixed row offset, each loaded,
  // stored, and sent to the peer. Only the remote store from the previous
  // iteration still guards the first load.
  // SKIP-LABEL: @stage_reinterpret_rmw_remote
  // SKIP: ttg.barrier local
  // SKIP: ttg.local_load
  // SKIP-NOT: ttg.barrier local
  // SKIP: ttg.async_remote_shmem_store
  // SKIP-NOT: ttg.barrier local
  // SKIP: ttg.local_load
  // SKIP-NOT: ttg.barrier local
  // SKIP: ttg.async_remote_shmem_store
  // DEFAULT-LABEL: @stage_reinterpret_rmw_remote
  // DEFAULT: ttg.barrier local
  // DEFAULT: ttg.local_load
  // DEFAULT: ttg.barrier local
  // DEFAULT: ttg.local_store
  // DEFAULT: ttg.barrier local
  // DEFAULT: ttg.async_remote_shmem_store
  // DEFAULT: ttg.barrier local
  // DEFAULT: ttg.local_load
  // DEFAULT: ttg.barrier local
  // DEFAULT: ttg.local_store
  // DEFAULT: ttg.barrier local
  // DEFAULT: ttg.async_remote_shmem_store
  tt.func @stage_reinterpret_rmw_remote(%count: i32, %rank: i32, %peer: i32) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c16 = arith.constant 16 : i32
    %c64 = arith.constant 64 : i32
    %ring = ttg.local_alloc : () -> !ring
    %bar = ttg.local_alloc : () -> !xbar
    %base = arith.muli %rank, %c64 : i32
    scf.for %i = %c0 to %count step %c1 : i32 {
      %abuf = arith.andi %i, %c1 : i32
      %stage = ttg.memdesc_index %ring[%abuf] : !ring -> !stage16
      %u32 = ttg.memdesc_reinterpret %stage : !stage16 -> !tile
      %s0 = ttg.memdesc_dynamic_subslice %u32[%base, %c0] : !tile -> !slice
      %v0 = ttg.local_load %s0 : !slice -> tensor<16x64xi32, #linear>
      ttg.local_store %v0, %s0 : tensor<16x64xi32, #linear> -> !slice
      ttg.async_remote_shmem_store %v0, rank %peer, %s0 barrier %bar : tensor<16x64xi32, #linear> -> !slice barrier_ty !xbar
      %row1 = arith.addi %base, %c16 : i32
      %s1 = ttg.memdesc_dynamic_subslice %u32[%row1, %c0] : !tile -> !slice
      %v1 = ttg.local_load %s1 : !slice -> tensor<16x64xi32, #linear>
      ttg.local_store %v1, %s1 : tensor<16x64xi32, #linear> -> !slice
      ttg.async_remote_shmem_store %v1, rank %peer, %s1 barrier %bar : tensor<16x64xi32, #linear> -> !slice barrier_ty !xbar
    }
    tt.return
  }
}

// -----

#lay = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
!ring = !ttg.memdesc<2x128xf32, #shared, #ttg.shared_memory, mutable>
!buf = !ttg.memdesc<128xf32, #shared, #ttg.shared_memory, mutable>
!bar = !ttg.memdesc<1xi64, #shared, #ttg.shared_memory, mutable>

module attributes {"ttg.num-warps" = 4 : i32, "ttg.num-ctas" = 1 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // A partition capture indexed by a varying stage.
  // SKIP-LABEL: @partition_stage_rmw
  // SKIP: partition0
  // SKIP-NOT: ttg.barrier
  // SKIP: ttg.local_load
  // SKIP-NOT: ttg.barrier
  // SKIP: ttg.local_store
  // DEFAULT-LABEL: @partition_stage_rmw
  // DEFAULT: partition0
  // DEFAULT: ttg.barrier local
  // DEFAULT: ttg.local_load
  // DEFAULT: ttg.barrier local
  // DEFAULT: ttg.local_store
  tt.func @partition_stage_rmw(%count: i32) {
    %ring = ttg.local_alloc : () -> !ring
    ttg.warp_specialize(%ring, %count)
    default {
      ttg.warp_yield
    }
    partition0(%r: !ring, %n: i32) num_warps(4) {
      %c0 = arith.constant 0 : i32
      %c1 = arith.constant 1 : i32
      scf.for %i = %c0 to %n step %c1 : i32 {
        %stage = arith.andi %i, %c1 : i32
        %buf = ttg.memdesc_index %r[%stage] : !ring -> !buf
        %v = ttg.local_load %buf : !buf -> tensor<128xf32, #lay>
        ttg.local_store %v, %buf : tensor<128xf32, #lay> -> !buf
      }
      ttg.warp_return
    } : (!ring, i32) -> ()
    tt.return
  }

  // A captured wait is not region-local, so thread sync keeps the barrier
  // before a remote store that could let a peer advance the waited phase.
  // The local load and store between them still clear.
  // SKIP-LABEL: @partition_wait_rmw_remote
  // SKIP: partition0
  // SKIP: ttng.wait_barrier
  // SKIP-NOT: ttg.barrier local
  // SKIP: ttg.local_load
  // SKIP-NOT: ttg.barrier local
  // SKIP: ttg.local_store
  // SKIP: ttg.barrier local
  // SKIP: ttg.async_remote_shmem_store
  // DEFAULT-LABEL: @partition_wait_rmw_remote
  // DEFAULT: partition0
  // DEFAULT: ttng.wait_barrier
  // DEFAULT: ttg.local_load
  // DEFAULT: ttg.barrier local
  // DEFAULT: ttg.local_store
  // DEFAULT: ttg.barrier local
  // DEFAULT: ttg.async_remote_shmem_store
  tt.func @partition_wait_rmw_remote(%rank: i32, %phase: i32) {
    %buf = ttg.local_alloc : () -> !buf
    %ready = ttg.local_alloc : () -> !bar
    %done = ttg.local_alloc : () -> !bar
    ttg.warp_specialize(%buf, %ready, %done, %rank, %phase)
    default {
      ttg.warp_yield
    }
    partition0(%b: !buf, %r: !bar, %d: !bar, %peer: i32, %p: i32) num_warps(4) {
      ttng.wait_barrier %r, %p : !bar
      %v = ttg.local_load %b : !buf -> tensor<128xf32, #lay>
      ttg.local_store %v, %b : tensor<128xf32, #lay> -> !buf
      ttg.async_remote_shmem_store %v, rank %peer, %b barrier %d : tensor<128xf32, #lay> -> !buf barrier_ty !bar
      ttg.warp_return
    } : (!buf, !bar, !bar, i32, i32) -> ()
    tt.return
  }
}
