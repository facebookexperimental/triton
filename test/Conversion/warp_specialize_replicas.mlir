// RUN: triton-opt %s -split-input-file -mlir-print-local-scope --tritongpu-allocate-warp-groups --allocate-shared-memory-nv='compute-capability=100' | FileCheck %s --check-prefix=ALLOC
// RUN: triton-opt %s -split-input-file -mlir-print-local-scope --tritongpu-allocate-warp-groups --allocate-shared-memory-nv='compute-capability=100' --convert-triton-gpu-to-llvm='compute-capability=100' --convert-nv-gpu-to-llvm --convert-warp-specialize-to-llvm | FileCheck %s

// LLVM versions differ in whether nvvm.barrier prints `aligned = false`.

#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-warps" = 4 : i32, "ttg.num-ctas" = 1 : i32, "ttg.threads-per-warp" = 32 : i32, ttg.target = "cuda:100"} {

// Three replicas of a 4-warp partition run one region on warps [4, 16).
// ALLOC: "ttg.total-num-warps" = 16 : i32
// ALLOC-LABEL: @replicas
// ALLOC: partitionNumReplicas = array<i32: 3>, warpGroupStartIds = array<i32: 4>
// Each replica has its own copy of a buffer allocated in the region.
// ALLOC: ttg.local_alloc {allocation.offset = 0 : i32, allocation.replica_stride = 512 : i32}

// CHECK-LABEL: @replicas
tt.func public @replicas(%out: !tt.ptr<i32>) {
  ttg.warp_specialize(%out) attributes {partitionNumReplicas = array<i32: 3>}
  default {
    ttg.warp_yield
  }
  // The barrier of replica r is 2 + r, r = (tid - 128) / 128.
  // Direct dispatch (#12664): a single partition needs no switch; all 12
  // worker warps branch straight to the region.
  // CHECK: llvm.cond_br {{.*}} weights([4, 12]), [[DEFAULT:\^bb[0-9]+]], [[WORKERS:\^bb[0-9]+]]
  // CHECK: [[WORKERS]]:
  // CHECK: nvvm.barrier
  // CHECK: llvm.br [[DISPATCH:\^bb[0-9]+]]
  // CHECK: [[DISPATCH]]:
  // CHECK-NOT: llvm.switch
  // CHECK: llvm.br [[REGION:\^bb[0-9]+]]
  // CHECK: [[TID:%.*]] = nvvm.read.ptx.sreg.tid.x
  // CHECK-DAG: [[REL:%.*]] = llvm.sub [[TID]], [[START:%[0-9]+]]
  // CHECK-DAG: [[DIV:%.*]] = llvm.udiv [[REL]], [[WIDTH:%[0-9]+]]
  // CHECK-DAG: [[START]] = llvm.mlir.constant(128 : i32)
  // CHECK-DAG: [[WIDTH]] = llvm.mlir.constant(128 : i32)
  // CHECK: [[REP:%.*]] = nvvm.shfl.sync idx {{.*}}, [[DIV]]
  // CHECK-NEXT: [[C2:%.*]] = llvm.mlir.constant(2 : i32)
  // CHECK-NEXT: [[BAR:%.*]] = llvm.add [[C2]], [[REP]]
  partition0(%arg0: !tt.ptr<i32>) num_warps(4) {
    // The warp ID within the replica.
    // CHECK: [[WTID:%.*]] = nvvm.read.ptx.sreg.tid.x
    // CHECK-NEXT: [[WREL:%.*]] = llvm.sub [[WTID]]
    // CHECK-NEXT: [[WDIV:%.*]] = llvm.udiv [[WREL]]
    // CHECK-NEXT: llvm.and [[WDIV]], {{.*}} : i32
    // ttg.replica_id
    // CHECK: [[RTID:%.*]] = nvvm.read.ptx.sreg.tid.x
    // CHECK-NEXT: [[RREL:%.*]] = llvm.sub [[RTID]]
    // CHECK-NEXT: [[RDIV:%.*]] = llvm.udiv [[RREL]]
    // CHECK-NEXT: nvvm.shfl.sync idx {{.*}}, [[RDIV]]
    // The replica's copy of the buffer: 512 * r bytes on.
    // CHECK: [[ATID:%.*]] = nvvm.read.ptx.sreg.tid.x
    // CHECK-NEXT: [[AREL:%.*]] = llvm.sub [[ATID]]
    // CHECK-NEXT: [[AREP:%.*]] = llvm.udiv [[AREL]]
    // CHECK-NEXT: [[AOFF:%.*]] = llvm.mul [[AREP]]
    // CHECK-NEXT: [[ABASE:%.*]] = llvm.add [[AOFF]]
    // CHECK-NEXT: llvm.getelementptr %{{.*}}{{\[}}[[ABASE]]{{\]}}
    // The thread ID within the replica.
    // CHECK: [[TTID:%.*]] = nvvm.read.ptx.sreg.tid.x
    // CHECK-NEXT: [[TREL:%.*]] = llvm.sub [[TTID]]
    // CHECK-NEXT: llvm.and [[TREL]], {{.*}} : i32
    // CHECK: nvvm.barrier id = [[BAR]] number_of_threads = %{{[^[:space:]]+( aligned = false)?$}}
    // All 12 worker warps run the region once, then exit.
    // CHECK: llvm.br
    // CHECK: llvm.return
    %rep = ttg.replica_id
    %buf = ttg.local_alloc : () -> !ttg.memdesc<128xi32, #shared, #smem, mutable>
    %r = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32, #blocked>
    %s = tt.splat %rep : i32 -> tensor<128xi32, #blocked>
    %v = arith.addi %r, %s : tensor<128xi32, #blocked>
    ttg.local_store %v, %buf : tensor<128xi32, #blocked> -> !ttg.memdesc<128xi32, #shared, #smem, mutable>
    ttg.barrier local
    %w = ttg.local_load %buf : !ttg.memdesc<128xi32, #shared, #smem, mutable> -> tensor<128xi32, #blocked>
    %c128 = arith.constant 128 : i32
    %off = arith.muli %rep, %c128 : i32
    %p = tt.addptr %arg0, %off : !tt.ptr<i32>, i32
    %ps = tt.splat %p : !tt.ptr<i32> -> tensor<128x!tt.ptr<i32>, #blocked>
    %pp = tt.addptr %ps, %r : tensor<128x!tt.ptr<i32>, #blocked>, tensor<128xi32, #blocked>
    tt.store %pp, %w : tensor<128x!tt.ptr<i32>, #blocked>
    ttg.warp_return
  } : (!tt.ptr<i32>) -> ()
  tt.return
}

}

// -----

module attributes {"ttg.num-warps" = 4 : i32, "ttg.num-ctas" = 1 : i32, "ttg.threads-per-warp" = 32 : i32, ttg.target = "cuda:100"} {

// A partition after a replicated one starts after all of its replicas and uses
// the barrier after theirs.
// ALLOC: "ttg.total-num-warps" = 12 : i32
// ALLOC-LABEL: @partition_after_replicas
// ALLOC: partitionNumReplicas = array<i32: 2, 1>, warpGroupStartIds = array<i32: 4, 8>

// CHECK-LABEL: @partition_after_replicas
tt.func public @partition_after_replicas() {
  ttg.warp_specialize() attributes {partitionNumReplicas = array<i32: 2, 1>}
  default {
    ttg.warp_yield
  }
  // Direct dispatch (#12664): workers route to their partition by warp id.
  // CHECK: llvm.cond_br {{.*}} weights([4, 8]), [[DEFAULT:\^bb[0-9]+]], [[WORKERS:\^bb[0-9]+]]
  // CHECK: [[WORKERS]]:
  // CHECK: nvvm.barrier
  // CHECK: llvm.br [[DISPATCH:\^bb[0-9]+]]
  // CHECK: [[DISPATCH]]:
  // Warps [4, 8) run partition0's replicas, [8, 12) partition1.
  // CHECK: llvm.switch [[WID:%.*]] : i32, [[P0:\^bb[0-9]+]] [
  // CHECK-NEXT: 8: [[P1:\^bb[0-9]+]],
  // CHECK-NEXT: 9: [[P1]],
  // CHECK-NEXT: 10: [[P1]],
  // CHECK-NEXT: 11: [[P1]]
  // CHECK: [[TID:%.*]] = nvvm.read.ptx.sreg.tid.x
  // CHECK: llvm.udiv {{.*}}
  // CHECK: [[REP:%.*]] = nvvm.shfl.sync idx
  // CHECK-NEXT: [[C2:%.*]] = llvm.mlir.constant(2 : i32)
  // CHECK-NEXT: [[BAR:%.*]] = llvm.add [[C2]], [[REP]]
  // CHECK: [[C64:%.*]] = llvm.mlir.constant(64 : i32)
  // CHECK-NEXT: nvvm.barrier id = [[BAR]] number_of_threads = [[C64]]{{( aligned = false)?$}}
  partition0() num_warps(2) {
    ttg.barrier local
    ttg.warp_return
  }
  // CHECK: [[C4:%.*]] = llvm.mlir.constant(4 : i32)
  // CHECK: nvvm.barrier id = [[C4]] number_of_threads = %{{[^[:space:]]+( aligned = false)?$}}
  // Both partitions run once, then exit.
  // CHECK: llvm.br
  // CHECK: llvm.return
  partition1() num_warps(4) {
    ttg.barrier local
    ttg.warp_return
  } : () -> ()
  tt.return
}

}

// -----

// The barrier IDs of the replicas need not be consecutive (the allocator
// skips IDs reserved by user named barriers): the replica selects its own.
module attributes {"ttg.num-warps" = 4 : i32, "ttg.num-ctas" = 1 : i32, "ttg.threads-per-warp" = 32 : i32, ttg.target = "cuda:100", ttng.warp_specialize_barrier_ids = array<i32: 2, 3, 5>} {

// CHECK-LABEL: @non_consecutive_barrier_ids
tt.func public @non_consecutive_barrier_ids() {
  ttg.warp_specialize() attributes {partitionNumReplicas = array<i32: 3>}
  default {
    ttg.warp_yield
  }
  // Direct dispatch (#12664): a single partition needs no switch; all 12
  // worker warps branch straight to the region.
  // CHECK: llvm.cond_br {{.*}} weights([4, 12]), [[DEFAULT:\^bb[0-9]+]], [[WORKERS:\^bb[0-9]+]]
  // CHECK: [[WORKERS]]:
  // CHECK: nvvm.barrier
  // CHECK: llvm.br [[DISPATCH:\^bb[0-9]+]]
  // CHECK: [[DISPATCH]]:
  // CHECK-NOT: llvm.switch
  // CHECK: llvm.br [[REGION:\^bb[0-9]+]]
  // CHECK: [[REP:%.*]] = nvvm.shfl.sync idx
  // CHECK-NEXT: [[C2:%.*]] = llvm.mlir.constant(2 : i32)
  // CHECK-DAG: [[R1:%.*]] = llvm.mlir.constant(1 : i32)
  // CHECK-DAG: [[IS1:%.*]] = llvm.icmp "eq" [[REP]], [[R1]]
  // CHECK-DAG: [[C3:%.*]] = llvm.mlir.constant(3 : i32)
  // CHECK: [[SEL1:%.*]] = llvm.select [[IS1]], [[C3]], [[C2]]
  // CHECK-DAG: [[R2:%.*]] = llvm.mlir.constant(2 : i32)
  // CHECK-DAG: [[IS2:%.*]] = llvm.icmp "eq" [[REP]], [[R2]]
  // CHECK-DAG: [[C5:%.*]] = llvm.mlir.constant(5 : i32)
  // CHECK: [[BAR:%.*]] = llvm.select [[IS2]], [[C5]], [[SEL1]]
  // CHECK: nvvm.barrier id = [[BAR]] number_of_threads = %{{[^[:space:]]+( aligned = false)?$}}
  // The region runs once, then exits.
  // CHECK: llvm.br
  // CHECK: llvm.return
  partition0() num_warps(4) {
    ttg.barrier local
    ttg.warp_return
  } : () -> ()
  tt.return
}

}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-warps" = 4 : i32, "ttg.num-ctas" = 1 : i32, "ttg.threads-per-warp" = 32 : i32, ttg.target = "cuda:100"} {

// A helper called from a replicated partition: its shared memory is replicated
// on the call, it takes the replica's barrier as an argument, and it computes
// thread IDs within the replica.
// CHECK-LABEL: llvm.func internal @helper_ws(
// CHECK-SAME: [[HANDLE:%[^:]*]]: i32)
// CHECK: [[TID:%.*]] = nvvm.read.ptx.sreg.tid.x
// CHECK: llvm.and {{.*}} : i32
// CHECK: nvvm.barrier id = [[HANDLE]] number_of_threads = %{{[^[:space:]]+( aligned = false)?$}}
tt.func private @helper(%out: !tt.ptr<i32>) attributes {noinline = true} {
  %buf = ttg.local_alloc : () -> !ttg.memdesc<128xi32, #shared, #smem, mutable>
  %r = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32, #blocked>
  ttg.local_store %r, %buf : tensor<128xi32, #blocked> -> !ttg.memdesc<128xi32, #shared, #smem, mutable>
  ttg.barrier local
  %v = ttg.local_load %buf : !ttg.memdesc<128xi32, #shared, #smem, mutable> -> tensor<128xi32, #blocked>
  %ps = tt.splat %out : !tt.ptr<i32> -> tensor<128x!tt.ptr<i32>, #blocked>
  %pp = tt.addptr %ps, %r : tensor<128x!tt.ptr<i32>, #blocked>, tensor<128xi32, #blocked>
  tt.store %pp, %v : tensor<128x!tt.ptr<i32>, #blocked>
  tt.return
}

// ALLOC-LABEL: @call_in_replicas
// ALLOC: tt.call @helper(%{{.*}}) {allocation.offset = {{[0-9]+}} : i32, allocation.replica_stride = 512 : i32
// CHECK-LABEL: llvm.func @call_in_replicas
tt.func public @call_in_replicas(%out: !tt.ptr<i32>) {
  ttg.warp_specialize(%out) attributes {partitionNumReplicas = array<i32: 2>}
  default {
    ttg.warp_yield
  }
  // Direct dispatch (#12664): a single partition needs no switch; all 8
  // worker warps branch straight to the region.
  // CHECK: llvm.cond_br {{.*}} weights([4, 8]), [[DEFAULT:\^bb[0-9]+]], [[WORKERS:\^bb[0-9]+]]
  // CHECK: [[WORKERS]]:
  // CHECK: nvvm.barrier
  // CHECK: llvm.br [[DISPATCH:\^bb[0-9]+]]
  // CHECK: [[DISPATCH]]:
  // CHECK-NOT: llvm.switch
  // CHECK: llvm.br [[REGION:\^bb[0-9]+]]
  // CHECK: [[REP:%.*]] = nvvm.shfl.sync idx
  // CHECK-NEXT: [[C2:%.*]] = llvm.mlir.constant(2 : i32)
  // CHECK-NEXT: [[BAR:%.*]] = llvm.add [[C2]], [[REP]]
  // The helper's shared memory: the replica's 512-byte copy.
  // CHECK: [[C512:%.*]] = llvm.mlir.constant(512 : i32)
  // CHECK: [[SREP:%.*]] = llvm.udiv
  // CHECK-NEXT: llvm.mul [[SREP]], [[C512]]
  // CHECK: llvm.call @helper_ws({{.*}}, [[BAR]])
  // The region runs once, then exits.
  // CHECK: llvm.br
  // CHECK: llvm.return
  partition0(%arg0: !tt.ptr<i32>) num_warps(4) {
    tt.call @helper(%arg0) : (!tt.ptr<i32>) -> ()
    ttg.warp_return
  } : (!tt.ptr<i32>) -> ()
  tt.return
}

}

// -----

#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-warps" = 4 : i32, "ttg.num-ctas" = 1 : i32, "ttg.threads-per-warp" = 32 : i32, ttg.target = "cuda:100"} {

// The two lifetimes with identical replica slices can reuse the same offset.
// The smaller slices must not alias them: replica 1's small buffer would
// otherwise overlap replica 0's large buffer despite disjoint SSA lifetimes.
// ALLOC-LABEL: @replica_buffer_reuse
// ALLOC: ttg.local_alloc {allocation.offset = 0 : i32, allocation.replica_stride = 1024 : i32}
// ALLOC: ttg.local_alloc {allocation.offset = 3072 : i32, allocation.replica_stride = 128 : i32}
// ALLOC: ttg.local_alloc {allocation.offset = 0 : i32, allocation.replica_stride = 1024 : i32}
tt.func public @replica_buffer_reuse() {
  ttg.warp_specialize() attributes {partitionNumReplicas = array<i32: 3>}
  default {
    ttg.warp_yield
  }
  partition0() num_warps(4) {
    %large = ttg.local_alloc : () -> !ttg.memdesc<256xi32, #shared, #smem, mutable>
    ttg.local_dealloc %large : !ttg.memdesc<256xi32, #shared, #smem, mutable>
    %small = ttg.local_alloc : () -> !ttg.memdesc<32xi32, #shared, #smem, mutable>
    ttg.local_dealloc %small : !ttg.memdesc<32xi32, #shared, #smem, mutable>
    %same = ttg.local_alloc : () -> !ttg.memdesc<256xi32, #shared, #smem, mutable>
    ttg.local_dealloc %same : !ttg.memdesc<256xi32, #shared, #smem, mutable>
    ttg.warp_return
  } : () -> ()
  tt.return
}

}
