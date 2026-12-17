// RUN: triton-opt %s -split-input-file --allocate-shared-memory-nv --convert-proton-to-protongpu="buffer-type=global buffer-size=1024" --triton-nvidia-gpu-membar=compute-capability=100 | FileCheck %s

// Profiling setup follows the whole entry barrier-init batch, and the
// cluster bootstrap covers every init including trailing default-scope ones.
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32, "ttg.cluster-dim-x" = 2 : i32} {
  // CHECK-LABEL: @explicit_physical_cluster
  // CHECK: ttng.init_barrier {{.*}}{bCluster = true}
  // CHECK: ttng.fence_mbarrier_init_release_cluster
  // CHECK-NEXT: ttng.cluster_arrive
  // CHECK-NEXT: ttng.cluster_wait
  // CHECK: proton_gpu.initialize
  tt.func public @explicit_physical_cluster() {
    %bar = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %bar, 1 {bCluster = true} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    proton.record start "scope"
    proton.record end "scope"
    tt.return
  }
}

// -----

// A cluster-scope init followed by a default-scope init that a peer CTA
// arrives on. Both inits must precede the cluster bootstrap, and the
// profiling setup must follow it.
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32, "ttg.cluster-dim-x" = 2 : i32} {
  // CHECK-LABEL: @cluster_init_then_remote_default_init
  // CHECK: ttng.init_barrier {{.*}}{bCluster = true}
  // CHECK: ttng.init_barrier
  // CHECK: ttng.fence_mbarrier_init_release_cluster
  // CHECK-NEXT: ttng.cluster_arrive
  // CHECK-NEXT: ttng.cluster_wait
  // CHECK: ttg.global_scratch_alloc
  // CHECK: proton_gpu.initialize
  tt.func public @cluster_init_then_remote_default_init(%peer: i32) {
    %bar0 = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %bar0, 1 {bCluster = true} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %bar1 = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %bar1, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    proton.record start "scope"
    %remote = ttng.map_to_remote_buffer %bar1, %peer : !ttg.memdesc<1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #ttng.shared_cluster_memory, mutable>
    ttng.arrive_barrier %remote, 1 : !ttg.memdesc<1xi64, #shared, #ttng.shared_cluster_memory, mutable>
    proton.record end "scope"
    tt.return
  }
}
