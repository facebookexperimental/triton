// RUN: triton-opt %s --allocate-amdgpu-shared-memory=arch=gfx1250 --convert-triton-amdgpu-to-llvm=gfx-arch=gfx1250 | FileCheck %s --check-prefix=GFX1250
// RUN: triton-opt %s --allocate-amdgpu-shared-memory=arch=gfx942 --convert-triton-amdgpu-to-llvm=gfx-arch=gfx942 | FileCheck %s --check-prefix=GFX942

#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
// Allocation reserves one dword per lane past the 6-byte buffer, at the next
// dword boundary.
// GFX1250: module attributes {{{.*}}amdg.fence_async_shared_scratch_offset = 8 : i32{{.*}}ttg.shared = 136 : i32
// GFX942-NOT: amdg.fence_async_shared_scratch_offset
// GFX942: ttg.shared = 6 : i32
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // GFX1250-LABEL: llvm.func @fence_async_shared_kernel
  // GFX942-LABEL: llvm.func @fence_async_shared_kernel
  tt.func @fence_async_shared_kernel() {
    %buf = ttg.local_alloc : () -> !ttg.memdesc<3xf16, #shared, #smem, mutable>
    // GFX1250:      llvm.atomicrmw volatile _or
    // GFX1250-NEXT: rocdl.s.wait.dscnt 0
    // GFX942-NOT:   llvm.atomicrmw
    // GFX942-NOT:   rocdl.s.wait
    amdg.fence_async_shared
    // GFX942:       llvm.return
    tt.return
  }

  // GFX1250-LABEL: llvm.func {{.*}}@fence_async_shared_callee
  // GFX942-LABEL: llvm.func {{.*}}@fence_async_shared_callee
  tt.func private @fence_async_shared_callee() attributes {noinline = true} {
    // Use global_smem, not the callee's LDS base, to address the fence scratch.
    // GFX1250:      %[[SMEM:.+]] = llvm.mlir.addressof @global_smem
    // GFX1250:      %[[OFF:.+]] = llvm.mlir.constant(8 : i32) : i32
    // GFX1250:      %[[SCRATCH:.+]] = llvm.getelementptr %[[SMEM]][%[[OFF]]] : (!llvm.ptr<3>, i32) -> !llvm.ptr<3>, i8
    // GFX1250:      %[[LANE:.+]] = llvm.urem %{{.+}}, %{{.+}} : i32
    // GFX1250:      %[[PTR:.+]] = llvm.getelementptr %[[SCRATCH]][%[[LANE]]] : (!llvm.ptr<3>, i32) -> !llvm.ptr<3>, i32
    // GFX1250-NOT:  llvm.cond_br
    // GFX1250:      llvm.atomicrmw volatile _or %[[PTR]], %{{.+}} syncscope("workgroup") monotonic <alignment = 4> : !llvm.ptr<3>, i32
    // GFX1250-NEXT: rocdl.s.wait.dscnt 0
    // GFX942-NOT:   llvm.atomicrmw
    amdg.fence_async_shared
    // GFX942:       llvm.return
    tt.return
  }
}
