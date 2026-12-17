// RUN: triton-opt %s -split-input-file --allocate-amdgpu-shared-memory=arch=gfx1250 --convert-triton-amdgpu-to-llvm=gfx-arch=gfx1250 | FileCheck %s --check-prefix=GFX1250
// RUN: triton-opt %s -split-input-file --allocate-amdgpu-shared-memory=arch=gfx942 --convert-triton-amdgpu-to-llvm=gfx-arch=gfx942 | FileCheck %s --check-prefix=GFX942

#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
// Allocation reserves one dword per lane past the 6-byte buffer, at the next
// dword boundary.
// GFX1250: module attributes {{{.*}}amdg.lds_write_drain_offset = 8 : i32{{.*}}ttg.shared = 136 : i32
// GFX942-NOT: amdg.lds_write_drain_offset
// GFX942: ttg.shared = 6 : i32
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // GFX1250-LABEL: llvm.func @lds_write_drain_kernel
  // GFX1250:       llvm.atomicrmw volatile _or
  // GFX1250-NEXT:  rocdl.s.wait.dscnt 0
  // GFX942-LABEL: llvm.func @lds_write_drain_kernel
  // GFX942-NOT:   llvm.atomicrmw
  // GFX942-NOT:   rocdl.s.wait
  // GFX942:       llvm.return
  tt.func @lds_write_drain_kernel() {
    %buf = ttg.local_alloc : () -> !ttg.memdesc<3xf16, #shared, #smem, mutable>
    amdg.lds_write_drain
    tt.return
  }

  // Each lane ORs zero into its own scratch dword with a volatile atomic,
  // then the wave waits for LDS. The offset is applied to global_smem even
  // inside a non-kernel function, whose shared-memory base is an argument.
  // GFX1250-LABEL: llvm.func {{.*}}@lds_write_drain_callee
  // GFX1250:       %[[SMEM:.+]] = llvm.mlir.addressof @global_smem
  // GFX1250:       %[[OFF:.+]] = llvm.mlir.constant(8 : i32) : i32
  // GFX1250:       %[[SCRATCH:.+]] = llvm.getelementptr %[[SMEM]][%[[OFF]]] : (!llvm.ptr<3>, i32) -> !llvm.ptr<3>, i8
  // GFX1250:       %[[LANE:.+]] = llvm.urem %{{.+}}, %{{.+}} : i32
  // GFX1250:       %[[PTR:.+]] = llvm.getelementptr %[[SCRATCH]][%[[LANE]]] : (!llvm.ptr<3>, i32) -> !llvm.ptr<3>, i32
  // GFX1250-NOT:   llvm.cond_br
  // GFX1250:       llvm.atomicrmw volatile _or %[[PTR]], %{{.+}} syncscope("workgroup") monotonic <alignment = 4> : !llvm.ptr<3>, i32
  // GFX1250-NEXT:  rocdl.s.wait.dscnt 0
  // GFX942-LABEL: llvm.func {{.*}}@lds_write_drain_callee
  // GFX942-NOT:   llvm.atomicrmw
  // GFX942:       llvm.return
  tt.func private @lds_write_drain_callee() attributes {noinline = true} {
    amdg.lds_write_drain
    tt.return
  }
}
