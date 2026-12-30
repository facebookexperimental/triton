// RUN: env TRITON_ALLOW_NPOT=1 triton-opt %s --allocate-shared-memory-nv=compute-capability=100 --triton-nvidia-gpu-membar=compute-capability=100 --convert-triton-gpu-to-llvm=compute-capability=100 | FileCheck %s

#row = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#col = #ttg.blocked<{sizePerThread = [4, 1], threadsPerWarp = [8, 4], warpsPerCTA = [2, 2], order = [0, 1]}>
#nvmma = #ttg.nvmma_shared<{swizzlingByteWidth = 32, transposed = false, elementBitWidth = 8}>
#trans = #ttg.nvmma_shared<{swizzlingByteWidth = 32, transposed = true, elementBitWidth = 8}>
#smem = #ttg.shared_memory
module attributes {"ttg.target" = "cuda:100", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // The second 32-column panel starts at 384 * 32, not 512 * 32.
  // CHECK-LABEL: llvm.func internal @slice384
  // CHECK: %[[PITCH:.*]] = llvm.mlir.constant(12288 : i32)
  // CHECK: llvm.mul %{{.*}}, %[[PITCH]] : i32
  // CHECK: llvm.store {{.*}} : vector<4xi8>, !llvm.ptr<3>
  // CHECK: llvm.mul %{{.*}}, %[[PITCH]] : i32
  // CHECK: llvm.load {{.*}} : !llvm.ptr<3> -> vector<4xi8>
  tt.func private @slice384(%input: tensor<128x64xi8, #row>) -> tensor<64x128xi8, #col> {
    %a = ttg.local_alloc : () -> !ttg.memdesc<384x64xi8, #nvmma, #smem, mutable>
    %s = ttg.memdesc_subslice %a[256, 0] : !ttg.memdesc<384x64xi8, #nvmma, #smem, mutable> -> !ttg.memdesc<128x64xi8, #nvmma, #smem, mutable, 384x64>
    ttg.local_store %input, %s : tensor<128x64xi8, #row> -> !ttg.memdesc<128x64xi8, #nvmma, #smem, mutable, 384x64>
    %t = ttg.memdesc_trans %a {order = array<i32: 1, 0>} : !ttg.memdesc<384x64xi8, #nvmma, #smem, mutable> -> !ttg.memdesc<64x384xi8, #trans, #smem, mutable>
    %v = ttg.memdesc_subslice %t[0, 256] : !ttg.memdesc<64x384xi8, #trans, #smem, mutable> -> !ttg.memdesc<64x128xi8, #trans, #smem, mutable, 64x384>
    %r = ttg.local_load %v : !ttg.memdesc<64x128xi8, #trans, #smem, mutable, 64x384> -> tensor<64x128xi8, #col>
    tt.return %r : tensor<64x128xi8, #col>
  }

  // CHECK-LABEL: llvm.func internal @slice512
  // CHECK: nvvm.ldmatrix
  tt.func private @slice512(%input: tensor<128x64xi8, #row>) -> tensor<64x128xi8, #col> {
    %a = ttg.local_alloc : () -> !ttg.memdesc<512x64xi8, #nvmma, #smem, mutable>
    %s = ttg.memdesc_subslice %a[256, 0] : !ttg.memdesc<512x64xi8, #nvmma, #smem, mutable> -> !ttg.memdesc<128x64xi8, #nvmma, #smem, mutable, 512x64>
    ttg.local_store %input, %s : tensor<128x64xi8, #row> -> !ttg.memdesc<128x64xi8, #nvmma, #smem, mutable, 512x64>
    %t = ttg.memdesc_trans %a {order = array<i32: 1, 0>} : !ttg.memdesc<512x64xi8, #nvmma, #smem, mutable> -> !ttg.memdesc<64x512xi8, #trans, #smem, mutable>
    %v = ttg.memdesc_subslice %t[0, 256] : !ttg.memdesc<64x512xi8, #trans, #smem, mutable> -> !ttg.memdesc<64x128xi8, #trans, #smem, mutable, 64x512>
    %r = ttg.local_load %v : !ttg.memdesc<64x128xi8, #trans, #smem, mutable, 64x512> -> tensor<64x128xi8, #col>
    tt.return %r : tensor<64x128xi8, #col>
  }
}
