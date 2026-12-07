// RUN: triton-opt %s --split-input-file --nvgpu-2cta-transform-loads | FileCheck %s

// Only a 2-CTA MMA reading the tile as B takes the half-width B. Another reader
// of the same local_alloc (which CSE can merge) keeps the full-width tile.

// CHECK-LABEL: @reg_ll
// CHECK-DAG: %[[HALF:.*]] = ttg.local_alloc {{.*}} -> !ttg.memdesc<64x64xbf16
// CHECK-DAG: %[[FULL:.*]] = ttg.local_alloc {{.*}} -> !ttg.memdesc<64x128xbf16
// CHECK: ttng.tc_gen5_mma %{{.*}}, %[[HALF]], {{.*}} {two_cta_register_b, two_ctas}
// CHECK: ttg.local_load %[[FULL]] : !ttg.memdesc<64x128xbf16
#blocked1 = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [1, 32], warpsPerCTA = [4, 1], order = [1, 0]}>
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#smem = #ttg.shared_memory
#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 128, colStride = 1, twoCTAs = true>
#tmem1 = #ttng.tensor_memory_encoding<blockM = 128, blockN = 128, colStride = 1>
module attributes {"ttg.cluster-dim-x" = 2 : i32, "ttg.cluster-dim-y" = 1 : i32, "ttg.cluster-dim-z" = 1 : i32, "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32, "ttng.two-ctas" = true} {
  tt.func public @reg_ll(%a: !ttg.memdesc<128x64xbf16, #shared, #smem>, %bp: !tt.ptr<bf16>, %n: i32, %s64: i64, %scale: tensor<64x1xbf16, #blocked1>, %acc: !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>, %acc1: !ttg.memdesc<128x128xf32, #tmem1, #ttng.tensor_memory, mutable>, %out: !tt.ptr<bf16>, %i: i32, %j: i32) {
    %true = arith.constant true
    %c1 = arith.constant 1 : i64
    %bd = tt.make_tensor_descriptor %bp, [%n, %n], [%s64, %c1] : !tt.ptr<bf16>, !tt.tensordesc<64x128xbf16>
    %b = tt.descriptor_load %bd[%i, %j] : !tt.tensordesc<64x128xbf16> -> tensor<64x128xbf16, #blocked1>
    %sb = tt.broadcast %scale : tensor<64x1xbf16, #blocked1> -> tensor<64x128xbf16, #blocked1>
    %t = arith.mulf %b, %sb : tensor<64x128xbf16, #blocked1>
    %s = ttg.local_alloc %t : (tensor<64x128xbf16, #blocked1>) -> !ttg.memdesc<64x128xbf16, #shared, #smem>
    ttng.tc_gen5_mma %a, %s, %acc, %true, %true {two_ctas} : !ttg.memdesc<128x64xbf16, #shared, #smem>, !ttg.memdesc<64x128xbf16, #shared, #smem>, !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
    %l = ttg.local_load %s : !ttg.memdesc<64x128xbf16, #shared, #smem> -> tensor<64x128xbf16, #blocked1>
    %ptrs = tt.splat %out : !tt.ptr<bf16> -> tensor<64x128x!tt.ptr<bf16>, #blocked1>
    tt.store %ptrs, %l : tensor<64x128x!tt.ptr<bf16>, #blocked1>
    tt.return
  }
}

// -----

// CHECK-LABEL: @direct_ll
// CHECK-DAG: %[[HALF:.*]] = ttg.local_alloc {{.*}} -> !ttg.memdesc<64x64xbf16
// CHECK-DAG: %[[FULL:.*]] = ttg.local_alloc {{.*}} -> !ttg.memdesc<64x128xbf16
// CHECK: ttng.tc_gen5_mma %{{.*}}, %[[HALF]], {{.*}} {two_ctas}
// CHECK: ttg.local_load %[[FULL]] : !ttg.memdesc<64x128xbf16
#blocked1 = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [1, 32], warpsPerCTA = [4, 1], order = [1, 0]}>
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#smem = #ttg.shared_memory
#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 128, colStride = 1, twoCTAs = true>
#tmem1 = #ttng.tensor_memory_encoding<blockM = 128, blockN = 128, colStride = 1>
module attributes {"ttg.cluster-dim-x" = 2 : i32, "ttg.cluster-dim-y" = 1 : i32, "ttg.cluster-dim-z" = 1 : i32, "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32, "ttng.two-ctas" = true} {
  tt.func public @direct_ll(%a: !ttg.memdesc<128x64xbf16, #shared, #smem>, %bp: !tt.ptr<bf16>, %n: i32, %s64: i64, %scale: tensor<64x1xbf16, #blocked1>, %acc: !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>, %acc1: !ttg.memdesc<128x128xf32, #tmem1, #ttng.tensor_memory, mutable>, %out: !tt.ptr<bf16>, %i: i32, %j: i32) {
    %true = arith.constant true
    %c1 = arith.constant 1 : i64
    %bd = tt.make_tensor_descriptor %bp, [%n, %n], [%s64, %c1] : !tt.ptr<bf16>, !tt.tensordesc<64x128xbf16>
    %b = tt.descriptor_load %bd[%i, %j] : !tt.tensordesc<64x128xbf16> -> tensor<64x128xbf16, #blocked1>
    %t = ttg.convert_layout %b : tensor<64x128xbf16, #blocked1> -> tensor<64x128xbf16, #blocked1>
    %s = ttg.local_alloc %t : (tensor<64x128xbf16, #blocked1>) -> !ttg.memdesc<64x128xbf16, #shared, #smem>
    ttng.tc_gen5_mma %a, %s, %acc, %true, %true {two_ctas} : !ttg.memdesc<128x64xbf16, #shared, #smem>, !ttg.memdesc<64x128xbf16, #shared, #smem>, !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
    %l = ttg.local_load %s : !ttg.memdesc<64x128xbf16, #shared, #smem> -> tensor<64x128xbf16, #blocked1>
    %ptrs = tt.splat %out : !tt.ptr<bf16> -> tensor<64x128x!tt.ptr<bf16>, #blocked1>
    tt.store %ptrs, %l : tensor<64x128x!tt.ptr<bf16>, #blocked1>
    tt.return
  }
}

// -----

// CHECK-LABEL: @direct_mma1
// CHECK-DAG: %[[HALF:.*]] = ttg.local_alloc {{.*}} -> !ttg.memdesc<64x64xbf16
// CHECK-DAG: %[[FULL:.*]] = ttg.local_alloc {{.*}} -> !ttg.memdesc<64x128xbf16
// CHECK: ttng.tc_gen5_mma %{{.*}}, %[[HALF]], {{.*}} {two_ctas}
// CHECK: ttng.tc_gen5_mma %{{.*}}, %[[FULL]], %{{.*}}, %{{.*}}, %{{.*}} : !ttg.memdesc<128x64xbf16, {{.*}}>, !ttg.memdesc<64x128xbf16
#blocked1 = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [1, 32], warpsPerCTA = [4, 1], order = [1, 0]}>
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#smem = #ttg.shared_memory
#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 128, colStride = 1, twoCTAs = true>
#tmem1 = #ttng.tensor_memory_encoding<blockM = 128, blockN = 128, colStride = 1>
module attributes {"ttg.cluster-dim-x" = 2 : i32, "ttg.cluster-dim-y" = 1 : i32, "ttg.cluster-dim-z" = 1 : i32, "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32, "ttng.two-ctas" = true} {
  tt.func public @direct_mma1(%a: !ttg.memdesc<128x64xbf16, #shared, #smem>, %bp: !tt.ptr<bf16>, %n: i32, %s64: i64, %scale: tensor<64x1xbf16, #blocked1>, %acc: !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>, %acc1: !ttg.memdesc<128x128xf32, #tmem1, #ttng.tensor_memory, mutable>, %out: !tt.ptr<bf16>, %i: i32, %j: i32) {
    %true = arith.constant true
    %c1 = arith.constant 1 : i64
    %bd = tt.make_tensor_descriptor %bp, [%n, %n], [%s64, %c1] : !tt.ptr<bf16>, !tt.tensordesc<64x128xbf16>
    %b = tt.descriptor_load %bd[%i, %j] : !tt.tensordesc<64x128xbf16> -> tensor<64x128xbf16, #blocked1>
    %t = ttg.convert_layout %b : tensor<64x128xbf16, #blocked1> -> tensor<64x128xbf16, #blocked1>
    %s = ttg.local_alloc %t : (tensor<64x128xbf16, #blocked1>) -> !ttg.memdesc<64x128xbf16, #shared, #smem>
    ttng.tc_gen5_mma %a, %s, %acc, %true, %true {two_ctas} : !ttg.memdesc<128x64xbf16, #shared, #smem>, !ttg.memdesc<64x128xbf16, #shared, #smem>, !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
    ttng.tc_gen5_mma %a, %s, %acc1, %true, %true : !ttg.memdesc<128x64xbf16, #shared, #smem>, !ttg.memdesc<64x128xbf16, #shared, #smem>, !ttg.memdesc<128x128xf32, #tmem1, #ttng.tensor_memory, mutable>
    tt.return
  }
}
