// RUN: triton-opt %s -split-input-file -verify-diagnostics=only-expected --allocate-shared-memory-nv=compute-capability=90 --convert-triton-gpu-to-llvm=compute-capability=90 | FileCheck %s

// A runtime row of an 8x8 buffer swizzled in 4-element groups moves the row's
// columns by 4 (row 1 is at offset 8 ^ 4), so a 16-byte vector would be
// misaligned: each row loads as two 8-byte vectors.
#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [32, 1], warpsPerCTA = [1, 1], order = [1, 0]}>
#shared = #ttg.swizzled_shared<{vec = 4, perPhase = 1, maxPhase = 2, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 32 : i32, ttg.target = "cuda:90"} {
  // CHECK-LABEL: @swizzled_row
  // CHECK-NOT: <alignment = 16>
  // CHECK: llvm.load %{{.*}} <alignment = 8> : !llvm.ptr<3> -> vector<4xi16>
  // CHECK: llvm.load %{{.*}} <alignment = 8> : !llvm.ptr<3> -> vector<4xi16>
  // CHECK-NOT: <alignment = 16>
  // CHECK: llvm.return
  tt.func @swizzled_row(%row: i32, %p: !tt.ptr<f16>) {
    %c0 = arith.constant 0 : i32
    %buf = ttg.local_alloc : () -> !ttg.memdesc<8x8xf16, #shared, #smem, mutable>
    %view = ttg.memdesc_dynamic_subslice %buf[%row, %c0] : !ttg.memdesc<8x8xf16, #shared, #smem, mutable> -> !ttg.memdesc<1x8xf16, #shared, #smem, mutable, 8x8>
    %v = ttg.local_load %view : !ttg.memdesc<1x8xf16, #shared, #smem, mutable, 8x8> -> tensor<1x8xf16, #blocked>
    %ptrs = tt.splat %p : !tt.ptr<f16> -> tensor<1x8x!tt.ptr<f16>, #blocked>
    tt.store %ptrs, %v : tensor<1x8x!tt.ptr<f16>, #blocked>
    tt.return
  }
}

// -----

// Control: without the swizzle a row starts on a multiple of 8 elements and
// keeps its 16-byte vector.
#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [32, 1], warpsPerCTA = [1, 1], order = [1, 0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 32 : i32, ttg.target = "cuda:90"} {
  // CHECK-LABEL: @plain_row
  // CHECK: llvm.load %{{.*}} <alignment = 16> : !llvm.ptr<3> -> vector<4xi32>
  // CHECK-NOT: llvm.load
  // CHECK: llvm.return
  tt.func @plain_row(%row: i32, %p: !tt.ptr<f16>) {
    %c0 = arith.constant 0 : i32
    %buf = ttg.local_alloc : () -> !ttg.memdesc<8x8xf16, #shared, #smem, mutable>
    %view = ttg.memdesc_dynamic_subslice %buf[%row, %c0] : !ttg.memdesc<8x8xf16, #shared, #smem, mutable> -> !ttg.memdesc<1x8xf16, #shared, #smem, mutable, 8x8>
    %v = ttg.local_load %view : !ttg.memdesc<1x8xf16, #shared, #smem, mutable, 8x8> -> tensor<1x8xf16, #blocked>
    %ptrs = tt.splat %p : !tt.ptr<f16> -> tensor<1x8x!tt.ptr<f16>, #blocked>
    tt.store %ptrs, %v : tensor<1x8x!tt.ptr<f16>, #blocked>
    tt.return
  }
}

// -----

// cp.async into a runtime row of the swizzled buffer: two 8-byte copies.
#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [32, 1], warpsPerCTA = [1, 1], order = [1, 0]}>
#shared = #ttg.swizzled_shared<{vec = 4, perPhase = 1, maxPhase = 2, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 32 : i32, ttg.target = "cuda:90"} {
  // CHECK-LABEL: @async_copy_swizzled_row
  // CHECK-NOT: 0x10, 0x10
  // CHECK: cp.async.ca.shared.global [ ${{.*}} + 0 ], [ ${{.*}} + 0 ], 0x8, 0x8
  // CHECK: cp.async.ca.shared.global [ ${{.*}} + 0 ], [ ${{.*}} + 0 ], 0x8, 0x8
  // CHECK-NOT: 0x10, 0x10
  // CHECK: llvm.return
  tt.func @async_copy_swizzled_row(%src: tensor<1x8x!tt.ptr<f16>, #blocked>, %row: i32) {
    %c0 = arith.constant 0 : i32
    %buf = ttg.local_alloc : () -> !ttg.memdesc<8x8xf16, #shared, #smem, mutable>
    %view = ttg.memdesc_dynamic_subslice %buf[%row, %c0] : !ttg.memdesc<8x8xf16, #shared, #smem, mutable> -> !ttg.memdesc<1x8xf16, #shared, #smem, mutable, 8x8>
    %t = ttg.async_copy_global_to_local %src, %view {contiguity = 8 : i32} : tensor<1x8x!tt.ptr<f16>, #blocked> -> !ttg.memdesc<1x8xf16, #shared, #smem, mutable, 8x8>
    tt.return
  }
}

// -----

// Control: without the swizzle the row is one 16-byte copy.
#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [32, 1], warpsPerCTA = [1, 1], order = [1, 0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 32 : i32, ttg.target = "cuda:90"} {
  // CHECK-LABEL: @async_copy_plain_row
  // CHECK: cp.async.cg.shared.global [ ${{.*}} + 0 ], [ ${{.*}} + 0 ], 0x10, 0x10
  // CHECK-NOT: cp.async
  // CHECK: llvm.return
  tt.func @async_copy_plain_row(%src: tensor<1x8x!tt.ptr<f16>, #blocked>, %row: i32) {
    %c0 = arith.constant 0 : i32
    %buf = ttg.local_alloc : () -> !ttg.memdesc<8x8xf16, #shared, #smem, mutable>
    %view = ttg.memdesc_dynamic_subslice %buf[%row, %c0] : !ttg.memdesc<8x8xf16, #shared, #smem, mutable> -> !ttg.memdesc<1x8xf16, #shared, #smem, mutable, 8x8>
    %t = ttg.async_copy_global_to_local %src, %view {contiguity = 8 : i32} : tensor<1x8x!tt.ptr<f16>, #blocked> -> !ttg.memdesc<1x8xf16, #shared, #smem, mutable, 8x8>
    tt.return
  }
}

// -----

// A swizzle in single elements leaves a 2-byte copy, below cp.async's
// minimum, so each element is copied synchronously.
#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [32, 1], warpsPerCTA = [1, 1], order = [1, 0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 8, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 32 : i32, ttg.target = "cuda:90"} {
  // CHECK-LABEL: @async_copy_element_swizzle
  // CHECK-NOT: cp.async
  // CHECK: [[PRED:%.*]] = llvm.icmp "eq" {{.*}} : i32
  // CHECK: llvm.inline_asm {{.*}} "mov.u16 $0, 0x0;\0A\09@$2 ld.global.b16 $0, [ $1 + 0 ];", "=c,l,b" {{%.*}}, [[PRED]] :
  // CHECK: llvm.inline_asm {{.*}} "@$2 st.shared.b16 [ $0 + 0 ], $1;", "r,h,b" {{%.*}}, {{%.*}}, [[PRED]] :
  // CHECK: llvm.inline_asm {{.*}} "mov.u16 $0, 0x0;\0A\09@$2 ld.global.b16 $0, [ $1 + 0 ];", "=c,l,b" {{%.*}}, [[PRED]] :
  // CHECK: llvm.inline_asm {{.*}} "@$2 st.shared.b16 [ $0 + 0 ], $1;", "r,h,b" {{%.*}}, {{%.*}}, [[PRED]] :
  // CHECK: llvm.inline_asm {{.*}} "mov.u16 $0, 0x0;\0A\09@$2 ld.global.b16 $0, [ $1 + 0 ];", "=c,l,b" {{%.*}}, [[PRED]] :
  // CHECK: llvm.inline_asm {{.*}} "@$2 st.shared.b16 [ $0 + 0 ], $1;", "r,h,b" {{%.*}}, {{%.*}}, [[PRED]] :
  // CHECK: llvm.inline_asm {{.*}} "mov.u16 $0, 0x0;\0A\09@$2 ld.global.b16 $0, [ $1 + 0 ];", "=c,l,b" {{%.*}}, [[PRED]] :
  // CHECK: llvm.inline_asm {{.*}} "@$2 st.shared.b16 [ $0 + 0 ], $1;", "r,h,b" {{%.*}}, {{%.*}}, [[PRED]] :
  // CHECK: llvm.inline_asm {{.*}} "mov.u16 $0, 0x0;\0A\09@$2 ld.global.b16 $0, [ $1 + 0 ];", "=c,l,b" {{%.*}}, [[PRED]] :
  // CHECK: llvm.inline_asm {{.*}} "@$2 st.shared.b16 [ $0 + 0 ], $1;", "r,h,b" {{%.*}}, {{%.*}}, [[PRED]] :
  // CHECK: llvm.inline_asm {{.*}} "mov.u16 $0, 0x0;\0A\09@$2 ld.global.b16 $0, [ $1 + 0 ];", "=c,l,b" {{%.*}}, [[PRED]] :
  // CHECK: llvm.inline_asm {{.*}} "@$2 st.shared.b16 [ $0 + 0 ], $1;", "r,h,b" {{%.*}}, {{%.*}}, [[PRED]] :
  // CHECK: llvm.inline_asm {{.*}} "mov.u16 $0, 0x0;\0A\09@$2 ld.global.b16 $0, [ $1 + 0 ];", "=c,l,b" {{%.*}}, [[PRED]] :
  // CHECK: llvm.inline_asm {{.*}} "@$2 st.shared.b16 [ $0 + 0 ], $1;", "r,h,b" {{%.*}}, {{%.*}}, [[PRED]] :
  // CHECK: llvm.inline_asm {{.*}} "mov.u16 $0, 0x0;\0A\09@$2 ld.global.b16 $0, [ $1 + 0 ];", "=c,l,b" {{%.*}}, [[PRED]] :
  // CHECK: llvm.inline_asm {{.*}} "@$2 st.shared.b16 [ $0 + 0 ], $1;", "r,h,b" {{%.*}}, {{%.*}}, [[PRED]] :
  // CHECK-NOT: cp.async
  // CHECK: llvm.return
  tt.func @async_copy_element_swizzle(%src: tensor<1x8x!tt.ptr<f16>, #blocked>, %row: i32) {
    %c0 = arith.constant 0 : i32
    %buf = ttg.local_alloc : () -> !ttg.memdesc<8x8xf16, #shared, #smem, mutable>
    %view = ttg.memdesc_dynamic_subslice %buf[%row, %c0] : !ttg.memdesc<8x8xf16, #shared, #smem, mutable> -> !ttg.memdesc<1x8xf16, #shared, #smem, mutable, 8x8>
    // expected-remark @below {{cp.async needs 4-byte transfers; copying 2-byte runs synchronously}}
    %t = ttg.async_copy_global_to_local %src, %view {contiguity = 8 : i32} : tensor<1x8x!tt.ptr<f16>, #blocked> -> !ttg.memdesc<1x8xf16, #shared, #smem, mutable, 8x8>
    tt.return
  }
}
