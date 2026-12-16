// RUN: triton-opt %s --triton-nvidia-interleave-tmem | FileCheck %s --check-prefix=SINK
// RUN: env TRITON_DISABLE_SES_CLC_SINK=1 triton-opt %s --triton-nvidia-interleave-tmem | FileCheck %s --check-prefix=NOSINK
// Without tt.separate_epilogue_store, or without ttg.clc_persistent, on the tile loops, the staging waits are not passed.
// RUN: sed -e 's/tt.separate_epilogue_store = true, //g' %s | triton-opt --triton-nvidia-interleave-tmem | FileCheck %s --check-prefix=NOSINK
// RUN: sed -e 's/ ttg.clc_persistent,//g' %s | triton-opt --triton-nvidia-interleave-tmem | FileCheck %s --check-prefix=NOSINK
// A bias producer with a pipeline stage, or outside the CLC tile loop, may run ahead of the operand loads' tile iteration:
// once the chain has passed a staging wait, it stops at the next bias wait.
// RUN: sed -e 's/{async_task_id = array<i32: 3>} : !tt.tensordesc<64xbf16/{async_task_id = array<i32: 3>, loop.stage = 1 : i32} : !tt.tensordesc<64xbf16/' %s | triton-opt --triton-nvidia-interleave-tmem | FileCheck %s --check-prefix=STOP
// RUN: sed -e 's/\(} attributes {async_task_id = array<i32: 3>, .*\) ttg.clc_persistent,/\1/' %s | triton-opt --triton-nvidia-interleave-tmem | FileCheck %s --check-prefix=STOP

// Pre-InterleaveTMem IR of Inductor's persistent TMA Blackwell WS addmm template (2-CTA, 128x256x64, 4 epilogue subtiles,
// SEPARATE_EPILOGUE_STORE, CLC tile loop with tile_prefetch_depth 4, TMA-loaded bias). The epilogue partition loads the four
// accumulator subtiles; between subtiles it waits on the store partition's staging slots (guarded buffer 0, buffer.tmaStaging)
// and on the bias buffers filled by the load partition after its K loop. Without the SES staging sink, all four loads stay
// grouped ahead of the accumulator release (buffer 11) and the whole 128x256 tile is live in registers.
// Cases where the sink must not fire are in interleave_tmem_ses_clc_negative.mlir.

// SINK: ttg.warp_specialize
// SINK: ttng.tmem_load
// SINK-NOT: ttng.tmem_load
// SINK: ttg.local_store
// SINK: ttng.tmem_load
// SINK-NOT: ttng.tmem_load
// SINK: ttg.local_store
// SINK: ttng.tmem_load
// SINK-NOT: ttng.tmem_load
// SINK: ttg.local_store
// SINK: ttng.tmem_load
// SINK-NOT: ttg.local_store
// SINK: ttng.arrive_barrier {{.*}}guardedBufferIds = array<i32: 11>
// SINK: ttg.local_store

// NOSINK: ttg.warp_specialize
// NOSINK: ttng.tmem_load
// NOSINK-NOT: ttg.local_store
// NOSINK: ttng.tmem_load
// NOSINK-NOT: ttg.local_store
// NOSINK: ttng.tmem_load
// NOSINK-NOT: ttg.local_store
// NOSINK: ttng.tmem_load
// NOSINK-NOT: ttg.local_store
// NOSINK: ttng.arrive_barrier {{.*}}guardedBufferIds = array<i32: 11>

// STOP: ttg.warp_specialize
// STOP: ttng.tmem_load
// STOP: ttg.local_store
// STOP: ttng.tmem_load
// STOP-NOT: ttg.local_store
// STOP: ttng.tmem_load
// STOP-NOT: ttg.local_store
// STOP: ttng.tmem_load
// STOP-NOT: ttg.local_store
// STOP: ttng.arrive_barrier {{.*}}guardedBufferIds = array<i32: 11>
// STOP-NOT: ttg.local_store
// STOP: ttng.wait_barrier {{.*}}guardedBufferIds = array<i32: 7>

#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [32, 1], warpsPerCTA = [2, 2], order = [0, 1]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [2, 2], order = [1, 0]}>
#blocked2 = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#blocked3 = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
#linear = #ttg.linear<{register = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [0, 32]], lane = [[1, 0], [2, 0], [4, 0], [8, 0], [16, 0]], warp = [[32, 0], [64, 0]], block = []}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#shared1 = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#shared2 = #ttg.nvmma_shared<{swizzlingByteWidth = 0, transposed = false, elementBitWidth = 16, rank = 1}>
#shared3 = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = true, elementBitWidth = 16}>
#smem = #ttg.shared_memory
#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 256, colStride = 1, twoCTAs = true>
#tmem1 = #ttng.tensor_memory_encoding<blockM = 128, blockN = 128, colStride = 1, twoCTAs = true>
#tmem2 = #ttng.tensor_memory_encoding<blockM = 128, blockN = 64, colStride = 1, twoCTAs = true>
module attributes {"ttg.cluster-dim-x" = 2 : i32, "ttg.cluster-dim-y" = 1 : i32, "ttg.cluster-dim-z" = 1 : i32, ttg.early_tma_store_lowering = true, ttg.min_reg_auto_ws = 24 : i32, "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32, ttg.use_meta_ws = true, "ttng.two-ctas" = true} {
  tt.func public @triton_blackwell_ws_persistent_tma(%arg0: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %arg2: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %arg3: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %arg4: !tt.ptr<i8> {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %c4_i64 = arith.constant {async_task_id = array<i32: 0>} 4 : i64
    %c1_i64 = arith.constant {async_task_id = array<i32: 0>} 1 : i64
    %c2_i64 = arith.constant {async_task_id = array<i32: 0>} 2 : i64
    %c0_i64 = arith.constant {async_task_id = array<i32: 0>} 0 : i64
    %true = arith.constant {async_task_id = array<i32: 0>} true
    %c63_i64 = arith.constant {async_task_id = array<i32: 0>} 63 : i64
    %c4_i32 = arith.constant 4 : i32
    %c3_i32 = arith.constant 3 : i32
    %c2_i32 = arith.constant 2 : i32
    %c1_i32 = arith.constant 1 : i32
    %c0_i32 = arith.constant 0 : i32
    %0 = ttg.local_alloc {alignment = 8 : i32, ttg.ws_generated_barrier} : () -> !ttg.memdesc<1x1xi64, #shared, #smem, mutable>
    %1 = ttg.memdesc_index %0[%c0_i32] : !ttg.memdesc<1x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %1, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %2 = ttg.local_alloc {alignment = 8 : i32, ttg.ws_generated_barrier} : () -> !ttg.memdesc<1x1xi64, #shared, #smem, mutable>
    %3 = ttg.memdesc_index %2[%c0_i32] : !ttg.memdesc<1x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %3, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %4 = ttg.local_alloc {alignment = 8 : i32, ttg.ws_generated_barrier} : () -> !ttg.memdesc<1x1xi64, #shared, #smem, mutable>
    %5 = ttg.memdesc_index %4[%c0_i32] : !ttg.memdesc<1x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %5, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %6 = ttg.local_alloc {alignment = 8 : i32, ttg.ws_generated_barrier} : () -> !ttg.memdesc<1x1xi64, #shared, #smem, mutable>
    %7 = ttg.memdesc_index %6[%c0_i32] : !ttg.memdesc<1x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %7, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %8 = ttg.local_alloc {alignment = 8 : i32, ttg.ws_generated_barrier} : () -> !ttg.memdesc<5x1xi64, #shared, #smem, mutable>
    %9 = ttg.memdesc_index %8[%c0_i32] : !ttg.memdesc<5x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %9, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %10 = ttg.memdesc_index %8[%c1_i32] : !ttg.memdesc<5x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %10, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %11 = ttg.memdesc_index %8[%c2_i32] : !ttg.memdesc<5x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %11, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %12 = ttg.memdesc_index %8[%c3_i32] : !ttg.memdesc<5x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %12, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %13 = ttg.memdesc_index %8[%c4_i32] : !ttg.memdesc<5x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %13, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %14 = ttg.local_alloc {alignment = 8 : i32, ttg.ws_generated_barrier} : () -> !ttg.memdesc<5x1xi64, #shared, #smem, mutable>
    %15 = ttg.memdesc_index %14[%c0_i32] : !ttg.memdesc<5x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %15, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %16 = ttg.memdesc_index %14[%c1_i32] : !ttg.memdesc<5x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %16, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %17 = ttg.memdesc_index %14[%c2_i32] : !ttg.memdesc<5x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %17, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %18 = ttg.memdesc_index %14[%c3_i32] : !ttg.memdesc<5x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %18, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %19 = ttg.memdesc_index %14[%c4_i32] : !ttg.memdesc<5x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %19, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %20 = ttg.local_alloc {alignment = 8 : i32, ttg.ws_generated_barrier} : () -> !ttg.memdesc<5x1xi64, #shared, #smem, mutable>
    %21 = ttg.memdesc_index %20[%c0_i32] : !ttg.memdesc<5x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %21, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %22 = ttg.memdesc_index %20[%c1_i32] : !ttg.memdesc<5x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %22, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %23 = ttg.memdesc_index %20[%c2_i32] : !ttg.memdesc<5x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %23, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %24 = ttg.memdesc_index %20[%c3_i32] : !ttg.memdesc<5x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %24, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %25 = ttg.memdesc_index %20[%c4_i32] : !ttg.memdesc<5x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %25, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %26 = ttg.local_alloc {alignment = 8 : i32, ttg.ws_generated_barrier} : () -> !ttg.memdesc<5x1xi64, #shared, #smem, mutable>
    %27 = ttg.memdesc_index %26[%c0_i32] : !ttg.memdesc<5x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %27, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %28 = ttg.memdesc_index %26[%c1_i32] : !ttg.memdesc<5x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %28, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %29 = ttg.memdesc_index %26[%c2_i32] : !ttg.memdesc<5x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %29, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %30 = ttg.memdesc_index %26[%c3_i32] : !ttg.memdesc<5x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %30, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %31 = ttg.memdesc_index %26[%c4_i32] : !ttg.memdesc<5x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %31, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %32 = ttg.local_alloc {alignment = 8 : i32, ttg.ws_generated_barrier} : () -> !ttg.memdesc<2x1xi64, #shared, #smem, mutable>
    %33 = ttg.memdesc_index %32[%c0_i32] : !ttg.memdesc<2x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %33, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %34 = ttg.memdesc_index %32[%c1_i32] : !ttg.memdesc<2x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %34, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %35 = ttg.local_alloc {ttg.ws_generated_barrier} : () -> !ttg.memdesc<2x1xi64, #shared, #smem, mutable>
    %36 = ttg.memdesc_index %35[%c0_i32] : !ttg.memdesc<2x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %36, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %37 = ttg.memdesc_index %35[%c1_i32] : !ttg.memdesc<2x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %37, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %38 = ttg.local_alloc {ttg.ws_generated_barrier} : () -> !ttg.memdesc<1x1xi64, #shared, #smem, mutable>
    %39 = ttg.local_alloc {ttg.ws_generated_barrier} : () -> !ttg.memdesc<1x1xi64, #shared, #smem, mutable>
    %40 = ttg.memdesc_index %38[%c0_i32] : !ttg.memdesc<1x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %40, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %41 = ttg.memdesc_index %39[%c0_i32] : !ttg.memdesc<1x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %41, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %42 = ttg.local_alloc {ttg.ws_generated_barrier} : () -> !ttg.memdesc<1x1xi64, #shared, #smem, mutable>
    %43 = ttg.local_alloc {ttg.ws_generated_barrier} : () -> !ttg.memdesc<1x1xi64, #shared, #smem, mutable>
    %44 = ttg.memdesc_index %42[%c0_i32] : !ttg.memdesc<1x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %44, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %45 = ttg.memdesc_index %43[%c0_i32] : !ttg.memdesc<1x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %45, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %46 = ttg.local_alloc {ttg.ws_generated_barrier} : () -> !ttg.memdesc<1x1xi64, #shared, #smem, mutable>
    %47 = ttg.local_alloc {ttg.ws_generated_barrier} : () -> !ttg.memdesc<1x1xi64, #shared, #smem, mutable>
    %48 = ttg.memdesc_index %46[%c0_i32] : !ttg.memdesc<1x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %48, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %49 = ttg.memdesc_index %47[%c0_i32] : !ttg.memdesc<1x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %49, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %50 = ttg.local_alloc {ttg.ws_generated_barrier} : () -> !ttg.memdesc<1x1xi64, #shared, #smem, mutable>
    %51 = ttg.local_alloc {ttg.ws_generated_barrier} : () -> !ttg.memdesc<1x1xi64, #shared, #smem, mutable>
    %52 = ttg.memdesc_index %50[%c0_i32] : !ttg.memdesc<1x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %52, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %53 = ttg.memdesc_index %51[%c0_i32] : !ttg.memdesc<1x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %53, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %54 = ttg.local_alloc {ttg.ws_generated_barrier} : () -> !ttg.memdesc<1x1xi64, #shared, #smem, mutable>
    %55 = ttg.memdesc_index %54[%c0_i32] : !ttg.memdesc<1x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %55, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %56 = ttg.local_alloc {ttg.ws_generated_barrier} : () -> !ttg.memdesc<1x1xi64, #shared, #smem, mutable>
    %57 = ttg.memdesc_index %56[%c0_i32] : !ttg.memdesc<1x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %57, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %58 = ttg.local_alloc {ttg.ws_generated_barrier} : () -> !ttg.memdesc<1x1xi64, #shared, #smem, mutable>
    %59 = ttg.memdesc_index %58[%c0_i32] : !ttg.memdesc<1x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %59, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %60 = ttg.local_alloc {ttg.ws_generated_barrier} : () -> !ttg.memdesc<1x1xi64, #shared, #smem, mutable>
    %61 = ttg.memdesc_index %60[%c0_i32] : !ttg.memdesc<1x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %61, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %62 = ttg.local_alloc {ttg.ws_generated_barrier} : () -> !ttg.memdesc<4x1xi64, #shared, #smem, mutable>
    %63 = ttg.local_alloc {ttg.ws_generated_barrier} : () -> !ttg.memdesc<4x1xi64, #shared, #smem, mutable>
    %64 = ttg.memdesc_index %62[%c0_i32] : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %64, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %65 = ttg.memdesc_index %63[%c0_i32] : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %65, 3 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %66 = ttg.memdesc_index %62[%c1_i32] : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %66, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %67 = ttg.memdesc_index %63[%c1_i32] : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %67, 3 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %68 = ttg.memdesc_index %62[%c2_i32] : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %68, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %69 = ttg.memdesc_index %63[%c2_i32] : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %69, 3 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %70 = ttg.memdesc_index %62[%c3_i32] : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %70, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %71 = ttg.memdesc_index %63[%c3_i32] : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %71, 3 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttg.barrier local
    %result = ttng.tmem_alloc {buffer.copy = 2 : i32, buffer.id = 11 : i32} : () -> !ttg.memdesc<2x128x256xf32, #tmem, #ttng.tensor_memory, mutable>
    %72 = ttg.local_alloc {allocation.shareGroup = 0 : i32, buffer.copy = 1 : i32, buffer.id = 0 : i32, buffer.tmaStaging = 1 : i32} : () -> !ttg.memdesc<1x128x64xbf16, #shared1, #smem, mutable>
    %73 = ttg.local_alloc {buffer.copy = 5 : i32, buffer.id = 4 : i32} : () -> !ttg.memdesc<5x128x64xbf16, #shared1, #smem, mutable>
    %74 = ttg.local_alloc {buffer.copy = 5 : i32, buffer.id = 5 : i32} : () -> !ttg.memdesc<5x128x64xbf16, #shared1, #smem, mutable>
    %75 = ttg.local_alloc {buffer.copy = 1 : i32, buffer.id = 6 : i32} : () -> !ttg.memdesc<1x64xbf16, #shared2, #smem, mutable>
    %76 = ttg.local_alloc {buffer.copy = 1 : i32, buffer.id = 7 : i32} : () -> !ttg.memdesc<1x64xbf16, #shared2, #smem, mutable>
    %77 = ttg.local_alloc {buffer.copy = 1 : i32, buffer.id = 8 : i32} : () -> !ttg.memdesc<1x64xbf16, #shared2, #smem, mutable>
    %78 = ttg.local_alloc {buffer.copy = 1 : i32, buffer.id = 9 : i32} : () -> !ttg.memdesc<1x64xbf16, #shared2, #smem, mutable>
    %79 = ttg.local_alloc {buffer.copy = 4 : i32, buffer.id = 10 : i32} : () -> !ttg.memdesc<4x1xi64, #shared, #smem, mutable>
    %80 = ttg.local_alloc : () -> !ttg.memdesc<2xi64, #shared, #smem, mutable>
    %81 = ttg.local_alloc : () -> !ttg.memdesc<1x1xi64, #shared, #smem, mutable>
    %82 = ttg.memdesc_index %81[%c0_i32] : !ttg.memdesc<1x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %82, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %83 = ttg.local_alloc : () -> !ttg.memdesc<1x1xi64, #shared, #smem, mutable>
    %84 = ttg.memdesc_index %83[%c0_i32] : !ttg.memdesc<1x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %84, 2 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %85 = ttg.local_alloc : () -> !ttg.memdesc<5x1xi64, #shared, #smem, mutable>
    %86 = ttg.memdesc_index %85[%c0_i32] : !ttg.memdesc<5x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %86, 2 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %87 = ttg.memdesc_index %85[%c1_i32] : !ttg.memdesc<5x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %87, 2 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %88 = ttg.memdesc_index %85[%c2_i32] : !ttg.memdesc<5x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %88, 2 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %89 = ttg.memdesc_index %85[%c3_i32] : !ttg.memdesc<5x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %89, 2 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %90 = ttg.memdesc_index %85[%c4_i32] : !ttg.memdesc<5x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %90, 2 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttg.warp_specialize(%74, %14, %result, %73, %20, %26, %8, %32, %79, %arg3, %72, %arg0, %arg1, %arg2, %6, %75, %4, %76, %2, %77, %0, %78, %35, %38, %39, %42, %43, %46, %47, %50, %51, %54, %56, %58, %60, %62, %63, %80, %82, %84, %85) attributes {requestedRegisters = array<i32: 24, 24, 24>, ttg.partition.types = ["epilogue", "gemm", "epilogue_store", "load"]}
    default {
      %91 = scf.while (%arg5 = %true, %arg6 = %c0_i64) : (i1, i64) -> i64 {
        scf.condition(%arg5) {async_task_id = array<i32: 0>} %arg6 : i64
      } do {
      ^bb0(%arg5: i64):
        %92 = arith.divui %arg5, %c2_i64 {async_task_id = array<i32: 0>} : i64
        %93 = arith.muli %92, %c2_i64 {async_task_id = array<i32: 0>} : i64
        %94 = arith.subi %arg5, %93 {async_task_id = array<i32: 0>} : i64
        %95 = arith.trunci %94 {async_task_id = array<i32: 0>} : i64 to i32
        %96 = arith.andi %92, %c1_i64 {async_task_id = array<i32: 0>} : i64
        %97 = arith.trunci %96 {async_task_id = array<i32: 0>} : i64 to i1
        %98 = ttg.memdesc_index %result[%95] {async_task_id = array<i32: 0>} : !ttg.memdesc<2x128x256xf32, #tmem, #ttng.tensor_memory, mutable> -> !ttg.memdesc<128x256xf32, #tmem, #ttng.tensor_memory, mutable>
        %99 = ttg.memdesc_index %32[%95] {async_task_id = array<i32: 0>} : !ttg.memdesc<2x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %100 = arith.extui %97 {async_task_id = array<i32: 0>} : i1 to i32
        ttng.wait_barrier %99, %100 {async_task_id = array<i32: 0>, constraints = {WSBarrier = {channelGraph = array<i32: 1, 2, 3>, direction = "forward", dstTask = 1 : i32, guardedBufferIds = array<i32: 11>, maxRegionId = 3 : i32, minRegionId = 3 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %101 = ttng.tmem_subslice %98 {offset = 0 : i32} : !ttg.memdesc<128x256xf32, #tmem, #ttng.tensor_memory, mutable> -> !ttg.memdesc<128x128xf32, #tmem1, #ttng.tensor_memory, mutable, 128x256>
        %102 = ttng.tmem_subslice %101 {offset = 0 : i32} : !ttg.memdesc<128x128xf32, #tmem1, #ttng.tensor_memory, mutable, 128x256> -> !ttg.memdesc<128x64xf32, #tmem2, #ttng.tensor_memory, mutable, 128x256>
        %result_0 = ttng.tmem_load %102 : !ttg.memdesc<128x64xf32, #tmem2, #ttng.tensor_memory, mutable, 128x256> -> tensor<128x64xf32, #linear>
        %103 = ttng.tmem_subslice %101 {offset = 64 : i32} : !ttg.memdesc<128x128xf32, #tmem1, #ttng.tensor_memory, mutable, 128x256> -> !ttg.memdesc<128x64xf32, #tmem2, #ttng.tensor_memory, mutable, 128x256>
        %result_1 = ttng.tmem_load %103 : !ttg.memdesc<128x64xf32, #tmem2, #ttng.tensor_memory, mutable, 128x256> -> tensor<128x64xf32, #linear>
        %104 = ttng.tmem_subslice %98 {offset = 128 : i32} : !ttg.memdesc<128x256xf32, #tmem, #ttng.tensor_memory, mutable> -> !ttg.memdesc<128x128xf32, #tmem1, #ttng.tensor_memory, mutable, 128x256>
        %105 = ttng.tmem_subslice %104 {offset = 0 : i32} : !ttg.memdesc<128x128xf32, #tmem1, #ttng.tensor_memory, mutable, 128x256> -> !ttg.memdesc<128x64xf32, #tmem2, #ttng.tensor_memory, mutable, 128x256>
        %result_2 = ttng.tmem_load %105 : !ttg.memdesc<128x64xf32, #tmem2, #ttng.tensor_memory, mutable, 128x256> -> tensor<128x64xf32, #linear>
        %106 = ttng.tmem_subslice %104 {offset = 64 : i32} : !ttg.memdesc<128x128xf32, #tmem1, #ttng.tensor_memory, mutable, 128x256> -> !ttg.memdesc<128x64xf32, #tmem2, #ttng.tensor_memory, mutable, 128x256>
        %result_3 = ttng.tmem_load %106 : !ttg.memdesc<128x64xf32, #tmem2, #ttng.tensor_memory, mutable, 128x256> -> tensor<128x64xf32, #linear>
        %107 = ttg.memdesc_index %35[%95] {async_task_id = array<i32: 0>} : !ttg.memdesc<2x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.arrive_barrier %107, 1 {async_task_id = array<i32: 0>, constraints = {WSBarrier = {channelGraph = array<i32: 1, 2, 3>, dstTask = 1 : i32, guardedBufferIds = array<i32: 11>, maxRegionId = 6 : i32, minRegionId = 6 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %108 = arith.andi %arg5, %c1_i64 {async_task_id = array<i32: 0>} : i64
        %109 = arith.trunci %108 {async_task_id = array<i32: 0>} : i64 to i1
        %110 = ttg.memdesc_index %75[%c0_i32] {async_task_id = array<i32: 0>} : !ttg.memdesc<1x64xbf16, #shared2, #smem, mutable> -> !ttg.memdesc<64xbf16, #shared2, #smem, mutable>
        %111 = ttg.memdesc_index %6[%c0_i32] {async_task_id = array<i32: 0>} : !ttg.memdesc<1x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %112 = arith.extui %109 {async_task_id = array<i32: 0>} : i1 to i32
        ttng.wait_barrier %111, %112, %true {async_task_id = array<i32: 0>, constraints = {WSBarrier = {channelGraph = array<i32: 1, 2, 3>, direction = "forward", dstTask = 3 : i32, guardedBufferIds = array<i32: 6>, maxRegionId = 3 : i32, minRegionId = 3 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %113 = ttg.local_load %110 {async_task_id = array<i32: 0>} : !ttg.memdesc<64xbf16, #shared2, #smem, mutable> -> tensor<64xbf16, #ttg.slice<{dim = 1, parent = #blocked}>>
        %114 = ttg.memdesc_index %54[%c0_i32] {async_task_id = array<i32: 0>} : !ttg.memdesc<1x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.arrive_barrier %114, 1 {async_task_id = array<i32: 0>, constraints = {WSBarrier = {channelGraph = array<i32: 1, 2, 3>, dstTask = 3 : i32, guardedBufferIds = array<i32: 6>, maxRegionId = 6 : i32, minRegionId = 6 : i32, parentId = 1 : i32}}, ttng.fence_generic_reads} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %115 = tt.expand_dims %113 {async_task_id = array<i32: 0>, axis = 1 : i32} : tensor<64xbf16, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<64x1xbf16, #blocked>
        %116 = tt.trans %115 {async_task_id = array<i32: 0>, order = array<i32: 1, 0>} : tensor<64x1xbf16, #blocked> -> tensor<1x64xbf16, #blocked1>
        %117 = arith.extf %116 {async_task_id = array<i32: 0>} : tensor<1x64xbf16, #blocked1> to tensor<1x64xf32, #blocked1>
        %118 = ttg.convert_layout %117 {async_task_id = array<i32: 0>} : tensor<1x64xf32, #blocked1> -> tensor<1x64xf32, #linear>
        %119 = tt.broadcast %118 {async_task_id = array<i32: 0>} : tensor<1x64xf32, #linear> -> tensor<128x64xf32, #linear>
        %120 = arith.addf %result_0, %119 {async_task_id = array<i32: 0>} : tensor<128x64xf32, #linear>
        %121 = arith.truncf %120 {async_task_id = array<i32: 0>} : tensor<128x64xf32, #linear> to tensor<128x64xbf16, #linear>
        %122 = ttg.memdesc_index %72[%c0_i32] {async_task_id = array<i32: 0>} : !ttg.memdesc<1x128x64xbf16, #shared1, #smem, mutable> -> !ttg.memdesc<128x64xbf16, #shared1, #smem, mutable>
        %123 = ttg.memdesc_index %39[%c0_i32] {async_task_id = array<i32: 0>} : !ttg.memdesc<1x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %124 = arith.xori %109, %true : i1
        %125 = arith.extui %124 : i1 to i32
        ttng.wait_barrier %123, %125 {async_task_id = array<i32: 0>, constraints = {WSBarrier = {channelGraph = array<i32: 1, 2, 3>, dstTask = 2 : i32, guardedBufferIds = array<i32: 0>, maxRegionId = 6 : i32, minRegionId = 6 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %126 = ttg.memdesc_index %51[%c0_i32] {async_task_id = array<i32: 0>} : !ttg.memdesc<1x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.wait_barrier %126, %125 {async_task_id = array<i32: 0>, constraints = {WSBarrier = {channelGraph = array<i32: 1, 2, 3>, dstTask = 2 : i32, guardedBufferIds = array<i32: 0>, maxRegionId = 6 : i32, minRegionId = 6 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %127 = ttg.memdesc_index %43[%c0_i32] {async_task_id = array<i32: 0>} : !ttg.memdesc<1x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.wait_barrier %127, %125 {async_task_id = array<i32: 0>, constraints = {WSBarrier = {channelGraph = array<i32: 1, 2, 3>, dstTask = 2 : i32, guardedBufferIds = array<i32: 0>, maxRegionId = 6 : i32, minRegionId = 6 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttg.local_store %121, %122 {async_task_id = array<i32: 0>} : tensor<128x64xbf16, #linear> -> !ttg.memdesc<128x64xbf16, #shared1, #smem, mutable>
        %128 = ttg.memdesc_index %38[%c0_i32] {async_task_id = array<i32: 0>} : !ttg.memdesc<1x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.arrive_barrier %128, 1 {async_task_id = array<i32: 0>, constraints = {WSBarrier = {channelGraph = array<i32: 1, 2, 3>, dstTask = 2 : i32, guardedBufferIds = array<i32: 0>, maxRegionId = 3 : i32, minRegionId = 3 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %129 = ttg.memdesc_index %76[%c0_i32] {async_task_id = array<i32: 0>} : !ttg.memdesc<1x64xbf16, #shared2, #smem, mutable> -> !ttg.memdesc<64xbf16, #shared2, #smem, mutable>
        %130 = ttg.memdesc_index %4[%c0_i32] {async_task_id = array<i32: 0>} : !ttg.memdesc<1x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.wait_barrier %130, %112, %true {async_task_id = array<i32: 0>, constraints = {WSBarrier = {channelGraph = array<i32: 1, 2, 3>, direction = "forward", dstTask = 3 : i32, guardedBufferIds = array<i32: 7>, maxRegionId = 3 : i32, minRegionId = 3 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %131 = ttg.local_load %129 {async_task_id = array<i32: 0>} : !ttg.memdesc<64xbf16, #shared2, #smem, mutable> -> tensor<64xbf16, #ttg.slice<{dim = 1, parent = #blocked}>>
        %132 = ttg.memdesc_index %56[%c0_i32] {async_task_id = array<i32: 0>} : !ttg.memdesc<1x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.arrive_barrier %132, 1 {async_task_id = array<i32: 0>, constraints = {WSBarrier = {channelGraph = array<i32: 1, 2, 3>, dstTask = 3 : i32, guardedBufferIds = array<i32: 7>, maxRegionId = 6 : i32, minRegionId = 6 : i32, parentId = 1 : i32}}, ttng.fence_generic_reads} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %133 = tt.expand_dims %131 {async_task_id = array<i32: 0>, axis = 1 : i32} : tensor<64xbf16, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<64x1xbf16, #blocked>
        %134 = tt.trans %133 {async_task_id = array<i32: 0>, order = array<i32: 1, 0>} : tensor<64x1xbf16, #blocked> -> tensor<1x64xbf16, #blocked1>
        %135 = arith.extf %134 {async_task_id = array<i32: 0>} : tensor<1x64xbf16, #blocked1> to tensor<1x64xf32, #blocked1>
        %136 = ttg.convert_layout %135 {async_task_id = array<i32: 0>} : tensor<1x64xf32, #blocked1> -> tensor<1x64xf32, #linear>
        %137 = tt.broadcast %136 {async_task_id = array<i32: 0>} : tensor<1x64xf32, #linear> -> tensor<128x64xf32, #linear>
        %138 = arith.addf %result_1, %137 {async_task_id = array<i32: 0>} : tensor<128x64xf32, #linear>
        %139 = arith.truncf %138 {async_task_id = array<i32: 0>} : tensor<128x64xf32, #linear> to tensor<128x64xbf16, #linear>
        %140 = arith.extui %109 : i1 to i32
        ttng.wait_barrier %123, %140 {async_task_id = array<i32: 0>, constraints = {WSBarrier = {channelGraph = array<i32: 1, 2, 3>, dstTask = 2 : i32, guardedBufferIds = array<i32: 0>, maxRegionId = 6 : i32, minRegionId = 6 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %141 = ttg.memdesc_index %47[%c0_i32] {async_task_id = array<i32: 0>} : !ttg.memdesc<1x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.wait_barrier %141, %125 {async_task_id = array<i32: 0>, constraints = {WSBarrier = {channelGraph = array<i32: 1, 2, 3>, dstTask = 2 : i32, guardedBufferIds = array<i32: 0>, maxRegionId = 6 : i32, minRegionId = 6 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttg.local_store %139, %122 {async_task_id = array<i32: 0>} : tensor<128x64xbf16, #linear> -> !ttg.memdesc<128x64xbf16, #shared1, #smem, mutable>
        %142 = ttg.memdesc_index %42[%c0_i32] {async_task_id = array<i32: 0>} : !ttg.memdesc<1x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.arrive_barrier %142, 1 {async_task_id = array<i32: 0>, constraints = {WSBarrier = {channelGraph = array<i32: 1, 2, 3>, dstTask = 2 : i32, guardedBufferIds = array<i32: 0>, maxRegionId = 3 : i32, minRegionId = 3 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %143 = ttg.memdesc_index %77[%c0_i32] {async_task_id = array<i32: 0>} : !ttg.memdesc<1x64xbf16, #shared2, #smem, mutable> -> !ttg.memdesc<64xbf16, #shared2, #smem, mutable>
        %144 = ttg.memdesc_index %2[%c0_i32] {async_task_id = array<i32: 0>} : !ttg.memdesc<1x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.wait_barrier %144, %112, %true {async_task_id = array<i32: 0>, constraints = {WSBarrier = {channelGraph = array<i32: 1, 2, 3>, direction = "forward", dstTask = 3 : i32, guardedBufferIds = array<i32: 8>, maxRegionId = 3 : i32, minRegionId = 3 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %145 = ttg.local_load %143 {async_task_id = array<i32: 0>} : !ttg.memdesc<64xbf16, #shared2, #smem, mutable> -> tensor<64xbf16, #ttg.slice<{dim = 1, parent = #blocked}>>
        %146 = ttg.memdesc_index %58[%c0_i32] {async_task_id = array<i32: 0>} : !ttg.memdesc<1x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.arrive_barrier %146, 1 {async_task_id = array<i32: 0>, constraints = {WSBarrier = {channelGraph = array<i32: 1, 2, 3>, dstTask = 3 : i32, guardedBufferIds = array<i32: 8>, maxRegionId = 6 : i32, minRegionId = 6 : i32, parentId = 1 : i32}}, ttng.fence_generic_reads} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %147 = tt.expand_dims %145 {async_task_id = array<i32: 0>, axis = 1 : i32} : tensor<64xbf16, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<64x1xbf16, #blocked>
        %148 = tt.trans %147 {async_task_id = array<i32: 0>, order = array<i32: 1, 0>} : tensor<64x1xbf16, #blocked> -> tensor<1x64xbf16, #blocked1>
        %149 = arith.extf %148 {async_task_id = array<i32: 0>} : tensor<1x64xbf16, #blocked1> to tensor<1x64xf32, #blocked1>
        %150 = ttg.convert_layout %149 {async_task_id = array<i32: 0>} : tensor<1x64xf32, #blocked1> -> tensor<1x64xf32, #linear>
        %151 = tt.broadcast %150 {async_task_id = array<i32: 0>} : tensor<1x64xf32, #linear> -> tensor<128x64xf32, #linear>
        %152 = arith.addf %result_2, %151 {async_task_id = array<i32: 0>} : tensor<128x64xf32, #linear>
        %153 = arith.truncf %152 {async_task_id = array<i32: 0>} : tensor<128x64xf32, #linear> to tensor<128x64xbf16, #linear>
        ttng.wait_barrier %127, %140 {async_task_id = array<i32: 0>, constraints = {WSBarrier = {channelGraph = array<i32: 1, 2, 3>, dstTask = 2 : i32, guardedBufferIds = array<i32: 0>, maxRegionId = 6 : i32, minRegionId = 6 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.wait_barrier %126, %125 {async_task_id = array<i32: 0>, constraints = {WSBarrier = {channelGraph = array<i32: 1, 2, 3>, dstTask = 2 : i32, guardedBufferIds = array<i32: 0>, maxRegionId = 6 : i32, minRegionId = 6 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttg.local_store %153, %122 {async_task_id = array<i32: 0>} : tensor<128x64xbf16, #linear> -> !ttg.memdesc<128x64xbf16, #shared1, #smem, mutable>
        %154 = ttg.memdesc_index %46[%c0_i32] {async_task_id = array<i32: 0>} : !ttg.memdesc<1x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.arrive_barrier %154, 1 {async_task_id = array<i32: 0>, constraints = {WSBarrier = {channelGraph = array<i32: 1, 2, 3>, dstTask = 2 : i32, guardedBufferIds = array<i32: 0>, maxRegionId = 3 : i32, minRegionId = 3 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %155 = ttg.memdesc_index %78[%c0_i32] {async_task_id = array<i32: 0>} : !ttg.memdesc<1x64xbf16, #shared2, #smem, mutable> -> !ttg.memdesc<64xbf16, #shared2, #smem, mutable>
        %156 = ttg.memdesc_index %0[%c0_i32] {async_task_id = array<i32: 0>} : !ttg.memdesc<1x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.wait_barrier %156, %112, %true {async_task_id = array<i32: 0>, constraints = {WSBarrier = {channelGraph = array<i32: 1, 2, 3>, direction = "forward", dstTask = 3 : i32, guardedBufferIds = array<i32: 9>, maxRegionId = 3 : i32, minRegionId = 3 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %157 = ttg.local_load %155 {async_task_id = array<i32: 0>} : !ttg.memdesc<64xbf16, #shared2, #smem, mutable> -> tensor<64xbf16, #ttg.slice<{dim = 1, parent = #blocked}>>
        %158 = ttg.memdesc_index %60[%c0_i32] {async_task_id = array<i32: 0>} : !ttg.memdesc<1x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.arrive_barrier %158, 1 {async_task_id = array<i32: 0>, constraints = {WSBarrier = {channelGraph = array<i32: 1, 2, 3>, dstTask = 3 : i32, guardedBufferIds = array<i32: 9>, maxRegionId = 6 : i32, minRegionId = 6 : i32, parentId = 1 : i32}}, ttng.fence_generic_reads} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %159 = tt.expand_dims %157 {async_task_id = array<i32: 0>, axis = 1 : i32} : tensor<64xbf16, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<64x1xbf16, #blocked>
        %160 = tt.trans %159 {async_task_id = array<i32: 0>, order = array<i32: 1, 0>} : tensor<64x1xbf16, #blocked> -> tensor<1x64xbf16, #blocked1>
        %161 = arith.extf %160 {async_task_id = array<i32: 0>} : tensor<1x64xbf16, #blocked1> to tensor<1x64xf32, #blocked1>
        %162 = ttg.convert_layout %161 {async_task_id = array<i32: 0>} : tensor<1x64xf32, #blocked1> -> tensor<1x64xf32, #linear>
        %163 = tt.broadcast %162 {async_task_id = array<i32: 0>} : tensor<1x64xf32, #linear> -> tensor<128x64xf32, #linear>
        %164 = arith.addf %result_3, %163 {async_task_id = array<i32: 0>} : tensor<128x64xf32, #linear>
        %165 = arith.truncf %164 {async_task_id = array<i32: 0>} : tensor<128x64xf32, #linear> to tensor<128x64xbf16, #linear>
        ttng.wait_barrier %141, %140 {async_task_id = array<i32: 0>, constraints = {WSBarrier = {channelGraph = array<i32: 1, 2, 3>, dstTask = 2 : i32, guardedBufferIds = array<i32: 0>, maxRegionId = 6 : i32, minRegionId = 6 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttg.local_store %165, %122 {async_task_id = array<i32: 0>} : tensor<128x64xbf16, #linear> -> !ttg.memdesc<128x64xbf16, #shared1, #smem, mutable>
        %166 = ttg.memdesc_index %50[%c0_i32] {async_task_id = array<i32: 0>} : !ttg.memdesc<1x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.arrive_barrier %166, 1 {async_task_id = array<i32: 0>, constraints = {WSBarrier = {channelGraph = array<i32: 1, 2, 3>, dstTask = 2 : i32, guardedBufferIds = array<i32: 0>, maxRegionId = 3 : i32, minRegionId = 3 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %167 = arith.divui %arg5, %c4_i64 {async_task_id = array<i32: 0>} : i64
        %168 = arith.muli %167, %c4_i64 {async_task_id = array<i32: 0>} : i64
        %169 = arith.subi %arg5, %168 {async_task_id = array<i32: 0>} : i64
        %170 = arith.trunci %169 {async_task_id = array<i32: 0>} : i64 to i32
        %171 = arith.andi %167, %c1_i64 {async_task_id = array<i32: 0>} : i64
        %172 = arith.trunci %171 {async_task_id = array<i32: 0>} : i64 to i1
        %173 = ttg.memdesc_index %79[%170] {async_task_id = array<i32: 0>} : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %174 = ttg.memdesc_index %62[%170] {async_task_id = array<i32: 0>} : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %175 = arith.extui %172 : i1 to i32
        ttng.wait_barrier %174, %175 {async_task_id = array<i32: 0>, constraints = {WSBarrier = {channelGraph = array<i32: 1, 2, 3>, dstTask = 3 : i32, guardedBufferIds = array<i32: 10>, maxRegionId = 3 : i32, minRegionId = 3 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %176 = ttg.local_load %173 {async_task_id = array<i32: 0>} : !ttg.memdesc<1xi64, #shared, #smem, mutable> -> tensor<1xi64, #blocked2>
        %177 = ttg.memdesc_index %63[%170] {async_task_id = array<i32: 0>} : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.arrive_barrier %177, 1 {async_task_id = array<i32: 0>, constraints = {WSBarrier = {channelGraph = array<i32: 1, 2, 3>, dstTask = 3 : i32, guardedBufferIds = array<i32: 10>, maxRegionId = 6 : i32, minRegionId = 6 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %178 = tt.unsplat %176 {async_task_id = array<i32: 0>} : tensor<1xi64, #blocked2>
        %179 = arith.shrui %178, %c63_i64 {async_task_id = array<i32: 0>} : i64
        %180 = arith.trunci %179 {async_task_id = array<i32: 0>} : i64 to i1
        %181 = arith.addi %arg5, %c1_i64 {async_task_id = array<i32: 0>} : i64
        scf.yield {async_task_id = array<i32: 0>} %180, %181 : i1, i64
      } attributes {async_task_id = array<i32: 0>, tt.data_partition_factor = 1 : i32, tt.separate_epilogue_store = true, tt.smem_operand_ring_first = true, tt.tile_prefetch_depth = 4 : i32, tt.warp_specialize, ttg.clc_persistent, ttg.partition.stages = [0 : i32, 1 : i32, 0 : i32, 0 : i32], ttg.partition.types = ["epilogue", "gemm", "epilogue_store", "load"], ttg.warp_specialize.tag = 0 : i32}
      ttg.warp_yield
    }
    partition0(%arg5: !ttg.memdesc<5x128x64xbf16, #shared1, #smem, mutable>, %arg6: !ttg.memdesc<5x1xi64, #shared, #smem, mutable>, %arg7: !ttg.memdesc<2x128x256xf32, #tmem, #ttng.tensor_memory, mutable>, %arg8: !ttg.memdesc<5x128x64xbf16, #shared1, #smem, mutable>, %arg9: !ttg.memdesc<5x1xi64, #shared, #smem, mutable>, %arg10: !ttg.memdesc<5x1xi64, #shared, #smem, mutable>, %arg11: !ttg.memdesc<5x1xi64, #shared, #smem, mutable>, %arg12: !ttg.memdesc<2x1xi64, #shared, #smem, mutable>, %arg13: !ttg.memdesc<4x1xi64, #shared, #smem, mutable>, %arg14: !tt.ptr<bf16>, %arg15: !ttg.memdesc<1x128x64xbf16, #shared1, #smem, mutable>, %arg16: !tt.ptr<bf16>, %arg17: !tt.ptr<bf16>, %arg18: !tt.ptr<bf16>, %arg19: !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, %arg20: !ttg.memdesc<1x64xbf16, #shared2, #smem, mutable>, %arg21: !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, %arg22: !ttg.memdesc<1x64xbf16, #shared2, #smem, mutable>, %arg23: !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, %arg24: !ttg.memdesc<1x64xbf16, #shared2, #smem, mutable>, %arg25: !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, %arg26: !ttg.memdesc<1x64xbf16, #shared2, #smem, mutable>, %arg27: !ttg.memdesc<2x1xi64, #shared, #smem, mutable>, %arg28: !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, %arg29: !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, %arg30: !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, %arg31: !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, %arg32: !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, %arg33: !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, %arg34: !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, %arg35: !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, %arg36: !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, %arg37: !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, %arg38: !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, %arg39: !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, %arg40: !ttg.memdesc<4x1xi64, #shared, #smem, mutable>, %arg41: !ttg.memdesc<4x1xi64, #shared, #smem, mutable>, %arg42: !ttg.memdesc<2xi64, #shared, #smem, mutable>, %arg43: !ttg.memdesc<1xi64, #shared, #smem, mutable>, %arg44: !ttg.memdesc<1xi64, #shared, #smem, mutable>, %arg45: !ttg.memdesc<5x1xi64, #shared, #smem, mutable>) num_warps(1) {
      %c-2_i32 = arith.constant -2 : i32
      %c4_i64_0 = arith.constant {async_task_id = array<i32: 1>} 4 : i64
      %c2_i32_1 = arith.constant {async_task_id = array<i32: 1>} 2 : i32
      %c5_i64 = arith.constant {async_task_id = array<i32: 1>} 5 : i64
      %c1_i64_2 = arith.constant {async_task_id = array<i32: 1>} 1 : i64
      %c2_i64_3 = arith.constant {async_task_id = array<i32: 1>} 2 : i64
      %c0_i64_4 = arith.constant {async_task_id = array<i32: 1>} 0 : i64
      %c63_i64_5 = arith.constant {async_task_id = array<i32: 1>} 63 : i64
      %c0_i32_6 = arith.constant {async_task_id = array<i32: 1>} 0 : i32
      %c12_i32 = arith.constant {async_task_id = array<i32: 1>} 12 : i32
      %true_7 = arith.constant {async_task_id = array<i32: 1>} true
      %c1_i32_8 = arith.constant {async_task_id = array<i32: 1>} 1 : i32
      %false = arith.constant {async_task_id = array<i32: 1>} false
      %91:2 = scf.while (%arg46 = %true_7, %arg47 = %c0_i64_4, %arg48 = %c0_i64_4) : (i1, i64, i64) -> (i64, i64) {
        scf.condition(%arg46) {async_task_id = array<i32: 1>} %arg47, %arg48 : i64, i64
      } do {
      ^bb0(%arg46: i64, %arg47: i64):
        %92 = arith.divui %arg46, %c2_i64_3 {async_task_id = array<i32: 1>} : i64
        %93 = arith.muli %92, %c2_i64_3 {async_task_id = array<i32: 1>} : i64
        %94 = arith.subi %arg46, %93 {async_task_id = array<i32: 1>} : i64
        %95 = arith.trunci %94 {async_task_id = array<i32: 1>} : i64 to i32
        %96 = arith.andi %92, %c1_i64_2 {async_task_id = array<i32: 1>} : i64
        %97 = arith.trunci %96 {async_task_id = array<i32: 1>} : i64 to i1
        %98 = ttg.memdesc_index %arg27[%95] {async_task_id = array<i32: 1>} : !ttg.memdesc<2x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %99 = arith.xori %97, %true_7 : i1
        %100 = arith.extui %99 : i1 to i32
        ttng.wait_barrier %98, %100 {async_task_id = array<i32: 1>, constraints = {WSBarrier = {channelGraph = array<i32: 0, 2, 3>, dstTask = 0 : i32, guardedBufferIds = array<i32: 11>, maxRegionId = 6 : i32, minRegionId = 5 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %101 = arith.remui %arg46, %c5_i64 : i64
        %102 = arith.divui %arg46, %c5_i64 : i64
        %103 = arith.andi %102, %c1_i64_2 : i64
        %104 = arith.trunci %101 : i64 to i32
        %105 = arith.trunci %103 : i64 to i32
        %106 = ttg.memdesc_index %arg45[%104] : !ttg.memdesc<5x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %107 = nvg.cluster_id
        %108 = arith.andi %107, %c-2_i32 : i32
        %109 = ttng.map_to_remote_buffer %106, %108 : !ttg.memdesc<1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #ttng.shared_cluster_memory, mutable>
        ttng.arrive_barrier %109, 1 : !ttg.memdesc<1xi64, #shared, #ttng.shared_cluster_memory, mutable>
        %110 = arith.remui %107, %c2_i32_1 : i32
        %111 = arith.cmpi eq, %110, %c0_i32_6 : i32
        ttng.wait_barrier %106, %105, %111 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %112:2 = scf.for %arg48 = %c0_i32_6 to %c12_i32 step %c1_i32_8 iter_args(%arg49 = %false, %arg50 = %arg47) -> (i1, i64)  : i32 {
          %129 = arith.divui %arg50, %c5_i64 {async_task_id = array<i32: 1>} : i64
          %130 = arith.muli %129, %c5_i64 {async_task_id = array<i32: 1>} : i64
          %131 = arith.subi %arg50, %130 {async_task_id = array<i32: 1>} : i64
          %132 = arith.trunci %131 {async_task_id = array<i32: 1>} : i64 to i32
          %133 = arith.andi %129, %c1_i64_2 {async_task_id = array<i32: 1>} : i64
          %134 = arith.trunci %133 {async_task_id = array<i32: 1>} : i64 to i1
          %135 = ttg.memdesc_index %arg5[%132] {async_task_id = array<i32: 1>} : !ttg.memdesc<5x128x64xbf16, #shared1, #smem, mutable> -> !ttg.memdesc<128x64xbf16, #shared1, #smem, mutable>
          %136 = ttg.memdesc_index %arg6[%132] {async_task_id = array<i32: 1>} : !ttg.memdesc<5x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
          %137 = arith.extui %134 {async_task_id = array<i32: 1>} : i1 to i32
          %138 = nvg.cluster_id {async_task_id = array<i32: 1>}
          %139 = arith.remui %138, %c2_i32_1 {async_task_id = array<i32: 1>} : i32
          %140 = arith.cmpi eq, %139, %c0_i32_6 {async_task_id = array<i32: 1>} : i32
          ttng.wait_barrier %136, %137, %140 {async_task_id = array<i32: 1>, constraints = {WSBarrier = {channelGraph = array<i32: 0, 2, 3>, direction = "forward", dstTask = 3 : i32, guardedBufferIds = array<i32: 5>, maxRegionId = 1 : i32, minRegionId = 1 : i32, parentId = 2 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
          %141 = ttg.memdesc_trans %135 {async_task_id = array<i32: 1>, order = array<i32: 1, 0>} : !ttg.memdesc<128x64xbf16, #shared1, #smem, mutable> -> !ttg.memdesc<64x128xbf16, #shared3, #smem, mutable>
          %142 = ttg.memdesc_index %arg7[%95] {async_task_id = array<i32: 1>} : !ttg.memdesc<2x128x256xf32, #tmem, #ttng.tensor_memory, mutable> -> !ttg.memdesc<128x256xf32, #tmem, #ttng.tensor_memory, mutable>
          %143 = ttg.memdesc_index %arg8[%132] {async_task_id = array<i32: 1>} : !ttg.memdesc<5x128x64xbf16, #shared1, #smem, mutable> -> !ttg.memdesc<128x64xbf16, #shared1, #smem, mutable>
          %144 = ttg.memdesc_index %arg9[%132] {async_task_id = array<i32: 1>} : !ttg.memdesc<5x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
          %145 = ttg.memdesc_index %arg10[%132] {async_task_id = array<i32: 1>} : !ttg.memdesc<5x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
          ttng.wait_barrier %145, %137, %140 {async_task_id = array<i32: 1>, constraints = {WSBarrier = {channelGraph = array<i32: 0, 2, 3>, direction = "forward", dstTask = 3 : i32, guardedBufferIds = array<i32: 4>, maxRegionId = 1 : i32, minRegionId = 1 : i32, parentId = 2 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
          %146 = ttg.memdesc_index %arg11[%132] {async_task_id = array<i32: 1>} : !ttg.memdesc<5x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
          ttng.tc_gen5_mma %143, %141, %142, %arg49, %true_7, %144[%true_7], %146[%true_7] {async_task_id = array<i32: 1>, is_async, tmem.start = array<i32: 0>, two_ctas} : !ttg.memdesc<128x64xbf16, #shared1, #smem, mutable>, !ttg.memdesc<64x128xbf16, #shared3, #smem, mutable>, !ttg.memdesc<128x256xf32, #tmem, #ttng.tensor_memory, mutable>, !ttg.memdesc<1xi64, #shared, #smem, mutable>, !ttg.memdesc<1xi64, #shared, #smem, mutable>
          %147 = arith.addi %arg50, %c1_i64_2 {async_task_id = array<i32: 1>} : i64
          scf.yield {async_task_id = array<i32: 1>} %true_7, %147 : i1, i64
        } {async_task_id = array<i32: 1>, tt.warp_specialize}
        %113 = ttg.memdesc_index %arg12[%95] {async_task_id = array<i32: 1>} : !ttg.memdesc<2x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.tc_gen5_commit %113 {async_task_id = array<i32: 1>} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %114 = arith.divui %arg46, %c4_i64_0 {async_task_id = array<i32: 1>} : i64
        %115 = arith.muli %114, %c4_i64_0 {async_task_id = array<i32: 1>} : i64
        %116 = arith.subi %arg46, %115 {async_task_id = array<i32: 1>} : i64
        %117 = arith.trunci %116 {async_task_id = array<i32: 1>} : i64 to i32
        %118 = arith.andi %114, %c1_i64_2 {async_task_id = array<i32: 1>} : i64
        %119 = arith.trunci %118 {async_task_id = array<i32: 1>} : i64 to i1
        %120 = ttg.memdesc_index %arg13[%117] {async_task_id = array<i32: 1>} : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %121 = ttg.memdesc_index %arg40[%117] {async_task_id = array<i32: 1>} : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %122 = arith.extui %119 : i1 to i32
        ttng.wait_barrier %121, %122 {async_task_id = array<i32: 1>, constraints = {WSBarrier = {channelGraph = array<i32: 0, 2, 3>, dstTask = 3 : i32, guardedBufferIds = array<i32: 10>, maxRegionId = 3 : i32, minRegionId = 3 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %123 = ttg.local_load %120 {async_task_id = array<i32: 1>} : !ttg.memdesc<1xi64, #shared, #smem, mutable> -> tensor<1xi64, #blocked3>
        %124 = ttg.memdesc_index %arg41[%117] {async_task_id = array<i32: 1>} : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.arrive_barrier %124, 1 {async_task_id = array<i32: 1>, constraints = {WSBarrier = {channelGraph = array<i32: 0, 2, 3>, dstTask = 3 : i32, guardedBufferIds = array<i32: 10>, maxRegionId = 6 : i32, minRegionId = 6 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %125 = tt.unsplat %123 {async_task_id = array<i32: 1>} : tensor<1xi64, #blocked3>
        %126 = arith.shrui %125, %c63_i64_5 {async_task_id = array<i32: 1>} : i64
        %127 = arith.trunci %126 {async_task_id = array<i32: 1>} : i64 to i1
        %128 = arith.addi %arg46, %c1_i64_2 {async_task_id = array<i32: 1>} : i64
        scf.yield {async_task_id = array<i32: 1>} %127, %128, %112#1 : i1, i64, i64
      } attributes {async_task_id = array<i32: 1>, tt.data_partition_factor = 1 : i32, tt.separate_epilogue_store = true, tt.smem_operand_ring_first = true, tt.tile_prefetch_depth = 4 : i32, tt.warp_specialize, ttg.clc_persistent, ttg.partition.stages = [0 : i32, 1 : i32, 0 : i32, 0 : i32], ttg.partition.types = ["epilogue", "gemm", "epilogue_store", "load"], ttg.warp_specialize.tag = 0 : i32}
      ttg.warp_return
    }
    partition1(%arg5: !ttg.memdesc<5x128x64xbf16, #shared1, #smem, mutable>, %arg6: !ttg.memdesc<5x1xi64, #shared, #smem, mutable>, %arg7: !ttg.memdesc<2x128x256xf32, #tmem, #ttng.tensor_memory, mutable>, %arg8: !ttg.memdesc<5x128x64xbf16, #shared1, #smem, mutable>, %arg9: !ttg.memdesc<5x1xi64, #shared, #smem, mutable>, %arg10: !ttg.memdesc<5x1xi64, #shared, #smem, mutable>, %arg11: !ttg.memdesc<5x1xi64, #shared, #smem, mutable>, %arg12: !ttg.memdesc<2x1xi64, #shared, #smem, mutable>, %arg13: !ttg.memdesc<4x1xi64, #shared, #smem, mutable>, %arg14: !tt.ptr<bf16>, %arg15: !ttg.memdesc<1x128x64xbf16, #shared1, #smem, mutable>, %arg16: !tt.ptr<bf16>, %arg17: !tt.ptr<bf16>, %arg18: !tt.ptr<bf16>, %arg19: !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, %arg20: !ttg.memdesc<1x64xbf16, #shared2, #smem, mutable>, %arg21: !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, %arg22: !ttg.memdesc<1x64xbf16, #shared2, #smem, mutable>, %arg23: !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, %arg24: !ttg.memdesc<1x64xbf16, #shared2, #smem, mutable>, %arg25: !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, %arg26: !ttg.memdesc<1x64xbf16, #shared2, #smem, mutable>, %arg27: !ttg.memdesc<2x1xi64, #shared, #smem, mutable>, %arg28: !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, %arg29: !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, %arg30: !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, %arg31: !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, %arg32: !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, %arg33: !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, %arg34: !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, %arg35: !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, %arg36: !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, %arg37: !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, %arg38: !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, %arg39: !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, %arg40: !ttg.memdesc<4x1xi64, #shared, #smem, mutable>, %arg41: !ttg.memdesc<4x1xi64, #shared, #smem, mutable>, %arg42: !ttg.memdesc<2xi64, #shared, #smem, mutable>, %arg43: !ttg.memdesc<1xi64, #shared, #smem, mutable>, %arg44: !ttg.memdesc<1xi64, #shared, #smem, mutable>, %arg45: !ttg.memdesc<5x1xi64, #shared, #smem, mutable>) num_warps(1) {
      %c6144_i64 = arith.constant 6144 : i64
      %c1_i32_0 = arith.constant 1 : i32
      %c4_i64_1 = arith.constant {async_task_id = array<i32: 2>} 4 : i64
      %c0_i64_2 = arith.constant {async_task_id = array<i32: 2>} 0 : i64
      %c2147483647_i64 = arith.constant {async_task_id = array<i32: 2>} 2147483647 : i64
      %c63_i64_3 = arith.constant {async_task_id = array<i32: 2>} 63 : i64
      %c192_i32 = arith.constant {async_task_id = array<i32: 2>} 192 : i32
      %c0_i32_4 = arith.constant {async_task_id = array<i32: 2>} 0 : i32
      %c198_i32 = arith.constant {async_task_id = array<i32: 2>} 198 : i32
      %c96_i32 = arith.constant {async_task_id = array<i32: 2>} 96 : i32
      %c64_i32 = arith.constant {async_task_id = array<i32: 2>} 64 : i32
      %c256_i32 = arith.constant {async_task_id = array<i32: 2>} 256 : i32
      %c128_i32 = arith.constant {async_task_id = array<i32: 2>} 128 : i32
      %true_5 = arith.constant {async_task_id = array<i32: 2>} true
      %c8_i32 = arith.constant {async_task_id = array<i32: 2>} 8 : i32
      %c25344_i32 = arith.constant {async_task_id = array<i32: 2>} 25344 : i32
      %c3072_i32 = arith.constant {async_task_id = array<i32: 2>} 3072 : i32
      %c1_i64_6 = arith.constant {async_task_id = array<i32: 2>} 1 : i64
      %91 = ttg.global_scratch_alloc {alignment = 128 : i32, nbytes = 128 : i32} : !tt.ptr<i8>
      ttng.tensormap_create %91, %arg14, [%c64_i32, %c128_i32], [%c3072_i32, %c25344_i32], [%c6144_i64], [%c1_i32_0, %c1_i32_0] {elem_type = 10 : i32, fill_mode = 0 : i32, interleave_layout = 0 : i32, swizzle_mode = 3 : i32} : (!tt.ptr<i8>, !tt.ptr<bf16>, i32, i32, i32, i32, i64, i32, i32) -> ()
      ttng.tensormap_fenceproxy_acquire %91 : !tt.ptr<i8>
      %92 = ttng.reinterpret_tensor_descriptor %91 : !tt.ptr<i8> to !tt.tensordesc<128x64xbf16, #shared1>
      %93 = tt.get_program_id x {async_task_id = array<i32: 2>} : i32
      %94:2 = scf.while (%arg46 = %true_5, %arg47 = %93, %arg48 = %c0_i64_2) : (i1, i32, i64) -> (i32, i64) {
        scf.condition(%arg46) {async_task_id = array<i32: 2>} %arg47, %arg48 : i32, i64
      } do {
      ^bb0(%arg46: i32, %arg47: i64):
        %95 = arith.divsi %arg46, %c96_i32 {async_task_id = array<i32: 2>} : i32
        %96 = arith.muli %95, %c8_i32 {async_task_id = array<i32: 2>} : i32
        %97 = arith.subi %c198_i32, %96 {async_task_id = array<i32: 2>} : i32
        %98 = arith.minsi %97, %c8_i32 {async_task_id = array<i32: 2>} : i32
        %99 = arith.remsi %arg46, %98 {async_task_id = array<i32: 2>} : i32
        %100 = arith.addi %96, %99 {async_task_id = array<i32: 2>} : i32
        %101 = arith.remsi %arg46, %c96_i32 {async_task_id = array<i32: 2>} : i32
        %102 = arith.divsi %101, %98 {async_task_id = array<i32: 2>} : i32
        %103 = arith.muli %100, %c128_i32 {async_task_id = array<i32: 2>} : i32
        %104 = arith.muli %102, %c256_i32 {async_task_id = array<i32: 2>} : i32
        %105 = arith.andi %arg47, %c1_i64_6 {async_task_id = array<i32: 2>} : i64
        %106 = arith.trunci %105 {async_task_id = array<i32: 2>} : i64 to i1
        %107 = ttg.memdesc_index %arg15[%c0_i32_4] {async_task_id = array<i32: 2>} : !ttg.memdesc<1x128x64xbf16, #shared1, #smem, mutable> -> !ttg.memdesc<128x64xbf16, #shared1, #smem, mutable>
        %108 = ttg.memdesc_index %arg28[%c0_i32_4] {async_task_id = array<i32: 2>} : !ttg.memdesc<1x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %109 = arith.extui %106 : i1 to i32
        ttng.wait_barrier %108, %109 {async_task_id = array<i32: 2>, constraints = {WSBarrier = {channelGraph = array<i32: 0, 1, 3>, dstTask = 0 : i32, guardedBufferIds = array<i32: 0>, maxRegionId = 3 : i32, minRegionId = 3 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %110 = ttng.async_tma_copy_local_to_global %92[%103, %104] %107 {async_task_id = array<i32: 2>} : !tt.tensordesc<128x64xbf16, #shared1>, !ttg.memdesc<128x64xbf16, #shared1, #smem, mutable> -> !ttg.async.token
        %111 = ttg.memdesc_index %arg29[%c0_i32_4] {async_task_id = array<i32: 2>} : !ttg.memdesc<1x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.async_tma_store_token_wait %110 , %111[%true_5]  {async_task_id = array<i32: 2>, can_rotate_by_buffer_count = 1 : i32} : !ttg.async.token, !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %112 = arith.addi %104, %c64_i32 {async_task_id = array<i32: 2>} : i32
        %113 = ttg.memdesc_index %arg30[%c0_i32_4] {async_task_id = array<i32: 2>} : !ttg.memdesc<1x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.wait_barrier %113, %109 {async_task_id = array<i32: 2>, constraints = {WSBarrier = {channelGraph = array<i32: 0, 1, 3>, dstTask = 0 : i32, guardedBufferIds = array<i32: 0>, maxRegionId = 3 : i32, minRegionId = 3 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %114 = ttng.async_tma_copy_local_to_global %92[%103, %112] %107 {async_task_id = array<i32: 2>} : !tt.tensordesc<128x64xbf16, #shared1>, !ttg.memdesc<128x64xbf16, #shared1, #smem, mutable> -> !ttg.async.token
        %115 = ttg.memdesc_index %arg31[%c0_i32_4] {async_task_id = array<i32: 2>} : !ttg.memdesc<1x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.async_tma_store_token_wait %114 , %115[%true_5]  {async_task_id = array<i32: 2>, can_rotate_by_buffer_count = 1 : i32} : !ttg.async.token, !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %116 = arith.addi %104, %c128_i32 {async_task_id = array<i32: 2>} : i32
        %117 = ttg.memdesc_index %arg32[%c0_i32_4] {async_task_id = array<i32: 2>} : !ttg.memdesc<1x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.wait_barrier %117, %109 {async_task_id = array<i32: 2>, constraints = {WSBarrier = {channelGraph = array<i32: 0, 1, 3>, dstTask = 0 : i32, guardedBufferIds = array<i32: 0>, maxRegionId = 3 : i32, minRegionId = 3 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %118 = ttng.async_tma_copy_local_to_global %92[%103, %116] %107 {async_task_id = array<i32: 2>} : !tt.tensordesc<128x64xbf16, #shared1>, !ttg.memdesc<128x64xbf16, #shared1, #smem, mutable> -> !ttg.async.token
        %119 = ttg.memdesc_index %arg33[%c0_i32_4] {async_task_id = array<i32: 2>} : !ttg.memdesc<1x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.async_tma_store_token_wait %118 , %119[%true_5]  {async_task_id = array<i32: 2>, can_rotate_by_buffer_count = 1 : i32} : !ttg.async.token, !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %120 = arith.addi %104, %c192_i32 {async_task_id = array<i32: 2>} : i32
        %121 = ttg.memdesc_index %arg34[%c0_i32_4] {async_task_id = array<i32: 2>} : !ttg.memdesc<1x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.wait_barrier %121, %109 {async_task_id = array<i32: 2>, constraints = {WSBarrier = {channelGraph = array<i32: 0, 1, 3>, dstTask = 0 : i32, guardedBufferIds = array<i32: 0>, maxRegionId = 3 : i32, minRegionId = 3 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %122 = ttng.async_tma_copy_local_to_global %92[%103, %120] %107 {async_task_id = array<i32: 2>} : !tt.tensordesc<128x64xbf16, #shared1>, !ttg.memdesc<128x64xbf16, #shared1, #smem, mutable> -> !ttg.async.token
        %123 = ttg.memdesc_index %arg35[%c0_i32_4] {async_task_id = array<i32: 2>} : !ttg.memdesc<1x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.async_tma_store_token_wait %122 , %123[%true_5]  {async_task_id = array<i32: 2>, can_rotate_by_buffer_count = 1 : i32} : !ttg.async.token, !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %124 = arith.divui %arg47, %c4_i64_1 {async_task_id = array<i32: 2>} : i64
        %125 = arith.muli %124, %c4_i64_1 {async_task_id = array<i32: 2>} : i64
        %126 = arith.subi %arg47, %125 {async_task_id = array<i32: 2>} : i64
        %127 = arith.trunci %126 {async_task_id = array<i32: 2>} : i64 to i32
        %128 = arith.andi %124, %c1_i64_6 {async_task_id = array<i32: 2>} : i64
        %129 = arith.trunci %128 {async_task_id = array<i32: 2>} : i64 to i1
        %130 = ttg.memdesc_index %arg13[%127] {async_task_id = array<i32: 2>} : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %131 = ttg.memdesc_index %arg40[%127] {async_task_id = array<i32: 2>} : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %132 = arith.extui %129 : i1 to i32
        ttng.wait_barrier %131, %132 {async_task_id = array<i32: 2>, constraints = {WSBarrier = {channelGraph = array<i32: 0, 1, 3>, dstTask = 3 : i32, guardedBufferIds = array<i32: 10>, maxRegionId = 3 : i32, minRegionId = 3 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %133 = ttg.local_load %130 {async_task_id = array<i32: 2>} : !ttg.memdesc<1xi64, #shared, #smem, mutable> -> tensor<1xi64, #blocked3>
        %134 = ttg.memdesc_index %arg41[%127] {async_task_id = array<i32: 2>} : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.arrive_barrier %134, 1 {async_task_id = array<i32: 2>, constraints = {WSBarrier = {channelGraph = array<i32: 0, 1, 3>, dstTask = 3 : i32, guardedBufferIds = array<i32: 10>, maxRegionId = 6 : i32, minRegionId = 6 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %135 = tt.unsplat %133 {async_task_id = array<i32: 2>} : tensor<1xi64, #blocked3>
        %136 = arith.shrui %135, %c63_i64_3 {async_task_id = array<i32: 2>} : i64
        %137 = arith.trunci %136 {async_task_id = array<i32: 2>} : i64 to i1
        %138 = arith.andi %135, %c2147483647_i64 {async_task_id = array<i32: 2>} : i64
        %139 = arith.trunci %138 {async_task_id = array<i32: 2>} : i64 to i32
        %140 = arith.addi %arg47, %c1_i64_6 {async_task_id = array<i32: 2>} : i64
        scf.yield {async_task_id = array<i32: 2>} %137, %139, %140 : i1, i32, i64
      } attributes {async_task_id = array<i32: 2>, tt.data_partition_factor = 1 : i32, tt.separate_epilogue_store = true, tt.smem_operand_ring_first = true, tt.tile_prefetch_depth = 4 : i32, tt.warp_specialize, ttg.clc_persistent, ttg.partition.stages = [0 : i32, 1 : i32, 0 : i32, 0 : i32], ttg.partition.types = ["epilogue", "gemm", "epilogue_store", "load"], ttg.warp_specialize.tag = 0 : i32}
      ttg.warp_return
    }
    partition2(%arg5: !ttg.memdesc<5x128x64xbf16, #shared1, #smem, mutable>, %arg6: !ttg.memdesc<5x1xi64, #shared, #smem, mutable>, %arg7: !ttg.memdesc<2x128x256xf32, #tmem, #ttng.tensor_memory, mutable>, %arg8: !ttg.memdesc<5x128x64xbf16, #shared1, #smem, mutable>, %arg9: !ttg.memdesc<5x1xi64, #shared, #smem, mutable>, %arg10: !ttg.memdesc<5x1xi64, #shared, #smem, mutable>, %arg11: !ttg.memdesc<5x1xi64, #shared, #smem, mutable>, %arg12: !ttg.memdesc<2x1xi64, #shared, #smem, mutable>, %arg13: !ttg.memdesc<4x1xi64, #shared, #smem, mutable>, %arg14: !tt.ptr<bf16>, %arg15: !ttg.memdesc<1x128x64xbf16, #shared1, #smem, mutable>, %arg16: !tt.ptr<bf16>, %arg17: !tt.ptr<bf16>, %arg18: !tt.ptr<bf16>, %arg19: !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, %arg20: !ttg.memdesc<1x64xbf16, #shared2, #smem, mutable>, %arg21: !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, %arg22: !ttg.memdesc<1x64xbf16, #shared2, #smem, mutable>, %arg23: !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, %arg24: !ttg.memdesc<1x64xbf16, #shared2, #smem, mutable>, %arg25: !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, %arg26: !ttg.memdesc<1x64xbf16, #shared2, #smem, mutable>, %arg27: !ttg.memdesc<2x1xi64, #shared, #smem, mutable>, %arg28: !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, %arg29: !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, %arg30: !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, %arg31: !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, %arg32: !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, %arg33: !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, %arg34: !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, %arg35: !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, %arg36: !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, %arg37: !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, %arg38: !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, %arg39: !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, %arg40: !ttg.memdesc<4x1xi64, #shared, #smem, mutable>, %arg41: !ttg.memdesc<4x1xi64, #shared, #smem, mutable>, %arg42: !ttg.memdesc<2xi64, #shared, #smem, mutable>, %arg43: !ttg.memdesc<1xi64, #shared, #smem, mutable>, %arg44: !ttg.memdesc<1xi64, #shared, #smem, mutable>, %arg45: !ttg.memdesc<5x1xi64, #shared, #smem, mutable>) num_warps(1) {
      %c1536_i64 = arith.constant 1536 : i64
      %c4_i64_0 = arith.constant {async_task_id = array<i32: 3>} 4 : i64
      %c-2_i32 = arith.constant {async_task_id = array<i32: 3>} -2 : i32
      %c5_i64 = arith.constant {async_task_id = array<i32: 3>} 5 : i64
      %c0_i64_1 = arith.constant {async_task_id = array<i32: 3>} 0 : i64
      %c2147483647_i64 = arith.constant {async_task_id = array<i32: 3>} 2147483647 : i64
      %c63_i64_2 = arith.constant {async_task_id = array<i32: 3>} 63 : i64
      %c192_i32 = arith.constant {async_task_id = array<i32: 3>} 192 : i32
      %c0_i32_3 = arith.constant {async_task_id = array<i32: 3>} 0 : i32
      %c198_i32 = arith.constant {async_task_id = array<i32: 3>} 198 : i32
      %c12_i32 = arith.constant {async_task_id = array<i32: 3>} 12 : i32
      %c96_i32 = arith.constant {async_task_id = array<i32: 3>} 96 : i32
      %c64_i32 = arith.constant {async_task_id = array<i32: 3>} 64 : i32
      %c256_i32 = arith.constant {async_task_id = array<i32: 3>} 256 : i32
      %c128_i32 = arith.constant {async_task_id = array<i32: 3>} 128 : i32
      %true_4 = arith.constant {async_task_id = array<i32: 3>} true
      %c8_i32 = arith.constant {async_task_id = array<i32: 3>} 8 : i32
      %c1_i32_5 = arith.constant {async_task_id = array<i32: 3>} 1 : i32
      %c768_i32 = arith.constant {async_task_id = array<i32: 3>} 768 : i32
      %c25344_i32 = arith.constant {async_task_id = array<i32: 3>} 25344 : i32
      %c3072_i32 = arith.constant {async_task_id = array<i32: 3>} 3072 : i32
      %c1_i64_6 = arith.constant {async_task_id = array<i32: 3>} 1 : i64
      %c2_i32_7 = arith.constant {async_task_id = array<i32: 3>} 2 : i32
      %91 = ttg.global_scratch_alloc {alignment = 128 : i32, nbytes = 128 : i32} : !tt.ptr<i8>
      ttng.tensormap_create %91, %arg16, [%c64_i32], [%c3072_i32], [], [%c1_i32_5] {elem_type = 10 : i32, fill_mode = 0 : i32, interleave_layout = 0 : i32, swizzle_mode = 0 : i32, ttng.defer_release} : (!tt.ptr<i8>, !tt.ptr<bf16>, i32, i32, i32) -> ()
      %92 = ttg.global_scratch_alloc {alignment = 128 : i32, nbytes = 128 : i32} : !tt.ptr<i8>
      ttng.tensormap_create %92, %arg17, [%c64_i32, %c128_i32], [%c768_i32, %c25344_i32], [%c1536_i64], [%c1_i32_5, %c1_i32_5] {elem_type = 10 : i32, fill_mode = 0 : i32, interleave_layout = 0 : i32, swizzle_mode = 3 : i32, ttng.defer_release} : (!tt.ptr<i8>, !tt.ptr<bf16>, i32, i32, i32, i32, i64, i32, i32) -> ()
      %93 = ttg.global_scratch_alloc {alignment = 128 : i32, nbytes = 128 : i32} : !tt.ptr<i8>
      ttng.tensormap_create %93, %arg18, [%c64_i32, %c128_i32], [%c768_i32, %c3072_i32], [%c1536_i64], [%c1_i32_5, %c1_i32_5] {elem_type = 10 : i32, fill_mode = 0 : i32, interleave_layout = 0 : i32, swizzle_mode = 3 : i32, ttng.batched_release} : (!tt.ptr<i8>, !tt.ptr<bf16>, i32, i32, i32, i32, i64, i32, i32) -> ()
      ttng.tensormap_fenceproxy_acquire %91 : !tt.ptr<i8>
      %94 = ttng.reinterpret_tensor_descriptor %91 : !tt.ptr<i8> to !tt.tensordesc<64xbf16, #shared2>
      ttng.tensormap_fenceproxy_acquire %92 : !tt.ptr<i8>
      %95 = ttng.reinterpret_tensor_descriptor %92 : !tt.ptr<i8> to !tt.tensordesc<128x64xbf16, #shared1>
      ttng.tensormap_fenceproxy_acquire %93 : !tt.ptr<i8>
      %96 = ttng.reinterpret_tensor_descriptor %93 : !tt.ptr<i8> to !tt.tensordesc<128x64xbf16, #shared1>
      %97 = tt.get_program_id x {async_task_id = array<i32: 3>} : i32
      %98 = nvg.cluster_id {async_task_id = array<i32: 3>}
      %99 = arith.remsi %98, %c2_i32_7 {async_task_id = array<i32: 3>} : i32
      %100 = arith.muli %99, %c128_i32 {async_task_id = array<i32: 3>} : i32
      %101:4 = scf.while (%arg46 = %true_4, %arg47 = %97, %arg48 = %c0_i64_1, %arg49 = %c0_i64_1, %arg50 = %c0_i32_3) : (i1, i32, i64, i64, i32) -> (i32, i64, i64, i32) {
        scf.condition(%arg46) {async_task_id = array<i32: 3>} %arg47, %arg48, %arg49, %arg50 : i32, i64, i64, i32
      } do {
      ^bb0(%arg46: i32, %arg47: i64, %arg48: i64, %arg49: i32):
        %102 = nvg.cluster_id
        %103 = arith.cmpi eq, %102, %c0_i32_3 : i32
        %104 = arith.xori %arg49, %c1_i32_5 : i32
        ttng.wait_barrier %arg44, %104, %103 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.barrier_expect %arg43, 16, %true_4 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.clc_try_cancel %arg42, %arg43 : !ttg.memdesc<2xi64, #shared, #smem, mutable>, !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %105 = arith.divsi %arg46, %c96_i32 {async_task_id = array<i32: 3>} : i32
        %106 = arith.muli %105, %c8_i32 {async_task_id = array<i32: 3>} : i32
        %107 = arith.subi %c198_i32, %106 {async_task_id = array<i32: 3>} : i32
        %108 = arith.minsi %107, %c8_i32 {async_task_id = array<i32: 3>} : i32
        %109 = arith.remsi %arg46, %108 {async_task_id = array<i32: 3>} : i32
        %110 = arith.addi %106, %109 {async_task_id = array<i32: 3>} : i32
        %111 = arith.remsi %arg46, %c96_i32 {async_task_id = array<i32: 3>} : i32
        %112 = arith.divsi %111, %108 {async_task_id = array<i32: 3>} : i32
        %113 = arith.muli %110, %c128_i32 {async_task_id = array<i32: 3>} : i32
        %114 = arith.muli %112, %c256_i32 {async_task_id = array<i32: 3>} : i32
        %115 = arith.addi %114, %100 {async_task_id = array<i32: 3>} : i32
        %116 = scf.for %arg50 = %c0_i32_3 to %c12_i32 step %c1_i32_5 iter_args(%arg51 = %arg48) -> (i64)  : i32 {
          %163 = arith.muli %arg50, %c64_i32 {async_task_id = array<i32: 3>} : i32
          %164 = arith.divui %arg51, %c5_i64 {async_task_id = array<i32: 3>} : i64
          %165 = arith.muli %164, %c5_i64 {async_task_id = array<i32: 3>} : i64
          %166 = arith.subi %arg51, %165 {async_task_id = array<i32: 3>} : i64
          %167 = arith.trunci %166 {async_task_id = array<i32: 3>} : i64 to i32
          %168 = arith.andi %164, %c1_i64_6 {async_task_id = array<i32: 3>} : i64
          %169 = arith.trunci %168 {async_task_id = array<i32: 3>} : i64 to i1
          %170 = ttg.memdesc_index %arg9[%167] {async_task_id = array<i32: 3>} : !ttg.memdesc<5x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
          %171 = arith.xori %169, %true_4 {async_task_id = array<i32: 3>} : i1
          %172 = arith.extui %171 {async_task_id = array<i32: 3>} : i1 to i32
          ttng.wait_barrier %170, %172 {async_task_id = array<i32: 3>, constraints = {WSBarrier = {channelGraph = array<i32: 0, 1, 2>, direction = "backward", dstTask = 1 : i32, guardedBufferIds = array<i32: 4>, maxRegionId = 2 : i32, minRegionId = 2 : i32, parentId = 2 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
          %173 = ttg.memdesc_index %arg10[%167] {async_task_id = array<i32: 3>} : !ttg.memdesc<5x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
          %174 = arith.andi %98, %c-2_i32 {async_task_id = array<i32: 3>} : i32
          %175 = ttng.map_to_remote_buffer %173, %174 {async_task_id = array<i32: 3>} : !ttg.memdesc<1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #ttng.shared_cluster_memory, mutable>
          %176 = arith.remui %98, %c2_i32_7 {async_task_id = array<i32: 3>} : i32
          %177 = arith.cmpi eq, %176, %c0_i32_3 {async_task_id = array<i32: 3>} : i32
          ttng.barrier_expect %173, 32768 {async_task_id = array<i32: 3>}, %177 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
          %178 = ttg.memdesc_index %arg8[%167] {async_task_id = array<i32: 3>} : !ttg.memdesc<5x128x64xbf16, #shared1, #smem, mutable> -> !ttg.memdesc<128x64xbf16, #shared1, #smem, mutable>
          ttng.async_tma_copy_global_to_local %95[%113, %163] %178, %175, %true_4 {async_task_id = array<i32: 3>, two_cta = true} : !tt.tensordesc<128x64xbf16, #shared1>, !ttg.memdesc<1xi64, #shared, #ttng.shared_cluster_memory, mutable> -> !ttg.memdesc<128x64xbf16, #shared1, #smem, mutable>
          %179 = ttg.memdesc_index %arg11[%167] {async_task_id = array<i32: 3>} : !ttg.memdesc<5x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
          ttng.wait_barrier %179, %172 {async_task_id = array<i32: 3>, constraints = {WSBarrier = {channelGraph = array<i32: 0, 1, 2>, direction = "backward", dstTask = 1 : i32, guardedBufferIds = array<i32: 5>, maxRegionId = 2 : i32, minRegionId = 2 : i32, parentId = 2 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
          %180 = ttg.memdesc_index %arg6[%167] {async_task_id = array<i32: 3>} : !ttg.memdesc<5x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
          %181 = ttng.map_to_remote_buffer %180, %174 {async_task_id = array<i32: 3>} : !ttg.memdesc<1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #ttng.shared_cluster_memory, mutable>
          ttng.barrier_expect %180, 32768 {async_task_id = array<i32: 3>}, %177 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
          %182 = ttg.memdesc_index %arg5[%167] {async_task_id = array<i32: 3>} : !ttg.memdesc<5x128x64xbf16, #shared1, #smem, mutable> -> !ttg.memdesc<128x64xbf16, #shared1, #smem, mutable>
          ttng.async_tma_copy_global_to_local %96[%115, %163] %182, %181, %true_4 {async_task_id = array<i32: 3>, two_cta = true} : !tt.tensordesc<128x64xbf16, #shared1>, !ttg.memdesc<1xi64, #shared, #ttng.shared_cluster_memory, mutable> -> !ttg.memdesc<128x64xbf16, #shared1, #smem, mutable>
          %183 = arith.addi %arg51, %c1_i64_6 {async_task_id = array<i32: 3>} : i64
          scf.yield {async_task_id = array<i32: 3>} %183 : i64
        } {async_task_id = array<i32: 3>, tt.warp_specialize}
        %117 = arith.andi %arg47, %c1_i64_6 {async_task_id = array<i32: 3>} : i64
        %118 = arith.trunci %117 {async_task_id = array<i32: 3>} : i64 to i1
        %119 = ttg.memdesc_index %arg36[%c0_i32_3] {async_task_id = array<i32: 3>} : !ttg.memdesc<1x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %120 = arith.xori %118, %true_4 : i1
        %121 = arith.extui %120 : i1 to i32
        ttng.wait_barrier %119, %121 {async_task_id = array<i32: 3>, constraints = {WSBarrier = {channelGraph = array<i32: 0, 1, 2>, dstTask = 0 : i32, guardedBufferIds = array<i32: 6>, maxRegionId = 6 : i32, minRegionId = 6 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %122 = ttg.memdesc_index %arg19[%c0_i32_3] {async_task_id = array<i32: 3>} : !ttg.memdesc<1x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.barrier_expect %122, 128 {async_task_id = array<i32: 3>}, %true_4 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %123 = ttg.memdesc_index %arg20[%c0_i32_3] {async_task_id = array<i32: 3>} : !ttg.memdesc<1x64xbf16, #shared2, #smem, mutable> -> !ttg.memdesc<64xbf16, #shared2, #smem, mutable>
        ttng.async_tma_copy_global_to_local %94[%114] %123, %122, %true_4 {async_task_id = array<i32: 3>} : !tt.tensordesc<64xbf16, #shared2>, !ttg.memdesc<1xi64, #shared, #smem, mutable> -> !ttg.memdesc<64xbf16, #shared2, #smem, mutable>
        %124 = arith.addi %114, %c64_i32 {async_task_id = array<i32: 3>} : i32
        %125 = ttg.memdesc_index %arg37[%c0_i32_3] {async_task_id = array<i32: 3>} : !ttg.memdesc<1x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.wait_barrier %125, %121 {async_task_id = array<i32: 3>, constraints = {WSBarrier = {channelGraph = array<i32: 0, 1, 2>, dstTask = 0 : i32, guardedBufferIds = array<i32: 7>, maxRegionId = 6 : i32, minRegionId = 6 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %126 = ttg.memdesc_index %arg21[%c0_i32_3] {async_task_id = array<i32: 3>} : !ttg.memdesc<1x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.barrier_expect %126, 128 {async_task_id = array<i32: 3>}, %true_4 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %127 = ttg.memdesc_index %arg22[%c0_i32_3] {async_task_id = array<i32: 3>} : !ttg.memdesc<1x64xbf16, #shared2, #smem, mutable> -> !ttg.memdesc<64xbf16, #shared2, #smem, mutable>
        ttng.async_tma_copy_global_to_local %94[%124] %127, %126, %true_4 {async_task_id = array<i32: 3>} : !tt.tensordesc<64xbf16, #shared2>, !ttg.memdesc<1xi64, #shared, #smem, mutable> -> !ttg.memdesc<64xbf16, #shared2, #smem, mutable>
        %128 = arith.addi %114, %c128_i32 {async_task_id = array<i32: 3>} : i32
        %129 = ttg.memdesc_index %arg38[%c0_i32_3] {async_task_id = array<i32: 3>} : !ttg.memdesc<1x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.wait_barrier %129, %121 {async_task_id = array<i32: 3>, constraints = {WSBarrier = {channelGraph = array<i32: 0, 1, 2>, dstTask = 0 : i32, guardedBufferIds = array<i32: 8>, maxRegionId = 6 : i32, minRegionId = 6 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %130 = ttg.memdesc_index %arg23[%c0_i32_3] {async_task_id = array<i32: 3>} : !ttg.memdesc<1x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.barrier_expect %130, 128 {async_task_id = array<i32: 3>}, %true_4 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %131 = ttg.memdesc_index %arg24[%c0_i32_3] {async_task_id = array<i32: 3>} : !ttg.memdesc<1x64xbf16, #shared2, #smem, mutable> -> !ttg.memdesc<64xbf16, #shared2, #smem, mutable>
        ttng.async_tma_copy_global_to_local %94[%128] %131, %130, %true_4 {async_task_id = array<i32: 3>} : !tt.tensordesc<64xbf16, #shared2>, !ttg.memdesc<1xi64, #shared, #smem, mutable> -> !ttg.memdesc<64xbf16, #shared2, #smem, mutable>
        %132 = arith.addi %114, %c192_i32 {async_task_id = array<i32: 3>} : i32
        %133 = ttg.memdesc_index %arg39[%c0_i32_3] {async_task_id = array<i32: 3>} : !ttg.memdesc<1x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.wait_barrier %133, %121 {async_task_id = array<i32: 3>, constraints = {WSBarrier = {channelGraph = array<i32: 0, 1, 2>, dstTask = 0 : i32, guardedBufferIds = array<i32: 9>, maxRegionId = 6 : i32, minRegionId = 6 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %134 = ttg.memdesc_index %arg25[%c0_i32_3] {async_task_id = array<i32: 3>} : !ttg.memdesc<1x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.barrier_expect %134, 128 {async_task_id = array<i32: 3>}, %true_4 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %135 = ttg.memdesc_index %arg26[%c0_i32_3] {async_task_id = array<i32: 3>} : !ttg.memdesc<1x64xbf16, #shared2, #smem, mutable> -> !ttg.memdesc<64xbf16, #shared2, #smem, mutable>
        ttng.async_tma_copy_global_to_local %94[%132] %135, %134, %true_4 {async_task_id = array<i32: 3>} : !tt.tensordesc<64xbf16, #shared2>, !ttg.memdesc<1xi64, #shared, #smem, mutable> -> !ttg.memdesc<64xbf16, #shared2, #smem, mutable>
        ttng.wait_barrier %arg43, %arg49 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %136 = ttng.clc_load_result %arg42 : !ttg.memdesc<2xi64, #shared, #smem, mutable> -> i128
        %137 = ttng.clc_is_canceled %136 : i128 -> i1
        %138 = ttng.clc_get_program_id %136, x : i128 -> i32
        ttng.fence_async_shared {bCluster = false}
        %139 = ttng.map_to_remote_buffer %arg44, %c0_i32_3 : !ttg.memdesc<1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #ttng.shared_cluster_memory, mutable>
        ttng.arrive_barrier %139, 1, %137 : !ttg.memdesc<1xi64, #shared, #ttng.shared_cluster_memory, mutable>
        %140 = arith.extui %137 {async_task_id = array<i32: 3>} : i1 to i64
        %141 = arith.shli %140, %c63_i64_2 {async_task_id = array<i32: 3>} : i64
        %142 = arith.extui %138 {async_task_id = array<i32: 3>} : i32 to i64
        %143 = arith.ori %141, %142 {async_task_id = array<i32: 3>} : i64
        %144 = tt.splat %143 {async_task_id = array<i32: 3>} : i64 -> tensor<1xi64, #blocked3>
        %145 = arith.divui %arg47, %c4_i64_0 {async_task_id = array<i32: 3>} : i64
        %146 = arith.muli %145, %c4_i64_0 {async_task_id = array<i32: 3>} : i64
        %147 = arith.subi %arg47, %146 {async_task_id = array<i32: 3>} : i64
        %148 = arith.trunci %147 {async_task_id = array<i32: 3>} : i64 to i32
        %149 = ttg.memdesc_index %arg13[%148] {async_task_id = array<i32: 3>} : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %150 = arith.andi %145, %c1_i64_6 {async_task_id = array<i32: 3>} : i64
        %151 = arith.trunci %150 {async_task_id = array<i32: 3>} : i64 to i1
        %152 = ttg.memdesc_index %arg41[%148] {async_task_id = array<i32: 3>} : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %153 = arith.xori %151, %true_4 : i1
        %154 = arith.extui %153 : i1 to i32
        ttng.wait_barrier %152, %154 {async_task_id = array<i32: 3>, constraints = {WSBarrier = {channelGraph = array<i32: 0, 1, 2>, dstTask = 0 : i32, guardedBufferIds = array<i32: 10>, maxRegionId = 6 : i32, minRegionId = 6 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttg.local_store %144, %149 {async_task_id = array<i32: 3>} : tensor<1xi64, #blocked3> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %155 = ttg.memdesc_index %arg40[%148] {async_task_id = array<i32: 3>} : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.arrive_barrier %155, 1 {async_task_id = array<i32: 3>, constraints = {WSBarrier = {channelGraph = array<i32: 0, 1, 2>, dstTask = 0 : i32, guardedBufferIds = array<i32: 10>, maxRegionId = 3 : i32, minRegionId = 3 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %156 = ttg.local_load %149 {async_task_id = array<i32: 3>} : !ttg.memdesc<1xi64, #shared, #smem, mutable> -> tensor<1xi64, #blocked3>
        %157 = tt.unsplat %156 {async_task_id = array<i32: 3>} : tensor<1xi64, #blocked3>
        %158 = arith.shrui %157, %c63_i64_2 {async_task_id = array<i32: 3>} : i64
        %159 = arith.trunci %158 {async_task_id = array<i32: 3>} : i64 to i1
        %160 = arith.andi %157, %c2147483647_i64 {async_task_id = array<i32: 3>} : i64
        %161 = arith.trunci %160 {async_task_id = array<i32: 3>} : i64 to i32
        %162 = arith.addi %arg47, %c1_i64_6 {async_task_id = array<i32: 3>} : i64
        scf.yield {async_task_id = array<i32: 3>} %159, %161, %162, %116, %104 : i1, i32, i64, i64, i32
      } attributes {async_task_id = array<i32: 3>, tt.data_partition_factor = 1 : i32, tt.separate_epilogue_store = true, tt.smem_operand_ring_first = true, tt.tile_prefetch_depth = 4 : i32, tt.warp_specialize, ttg.clc_persistent, ttg.partition.stages = [0 : i32, 1 : i32, 0 : i32, 0 : i32], ttg.partition.types = ["epilogue", "gemm", "epilogue_store", "load"], ttg.warp_specialize.tag = 0 : i32}
      ttg.warp_return
    } : (!ttg.memdesc<5x128x64xbf16, #shared1, #smem, mutable>, !ttg.memdesc<5x1xi64, #shared, #smem, mutable>, !ttg.memdesc<2x128x256xf32, #tmem, #ttng.tensor_memory, mutable>, !ttg.memdesc<5x128x64xbf16, #shared1, #smem, mutable>, !ttg.memdesc<5x1xi64, #shared, #smem, mutable>, !ttg.memdesc<5x1xi64, #shared, #smem, mutable>, !ttg.memdesc<5x1xi64, #shared, #smem, mutable>, !ttg.memdesc<2x1xi64, #shared, #smem, mutable>, !ttg.memdesc<4x1xi64, #shared, #smem, mutable>, !tt.ptr<bf16>, !ttg.memdesc<1x128x64xbf16, #shared1, #smem, mutable>, !tt.ptr<bf16>, !tt.ptr<bf16>, !tt.ptr<bf16>, !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, !ttg.memdesc<1x64xbf16, #shared2, #smem, mutable>, !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, !ttg.memdesc<1x64xbf16, #shared2, #smem, mutable>, !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, !ttg.memdesc<1x64xbf16, #shared2, #smem, mutable>, !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, !ttg.memdesc<1x64xbf16, #shared2, #smem, mutable>, !ttg.memdesc<2x1xi64, #shared, #smem, mutable>, !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, !ttg.memdesc<4x1xi64, #shared, #smem, mutable>, !ttg.memdesc<4x1xi64, #shared, #smem, mutable>, !ttg.memdesc<2xi64, #shared, #smem, mutable>, !ttg.memdesc<1xi64, #shared, #smem, mutable>, !ttg.memdesc<1xi64, #shared, #smem, mutable>, !ttg.memdesc<5x1xi64, #shared, #smem, mutable>) -> ()
    ttng.inval_barrier %86 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %87 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %88 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %89 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %90 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttg.local_dealloc %85 : !ttg.memdesc<5x1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %84 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttg.local_dealloc %83 : !ttg.memdesc<1x1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %82 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttg.local_dealloc %81 : !ttg.memdesc<1x1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %15 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %16 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %17 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %18 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %19 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %21 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %22 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %23 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %24 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %25 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %27 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %28 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %29 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %30 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %31 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %9 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %10 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %11 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %12 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %13 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %33 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %34 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %7 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %5 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %3 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %36 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %37 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %40 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %41 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %44 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %45 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %48 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %49 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %52 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %53 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %55 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %57 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %59 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %61 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %64 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %66 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %68 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %70 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %65 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %67 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %69 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %71 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    tt.return
  }
}
