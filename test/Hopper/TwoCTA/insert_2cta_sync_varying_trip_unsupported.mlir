// RUN: triton-opt %s -split-input-file --nvgpu-insert-2cta-sync -verify-diagnostics

// Under warp specialization, a varying inner trip count outside the supported
// nest must be refused, not deadlock. Outside warp specialization the pass uses
// a cluster barrier instead (insert_2cta_sync_non_ws.mlir).

#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#shared1 = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = true, elementBitWidth = 16}>
#smem = #ttg.shared_memory
#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 128, colStride = 1>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32, "ttg.cluster-dim-x" = 2 : i32, "ttg.cluster-dim-y" = 1 : i32, "ttg.cluster-dim-z" = 1 : i32} {
  tt.func @varying_trip_count_two_level_nest(
      %a: !ttg.memdesc<128x64xf16, #shared, #smem>,
      %b: !ttg.memdesc<64x128xf16, #shared1, #smem>,
      %acc: !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>,
      %acc_tok: !ttg.async.token, %k_tiles: i32, %num_tiles: i32) {
    ttg.warp_specialize(%a, %b, %acc, %acc_tok, %k_tiles, %num_tiles)
    default {
      ttg.warp_yield
    }
    partition0(%part_a: !ttg.memdesc<128x64xf16, #shared, #smem>,
               %part_b: !ttg.memdesc<64x128xf16, #shared1, #smem>,
               %part_acc: !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>,
               %part_acc_tok: !ttg.async.token, %part_k_tiles: i32, %part_num_tiles: i32) num_warps(4) {
      %true = arith.constant true
      %c0_i32 = arith.constant 0 : i32
      %c1_i32 = arith.constant 1 : i32
      %c2_i32 = arith.constant 2 : i32
      scf.for %tile = %c0_i32 to %part_num_tiles step %c1_i32 : i32 {
        scf.for %sub = %c0_i32 to %c2_i32 step %c1_i32 : i32 {
          %k_lo = arith.addi %sub, %tile : i32
          scf.for %k = %k_lo to %part_k_tiles step %c1_i32 : i32 {
            // expected-error @below {{the cross-CTA barrier phase cannot be derived}}
            %tok = ttng.tc_gen5_mma %part_a, %part_b, %part_acc[%part_acc_tok], %true, %true {two_ctas} :
              !ttg.memdesc<128x64xf16, #shared, #smem>,
              !ttg.memdesc<64x128xf16, #shared1, #smem>,
              !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
          }
        }
      }
      ttg.warp_return
    } : (!ttg.memdesc<128x64xf16, #shared, #smem>,
         !ttg.memdesc<64x128xf16, #shared1, #smem>,
         !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>,
         !ttg.async.token, i32, i32) -> ()
    tt.return
  }
}

// -----

// The K loop's bound is computed in the tile loop, outside the constant middle
// loop, so the K trip count still changes from tile to tile: every loop folded
// into the stride must be checked, not just the nearest one.

#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#shared1 = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = true, elementBitWidth = 16}>
#smem = #ttg.shared_memory
#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 128, colStride = 1>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32, "ttg.cluster-dim-x" = 2 : i32, "ttg.cluster-dim-y" = 1 : i32, "ttg.cluster-dim-z" = 1 : i32} {
  tt.func @varying_trip_count_bound_in_outer_loop(
      %a: !ttg.memdesc<128x64xf16, #shared, #smem>,
      %b: !ttg.memdesc<64x128xf16, #shared1, #smem>,
      %acc: !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>,
      %acc_tok: !ttg.async.token, %k_tiles: i32, %num_tiles: i32) {
    ttg.warp_specialize(%a, %b, %acc, %acc_tok, %k_tiles, %num_tiles)
    default {
      ttg.warp_yield
    }
    partition0(%part_a: !ttg.memdesc<128x64xf16, #shared, #smem>,
               %part_b: !ttg.memdesc<64x128xf16, #shared1, #smem>,
               %part_acc: !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>,
               %part_acc_tok: !ttg.async.token, %part_k_tiles: i32, %part_num_tiles: i32) num_warps(4) {
      %true = arith.constant true
      %c0_i32 = arith.constant 0 : i32
      %c1_i32 = arith.constant 1 : i32
      %c2_i32 = arith.constant 2 : i32
      scf.for %tile = %c0_i32 to %part_num_tiles step %c1_i32 : i32 {
        %k_lo = arith.remui %tile, %c2_i32 : i32
        scf.for %sub = %c0_i32 to %c2_i32 step %c1_i32 : i32 {
          scf.for %k = %k_lo to %part_k_tiles step %c1_i32 : i32 {
            // expected-error @below {{the trip count of an enclosing loop changes between iterations of an outer loop}}
            %tok = ttng.tc_gen5_mma %part_a, %part_b, %part_acc[%part_acc_tok], %true, %true {two_ctas} :
              !ttg.memdesc<128x64xf16, #shared, #smem>,
              !ttg.memdesc<64x128xf16, #shared1, #smem>,
              !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
          }
        }
      }
      ttg.warp_return
    } : (!ttg.memdesc<128x64xf16, #shared, #smem>,
         !ttg.memdesc<64x128xf16, #shared1, #smem>,
         !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>,
         !ttg.async.token, i32, i32) -> ()
    tt.return
  }
}

// -----

// Same, with the varying loop in the middle of a four-loop nest.

#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#shared1 = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = true, elementBitWidth = 16}>
#smem = #ttg.shared_memory
#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 128, colStride = 1>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32, "ttg.cluster-dim-x" = 2 : i32, "ttg.cluster-dim-y" = 1 : i32, "ttg.cluster-dim-z" = 1 : i32} {
  tt.func @varying_trip_count_middle_loop(
      %a: !ttg.memdesc<128x64xf16, #shared, #smem>,
      %b: !ttg.memdesc<64x128xf16, #shared1, #smem>,
      %acc: !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>,
      %acc_tok: !ttg.async.token, %k_tiles: i32, %num_tiles: i32) {
    ttg.warp_specialize(%a, %b, %acc, %acc_tok, %k_tiles, %num_tiles)
    default {
      ttg.warp_yield
    }
    partition0(%part_a: !ttg.memdesc<128x64xf16, #shared, #smem>,
               %part_b: !ttg.memdesc<64x128xf16, #shared1, #smem>,
               %part_acc: !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>,
               %part_acc_tok: !ttg.async.token, %part_k_tiles: i32, %part_num_tiles: i32) num_warps(4) {
      %true = arith.constant true
      %c0_i32 = arith.constant 0 : i32
      %c1_i32 = arith.constant 1 : i32
      %c2_i32 = arith.constant 2 : i32
      scf.for %tile = %c0_i32 to %part_num_tiles step %c1_i32 : i32 {
        %lo = arith.remui %tile, %c2_i32 : i32
        scf.for %mid = %lo to %c2_i32 step %c1_i32 : i32 {
          scf.for %sub = %c0_i32 to %c2_i32 step %c1_i32 : i32 {
            scf.for %k = %c0_i32 to %part_k_tiles step %c1_i32 : i32 {
              // expected-error @below {{the trip count of an enclosing loop changes between iterations of an outer loop}}
              %tok = ttng.tc_gen5_mma %part_a, %part_b, %part_acc[%part_acc_tok], %true, %true {two_ctas} :
                !ttg.memdesc<128x64xf16, #shared, #smem>,
              !ttg.memdesc<64x128xf16, #shared1, #smem>,
              !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
            }
          }
        }
      }
      ttg.warp_return
    } : (!ttg.memdesc<128x64xf16, #shared, #smem>,
         !ttg.memdesc<64x128xf16, #shared1, #smem>,
         !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>,
         !ttg.async.token, i32, i32) -> ()
    tt.return
  }
}

// -----

// A warp_specialize inside a loop with a 2-CTA MMA directly in a partition (e.g.
// a peeled pipeline copy). The loop outside the warp_specialize is not the
// MMA's loop, and the isolated partition cannot use its iteration.

#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#shared1 = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = true, elementBitWidth = 16}>
#smem = #ttg.shared_memory
#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 128, colStride = 1>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32, "ttg.cluster-dim-x" = 2 : i32, "ttg.cluster-dim-y" = 1 : i32, "ttg.cluster-dim-z" = 1 : i32} {
  tt.func @ws_in_loop_mma_in_partition(%a: !ttg.memdesc<128x64xf16, #shared, #smem>,
      %b: !ttg.memdesc<64x128xf16, #shared1, #smem>,
      %acc: !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>,
      %acc_tok: !ttg.async.token, %num_tiles: i32) {
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    scf.for %tile = %c0_i32 to %num_tiles step %c1_i32 : i32 {
      ttg.warp_specialize(%a, %b, %acc, %acc_tok)
      default {
        ttg.warp_yield
      }
      partition0(%part_a: !ttg.memdesc<128x64xf16, #shared, #smem>,
               %part_b: !ttg.memdesc<64x128xf16, #shared1, #smem>,
               %part_acc: !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>,
               %part_acc_tok: !ttg.async.token) num_warps(4) {
        %true = arith.constant true
        // expected-error @below {{an MMA outside any loop of a warp_specialize nested in a loop}}
        %tok = ttng.tc_gen5_mma %part_a, %part_b, %part_acc[%part_acc_tok], %true, %true {two_ctas} :
          !ttg.memdesc<128x64xf16, #shared, #smem>,
              !ttg.memdesc<64x128xf16, #shared1, #smem>,
              !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
        ttg.warp_return
      } : (!ttg.memdesc<128x64xf16, #shared, #smem>,
         !ttg.memdesc<64x128xf16, #shared1, #smem>,
         !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>,
         !ttg.async.token) -> ()
    }
    tt.return
  }
}

// -----

// Same with the MMA in the default region, under a while loop that restarts
// every iteration of the outer loop.

#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#shared1 = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = true, elementBitWidth = 16}>
#smem = #ttg.shared_memory
#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 128, colStride = 1>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32, "ttg.cluster-dim-x" = 2 : i32, "ttg.cluster-dim-y" = 1 : i32, "ttg.cluster-dim-z" = 1 : i32} {
  tt.func @ws_in_loop_mma_in_default_while(%a: !ttg.memdesc<128x64xf16, #shared, #smem>,
      %b: !ttg.memdesc<64x128xf16, #shared1, #smem>,
      %acc: !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>,
      %acc_tok: !ttg.async.token, %num_tiles: i32, %n: i32) {
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %true = arith.constant true
    scf.for %tile = %c0_i32 to %num_tiles step %c1_i32 : i32 {
      ttg.warp_specialize(%a, %b, %acc, %acc_tok)
      default {
        %c0_i64 = arith.constant 0 : i64
        %c1_i64 = arith.constant 1 : i64
        %w:2 = scf.while (%i = %c0_i32, %cnt = %c0_i64) : (i32, i64) -> (i32, i64) {
          %go = arith.cmpi slt, %i, %n : i32
          scf.condition(%go) %i, %cnt : i32, i64
        } do {
        ^bb0(%i2: i32, %cnt2: i64):
          // expected-error @below {{an MMA outside any loop of a warp_specialize nested in a loop}}
          %tok = ttng.tc_gen5_mma %a, %b, %acc[%acc_tok], %true, %true {two_ctas} :
            !ttg.memdesc<128x64xf16, #shared, #smem>,
              !ttg.memdesc<64x128xf16, #shared1, #smem>,
              !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
          %inext = arith.addi %i2, %c1_i32 : i32
          %cnext = arith.addi %cnt2, %c1_i64 : i64
          scf.yield %inext, %cnext : i32, i64
        }
        ttg.warp_yield
      }
      partition0(%part_a: !ttg.memdesc<128x64xf16, #shared, #smem>,
               %part_b: !ttg.memdesc<64x128xf16, #shared1, #smem>,
               %part_acc: !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>,
               %part_acc_tok: !ttg.async.token) num_warps(4) {
        ttg.warp_return
      } : (!ttg.memdesc<128x64xf16, #shared, #smem>,
         !ttg.memdesc<64x128xf16, #shared1, #smem>,
         !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>,
         !ttg.async.token) -> ()
    }
    tt.return
  }
}
