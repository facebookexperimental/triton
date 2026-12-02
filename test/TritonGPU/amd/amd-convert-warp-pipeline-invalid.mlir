// RUN: triton-opt %s -split-input-file -convert-warp-pipeline="gfx-arch=gfx950" -verify-diagnostics

// validatePipelinedForBody runs upfront, before any IR mutation, so a
// malformed `pipelined_for` body fails the pass with no partial conversion.

// ==== Non-warp-pipeline scf.execute_region inside a pipelined_for body ====

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, ttg.target = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  tt.func @bad_unmarked_execute_region(%n: index, %ptr: !tt.ptr<f32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %v0 = arith.constant 0.0 : f32
    %v1 = arith.constant 1.0 : f32

    scf.for %i = %c0 to %n step %c1 {
      scf.execute_region {
        tt.store %ptr, %v0 : !tt.ptr<f32>
        scf.yield
      } {triton.warp_pipeline.stage = "stage0"}

      // expected-error @+1 {{non-warp-pipeline scf.execute_region inside pipelined_for body}}
      scf.execute_region {
        tt.store %ptr, %v1 : !tt.ptr<f32>
        scf.yield
      }

      scf.yield
    } {triton.warp_pipeline.pipelined_for}

    tt.return
  }
}

// -----

// ==== Multiple pre-existing barriers between two stages ====

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, ttg.target = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  tt.func @bad_double_barrier_between_stages(%n: index, %ptr: !tt.ptr<f32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %v0 = arith.constant 0.0 : f32
    %v1 = arith.constant 1.0 : f32

    scf.for %i = %c0 to %n step %c1 {
      scf.execute_region {
        tt.store %ptr, %v0 : !tt.ptr<f32>
        scf.yield
      } {triton.warp_pipeline.stage = "stage0"}

      amdg.async_wait {num_inst = 0 : i32}
      // expected-error @+1 {{multiple pre-existing barriers between pipeline stages}}
      amdg.async_wait {num_inst = 0 : i32}

      scf.execute_region {
        tt.store %ptr, %v1 : !tt.ptr<f32>
        scf.yield
      } {triton.warp_pipeline.stage = "stage1"}

      scf.yield
    } {triton.warp_pipeline.pipelined_for}

    tt.return
  }
}

// -----

// ==== Both top-of-loop and bottom-of-loop pre-existing barriers ====

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, ttg.target = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  tt.func @bad_top_and_bottom_barriers(%n: index, %ptr: !tt.ptr<f32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %v0 = arith.constant 0.0 : f32
    %v1 = arith.constant 1.0 : f32

    // expected-error @+1 {{both top-of-loop and bottom-of-loop pre-existing barriers}}
    scf.for %i = %c0 to %n step %c1 {
      amdg.async_wait {num_inst = 0 : i32}

      scf.execute_region {
        tt.store %ptr, %v0 : !tt.ptr<f32>
        scf.yield
      } {triton.warp_pipeline.stage = "stage0"}

      scf.execute_region {
        tt.store %ptr, %v1 : !tt.ptr<f32>
        scf.yield
      } {triton.warp_pipeline.stage = "stage1"}

      amdg.async_wait {num_inst = 0 : i32}

      scf.yield
    } {triton.warp_pipeline.pipelined_for}

    tt.return
  }
}

// -----

// ==== Unexpected op inside a pipelined_for body ====
//
// Anything that is not a warp-pipeline stage, an ignorable barrier/wait,
// or scf.yield must be rejected upfront.

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, ttg.target = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  tt.func @bad_unexpected_op_in_body(%n: index, %ptr: !tt.ptr<f32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %v0 = arith.constant 0.0 : f32
    %v1 = arith.constant 1.0 : f32

    scf.for %i = %c0 to %n step %c1 {
      scf.execute_region {
        tt.store %ptr, %v0 : !tt.ptr<f32>
        scf.yield
      } {triton.warp_pipeline.stage = "stage0"}

      // expected-error @+1 {{unexpected op inside pipelined_for body}}
      %x = arith.addi %i, %c1 : index

      scf.execute_region {
        tt.store %ptr, %v1 : !tt.ptr<f32>
        scf.yield
      } {triton.warp_pipeline.stage = "stage1"}

      scf.yield
    } {triton.warp_pipeline.pipelined_for}

    tt.return
  }
}

// -----

// ==== Layout conversion through shared memory inside a stage ====

// Layout propagation can leave a conversion through shared memory in a stage
// (dots sharing an operand with different MMA layouts). Its scratch barrier
// cannot pair across the pipelined wave groups.
#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [64], warpsPerCTA = [8], order = [0]}>
#other = #ttg.blocked<{sizePerThread = [2], threadsPerWarp = [64], warpsPerCTA = [8], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, ttg.target = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  tt.func @bad_shared_memory_conversion_in_stage(%n: index, %input: tensor<1024xf32, #blocked>, %ptr: !tt.ptr<f32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %v0 = arith.constant 0.0 : f32

    scf.for %i = %c0 to %n step %c1 {
      scf.execute_region {
        // expected-error @+1 {{layout conversion through shared memory that moves elements between warp-pipeline groups cannot appear inside a warp-pipeline stage}}
        %converted = ttg.convert_layout %input : tensor<1024xf32, #blocked> -> tensor<1024xf32, #other>
        scf.yield
      } {triton.warp_pipeline.stage = "stage0"}

      scf.execute_region {
        tt.store %ptr, %v0 : !tt.ptr<f32>
        scf.yield
      } {triton.warp_pipeline.stage = "stage1"}

      scf.yield
    } {triton.warp_pipeline.pipelined_for}

    tt.return
  }
}

// -----

// ==== Layout conversion through shared memory inside a flat stage ====

// Flat (unrolled) pipelines get the same check as pipelined loops.
#flat_src = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [64], warpsPerCTA = [8], order = [0]}>
#flat_dst = #ttg.blocked<{sizePerThread = [2], threadsPerWarp = [64], warpsPerCTA = [8], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, ttg.target = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  tt.func @bad_shared_memory_conversion_in_flat_stage(%input: tensor<1024xf32, #flat_src>, %ptrs: tensor<1024x!tt.ptr<f32>, #flat_dst>, %ptr: !tt.ptr<f32>) {
    %v0 = arith.constant 0.0 : f32

    scf.execute_region no_inline {
      // expected-error @+1 {{layout conversion through shared memory that moves elements between warp-pipeline groups cannot appear inside a warp-pipeline stage}}
      %converted = ttg.convert_layout %input : tensor<1024xf32, #flat_src> -> tensor<1024xf32, #flat_dst>
      tt.store %ptrs, %converted : tensor<1024x!tt.ptr<f32>, #flat_dst>
      scf.yield
    } {triton.warp_pipeline.stage = "stage0_epi"}

    scf.execute_region no_inline {
      tt.store %ptr, %v0 : !tt.ptr<f32>
      scf.yield
    } {triton.warp_pipeline.stage = "stage1_epi"}

    tt.return
  }
}

// -----

// ==== Cross-warp reduce inside a stage ====

// Any op with scratch shared memory has the same CTA barrier as a conversion.
#red = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [64], warpsPerCTA = [8], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, ttg.target = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  tt.func @bad_cross_warp_reduce_in_stage(%n: index, %input: tensor<1024xf32, #red>, %ptr: !tt.ptr<f32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %v0 = arith.constant 0.0 : f32

    scf.for %i = %c0 to %n step %c1 {
      scf.execute_region {
        // expected-error @+1 {{'tt.reduce' needs scratch shared memory and a CTA barrier, which cannot appear inside a warp-pipeline stage}}
        %sum = "tt.reduce"(%input) <{axis = 0 : i32}> ({
        ^bb0(%a: f32, %b: f32):
          %s = arith.addf %a, %b : f32
          tt.reduce.return %s : f32
        }) : (tensor<1024xf32, #red>) -> f32
        tt.store %ptr, %sum : !tt.ptr<f32>
        scf.yield
      } {triton.warp_pipeline.stage = "stage0"}

      scf.execute_region {
        tt.store %ptr, %v0 : !tt.ptr<f32>
        scf.yield
      } {triton.warp_pipeline.stage = "stage1"}

      scf.yield
    } {triton.warp_pipeline.pipelined_for}

    tt.return
  }
}

// -----

// ==== Cross-warp scan inside a stage ====

#scn = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [64], warpsPerCTA = [8], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, ttg.target = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  tt.func @bad_cross_warp_scan_in_stage(%n: index, %input: tensor<1024xf32, #scn>, %ptrs: tensor<1024x!tt.ptr<f32>, #scn>, %ptr: !tt.ptr<f32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %v0 = arith.constant 0.0 : f32

    scf.for %i = %c0 to %n step %c1 {
      scf.execute_region {
        // expected-error @+1 {{'tt.scan' needs scratch shared memory and a CTA barrier, which cannot appear inside a warp-pipeline stage}}
        %cum = "tt.scan"(%input) <{axis = 0 : i32, reverse = false}> ({
        ^bb0(%a: f32, %b: f32):
          %s = arith.addf %a, %b : f32
          tt.scan.return %s : f32
        }) : (tensor<1024xf32, #scn>) -> tensor<1024xf32, #scn>
        tt.store %ptrs, %cum : tensor<1024x!tt.ptr<f32>, #scn>
        scf.yield
      } {triton.warp_pipeline.stage = "stage0"}

      scf.execute_region {
        tt.store %ptr, %v0 : !tt.ptr<f32>
        scf.yield
      } {triton.warp_pipeline.stage = "stage1"}

      scf.yield
    } {triton.warp_pipeline.pipelined_for}

    tt.return
  }
}

// -----

// ==== Group-local conversions with different layouts sharing scratch ====

// Each conversion keeps its elements in their wave group, but the two groups
// run one stage apart, so the second conversion's scratch writes in one group
// overlap the first conversion's elements of the other group.
#gl_src = #ttg.linear<{register = [[512]], lane = [[1], [2], [4], [8], [16], [32]], warp = [[64], [128], [256]], block = []}>
#gl_dst1 = #ttg.linear<{register = [[512]], lane = [[1], [2], [4], [8], [16], [32]], warp = [[128], [64], [256]], block = []}>
#gl_dst2 = #ttg.linear<{register = [[512]], lane = [[64], [2], [4], [8], [16], [32]], warp = [[1], [128], [256]], block = []}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, ttg.target = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  tt.func @bad_group_local_conversions_sharing_scratch(%input: tensor<1024xf32, #gl_src>, %ptrs1: tensor<1024x!tt.ptr<f32>, #gl_dst1>, %ptrs2: tensor<1024x!tt.ptr<f32>, #gl_dst2>) {
    scf.execute_region no_inline {
      %c1 = ttg.convert_layout %input : tensor<1024xf32, #gl_src> -> tensor<1024xf32, #gl_dst1>
      tt.store %ptrs1, %c1 : tensor<1024x!tt.ptr<f32>, #gl_dst1>
      scf.yield
    } {triton.warp_pipeline.stage = "stage0_epi"}

    scf.execute_region no_inline {
      // expected-error @+1 {{layout conversions with different layouts in warp-pipeline stages share scratch shared memory}}
      %c2 = ttg.convert_layout %input : tensor<1024xf32, #gl_src> -> tensor<1024xf32, #gl_dst2>
      tt.store %ptrs2, %c2 : tensor<1024x!tt.ptr<f32>, #gl_dst2>
      scf.yield
    } {triton.warp_pipeline.stage = "stage1_epi"}

    tt.return
  }
}

// -----

// ==== GPU-scope barrier between the stages of a pipelined_for body ====
//
// The two warp groups reach a barrier between stages one stage apart, so a
// GPU-scope barrier there cannot order the memory operations of the whole CTA.

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, ttg.target = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  tt.func @bad_gpu_barrier_between_stages(%n: index, %ptr: !tt.ptr<f32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %v0 = arith.constant 0.0 : f32
    %v1 = arith.constant 1.0 : f32

    scf.for %i = %c0 to %n step %c1 {
      scf.execute_region {
        tt.store %ptr, %v0 : !tt.ptr<f32>
        scf.yield
      } {triton.warp_pipeline.stage = "stage0"}

      // expected-error @+1 {{gpu-scope barrier cannot appear between warp-pipeline stages}}
      ttg.barrier gpu all

      scf.execute_region {
        tt.store %ptr, %v1 : !tt.ptr<f32>
        scf.yield
      } {triton.warp_pipeline.stage = "stage1"}

      scf.yield
    } {triton.warp_pipeline.pipelined_for}

    tt.return
  }
}

// -----

// ==== GPU-scope barrier between the stages of a flat pipeline ====

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, ttg.target = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  tt.func @bad_gpu_barrier_between_flat_stages(%ptr: !tt.ptr<f32>, %flag: !tt.ptr<i32>) {
    %v0 = arith.constant 0.0 : f32
    %one = arith.constant 1 : i32

    scf.execute_region no_inline {
      tt.store %ptr, %v0 : !tt.ptr<f32>
      scf.yield
    } {triton.warp_pipeline.stage = "stage0"}

    // expected-error @+1 {{gpu-scope barrier cannot appear between warp-pipeline stages}}
    ttg.barrier gpu all

    scf.execute_region no_inline {
      tt.store %flag, %one : !tt.ptr<i32>
      scf.yield
    } {triton.warp_pipeline.stage = "stage1"}

    tt.return
  }
}
