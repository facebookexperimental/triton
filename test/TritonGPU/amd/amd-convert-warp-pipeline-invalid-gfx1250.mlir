// RUN: triton-opt %s -split-input-file -convert-warp-pipeline="gfx-arch=gfx1250" -verify-diagnostics

// ==== Layout conversion through shared memory inside a stage, wave32 ====

// On gfx1250 (wave32) a pipeline group is 4 x 32 threads, so 8 warps form two
// groups and the conversion's scratch barrier cannot pair across them.
#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [8], order = [0]}>
#other = #ttg.blocked<{sizePerThread = [2], threadsPerWarp = [32], warpsPerCTA = [8], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @bad_shared_memory_conversion_in_stage_wave32(%n: index, %input: tensor<512xf32, #blocked>, %ptrs: tensor<512x!tt.ptr<f32>, #other>, %ptr: !tt.ptr<f32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %v0 = arith.constant 0.0 : f32

    scf.for %i = %c0 to %n step %c1 {
      scf.execute_region {
        // expected-error @+1 {{layout conversion through shared memory that moves elements between warp-pipeline groups cannot appear inside a warp-pipeline stage}}
        %converted = ttg.convert_layout %input : tensor<512xf32, #blocked> -> tensor<512xf32, #other>
        tt.store %ptrs, %converted : tensor<512x!tt.ptr<f32>, #other>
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
