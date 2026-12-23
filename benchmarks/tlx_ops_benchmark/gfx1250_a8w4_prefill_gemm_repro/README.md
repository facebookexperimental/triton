# gfx1250 A8W4 MoE prefill grouped GEMMs: TLX vs FlyDSL repro

The two grouped GEMMs of an A8W4 (MXFP8 activations, MXFP4 weights) MoE prefill on MI450 (gfx1250), outside the
MoE op: TLX's kernels (`tlx.ops`, the prefill path of `moe_mxfp4_a8w4`) against FlyDSL's (AMD AITER, the serving
baseline), on the same inputs. FlyDSL's kernel code is vendored in `flydsl_vendor/` (see `VENDORED.md`), so this
directory, a Triton build with TLX and the `flydsl` package are all it needs.

**The problem to look at:** with the same tile shape and tile order, TLX's FC1 is slower than FlyDSL's at
T = 16384 in every round here (+0.2..+1.3%), and by 1-3% inside the full MoE op. FC2 is at FlyDSL's speed or faster
from T = 8192. See "What we know" and "Questions" below.

## The GEMMs

One EP8 rank of a top-8-of-256 MoE: 32 local experts, H = I = 4096. M is the number of slots routed to this rank's
experts, rows grouped by expert (`routing.py`; the hot modes make the most-loaded rank local).

| GEMM | A | W (per expert) | epilogue | output |
|---|---|---|---|---|
| FC1 | fp8 E4M3 [M, 4096], E8M0 scale per 32 | mxfp4 [8192, 4096]: gate/up rows interleaved, 16x16-shuffled, n32k4 scales | SwiGLU (fp32), MXFP8 quantization, scale ceil_pow2(amax / 448) | fp8 [M, 4096] + E8M0 scales |
| FC2 | FC1's output | mxfp4 [4096, 4096], same layout | none | bf16 [M, 4096] |

| T | routing | M | rows per expert (min / median / max) |
|---|---|---|---|
| 1024 | uniform | 1051 | 20 / 33 / 42 |
| 1024 | zipf0.8-hot | 1751 | 7 / 22 / 571 |
| 1024 | zipf1.2-hot | 2243 | 1 / 13 / 934 |
| 4096 | uniform | 4094 | 98 / 128 / 149 |
| 4096 | zipf0.8-hot | 5435 | 36 / 86 / 926 |
| 4096 | zipf1.2-hot | 6111 | 8 / 47 / 1688 |
| 8192 | uniform | 8116 | 226 / 255 / 283 |
| 8192 | zipf0.8-hot | 12718 | 76 / 142 / 4526 |
| 8192 | zipf1.2-hot | 15668 | 27 / 72 / 7595 |
| 16384 | uniform | 16404 | 484 / 507 / 558 |
| 16384 | zipf0.8-hot | 21943 | 160 / 324 / 6167 |
| 16384 | zipf1.2-hot | 26001 | 53 / 180 / 11601 |

The kernels:

- **TLX** (`grouped_mxgemm_w4a4_small_kernel` in `third_party/tlx/ops/kernels/grouped_gemm_mxfp/gfx1250_small.py`,
  configs `_PREFILL_CFG` in `third_party/tlx/ops/kernels/moe_mxfp/gfx1250_w4a4.py`):
  - 128 x 256 tiles with a 256-wide K step run as two 128-wide K subtiles; 2 LDS buffers, 4 waves, two workgroups
    per CU (<= 512 VGPRs).
  - A, A scales, B and B scales each in their own TDM load; the weight ring padded 16 B per 1 KB.
  - The tile map (one entry per 128-row tile, expert order) is read by scalar loads; 16 consecutive M tiles of an
    expert run on each weight tile (DeepGEMM-style swizzle).
  - FC1 quantizes in registers and writes each fp8 tile with one TDM store from LDS; its scales are tile-blocked,
    [tile][I / 256][128 rows][8 B], so each FC2 K step reads one contiguous 1 KB row. FC2 writes each bf16 tile
    with one TDM store from LDS.
- **FlyDSL** (`flydsl_grouped_gemm_a8w4_masked`, serving's tile table):
  - T >= 8192: `a8w4_tdm_fp8_t128x256x256_w1x4_b2_K4096_e32_act1_q1r8_mg10_ts2` (FC1) and
    `a8w4_tdm_fp8_t128x256x256_w1x4_b2_K4096_e32_mg10_ts2` (FC2): the same tile shape and tile order.
  - T = 1024 / 4096: the t64x256x256 variants (2 / 3 buffers).

## Results

`./run.sh time` on one MI450 partition, 2026-12-16 (3 rounds; ratio = mean TLX / mean FlyDSL, range over rounds;
times in microseconds).

| T | routing | L2 | M | rounds | FC1 TLX / FLY | FC1 ratio (range) | FC2 TLX / FLY | FC2 ratio (range) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1024 | uniform | warm | 1051 | 3 | 89.6 / 84.2 | 1.064 (1.050-1.085) | 48.0 / 44.9 | 1.070 (1.048-1.102) |
| 1024 | zipf0.8-hot | warm | 1751 | 3 | 111.8 / 117.0 | 0.955 (0.920-1.004) | 64.7 / 61.9 | 1.045 (1.020-1.097) |
| 1024 | zipf1.2-hot | warm | 2243 | 3 | 127.3 / 138.8 | 0.918 (0.904-0.937) | 69.9 / 73.9 | 0.946 (0.917-0.974) |
| 4096 | uniform | warm | 4094 | 3 | 162.6 / 210.4 | 0.773 (0.751-0.795) | 84.3 / 106.0 | 0.795 (0.762-0.818) |
| 4096 | zipf0.8-hot | warm | 5435 | 3 | 208.1 / 270.0 | 0.771 (0.761-0.784) | 105.8 / 136.6 | 0.775 (0.766-0.785) |
| 4096 | zipf1.2-hot | warm | 6111 | 3 | 227.6 / 290.0 | 0.785 (0.781-0.787) | 118.6 / 146.3 | 0.811 (0.809-0.816) |
| 8192 | uniform | warm | 8116 | 3 | 290.8 / 301.8 | 0.964 (0.960-0.968) | 143.4 / 152.8 | 0.939 (0.935-0.945) |
| 8192 | uniform | flushed | 8116 | 3 | 280.7 / 289.0 | 0.971 (0.965-0.974) | 136.1 / 144.8 | 0.940 (0.935-0.942) |
| 8192 | zipf0.8-hot | warm | 12718 | 3 | 434.6 / 433.0 | 1.004 (1.000-1.006) | 212.4 / 218.2 | 0.973 (0.967-0.980) |
| 8192 | zipf0.8-hot | flushed | 12718 | 3 | 418.3 / 415.8 | 1.006 (1.003-1.008) | 203.3 / 208.1 | 0.977 (0.971-0.990) |
| 8192 | zipf1.2-hot | warm | 15668 | 3 | 531.0 / 530.3 | 1.001 (1.000-1.003) | 260.0 / 263.8 | 0.986 (0.979-0.991) |
| 16384 | uniform | warm | 16404 | 3 | 560.9 / 559.8 | 1.002 (1.000-1.004) | 274.6 / 278.7 | 0.985 (0.979-0.995) |
| 16384 | uniform | flushed | 16404 | 3 | 541.3 / 534.4 | 1.013 (1.004-1.019) | 271.5 / 278.1 | 0.976 (0.968-0.987) |
| 16384 | zipf0.8-hot | warm | 21943 | 3 | 737.0 / 730.0 | 1.010 (1.006-1.012) | 363.9 / 366.0 | 0.994 (0.992-0.996) |
| 16384 | zipf0.8-hot | flushed | 21943 | 3 | 717.1 / 712.0 | 1.007 (1.006-1.008) | 350.6 / 354.6 | 0.989 (0.985-0.992) |
| 16384 | zipf1.2-hot | warm | 26001 | 3 | 854.7 / 844.6 | 1.012 (1.008-1.014) | 420.9 / 422.3 | 0.997 (0.994-0.999) |

- FC2: TLX at FlyDSL's speed or faster from T = 8192 (-6..-0.3%).
- FC1: from T = 8192, -3.6..+1.3% vs FlyDSL; at T = 16384 slower in every round (+0.2..+1.3%). Inside the full
  MoE op (same kernels, same GPU, 2 rounds) the FC1 gap was larger: +0.9% / +1.2% / +2.7% at 8192 uniform / 8192
  zipf0.8-hot / 16384 uniform, while the full op is 4-22% faster than FlyDSL's end to end (routing, quantization and
  finalize).
- T = 4096: TLX 19-23% faster (FlyDSL runs its 64-row tile there). T = 1024 uniform (~33 rows per expert): TLX 6-7%
  slower on both GEMMs.

## How to reproduce

Hardware: one MI450 (gfx1250) GPU. We ran on one partition of a DPX-partitioned card (96 CUs, 3 XCCs, 4 MB L2
each).

1. **TLX environment.** Build this Triton fork (https://github.com/facebookexperimental/triton) at a commit that
   contains this directory: from the repository root, `pip install -e . --no-build-isolation` (or
   `make dev-install-llvm`), into a Python with a ROCm build of PyTorch. We used ROCm 10.0, torch
   2.11.0+rocm10.0.0 and Python 3.12. Check: `python -c "import triton.tlx.ops.kernels.grouped_gemm_mxfp.gfx1250_small"`.
2. **FlyDSL environment.** A Python with a ROCm build of PyTorch and `flydsl` 0.5.0 (https://github.com/ROCm/FlyDSL).
   No AITER install is needed (and none is used: `bench_fly.py` asserts that `aiter` resolves to `flydsl_vendor/`).
   We used torch 2.15.0+rocm10.0 with ROCm 10.3, flydsl 0.5.0 and Python 3.12. One environment with both Triton and
   flydsl should also work (the vendored code does not import Triton); we ran two.
3. **Run** from this directory, with one GPU visible (`HIP_VISIBLE_DEVICES`):

   ```
   TLX_PY=/path/to/tlx/python FLY_PY=/path/to/flydsl/python ./run.sh
   ```

   `run.sh` runs three stages and stops at the first failure; pass stage names to run some (`./run.sh time`):
   - `smoke`: each side once per shape, one shape per process, with 2 MiB guard bands around every buffer.
     Expect `"finite": true, "guard_bad": []` on every line.
   - `parity`: both sides at 1024 uniform, 8192 zipf0.8-hot, 16384 uniform; `parity_check.py` compares FC1's fp8
     output, FC1's output scales and FC2's bf16 output per slot. Expect `"bitwise_equal": true` (0 mismatches).
   - `time`: `ROUNDS` (default 3) rounds, alternating which library runs first; each round times all 12 shapes with
     L2 warm and the 8K/16K uniform and zipf0.8-hot shapes with a 1 GiB read-modify-write before each replay
     (flushed L2). Prints the table above (`out/table.md`). FC1 / FC2 are per-kernel device times from the
     profiler, averaged over 20 replays of one CUDA graph [flush] + FC1 + FC2.

   One side alone: `python bench_tlx.py 20 16384:uniform 16384:zipf0.8-hot` (FlyDSL: `bench_fly.py`), with
   `REPRO_FLUSH_MB=1024` for a flushed L2.

   Timing noise: TLX's FC1 moves up to ~4% between processes and rounds at some shapes (FlyDSL's ~1%), so compare
   several rounds, not one. 16384 uniform and zipf0.8-hot give the most stable gap.

Settings: `bench_fly.py` sets `AITER_GFX1250_TDM_STORE_SLEEP=2` (serving's value: `s_sleep 2` before each TDM store
from LDS) unless it is already set; other AITER/FlyDSL environment variables keep their defaults. The TLX kernels
use the compiler's gfx1250 defaults.

## What we know

- **Same tile, same tile order.** At T >= 8192 both sides run 128 x 256 x 256 tiles in the same DeepGEMM-style
  swizzle (16 tiles per group). The TDM descriptors are close; the remaining differences (LDS padding, real-dimension
  bounds) were tested and did not matter.
- **FC2's earlier gap was its A-scale reads, now fixed.** L2-pinning probes (an operand made L2-resident by pinning
  its K step to 0) put it on FC2's A scales: with FC1's row-major scales, each 16 B chunk was written by four FC1
  workgroups. The tile-blocked layout above took FC2 from 6.5-7.4% slower to parity.
- **FC1's gap is not its activation reads.** With FC1's A data or A scales pinned in L2, FC1 moves by 0-1%.
- **The loop instructions are not the difference.** Our compiler compiles FlyDSL's IR to FlyDSL's loop, and
  FlyDSL's loop structure inside our kernel runs at our speed.
- **The difference shows under co-residency.** AMD thread traces put it in the K loop while both workgroups on a CU
  are in it: TLX's TDM loads take ~2.1K cycles from issue to data, FlyDSL's ~1.7K; each kernel alone sees the same
  latency. Per FC2 tile (before the scale fix): FlyDSL 31.8-32.3K cycles, TLX 34.6-35.2K. SIMD time with no wave in
  the K loop: FlyDSL 1.5-2.0%, TLX 4.8-7.8%, from kernel-start TDM issue stalls (1.8-2.7K cycles per load in the
  start burst) and early lockstep of the two workgroups.
- **No memory-side counters.** Under DPX, the counters that would explain this (L2 hit/miss, TA/TD busy) read zero
  per dispatch; only SQ_CYCLES works.

## Questions

1. What makes two co-resident workgroups' TDM loads slower together than alone, and less so with FlyDSL's issue
   pattern? TLX issues 4 TDM loads per K step (A, A scales, B, B scales); FlyDSL issues 2, spread across waves
   (`waves_per_tensor_tdm`).
2. Is there a per-CU L2 -> CU (TA/TD or TDM engine) bandwidth or queue limit that the weight stream (1 KB rows,
   padded 16 B per 1 KB) could hit in TLX's order but not FlyDSL's?
3. How can L2 / TA / TD / TDM counters be read per dispatch under DPX on MI450 (rocprofv3)?
4. Is the kernel-start stall (each wave's first TDM loads waiting 1.8-2.7K cycles) expected, and is there a
   recommended way to stagger the initial issue?
5. Is any TDM cache policy or descriptor field (pad interval / amount, temporal hints such as FlyDSL's `tdm_b_th`)
   known to change L2 -> LDS throughput for this shape?
6. Why does TLX's FC1 time vary more between processes than FlyDSL's?

## Files

| file | what |
|---|---|
| `run.sh` | Staged driver: smoke, parity, timing. |
| `common.py` | Shapes, tokens, random weights, RoundUp MXFP8 quantization, slot list, guard-band allocator, graph timing. |
| `routing.py` | Seeded routing for one EP8 rank. |
| `bench_tlx.py` | TLX FC1 + FC2 (installed `triton.tlx.ops`), the op's buffers and tile map. |
| `bench_fly.py` | FlyDSL FC1 + FC2 (vendored AITER), FlyDSL's contiguous layout and preshuffled scales. |
| `parity_check.py` | Bitwise per-slot comparison of the two sides' outputs. |
| `table.py` | The timing table from the bench logs. |
| `flydsl_vendor/` | The vendored AITER subset; `VENDORED.md` lists the files and changes. |
