# gfx1250 head-128 paged prefill attention: TLX vs hand-scheduled asm repro

One head-128 paged causal prefill attention launch on MI450 (gfx1250): TLX's `full_kernel`
(`third_party/tlx/ops/kernels/paged_prefill/gfx1250_d128.py`, compiled by this fork's AMD backend) against a
hand-scheduled assembly kernel for the same launch (`asm_vendor/`, see `VENDORED.md`), on the same inputs. This
directory, a Triton build with TLX and ROCm's LLVM (to assemble the asm kernel) are all it needs.

**The problem to look at:** both kernels do the same work with the same decomposition (256-row query blocks, 4 waves
of 64 rows, one wave per SIMD, BF16 WMMA 16x16x32, a TDM ring of K/V tiles in LDS) and execute almost the same
instructions per key tile, yet TLX's kernel is 4-7 % (geomean 6 %) slower. Thread traces put the difference in the
WMMA issue schedule of the hot loop (see "What we know"); we would like AMD's view on how the compiler can produce
that schedule (questions at the end).

## The launch

16 query heads, 2 KV heads (GQA 8), head dimension 128, pages of 64 tokens, BF16 everything; Q pre-multiplied by
`softmax_scale * log2(e)`; causal, each sequence's queries are the last `q_len` tokens of its context. The KV cache
is the shuffled layout (`common.py` documents it); page ids are a seeded random permutation.

| shape | sequences (q_len + cached prefix) | tokens | query blocks x KV heads |
|---|---|---|---|
| fresh_2x8k | 2 x (8192 + 0) | 16384 | 512 x 2 |
| fresh_1x16k | 16384 + 0 | 16384 | 512 x 2 |
| 4k_on_124k | 4096 + 126976 | 4096 | 128 x 2 |
| 8k_on_120k | 8192 + 122880 | 8192 | 256 x 2 |
| 16k_on_112k | 16384 + 114688 | 16384 | 512 x 2 |

Both kernels:
- one workgroup per (KV head, 32-token query block) = 256 rows (32 tokens x 8 query heads), 4 waves, heaviest
  blocks first, one workgroup per CU;
- the same math: a fixed softmax reference maximum (from the first tile and the last fully visible tile), an exact
  rerun for rows whose sum overflows (random data never takes it), BF16 probabilities, IEEE 1/L. The outputs agree
  to 1 BF16 ulp (99.9 % bitwise; `parity` stage) and have the same error against an fp32 reference;
- the whole grid in one launch (no split-KV tail launch on either side; in serving both add one for the long-prefix
  shapes).

Per 64-key tile and wave (one hot-loop iteration): 64 QK + 64 PV WMMAs, 128 `v_exp_f32`, 64 `v_cvt_pk_bf16_f32`,
~60 packed adds, 64 `ds_load_b128` (the K and V tiles, 32 KB), 2 TDM loads. TLX: 980 VGPRs, 132 KB LDS (2-slot K
and V rings), loop unrolled over 2 tiles. asm: 1024 VGPRs, 288 KB LDS (8-slot ring), loop unrolled over 8 tiles.

## Results

One MI450 partition (DPX), ROCm 10.3, PyTorch for ROCm 10, Python 3.12, this fork at this commit; 3 rounds of
`./run.sh time` (2026-12-16). Kernel time = mean device time of 20 graph replays; TLX / asm > 1 means TLX is slower;
the range is over the 3 rounds.

| shape | L2 | rounds | TLX us | asm us | TLX / asm (range) |
|---|---|---|---|---|---|
| fresh_2x8k | warm | 3 | 622.3 | 597.1 | 1.042 (1.032-1.051) |
| fresh_2x8k | flushed (1024 MiB) | 3 | 589.6 | 563.3 | 1.047 (1.036-1.053) |
| fresh_1x16k | warm | 3 | 1164.4 | 1105.1 | 1.054 (1.048-1.059) |
| fresh_1x16k | flushed (1024 MiB) | 3 | 1126.5 | 1066.6 | 1.056 (1.053-1.060) |
| 4k_on_124k | warm | 3 | 4772.5 | 4457.7 | 1.071 (1.069-1.073) |
| 4k_on_124k | flushed (1024 MiB) | 3 | 4712.8 | 4481.9 | 1.052 (1.035-1.082) |
| 8k_on_120k | warm | 3 | 9342.4 | 8735.7 | 1.069 (1.067-1.071) |
| 8k_on_120k | flushed (1024 MiB) | 3 | 9269.8 | 8646.9 | 1.072 (1.070-1.074) |
| 16k_on_112k | warm | 3 | 17166.2 | 16074.4 | 1.068 (1.066-1.071) |
| 16k_on_112k | flushed (1024 MiB) | 3 | 17063.5 | 15977.0 | 1.068 (1.068-1.068) |

**Gap: TLX / asm geomean 1.061 with L2 warm, 1.059 flushed; 1.04-1.07 per shape**, smallest at fresh_2x8k and ~7 %
on the long shapes (4k_on_124k, 8k_on_120k, 16k_on_112k), where the hot loop dominates. Rounds agree within ~1 %
except one flushed 4k_on_124k round. Each side's output is bitwise identical across rounds and L2 modes (`out_sha`
per shape: TLX fresh_2x8k `7b10cd3b481c350d`, fresh_1x16k `5d7e70013f1ddd2c`, 4k_on_124k `6f02c886383792a4`,
8k_on_120k `3dc6b9b2ab26c776`, 16k_on_112k `571ae016cb570b13`; asm `62ed4e94be8d293e`, `4a11b8e32882070c`,
`37ea84f19c8ce1e9`, `447c7577febd988f`, `a51a68d705a628b5`).

## How to reproduce

Hardware: one MI450 (gfx1250) GPU. We ran on one partition of a DPX-partitioned card.

1. **Environment.** A Python with a ROCm build of PyTorch and this Triton fork
   (https://github.com/facebookexperimental/triton) built at a commit that contains this directory: from the
   repository root, `pip install -e . --no-build-isolation`. Check:
   `python -c "import triton.tlx.ops.kernels.paged_prefill.gfx1250_d128"`. The asm side needs only torch (it loads
   the code object through the HIP runtime torch uses). We used ROCm 10, PyTorch with ROCm 10 and Python 3.12.
2. **The asm code object.** `asm_vendor/build_asm.sh` generates `fa5_full.s` and assembles `fa5_full.co` with
   `$ROCM_PATH/lib/llvm/bin/amdclang++` and `ld.lld` (ROCm 10.3 here); it checks the code object's sha256 against
   the measured build (`bench.py` refuses any other).
3. **Run** from this directory, with one GPU visible (`HIP_VISIBLE_DEVICES`):

   ```
   PY=/path/to/python ./run.sh
   ```

   `run.sh` runs four stages and stops at the first failure; pass stage names to run some (`./run.sh time`):
   - `build`: `asm_vendor/build_asm.sh`.
   - `smoke`: each side once at fresh_2x8k and 4k_on_124k, one shape per process, 2 MiB guard bands around every
     buffer. Expect `"finite": true, "guard_bad": []`.
   - `parity`: both sides at every shape; `parity_check.py` compares the outputs (`bitwise_equal`,
     `max_abs_diff`), and every bench line has `ref_max_abs_err` against an fp32 reference on 48 seeded rows.
   - `time`: `ROUNDS` (default 3) rounds alternating which side runs first; each round times every shape with L2
     warm and with a 1 GiB read-modify-write before each replay (flushed). The kernel time is the profiler's device
     time, averaged over 20 replays of a CUDA graph [flush] + kernel, after 2 s of warm replays. Prints the table
     (`out/table.md`).

   One side alone: `python bench.py tlx 20 16k_on_112k` (or `asm`), `REPRO_FLUSH_MB=1024` for a flushed L2.

## What we know

Thread traces (rocprofv3 ATT, one CU, 4k_on_124k, both kernels at this launch; cycles per 256 WMMAs = two 64-key
tiles of one wave, hot loop only):

| | hot-loop cycles | WMMA pipe idle | idle in windows with a DS load that is not first |
|---|---|---|---|
| asm | 2309 | 244 | 0 |
| TLX | 2632 (+14 %) | 584 | 372 |

- **Same work per tile.** Per 64-key tile and wave both loops execute 128 WMMA, 128 `v_exp_f32`, 64
  `v_cvt_pk_bf16_f32`, ~60 packed adds and 64 `ds_load_b128` (the same LDS bytes). TLX adds a second barrier pair per
  tile, ~9 more `s_wait_*` and 4 `v_nop`; nothing else differs much.
- **The difference is where the DS loads sit in the WMMA windows** (a window = a WMMA and the instructions up to the
  next one, ~8 cycles of the WMMA pipe). In the asm loop every `ds_load_b128` is alone in its window and is the first
  instruction after the WMMA; such windows cost 0-2 cycles beyond the WMMA (with one exp and one VALU, or two exps,
  or three VALUs after the load). In TLX's loop the 128 loads of two tiles come in 4 bursts of 32 over ~15 windows:
  ~48 windows hold 2-3 loads behind exps and VALUs (`v_pk_add, v_exp, ds_load, v_pk_add, v_exp, ds_load`) and cost
  6-9 extra cycles each, 372 of the 584 idle cycles. A load placed after an exp in the same window costs ~6 cycles
  even alone.
- **Why the asm can place them that way: register slack.** Each asm K/V load writes registers that no WMMA reads for
  the next 60 WMMAs (a dedicated, double-buffered 256-VGPR K/V region), and is issued 23-39 WMMAs before its first
  reader, one load per window over 32 windows. In TLX's code about a third of the loads write registers that a WMMA
  read 0-15 windows earlier and are read 0-15 windows later: the pre-RA schedule places each load just before its
  use, register allocation then reuses freshly freed WMMA operand registers, and no post-RA order can spread the
  loads out (we tried a post-RA scheduler that only puts DS loads first in a window: the bound loads still bunch up
  and the `s_wait_alu va_vdst` waits double).
- **Power cap.** A post-RA scheduler prototype that spreads the other instructions over the windows cut TLX's
  hot-loop cycles by 2-7 % in traces but not the time: the board ran at a lower clock (~1535 MHz at ~1.40 kW vs
  ~1600 MHz at ~1.37 kW). The asm kernel also runs at a lower clock than TLX (~1475 MHz at 16k_on_112k, ~1.39 kW) and
  still wins, with ~17 % fewer cycles per tile.
- **Not the cause:** VGPR MSB switches (asm 366, TLX 342 per tile), WMMA operand reuse (`matrix_a_reuse` makes no
  difference to the asm kernel), the TDM ring depth (TLX with a 4-slot ring and one split barrier per tile is no
  faster).

## Questions

1. Issue rules inside a WMMA window on gfx1250: we measured that a `ds_load_b128` costs nothing as the first
   instruction after a WMMA and ~6 cycles after a `v_exp_f32` or VALU in the same window, and that two exps, or one
   exp and one VALU, or four other VALUs fit. Is there a description of these rules (VALU / TRANS / DS / SALU issue
   while the WMMA pipe is busy) that the LLVM scheduler could model?
2. How should LLVM's AMDGPU backend produce the asm's K/V operand double buffering: K/V loads into registers that no
   in-flight WMMA reads, issued ~24 WMMAs ahead of their readers? In the pre-RA machine scheduler (hoisting loads
   against register pressure at ~980 VGPRs), in register allocation (hints that keep a load's destination off
   recently read WMMA operands), or both? Is there upstream work on WMMA-window-aware scheduling for gfx1250?
3. Under the board power cap a denser schedule lowers the clock. What sets the energy per tile here (WMMA pipe idle
   cycles, VGPR reads, MSB switches, LDS reads), and which counters show it per dispatch under DPX?
4. Which counters, beyond the thread trace, give WMMA pipe busy / idle and issue stalls by reason per dispatch on
   MI450?

## Files

| file | what |
|---|---|
| `run.sh` | Staged driver: build, smoke, parity, timing. |
| `common.py` | Shapes, seeded inputs (shuffled KV cache, page table), guard bands, fp32 reference rows, timing. |
| `bench.py` | One side: TLX `full_kernel` (installed `triton.tlx.ops`) or the asm `fa_fwd` (HIP module launch). |
| `parity_check.py` | Element-wise comparison of the two sides' outputs. |
| `table.py` | The timing table from the bench logs. |
| `asm_vendor/` | The asm kernel's generator and build options; `VENDORED.md` describes the kernel and its arguments. |
