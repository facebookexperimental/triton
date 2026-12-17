Production-ready kernels promoted from the TLX tutorials into the FBTriton op library.

## What tlx.ops is

- Promote performant and prod-impactful ops from TLX tutorials into the FBTriton op library.
- Catalog existing OSS TLX kernels and pick the best kernel per (arch, op).
- Enforce the highest quality bar for both code change and CI.
- Demote `tutorials/` to a playground scratch with no CI coverage.

## Interface

```python
from triton.tlx.ops import mm as tlx_mm

out = tlx_mm(a, b)
```

`tlx.ops` infers the architecture from the input tensors and dispatches to the
matching registered implementation.

### FP8 routed MoE on MI450-mc

```python
from triton.tlx.ops import moe

output = moe(x_fp8, topk_weights, topk_ids, w13_fp8, w2_fp8,
             fp8_scales=(0.5, 0.25, 0.0625, 0.125))
```

The gfx1250 path uses plain E4M3FN FP8 activations and weights with four Python
scalar dequantization multipliers `(input, gate_up_weight, intermediate, down_weight)`.
The example values above are synthetic. SiLU(gate) times up is divided by the
intermediate scale and rounded to FP8; the down projection rounds to BF16
before router weighting. The FP32 combine sums in router-slot order and writes BF16.
Selected decode shapes avoid separate route grouping and read canonical weights
directly; other shapes prepare routes on the GPU. Every graph replay observes
updated model weights, activations and routes, while scales and shapes stay fixed.

Supported inputs are contiguous `x (T,K)`, `w13 (E,2I,K)`, `w2 (E,H,I)`,
FP32 router weights and int32/int64 IDs `(T,topk)`. `K/I/H` are multiples of
256 from 256 through 8192; `E<=16`, top-k is 2 or 4, and `T*topk<=32768`.
Payload bases are 16-byte aligned. Empty batches, duplicate routes and remote
experts are supported; `expert_start` selects the local range. This forward-only
path provides `space="heuristic"`, optional BF16 `out=`, and no post-normalization.
The existing gfx950 and gfx1250 BF16 paths retain their contracts. The
`gfx1250_fp8` MoE benchmark suite covers synthetic FP8 prefill sizes 128, 512,
2048 and 8192; `gfx1250_1` and `gfx1250_2` remain the upstream BF16 suites.

## Structure

```
third_party/tlx/ops/        -> imported as triton.tlx.ops
    __init__.py             public ops: argument checks, then dispatch
    _catalog.py             one OpSpec per (op, arch): dtypes, accepted shapes, features
    kernels/
        mm/                 sm90.py  sm100.py  gfx942.py  gfx950.py  _shapes.py
        flash_attn/         sm90.py  sm100.py  gfx950.py  ...
        fused/<op>/         ops that fuse operations from different families
        ...
```

## Rules for adding or extending an op

**One name, one contract.** An op name stands for one contract: the math, the
accepted inputs and outputs, and the numerics promise (error bound, bitwise
reference, batch invariance). Every `kernels/<op>/<arch>.py` implements that
contract. An architecture may accept fewer shapes or dtypes than another;
declare that in its `OpSpec` (`dtypes`, `accepts`) and reject the rest with
`InvalidInput`.

**A different contract gets a different name.** A variant with a different
formula or normalization, extra outputs, a different precision, or a different
reference to match is a new op, not a keyword argument. `_catalog.py` holds one
`OpSpec` per (op, arch), so two contracts on one architecture cannot share a
name anyway. Name the op after what differs, as existing ops do
(`rmsnorm_mxfp8_quantize`, `rmsnorm_nvfp4_quantize`, `paged_attention_decode`,
`paged_attention_prefill`, `qk_norm_rope_kv_cache`). A GPU architecture never
appears in a public op name; it is the file name under `kernels/<op>/`.

**Training and inference.**

- Same forward contract, but training needs saved state or a more exact
  forward: keep one op and pick the training kernel inside the architecture
  module when an input requires grad. `flash_attn_mxfp8/gfx950.py` calls
  `gfx950_train.py` this way.
- Training changes the forward math or adds outputs (a routing map, counts,
  FP32 side outputs, a gate): add a separate op, for example `<op>_train`, and
  share helpers with the inference op.
- A public backward of an existing op that callers run themselves is named
  `<op>_backward` (`flash_attn_varlen_backward`, `rmsnorm_backward`). Use the
  `<op>_fwd` / `<op>_bwd` pair only when both halves are public functions
  (`norm_fwd`, `norm_bwd`). Internal kernel functions may use either. Gradient
  GEMMs are named after the gradient (`mm_bias_grad`).
- Set `supports_backward=True` only on entries with autograd. Every other entry
  raises `UnsupportedBackward` through `check_backward`; pass it every tensor,
  output buffers included.
- Companion functions keep the op name as their prefix:
  `<op>_workspace` for state the caller allocates once, `<op>_launch` for
  callers that launch the kernel themselves.

**Options.**

- A public keyword argument is either implemented by every architecture that
  registers the op, or declared per entry with a `supports_<option>` field in
  `OpSpec` (`supports_window`, `supports_router_out`). An entry without support
  rejects the argument with `UnsupportedOp`; it never ignores it.
- No option per numerics mode. A faster or more exact kernel replaces the old
  one or becomes its default. Keep the old path only for a named caller that
  needs it, and say who in the docstring.
- A mode is a small closed set of named values checked in one place. A yes/no
  option is a `bool`, not a callable.

**Extending an existing op.**

- Read the op's docstring and all of its architecture files first. If your
  kernel cannot meet the same contract, pick a new name instead of adding
  per-architecture exceptions to the docstring. Text like "sm100 only" or
  "gfx950 supports the defaults only" on an option means two ops share a name.
- Check open diffs that touch the same `kernels/<op>/` directory. Two changes
  that add the same `<arch>.py` are merged, or one is renamed, before either
  lands.

**Errors.** Unsupported inputs raise `InvalidInput`; no implementation for the
target raises `UnsupportedOp`; no autograd raises `UnsupportedBackward`. Never
fall back silently to another kernel or to PyTorch.

**Docstring.** State the contract, the supported envelope, whether there is a
backward, and whether the result is deterministic and batch invariant. Ops that
can hold a reduction schedule fixed take a `BitwiseInvarianceSpec` through
`space=` and declare it in `OpSpec` (`invariant_vocab`, `enforces_invariance`).

**Companions.** Tests in `python/test/unit/tlx_ops/`, production-shape suites
in `kernels/<op>/_shapes.py`, and an entry in the TLX benchmark suite (or a
reason in the diff why there is none).

## Current availability

`_catalog.py` is the source of truth. To list every op with the architectures
that implement it (`+bwd` marks autograd support):

```python
import collections
from triton.tlx.ops._catalog import CATALOG

archs = collections.defaultdict(list)
for spec in CATALOG:
    archs[spec.op].append(spec.arch + ("+bwd" if spec.supports_backward else ""))
for op in sorted(archs):
    print(f"{op:48} {' '.join(archs[op])}")
```

### gfx950 MXFP8 attention backward

`flash_attn_mxfp8` accepts contiguous, same-device BF16 Q/K/V with identical
`[batch, heads, sequence, 128]` shapes and a positive sequence length divisible
by 256. Each head must contain fewer than `2**31` elements. Both causal and
noncausal backward return BF16 gradients, accumulate in FP32, and avoid atomics.
Training uses hardware exp2 and saves the row maximum and log2 normalization
term separately. Backward preserves both terms when it reconstructs probabilities.

Q/K use E4M3 payloads with E8M0 scales per 32×32 block, as in current Blackwell.
The general backward requantizes operands for their reduction axes and uses
32×32 dS quantization. Separate dQ and dK/dV owners recompute QK and dP.

For `B=4, H=32, D=128`, the specialized path supports
`N=1024/2048/4096/8192, sm_scale=0.5` with either causal flag, plus
`N=8192, sm_scale=1.3` noncausal. It shares square32 Q/K/dO payloads between
reduction orientations, fuses backward preparation, and materializes FP8 dS
once for the dQ consumer. It requires whole, aligned contiguous storage.
Temporary workspace per call is `128*N*N + 128*(N//32)**2 + 34816*N` bytes,
up to **8 GiB + 280 MiB at N8192**, excluding gradients and saved inputs.
Causal calls allocate the same dense workspace. Other configurations use the
general implementation; allocation or kernel failures are not silently retried.
These are quantized training recipes, not BF16-equivalent gradients.

## Linear weight and bias gradients

```python
from triton.tlx.ops import mm_bias_grad

d_weight, d_bias = mm_bias_grad(dout, input_act, space="full")
```

`dout` is contiguous `[batch, out_features]` and `input_act` is contiguous
`[batch, in_features]`, with matching BF16 dtype on the same Blackwell
GPU. Feature dimensions are positive multiples of eight; batch is positive
and may have a partial K tile. The result is `dout.T @ input_act` and
`dout.sum(0)`, in the input dtype. `out=(d_weight, d_bias)` supplies contiguous,
non-overlapping outputs. These explicit first-order gradients accept saved
activations requiring gradients and do not construct a higher-order graph.

The operation follows the same architecture layout as `mm`:

```
mm_bias_grad/
    __init__.py
    _shapes.py
    sm100.py
```

`sm100.py` contains the private JIT paths, configuration generation and pruning,
lazy autotuning and the launch entry point. The catalog registers one public
implementation for `(mm_bias_grad, sm100)`. `_shapes.py` uses the shared
`FocusRegistry` for `sm100_1` and defines synthetic correctness cases.

The kernel horizontally fuses GEMM and bias reduction through shared `dout`
tiles. Four warp tasks run the epilogue, MMA, TMA and bias reduction. The bias
task is replicated per MMA group; bias and MMA release each shared output-gradient
tile through a two-arrival completion barrier. The large-K heuristic uses two
CTAs, two MMA groups and eight default warps. BF16 split partials for weight and
bias are finalized together. The default
`space="heuristic"` selects one configuration; `space="full"` measures the
complete operation over tile sizes, buffer depths and split-K choices
spanning one and two occupancy waves. Below batch 65536, autotuning uses
CUDA graph timing, including the merged finalization. Larger batches use
ordinary-launch autotuning with cache flushing.

Correctness tests live in `python/test/unit/tlx_ops/test_mm_bias_grad_sm100.py`.
They cover BF16 production shapes, partial K and feature tiles,
split-K, non-power-of-two buffer depths, bias ownership and CUDA graph replay.
Run them from `fbsource/fbcode`:

```bash
CUDA_VISIBLE_DEVICES=1 buck2 run @mode/opt -m ovr_config//triton:beta \
  -c fbcode.nvcc_arch=b200a \
  --agent-context direct_call=true --agent-context reason="Check fused weight and bias gradients" \
  fbsource//third-party/triton/beta/triton:py_tlx_ops_blackwell_test -- -s --tb=short -v
```

### Benchmark against unfused PT2

The TritonBench operator is `mm_bias_grad`, with `pt2_unfused_best` and `tlx`
providers. Both return the complete weight and bias pair. PT2 selects among
28 separately compiled serial and concurrent candidates before TritonBench
times the providers with CUDA graphs. Inputs are seeded random BF16 tensors.

From `fbsource/fbcode`:

```bash
CUDA_VISIBLE_DEVICES=1 ../third-party/triton/beta/triton/third_party/tlx/denoise.sh \
  buck2 run @mode/opt -m ovr_config//triton:beta \
  -c fbcode.nvcc_arch=b200a \
  -c fbcode.enable_gpu_sections=true \
  --agent-context direct_call=true --agent-context reason="Benchmark tlx.ops linear gradients" \
  fbcode//pytorch/tritonbench:run_tlx -- \
  --op mm_bias_grad --only pt2_unfused_best,tlx --metrics latency,speedup
```

For all candidate timings and a complete JSON report, the standalone entry
uses `tritonbench/operators/fb/mm_bias_grad/benchmark.py`.

From `fbsource/fbcode`, on an idle B200:

```bash
CUDA_VISIBLE_DEVICES=1 ../third-party/triton/beta/triton/third_party/tlx/denoise.sh \
  buck2 run @mode/opt -m ovr_config//triton:beta \
  -c fbcode.nvcc_arch=b200a \
  --agent-context direct_call=true --agent-context reason="Benchmark fused weight and bias gradients" \
  fbsource//third-party/triton/beta/triton:py_tlx_mm_bias_grad_perf -- \
  --space full --json /tmp/mm_bias_grad_benchmark.json
```

The default focus suite is `(1024, 384, 384)`, `(4096, 512, 384)`,
`(8192, 256, 256)` and `(294912, 512, 384)`, in `(batch, out, in)` order.
Use `--shape BATCH OUT IN` to select cases.

The benchmark separately compiles the PT2 GEMM and sum, making horizontal
fusion across them impossible. It uses exhaustive max-autotune GEMM searches
over ATEN, Triton and the combined ATEN/Triton/CUTLASS set, and compares
cuBLAS/cuBLASLt preferences and reduction coordinate descent enabled and
disabled. Each pair is measured both serially and with GEMM and reduction on
separate CUDA streams joined before completion. Every candidate is checked
against an FP32 reference. The fastest median end-to-end PT2 pair is selected
per shape, with all provider times, compile failures and autotune warnings
recorded in JSON.
The selected GEMM backend is recorded separately from the requested search
set, including any TorchTLX templates enabled in the current PT2 build.
The default search measures 28 unfused PT2 providers per shape. To remeasure
the winning serial and concurrent settings from a completed search, add
`--pt2-report /tmp/mm_bias_grad_benchmark.json` and write the new measurements
to a different `--json` path. The saved report must contain the complete
search and match the GPU model, SM count, software versions, dtype and fill.
The winners are compiled, checked and timed again alongside TLX.

Both implementations capture 64 complete output pairs per CUDA graph and use
CUDA events to time repeated graph launches, with the same inputs and output
dtype. Timing includes both outputs and TLX split-K finalization. Compilation and
autotuning precede timing. Three interleaved timing rounds follow a one-second
warmup. Timing inputs default to zeros for fixed-clock measurements; use
`--fill uniform` for populated inputs. Correctness always uses seeded random
inputs. Replaying the same input tensors is a warm-cache measurement; the
large production case's input footprint exceeds B200 L2.

### Configurations and split-K layout

`CONFIGS`, `SMOKE_CONFIGS` and `heuristic_config` define the full, smoke and
heuristic spaces in `sm100.py`. Autotune state initializes lazily per shape
and device, and the SM count follows the input device. Configuration pruning
accounts for SMEM, TMEM, paired-CTA tile ownership and empty K splits.
Split-K configurations require whole M tiles because workspace rows use M
as their split stride. Feature tails use a single split. Worker tasks use a
168-register budget, and autotuning includes the merged weight/bias finalization.

### B200 measurements

BF16 results on B200 with 148 SMs, Torch `2.16.0a0+fb`, Triton `3.9.0+fb`
and CUDA `12.8.0`, using the graph timing protocol above:

| Shape (batch, out, in) | TLX fused (us) | Best unfused PT2 (us) | Speedup | Selected PT2 GEMM / execution |
|---|---:|---:|---:|---|
| (1024, 384, 384) | 6.69 | 4.48 | 0.67x | ATEN / concurrent |
| (4096, 512, 384) | 8.00 | 8.36 | 1.04x | ATEN / concurrent |
| (8192, 256, 256) | 8.89 | 8.62 | 0.97x | TRITON / concurrent |
| (294912, 512, 384) | 122.58 | 138.45 | 1.13x | TRITON / serial |

The small cases remeasure the serial and concurrent winners selected by the
complete 28-provider search. The large case uses that complete-search round,
which produced the fastest observed PT2 baseline. Every row compares the
complete TLX and PT2 output pair within the same timing round. The 1024 and
8192 cases remain slower than the best current PT2 pair.

A subsequent large-case matched run measured TLX at 123.92 us and PT2 at
145.76 us. A graph-autotuning trial selected a slower 143.02 us TLX
configuration for this shape; the large-K policy uses
ordinary-launch autotuning. All reports retain the selected configurations,
individual timing samples and compiler diagnostics.

## MXFP GEMM

```python
out = triton.tlx.ops.mm_mxfp(a, a_scale, b, b_scale, a_dtype="e4m3", b_dtype="e4m3", out=None, sf_layout="natural",
                             space="full")
```

`a_dtype` and `b_dtype` name the MX element formats; every backend supports
only `"e4m3"` today, and other formats raise `UnsupportedOp`.
Computes `a @ b.T` from contiguous E4M3 `a` `[M, K]` and `b` `[N, K]` with one
E8M0 scale per 32 K values, returning contiguous BF16 `[M, N]`. `M`, `N` and
`K` must be multiples of 128. This is a forward-only SM100 operation promoted
from `tutorials/blackwell_gemm_ws_mxfp8.py`.
On gfx1250, `M` and `N` must be multiples of 256 and `K` at least 256; that
implementation has one shape-picked schedule, so `space="full"` and
`"heuristic"` are the same. Its module also holds the general TDM-pipelined
MXFP kernel (see the gfx1250 page).

- `sf_layout="natural"`: `a_scale` is `[M, K // 32]` and `b_scale` is
  `[N, K // 32]`; they are packed into the blocked layout on every call.
- `sf_layout="cublas_blocked"`: scales are already in the cuBLAS 128x4 atom
  layout, e.g. torchao's `MXTensor.to_mx(..., is_swizzled_scales=True).scale`,
  and must contain exactly `M * K // 32` and `N * K // 32` bytes.
- `space="full"` (default) autotunes over 1-/2-CTA, split-K, overlapped-
  accumulator and pipeline-depth configs; the first call per shape compiles and
  benchmarks the pruned space. When all of B fits in shared memory next to at
  least four A stages (small N and K), it also tries a B-resident family: B is
  loaded once per CTA, each tile computes a whole 128 x N row so A is read from
  DRAM once, and the epilogue uses async TMA stores. `space="heuristic"`
  launches one shape-picked config without autotuning.
- A supplied `out` must be contiguous, non-overlapping BF16 `[M, N]` on
  `a.device` and is returned by identity.

## MXFP6 GEMM

```python
out = triton.tlx.ops.mm_mxfp6(a, a_scale, b, b_scale, out=None, sf_layout="natural", space="full")
```

Computes `a @ b.T` from contiguous dense-packed E2M3 `a` `[M, K]` and E3M2 `b`
`[N, K]` (uint8, groups of 16 codes per 12 bytes LSB-first, K padded
to the unpacked width) with one E8M0 scale per 32 K values, returning contiguous BF16 `[M, N]`.
`M`, `N` and `K` must be multiples of 128. This is a forward-only operation
with one registered backend: on SM100 it is mirrored from
`kernels/mm_mxfp/sm100.py` with the `mxf8f6f4` MMA kind. A gfx950
decompose backend exists in `kernels/mm_mxfp6/gfx950.py` but is not
registered yet (numerics are not correct at this revision), so MI350
callers get `UnsupportedOp` instead of silent wrong results.

- `sf_layout="natural"`: `a_scale` is `[M, K // 32]` and `b_scale` is
  `[N, K // 32]`; they are packed into the blocked layout on every call.
- `sf_layout="cublas_blocked"`: scales are already in the cuBLAS 128x4 atom
  layout, e.g. torchao's `MXTensor.to_mx(..., is_swizzled_scales=True).scale`,
  and must contain exactly `M * K // 32` and `N * K // 32` bytes.
- `space="full"` (default) autotunes over 1-/2-CTA, split-K, overlapped-
  accumulator and pipeline-depth configs; the first call per shape compiles and
  benchmarks the pruned space. When all of B fits in shared memory next to at
  least four A stages (small N and K), it also tries a B-resident family: B is
  loaded once per CTA, each tile computes a whole 128 x N row so A is read from
  DRAM once, and the epilogue uses async TMA stores. `space="heuristic"`
  launches one shape-picked config without autotuning.
- A supplied `out` must be contiguous, non-overlapping BF16 `[M, N]` on
  `a.device` and is returned by identity.
- Quantize with torchao (`elem_dtype="fp6_e2m3"` / `"fp6_e3m2"`), shift its
  unpacked codes down (`qdata >> 2`), and dense-pack; torchao emits unpacked
  codes, not the dense triples the kernel consumes.

## MXFP8 grouped GEMM

```python
out = triton.tlx.ops.grouped_gemm_mxfp8(
    x,
    x_scale,
    w,
    w_scale,
    split_sizes,
    out=None,
    num_sms=None,
    sf_layout="natural",
)
```

The exact public signature is
`(x, x_scale, w, w_scale, split_sizes, *, out=None, num_sms=None,
sf_layout='natural')`. This is a forward-only operation for SM100 (compute
capability 10.0) and gfx950 (MI350/MI355X): E4M3 inputs and E8M0 scale factors
produce a contiguous BF16 result. It has no backward implementation or fallback
on other architectures.

### Data and group layout

- `x` is contiguous E4M3 `[GM, K]` data, packed in expert order.
- `w` is contiguous E4M3 `[G, N, K]` or packed `[G * N, K]` data. For rank 2,
  `G` comes from `split_sizes.shape[0]`, and `w.shape[0]` must be divisible by
  `G`.
- `split_sizes` is contiguous int32 `[G]` on the same CUDA device. Values may be
  zero, must be nonnegative, every exclusive prefix must be divisible by 128,
  and the final sum must equal `GM`. Thus zero-sized experts are supported in
  any position, but a nonzero expert may start only at a 128-row boundary.
- `GM` and `K` must be positive and divisible by 128; `G` and `N` must be
  positive. TMA base pointers and row byte strides must be 16-byte aligned,
  which additionally requires `N` to be divisible by 8 for the BF16 output.
- Every input must be contiguous and on `x.device`.

The split values remain on device so dispatch does not introduce a host read or
synchronization. The kernel checks nonnegativity, aligned prefixes, and the final
sum. Violating one of those requirements triggers a device trap; callers that
need to observe the error immediately must synchronize the CUDA stream.

### Scale-factor layouts

Both scale tensors are contiguous E8M0. `sf_layout` accepts exactly these values:

- `"natural"` (default): `x_scale` has exact shape `[GM, K // 32]`.
  With rank-3 `w`, `w_scale` is `[G, N, K // 32]`; with rank-2 `w`, it is
  `[G * N, K // 32]`.
- `"cublas_blocked"`: both scales are rank-2 opaque byte tensors in the cuBLAS
  128-row by 4-scale-column atom layout. Let
  `SK = 4 * ceil((K // 32) / 4)`. `x_scale` must contain exactly
  `ceil(GM / 128) * 128 * SK` bytes, and `w_scale` exactly
  `G * ceil(N / 128) * 128 * SK` bytes. Tensor shape is otherwise opaque; byte
  order, not a semantic row/column interpretation, defines this layout.

### Output and scheduling

The result shape is `[GM, N]`. If `out` is supplied, it must be a contiguous,
non-overlapping BF16 tensor of that exact shape on `x.device`, and the operation
returns the same tensor object. `num_sms=None` launches one persistent CTA per SM
on the input device; an explicit `num_sms` must be an integer from 1 through the
device SM count.

The SM100 implementation uses fixed, shape-selected 1CTA and 2CTA configurations
with a dynamic atomic tile scheduler; it does not autotune. Large, sufficiently
saturated N/K shapes use a cooperative 2CTA cluster, while other shapes retain
the 1CTA path. Each launch owns a counter initialized to zero; that reset is part
of CUDA graph capture and is replayed before the kernel, so repeated graph
replays traverse all tiles.

The gfx950 implementation launches one persistent workgroup per CU (`num_sms`
counts CUs) with an XCD-aware static tile stride, so it needs no counter and is
graph-safe. When 256x256 tiles fill the device it uses the 2x2-quadrant
`warp_pipeline_stage` engine of the FP16 gfx950 grouped GEMM, with each
half-tile's scales copied direct-to-LDS alongside its data. Smaller problems
use a compiler-pipelined 128-row tile. It does not autotune.
