# TLX op perf suite

Performance and compile-time guardrails for the blessed `tlx.ops` catalog.
Correctness lives in `python/test/unit/tlx_ops/`; this suite assumes it passes.

Depends on `torch` and `triton` only. No dependency on `tritonbench`

## Running

One shot command with extreme simplicity

python python/test/tlx_benchmark/bench_{op}.py

`{op}` is one of `norm`, `mm`, `torchtlx_mm`, `torchtlx_addmm`, `torchtlx_bmm`, `paged_decode`,
`flash_attn`, `flash_attn_mxfp8`, `flash_attn_varlen`, `flash_attn_varlen_backward`, `flash_attn_varlen_mxfp8`, `window_attn_varlen`, `hstu_attn`, `hstu_cross_attn`,
`kda`, `kda_prefill`, `kda_decode`, `mla_window_attn`, `swiglu_ffn`, `grouped_mm`, `rmsnorm_cat`, `moe`, `moe_routing`, `moe_finalize`, `router_gemm`, `paged_prefill`,
or one of the fused operators or collectives below.

Fused operators (`tlx/ops/kernels/fused/`) run steps that would otherwise be separate kernels in one launch:
`addmm_mul_add` and `linear_rowscale` fuse an elementwise epilogue into a GEMM, `grouped_mm_swiglu` fuses a
SwiGLU into a grouped GEMM's epilogue, `norm_residual_norm`
fuses the post-norm, gated residual add and pre-norm of a residual-stream boundary,
`qk_norm_rope_kv_cache` fuses the q/k head norm, RoPE, FP8 quantization and paged KV cache write,
`qk_norm_rope` fuses the q/k head norm, query scale and RoPE of training, forward and backward,
`rmsnorm_gate` fuses a per-head RMSNorm with a sigmoid output gate, `moe_router_topk_align` fuses the router
GEMM, sigmoid top-k and expert-aligned slot sort of an MoE layer, and `moe_mxfp4_sort_quant` fuses the expert-aligned
slot sort, MXFP4 activation quantization and scale sort in front of an A4W4 MoE.

Collectives (`tlx/ops/kernels/collectives/`) are multi-GPU ops. `collectives/all_reduce/` holds `all_reduce`, and
`collectives/fused/` holds the collectives fused with the op that consumes their result: `all_reduce_norm_residual_norm`
feeds the all-reduced branch into the `norm_residual_norm` boundary, and `mm_all_reduce_norm_residual_norm` also runs
the row-parallel projection that produces the branch. The single-process harness cannot drive a collective, so their
benchmarks fork one rank per GPU when run directly:
`python python/test/tlx_benchmark/bench_all_reduce.py [--suite gfx950_1]` times `all_reduce` against RCCL,
`bench_all_reduce_norm_residual_norm.py` times the fused op against `all_reduce` followed by `norm_residual_norm`, and
`bench_mm_all_reduce_norm_residual_norm.py` times its op against `mm` followed by `all_reduce_norm_residual_norm`.

Megakernels (`tlx/ops/kernels/megakernel/`) run a whole model layer as one persistent launch. `muse_decode_monokernel` is one
decode layer of a TP4 rank of Muse Spark Open (attention, MoE and the four all-reduces of the layer). It has no
benchmark file: it is a 4-rank op whose comparator is the served multi-kernel chain, so its layer times come from
4-rank runs; `_shapes.py` lists the decode widths it serves.

```
options:
  -h, --help            show this help message and exit
  --device DEVICE       GPU index, or 'auto' (default) for the least-used one
  --space {heuristic,curated,full,smoke}
                        autotune search space; the default is each op's own, and measuring anything
                        else measures a path users do not take
  --head N              only the first N cases PER DIRECTION, for a quick look; on an op with a
                        backward, --head 10 is 10 fwd and 10 bwd
  --synthetic           run the hardware-agnostic synthetic shapes instead of this arch's focus list; they are
                        mostly too small to time, so this is for looking, not for gating
  --suite SUITE         run one focus suite; repeat to combine suites (default: this
                        architecture's configured set)
  --list-suites         list focus suites and exit
  --list-suite NAME     list one focus suite's shapes and exit
  --fwd-only            skip the backward cases
  --bwd-only            skip the forward cases
  --latency-measure-mode {wallclock,gpu_events}
                        legacy selector (default gpu_events); measurements always use
                        verified queued GPU events
  --cold-compile {all,first,none}
                        how often to time a first call on a fresh cache; the default is each
                        op's own (mm: all, everything else: first)
  --json JSON           machine-readable artifact (default /tmp/tlx_benchmark/<op>.<arch>[.<suites>].json)
```

- built in (default on) denoise (freq-lock)
- built in (default on) GPU selection (least used)
- built in (default on) kernel selection by gpu arch

## Ops

| op | reference | gate | default space |
|----|-----------|------|---------------|
| `mm` | `torch.matmul` | speedup >= 0.9x | heuristic |
| `mm_mxfp` | `torch.mm` on pre-dequantized BF16 inputs | reports ratio only; non-equivalent reference | heuristic |
| `mm_mxfp6` | `torch.mm` on pre-dequantized BF16 inputs | reports ratio only; non-equivalent reference | full |
| `addmm` | `torch.addmm` | speedup >= 0.9x | heuristic |
| `mm_torchtlx` | `torch.compile` with TLX off | speedup >= 0.9x | heuristic |
| `addmm_torchtlx` | `torch.compile` with TLX off | speedup >= 0.9x | heuristic |
| `bmm_torchtlx` | `torch.compile` with TLX off | speedup >= 0.9x | heuristic |
| `flash_attn` | `F.scaled_dot_product_attention` | speedup >= 0.9x | full |
| `flash_attn_mxfp8` | `F.scaled_dot_product_attention` | speedup >= 0.9x | full |
| `flash_attn_varlen` | `F.scaled_dot_product_attention` on the padded batch, masked | speedup >= 0.9x | heuristic |
| `flash_attn_varlen_backward` | none | reports absolute throughput | heuristic |
| `flash_attn_varlen_mxfp8` | none | reports absolute throughput | heuristic |
| `window_attn_varlen` | `torch.ops.aten._flash_attention_forward` (FlashAttention-2) with the same window | speedup >= 0.9x | heuristic |
| `hstu_attn` | `_reference.py::triton_hstu_mha` (production Triton) | speedup >= 0.9x | full |
| `hstu_cross_attn` | `_hstu_cross_attn_reference.py` (Triton) | speedup >= 0.9x | curated |
| `kda` | none | absolute floor, currently unset -> reports only | full |
| `kda_prefill` | none | absolute floor, currently unset -> reports only | heuristic |
| `kda_decode` | none | absolute floor, currently unset -> reports only | heuristic |
| `paged_prefill` | none | FP64 check; throughput reporting only | heuristic |
| `mla_window_attn` | `torch.compile` of the module, attention as FlexAttention | speedup >= 0.9x | heuristic |
| `swiglu_ffn` | `torch.compile` of the eager expression | speedup >= 0.9x | heuristic |
| `grouped_mm` | `torch._grouped_mm` (matched bitwise) | speedup >= 0.9x | heuristic |
| `rmsnorm_cat` | `torch.compile` of the eager expression | speedup >= 0.9x | heuristic |
| `paged_decode` | none | full FP64 check; throughput and latency reporting | heuristic |
| `moe` | none (FlyDSL's Muse MoE ships with aiter) | absolute floor, currently unset -> reports only | heuristic |
| `moe_routing` | `torch.compile` of the eager routing | speedup >= 0.9x | heuristic |
| `router_gemm` | `F.linear` on the fp32 upcast (hipBLASLt fp32) | speedup >= 0.9x | heuristic |
| `moe_finalize` | unfused Triton finalize; backward: `torch.compile` of the eager finalize | speedup >= 0.9x | heuristic |

### Fused operators

| op | reference | gate | default space |
|----|-----------|------|---------------|
| `addmm_mul_add` | `torch.addmm` + `torch.addcmul` | speedup >= 0.9x | heuristic |
| `linear_rowscale` | `torch.compile` of the eager expression | speedup >= 0.9x | heuristic |
| `grouped_mm_swiglu` | `torch._grouped_mm`, then `torch.compile` of the SwiGLU | speedup >= 0.9x | heuristic |
| `norm_residual_norm` | `torch.compile` of the unfused module sequence | speedup >= 0.9x | heuristic |
| `moe_router_topk_align` | `router_gemm` + `moe_routing` + the `moe` slot sort (separate launches) | speedup >= 0.9x | heuristic |
| `moe_mxfp4_sort_quant` | `torch.compile` of the slot sort, MXFP4 row quantization and scale sort | speedup >= 0.9x | heuristic |
| `qk_norm_rope_kv_cache` | `torch.compile` of the eager norm, RoPE and cache scatter | speedup >= 0.9x | heuristic |
| `qk_norm_rope` | `torch.compile` of the eager norm, scale and RoPE (forward and backward) | speedup >= 0.9x | heuristic |
| `rmsnorm_gate` | `torch.compile` of the eager expression | speedup >= 0.9x | heuristic |

### Collectives (`kernels/collectives/`)

| op | reference | gate | default space |
|----|-----------|------|---------------|
| `all_reduce` | RCCL all-reduce (multi-rank main) | reports only | heuristic |
| `all_reduce_norm_residual_norm` | `all_reduce` + `norm_residual_norm` (multi-rank main) | reports only | heuristic |
| `mm_all_reduce_norm_residual_norm` | `mm` + `all_reduce_norm_residual_norm` (multi-rank main) | reports only | heuristic |

### Megakernels (`kernels/megakernel/`)

| op | reference | gate | default space |
|----|-----------|------|---------------|
| `muse_decode_monokernel` | none (no benchmark file; 4-rank layer times against the served multi-kernel chain) | none | heuristic |

`paged_prefill` covers BF16 causal GQA8 (16Q/2KV, 32Q/4KV and 128Q/16KV),
D64, 64-token shuffled pages on gfx1250, globally and with a 2048-token
window including self. The default suites include batches 1/2/4, full prefill
through 64K, Q=2K with cached-prefix KV=8K/32K, and Q=16K after a 48K/112K
prefix. Select `gfx1250_1`, `gfx1250_heads`, `gfx1250_batched`, `gfx1250_long`,
`gfx1250_prefix`, `gfx1250_chunked`, or `gfx1250_serving` with `--suite` to run
a subset. The serving suite covers Q=16K with total KV=16K/64K/128K, both
globally and with SWA2048. It calls `paged_attention_prefill` with GPU-resident
lengths and native shuffled 5-D K/V caches; it performs no cache conversion in
the operator. Long/prefix benchmarks check sampled query rows
in FP64 across every batch and head, plus finiteness of the full output. Its useful
TFLOP/s counts only QK+PV over valid attention pairs (FMA=2); masked work,
softmax and normalization are excluded. It reports GPU kernel time, excluding
host allocation/dispatch. It does not compare paged inputs with a dense-only
reference. Correctness: `pytest -s --tb=short
python/test/unit/tlx_ops/test_paged_prefill_gfx1250.py`. On shared hosts, hold
the host's GPU lock for each test or benchmark process, releasing it between
independent runs and during CPU analysis.

The direct `mm` provider has a `heuristic_config`, so its default is a single
analytically chosen config. The TorchTLX providers use Inductor's template
selection and expose `heuristic` as the suite's comparable default label. The
remaining direct providers autotune a full space on their first call, which is
minutes rather than seconds; they raise `cap_s` accordingly rather than measure
a `smoke` space no user takes. `hstu_cross_attn` defaults to `curated`, eight
forward configs picked from its 144-config `full` grid for head dims 64 and 128;
`test_autotune_drift.py` checks weekly that they still keep up with the grid.

The TorchTLX providers reach `mm`, `addmm`, and `bmm` through `torch.compile`.
They force the TLX template (`tlx_mode="force"`) and race it against the same
compile with TLX off, so `speedup > 1` is exactly "TLX would have won the
autotune under `tlx_mode="allow"`". `mm_torchtlx` covers Blackwell and MI350X;
`addmm_torchtlx` and `bmm_torchtlx` cover MI350X. They need `torch >= 2.14` for
`config.triton.tlx_mode`. A shape where Inductor emits no TLX kernel at all is
an error row, not a quiet 1.00x.

There is no vendor library for SiLU-scaled ragged attention, so `hstu_attn`
races the Triton kernel that ships today. The two are not tuned symmetrically --
the reference autotunes its full space regardless of `--space` -- which is
recorded per case as `ref_autotuned` rather than corrected for.

`flash_attn_varlen` races SDPA over the batch padded to its longest sequence
with a padding (and causal) mask -- what a torch-only caller runs -- so the
reference also computes the padded positions. The op has one fixed launch
config, so `--space` does not change it.

`flash_attn_varlen_backward` times the explicit packed backward with FP32 dQ
accumulation, the mode the TLX PyTorch provider uses, so all of its cases are
`bwd`. Its gfx950 suite holds #3775 workloads the provider admits: the two
batch-19 prefix GQA batches and one batch-768 MHA batch, with the lengths those
routes were measured on. Plan preparation, O and the LSE stay outside the timed
call. It has no reference provider.

`linear_rowscale` races `torch.compile` of the eager expression, which Inductor
lowers to cuBLAS `addmm` and one fused kernel that applies the row scale. One
fixed launch config.

`window_attn_varlen` races PyTorch's FlashAttention-2 varlen forward with the
same `window_size_left`/`window_size_right`, which computes the same rows and
keys. The op has one fixed launch config.

Ops with a backward (`flash_attn`, `hstu_attn`, `kda`) produce two cases per
shape. The backward is a different kernel at 2.5x the FLOPs, so folding it into
the forward's number would hide it. Both run by default and are reported as two
tables, `[fwd]` then `[bwd]`, under one summary and one artifact -- two
different amounts of work do not belong in one TFLOP/s column. `--fwd-only` /
`--bwd-only` skip a half.
On gfx950, `flash_attn`'s inference captures (`gfx950_2`, `gfx950_3`) time
only the forward, and its backward regression suite (`gfx950_4`) only the
backward.

## Metric report

1. Input info (varying between ops), e.g. for mm:
   `((), {'dtype': 'bf16', 'strides': '[[32768, 1], [12800, 1]]', 'M': '2304', 'N': '12800', 'K': '32768'})`
2. Core metrics: ref GPU (TFLOP/s), TLX GPU (TFLOP/s), GPU speedup, compile time
3. Additional stats: samples, CV%, p50, p95, p99 (all based on TFLOP/s)
4. Separate ref/TLX CPU submission cost (microseconds)
5. Op-specific columns, if the op declared any (see below)
6. status: ok/pip/noisy/error/...
7. best config: the config each autotuned kernel the case launched actually ran,
   abbreviated (`BM=` for `BLOCK_M`/`BLOCK_SIZE_M`, `w`/`s` for warps/stages).
   With a single-config space that is the shape-picked config; otherwise it is
   the autotune winner. An op launching several autotuned kernels gets one entry
   per kernel, `name: config` separated by `|`; a kernel that is not autotuned
   reports `-`. Recorded by the harness, so every op has the column.

The raw artifact and published summary also retain an `autotune` list per case.
Each entry identifies the kernel, preparation or warmup phase, runtime cache key,
selected compiler options and selection type: `tuned`, `cached`, `fixed` or
`unobserved`. The config includes launch options such as CTA count and register
caps, not just the compact best-config label. `ir_override` records only whether
an override is present, never its private file path.
`selected_by_case` names the case whose tuning was observed; it is null for an
unknown origin, such as an existing disk cache or tuning in the cold-compile
pass outside this recorder. Candidate `timings_ms` are copied only from a genuine
tuning event. Cached cases never repeat an earlier case's timings as new
measurements. Non-finite candidate values are null, not zero. This recorder is
removed before correctness checks and performance timing. A recording failure
adds an `unobserved` entry with a `recording_error` type, without discarding the
performance measurement. Older artifacts have no decision records.

### Common vs op-specific metrics

Everything in 2 and 3 is common and identical for every op: an op is normalised
onto them by supplying a `flop_count`, which is what makes a `speedup` or a `CV`
comparable across `mm` and `flash_attn`.

Anything else is one of two things, and which one decides where it goes:

- **What the run was asked for** -- shape, dtype, `causal`, direction, the
  seqlen distribution. These are inputs you chose, so they belong in `Case`:
  in `shape`, rendered by the op's own `label()`, which is the `input` column.
  `direction` is the one that is a real `Case` field, because it changes the
  FLOP count and has to reach the artifact key.
- **What the run found out** -- which SDPA backend torch dispatched, how many
  tokens a ragged batch actually carried, a rate that needs the measured mean.
  These go in `Result.extra`, a free-form JSON dict. They are artifact-only by
  default; an op puts one in the table by naming it in `EXTRA_COLUMNS`.

Today: `flash_attn` shows `ref_backend` (a 1.4x over `math` is a broken
benchmark, a 1.4x over cuDNN is a result), `hstu_attn` shows observed `tokens`,
`kda` shows `mtokens_per_s`, `mm` has none.

error: break, accuracy error
pip: speedup < 0.9, or TFLOP/s under an op's absolute floor when it has no
     reference, or compile time over that op's cap (2 min default; the ops with
     no heuristic raise it, see above)
noisy: CV% > 3%
ok: everything else

Only `error` fails the run. `pip` and `noisy` are reported and published; the
nightly regression detector tracks throughput over time.

A benchmark may set `REFERENCE_GATE = False` when its reference validates the
same numerical result but does not use an equivalent storage or instruction
contract. The harness still measures and reports the ratio, while only
correctness, compile time, and noise affect that run's status.

## How a call is timed

`gpu_events` is the default and the kernel-performance verdict metric.
The calls run back to back behind a GPU gate that gives the host a head start.
After queuing each call, the harness checks that the GPU has not yet reached
that call's start event, which proves the whole call was queued before its
timed work began, so no host gap is inside the sample. A GPU-bound call passes
even after the launch queue fills (CUDA stops accepting work at about 1024
pending operations), because the GPU stays behind the host.

The check is sufficient, not necessary: a call that fails it is uncertified,
not proven to contain a gap. It also assumes the op keeps its GPU work on the
current stream; work on a side stream that does not wait for the start event
would go unseen.

If any call fails the check, the run is discarded and retried once behind a
gate four times longer, which absorbs a one-off host stall. If that run also
fails, the host cannot stay ahead of the GPU and the harness takes the samples
in batches of up to 100 calls, each small enough to be fully queued before the
GPU starts. The result then carries a note such as `tlx: timed in batches of
up to 100 calls`. A batch that fails is retried at half the size with four
times the gate duration. After four failed batches in a row the case reports
an error; uncertified samples never produce a performance verdict. A call that
waits on the timed stream from the host, for example by reading a tensor the
stream writes with `.tolist()`, fails every check.

Keep the continuous run as the default. On B200 a compute-bound kernel runs at
the power cap with the SM clock well below its lock, and pauses between batches
let the clock recover, so batched samples of the same kernel read up to 8%
faster. For the same reason, a speedup between a batched provider and a
continuous one mixes two load patterns, which is what the note flags.

Both TLX and the reference clear the same benchmark cache before every timed
call. Timing includes all device work in the operation, including multiple
kernel launches, but excludes host submission gaps. It does not change the
operation's autotuning policy or reselect configurations with GPU-event timing.

CPU submission costs are collected separately for both providers. CPU time
must not be subtracted from event latency or added to it: these intervals can
overlap.

The legacy `--latency-measure-mode wallclock` spelling remains accepted, but
measurements always use GPU events. The artifact records
`latency_mode="gpu_events"`, the requested legacy mode, and the common
cold-cache policy.

Schema version 4 stores GPU throughput in `tlx`/`ref` and the GPU throughput
ratio in `speedup`. CPU submission cost is `tlx_host_us`/`ref_host_us`.
Earlier artifacts used eager throughput in `tlx`/`ref` by default, so their
headline ratios must not be compared directly with version 4 GPU ratios.
Every artifact carries `schema_version`; readers must pass it through
`require_schema`, which rejects any other version. There is no conversion:
version 3 never recorded GPU-event timing, so the only backfill is to re-run
the suite at version 4.

GPU-event timing is not a profiler. There is no per-kernel breakdown here; use
`ir-debugging` or nsys for that.

## Compile time

The compile column is a real first call: a fresh Triton cache, so nothing is
reused. For `mm` that is under a second and every case pays it. For the ops with
no heuristic it compiles their whole autotune space -- `hstu_attn` is 48 forward
configs -- which per case is most of the suite's runtime, spent re-answering a
question that is not per-shape. Those ops sample it instead: one case per
direction, the rest report `-` and are not gated on compile.

For TorchTLX FlexAttention, first use includes Inductor graph compilation and
CUDA graph capture on every architecture. This happens during preparation;
the adapter reports that cost instead of timing a graph replay as compilation.
Artifacts identify it as `cold_start_scope=inductor_graph_compile_and_capture`.

`--cold-compile {all,first,none}` overrides. `all` is the honest per-case
reading and what to use when compile time is what you are investigating.

Stats are computed on per-iteration TFLOP/s, not converted from latency. So the
percentiles ascend: p99 is the best case, `min` (artifact only) the worst.

speedup = TLX / ref. >1 means TLX is faster.

GPU latency can be recovered from `flop_count / TFLOP/s`, both in the artifact.
`tlx_host_us` and `ref_host_us` stay in microseconds; they measure CPU submission.

## Tests

- `test_harness.py` — `_harness` unit tests. No GPU, ~3s.
- `test_ops_perf.py` — pytest front end over each `bench_<op>.py`. Real kernels,
  minutes. CI's junitxml comes from here.

`pytest .` runs both, so it starts a benchmark.

With an editable install (`pip install -e .`), plain `pytest` works. Against a
separately installed wheel, add `--import-mode=importlib`; otherwise
`python/conftest.py` puts `python/` on `sys.path` and `import triton` loads the
source tree instead of the wheel. Use a wheel built from the same commit as the
checkout, or tests that need newer `triton.tlx.ops` code fail.

## shapes

1. Synthetic (general): hardware-agnostic shapes included in L1.
2. Focus suites: production-derived shape groups. L1 covers their union; L2
   selects only the running host's default group.

By default, an L2 run uses the suites in the op's `DEFAULT_SUITES` entry for
the selected GPU. `--suite NAME` overrides the default; repeat it to combine
suites. Suites are hardware-agnostic but belong to exactly one op. Selected
suite names are recorded in the JSON artifact. `--synthetic` selects the L1
list instead and cannot be combined with `--suite`. An empty architecture
default records that no production-derived L2 suite is available yet; pytest
reports that operator as skipped rather than substituting synthetic shapes.

List an op's suites without selecting a GPU or starting a benchmark:

```bash
python python/test/tlx_benchmark/bench_mm.py --list-suites
python python/test/tlx_benchmark/bench_mm.py --list-suite gfx942_all
```

Each entry carries its own strides and dtype, so there is no dtype
cross-product. Strides, not a row/col flag: a leading stride wider than the row
is a padded slice, and 0 is a broadcast.

Shape definitions live in `tlx/ops/kernels/<op>/_shapes.py`: a typed shape,
`SYNTHETIC`, `FOCUS_SUITES`, `DEFAULT_SUITES`, `FOCUS`, and the deduplicated
`CORRECTNESS_SHAPES` union used by L1. Architecture implementation modules do
not own or re-export benchmark shapes. A package containing several public
operators uses one shape module per operator, as KDA does with
`_shapes.py`, `_prefill_shapes.py`, and `_decode_shapes.py`.

Leaf focus suites use `<arch>_<request-index>` names such as `gfx950_1`. When
an architecture selects multiple captured requests, its default is an
`<arch>_all` suite that includes those leaves. A suite may be selected by more
than one architecture; the architecture in its name records its origin, not an
execution restriction.

## Adding an op

Write `tlx/ops/kernels/<op>/_shapes.py` with a typed shape, `SYNTHETIC`, one or
more `FocusSuite` values, a `DEFAULT_SUITES` mapping, a `FOCUS` registry,
`CORRECTNESS_SHAPES`, `inputs()`, `flops()`, and `label()`. Then add a
`bench_<op>.py` with the adapter names and one line of wiring:

```python
OP = "<op>"                    # catalog op name
REF_NAME = "..."               # what ref_fn is; "" when there is none
EXTRA_COLUMNS = ()             # ((header, Result.extra key), ...)
SHAPE_SUITES = FOCUS           # the op's FocusRegistry

def cases(synthetic=False, suites=None) -> list[Case]: ...
def prepare(case, space) -> Prepared: ...   # operands + closures + flop_count

supported, default_json, run, main = driver.bind(sys.modules[__name__])
```

Optional: `DEFAULT_SPACE` (defaults to `"heuristic"`), `COLD_COMPILE` (defaults
to `"all"`), and `annotate(result)`, a post-measurement hook for a metric that
needs the measured mean.

`Prepared.tlx_fn`/`ref_fn` must not allocate -- they are called hundreds of times
inside the measured window. Build the tensors in `prepare` and capture them.
`test_ops_perf.py` picks the new file up automatically.

`bench_norm.py` covers the GEO plain, saved-state, MXFP8, MXFP4, NVFP4,
fused/jagged and softmax requests, and on gfx950 the forward RMSNorm (`norm_fwd`
with `norm='rms'`). It replays CUDA graphs for both providers;
quantized cases report latency without a torch quantization speedup.

### BF16 paged decode on gfx1250

`bench_paged_decode.py` exercises `tlx.ops.paged_attention_decode`: BF16
GQA8 (16Q/2KV, 32Q/4KV and 128Q/16KV), head dimension 64, 64-token shuffled pages,
causal query lengths 1, 7 and 8, global attention and a 2048-token window
including self. `gfx1250_primary` covers 16Q/2KV, batches 1/8/32/128 and
contexts 2K/8K/16K/32K; `gfx1250_heads` repeats that matrix at 32Q/4KV and
128Q/16KV. `gfx1250_mixed` covers batches 8/32/128 with mixed, unaligned KV
lengths through 8K/32K, across all three head counts. `gfx1250_intermediate`
covers 16Q/2KV, batches 12/24, query lengths 1/7/8 and global contexts
4K/8K/16K with uniform and mixed lengths. `gfx1250_sbd` adds seven-token
drafting, eight-token verification, and contexts through 128K across all
three head counts. These five suites run by default and use
AITER-packed 5-D caches. `gfx1250_extended` adds 16Q/2KV,
batches 2/16/64/256 and contexts 4K/16K/64K. `gfx1250_4d` repeats the primary
matrix with standard `[blocks, heads, page, dim]` caches. Mixed-length useful
FLOPs count each sequence's actual visible keys, not the context bound.

```sh
python python/test/tlx_benchmark/bench_paged_decode.py --suite gfx1250_primary
python python/test/tlx_benchmark/bench_paged_decode.py --suite gfx1250_heads
python python/test/tlx_benchmark/bench_paged_decode.py --suite gfx1250_mixed
python python/test/tlx_benchmark/bench_paged_decode.py --suite gfx1250_intermediate
python python/test/tlx_benchmark/bench_paged_decode.py --suite gfx1250_sbd
python python/test/tlx_benchmark/bench_paged_decode.py --suite gfx1250_extended
python python/test/tlx_benchmark/bench_paged_decode.py --suite gfx1250_4d
pytest -s --tb=short python/test/unit/tlx_ops/test_paged_attn_gfx1250.py
```

On shared hosts, hold the host GPU lock for the whole process. GPU measurements
include both partition and reduction kernels, using preallocated output and
workspace. Allocation, cache packing, host dispatch and reference gathering
are excluded. Useful FLOPs count QK + PV over visible attention pairs (FMA=2),
excluding masks, softmax and normalization. Every output element is checked
against independent FP64 attention, with relative RMS < 0.005 and elementwise
atol/rtol 0.025. No dense-versus-paged speedup is reported by this benchmark.

For allocation-free inference and HIP graph capture, allocate output and
workspace once with matching plan arguments, warm up, then capture or replay:

```python
import torch
from triton.tlx.ops import paged_attention_decode, paged_attention_decode_workspace

# q: [batch * query_length, 8 * kv_heads, 64], all BF16.
# k/v: [blocks, kv_heads, 64, 64], all BF16.
# lengths: int32 [batch]; table: int32 [batch, capacity_pages].
workspace = paged_attention_decode_workspace(
    q, k, v, table, query_length=8, sliding_window=2048, max_context_len=32768)
out = torch.empty_like(q)
paged_attention_decode(
    q, k, v, lengths, table, query_length=8, sliding_window=2048,
    max_context_len=32768, out=out, workspace=workspace)
```

Lengths include the current query tokens. A query before key zero, or a
zero-length sequence, produces zero. Inputs must be contiguous on one GPU;
cache pointers must be 16-byte aligned. Used page IDs and device lengths must
be valid; the operator does not copy metadata to the CPU. `max_context_len`
defaults to table capacity and is limited to `2**31 - 32768`. It bounds device
lengths even for sliding windows. Separate concurrently executing graphs or
streams must use separate output and workspace storage, disjoint from inputs.
Workspace capacity and the launch grid are fixed by batch, KV head count,
query length, context bound and window. Large-capacity plans use device lengths
to bound active split and merge work, so shorter requests can reuse the same
captured graph and workspace.
Q and visible K/V must be finite and produce finite FP32 accumulations.
The operator is forward-only; it accepts grad-enabled input tensors under
`torch.no_grad()`.

The BF16 kernels read batch size from the launch grid and take block-table
width and physical cache size as runtime arguments. Query length, layout,
tile sizes, pipeline choices and split policies remain specialized. Shapes
that select the same plan can reuse a binary. The adaptive split policy for
global q7/q8 still depends on batch size, so varying batches can select
different specializations. Warm the expected plans before graph capture or
latency-sensitive traffic. Changing only device lengths or page IDs reuses
the compiled kernels. `query_length` accepts host integers and CPU integer
tensors; device tensors are rejected before reading their value, including
during graph capture.

A host-dispatch sweep of batches 1–128 with 16Q/2KV, packed caches and a 128K
context bound selects 11 q1/global, 4 q1/window, 47 q8/global and 7 q8/window
constexpr plans, versus 128 each before this change. Varying physical cache
size alone from 64 to 128 pages selects one plan instead of 65. These are
dispatch-key counts; a GPU regression also checks that three different
batch/table/cache shapes actually reuse one compiled kernel.

For large global graph capacities, inactive speculative splits exit before
loading Q or initializing attention accumulators. q1 retains its overlapped Q
load and neutral stores: exiting beyond its merge tile added up to 0.25 us
(4.5%) in repeated short-request measurements with a 128K graph bound.
The packed speculative prefetch ring fuses each K/V pair into one TDM copy
using disjoint warp pairs; its waits count fused copies. Short partitions
and one-warp q1 retain separate copies because broad fusion regressed the
short-partition measurements.

The final review changes were compared with PR head `4fa7696d5` on gfx1250
using the `c67b03ad` compiler (native compiler sources are unchanged at the
merged main `0ce9e359`). Both variants shared input/output/workspace addresses.
The 96-case sweep covered q1/7/8, both cache layouts, 2/4/16 KV heads,
global/window attention and 128K graph capacities with short/mixed lengths.
All outputs passed the FP64 check, including poisoned-workspace replay.
Old/new latency geomeans were 1.002x warm and 1.002x after a 1GiB cache flush:
effectively parity. The largest latency increases were 1.8% warm and 4.5%
flushed. At batch 1, q1 with a 128K bound and actual lengths 64/1025/8193
took 4.43/4.84/5.93 us versus 4.41/4.82/5.93 us before the changes.

A historical comparison against the fastest available matched provider from
[AITER #8129](https://github.com/ROCm/aiter/pull/8129) at `89f89101`, using the
pinned October 30 compiler, covered 317 cases. Speedup is AITER latency divided
by TLX latency; the table reports geometric means. These describe the kernel
before the review changes (PR head `4fa7696d5`); they do not measure the
current compiler or revised pipeline.

| Query / attention | Cases | Warm speedup | Cache-flushed speedup | Losses, warm / flushed |
| --- | ---: | ---: | ---: | ---: |
| q1, global and window | 68 | 1.77x | 1.48x | 0 / 0 |
| q7/q8, global | 127 | 1.58x | 1.49x | 9 / 9 |
| q7/q8, window 2048 | 122 | 1.10x | 1.06x | 40 / 40 |
| All | 317 | 1.41x | 1.30x | 49 / 49 |

All 49 losses are speculative decode, including 40 windowed cases. The worst
speedup is 0.74x warm and 0.71x cache-flushed; 24 warm cases are below 0.90x.
Windowed speculative decode remains a performance gap despite the overall
geometric-mean gain.
