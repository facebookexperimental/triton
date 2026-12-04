# FLUX.2 grouped GEMM reference and benchmark tools

This branch establishes a reproducible BF16 group-count-one control for
FLUX.2-dev DiT, batch1,1280×720,TP1/SP1. It contains the measured reference,
source-derived invocation inventory, correctness/graph timing harness, ATT
normalizer, raw timing samples, GPU pre/post checks and reports.

## Source and runtime pins

`references/gfx1250_bf16.py` is the byte-identical private BF16 specialization
used in the completed campaign. It derives from
`third_party/tlx/ops/kernels/grouped_gemm/gfx1250.py` at
`2b6413c49ccfea09fd87c0eec8636f0fd7eb9c00`; `references/bf16-dtype.patch`
records its datatype-only changes. SHA256:
`491262080a139d64d1ef49d4ffa2f35cd270cee664d30f06cb57974573d60073`.

It is an explicit benchmark reference, loaded into the TLX package namespace
by `bench_grouped_gemm.py`. Public BF16 dispatch is not registered by this
checkpoint. Future implementation changes should continue in the existing
grouped GEMM architecture and retain this file as the measured control.

The validated compiler is Triton3.9.0+fb at
`c3d9acacf154a962410450c95059053eba385a6c`, native library SHA256
`4f0ea0ae81ce4c583cfc567efab80021573db8f77788f056695a3f6d8958864d`.
Runtime: Torch2.12.0+rocm10.1.0,HIP7.16.26385,AITER
`da5345189b300210f24b5668e4abdbacf2009946`,FlyDSL0.5.3. Reproducing an
experiment requires these execution pins, even if the checkout/compiler
development branch later advances.

## Compile and run

The runtime environment must provide Torch, the pinned TLX Triton package and
AITER. The source file lives in this checkout; the loader preserves the
package-relative catalog import without installing the reference as a public
operation.

CPU-only compile example:

```sh
ROCR_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= python tools/flux2/bench_grouped_gemm.py \
  --source tools/flux2/references/gfx1250_bf16.py --dtype bf16 \
  --provider grouped --case single_input --mode compile \
  --output data/flux2/offline/single_input.json
```

GPU runs belong on the authorized target, after host GPU activity/process
checks and under its shared lock/run guard. Use one visibility mask and verify
the physical PCI identity. The completed benchmark used the stable256-CU
MI450 at `0001:01:00.0`; the development192-CU host was correctness-only.

Example command inside that target's validated environment:

```sh
env -u HIP_VISIBLE_DEVICES -u CUDA_VISIBLE_DEVICES \
  ROCR_VISIBLE_DEVICES=0 BENCHMARK_EXPECTED_BDF=0001:01:00.0 \
  python tools/flux2/bench_grouped_gemm.py \
    --source tools/flux2/references/gfx1250_bf16.py --dtype bf16 \
    --provider grouped --case text_qkvo --mode benchmark \
    --output data/flux2/results/grouped-text_qkvo-benchmark-pass0.json
```

Use `--provider aiter` for the paired AITER measurement. AITER must be available
on Python's module path. Inventory cases use SGLang's tile-M policy; the legacy
`--shape input|output` selection retains the original256-row control.
`--mode correctness` runs the three eager numerical checks; `benchmark` adds
hot graphs and post-timing validation. `capture` selects matching dispatch7
after correctness and warmup, for an external rocprofv3 capture command.

Group count1, cluster1, native BF16 output, FP32 accumulation and canonical
physical weights[N,K] are fixed. Grouped K128 image embedding is unsupported;
the harness records that outcome without padding or fallback substitution.
The five M1 cases are direct kernel diagnostics, not SGLang fallback timings.

## Regenerate the report

Matplotlib is needed only with `--plots`. The archived evidence root has the
same `results/` and `health/` layout expected by the pairwise summarizer:

```sh
python tools/flux2/summarize_gemm_pairs.py \
  docs/gfx1250-grouped-reference/evidence/pairwise-r1 \
  --markdown docs/gfx1250-grouped-reference/pairwise-results.md \
  --plots docs/gfx1250-grouped-reference/plots/pairwise-r1 \
  --inference-steps 50
```

The summarizer requires the pinned source/compiler, stable256-CU PCI identity
and successful pre/posthealth for each accepted process. Six independent AB/BA
pairs make a complete shape. The result JSON retains every process-pair ratio;
plots show the six-process range, not confidence intervals. Invocation counts
are per DiT forward and scale by the specified inference-step count, assuming
one forward per step and no additional CFG forward. Production-eligible rows
are ranked by AITER latency×calls; conditioning diagnostics are listed separately.

`compare_gemm_att.py` normalizes decoded ATT to equal issued matrix work and
excludes the first/last K panel of **each output tile**. That matters for
persistent waves: excluding only the wave ends would mix tile transitions
into the interior K-loop statistics. Grouped256-square uses256 WMMAs per
wave/K128 panel; AITER256-square uses128; AITER128×256 uses64. Supply the
actual geometry and reject incomplete/truncated tile counts.

See the [completed report](../../docs/gfx1250-grouped-reference/analysis/pairwise-r1.md)
and [smaller-shape analysis](../../docs/gfx1250-grouped-reference/analysis/underfilled-shapes.md).
