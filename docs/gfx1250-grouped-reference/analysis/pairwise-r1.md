# FLUX.2 BF16 grouped GEMM versus AITER: completed pairwise report

All 15 supported shapes completed six AB/BA pairs: 180 benchmark processes, each with eager/graph correctness and successful host pre/posthealth. Grouped wins every pair on 6 shapes; AITER wins every pair on 9; 0 have mixed pair outcomes.

The two priority shapes confirm the small grouped advantage seen in the initial screen. The fixed 256-square grouped configuration also exposes the cost of underfilled grids on smaller projections. Use the per-shape measurements to choose dispatch and future experiments; do not generalize the two large-shape result to all GEMMs.

## Production-eligible comparisons

Sorted by measured AITER latency × invocations per DiT forward. Model-run counts use the documented50-step recipe, with one DiT forward per step and no extra CFG forward. TLX means the BF16 grouped specialization.

| Projection | M×N×K | Calls/DiT | Calls/50-step run | AITER time/DiT ms | TLX µs / TFLOP/s | AITER µs / TFLOP/s | TLX speedup | Six-pair range |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| single_input | 4112×55296×6144 | 48 | 2400 | 57.255 | 1155.01 / 2419.0 | 1192.82 / 2342.4 | 1.033× | 1.029–1.034× |
| single_output | 4112×6144×24576 | 48 | 2400 | 25.820 | 523.60 / 2371.6 | 537.92 / 2308.5 | 1.029× | 1.024–1.036× |
| image_ff_input | 3600×36864×6144 | 8 | 400 | 5.639 | 684.56 / 2382.2 | 704.91 / 2313.4 | 1.028× | 1.014–1.033× |
| image_qkvo | 3600×6144×6144 | 32 | 1600 | 4.112 | 127.25 / 2136.0 | 128.49 / 2115.3 | 1.010× | 1.006–1.016× |
| image_ff_output | 3600×6144×18432 | 8 | 400 | 2.972 | 367.15 / 2220.8 | 371.47 / 2195.0 | 1.013× | 1.003–1.015× |
| text_ff_output | 512×6144×18432 | 8 | 400 | 1.070 | 161.30 / 719.0 | 133.76 / 866.9 | 0.830× | 0.822–0.843× |
| text_qkvo | 512×6144×6144 | 32 | 1600 | 1.067 | 53.90 / 717.1 | 33.34 / 1159.3 | 0.619× | 0.617–0.620× |
| text_ff_input | 512×36864×6144 | 8 | 400 | 1.020 | 125.81 / 1843.4 | 127.45 / 1819.8 | 1.014× | 1.004–1.022× |
| context_embed | 512×6144×15360 | 1 | 50 | 0.110 | 135.17 / 714.9 | 109.95 / 879.0 | 0.812× | 0.804–0.823× |
| final_projection | 3600×128×6144 | 1 | 50 | 0.031 | 50.28 / 112.6 | 31.29 / 181.0 | 0.622× | 0.620–0.624× |

Speedup is median(AITER_latency/grouped_latency) within matched process pairs; above1 favors grouped. Provider latency is the median of six process medians, each from 21 GPU-event rounds. The ratio of provider medians need not exactly equal the median paired ratio.

Weighting the ten production-eligible shapes by their 194 calls gives grouped **97.27 ms** versus AITER **99.10 ms**, a 1.019× speedup (1.85% lower latency) in the isolated hot-kernel sum. This excludes the image-embedding fallback and conditioning fusion, CPU launch work, other kernels and full-model weight rotation. It is not an end-to-end DiT latency measurement.

Call-weighted differences for the ten eligible shapes (positive means grouped saves time):

| Projection | Grouped saving per eligible DiT kernel sum |
|---|---:|
| single_input | +1.8148 ms |
| single_output | +0.6872 ms |
| image_ff_input | +0.1628 ms |
| image_ff_output | +0.0346 ms |
| image_qkvo | +0.0399 ms |
| text_ff_input | +0.0130 ms |
| text_ff_output | -0.2203 ms |
| text_qkvo | -0.6579 ms |
| context_embed | -0.0252 ms |
| final_projection | -0.0190 ms |

This separates the frequent large-shape gains from the smaller-grid regressions; the values are isolated hot-kernel contributions.

## Conditioning diagnostics

SGLang keeps these M1 linears on its existing fallback. Direct AITER/grouped measurements establish standalone kernel behavior; they do not compare against surrounding torch.compile fusion. The grouped kernel issues 256 times useful matrix work at M1, while the selected AITER128-row tile issues 128 times useful work.

| Projection | M×N×K | Calls/DiT | Calls/50-step run | AITER time/DiT ms | TLX µs / TFLOP/s | AITER µs / TFLOP/s | TLX speedup | Six-pair range |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| double_modulation | 1×36864×6144 | 2 | 100 | 0.107 | 61.75 / 7.3 | 53.70 / 8.4 | 0.868× | 0.865–0.875× |
| time_guidance_output | 1×6144×6144 | 2 | 100 | 0.059 | 49.61 / 1.5 | 29.72 / 2.5 | 0.599× | 0.598–0.599× |
| single_modulation | 1×18432×6144 | 1 | 50 | 0.049 | 57.36 / 3.9 | 48.84 / 4.6 | 0.851× | 0.848–0.865× |
| final_modulation | 1×12288×6144 | 1 | 50 | 0.037 | 52.53 / 2.9 | 37.44 / 4.0 | 0.713× | 0.706–0.755× |
| time_guidance_input | 1×6144×256 | 2 | 100 | 0.008 | 5.34 / 0.6 | 4.11 / 0.8 | 0.768× | 0.763–0.775× |

Image embedding 3600×6144×128 remains unsupported by the grouped depth-2 K128 pipeline. No K padding, datatype conversion or fallback substitution was used to hide that gap.

## Geometry and interpretation

Grouped uses 256×256×128, four waves2×2, two TDM input slots, K32 operand fragments, dedicated two-slot32×256 output staging, within-group cross-tile prefetch, chunk2 XCD mapping and min(256,tile count) persistent programs. Cluster size1 and multicast off are fixed.

AITER uses the actual SGLang tile-M policy:256 if the256-square grid has at least256 tiles, otherwise128; N256,K128,depth2,eight waves2×4, interleave and split-K1. Both use group-M4, FP32 accumulation, BF16 output and preallocated outputs. There is no output-conversion kernel.

For the large256-square comparisons, grouped has one-third less nominal LDS operand-fragment delivery per issued matrix FLOP and fewer TDM posts per unit of work. Persistence can amortize tile startup and prefetch later tiles. It trades those benefits for a larger per-wave register footprint and register-MSB selection overhead.

On512×6144 text/context grids, grouped launches 48 programs; AITER128×256 launches 96 workgroups. Final projection has 15 grouped programs versus 29 AITER workgroups, and both waste half a256-column tile. These geometry differences are plausible explanations for the shape-dependent results, not measured causal contributions. Fresh grouped ATT, cache/LDS traffic counters and controlled ablations are still required to assign the differences to individual mechanisms.

Correctness support does not imply this fixed tile is the fastest dispatch for every supported shape. Preserve the large-shape configuration as a control; evaluate smaller tiles/program counts and handoff costs separately for underfilled shapes. No new optimization is promoted by this reference comparison.

## Correctness, timing and stability

All 180 benchmark processes passed three synchronized NaN-initialized eager calls against full GPU FP32 references and CPU FP64 spots, plus graph equality and final numerical checks. Maximum recorded normalized RMS error is 0.001677; maximum scaled peak error is 0.003449, below BF16 limits 0.008 and0.02. The prior development screen also passed all15 grouped shapes.

Each graph contains five calls;21 GPU-event rounds warm the same provider graph before its timed replay. Providers run in separate processes, with grouped→AITER on even passes and AITER→grouped on odd passes. Tables/tensors remain alive and allocation is outside timing. This is order-balanced pairing, not interleaved providers within one process or cold-cache timing.

Host GPU process/activity and PCI checks run before/after each process, with a shared GPU lock and new-error checks in the GPU run wrapper. Only records with passing posthealth enter the paired report. The final idle/driver check and service completion record are preserved with the artifacts.

## Reproduction and artifacts

Stable host heliosr-1b114-d04-1.mnb.dcgpu, physical GPU0 0001:01:00.0,256 CUs, gfx1250. Torch 2.12.0+rocm10.1.0,HIP 7.16.26385,Triton 3.9.0+fb; pinned compiler c3d9acacf154a962410450c95059053eba385a6c. Grouped source 2b6413c49ccfea09fd87c0eec8636f0fd7eb9c00 plus private BF16-only type patch; AITER da5345189b300210f24b5668e4abdbacf2009946. Inputs use seed42, canonical A[M,K], physical weights[N,K], row-major BF16 output, no bias. CPU memory binding is node 0.

The first queue attempt restored recovery −1/halt 0 but stopped before GPU work because the user service could not access Docker. The corrected runner uses sudo only for the owned container; its smoke and benchmark run follow idle checks. No power action was performed for this campaign.

Raw process medians and event samples, correctness, health, configs, source/hash manifests, service logs and paired ratios: `data/flux2-gfx1250/grouped-gemm/pairwise-r1/`.

[Full results table](../pairwise-results.md) · [Campaign protocol](../pairwise-campaign.md) · [Source/ISA comparison](../aiter-comparison.md).

Per-shape completed throughput plots:

- [single_input](../plots/pairwise-r1/single_input.png)
- [single_output](../plots/pairwise-r1/single_output.png)
- [image_ff_input](../plots/pairwise-r1/image_ff_input.png)
- [image_ff_output](../plots/pairwise-r1/image_ff_output.png)
- [image_qkvo](../plots/pairwise-r1/image_qkvo.png)
- [text_ff_input](../plots/pairwise-r1/text_ff_input.png)
- [text_ff_output](../plots/pairwise-r1/text_ff_output.png)
- [text_qkvo](../plots/pairwise-r1/text_qkvo.png)
- [context_embed](../plots/pairwise-r1/context_embed.png)
- [final_projection](../plots/pairwise-r1/final_projection.png)
- [time_guidance_input](../plots/pairwise-r1/time_guidance_input.png)
- [time_guidance_output](../plots/pairwise-r1/time_guidance_output.png)
- [double_modulation](../plots/pairwise-r1/double_modulation.png)
- [single_modulation](../plots/pairwise-r1/single_modulation.png)
- [final_modulation](../plots/pairwise-r1/final_modulation.png)

![Paired speedups](../plots/pairwise-r1/overview.png)
