# Full FLUX.2 BF16 grouped GEMM coverage campaign

Evaluate the existing private BF16 grouped specialization against pinned AITER
for all16 unique dense shapes in FLUX.2-dev DiT, batch1,1280×720,TP1/SP1.
This inventory excludes the Mistral text encoder, VAE, other checkpoints,
resolutions and parallel configurations. No new optimization is introduced.

Status: stable-host timing prepared; queues paused for a possible external
power cycle. Recheck boot identity, driver settings and healthy idle hardware
before requeueing. A bounded local watcher will requeue only after a changed
boot, recovery-enabled idle GPU, pinned source/compiler checks and a successful
correctness-gated smoke. It performs no driver or power actions.
The stable GPU remains at100% activity without resident processes after
previously recorded faults. All37 development correctness processes passed:15 grouped,16 direct AITER
and6 F.linear proxies, with successful posthealth. Grouped15 eligible shapes
also compile without scratch spills within320KiB LDS. Development-host work
is correctness only; no
performance numbers from that host enter this report. Fresh all-shape timings
are pending. Prior two-shape results are in [results](results.md).

| Projection | M×N×K | Calls/DiT | Grouped eligibility | AITER tile M on stable host | SGLang reference route |
|---|---|---:|---|---:|---|
| single_input | 4112×55296×6144 | 48 | Correctness passed | 256 | aiter-tdm |
| single_output | 4112×6144×24576 | 48 | Correctness passed | 256 | aiter-tdm |
| image_ff_input | 3600×36864×6144 | 8 | Correctness passed | 256 | aiter-tdm |
| image_ff_output | 3600×6144×18432 | 8 | Correctness passed | 256 | aiter-tdm |
| image_qkvo | 3600×6144×6144 | 32 | Correctness passed | 256 | aiter-tdm |
| text_ff_input | 512×36864×6144 | 8 | Correctness passed | 256 | aiter-tdm |
| text_ff_output | 512×6144×18432 | 8 | Correctness passed | 128 | aiter-tdm |
| text_qkvo | 512×6144×6144 | 32 | Correctness passed | 128 | aiter-tdm |
| context_embed | 512×6144×15360 | 1 | Correctness passed | 128 | aiter-tdm |
| image_embed | 3600×6144×128 | 1 | Unsupported: only one K128 panel | 256 | existing-fallback |
| final_projection | 3600×128×6144 | 1 | Correctness passed | 128 | aiter-tdm |
| time_guidance_input | 1×6144×256 | 2 | Correctness passed | 128 | existing-fallback |
| time_guidance_output | 1×6144×6144 | 2 | Correctness passed | 128 | existing-fallback |
| double_modulation | 1×36864×6144 | 2 | Correctness passed | 128 | existing-fallback |
| single_modulation | 1×18432×6144 | 1 | Correctness passed | 128 | existing-fallback |
| final_modulation | 1×12288×6144 | 1 | Correctness passed | 128 | existing-fallback |

## Comparison protocol

Grouped retains256×256×128, four waves2×2, depth2, cross-tile prefetch on,
two dedicated C slots, group-M4, chunk2 XCD mapping, cluster1, multicast off.
Its wrapper caps persistent programs at min(256,output tile count). No input
padding, conversion or kernel substitution is used. Fifteen shapes satisfy
this schedule's host contract. Eligibility does not imply GPU correctness.
Image embedding K128 is explicitly unsupported; do not bypass the two-panel
pipeline contract or physically pad K to make it appear supported.

AITER uses gemm_a16w16_tdm with N256,K128,depth2,eight waves2×4,interleave,
group-M4,split-K1. Match SGLang's tile-M heuristic:256 when its256-square grid
has at least the target CU count, otherwise128. This differs from forcing
AITER256-square on every small case. Record the actual target and configuration.

Direct AITER is also tested on the six shapes SGLang leaves on its existing
fallback: image embedding and five M1 conditioning shapes. These measurements
are diagnostic, not production-dispatch AITER baselines. Include standalone
BF16 torch.nn.functional.linear measurements for those six shapes. That proxy
excludes torch.compile fusion with surrounding modulation/activation work;
its timing cannot establish an end-to-end replacement benefit. Grouped and
AITER use preallocated outputs; F.linear follows its allocating interface.

For every supported case/provider, run three synchronized eager calls against
full FP32 reference and independent CPU FP64 spots. Preallocated outputs are
NaN-initialized. Check finite native BF16 output, repeat determinism, and graph
output before/after timing. Any numerical or GPU-health failure prevents
acceptance and stops the current batch for attribution.

Stable performance: six independent processes per shape/provider, alternating
AB/BA provider order (reverse the three-provider order for fallback cases),
five calls/graph,21 GPU-event rounds, with an untimed warm replay before each
sample. Report process medians and spread, useful TFLOP/s and latency ratios.
Keep all table/tensor allocations alive and outside grouped/AITER timing.
These are hot-cache measurements, not rotating weights or full-model timing.
Retain host utilization/process checks, visibility and physical PCI mapping
before/after each process and new-error checks through the GPU run wrapper.

## Work and expected coverage limits

All useful and issued work, minimum I/O, tile counts and reference routes are
recorded in shapes.json. Useful FLOPs are2MNK. Fixed grouped geometry issues
2×ceil(M/256)×256×ceil(N/256)×256×K matrix FLOPs. Its M1 conditioning rows
therefore issue256 times the useful matrix work. Final projection N128 also
wastes half of a256-column tile and has a small grid. These are likely coverage
weaknesses to measure, not evidence of a correctness failure or a reason to
hide them from the comparison. Nominal panel payload is tile_count×(K/128)
×(256+256)×128×2 bytes before bounds/cache effects; actual HBM,L2,LDS traffic
and current clocks remain separate missing evidence.

The result table must preserve unsupported/failed cases. Weight per-case
latency by actual calls per DiT for a GEMM-only workload estimate only when all
relevant timings are available; do not imply model latency or replace fused
fallbacks from isolated kernel results. AITER's production-eligible subset
has10 shapes. There are15 nominally eligible grouped shapes and16 direct
AITER diagnostic candidates; runtime correctness may narrow those counts.

Sources/compiler remain pinned: grouped2b6413c49ccfea09fd87c0eec8636f0fd7eb9c00,
private datatype-only BF16 patch; compilerc3d9acacf154a962410450c95059053eba385a6c,
native4f0ea0ae81ce4c583cfc567efab80021573db8f77788f056695a3f6d8958864d;
AITERda5345189b300210f24b5668e4abdbacf2009946. Latest fetched upstream
reference0e44fb48d67eef694da3b828f68cc7b4a6bcb8c7 does not change the execution pin.

Artifacts: data/flux2-gfx1250/grouped-gemm/all-shapes-r0. Harness and inventory:
worktrees/flux2-gfx1250-grouped-gemm-bench/tools/flux2/bench_grouped_gemm.py and
gemm_shapes.py. GPU commands use --case NAME --dtype bf16 --provider
(grouped|aiter|torch-fallback) --mode(correctness|benchmark) --source PATH
--output JSON. CPU compilation uses --provider grouped --mode compile.
